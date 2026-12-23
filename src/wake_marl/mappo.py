"""MA-PPO / IPPO trainer (CTDE, parameter sharing, attention communication, curriculum learning)."""
from __future__ import annotations
import copy
import time
from dataclasses import dataclass, field
import numpy as np
import torch
import torch.nn as nn
from .env import WakeFarmEnv
from .networks import Actor, AttentionComm, CentralCritic, LocalCritic
from .wind import WindSampler
from . import evaluation as ev


@dataclass
class Variant:
    """Switches that define MA-PPO, IPPO and every ablation of Table 8."""
    name: str = "mappo"
    comm: bool = True            # attention communication + neighbour inputs
    central_critic: bool = True
    curriculum: bool = True
    reward: dict = field(default_factory=dict)   # overrides of lambda_* (e.g. {"lambda_wake": 0})


VARIANTS = {
    "mappo": Variant("mappo"),
    "ippo": Variant("ippo", comm=False, central_critic=False, curriculum=False),
    "mappo_nocur": Variant("mappo_nocur", curriculum=False),                             # B8 / A3
    "a2_nocomm": Variant("a2_nocomm", comm=False),
    "a4_nowake": Variant("a4_nowake", reward={"lambda_wake": 0.0}),
    "a5_noload": Variant("a5_noload", reward={"lambda_load": 0.0}),
    "a6_power": Variant("a6_power", reward={"lambda_wake": 0.0, "lambda_load": 0.0}),
}


class MAPPO:
    def __init__(self, cfg, variant: Variant | str = "mappo", seed=0, device="cpu", verbose=True):
        self.cfg, self.dev, self.seed, self.verbose = cfg, torch.device(device), seed, verbose
        self.v = VARIANTS[variant] if isinstance(variant, str) else variant
        torch.manual_seed(seed)
        np.random.seed(seed)
        p, K = cfg["ppo"], cfg["env"]["k_neighbors"]
        self.ds = 7 + 2 * K
        d_msg = p["msg_dim"] if self.v.comm else 0
        self.comm = AttentionComm(self.ds, p["msg_dim"]).to(self.dev) if self.v.comm else None
        self.actor = Actor(self.ds + d_msg, p["actor_hidden"]).to(self.dev)
        self.critic = (CentralCritic if self.v.central_critic else LocalCritic)(self.ds, p["critic_hidden"]).to(self.dev)
        a_params = list(self.actor.parameters()) + (list(self.comm.parameters()) if self.comm else [])
        self.opt = torch.optim.Adam([{"params": a_params, "lr": p["lr_actor"]},
                                     {"params": self.critic.parameters(), "lr": p["lr_critic"]}])
        self.scale = torch.tensor([cfg["env"]["d_yaw"], cfg["env"]["d_pitch"]], dtype=torch.float32, device=self.dev)
        self.history, self.episodes = [], 0

    # ------------------------------------------------------------------ policy
    def _t(self, o):
        obs = torch.as_tensor(o["obs"], device=self.dev)
        if not self.v.comm:                                    # A2: remove ALL neighbour inputs
            obs = obs.clone()
            obs[..., 7:] = 0
        return obs, torch.as_tensor(o["nidx"], device=self.dev), torch.as_tensor(o["nmask"], device=self.dev), \
            torch.as_tensor(o["gctx"], device=self.dev)

    def _dist(self, obs, nidx, nmask):
        msg, alpha = self.comm(obs, nidx, nmask) if self.comm else (None, None)
        mu, sd = self.actor(torch.cat([obs, msg], -1) if msg is not None else obs)
        return torch.distributions.Normal(mu, sd), alpha

    @torch.no_grad()
    def deterministic(self, o):
        obs, nidx, nmask, _ = self._t(o)
        return (self._dist(obs, nidx, nmask)[0].mean * self.scale).cpu().numpy()

    def controller(self):
        return ev.PolicyController(self.deterministic)

    @torch.no_grad()
    def attention(self, o):
        obs, nidx, nmask, _ = self._t(o)
        return self.comm(obs, nidx, nmask)[1].cpu().numpy() if self.comm else None

    # ------------------------------------------------------------------ rollout / GAE / update
    def _collect(self, env, sampler, mode, steps, o):
        buf = {k: [] for k in ("obs", "nidx", "nmask", "g", "act", "logp", "val", "rew", "done")}
        comps = {k: [] for k in ("r_power", "r_load", "r_wake", "r_smooth")}
        for _ in range(steps):
            obs, nidx, nmask, g = self._t(o)
            with torch.no_grad():
                d, _ = self._dist(obs, nidx, nmask)
                a = d.sample()
                lp, v = d.log_prob(a).sum(-1), self.critic(obs, g)
            o2, r, info = env.step((a.clamp(-1, 1) * self.scale).cpu().numpy(), smooth=True)
            done = env.t >= env.T
            for k, x in zip(buf, (obs, nidx, nmask, g, a, lp, v, torch.as_tensor(r, dtype=torch.float32), float(done))):
                buf[k].append(x)
            for k in comps:
                comps[k].append(float(np.mean(info[k])))
            if done:
                self.episodes += env.B
                o2 = env.reset(**self._draw(sampler, mode, env.B))
        obs, _, _, g = self._t(o2)
        with torch.no_grad():
            last = self.critic(obs, g)
        return buf, comps, o2, last

    @staticmethod
    def _draw(sampler, mode, n):
        c = sampler.sample(n, mode)
        return dict(ws=c["ws"], wd=c["wd"], ti=c["ti"].mean())

    def _gae(self, buf, last):
        p, T = self.cfg["ppo"], len(buf["rew"])
        rew = torch.stack(buf["rew"]).to(self.dev)
        val = torch.stack(buf["val"])
        if val.dim() == 3:                                       # IPPO: (T,B,N), team reward broadcast
            rew = rew.unsqueeze(-1)
        adv, gae = torch.zeros_like(val), 0
        for t in reversed(range(T)):
            nv = last if t == T - 1 else val[t + 1]
            nd = 1.0 - buf["done"][t]
            delta = rew[t] + p["gamma"] * nv * nd - val[t]
            gae = delta + p["gamma"] * p["gae_lambda"] * nd * gae
            adv[t] = gae
        return adv, adv + val

    def _update(self, buf, adv, ret):
        p = self.cfg["ppo"]
        T, B = adv.shape[:2]
        flat = lambda x: x.reshape(T * B, *x.shape[2:])
        obs, nidx, nmask, g = (flat(torch.stack(buf[k])) for k in ("obs", "nidx", "nmask", "g"))
        act, old_lp, adv, ret = flat(torch.stack(buf["act"])), flat(torch.stack(buf["logp"])), flat(adv), flat(ret)
        adv = (adv - adv.mean()) / (adv.std() + 1e-8)
        n, stats = T * B, []
        for _ in range(p["epochs"]):
            perm = torch.randperm(n, device=self.dev)
            for mb in perm.chunk(p["minibatches"]):
                d, _ = self._dist(obs[mb], nidx[mb], nmask[mb])
                lp = d.log_prob(act[mb]).sum(-1)                       # (M, N)
                a_mb = adv[mb].unsqueeze(-1) if adv.dim() == 1 else adv[mb]
                ratio = torch.exp(lp - old_lp[mb])
                pg = -torch.min(ratio * a_mb, ratio.clamp(1 - p["clip"], 1 + p["clip"]) * a_mb).mean()
                vl = ((self.critic(obs[mb], g[mb]) - ret[mb]) ** 2).mean()
                loss = pg + p["value_coef"] * vl - p["entropy_coef"] * d.entropy().sum(-1).mean()
                self.opt.zero_grad()
                loss.backward()
                nn.utils.clip_grad_norm_([q for grp in self.opt.param_groups for q in grp["params"]], p["max_grad_norm"])
                self.opt.step()
                stats.append((pg.item(), vl.item()))
        return np.mean(stats, 0)

    # ------------------------------------------------------------------ validation + curriculum
    def validate(self, rows, cols, mode, n=None):
        cfg = self.cfg
        n = n or cfg["curriculum"]["n_val"]
        cond = WindSampler(cfg, 10_000 + self.seed).sample(n, mode)
        res = ev.run_conditions(cfg, self.controller(), cond, rows, cols, grid=cfg["floris"]["grid_points_train"])
        return ev.gain_pct(res)

    def _phases(self, final_farm=None):
        cur = self.cfg["curriculum"]
        if self.v.curriculum:
            ph = copy.deepcopy(cur["phases"])
            if final_farm:
                for q in ph[2:]:
                    q["farm"] = list(final_farm)
            return ph
        total = sum(q["max_episodes"] for q in cur["phases"])
        farm = final_farm or cur["phases"][-1]["farm"]
        return [dict(name="single", farm=list(farm), min_episodes=total, max_episodes=total, wind="p4")]

    def train(self, final_farm=None, log_every=10):
        cfg, ppo, t0 = self.cfg, self.cfg["ppo"], time.time()
        phases, tau, it = self._phases(final_farm), cfg["curriculum"]["tau"], 0
        total = sum(q["max_episodes"] for q in phases)
        for pi, ph in enumerate(phases, 1):
            rows, cols = ph["farm"]
            env = WakeFarmEnv(cfg, rows, cols, cfg["env"]["n_envs"])
            sampler = WindSampler(cfg, self.seed * 1000 + pi)
            o, start, gain = env.reset(**self._draw(sampler, ph["wind"], env.B)), self.episodes, -1e9
            while True:
                if self.v.curriculum:
                    on = pi in cfg["reward"]["wake_phases"]
                else:                                           # no curriculum: heuristic for the first 30 % of budget
                    on = self.episodes < 0.3 * total
                env.w = {**cfg["reward"], **self.v.reward}
                if not on:
                    env.w["lambda_wake"] = 0.0
                buf, comps, o, last = self._collect(env, sampler, ph["wind"], ppo["rollout_steps"], o)
                adv, ret = self._gae(buf, last)
                pg, vl = self._update(buf, adv, ret)
                it += 1
                rec = dict(it=it, phase=pi, episodes=self.episodes, farm=[rows, cols], reward=float(torch.stack(buf["rew"]).mean()),
                           pg=float(pg), vl=float(vl), **{k: float(np.mean(v)) for k, v in comps.items()})
                done_ep = self.episodes - start
                if it % cfg["curriculum"]["eval_every"] == 0 or done_ep >= ph["max_episodes"]:
                    gain = rec["val_gain"] = self.validate(rows, cols, ph["wind"])
                    if self.verbose:
                        print(f"[{self.v.name} s{self.seed}] phase {ph['name']} it {it:4d} ep {self.episodes:6d} "
                              f"farm {rows}x{cols} val gain {gain:5.2f}%  ({time.time() - t0:.0f}s)", flush=True)
                self.history.append(rec)
                if done_ep >= ph["max_episodes"] or (done_ep >= ph["min_episodes"] and gain > tau and pi < len(phases)):
                    break
        return self.history

    def save(self, path):
        torch.save(dict(actor=self.actor.state_dict(), comm=self.comm.state_dict() if self.comm else None,
                        critic=self.critic.state_dict(), variant=self.v.name, history=self.history), path)

    def load(self, path):
        ck = torch.load(path, map_location=self.dev)
        self.actor.load_state_dict(ck["actor"])
        if self.comm and ck["comm"]:
            self.comm.load_state_dict(ck["comm"])
        self.critic.load_state_dict(ck["critic"])
        self.history = ck.get("history", [])
