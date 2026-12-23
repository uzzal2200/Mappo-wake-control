"""Parameter-shared off-policy baselines: B4 DQN (11 yaw bins), B5 DDPG, B6 TD3 (continuous yaw/pitch increments)."""
from __future__ import annotations
import copy
import time
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from .env import WakeFarmEnv
from .networks import mlp
from .wind import WindSampler
from . import evaluation as ev


class Replay:
    def __init__(self, cap, ds, da):
        self.o, self.o2 = np.zeros((cap, ds), np.float32), np.zeros((cap, ds), np.float32)
        self.a, self.r = np.zeros((cap, da), np.float32), np.zeros(cap, np.float32)
        self.cap, self.n, self.i = cap, 0, 0

    def add(self, o, a, r, o2):
        k = len(o)
        idx = (self.i + np.arange(k)) % self.cap
        self.o[idx], self.a[idx], self.r[idx], self.o2[idx] = o, a, r, o2
        self.i, self.n = (self.i + k) % self.cap, min(self.n + k, self.cap)

    def sample(self, b, dev):
        j = np.random.randint(0, self.n, b)
        return [torch.as_tensor(x[j], device=dev) for x in (self.o, self.a, self.r, self.o2)]


class OffPolicy:
    def __init__(self, cfg, algo="td3", seed=0, device="cpu", verbose=True):
        assert algo in ("dqn", "ddpg", "td3")
        self.cfg, self.algo, self.seed, self.dev, self.verbose = cfg, algo, seed, torch.device(device), verbose
        torch.manual_seed(seed)
        np.random.seed(seed)
        c, K = cfg["offpolicy"], cfg["env"]["k_neighbors"]
        self.c, self.ds = c, 7 + 2 * K
        self.scale = np.array([cfg["env"]["d_yaw"], cfg["env"]["d_pitch"]])
        self.bins = np.linspace(-cfg["env"]["max_yaw"], cfg["env"]["max_yaw"], c["dqn_bins"])
        h = c["hidden"]
        if algo == "dqn":
            self.q = mlp(self.ds, h, c["dqn_bins"], 3).to(self.dev)
            nets, self.q_t = [self.q], copy.deepcopy(self.q)
        else:
            self.pi = nn.Sequential(mlp(self.ds, h, 2, 3), nn.Tanh()).to(self.dev)
            self.q1, self.q2 = (mlp(self.ds + 2, h, 1, 3).to(self.dev) for _ in range(2))
            self.pi_t, self.q1_t, self.q2_t = (copy.deepcopy(m) for m in (self.pi, self.q1, self.q2))
            nets = [self.q1, self.q2]
            self.opt_pi = torch.optim.Adam(self.pi.parameters(), lr=c["lr"])
        self.opt = torch.optim.Adam([p for n in nets for p in n.parameters()], lr=c["lr"])
        self.buf = Replay(c["buffer"], self.ds, 1 if algo == "dqn" else 2)
        self.history, self.episodes, self.steps = [], 0, 0

    # ------------------------------------------------------------------ acting
    @torch.no_grad()
    def act(self, o, yaw, explore=False, eps=0.0):
        obs = torch.as_tensor(o["obs"], device=self.dev)
        B, N, _ = obs.shape
        if self.algo == "dqn":
            idx = self.q(obs).argmax(-1).cpu().numpy()
            if explore:
                rnd = np.random.rand(B, N) < eps
                idx = np.where(rnd, np.random.randint(0, len(self.bins), (B, N)), idx)
            a = np.zeros((B, N, 2))
            a[..., 0] = np.clip(self.bins[idx] - yaw, -self.scale[0], self.scale[0])
            return a, idx[..., None].astype(np.float32)
        an = self.pi(obs).cpu().numpy()
        if explore:
            an = np.clip(an + self.c["expl_noise"] * np.random.randn(*an.shape), -1, 1)
        return an * self.scale, an.astype(np.float32)

    def controller(self):
        state = {}

        def fn(o):
            return self.act(o, state["env"].yaw)[0]
        c = ev.PolicyController(fn)
        c.reset = lambda env: state.__setitem__("env", env)
        return c

    # ------------------------------------------------------------------ learning
    def _soft(self, net, tgt):
        for p, pt in zip(net.parameters(), tgt.parameters()):
            pt.data.mul_(1 - self.c["tau"]).add_(self.c["tau"] * p.data)

    def update(self):
        c, g = self.c, self.cfg["ppo"]["gamma"]
        o, a, r, o2 = self.buf.sample(c["batch"], self.dev)
        if self.algo == "dqn":
            with torch.no_grad():
                y = r + g * self.q_t(o2).max(-1).values
            loss = F.smooth_l1_loss(self.q(o).gather(1, a.long()).squeeze(1), y)
            self.opt.zero_grad(); loss.backward(); self.opt.step()
            self._soft(self.q, self.q_t)
            return
        with torch.no_grad():
            a2 = self.pi_t(o2)
            if self.algo == "td3":
                a2 = (a2 + (0.2 * torch.randn_like(a2)).clamp(-0.5, 0.5)).clamp(-1, 1)
                q_next = torch.min(self.q1_t(torch.cat([o2, a2], -1)), self.q2_t(torch.cat([o2, a2], -1)))
            else:
                q_next = self.q1_t(torch.cat([o2, a2], -1))
            y = r + g * q_next.squeeze(-1)
        oa = torch.cat([o, a], -1)
        loss = F.mse_loss(self.q1(oa).squeeze(-1), y) + (F.mse_loss(self.q2(oa).squeeze(-1), y) if self.algo == "td3" else 0)
        self.opt.zero_grad(); loss.backward(); self.opt.step()
        delay = c["policy_delay"] if self.algo == "td3" else 1
        if self.steps % delay == 0:
            pl = -self.q1(torch.cat([o, self.pi(o)], -1)).mean()
            self.opt_pi.zero_grad(); pl.backward(); self.opt_pi.step()
            for n, t in ((self.pi, self.pi_t), (self.q1, self.q1_t), (self.q2, self.q2_t)):
                self._soft(n, t)

    def train(self, final_farm=None, log_every=10):
        cfg, c = self.cfg, self.c
        ph = cfg["curriculum"]["phases"][-1]
        rows, cols = final_farm or ph["farm"]
        total = sum(q["max_episodes"] for q in cfg["curriculum"]["phases"])
        env, sampler = WakeFarmEnv(cfg, rows, cols, cfg["env"]["n_envs"]), WindSampler(cfg, self.seed * 1000 + 7)
        draw = lambda: (lambda s: dict(ws=s["ws"], wd=s["wd"], ti=s["ti"].mean()))(sampler.sample(env.B, "p4"))
        o, t0, it = env.reset(**draw()), time.time(), 0
        env.w = {**cfg["reward"], "lambda_wake": 0.0}
        eps_decay = max(total, 1) * 0.5
        while self.episodes < total:
            eps = max(c["eps_end"], c["eps_start"] - (c["eps_start"] - c["eps_end"]) * self.episodes / eps_decay)
            a_phys, a_store = self.act(o, env.yaw, explore=True, eps=eps)
            o2, r, _ = env.step(a_phys, smooth=True)
            self.buf.add(o["obs"].reshape(-1, self.ds), a_store.reshape(-1, a_store.shape[-1]),
                         np.repeat(r, env.N), o2["obs"].reshape(-1, self.ds))
            o, self.steps = o2, self.steps + 1
            if self.buf.n >= c["warmup"]:
                for _ in range(c["updates_per_step"]):
                    self.update()
            if env.t >= env.T:
                self.episodes += env.B
                o = env.reset(**draw())
                it += 1
                if it % max(1, cfg["curriculum"]["eval_every"] // 2) == 0:
                    ctrl = self.controller()
                    cond = WindSampler(cfg, 10_000 + self.seed).sample(cfg["curriculum"]["n_val"], "p4")
                    g = ev.gain_pct(ev.run_conditions(cfg, ctrl, cond, rows, cols, grid=cfg["floris"]["grid_points_train"]))
                    self.history.append(dict(it=it, phase=1, episodes=self.episodes, val_gain=float(g)))
                    if self.verbose:
                        print(f"[{self.algo} s{self.seed}] ep {self.episodes:6d} val gain {g:5.2f}% ({time.time() - t0:.0f}s)", flush=True)
        return self.history
