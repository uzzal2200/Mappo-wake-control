# Multi-Agent Deep Reinforcement Learning for Wind Farm Wake Control

**Integration, Evaluation, and Inflow-Reweighted Counterfactual Analysis** — reference implementation of *MA-PPO*

![Python](https://img.shields.io/badge/Python-3.9%2B-3776AB?logo=python&logoColor=white)
![PyTorch](https://img.shields.io/badge/PyTorch-2.x-EE4C2C?logo=pytorch&logoColor=white)
![FLORIS](https://img.shields.io/badge/FLORIS-v3.4-00A3E0)
![RL](https://img.shields.io/badge/RL-MA--PPO%20%7C%20CTDE-6f42c1)
![Domain](https://img.shields.io/badge/domain-offshore%20wind-0b7285)
![Reproducible](https://img.shields.io/badge/results-reproducible-2ea44f)
![License](https://img.shields.io/badge/license-MIT-lightgrey)

> Md. Uzzal Mia (Pabna University of Science and Technology) · Sajib Debnath (O&M Analytics, AES Clean Energy)

---

## Table of Contents

1. [Overview](#overview)
2. [Architecture](#architecture)
3. [Dataset Information](#dataset-information)
4. [Project Structure](#project-structure)
5. [Installation & Environment Setup](#installation--environment-setup)
6. [Training Configuration](#training-configuration)
7. [Usage: Running the Experiments](#usage-running-the-experiments)
8. [Evaluation Protocol, Metrics & Baselines](#evaluation-protocol-metrics--baselines)
9. [Results](#results)
10. [Mapping: Paper Item → Code → Output](#mapping-paper-item--code--output)
11. [Reproducibility Notes & Deviations from the Paper](#reproducibility-notes--deviations-from-the-paper)
12. [Compute & Runtime](#compute--runtime)
13. [Troubleshooting](#troubleshooting)
14. [Limitations](#limitations)
15. [Citation, License & Contact](#citation-license--contact)

---

## Overview

Wake interaction reduces downstream rotor wind speeds by 20–40 % and costs 10–20 % of annual energy production (AEP) in large offshore farms. *Greedy* control maximises every turbine independently; deliberately **yawing upstream turbines** deflects their wakes away from downstream rotors and raises total farm power.

This repository implements the paper's **MA-PPO** framework and the evaluation behind its results section:

* **Cooperative Dec-POMDP under CTDE** – parameter-shared actors (local observations + neighbour messages), one permutation-invariant centralised critic used only in training.
* **Wake-aware shaped reward** – normalised power gain, actuator-rate penalty, wake-alignment bonus, smoothness penalty (Eqs. 13–17).
* **Attention-based communication** with parameter-free mean-field pooling for farms with *N* > 25 (Eq. 19).
* **Four-phase curriculum** – 3-turbine row → 3×3 → 5×5 (turbulent) → 5×5 (Weibull / wind-rose statistics).
* **Evaluation in FLORIS v3.4** (NREL 5 MW, 5×5, 7 D spacing) against eight baselines, a full ablation, a reward-weight sensitivity study, a 9→49 turbine scalability study, and an **inflow-reweighted counterfactual** evaluation (2023 inflow, no retraining).

What you can do with this code:

| Goal | Command | Time |
|---|---|---|
| Regenerate **all tables & figures with the values reported in the paper** | `python scripts/reproduce_paper.py` | seconds |
| Check that the whole pipeline runs on your machine | `make smoke` | minutes |
| Train / evaluate everything yourself at reduced budget | `make quick` | hours (CPU) |
| Train at the paper's budget | `--preset paper` | days (CPU-bound, see [Compute](#compute--runtime)) |

> **Honest scope note.** The tables/figures in `results/paper_reference/` are generated from the numbers **reported in the manuscript**. The training code reproduces the *method and protocol*; the numbers it prints depend on the training budget, FLORIS parameters and wind set you use, and will not be identical to the manuscript. See [Reproducibility Notes](#reproducibility-notes--deviations-from-the-paper).

---

## Architecture


![MA-PPO architecture](Figure/fig2_architecture.png)

![Dec-POMDP interaction diagram](Figure/figE_decpomdp.png)

| Component | Implementation | Source |
|---|---|---|
| Observation (Eq. 10) | `7 + 2·K_max` = 15-D, `K_max = 4` upstream/lateral neighbours within 10 D, zero-padded | `env.py` |
| Actor (Table 3) | LayerNorm → 3×256 ReLU → tanh-mean head + softplus-std head | `networks.py: Actor` |
| Communication (Eq. 19) | Q/K from raw obs, V from 64-D embedding, masked softmax over neighbours; mean-field pooling when N > 25 | `networks.py: AttentionComm` |
| Critic (Eq. 11) | per-turbine 64-D encoder → mean over N → ⊕ `[U∞, φ_wind, t]` → LayerNorm → 4×512 → value | `networks.py: CentralCritic` |
| Reward (Eqs. 13–17) | `r_power + r_load + r_wake + r_smooth`, clipped to [-1, 1] | `env.py: step` |
| PPO + GAE | clip 0.2, 15 epochs, γ = 0.99, λ = 0.95, entropy 0.01, grad-clip 0.5 | `mappo.py` |
| Curriculum (Sec. 5.3) | advance when validation gain > τ = 2 %, bounded by a min/max episode budget | `mappo.py: train` |
| Baselines | greedy, static yaw, FLORIS-MPC (SLSQP), DQN, DDPG, TD3, IPPO, MA-PPO without curriculum | `baselines.py`, `offpolicy.py`, `mappo.py` |

**Variants / ablations** (`mappo.py: VARIANTS`): `mappo` (full), `ippo` (no communication, local critic, no curriculum), `mappo_nocur` (B8/A3), `a2_nocomm`, `a4_nowake`, `a5_noload`, `a6_power`.

---

## Dataset Information

This is a **simulation study** – there is no static training dataset. Training data are generated on the fly by FLORIS from sampled wind conditions.

### Simulation environment (paper Table 4)

| Parameter | Value |
|---|---|
| Solver | FLORIS **v3.4**, empirical Gaussian wake + Crespo-Hernández turbulence model, GCH secondary steering |
| Turbine | NREL 5 MW (D = 126 m, hub 90 m), cut-in/rated/cut-out 3 / 11 / 25 m/s |
| Layout | rectangular 5×5 (25 turbines), 7 D × 7 D = 882 m; 3-row, 3×3, 4×4, 6×6, 7×7 for curriculum / scalability |
| Wind speed | Weibull *k* = 2.1, λ = 9.3 m/s (mean ≈ 8.2 m/s), clipped to [3, 25] |
| Wind direction | SW-dominant rose (mixture of von-Mises lobes, `configs/default.yaml → wind.rose`) |
| Turbulence intensity | train 5–12 %, test 3–15 % (extrapolation) |
| Control step / episode | 10 s, 600 steps (100 min), 64 parallel environments |

### Wind sets

| Set | Size | Distribution | Used for |
|---|---|---|---|
| Curriculum phases P1–P4 | on-the-fly | uniform 7–9 m/s → 5–12 m/s + direction noise → TI 5–12 % → Weibull + rose | training |
| Validation | 100 (paper) | Weibull + rose, disjoint seed | curriculum advancement, reward-weight selection |
| **Test** | **500** (paper) | Weibull + rose, TI ∈ [3, 15] % | Tables 6–9, Figs 10–14 |
| Inflow 2021 / 2022 / 2023 | 10-min series | per-year Weibull + rose (`inflow.years`) | 2021 calibrates Phase 4, 2022 validation, **2023 held-out counterfactual** (Table 10) |

### Hornsea One inflow data

The paper derives 10-minute inflow series (U∞, φ_wind, TI) from **published Hornsea One summary statistics** (Ørsted, 2022; 174 × SG 7.0-154, 1.218 GW) – raw SCADA is *not* redistributed. This repository therefore ships **synthetic stand-ins**: per-year Weibull/rose parameters in `configs/default.yaml → inflow.years` (placeholders chosen close to the published statistics) and a Gaussian-copula AR(1) generator (`wind.py: inflow_series`).

**To use real data**, provide a CSV (format in [`data/README.md`](data/README.md), example in `data/example_inflow.csv`):

```bash
python scripts/run_experiments.py --preset quick --inflow-csv data/my_scada_2023.csv
```

Because FLORIS has no outcomes for counterfactual yaw actions, this experiment **isolates inflow-distribution reweighting**; it is *not* a sim-to-real transfer test.

**Farm orientation.** The farm columns are aligned with the dominant SW (235°) lobe (`wind.layout_offset_deg: 35` → model direction = geographic direction + 35°), so the dominant wind runs along a turbine column. Set it to `0` to keep the geographic frame.

---

## Project Structure

```text
mappo-wake-control/
├── README.md
├── LICENSE
├── requirements.txt            # pip dependencies (floris==3.4 is pinned)
├── environment.yml             # conda environment
├── Dockerfile                  # container image (default CMD reproduces the paper tables)
├── Makefile                    # make paper | smoke | quick | test
├── pyproject.toml              # optional: pip install -e .
├── configs/
│   ├── default.yaml            # paper configuration (Tables 4-5)
│   ├── quick.yaml              # laptop preset (~1/50 of the paper budget)
│   ├── smoke.yaml              # pipeline sanity preset (minutes)
│   └── floris_nrel5mw.yaml     # FLORIS v3.4 base config
├── data/
│   ├── README.md               # inflow CSV format
│   └── example_inflow.csv
├── Figure/
│   ├── fig2_architecture.png   # MA-PPO architecture diagram
│   └── figE_decpomdp.png       # Dec-POMDP interaction diagram
├── src/wake_marl/
│   ├── config.py               # YAML loading + preset overrides
│   ├── wind.py                 # Weibull, wind rose, curriculum samplers, inflow series
│   ├── env.py                  # vectorised FLORIS environment (obs / action / reward)
│   ├── networks.py             # actor, centralised critic, attention communication
│   ├── mappo.py                # MA-PPO / IPPO trainer, curriculum, ablation variants
│   ├── offpolicy.py            # DQN / DDPG / TD3 baselines
│   ├── baselines.py            # greedy, static yaw, FLORIS-MPC
│   ├── evaluation.py           # controllers, steady-state & dynamic protocols, metrics
│   ├── stats.py                # paired t-test + Holm-Bonferroni
│   ├── experiments.py          # experiment driver + aggregation into results.json
│   └── reporting/
│       ├── tables.py           # Tables 2, 6-11  (CSV / Markdown / LaTeX)
│       └── figures.py          # Figures 3, 7-14
├── scripts/
│   ├── reproduce_paper.py      # tables/figures from the numbers reported in the paper
│   ├── train.py                # train + evaluate ONE method
│   ├── run_experiments.py      # main / ablation / sensitivity / scalability
│   └── make_results.py         # results.json  ->  tables + figures
├── results/
│   ├── paper_reference.json    # numbers transcribed from the manuscript
│   └── paper_reference/        # generated: tables/ (csv, md, tex) and figures/ (png, pdf)
└── tests/test_smoke.py
```

---

## Installation & Environment Setup

Requirements: Python ≥ 3.9 (developed and tested on **3.13**), ~2 GB disk for PyTorch. No GPU is required – FLORIS runs on the CPU and dominates the runtime. `floris` **must be v3.4** (the YAML schema changed in v4).

**Option A – venv + pip**

```bash
git clone <your-repo-url> mappo-wake-control && cd mappo-wake-control
python -m venv .venv && source .venv/bin/activate        # Windows: .venv\Scripts\activate
pip install -r requirements.txt
python -c "import floris, torch; print('floris', floris.__version__, '| torch', torch.__version__)"
```

**Option B – conda**

```bash
conda env create -f environment.yml && conda activate mappo-wake
```

**Option C – Docker**

```bash
docker build -t mappo-wake .
docker run --rm -v "$PWD/results:/app/results" mappo-wake                       # regenerates the paper tables/figures
docker run --rm -v "$PWD/results:/app/results" mappo-wake python scripts/run_experiments.py --preset smoke --methods ippo mappo
```

**Option D – Google Colab / notebook**

```python
!pip install -q -r requirements.txt
!python scripts/reproduce_paper.py
```

**Verify the installation**

```bash
python -m pytest -q tests        # a few minutes on CPU
python scripts/reproduce_paper.py
```

Optional: `pip install -e .` makes `import wake_marl` available everywhere (the scripts also work without it).

---

## Training Configuration

All settings live in YAML. `default.yaml` is the **paper** configuration; `--preset quick|smoke` (or `--preset path/to/my.yaml`) overrides it.

### Hyper-parameters (paper Table 5)

| Hyper-parameter | Value | Config key |
|---|---|---|
| Discount γ / GAE λ | 0.99 / 0.95 | `ppo.gamma`, `ppo.gae_lambda` |
| PPO clip ε | 0.20 | `ppo.clip` |
| Update epochs / minibatches | 15 / 4 | `ppo.epochs`, `ppo.minibatches` |
| Rollout × envs | 128 steps × 64 envs = 8192 | `ppo.rollout_steps`, `env.n_envs` |
| Actor / critic LR (Adam) | 3·10⁻⁴ / 1·10⁻³ | `ppo.lr_actor`, `ppo.lr_critic` |
| Entropy / value coefficient | 0.01 / 0.5 | `ppo.entropy_coef`, `ppo.value_coef` |
| Max grad-norm | 0.5 | `ppo.max_grad_norm` |
| Actor / critic width | 256 (3 layers) / 512 (4 layers) | `ppo.actor_hidden`, `ppo.critic_hidden` |
| Reward weights λ_L / λ_W / λ_S | 0.05 / 0.10 / 0.02 | `reward.lambda_*` |
| Curriculum threshold τ | 2.0 % | `curriculum.tau` |
| Action bounds / smoothing | ±3° yaw, ±2° pitch per 10 s step; EMA α = 0.6 | `env.d_yaw`, `env.d_pitch`, `env.action_ema` |
| Yaw / pitch limits | \|yaw\| ≤ 30°, pitch ∈ [−2°, 90°] | `env.max_yaw`, `env.pitch_*` |

### Curriculum (Section 5.3)

| Phase | Farm | Wind | Episode budget (paper: min – max) |
|---|---|---|---|
| P1 | 1×3 row | U ∈ [7, 9] m/s, westerly | 1 k – 10 k |
| P2 | 3×3 | U ∈ [5, 12] m/s, σ_φ = 10° | 2 k – 20 k |
| P3 | 5×5 | U ∈ [5, 12] m/s, TI ∈ [5, 12] % | 3 k – 30 k |
| P4 | 5×5 | Weibull (k = 2.1, λ = 9.3) + wind rose | 40 k (fixed) |

A phase ends when its minimum budget is reached **and** the validation AEP gain exceeds τ (or when its maximum is reached). The wake-alignment bonus is active in P1–P2 only (`reward.wake_phases`).

### Presets

| Preset | `n_envs` × episode steps | Total episodes | Seeds | Test conditions | Purpose |
|---|---|---|---|---|---|
| `paper` (default.yaml) | 64 × 600 | 100 000 | 5 | 500 | paper settings (needs days of CPU time) |
| `quick` | 16 × 40 | 4 480 | 2 | 48 | laptop-scale replication of the full pipeline |
| `smoke` | 4 × 12 | 72 | 1 | 8 | CI / “does it run” (numbers are meaningless) |

Override anything from Python: `load_config("quick", {"ppo": {"epochs": 8}, "env": {"n_envs": 32}})`, or copy a preset YAML and pass its path to `--preset`.

---

## Usage: Running the Experiments

**1 · Paper tables and figures (instant).** Regenerates Tables 2, 6–11 and Figures 9–12, 14 from the values reported in the manuscript:

```bash
python scripts/reproduce_paper.py            # -> results/paper_reference/{tables,figures}
```

**2 · Pipeline check (minutes).**

```bash
python scripts/run_experiments.py --preset smoke --experiments main ablation sensitivity scalability --methods ippo mappo
python scripts/make_results.py --source run --run-dir results/run_smoke
```

**3 · Your own replication.** Every stage is resumable (finished runs are skipped):

```bash
# Table 6 / 7 / 9 / 10, Figs 3, 7, 8, 10-13  (6 learning methods x n_seeds)
python scripts/run_experiments.py --preset quick --experiments main
# Table 8 (ablation A2-A6), Table 2 (9 reward-weight cells), Fig 14 (N = 9..49)
python scripts/run_experiments.py --preset quick --experiments ablation sensitivity scalability
# tables + figures
python scripts/make_results.py --source run --run-dir results/run_quick
```

Useful flags: `--methods ippo mappo` (subset), `--seeds 5`, `--device cuda`, `--scal-mode retrain` (retrain at every farm size instead of zero-shot transfer), `--inflow-csv path`.

**4 · A single controller.**

```bash
python scripts/train.py --method mappo --preset quick --seed 0
# methods: mappo ippo mappo_nocur a2_nocomm a4_nowake a5_noload a6_power dqn ddpg td3
```

**5 · Use the library directly.**

```python
from wake_marl.config import load_config
from wake_marl.mappo import MAPPO
from wake_marl import evaluation as ev
from wake_marl.wind import WindSampler

cfg = load_config("quick")
agent = MAPPO(cfg, "mappo", seed=0); agent.train()
cond = WindSampler(cfg, 1).sample(48, "test")
res = ev.run_conditions(cfg, agent.controller(), ev.quantize_ti(cfg, cond), 5, 5)
print("AEP gain [%]:", ev.gain_pct(res))
```

Outputs of a run (`results/run_<preset>/`): `results.json` (aggregated, same schema as `results/paper_reference.json`), `runs/*.json` (one file per trained policy incl. training history), `ckpt/*.pt` (weights), `report/tables|figures`.

---

## Evaluation Protocol, Metrics & Baselines

**Steady-state protocol.** Each controller is settled for `eval.settle_steps` control steps on every test wind condition; farm power is read at the last step and compared with greedy (zero yaw) on the same condition. All reported numbers use rotor-grid resolution 3 (`floris.grid_points_eval`).

| Metric | Definition |
|---|---|
| **AEP gain (%)** | `100 · (ΣP_ctrl / ΣP_greedy − 1)` over the test set (energy-weighted). The run tables add *AEP gain, aligned sectors* (conditions within ±15° of a farm axis). |
| **RMSE_P (MW)** | RMS difference of farm power vs the FLORIS-MPC upper bound over aligned-sector conditions |
| **Yaw RMSE (°)** | RMS difference of the final yaw angles vs the MPC set-points (aligned sectors) |
| **YAI** | Nacelle-heading travel `Σ|Δ(wd_t + yaw_t)|` of the controller divided by that of a greedy controller that only tracks the wind, measured in a dynamic episode with a mean-reverting wind-direction random walk (`eval.ou_sigma`). Measures actuator motion only, **not** blade/tower fatigue. |
| **Conv. (k ep.)** | episodes until the validation gain is within 0.5 pp of its final value |
| **Significance** | seed-paired *t*-test vs IPPO with Holm–Bonferroni correction (`stats.py`); needs ≥ 2 seeds |

| ID | Baseline | Notes |
|---|---|---|
| B1 | Greedy | zero yaw |
| B2 | Static yaw | +20° on windward turbines (no upstream neighbour) |
| B3 | FLORIS-MPC | per-condition SLSQP, finite-difference gradients in one batched FLORIS call, two starts (±8°); steady-state upper bound |
| B4 | DQN | 11 yaw bins in [−30°, 30°] (target yaw, rate-limited), pitch fixed |
| B5 / B6 | DDPG / TD3 | continuous `[Δyaw, Δpitch]`, parameter-shared, local observations |
| B7 | IPPO | no communication, local critic, no curriculum |
| B8 | MA-PPO (no curriculum) | single-phase training with the same total budget |

---

## Results

### Reported in the paper

The tables and figures below are generated by `python scripts/reproduce_paper.py` **from the numbers printed in the manuscript** (files in `results/paper_reference/`). Figures marked *digitised* contain values read from the paper's plots and are approximate.

**Table 6 – Main comparison (held-out 5×5 test set; ± = SD over 5 seeds; \* p_adj < 0.05 vs IPPO)**

**Performance on the held-out 5x5 test set**

| Method | AEP Gain (%) | RMSE_P (MW) | Yaw RMSE (deg) | Yaw Act. Idx. | Conv. (k ep.) |
|---|---|---|---|---|---|
| B1: Greedy | 0.0 | 1.82 |  | 1.00 |  |
| B2: Static Yaw | 4.2 | 1.65 | 3.2 | 1.14 |  |
| B3: FLORIS-MPC | 10.7 | 0.00 | 0.0 | 1.09 |  |
| B4: DQN | 3.1±0.7 | 2.10 | 5.8 | 0.96 | 84 |
| B5: DDPG | 5.3±0.6 | 1.71 | 4.1 | 0.95 | 79 |
| B6: TD3 | 6.1±0.5 | 1.58 | 3.7 | 0.95 | 76 |
| B7: IPPO | 6.8±0.4 | 1.45 | 3.2 | 0.94 | 74 |
| B8: MA-PPO (no cur.) | 7.9±0.5 | 1.31 | 2.9 | 0.93 | 88 |
| MA-PPO (Ours)* | 9.4±0.3 | 1.18 | 2.6 | 0.91 | 78 |

**Table 7 – AEP gain (%) by wind-speed bin**

**AEP gain (%) by wind-speed bin**

| Wind speed (m/s) | Weight (%) | Greedy | TD3 | IPPO | MA-PPO |
|---|---|---|---|---|---|
| 3-5 (cut-in) | 5.00 | 0.00 | 2.10 | 2.80 | 3.60 |
| 5-8 (partial) | 30.00 | 0.00 | 5.80 | 7.20 | 10.80 |
| 8-11 (peak wake) | 48.00 | 0.00 | 6.90 | 8.10 | 12.10 |
| 11-15 (transition) | 12.00 | 0.00 | 0.80 | 1.20 | 1.80 |
| 15-25 (rated) | 5.00 | 0.00 | 0.00 | 0.00 | 0.00 |
| Overall (reported) | 100.00 | 0.00 | 6.10 | 6.80 | 9.40 |

**Table 8 – Ablation study**

**Ablation study**

| Variant | Comm. | Curriculum | Wake r | Load r | AEP Gain (%) | Yaw Act. Idx. |
|---|---|---|---|---|---|---|
| A1: Full MA-PPO | yes | yes | yes | yes | 9.4±0.3 | 0.91 |
| A2: No communication | no | yes | yes | yes | 7.5±0.5 | 0.92 |
| A3: No curriculum (equal ep.) | yes | no | yes | yes | 7.9±0.6 | 0.93 |
| A4: No wake reward | yes | yes | no | yes | 8.2±0.4 | 0.92 |
| A5: No load penalty | yes | yes | yes | no | 9.6±0.3 | 1.08 |
| A6: Pure power reward | yes | yes | no | no | 8.8±0.5 | 1.19 |

**Table 2 – Reward-weight sensitivity (validation wind set, λ_W = 0.10)**

**Reward-weight sensitivity (validation set)**

| lambda_L | lambda_S | lambda_W | Val. AEP (%) | YAI |
|---|---|---|---|---|
| 0.01 | 0.01 | 0.10 | 9.70 | 1.05 |
| 0.01 | 0.05 | 0.10 | 9.40 | 0.98 |
| 0.01 | 0.10 | 0.10 | 8.90 | 0.95 |
| 0.05 | 0.01 | 0.10 | 9.50 | 0.94 |
| 0.05 | 0.02 | 0.10 | 9.30 | 0.91 |
| 0.05 | 0.05 | 0.10 | 9.00 | 0.90 |
| 0.10 | 0.01 | 0.10 | 8.80 | 0.88 |
| 0.10 | 0.02 | 0.10 | 8.60 | 0.87 |
| 0.10 | 0.05 | 0.10 | 8.20 | 0.85 |

**Table 9 – Per-column power at U∞ = 9 m/s, westerly**

**Per-column power at 9 m/s westerly**

| Column (5 turbines) | Greedy (MW) | MA-PPO (MW) | Gain (MW) | Mean Yaw Offset |
|---|---|---|---|---|
| Col 1 (windward) | 15.20 | 14.68 | -0.52 (sacrifice) | +13.2° |
| Col 2 | 11.40 | 12.75 | +1.35 | +4.7° |
| Col 3 | 10.10 | 11.72 | +1.62 | +3.5° |
| Col 4 | 9.45 | 11.08 | +1.63 | +4.1° |
| Col 5 (leeward) | 9.05 | 10.21 | +1.16 | +0.5° |
| Total (25 turbines) | 55.20 MW | 60.44 MW | +5.24 MW (+9.5%) |  |

**Table 10 – Inflow-reweighted counterfactual evaluation (2023 inflow, no retraining)**

**Inflow-reweighted counterfactual evaluation**

| Metric | Greedy | FLORIS-MPC | IPPO | MA-PPO (inflow) | MA-PPO (Weibull sim.) |
|---|---|---|---|---|---|
| AEP Gain (%) | 0.0 | 6.3 | 3.8±0.7 | 5.2±0.6 | 9.4±0.3 |
| Power variability (std MW) | 18.4 | 15.2 | 16.8 | 14.9 | 14.2 |
| Yaw Activity Index | 1.00 | 1.12 | 0.91 | 0.88 | 0.91 |
| Capacity factor delta | 0.000 | +0.028 | +0.017 | +0.023 | +0.042 |

**Table 11 – Illustrative economics for a hypothetical 1 GW farm** (UK CfD £60/MWh, CF 0.45, 25 years, 5 %; zero retrofit cost; order-of-magnitude only.)

**Illustrative economics (1 GW farm)**

| Scenario | AEP gain (%) | GWh/yr | GBP M/yr | NPV (GBP M) |
|---|---|---|---|---|
| Low (field-inspired) | 3.50 | 138 | 8.30 | 117 |
| Medium (2023 inflow) | 5.20 | 205 | 12.30 | 173 |
| High (sim. upper) | 9.40 | 370 | 22.20 | 313 |

| Wind resource (Fig. 9) | AEP gain vs turbulence (Fig. 10b, *digitised*) |
|---|---|
| ![Fig 9](results/paper_reference/figures/fig9_wind_resource.png) | ![Fig 10](results/paper_reference/figures/fig10_directional.png) |

| Yaw offsets (Fig. 11, column means from Table 9) | Per-turbine yaw activity (Fig. 12) |
|---|---|
| ![Fig 11](results/paper_reference/figures/fig11_yaw_heatmap.png) | ![Fig 12](results/paper_reference/figures/fig12_yai_heatmap.png) |

![Fig 14](results/paper_reference/figures/fig14_scalability.png)

*Fig. 9a is drawn from this repository's synthetic SW-dominant rose (the paper's sector frequencies are not tabulated). Fig. 14 is digitised from the paper's plot.*

**Additional figure assets**

| Wind resource (Fig. 4) | Directional AEP gain and turbulence response (Fig. H) |
|---|---|
| ![Fig. 4 wind resource](results/paper_reference/figures/fig4_wind_resource.png) | ![Fig. H directional response](results/paper_reference/figures/figH_directional.png) |

| Per-turbine yaw offsets (Fig. 7) | Relative yaw activity and load (Fig. NEW2) |
|---|---|
| ![Fig. 7 yaw heatmap](results/paper_reference/figures/fig7_yaw_heatmap.png) | ![Fig. NEW2 load heatmap](results/paper_reference/figures/figNEW2_load_heatmap.png) |

**Headline numbers (paper):** MA-PPO 9.4 ± 0.3 % AEP gain with YAI 0.91 = 87.9 % of the FLORIS-MPC bound (10.7 %); under 2023 inflow reweighting 5.2 ± 0.6 % (82.5 % of MPC's 6.3 %); +5.24 MW (+9.5 %) at 9 m/s westerly, upstream column sacrificing 0.52 MW.

### Produced by this code

Running steps 2–3 above writes the *same* tables and figures — plus Figures 3 (reward decomposition), 7 (attention), 8 (curriculum) and 13 (wind-shift time series), which need trained policies — to `results/run_<preset>/report/`. Because these come from your own training budget they are **not** expected to equal the paper's numbers; compare *relative* ordering (MA-PPO > IPPO/TD3/DDPG/DQN, ablation effects) rather than absolute values.

---

## Mapping: Paper Item → Code → Output

| Paper item | Produced by | Output file(s) |
|---|---|---|
| Table 2 reward sensitivity | `run_experiments.py --experiments sensitivity` | `table2_sensitivity.*` |
| Table 6 main comparison, Holm–Bonferroni | `--experiments main` (`stats.py`) | `table6_main.*` |
| Table 7 wind-speed bins | `evaluation.by_speed_bin` | `table7_wind_bins.*` |
| Table 8 ablation | `--experiments ablation` (+ `main`) | `table8_ablation.*` |
| Table 9 per-column analysis, Fig 11–12 | `experiments.column_analysis` | `table9_per_column.*`, `fig11_*`, `fig12_*` |
| Table 10 inflow counterfactual | `evaluate_model` on `sets["inflow"]` | `table10_inflow.*` |
| Table 11 economics | `reporting.tables.economics` | `table11_economics.*` |
| Fig 3 / 8 reward components, curriculum | training history of `mappo` | `fig3_*`, `fig8_*` |
| Fig 7 attention weights | `MAPPO.attention` | `fig7_attention.*` |
| Fig 9 wind resource | `wind.rose_histogram` | `fig9_wind_resource.*` |
| Fig 10 directional / TI robustness | `experiments.sweeps` | `fig10_directional.*` |
| Fig 13 wind-shift time series | `evaluation.timeseries` | `fig13_timeseries.*` |
| Fig 14 scalability, inference time | `--experiments scalability` | `fig14_scalability.*` |

Not reproduced (conceptual drawings): Figs 1, 2, 4, 5, 6, 15.

---

## Reproducibility Notes & Deviations from the Paper

The manuscript does not specify every detail needed to recreate its exact numbers. Choices made here – change them in the config if you know better:

1. **FLORIS parameters.** FLORIS 3.4 default Gaussian/GCH coefficients (`configs/floris_nrel5mw.yaml`); the paper does not list them. Absolute gains therefore differ from the manuscript.
2. **TI per batch.** FLORIS 3.4 accepts one TI per batch of conditions. Wind sets are sorted by TI and every batch gets its mean TI (`evaluation.quantize_ti`) so policies, greedy and MPC see identical conditions.
3. **Reward scale.** `reward.power_scale = 10` multiplies `r_power`; with the paper's weights the unscaled term (≈0.02–0.05) is smaller than the penalties.
4. **Wake heuristic.** `θ_opt = sign·min(15°, 0.4·d_ij/D)` is implemented literally (0.4° per rotor diameter → 2.8° at 7 D); its sign steers the wake away from the nearest downstream turbine under FLORIS' yaw convention.
5. **Curriculum minimum budgets** are assumptions (the paper gives only the cumulative windows 1–10 k, 10–30 k, 30–60 k, 60–100 k).
6. **IPPO** is trained without curriculum (consistent with the 6.8 % vs. 7.5 % gap to ablation A2).
7. **YAI protocol** (see metrics) is our concrete definition; in steady state the greedy yaw travel is zero, so a dynamic wind-direction episode is required.
8. **Pitch.** FLORIS 3.4 has no coupled *C_p*(λ, β) surface, so pitch is part of the state/action/load penalty but does not change power (as stated in the paper).
9. **Farm orientation** (`layout_offset_deg`) and the **synthetic inflow years** are assumptions; real SCADA statistics can be supplied via `--inflow-csv`.
10. **Scalability** defaults to zero-shot transfer of the 25-turbine policies (`--scal-mode transfer`); the paper retrains per size (`--scal-mode retrain`).
11. **Paper-source figures.** Fig. 11 uses the Table 9 column means (per-turbine values are not tabulated); Figs 10b and 14 are digitised from the plots; Figs 3, 7, 8, 10a, 13 need trained policies and are only produced from runs.
12. **Inconsistencies in the manuscript text** that the code does not resolve: the text says MA-PPO inference is 8.3 ms/step at N = 49, whereas Fig. 14b shows ≈ 8 ms at N = 25 and ≈ 22 ms at N = 49; the text calls the gain “stable from N = 9 to 25 (9.4 %)”, whereas Fig. 14a rises from ≈ 8.1 % to 9.4 %.

Seeds: every run is seeded (`--seed`); PyTorch CPU runs are deterministic for a fixed thread count.

---

## Compute & Runtime

FLORIS (CPU) dominates. Measured on a 2-core CPU container, 25 turbines, rotor-grid 2: ≈ 35 ms per batched step (16 conditions). One MA-PPO iteration on the 5x5 farm (16 envs x 40 steps) takes about 4-5 s, so a `quick` MA-PPO run is on the order of 20+ min per seed and the full `quick` pipeline takes several hours on 2 cores; the MPC reference costs 2-4 s per wind condition (cached). With the synthetic rose, MPC gains about 0.9 % overall and about 2.4 % on aligned sectors (quick preset, 24 conditions); the `quick` budget was not verified to reproduce the paper-level MA-PPO gains on 5x5 (learning on the 1x3 row was verified).

The `paper` preset (100 000 episodes × 600 steps × 64 environments) is **days of CPU time** and was not run while preparing this repository; use it only on a many-core machine, or keep `quick` and raise `curriculum.phases[*].max_episodes` gradually. Speed-ups: fewer `env.n_envs`/`episode_steps`, `floris.grid_points_train: 1`, more CPU cores (`OMP_NUM_THREADS`), or a GPU for the networks (`--device cuda`; FLORIS stays on the CPU).

---

## Troubleshooting

| Symptom | Fix |
|---|---|
| `AttributeError: ... extraneous inputs` when building FLORIS | wrong FLORIS version – `pip install floris==3.4` |
| `Cannot cast ufunc ... int64` | pass float yaw arrays (the code already does) |
| pip cannot find a CUDA torch wheel | `pip install torch --index-url https://download.pytorch.org/whl/cpu` |
| Very slow training | reduce `env.n_envs` / `env.episode_steps`, use `--preset smoke` to test, set `OMP_NUM_THREADS=2` |
| MPC reference takes long | it is cached in `results/run_*/cache`; lower `eval.mpc_maxiter` or `eval.n_test` |
| `Weights only load failed` | use checkpoints created by this code, or `torch.load(..., weights_only=False)` for trusted files |
| Gains ≈ 0 % after training | budget too small for 5×5 – raise `curriculum.phases[*].max_episodes`, check validation gain in the log |

---

## Limitations

Steady-state FLORIS has no wake advection delay, meandering or finite yaw-rate dynamics, so temporal credit assignment, γ/GAE dynamics and sim-to-real transfer are not exercised; the Hornsea One experiment is an inflow reweighting inside the same simulator (not hardware transfer); *C_T*/*C_p* are held constant; YAI is not a fatigue-load metric; five seeds limit statistical power; the rectangular layout assumption should be relaxed with GNN encoders for irregular or floating farms.

---

## Citation, License & Contact

```bibtex
@article{mia2026mappo,
  title   = {Multi-Agent Deep Reinforcement Learning for Wind Farm Wake Control: Integration, Evaluation, and Inflow-Reweighted Counterfactual Analysis},
  author  = {Mia, Md. Uzzal and Debnath, Sajib},
  journal = {Applied Energy},
  year    = {2026},
  note    = {Manuscript; update with the final reference on publication}
}
```

Released under the [MIT License](LICENSE). Thanks to NREL for the open-source FLORIS framework and reference turbine specifications.

**Contact:** Md. Uzzal Mia – uzzal.220605@s.pust.ac.bd (corresponding author) · Department of Information and Communication Engineering, Pabna University of Science and Technology, Bangladesh.
