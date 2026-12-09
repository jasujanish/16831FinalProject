# Generalization tests of the final combo (Jaehoon)

Policy under test: the final combo `crossq_1q_w360_asym` (online critic target + 1 critic of width 360 + asymmetric
critic; Shiyu's Rough-G1 runs for the OOD part). Baseline: FlashSAC (`uniform_d2`). 3 training seeds per method.

## 1. Zero-shot OOD evaluation on Rough-G1 (`ood/`)

`scripts/eval_ood.py` (driver `scripts/run_ood.sh`) runs one trained policy under one held-out condition: 1024 robots,
one 20 s episode each, deterministic policy, eval seed 0. Each condition changes one thing from training; `train` is
the training terrain with the curriculum off. L40S (g6e.xlarge), commit c1432d3 + this branch.

- `eval.jsonl`: final combo, 33 runs (3 seeds x 11 conditions)
- `eval_baseline.jsonl`: FlashSAC, 33 runs; logs in `baseline_logs/`
- `ood_compare.csv`: per-condition means, SDs, Welch t (n = 3 vs 3)

| Condition | Return: combo | Return: FlashSAC | t | Falls: combo | Falls: FlashSAC |
|---|---|---|---|---|---|
| train | 41.6 | 36.5 | 4.0 | 9% | 14% |
| stairs 0.24-0.30 m | 31.4 | 25.6 | 1.3 | 26% | 38% |
| slopes 0.45-0.60 | 28.1 | 29.3 | -0.3 | 44% | 27% |
| waves | 44.3 | 39.0 | 12.2 | 2% | 3% |
| discrete obstacles | 42.9 | 38.8 | 5.3 | 15% | 19% |
| friction 0.4/0.3 | 34.8 | 29.1 | 2.6 | 29% | 38% |
| +5 kg torso | 39.4 | 35.1 | 3.0 | 14% | 16% |
| pushes +-0.5 m/s | 40.8 | 36.0 | 4.4 | 12% | 15% |
| PD gains x0.8 | 39.3 | 34.7 | 4.0 | 14% | 17% |
| forward 1.0-1.5 m/s | 26.8 | 19.9 | 11.1 | 36% | 43% |
| sideways +-0.5 m/s | -3.0 | -3.3 | 2.6 | 99.7% | 99.8% |

Reading: the combo has higher return on 10 of 11 conditions and lower velocity-tracking error on all 11. Most of the
gap is the same ~5-point lead it has on the training terrain; the clearest OOD gains are the fast command, waves and
obstacles. Steep slopes are the exception (more falls, large seed spread). No fall-rate difference is significant
with 3 seeds (largest |t| = 2.4). Sideways commands are outside both policies' training range and break both.

## 2. New embodiments: ANYmal-C and ANYmal-D rough (`anymal/`)

The final combo trained from scratch, 50M steps, 3 seeds per robot, same settings as the G1 runs
(`scripts/run_humanoid.sh crossq_1q_w360_asym --asym ...`, driver `scripts/train_anymal_remote.sh`). All 6 runs
reached 50,000,896 steps (~72 min each on an L40S, 43.9 of 46 GB GPU memory). Checkpoints are not in git.

- `crossq_1q_w360_asym/<task>/<seed_time>/{metrics.csv,config.yaml}`, `sweep_anymal.log`, `nvidia_smi_anymal.csv`
- `anymal_vs_paper.csv`: against the paper's FlashSAC curves (`results/stateRL_gpusim/FlashSAC.csv`, 5 seeds),
  at the paper's eval steps (every ~5M)

| | ANYmal-C: combo | ANYmal-C: paper | ANYmal-D: combo | ANYmal-D: paper |
|---|---|---|---|---|
| return at 10.5M | 9.96 +- 0.96 | 12.11 +- 0.63 | 7.61 +- 1.20 | 11.17 +- 0.49 |
| return at 30.5M | 17.19 +- 0.20 | 16.88 +- 0.60 | 18.19 +- 0.32 | 17.72 +- 0.42 |
| final (50M) | 18.28 +- 0.62 | 18.24 +- 0.36 (t 0.1) | 19.39 +- 0.06 | 18.73 +- 0.24 (t 5.9) |
| mean return 5-50M | 14.94 | 15.38 (t -0.9) | 15.00 | 15.75 (t -4.1) |

Reading: on the quadrupeds the combo learns more slowly early (behind at 10-15M on both robots), then matches
FlashSAC's final return on ANYmal-C and exceeds it on ANYmal-D. Unlike G1, there is no early-learning gain.

Caveat: the baseline here is the paper's published curves (different hardware, first eval differs: -11.6 vs -2.8
at step 0), not our own FlashSAC runs on ANYmal.
