# Shiyu's runs: asymmetric (privileged) critic

36 complete runs (50,000,896 steps each): 3 methods × 4 tasks × seeds 0, 1000, 2000. Each run folder holds
`metrics.csv` and `config.yaml`.

| Folder | Method | Command |
|---|---|---|
| `baseline_asym` | Asym. critic | `scripts/run_humanoid.sh baseline_asym --asym` (see the note below) |
| `crossq_1q_asym` | Online + 1 critic + asym. critic | `scripts/run_humanoid.sh crossq_1q_asym --asym agent.critic_target=online agent.critic_num_qs=1` |
| `crossq_1q_w360_asym` | Online + 1 wide critic + asym. critic | `scripts/run_humanoid.sh crossq_1q_w360_asym --asym agent.critic_target=online agent.critic_num_qs=1 agent.critic_hidden_dim=360` |

## How these runs differ from `results/nish`

- **Machine:** one RTX 4090 (24 GB) lab workstation, not an AWS L40S. Do not compare wall-clock time, update time or
  time-based AUC with `results/nish`; returns and step-based AUC compare directly.
- **Replay buffer:** `agent.buffer_device_type=cpu` on Flat-G1, Rough-G1 and Rough-H1 (the doubled buffer does not fit
  a 24 GB card); Flat-H1 keeps it on the GPU.
- **Launcher:** `uv run python` replaced by `python` (conda environment with the same package versions).
- **Code:** `crossq_1q_asym` and `crossq_1q_w360_asym` ran on branch `Nish` at `cb8e5ff` (11/26–11/27).
  `baseline_asym` ran earlier (11/23–11/24) as experiment `privcritic` on the `privileged-critic` branch (`65a9caf`
  for G1, the same change on top of `8f03d7f` for H1), i.e. before the merge into `Nish`: same settings, but with the
  torch.compile cache on and without the `block_type` key in `config.yaml`.
- One run (`crossq_1q_w360_asym`, Rough-H1, seed 2000) crashed at its first update with the known `cudagraph` error
  and was rerun; only the complete run is kept.

## Results

Final return after 50M steps, mean ± s.d. over 3 seeds. The rows without an asymmetric critic are from `results/nish`.

| Method | Flat-G1 | Rough-G1 | Flat-H1 | Rough-H1 |
|---|---|---|---|---|
| Baseline | 36.96 ± 0.49 | 40.04 ± 1.13 | 38.53 ± 0.15 | 27.60 ± 0.98 |
| **Baseline + asym. critic** | 38.30 ± 0.39 | 45.09 ± 0.54 | 40.04 ± 0.34 | 31.51 ± 0.26 |
| Online, 1 critic | 33.87 ± 0.64 | 40.11 ± 0.70 | 38.03 ± 0.27 | 28.28 ± 0.47 |
| **Online, 1 critic + asym. critic** | 35.17 ± 0.60 | 43.57 ± 0.26 | 39.05 ± 0.12 | 31.20 ± 0.56 |
| Online, 1 wide critic | 33.36 ± 0.22 | 41.55 ± 0.72 | 38.39 ± 0.48 | 28.07 ± 0.55 |
| **Online, 1 wide critic + asym. critic** | 35.57 ± 0.63 | 43.62 ± 0.47 | 39.13 ± 0.58 | 30.79 ± 1.33 |

- The asymmetric critic raises the final return of every method on every task, most on the rough tasks
  (+2.1 to +5.1) and less on the flat ones (+0.7 to +2.2).
- The asymmetric critic alone (target network and both critics kept) has the highest final return on all four tasks.
- With the asymmetric critic, the wide critic is within one s.d. of the 256-wide single critic on every task.

Step-based AUC (mean return over 0–50M steps) is in `plots/auc.csv`.

## Plots

    python scripts/plot_results.py --results_dir results/shiyu results/nish --out_dir results/shiyu/plots

`plots/` keeps only the step-based figures. The time-based outputs of the script (wall-clock return curves, update
time, time breakdown, the wall-clock half of `auc.png` and the `auc_time*` columns of `auc.csv`) were removed, because
they would mix the two machines.
