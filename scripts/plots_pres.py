"""
Figures for the final presentation, written to results/plots_pres/ (one folder per section).

usage: python scripts/plots_pres.py [--nish results/nish] [--shiyu results/shiyu] [--out_dir results/plots_pres]

Reuses the plotting functions of scripts/plot_results.py, so every method keeps its color, marker and label.

    1_baseline/
        paper_vs_baseline.png       our FlashSAC baseline vs. the paper (reimplementation check)
    2_headlines/                    Baseline, Online + 1 wide critic, Online + 1 wide critic + asym. critic
        return_vs_steps.png         eval return vs. environment steps
        td_error_vs_steps.png       critic TD error vs. steps (log scale)
        td_ratio_vs_steps.png       the same TD error divided by the baseline's
        asym_gain.png               step-AUC of each critic design with and without the asymmetric critic
    3_efficiency/
        time_breakdown.png          where the wall-clock goes (symmetric runs, seeds 1000/2000, same instance)
        param_counts.png / .csv     trainable critic parameters per method, highest to lowest
        auc_steps.png / .csv        step-AUC of all 9 methods, best (top) to worst by mean % vs. baseline
        return_vs_wall_time.png     eval return vs. wall-clock time, symmetric runs (AWS L40S)
        return_vs_wall_time_asym.png  the same for the asymmetric runs (RTX 4090 lab machine)
    4_all/
        return_vs_steps.png         eval return vs. steps, all 9 methods
        final_return.png            final return (50M steps) of all 9 methods

The asymmetric runs (results/shiyu) ran on a different machine, with the replay buffer on the CPU on 3 of 4 tasks, so
they appear only in step-based figures next to the AWS runs; their wall-clock figure is separate and has no baseline.
"""

import argparse
import csv
import os
import sys

import matplotlib.pyplot as plt
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import plot_results as pr  # noqa: E402

SYM = ["baseline", "crossq", "crossq_1q", "crossq_1q_w360", "baseline_1q", "baseline_1q_w360"]
ASYM = ["baseline_asym", "crossq_1q_asym", "crossq_1q_w360_asym"]
HEADLINE = ["baseline", "crossq_1q_w360", "crossq_1q_w360_asym"]
STEPS = "Environment steps (millions)"
ASYM_NOTE = "RTX 4090 lab machine: not comparable with the AWS runs"


def only(runs: dict, methods: list[str]) -> dict:
    return {k: v for k, v in runs.items() if k[0] in methods}


def save_curves(dirs: list[str], methods: list[str], y_key: str, x_key: str, y_label: str, title: str, out: str,
                **kw) -> None:
    runs = only(pr.load(dirs, y_key, x_key), methods)
    pr.plot(runs, kw.pop("x_label", STEPS), y_label, title, out, **kw)


def dot_rows(dirs: list[str], methods: list[str]) -> list[dict]:
    """Final return per method and task, in the row format of pr.plot_auc (auc_steps* keys hold the final return)."""
    runs = only(pr.load(dirs, "avg_return", "env_step"), methods)
    rows = []
    for task in pr.TASK_ORDER:
        for method in sorted({m for m, t in runs if t == task}, key=pr.method_sort_key):
            v = [float(r["y"][-1]) for r in runs[(method, task)]]
            rows.append({"method": method, "task": task, "seeds": len(v), "auc_steps": float(np.mean(v)),
                         "auc_steps_seeds": v})
    for row in rows:
        base = next(b for b in rows if b["task"] == row["task"] and b["method"] == "baseline")
        row["auc_steps_vs_baseline_pct"] = 100 * (row["auc_steps"] / base["auc_steps"] - 1)
    return rows


def best_first(rows: list[dict]) -> list[str]:
    """Methods ordered by their mean % vs. baseline over the tasks, highest first."""
    pct: dict[str, list[float]] = {}
    for r in rows:
        pct.setdefault(r["method"], []).append(r["auc_steps_vs_baseline_pct"])
    return sorted(pct, key=lambda m: -float(np.mean(pct[m])))


# (observation dim, action dim) per task; the critic's input is obs + action, and obs twice + action with the asymmetric
# critic (the noise-free copy). Checked against the saved checkpoints: param_count() matches them exactly.
DIMS = {"Flat-G1": (123, 37), "Rough-G1": (310, 37), "Flat-H1": (69, 19), "Rough-H1": (256, 19)}
CRITIC = {  # method -> (number of critics, hidden width, asymmetric)
    "baseline": (2, 256, False), "crossq": (2, 256, False), "crossq_1q": (1, 256, False),
    "crossq_1q_w360": (1, 360, False), "baseline_1q": (1, 256, False), "baseline_1q_w360": (1, 360, False),
    "baseline_asym": (2, 256, True), "crossq_1q_asym": (1, 256, True), "crossq_1q_w360_asym": (1, 360, True),
}


def param_count(task: str, method: str) -> int:
    """Trainable critic parameters (the target network is a frozen copy and not counted). Per critic: input BatchNorm
    (2D) + embedder (D·h) + 2 residual blocks (4h expansion, 2 BatchNorms each: 16h² + 20h) + RMSNorm (h) + 101-bin
    head (101h + 101) = 16h² + (D + 122)h + 2D + 101."""
    obs, act = DIMS[task]
    n, h, asym = CRITIC[method]
    D = obs * (2 if asym else 1) + act
    return n * (16 * h * h + (D + 122) * h + 2 * D + 101)


def plot_param_counts(out: str) -> None:
    """Horizontal bars, highest to lowest: mean over the 4 tasks, with the per-task range. Baseline in bold."""
    counts = {m: [param_count(t, m) for t in pr.TASK_ORDER] for m in CRITIC}
    methods = sorted(counts, key=lambda m: (-np.mean(counts[m]), pr.method_sort_key(m)))
    with open(out.replace(".png", ".csv"), "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["method", "label"] + pr.TASK_ORDER + ["mean"])
        for m in methods:
            w.writerow([m, pr.label(m)] + counts[m] + [round(float(np.mean(counts[m])))])
    fig, ax = plt.subplots(figsize=(9.5, 0.5 * len(methods) + 1.6), facecolor=pr.SURFACE)
    pr.style_axis(ax, "x")
    for k, m in enumerate(methods):
        y, v = len(methods) - 1 - k, np.array(counts[m]) / 1e6
        color, _ = pr.style(m)
        hollow = pr.is_asym(m)
        ax.barh(y, v.mean(), height=0.62, color=pr.SURFACE if hollow else color, edgecolor=color,
                linewidth=2 if hollow else 0, zorder=2)
        bold = "bold" if m == "baseline" else "normal"
        ax.annotate(f"{v.mean():.2f}M  ({v.min():.2f}–{v.max():.2f}M)", xy=(v.mean(), y), xytext=(6, 0),
                    textcoords="offset points", va="center", fontsize=9, color=pr.TEXT if bold == "bold" else pr.TEXT_2,
                    fontweight=bold)
    ax.set_yticks(range(len(methods)))
    ax.set_yticklabels([pr.label(m) for m in reversed(methods)], fontsize=10, color=pr.TEXT)
    for tick, m in zip(ax.get_yticklabels(), reversed(methods)):
        tick.set_fontweight("bold" if m == "baseline" else "normal")
    ax.set_xlim(0, max(np.mean(c) for c in counts.values()) / 1e6 * 1.3)
    ax.set_xlabel("Trainable critic parameters (millions)", color=pr.TEXT_2, fontsize=9)
    fig.suptitle("Critic size per method (mean over the 4 tasks, range in brackets)", color=pr.TEXT, fontsize=12,
                 x=0.01, y=0.99, ha="left", fontweight="bold")
    ax.set_title("Target network not counted (frozen copy). The actor is the same for every method: 0.28–0.31M.",
                 color=pr.TEXT_2, fontsize=9, loc="left")
    fig.tight_layout(rect=(0, 0, 1, 0.97))
    fig.savefig(out, dpi=160, bbox_inches="tight", facecolor=pr.SURFACE)
    plt.close(fig)
    print(f"saved {out}")
    print(f"saved {out.replace('.png', '.csv')}")


def plot_asym_gain(rows: list[dict], out: str) -> None:
    """Dumbbell per task: each critic design's step-AUC without (filled) and with (hollow) the asymmetric critic."""
    pairs = [("baseline", "baseline_asym"), ("crossq_1q", "crossq_1q_asym"), ("crossq_1q_w360", "crossq_1q_w360_asym")]
    tasks = [t for t in pr.TASK_ORDER if any(r["task"] == t for r in rows)]
    val = {(r["method"], r["task"]): r["auc_steps"] for r in rows}
    fig, axes = plt.subplots(1, len(tasks), figsize=(3.6 * len(tasks), 0.55 * len(pairs) + 1.9), squeeze=False,
                             facecolor=pr.SURFACE)
    for j, task in enumerate(tasks):
        ax = axes[0, j]
        pr.style_axis(ax, "x")
        for k, (sym, asym) in enumerate(pairs):
            if (sym, task) not in val or (asym, task) not in val:
                continue
            color, marker = pr.style(sym)
            y, a, b = len(pairs) - 1 - k, val[(sym, task)], val[(asym, task)]
            size = 70 * pr.MARKER_SCALE.get(marker, 1) ** 2
            ax.plot([a, b], [y, y], color=color, lw=2, alpha=0.5, zorder=2)
            ax.scatter([a], [y], s=size, marker=marker, color=color, edgecolors=pr.SURFACE, linewidths=1.5, zorder=3)
            ax.scatter([b], [y], s=size, marker=marker, facecolors=pr.SURFACE, edgecolors=color, linewidths=1.8,
                       zorder=3)
            ax.annotate(f"{100 * (b / a - 1):+.1f}%", xy=((a + b) / 2, y), xytext=(0, 8), textcoords="offset points",
                        ha="center", fontsize=8.5, color=pr.TEXT_2)
        ax.set_yticks(range(len(pairs)))
        ax.set_yticklabels([pr.label(s) for s, _ in reversed(pairs)] if j == 0 else [], fontsize=9, color=pr.TEXT)
        ax.set_ylim(-0.6, len(pairs) - 0.3)
        ax.set_title(task, color=pr.TEXT, fontsize=10.5, loc="left", fontweight="bold")
        lo, hi = ax.get_xlim()
        ax.set_xlim(lo - 0.1 * (hi - lo), hi + 0.1 * (hi - lo))
    fig.suptitle("Adding the asymmetric critic: step-AUC without (filled) and with (hollow), mean of 3 seeds",
                 color=pr.TEXT, fontsize=12, x=0.01, ha="left", fontweight="bold")
    fig.tight_layout(rect=(0, 0, 1, 0.94))
    fig.savefig(out, dpi=160, bbox_inches="tight", facecolor=pr.SURFACE)
    plt.close(fig)
    print(f"saved {out}")


def plot_final_return(rows: list[dict], out: str) -> None:
    """pr.plot_auc's dot plot, with the final return in place of the AUC."""
    pr.plot_auc(rows, None, out, what="Final eval return after 50M steps", steps_title="Last evaluation (50M steps)")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--nish", default="results/nish", help="symmetric runs (AWS)")
    parser.add_argument("--shiyu", default="results/shiyu", help="asymmetric-critic runs (lab machine)")
    parser.add_argument("--out_dir", default="results/plots_pres")
    args = parser.parse_args()
    both = [args.shiyu, args.nish]
    d = {s: os.path.join(args.out_dir, s) for s in ("1_baseline", "2_headlines", "3_efficiency", "4_all")}
    for path in d.values():
        os.makedirs(path, exist_ok=True)

    # 1. baseline reimplementation
    ours = pr.load([args.nish], "avg_return", "env_step")
    paper = pr.load_paper(pr.PAPER_CSV)
    pr.plot_paper(pr.paper_comparison(ours, paper, "baseline"), ours, paper, "baseline",
                  os.path.join(d["1_baseline"], "paper_vs_baseline.png"))

    # 2. headlines
    save_curves(both, HEADLINE, "avg_return", "env_step", "Eval return", "Eval return vs. environment steps",
                os.path.join(d["2_headlines"], "return_vs_steps.png"))
    save_curves(both, HEADLINE, "critic/td_abs", "env_step", "Critic TD error |E[Q] − E[target]| (log)",
                "Critic TD error vs. environment steps", os.path.join(d["2_headlines"], "td_error_vs_steps.png"),
                log_y=True, note="normalized-reward units")
    td = only(pr.load(both, "critic/td_abs", "env_step"), HEADLINE)
    pr.plot(pr.ratio_to_baseline(td), STEPS, "TD error ÷ baseline's mean TD error", "Critic TD error relative to the "
            "baseline", os.path.join(d["2_headlines"], "td_ratio_vs_steps.png"),
            note="below 1 = lower error than the baseline; 5-interval rolling mean")
    auc_rows = pr.auc_table(both, "wall_time", SYM + ASYM)
    plot_asym_gain(auc_rows, os.path.join(d["2_headlines"], "asym_gain.png"))

    # 3. efficiency
    timing = pr.load_timing([args.nish], SYM, ["seed1000", "seed2000"])
    pr.plot_time_breakdown(timing, "seeds 1000, 2000", os.path.join(d["3_efficiency"], "time_breakdown.png"))
    plot_param_counts(os.path.join(d["3_efficiency"], "param_counts.png"))
    pr.write_auc_csv(auc_rows, os.path.join(d["3_efficiency"], "auc_steps.csv"), steps_only=True)
    pr.plot_auc(auc_rows, None, os.path.join(d["3_efficiency"], "auc_steps.png"), order=best_first(auc_rows),
                steps_title="Mean return over 0–50M steps (best to worst: mean % vs. baseline over the 4 tasks)")
    save_curves([args.nish], SYM, "avg_return", "wall_time", "Eval return", "Eval return vs. wall-clock time",
                os.path.join(d["3_efficiency"], "return_vs_wall_time.png"), x_label="Wall-clock time (minutes)",
                x_in_label="min", note="AWS L40S")
    save_curves([args.shiyu], ASYM, "avg_return", "wall_time", "Eval return",
                "Eval return vs. wall-clock time, asymmetric critic",
                os.path.join(d["3_efficiency"], "return_vs_wall_time_asym.png"), x_label="Wall-clock time (minutes)",
                x_in_label="min", note=ASYM_NOTE)

    # 4. all runs
    save_curves(both, SYM + ASYM, "avg_return", "env_step", "Eval return", "Eval return vs. environment steps",
                os.path.join(d["4_all"], "return_vs_steps.png"))
    final = dot_rows(both, SYM + ASYM)
    plot_final_return(final, os.path.join(d["4_all"], "final_return.png"))
    with open(os.path.join(d["4_all"], "final_return.csv"), "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["method", "task", "seeds", "final_return", "final_return_sd", "vs_baseline_pct", "per_seed"])
        for r in final:
            v = r["auc_steps_seeds"]
            w.writerow([r["method"], r["task"], r["seeds"], round(r["auc_steps"], 3),
                        round(float(np.std(v, ddof=1)), 3), round(r["auc_steps_vs_baseline_pct"], 2),
                        " ".join(f"{x:.3f}" for x in v)])
    print(f"saved {os.path.join(d['4_all'], 'final_return.csv')}")


if __name__ == "__main__":
    main()
