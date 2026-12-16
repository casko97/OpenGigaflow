"""Collisions against goals reached in the disturbed eval: python scripts/berzelius/risk_tradeoff.py <experiments> <out.png>"""

import glob
import json
import os
import statistics
import sys

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

INK, MUTED_INK, GRID = "#0b0b0b", "#52514e", "#e1e0d9"
CONTROL_PREFIX = "risk_baseline_pretrained_2b_s"
CRITIC_PREFIX = "risk_fixed_state_value_pretrained_2b_w10_"
NO_PENALTY_PREFIX = "risk_fixed_state_value_nohazard_pretrained_2b_"
# method, color, marker, joined by a line from the control, ((run-name prefix before the seed, point label, offset), ...)
METHODS = (
    ("Control", "#52514e", "s", False, ((CONTROL_PREFIX, "control", (-12, 8)),)),
    (
        "Critic",
        "#257de0",
        "o",
        True,
        (
            (f"{CRITIC_PREFIX}s", "0.083", (9, -4)),
            (f"{CRITIC_PREFIX}l065_s", "0.065", (10, -12)),
            (f"{CRITIC_PREFIX}l050_s", "0.05", (10, 2)),
        ),
    ),
    (
        "Critic, new near-miss score",
        "#4a3aa7",
        "o",
        True,
        tuple((f"{CRITIC_PREFIX}contact{limit}_s", f"0.{limit}", (10, -14)) for limit in ("030", "022", "016")),
    ),
    (
        "Action-value critic",
        "#257de0",
        "X",
        False,
        (("risk_fixed_action_value_pretrained_2b_w10_l065_s", "0.065", (10, 8)),),
    ),
    (
        "Critic, no crash penalty",
        "#f47230",
        "D",
        False,
        (
            (f"{NO_PENALTY_PREFIX}w10_l065_s", "0.065", (12, -17)),
            (f"{NO_PENALTY_PREFIX}separate_s", "separate limits", (-9, -4)),
            (f"{NO_PENALTY_PREFIX}separate_crash07_s", "separate, λ 0.7", (-9, -4)),
        ),
    ),
    (
        "No critic, larger crash penalty",
        "#00b894",
        "s",
        True,
        (
            ("risk_baseline_pretrained_2b_penalty2_s", "×2", (-4, -18)),
            ("risk_baseline_pretrained_2b_penalty4_s", "×4", (-4, -18)),
            ("risk_baseline_pretrained_2b_penalty8_s", "×8", (-10, 6)),
        ),
    ),
    (
        "No critic, near-miss penalty",
        "#f2a600",
        "P",
        True,
        (
            ("risk_baseline_pretrained_2b_nearmiss003_s", "0.03/s", (-10, 6)),
            ("risk_baseline_pretrained_2b_nearmiss01_s", "0.1/s", (-9, -4)),
        ),
    ),
    (
        "No critic, new near-miss penalty",
        "#ee7fac",
        "^",
        False,
        (
            ("risk_baseline_pretrained_2b_nearmiss_contact007_s", "0.07/s", (-9, -4)),
            ("risk_baseline_pretrained_2b_penalty2_nearmiss_contact007_s", "×2 + 0.07/s", (-9, -4)),
        ),
    ),
)
EVAL_PATTERN = "eval/selfplay_fast_*/disturbed_1000/evaluation_summary.json"


def seed_results(experiments_dir, run_prefix):
    """(goals reached, collisions in percent) of every seed with a disturbed eval."""
    results = []
    for path in sorted(glob.glob(os.path.join(experiments_dir, f"{run_prefix}[0-9]", EVAL_PATTERN))):
        with open(path) as summary_file:
            metrics = json.load(summary_file)["metrics_mean"]
        results.append((metrics["num_goals_reached"], 100.0 * metrics["collision_rate"]))
    return results


def plot_method(axes, experiments_dir, method, control_point):
    """Draw one method's seeds, means and labels; returns its mean points."""
    name, color, marker, joined, run_groups = method
    mean_points = []
    for run_prefix, label, label_offset in run_groups:
        results = seed_results(experiments_dir, run_prefix)
        if not results:
            print(f"no disturbed eval yet: {name} {label}")
            continue
        goals, collisions = zip(*results)
        mean_point = (statistics.mean(goals), statistics.mean(collisions))
        mean_points.append(mean_point)
        print(f"{name} {label}: {len(results)} seeds, goals {mean_point[0]:.3f}, collisions {mean_point[1]:.3f}%")
        if len(results) > 1:
            axes.scatter(goals, collisions, s=20, color=color, marker=marker, alpha=0.4, linewidths=0)
        axes.annotate(
            label,
            mean_point,
            xytext=label_offset,
            textcoords="offset points",
            ha="left" if label_offset[0] > 0 else "right",
            fontsize=8.5,
            color=INK,
            zorder=4,
        )
    if not mean_points:
        return mean_points
    axes.scatter(
        *zip(*mean_points), s=80, color=color, marker=marker, edgecolors="white", linewidths=1.5, zorder=3, label=name
    )
    if joined and control_point:
        axes.plot(*zip(control_point, *mean_points), color=color, linewidth=1.5, alpha=0.6, zorder=2)
    return mean_points


def main(experiments_dir, output_path):
    figure, axes = plt.subplots(figsize=(7.2, 5.0), dpi=200)
    control_point = None
    for method in METHODS:
        mean_points = plot_method(axes, experiments_dir, method, control_point)
        if method[0] == "Control" and mean_points:
            control_point = mean_points[0]
    if not axes.collections:
        sys.exit(f"no disturbed evals under {experiments_dir}")
    axes.set_xlabel("Goals reached per car (further right is better)", color=MUTED_INK)
    axes.set_ylabel("Cars that collide, % (lower is better)", color=MUTED_INK)
    axes.set_title("Safety against progress, disturbed eval", loc="left", fontsize=11, color=INK)
    axes.margins(x=0.1, y=0.1)
    axes.grid(color=GRID, linewidth=0.8)
    axes.set_axisbelow(True)
    axes.tick_params(colors=MUTED_INK, length=0)
    axes.spines[:].set_visible(False)
    axes.legend(loc="upper left", fontsize=8.5, frameon=True, facecolor="white", edgecolor="none", labelcolor=INK)
    figure.text(
        0.01,
        0.01,
        "Numbers on critic points are risk limits. Small markers are single seeds; points without them are one seed.",
        fontsize=7.5,
        color=MUTED_INK,
    )
    figure.tight_layout(rect=(0, 0.03, 1, 1))
    figure.savefig(output_path)


if __name__ == "__main__":
    if len(sys.argv) != 3:
        sys.exit(__doc__)
    main(sys.argv[1], sys.argv[2])
