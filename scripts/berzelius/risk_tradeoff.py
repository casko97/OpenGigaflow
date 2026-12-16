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
CONTROL_COLOR, PENALTY_COLOR, NO_PENALTY_COLOR = "#52514e", "#257de0", "#f47230"
BASELINE_COLOR, CONTACT_COLOR = "#00b894", "#4a3aa7"
# run-name prefix before the seed, label, color, marker, label offset in points
RUN_GROUPS = (
    ("risk_baseline_pretrained_2b_s", "Control", CONTROL_COLOR, "s", (-10, 10)),
    ("risk_fixed_state_value_pretrained_2b_w10_s", "Penalty kept, limit 0.083", PENALTY_COLOR, "o", (10, 8)),
    ("risk_fixed_state_value_pretrained_2b_w10_l065_s", "Penalty kept, limit 0.065", PENALTY_COLOR, "o", (10, -14)),
    ("risk_fixed_state_value_pretrained_2b_w10_l050_s", "Penalty kept, limit 0.05", PENALTY_COLOR, "o", (10, -14)),
    (
        "risk_fixed_state_value_nohazard_pretrained_2b_w10_l065_s",
        "No penalty, limit 0.065",
        NO_PENALTY_COLOR,
        "D",
        (10, -13),
    ),
    (
        "risk_fixed_state_value_nohazard_pretrained_2b_separate_s",
        "No penalty, separate limits",
        NO_PENALTY_COLOR,
        "^",
        (12, -4),
    ),
    (
        "risk_fixed_state_value_nohazard_pretrained_2b_separate_crash07_s",
        "Separate, crash lambda from 0.7",
        NO_PENALTY_COLOR,
        "v",
        (8, 8),
    ),
    (
        "risk_fixed_action_value_pretrained_2b_w10_l065_s",
        "Penalty kept, action-value critic",
        PENALTY_COLOR,
        "X",
        (10, 8),
    ),
    (
        "risk_fixed_state_value_pretrained_2b_w10_contact030_s",
        "Contact score, limit 0.030",
        CONTACT_COLOR,
        "o",
        (10, 8),
    ),
    (
        "risk_fixed_state_value_pretrained_2b_w10_contact022_s",
        "Contact score, limit 0.022",
        CONTACT_COLOR,
        "o",
        (10, 8),
    ),
    (
        "risk_fixed_state_value_pretrained_2b_w10_contact016_s",
        "Contact score, limit 0.016",
        CONTACT_COLOR,
        "o",
        (10, 8),
    ),
    ("risk_baseline_pretrained_2b_penalty2_s", "Crash penalty x2", BASELINE_COLOR, "s", (10, -4)),
    ("risk_baseline_pretrained_2b_penalty4_s", "Crash penalty x4", BASELINE_COLOR, "s", (10, -4)),
    ("risk_baseline_pretrained_2b_penalty8_s", "Crash penalty x8", BASELINE_COLOR, "s", (10, -4)),
    ("risk_baseline_pretrained_2b_nearmiss003_s", "Near-miss penalty 0.03/s", BASELINE_COLOR, "P", (10, -4)),
    ("risk_baseline_pretrained_2b_nearmiss01_s", "Near-miss penalty 0.1/s", BASELINE_COLOR, "P", (10, -4)),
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


def main(experiments_dir, output_path):
    figure, axes = plt.subplots(figsize=(7.2, 4.8), dpi=200)
    plotted_group_count = 0
    for run_prefix, label, color, marker, label_offset in RUN_GROUPS:
        results = seed_results(experiments_dir, run_prefix)
        if not results:
            print(f"no disturbed eval yet: {label}")
            continue
        plotted_group_count += 1
        goals, collisions = zip(*results)
        mean_goals, mean_collisions = statistics.mean(goals), statistics.mean(collisions)
        print(f"{label}: {len(results)} seeds, goals {mean_goals:.3f}, collisions {mean_collisions:.3f}%")
        if len(results) > 1:
            axes.scatter(goals, collisions, s=22, color=color, marker=marker, alpha=0.4, linewidths=0)
        axes.scatter(
            mean_goals, mean_collisions, s=90, color=color, marker=marker, edgecolors="white", linewidths=1.5, zorder=3
        )
        seed_text = "1 seed" if len(results) == 1 else f"{len(results)} seeds"
        axes.annotate(
            f"{label} ({seed_text})",
            (mean_goals, mean_collisions),
            xytext=label_offset,
            textcoords="offset points",
            ha="left" if label_offset[0] > 0 else "right",
            fontsize=8.5,
            color=INK,
        )
    if plotted_group_count == 0:
        sys.exit(f"no disturbed evals under {experiments_dir}")
    axes.set_xlabel("Goals reached per car (further right is better)", color=MUTED_INK)
    axes.set_ylabel("Cars that collide, % (lower is better)", color=MUTED_INK)
    axes.set_title("Safety against progress, disturbed eval", loc="left", fontsize=11, color=INK)
    axes.margins(x=0.2, y=0.15)
    axes.grid(color=GRID, linewidth=0.8)
    axes.set_axisbelow(True)
    axes.tick_params(colors=MUTED_INK, length=0)
    axes.spines[:].set_visible(False)
    figure.text(
        0.01, 0.01, "Large markers: mean over seeds. Small markers: single seeds.", fontsize=7.5, color=MUTED_INK
    )
    figure.tight_layout(rect=(0, 0.03, 1, 1))
    figure.savefig(output_path)


if __name__ == "__main__":
    if len(sys.argv) != 3:
        sys.exit(__doc__)
    main(sys.argv[1], sys.argv[2])
