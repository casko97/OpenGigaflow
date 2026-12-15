"""Side-by-side summary of risk-plan runs from their tensorboard logs: python scripts/berzelius/risk_summary.py <dir>..."""

import glob
import math
import os
import sys

from tensorboard.backend.event_processing.event_accumulator import EventAccumulator

# the first logs include torch.compile and env start-up, so throughput averages skip them
WARMUP_FRACTION = 0.2
TAIL_FRACTION = 0.1
SUMMARY_TAGS = (
    "SPS",
    "environment/score",
    "environment/collision_rate",
    "environment/offroad_rate",
    "environment/episode_return",
    "losses/risk_estimate",
    "losses/risk_latent_cost_rate",
    "losses/risk_transient_cost_rate",
    "losses/risk_lambda",
    "losses/risk_threshold",
    "losses/risk_collision_rate",
    "losses/risk_crash_lambda",
    "losses/risk_crash_limit",
    "losses/risk_near_miss_estimate",
    "losses/risk_critic_explained_variance_latent",
    "losses/risk_critic_explained_variance_transient",
    "losses/explained_variance",
)


def run_directories(paths):
    """Every folder below the given paths that holds tensorboard event files, sorted."""
    event_files = []
    for path in paths:
        event_files += glob.glob(os.path.join(path, "**", "events.out.tfevents.*"), recursive=True)
    return sorted({os.path.dirname(event_file) for event_file in event_files})


def summarize_tag(values, tag):
    if not values:
        return None
    if tag == "SPS":
        steady_values = values[int(len(values) * WARMUP_FRACTION) :] or values
        return sum(steady_values) / len(steady_values)
    tail_values = values[-max(1, int(len(values) * TAIL_FRACTION)) :]
    finite_values = [value for value in tail_values if math.isfinite(value)]
    return sum(finite_values) / len(finite_values) if finite_values else float("nan")


def main(paths):
    directories = run_directories(paths)
    if not directories:
        sys.exit(f"no tensorboard event files under {' '.join(paths)}")
    print(f"SPS: mean after the first {WARMUP_FRACTION:.0%} of logs; others: mean of the last {TAIL_FRACTION:.0%}")
    for directory in directories:
        accumulator = EventAccumulator(directory, size_guidance={"scalars": 0})
        accumulator.Reload()
        scalar_tags = set(accumulator.Tags()["scalars"])
        steps = [event.step for event in accumulator.Scalars("SPS")] if "SPS" in scalar_tags else []
        print(f"\n{directory}  ({len(steps)} logs, last agent step {steps[-1] if steps else 'none'})")
        for tag in SUMMARY_TAGS:
            if tag not in scalar_tags:
                continue
            summary = summarize_tag([event.value for event in accumulator.Scalars(tag)], tag)
            print(f"  {tag:<52} {summary:.5g}")


if __name__ == "__main__":
    if len(sys.argv) < 2:
        sys.exit(__doc__)
    main(sys.argv[1:])
