"""Write warning-quality metrics for one safety_critic_trace.npz file."""

import argparse
import json
from pathlib import Path

import numpy as np

from opengigaflow.ocean.evaluation_utils.safety_critic_metrics import (
    DEFAULT_BOOTSTRAP_COUNT,
    analyze_trace,
)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("trace_path", type=Path)
    parser.add_argument("--bootstrap-count", type=int, default=DEFAULT_BOOTSTRAP_COUNT)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    if args.bootstrap_count < 1:
        parser.error("--bootstrap-count must be positive")

    with np.load(args.trace_path) as trace:
        report = analyze_trace(trace, bootstrap_count=args.bootstrap_count)
    output_path = args.output or args.trace_path.with_name("safety_critic_report.json")
    output_path.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
    print(f"Wrote {output_path}")


if __name__ == "__main__":
    main()
