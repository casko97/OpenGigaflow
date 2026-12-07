"""Write warning-quality metrics for one safety_critic_trace.npz file."""

import argparse
import json
from pathlib import Path

import numpy as np

from opengigaflow.ocean.evaluation_utils.safety_critic_metrics import analyze_trace


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("trace_path", type=Path)
    parser.add_argument("--dt-seconds", type=float, required=True)
    parser.add_argument("--horizon-seconds", type=float, default=1.5)
    parser.add_argument("--alert-rate", type=float, default=0.05)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()

    with np.load(args.trace_path) as trace:
        report = analyze_trace(trace, args.dt_seconds, args.horizon_seconds, args.alert_rate)
    output_path = args.output or args.trace_path.with_name("safety_critic_report.json")
    output_path.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
    print(f"Wrote {output_path}")


if __name__ == "__main__":
    main()
