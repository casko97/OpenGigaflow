"""Write warning-quality metrics for one safety_critic_trace.npz file."""

import argparse
import json
from pathlib import Path

import numpy as np

from opengigaflow.ocean.evaluation_utils.safety_critic_metrics import (
    DEFAULT_BOOTSTRAP_COUNT,
    analyze_trace,
)

DEFAULT_CALIBRATION_ALERT_RATE = 0.05


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("trace_path", type=Path)
    parser.add_argument("--bootstrap-count", type=int, default=DEFAULT_BOOTSTRAP_COUNT)
    parser.add_argument("--risk-threshold", type=float, help="frozen safety_value threshold from a calibration run")
    parser.add_argument("--calibration-scenarios", type=int, help="fit the threshold on this many leading scenes")
    parser.add_argument("--calibration-alert-rate", type=float, default=DEFAULT_CALIBRATION_ALERT_RATE)
    parser.add_argument("--scenario-length-steps", type=int)
    parser.add_argument("--agents-per-worker", type=int)
    parser.add_argument("--workers", type=int)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    if args.bootstrap_count < 1:
        parser.error("--bootstrap-count must be positive")
    if args.risk_threshold is not None and args.calibration_scenarios is not None:
        parser.error("--risk-threshold and --calibration-scenarios cannot be combined")
    layout_args = (args.scenario_length_steps, args.agents_per_worker, args.workers)
    calibration = None
    if args.calibration_scenarios is not None:
        if any(value is None for value in layout_args):
            parser.error("--calibration-scenarios requires --scenario-length-steps, --agents-per-worker and --workers")
        calibration = {
            "scenario_count": args.calibration_scenarios,
            "scenario_length_steps": args.scenario_length_steps,
            "agents_per_worker": args.agents_per_worker,
            "worker_count": args.workers,
            "alert_rate": args.calibration_alert_rate,
        }
    elif any(value is not None for value in layout_args):
        parser.error("scene-layout arguments require --calibration-scenarios")

    with np.load(args.trace_path) as trace:
        report = analyze_trace(
            trace, bootstrap_count=args.bootstrap_count, risk_threshold=args.risk_threshold, calibration=calibration
        )
    output_path = args.output or args.trace_path.with_name("safety_critic_report.json")
    output_path.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
    print(f"Wrote {output_path}")


if __name__ == "__main__":
    main()
