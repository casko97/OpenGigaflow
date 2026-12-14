"""Write warning-quality metrics for one safety_critic_trace.npz file."""

import argparse
import json
from pathlib import Path

import numpy as np

from opengigaflow.ocean.evaluation_utils.safety_critic_metrics import (
    analyze_trace,
    calibrate_active_hazard_threshold,
    evaluate_active_hazard_threshold,
)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("trace_path", type=Path)
    parser.add_argument("--dt-seconds", type=float, required=True)
    parser.add_argument("--horizon-seconds", type=float, default=1.5)
    parser.add_argument("--alert-rate", type=float, default=0.05)
    parser.add_argument("--risk-threshold", type=float)
    parser.add_argument("--calibration-scenarios", type=int)
    parser.add_argument("--scenario-length-steps", type=int)
    parser.add_argument("--agents-per-worker", type=int)
    parser.add_argument("--workers", type=int)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    if args.bootstrap_count < 1:
        parser.error("--bootstrap-count must be positive")

    with np.load(args.trace_path) as trace:
        report = analyze_trace(trace, args.dt_seconds, args.horizon_seconds, args.alert_rate)
        calibration_args = (args.scenario_length_steps, args.agents_per_worker, args.workers)
        if args.risk_threshold is not None and args.calibration_scenarios is not None:
            parser.error("--risk-threshold and --calibration-scenarios cannot be combined")
        if args.calibration_scenarios is not None:
            if any(value is None for value in calibration_args):
                parser.error(
                    "--calibration-scenarios requires --scenario-length-steps, --agents-per-worker, and --workers"
                )
            report["fixed_threshold_calibration"] = calibrate_active_hazard_threshold(
                trace,
                args.dt_seconds,
                args.scenario_length_steps,
                args.agents_per_worker,
                args.workers,
                args.calibration_scenarios,
                args.alert_rate,
                args.horizon_seconds,
            )
        elif args.risk_threshold is not None:
            if any(value is not None for value in calibration_args):
                parser.error("scene-layout arguments require --calibration-scenarios")
            report["fixed_threshold_evaluation"] = evaluate_active_hazard_threshold(
                trace, args.dt_seconds, args.risk_threshold, args.horizon_seconds
            )
        elif any(value is not None for value in calibration_args):
            parser.error("scene-layout arguments require --calibration-scenarios")
    output_path = args.output or args.trace_path.with_name("safety_critic_report.json")
    output_path.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
    print(f"Wrote {output_path}")


if __name__ == "__main__":
    main()
