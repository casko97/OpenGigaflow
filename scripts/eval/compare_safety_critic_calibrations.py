"""Compare scene-level fixed-threshold results from safety-critic report JSON files."""

import argparse
import json
from pathlib import Path


def _default_label(report_path):
    return report_path.parents[3].name


def _percent(value):
    return f"{100.0 * value:.1f}%" if value is not None else "—"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("report_paths", nargs="+", type=Path)
    parser.add_argument("--labels", nargs="+")
    parser.add_argument("--horizon-seconds", default="1.5", help="warning horizon key in the report, e.g. 1.5")
    args = parser.parse_args()
    if args.labels is not None and len(args.labels) != len(args.report_paths):
        parser.error("--labels must provide one label per report path")

    rows = []
    for report_idx, report_path in enumerate(args.report_paths):
        report = json.loads(report_path.read_text())
        calibration = report.get("fixed_threshold_calibration")
        if calibration is None:
            parser.error(f"{report_path} has no fixed_threshold_calibration section")
        test = calibration["test"]
        test_events = test["events"]
        if args.horizon_seconds not in test_events["any_cost"]:
            parser.error(f"{report_path} has no {args.horizon_seconds} s warning horizon")
        any_cost = test_events["any_cost"][args.horizon_seconds]
        collision = test_events["collision"][args.horizon_seconds]
        close_conflict = test_events["close_conflict_entry"][args.horizon_seconds]
        label = args.labels[report_idx] if args.labels is not None else _default_label(report_path)
        rows.append(
            (
                label,
                f"{test['threshold']:.4f}",
                _percent(any_cost["alert_rate"]),
                _percent(any_cost["precision"]),
                _percent(any_cost["recall"]),
                str(collision["event_count"]),
                _percent(collision["event_warning_recall"]),
                str(close_conflict["event_count"]),
                _percent(close_conflict["event_warning_recall"]),
            )
        )

    headers = (
        "critic",
        "tau",
        "test alerts",
        "cost precision",
        "cost recall",
        "collisions",
        "collision warned",
        "conflicts",
        "conflict warned",
    )
    widths = [len(header) for header in headers]
    for row in rows:
        widths = [max(width, len(value)) for width, value in zip(widths, row, strict=True)]
    print(" | ".join(header.ljust(width) for header, width in zip(headers, widths, strict=True)))
    print(" | ".join("-" * width for width in widths))
    for row in rows:
        print(" | ".join(value.ljust(width) for value, width in zip(row, widths, strict=True)))


if __name__ == "__main__":
    main()
