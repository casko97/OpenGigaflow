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
        future = test["future_active_hazard"]
        close_conflicts = test["close_conflict_entries"]
        label = args.labels[report_idx] if args.labels is not None else _default_label(report_path)
        rows.append(
            (
                label,
                f"{calibration['threshold']:.3f}",
                _percent(test["alert_rate"]),
                _percent(test["current_active_hazard"]["alert_recall"]),
                _percent(future["alert_precision"]),
                _percent(future["alert_recall"]),
                str(close_conflicts["event_count"]),
                _percent(close_conflicts["event_warning_recall"]),
            )
        )

    headers = ("critic", "tau", "test alerts", "active recall", "future precision", "future recall", "conflicts", "1.5 s warning")
    widths = [len(header) for header in headers]
    for row in rows:
        widths = [max(width, len(value)) for width, value in zip(widths, row, strict=True)]
    print(" | ".join(header.ljust(width) for header, width in zip(headers, widths, strict=True)))
    print(" | ".join("-" * width for width in widths))
    for row in rows:
        print(" | ".join(value.ljust(width) for value, width in zip(row, widths, strict=True)))


if __name__ == "__main__":
    main()
