"""Threshold-free warning metrics for a safety-critic evaluation trace."""

import math

import numpy as np


def future_safety_labels(safety_costs, agent_ids, step_indices, terminals, truncations, horizon_steps):
    """Mark rows followed by a positive cost within the same agent episode and horizon."""
    if horizon_steps < 1:
        raise ValueError("horizon_steps must be at least one")

    labels = np.zeros(len(safety_costs), dtype=np.bool_)
    for agent_id in np.unique(agent_ids):
        agent_rows = np.flatnonzero(agent_ids == agent_id)
        agent_rows = agent_rows[np.argsort(step_indices[agent_rows], kind="stable")]
        episode_start = 0
        for row_idx, row in enumerate(agent_rows):
            if not (terminals[row] or truncations[row]):
                continue
            _label_episode_window(safety_costs, agent_rows[episode_start : row_idx + 1], horizon_steps, labels)
            episode_start = row_idx + 1
        _label_episode_window(safety_costs, agent_rows[episode_start:], horizon_steps, labels)
    return labels


def _label_episode_window(safety_costs, episode_rows, horizon_steps, labels):
    if len(episode_rows) == 0:
        return
    positive_costs = safety_costs[episode_rows] > 0.0
    cumulative_costs = np.concatenate(([0], np.cumsum(positive_costs, dtype=np.int64)))
    end_indices = np.minimum(np.arange(len(episode_rows)) + horizon_steps, len(episode_rows))
    labels[episode_rows] = cumulative_costs[end_indices] > cumulative_costs[: len(episode_rows)]


def binary_ranking_metrics(predictions, labels, alert_rate):
    """Return ranking metrics and one descriptive, fixed-alert-rate operating point."""
    if not 0.0 < alert_rate <= 1.0:
        raise ValueError("alert_rate must be in (0, 1]")
    positive_count = int(labels.sum())
    total_count = len(labels)
    negative_count = total_count - positive_count
    if total_count == 0:
        raise ValueError("trace contains no transitions")

    ranked_indices = np.argsort(-predictions, kind="stable")
    ranked_labels = labels[ranked_indices]
    alert_count = max(1, math.ceil(total_count * alert_rate))
    alert_labels = ranked_labels[:alert_count]
    metrics = {
        "transition_count": total_count,
        "positive_transition_count": positive_count,
        "positive_rate": positive_count / total_count,
        "alert_rate": alert_count / total_count,
        "alert_threshold": float(predictions[ranked_indices[alert_count - 1]]),
        "alert_precision": float(alert_labels.mean()),
        "alert_recall": float(alert_labels.sum() / positive_count) if positive_count else float("nan"),
    }
    if positive_count == 0 or negative_count == 0:
        metrics.update({"auroc": None, "average_precision": None})
        return metrics

    metrics["auroc"] = _auroc(predictions, labels, positive_count, negative_count)
    precision_at_positive = np.cumsum(ranked_labels) / np.arange(1, total_count + 1)
    metrics["average_precision"] = float(precision_at_positive[ranked_labels].sum() / positive_count)
    return metrics


def _auroc(predictions, labels, positive_count, negative_count):
    sorted_indices = np.argsort(predictions, kind="stable")
    sorted_predictions = predictions[sorted_indices]
    ranks = np.empty(len(predictions), dtype=np.float64)
    rank_start = 0
    while rank_start < len(predictions):
        rank_end = rank_start + 1
        while rank_end < len(predictions) and sorted_predictions[rank_end] == sorted_predictions[rank_start]:
            rank_end += 1
        ranks[sorted_indices[rank_start:rank_end]] = (rank_start + 1 + rank_end) / 2.0
        rank_start = rank_end
    return float((ranks[labels].sum() - positive_count * (positive_count + 1) / 2.0) / (positive_count * negative_count))


def analyze_trace(trace, dt_seconds, horizon_seconds=1.5, alert_rate=0.05):
    if dt_seconds <= 0.0:
        raise ValueError("dt_seconds must be positive")
    if horizon_seconds <= 0.0:
        raise ValueError("horizon_seconds must be positive")
    required_keys = ("prediction", "safety_cost", "agent_id", "step_index", "terminal", "truncation")
    missing_keys = [key for key in required_keys if key not in trace]
    if missing_keys:
        raise ValueError(f"trace is missing keys: {', '.join(missing_keys)}")

    predictions = np.asarray(trace["prediction"], dtype=np.float64)
    if not np.isfinite(predictions).all():
        raise ValueError("trace predictions must be finite")
    horizon_steps = math.ceil(horizon_seconds / dt_seconds)
    labels = future_safety_labels(
        np.asarray(trace["safety_cost"]),
        np.asarray(trace["agent_id"]),
        np.asarray(trace["step_index"]),
        np.asarray(trace["terminal"]),
        np.asarray(trace["truncation"]),
        horizon_steps,
    )
    return {
        "horizon_seconds": horizon_seconds,
        "horizon_steps": horizon_steps,
        **binary_ranking_metrics(predictions, labels, alert_rate),
    }
