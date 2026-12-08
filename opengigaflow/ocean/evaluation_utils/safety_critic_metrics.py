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

    alert_mask, ranked_indices = fixed_alert_mask(predictions, alert_rate)
    ranked_labels = labels[ranked_indices]
    alert_count = int(alert_mask.sum())
    alert_labels = labels[alert_mask]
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


def fixed_alert_mask(predictions, alert_rate):
    if not 0.0 < alert_rate <= 1.0:
        raise ValueError("alert_rate must be in (0, 1]")
    ranked_indices = np.argsort(-predictions, kind="stable")
    alert_count = max(1, math.ceil(len(predictions) * alert_rate))
    alert_mask = np.zeros(len(predictions), dtype=np.bool_)
    alert_mask[ranked_indices[:alert_count]] = True
    return alert_mask, ranked_indices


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


def event_warning_metrics(safety_costs, agent_ids, step_indices, terminals, truncations, alert_mask, horizon_steps):
    """Measure whether alerts occur before new safety events in the same agent episode."""
    event_count = 0
    warning_leads_steps = []
    for agent_id in np.unique(agent_ids):
        agent_rows = np.flatnonzero(agent_ids == agent_id)
        agent_rows = agent_rows[np.argsort(step_indices[agent_rows], kind="stable")]
        episode_start = 0
        for row_idx, row in enumerate(agent_rows):
            if not (terminals[row] or truncations[row]):
                continue
            event_count += _measure_episode_warnings(
                safety_costs,
                agent_rows[episode_start : row_idx + 1],
                alert_mask,
                horizon_steps,
                warning_leads_steps,
            )
            episode_start = row_idx + 1
        event_count += _measure_episode_warnings(
            safety_costs, agent_rows[episode_start:], alert_mask, horizon_steps, warning_leads_steps
        )

    warned_event_count = len(warning_leads_steps)
    return {
        "event_count": event_count,
        "warned_event_count": warned_event_count,
        "event_warning_recall": warned_event_count / event_count if event_count else None,
        "mean_warning_lead_steps": float(np.mean(warning_leads_steps)) if warning_leads_steps else None,
        "median_warning_lead_steps": float(np.median(warning_leads_steps)) if warning_leads_steps else None,
    }


def warning_metrics_for_events(event_mask, agent_ids, step_indices, terminals, truncations, alert_mask, horizon_steps):
    """Measure prior alerts for an explicit event mask without crossing agent episodes."""
    event_count = 0
    warning_leads_steps = []
    for agent_id in np.unique(agent_ids):
        agent_rows = np.flatnonzero(agent_ids == agent_id)
        agent_rows = agent_rows[np.argsort(step_indices[agent_rows], kind="stable")]
        episode_start = 0
        for row_idx, row in enumerate(agent_rows):
            if not (terminals[row] or truncations[row]):
                continue
            event_count += _measure_explicit_event_warnings(
                event_mask, agent_rows[episode_start : row_idx + 1], alert_mask, horizon_steps, warning_leads_steps
            )
            episode_start = row_idx + 1
        event_count += _measure_explicit_event_warnings(
            event_mask, agent_rows[episode_start:], alert_mask, horizon_steps, warning_leads_steps
        )
    warned_event_count = len(warning_leads_steps)
    return {
        "event_count": event_count,
        "warned_event_count": warned_event_count,
        "event_warning_recall": warned_event_count / event_count if event_count else None,
        "mean_warning_lead_steps": float(np.mean(warning_leads_steps)) if warning_leads_steps else None,
        "median_warning_lead_steps": float(np.median(warning_leads_steps)) if warning_leads_steps else None,
    }


def post_event_detection_metrics(event_mask, agent_ids, step_indices, terminals, truncations, alert_mask, horizon_steps):
    """Measure alerts strictly after explicit events, within the same agent episode."""
    event_count = 0
    detection_delays_steps = []
    for agent_id in np.unique(agent_ids):
        agent_rows = np.flatnonzero(agent_ids == agent_id)
        agent_rows = agent_rows[np.argsort(step_indices[agent_rows], kind="stable")]
        episode_start = 0
        for row_idx, row in enumerate(agent_rows):
            if not (terminals[row] or truncations[row]):
                continue
            event_count += _measure_post_event_detections(
                event_mask, agent_rows[episode_start : row_idx + 1], alert_mask, horizon_steps, detection_delays_steps
            )
            episode_start = row_idx + 1
        event_count += _measure_post_event_detections(
            event_mask, agent_rows[episode_start:], alert_mask, horizon_steps, detection_delays_steps
        )
    detected_event_count = len(detection_delays_steps)
    return {
        "event_count": event_count,
        "detected_event_count": detected_event_count,
        "post_event_detection_recall": detected_event_count / event_count if event_count else None,
        "mean_detection_delay_steps": float(np.mean(detection_delays_steps)) if detection_delays_steps else None,
        "median_detection_delay_steps": float(np.median(detection_delays_steps)) if detection_delays_steps else None,
    }


def _measure_post_event_detections(event_mask, episode_rows, alert_mask, horizon_steps, detection_delays_steps):
    event_indices = np.flatnonzero(event_mask[episode_rows])
    for event_idx in event_indices:
        detection_indices = np.flatnonzero(alert_mask[episode_rows[event_idx + 1 : event_idx + horizon_steps + 1]])
        if len(detection_indices):
            detection_delays_steps.append(detection_indices[0] + 1)
    return len(event_indices)


def _measure_explicit_event_warnings(event_mask, episode_rows, alert_mask, horizon_steps, warning_leads_steps):
    event_indices = np.flatnonzero(event_mask[episode_rows])
    for event_idx in event_indices:
        window_start = max(0, event_idx - horizon_steps)
        alert_indices = np.flatnonzero(alert_mask[episode_rows[window_start:event_idx]])
        if len(alert_indices):
            warning_leads_steps.append(event_idx - (window_start + alert_indices[0]))
    return len(event_indices)


def alert_metrics(labels, alert_mask):
    alert_count = int(alert_mask.sum())
    positive_count = int(labels.sum())
    alerted_positives = int(labels[alert_mask].sum())
    return {
        "alert_count": alert_count,
        "alert_rate": alert_count / len(labels),
        "alert_precision": alerted_positives / alert_count if alert_count else None,
        "alert_recall": alerted_positives / positive_count if positive_count else None,
    }


def ttc_dtc_hazard_entry_alerts(ttc_seconds, clearance_meters, agent_ids, step_indices, terminals, truncations):
    """Mirror the simulator's one-alert-per-close-conflict TTC/DTC state machine."""
    alerts = np.zeros(len(ttc_seconds), dtype=np.bool_)
    for agent_id in np.unique(agent_ids):
        agent_rows = np.flatnonzero(agent_ids == agent_id)
        agent_rows = agent_rows[np.argsort(step_indices[agent_rows], kind="stable")]
        conflict_active = False
        for row in agent_rows:
            hazardous = ttc_seconds[row] <= 1.5 and clearance_meters[row] <= 2.0
            if hazardous and not conflict_active:
                alerts[row] = True
            if hazardous:
                conflict_active = True
            elif ttc_seconds[row] > 3.0:
                conflict_active = False
            if terminals[row] or truncations[row]:
                conflict_active = False
    return alerts


def ttc_dtc_event_alignment(safety_costs, ttc_seconds, clearance_meters, agent_ids, step_indices, terminals, truncations):
    """Report TTC/DTC condition timing around each new safety-cost event."""
    hazardous = np.logical_and(ttc_seconds <= 1.5, clearance_meters <= 2.0)
    event_count = previous_count = current_count = next_count = 0
    for agent_id in np.unique(agent_ids):
        agent_rows = np.flatnonzero(agent_ids == agent_id)
        agent_rows = agent_rows[np.argsort(step_indices[agent_rows], kind="stable")]
        episode_start = 0
        for row_idx, row in enumerate(agent_rows):
            if not (terminals[row] or truncations[row]):
                continue
            counts = _event_alignment_episode(safety_costs, hazardous, agent_rows[episode_start : row_idx + 1])
            event_count += counts[0]
            previous_count += counts[1]
            current_count += counts[2]
            next_count += counts[3]
            episode_start = row_idx + 1
        counts = _event_alignment_episode(safety_costs, hazardous, agent_rows[episode_start:])
        event_count += counts[0]
        previous_count += counts[1]
        current_count += counts[2]
        next_count += counts[3]
    return {
        "event_count": event_count,
        "previous_observation_hazard_fraction": previous_count / event_count if event_count else None,
        "current_observation_hazard_fraction": current_count / event_count if event_count else None,
        "following_observation_hazard_fraction": next_count / event_count if event_count else None,
    }


def _event_alignment_episode(safety_costs, hazardous, episode_rows):
    positive_costs = safety_costs[episode_rows] > 0.0
    event_indices = np.flatnonzero(np.logical_and(positive_costs, np.r_[True, ~positive_costs[:-1]]))
    previous_count = int(sum(hazardous[episode_rows[event_idx - 1]] for event_idx in event_indices if event_idx > 0))
    current_count = int(sum(hazardous[episode_rows[event_idx]] for event_idx in event_indices))
    next_count = int(sum(
        hazardous[episode_rows[event_idx + 1]] for event_idx in event_indices if event_idx + 1 < len(episode_rows)
    ))
    return len(event_indices), previous_count, current_count, next_count


def _measure_episode_warnings(safety_costs, episode_rows, alert_mask, horizon_steps, warning_leads_steps):
    if len(episode_rows) == 0:
        return 0
    positive_costs = safety_costs[episode_rows] > 0.0
    event_indices = np.flatnonzero(np.logical_and(positive_costs, np.r_[True, ~positive_costs[:-1]]))
    for event_idx in event_indices:
        window_start = max(0, event_idx - horizon_steps)
        alert_indices = np.flatnonzero(alert_mask[episode_rows[window_start:event_idx]])
        if len(alert_indices):
            warning_leads_steps.append(event_idx - (window_start + alert_indices[0]))
    return len(event_indices)


def analyze_trace(
    trace, dt_seconds, horizon_seconds=1.5, alert_rate=0.05, warning_horizons_seconds=(0.5, 1.0, 1.5, 3.0, 5.0)
):
    if dt_seconds <= 0.0:
        raise ValueError("dt_seconds must be positive")
    if horizon_seconds <= 0.0:
        raise ValueError("horizon_seconds must be positive")
    required_keys = (
        "prediction",
        "safety_cost",
        "agent_id",
        "step_index",
        "terminal",
        "truncation",
        "ttc_seconds",
        "clearance_meters",
        "close_conflict",
    )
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
    alert_mask, _ = fixed_alert_mask(predictions, alert_rate)
    event_metrics = event_warning_metrics(
        np.asarray(trace["safety_cost"]),
        np.asarray(trace["agent_id"]),
        np.asarray(trace["step_index"]),
        np.asarray(trace["terminal"]),
        np.asarray(trace["truncation"]),
        alert_mask,
        horizon_steps,
    )
    rule_alert_mask = ttc_dtc_hazard_entry_alerts(
        np.asarray(trace["ttc_seconds"]),
        np.asarray(trace["clearance_meters"]),
        np.asarray(trace["agent_id"]),
        np.asarray(trace["step_index"]),
        np.asarray(trace["terminal"]),
        np.asarray(trace["truncation"]),
    )
    critic_ttc_dtc_metrics = warning_metrics_for_events(
        rule_alert_mask,
        np.asarray(trace["agent_id"]),
        np.asarray(trace["step_index"]),
        np.asarray(trace["terminal"]),
        np.asarray(trace["truncation"]),
        alert_mask,
        horizon_steps,
    )
    close_conflict_metrics = warning_metrics_for_events(
        np.asarray(trace["close_conflict"]) > 0.0,
        np.asarray(trace["agent_id"]),
        np.asarray(trace["step_index"]),
        np.asarray(trace["terminal"]),
        np.asarray(trace["truncation"]),
        alert_mask,
        horizon_steps,
    )
    close_conflict_event_mask = np.asarray(trace["close_conflict"]) > 0.0
    critic_close_conflict_by_horizon = {}
    critic_close_conflict_post_event_by_horizon = {}
    for warning_horizon_seconds in warning_horizons_seconds:
        warning_horizon_steps = math.ceil(warning_horizon_seconds / dt_seconds)
        warning_metrics = warning_metrics_for_events(
            close_conflict_event_mask,
            np.asarray(trace["agent_id"]),
            np.asarray(trace["step_index"]),
            np.asarray(trace["terminal"]),
            np.asarray(trace["truncation"]),
            alert_mask,
            warning_horizon_steps,
        )
        critic_close_conflict_by_horizon[str(warning_horizon_seconds)] = {
            **warning_metrics,
            "horizon_steps": warning_horizon_steps,
            "mean_warning_lead_seconds": (
                warning_metrics["mean_warning_lead_steps"] * dt_seconds
                if warning_metrics["mean_warning_lead_steps"] is not None
                else None
            ),
            "median_warning_lead_seconds": (
                warning_metrics["median_warning_lead_steps"] * dt_seconds
                if warning_metrics["median_warning_lead_steps"] is not None
                else None
            ),
        }
        detection_metrics = post_event_detection_metrics(
            close_conflict_event_mask,
            np.asarray(trace["agent_id"]),
            np.asarray(trace["step_index"]),
            np.asarray(trace["terminal"]),
            np.asarray(trace["truncation"]),
            alert_mask,
            warning_horizon_steps,
        )
        critic_close_conflict_post_event_by_horizon[str(warning_horizon_seconds)] = {
            **detection_metrics,
            "horizon_steps": warning_horizon_steps,
            "mean_detection_delay_seconds": (
                detection_metrics["mean_detection_delay_steps"] * dt_seconds
                if detection_metrics["mean_detection_delay_steps"] is not None
                else None
            ),
            "median_detection_delay_seconds": (
                detection_metrics["median_detection_delay_steps"] * dt_seconds
                if detection_metrics["median_detection_delay_steps"] is not None
                else None
            ),
        }
    critic_ttc_dtc_by_horizon = {}
    for warning_horizon_seconds in warning_horizons_seconds:
        warning_horizon_steps = math.ceil(warning_horizon_seconds / dt_seconds)
        warning_metrics = warning_metrics_for_events(
            rule_alert_mask,
            np.asarray(trace["agent_id"]),
            np.asarray(trace["step_index"]),
            np.asarray(trace["terminal"]),
            np.asarray(trace["truncation"]),
            alert_mask,
            warning_horizon_steps,
        )
        critic_ttc_dtc_by_horizon[str(warning_horizon_seconds)] = {
            **warning_metrics,
            "horizon_steps": warning_horizon_steps,
            "mean_warning_lead_seconds": (
                warning_metrics["mean_warning_lead_steps"] * dt_seconds
                if warning_metrics["mean_warning_lead_steps"] is not None
                else None
            ),
            "median_warning_lead_seconds": (
                warning_metrics["median_warning_lead_steps"] * dt_seconds
                if warning_metrics["median_warning_lead_steps"] is not None
                else None
            ),
        }
    rule_event_metrics = event_warning_metrics(
        np.asarray(trace["safety_cost"]),
        np.asarray(trace["agent_id"]),
        np.asarray(trace["step_index"]),
        np.asarray(trace["terminal"]),
        np.asarray(trace["truncation"]),
        rule_alert_mask,
        horizon_steps,
    )
    rule_alignment = ttc_dtc_event_alignment(
        np.asarray(trace["safety_cost"]),
        np.asarray(trace["ttc_seconds"]),
        np.asarray(trace["clearance_meters"]),
        np.asarray(trace["agent_id"]),
        np.asarray(trace["step_index"]),
        np.asarray(trace["terminal"]),
        np.asarray(trace["truncation"]),
    )
    report = {
        "horizon_seconds": horizon_seconds,
        "horizon_steps": horizon_steps,
        **binary_ranking_metrics(predictions, labels, alert_rate),
        **event_metrics,
        "mean_warning_lead_seconds": (
            event_metrics["mean_warning_lead_steps"] * dt_seconds
            if event_metrics["mean_warning_lead_steps"] is not None
            else None
        ),
        "median_warning_lead_seconds": (
            event_metrics["median_warning_lead_steps"] * dt_seconds
            if event_metrics["median_warning_lead_steps"] is not None
            else None
        ),
        "ttc_dtc_rule": {
            "alert_definition": "hazard_entry",
            **alert_metrics(labels, rule_alert_mask),
            **rule_event_metrics,
            "event_alignment": rule_alignment,
            "mean_warning_lead_seconds": (
                rule_event_metrics["mean_warning_lead_steps"] * dt_seconds
                if rule_event_metrics["mean_warning_lead_steps"] is not None
                else None
            ),
            "median_warning_lead_seconds": (
                rule_event_metrics["median_warning_lead_steps"] * dt_seconds
                if rule_event_metrics["median_warning_lead_steps"] is not None
                else None
            ),
        },
        "critic_for_ttc_dtc_entries": {
            **critic_ttc_dtc_metrics,
            "mean_warning_lead_seconds": (
                critic_ttc_dtc_metrics["mean_warning_lead_steps"] * dt_seconds
                if critic_ttc_dtc_metrics["mean_warning_lead_steps"] is not None
                else None
            ),
            "median_warning_lead_seconds": (
                critic_ttc_dtc_metrics["median_warning_lead_steps"] * dt_seconds
                if critic_ttc_dtc_metrics["median_warning_lead_steps"] is not None
                else None
            ),
        },
        "critic_for_close_conflict_entries": {
            **close_conflict_metrics,
            "mean_warning_lead_seconds": (
                close_conflict_metrics["mean_warning_lead_steps"] * dt_seconds
                if close_conflict_metrics["mean_warning_lead_steps"] is not None
                else None
            ),
            "median_warning_lead_seconds": (
                close_conflict_metrics["median_warning_lead_steps"] * dt_seconds
                if close_conflict_metrics["median_warning_lead_steps"] is not None
                else None
            ),
        },
        "critic_for_close_conflict_entries_by_horizon_seconds": critic_close_conflict_by_horizon,
        "critic_after_close_conflict_entries_by_horizon_seconds": critic_close_conflict_post_event_by_horizon,
        "critic_for_ttc_dtc_entries_by_horizon_seconds": critic_ttc_dtc_by_horizon,
    }
    if "active_hazard" not in trace:
        return report

    active_hazard_mask = np.asarray(trace["active_hazard"]) > 0.0
    active_hazard_labels = future_safety_labels(
        active_hazard_mask,
        np.asarray(trace["agent_id"]),
        np.asarray(trace["step_index"]),
        np.asarray(trace["terminal"]),
        np.asarray(trace["truncation"]),
        horizon_steps,
    )
    report["active_hazard"] = {
        "definition": "simulator active collision, offroad, or close-conflict hazard",
        "current_alert_coverage": alert_metrics(active_hazard_mask, alert_mask),
        "future_hazard_ranking": binary_ranking_metrics(predictions, active_hazard_labels, alert_rate),
    }
    return report
