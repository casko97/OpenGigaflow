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


def reconstruct_scenario_ids(agent_ids, step_indices, scenario_length_steps, agents_per_worker, num_workers):
    """Recover scene IDs from a fixed-length, batched self-play trace."""
    if scenario_length_steps < 1:
        raise ValueError("scenario_length_steps must be positive")
    if agents_per_worker < 1:
        raise ValueError("agents_per_worker must be positive")
    if num_workers < 1:
        raise ValueError("num_workers must be positive")

    agent_ids = np.asarray(agent_ids)
    step_indices = np.asarray(step_indices)
    if len(agent_ids) != len(step_indices):
        raise ValueError("agent_ids and step_indices must have the same length")
    total_agents = agents_per_worker * num_workers
    if np.any(agent_ids < 0) or np.any(agent_ids >= total_agents):
        raise ValueError(f"trace agent IDs must be in [0, {total_agents}) for the supplied worker layout")
    if np.any(step_indices < 0):
        raise ValueError("trace step indices must be non-negative")

    batch_indices = step_indices // scenario_length_steps
    worker_indices = agent_ids // agents_per_worker
    scenario_ids = batch_indices * num_workers + worker_indices
    expected_scenario_ids = np.arange(scenario_ids.max() + 1, dtype=scenario_ids.dtype)
    if not np.array_equal(np.unique(scenario_ids), expected_scenario_ids):
        raise ValueError("trace does not contain a contiguous sequence of scenes for the supplied worker layout")
    return scenario_ids


def _exclude_truncated_trace_rows(trace):
    """Drop held post-episode rows while retaining discontinuities as episode boundaries."""
    truncations = np.asarray(trace["truncation"], dtype=np.bool_)
    valid_rows = ~truncations
    if not valid_rows.any():
        raise ValueError("trace contains no non-truncated transitions")

    trace_keys = trace.files if hasattr(trace, "files") else trace.keys()
    filtered_trace = {key: np.asarray(trace[key])[valid_rows] for key in trace_keys}
    filtered_truncations = np.zeros(len(filtered_trace["prediction"]), dtype=np.bool_)
    agent_ids = filtered_trace["agent_id"]
    step_indices = filtered_trace["step_index"]
    for agent_id in np.unique(agent_ids):
        agent_rows = np.flatnonzero(agent_ids == agent_id)
        agent_rows = agent_rows[np.argsort(step_indices[agent_rows], kind="stable")]
        following_rows = agent_rows[1:]
        previous_rows = agent_rows[:-1]
        discontinuities = step_indices[following_rows] != step_indices[previous_rows] + 1
        filtered_truncations[previous_rows[discontinuities]] = True
    filtered_trace["truncation"] = filtered_truncations
    return filtered_trace


def action_q_diagnostics(trace):
    """Summarize whether the policy selects the critic's lower-risk actions."""
    required_keys = (
        "action_q_available",
        "policy_action",
        "lowest_risk_action",
        "policy_action_risk_rank",
        "policy_action_excess_risk",
    )
    if any(key not in trace for key in required_keys):
        return {"available": False}

    available = np.asarray(trace["action_q_available"], dtype=np.bool_)
    if not available.any():
        return {"available": False}
    all_policy_actions = np.asarray(trace["policy_action"])
    policy_actions = all_policy_actions[available]
    lowest_risk_actions = np.asarray(trace["lowest_risk_action"])[available]
    ranks = np.asarray(trace["policy_action_risk_rank"])[available]
    excess_risks = np.asarray(trace["policy_action_excess_risk"], dtype=np.float64)[available]
    if np.any(ranks < 1):
        raise ValueError("action-Q trace ranks must be positive")
    if not np.isfinite(excess_risks).all() or np.any(excess_risks < 0.0):
        raise ValueError("action-Q trace excess risks must be finite and non-negative")
    report = {
        "available": True,
        "transition_count": int(available.sum()),
        "policy_selects_lowest_risk_fraction": float((excess_risks == 0.0).mean()),
        "mean_policy_action_risk_rank": float(ranks.mean()),
        "median_policy_action_risk_rank": float(np.median(ranks)),
        "mean_policy_action_excess_risk": float(excess_risks.mean()),
        "median_policy_action_excess_risk": float(np.median(excess_risks)),
    }
    shadow_keys = (
        "shadow_available",
        "shadow_action",
        "shadow_risk",
        "shadow_candidate_action",
        "shadow_candidate_risk",
        "shadow_candidate_probability",
    )
    if any(key not in trace for key in shadow_keys):
        report["shadow_selector"] = {"available": False}
        return report

    shadow_available = np.asarray(trace["shadow_available"], dtype=np.bool_) & available
    if not shadow_available.any():
        report["shadow_selector"] = {"available": False}
        return report
    shadow_actions = np.asarray(trace["shadow_action"])[shadow_available]
    shadow_risks = np.asarray(trace["shadow_risk"], dtype=np.float64)[shadow_available]
    candidate_actions = np.asarray(trace["shadow_candidate_action"])[shadow_available]
    candidate_risks = np.asarray(trace["shadow_candidate_risk"], dtype=np.float64)[shadow_available]
    candidate_probabilities = np.asarray(trace["shadow_candidate_probability"], dtype=np.float64)[shadow_available]
    if candidate_actions.ndim != 2 or candidate_risks.shape != candidate_actions.shape:
        raise ValueError("shadow candidate actions and risks must have shape [transition, candidate]")
    if candidate_probabilities.shape != candidate_actions.shape:
        raise ValueError("shadow candidate probabilities must match shadow candidate actions")
    if not np.isfinite(shadow_risks).all() or not np.isfinite(candidate_risks).all():
        raise ValueError("shadow risks must be finite")
    if not np.isfinite(candidate_probabilities).all() or np.any(candidate_probabilities < 0.0):
        raise ValueError("shadow candidate probabilities must be finite and non-negative")
    policy_risks = np.asarray(trace["prediction"], dtype=np.float64)[shadow_available]
    report["shadow_selector"] = {
        "available": True,
        "transition_count": int(shadow_available.sum()),
        "candidate_count": int(candidate_actions.shape[1]),
        "override_fraction": float((shadow_actions != all_policy_actions[shadow_available]).mean()),
        "mean_risk_reduction": float((policy_risks - shadow_risks).mean()),
        "median_risk_reduction": float(np.median(policy_risks - shadow_risks)),
        "mean_candidate_probability_mass": float(candidate_probabilities.sum(axis=1).mean()),
    }
    return report


def evaluate_active_hazard_threshold(trace, dt_seconds, threshold, horizon_seconds=1.5):
    """Evaluate one fixed, causal critic threshold on an independent trace."""
    if dt_seconds <= 0.0:
        raise ValueError("dt_seconds must be positive")
    if horizon_seconds <= 0.0:
        raise ValueError("horizon_seconds must be positive")
    if not np.isfinite(threshold):
        raise ValueError("threshold must be finite")
    required_keys = ("prediction", "active_hazard", "close_conflict", "agent_id", "step_index", "terminal", "truncation")
    missing_keys = [key for key in required_keys if key not in trace]
    if missing_keys:
        raise ValueError(f"trace is missing keys: {', '.join(missing_keys)}")
    trace = _exclude_truncated_trace_rows(trace)

    predictions = np.asarray(trace["prediction"], dtype=np.float64)
    if not np.isfinite(predictions).all():
        raise ValueError("trace predictions must be finite")
    agent_ids = np.asarray(trace["agent_id"])
    step_indices = np.asarray(trace["step_index"])
    terminals = np.asarray(trace["terminal"])
    truncations = np.asarray(trace["truncation"])
    active_hazards = np.asarray(trace["active_hazard"]) > 0.0
    close_conflicts = np.asarray(trace["close_conflict"]) > 0.0
    alert_mask = predictions >= threshold
    horizon_steps = math.ceil(horizon_seconds / dt_seconds)
    future_active_hazards = future_safety_labels(
        active_hazards, agent_ids, step_indices, terminals, truncations, horizon_steps
    )
    close_conflict_warning_metrics = warning_metrics_for_events(
        close_conflicts, agent_ids, step_indices, terminals, truncations, alert_mask, horizon_steps
    )
    return {
        "threshold": float(threshold),
        "horizon_seconds": horizon_seconds,
        "horizon_steps": horizon_steps,
        "transition_count": len(predictions),
        "alert_rate": float(alert_mask.mean()),
        "current_active_hazard": alert_metrics(active_hazards, alert_mask),
        "future_active_hazard": alert_metrics(future_active_hazards, alert_mask),
        "close_conflict_entries": close_conflict_warning_metrics,
    }


def calibrate_active_hazard_threshold(
    trace,
    dt_seconds,
    scenario_length_steps,
    agents_per_worker,
    num_workers,
    calibration_scenario_count,
    calibration_alert_rate=0.05,
    horizon_seconds=1.5,
):
    """Fit a fixed score threshold on complete scenes and evaluate it on later scenes."""
    if not 0.0 < calibration_alert_rate <= 1.0:
        raise ValueError("calibration_alert_rate must be in (0, 1]")
    required_keys = ("prediction", "active_hazard", "close_conflict", "agent_id", "step_index", "terminal", "truncation")
    missing_keys = [key for key in required_keys if key not in trace]
    if missing_keys:
        raise ValueError(f"trace is missing keys: {', '.join(missing_keys)}")
    trace = _exclude_truncated_trace_rows(trace)

    predictions = np.asarray(trace["prediction"], dtype=np.float64)
    if not np.isfinite(predictions).all():
        raise ValueError("trace predictions must be finite")
    agent_ids = np.asarray(trace["agent_id"])
    step_indices = np.asarray(trace["step_index"])
    terminals = np.asarray(trace["terminal"])
    truncations = np.asarray(trace["truncation"])
    active_hazards = np.asarray(trace["active_hazard"]) > 0.0
    close_conflicts = np.asarray(trace["close_conflict"]) > 0.0
    scenario_ids = reconstruct_scenario_ids(
        agent_ids, step_indices, scenario_length_steps, agents_per_worker, num_workers
    )
    scenario_count = int(scenario_ids.max()) + 1
    if not 0 < calibration_scenario_count < scenario_count:
        raise ValueError(f"calibration_scenario_count must be in [1, {scenario_count - 1}]")

    calibration_mask = scenario_ids < calibration_scenario_count
    calibration_predictions = predictions[calibration_mask]
    threshold_idx = math.ceil((1.0 - calibration_alert_rate) * len(calibration_predictions)) - 1
    threshold = float(np.sort(calibration_predictions)[threshold_idx])
    calibration_alert_mask = calibration_predictions >= threshold

    test_mask = ~calibration_mask
    test_trace = {key: np.asarray(trace[key])[test_mask] for key in required_keys}
    test_metrics = evaluate_active_hazard_threshold(test_trace, dt_seconds, threshold, horizon_seconds)
    return {
        "threshold": threshold,
        "calibration": {
            "scenario_count": calibration_scenario_count,
            "transition_count": int(calibration_mask.sum()),
            "target_alert_rate": calibration_alert_rate,
            "actual_alert_rate": float(calibration_alert_mask.mean()),
        },
        "test": {
            "scenario_count": scenario_count - calibration_scenario_count,
            **test_metrics,
        },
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
    trace = _exclude_truncated_trace_rows(trace)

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
        "action_q": action_q_diagnostics(trace),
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
