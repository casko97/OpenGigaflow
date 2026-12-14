"""Warning-quality metrics comparing the safety critic with TTC, clearance and task-critic baselines."""

import math

import numpy as np

from opengigaflow.ocean.drive import binding

TRACE_COLUMNS = (
    "safety_value",
    "task_value",
    "ttc_seconds",
    "clearance_meters",
    "safety_cost",
    "collision",
    "offroad",
    "close_conflict",
    "active_hazard",
    "terminal",
    "truncation",
    "agent_id",
    "decision_mask",
    "step_index",
    "dt_seconds",
    "gamma_c",
)
DEFAULT_WARNING_HORIZONS_SECONDS = (0.5, 1.0, 1.5, 3.0, 5.0)
DEFAULT_ALERT_RATES = (0.01, 0.05, 0.1)
RULE_ALERT_RATE_NAME = "rule"
DEFAULT_BOOTSTRAP_COUNT = 1000
DEFAULT_BOOTSTRAP_SEED = 0
CONFIDENCE_LEVEL = 0.95
CALIBRATION_BIN_COUNT = 10
MAX_DISCOUNT_EXPONENT = 600.0


class TraceRows:
    """Trace rows sorted into contiguous agent episodes; row t pairs the observation before step t with its outcome."""

    def __init__(self, trace):
        missing_keys = [key for key in TRACE_COLUMNS if key not in trace]
        if missing_keys:
            raise ValueError(f"trace is missing keys: {', '.join(missing_keys)}")
        self.dt_seconds = float(trace["dt_seconds"])
        self.gamma_c = float(trace["gamma_c"])
        if not self.dt_seconds > 0.0 or not 0.0 < self.gamma_c < 1.0:
            raise ValueError("trace dt_seconds must be positive and gamma_c in (0, 1)")

        order = np.lexsort((np.asarray(trace["step_index"]), np.asarray(trace["agent_id"])))
        self.columns = {key: np.asarray(trace[key])[order] for key in TRACE_COLUMNS[:-2]}
        row_count = len(order)
        if row_count == 0:
            raise ValueError("trace contains no transitions")
        for key in ("safety_value", "task_value"):
            if not np.isfinite(self.columns[key]).all():
                raise ValueError(f"trace {key} must be finite")

        agent_ids = self.columns["agent_id"]
        ends_episode = self.columns["terminal"] | self.columns["truncation"]
        starts_episode = np.ones(row_count, dtype=np.bool_)
        starts_episode[1:] = ends_episode[:-1] | (agent_ids[1:] != agent_ids[:-1])
        self.episode_ids = np.cumsum(starts_episode) - 1
        self.episode_count = int(self.episode_ids[-1]) + 1
        self.episode_start_rows = np.flatnonzero(starts_episode)
        self.row_in_episode = np.arange(row_count) - self.episode_start_rows[self.episode_ids]

        # pre-step mask: unused slots and agents stopped by an earlier collision or offroad are not decisions
        self.decision_rows = self.columns["decision_mask"].astype(np.bool_)
        if not self.decision_rows.any():
            raise ValueError("trace contains no policy decisions")
        sampled_episode_ids = np.unique(self.episode_ids[self.decision_rows])
        self.sample_index_by_episode = np.full(self.episode_count, -1, dtype=np.int64)
        self.sample_index_by_episode[sampled_episode_ids] = np.arange(len(sampled_episode_ids))
        self.sampled_episode_count = len(sampled_episode_ids)

    @property
    def row_count(self):
        return len(self.episode_ids)

    def sample_indices(self, row_indices):
        return self.sample_index_by_episode[self.episode_ids[row_indices]]

    def steps_for_seconds(self, seconds):
        return math.ceil(seconds / self.dt_seconds)


def next_event_rows(rows, event_mask):
    """Row index of the first event at or after each row within its episode, or -1."""
    event_positions = np.where(event_mask, np.arange(rows.row_count), rows.row_count)
    next_positions = np.minimum.accumulate(event_positions[::-1])[::-1]
    found = next_positions < rows.row_count
    same_episode = np.zeros(rows.row_count, dtype=np.bool_)
    same_episode[found] = rows.episode_ids[next_positions[found]] == rows.episode_ids[found]
    return np.where(same_episode, next_positions, -1)


def future_event_labels(rows, event_mask, horizon_steps):
    """Rows whose own or next horizon_steps - 1 outcomes, in the same episode, contain an event."""
    next_rows = next_event_rows(rows, event_mask)
    return (next_rows >= 0) & (next_rows - np.arange(rows.row_count) < horizon_steps)


class ScoreRanking:
    """Tie-averaged ranks and descending order of one score, shared by every label it is evaluated against."""

    def __init__(self, scores):
        ascending_order = np.argsort(scores, kind="stable")
        sorted_scores = scores[ascending_order]
        tie_starts = np.r_[0, np.flatnonzero(np.diff(sorted_scores)) + 1]
        tie_ends = np.r_[tie_starts[1:], len(scores)]
        self.ranks = np.empty(len(scores), dtype=np.float64)
        self.ranks[ascending_order] = np.repeat((tie_starts + 1 + tie_ends) / 2.0, tie_ends - tie_starts)
        self.descending_order = np.argsort(-scores, kind="stable")


def ranking_metrics(ranking, labels):
    """Threshold-free AUROC and average precision; None when only one class is present."""
    positive_count = int(labels.sum())
    negative_count = len(labels) - positive_count
    metrics = {"row_count": len(labels), "positive_rate": positive_count / len(labels)}
    if positive_count == 0 or negative_count == 0:
        return {**metrics, "auroc": None, "average_precision": None}
    rank_sum = ranking.ranks[labels].sum()
    auroc = (rank_sum - positive_count * (positive_count + 1) / 2.0) / (positive_count * negative_count)
    ranked_labels = labels[ranking.descending_order]
    precision_at_rank = np.cumsum(ranked_labels) / np.arange(1, len(labels) + 1)
    average_precision = precision_at_rank[ranked_labels].sum() / positive_count
    return {**metrics, "auroc": float(auroc), "average_precision": float(average_precision)}


def fixed_alert_mask(scores, alert_rate):
    """Alert on the ceil(alert_rate * rows) highest scores, ties broken by row order."""
    if not 0.0 < alert_rate <= 1.0:
        raise ValueError("alert_rate must be in (0, 1]")
    alert_count = max(1, math.ceil(len(scores) * alert_rate))
    alert_mask = np.zeros(len(scores), dtype=np.bool_)
    ranked_indices = np.argsort(-scores, kind="stable")
    alert_mask[ranked_indices[:alert_count]] = True
    return alert_mask, float(scores[ranked_indices[alert_count - 1]])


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
    order = np.lexsort((step_indices, agent_ids))
    conflict_active = False
    previous_agent_id = None
    for row in order:
        if agent_ids[row] != previous_agent_id:
            conflict_active = False
            previous_agent_id = agent_ids[row]
        hazardous = (
            ttc_seconds[row] <= binding.SAFETY_CLOSE_CONFLICT_TTC_SECONDS
            and clearance_meters[row] <= binding.SAFETY_CLOSE_CONFLICT_CLEARANCE_METERS
        )
        alerts[row] = hazardous and not conflict_active
        if hazardous:
            conflict_active = True
        elif ttc_seconds[row] > binding.SAFETY_CLOSE_CONFLICT_REARM_TTC_SECONDS:
            conflict_active = False
        if terminals[row] or truncations[row]:
            conflict_active = False
    return alerts


def event_warnings(rows, event_mask, alert_mask, horizon_steps):
    """Per event: whether an alert in its own or previous horizon_steps - 1 rows warned it, and the lead in steps."""
    event_rows = np.flatnonzero(event_mask)
    window_start_rows = np.maximum(
        event_rows - horizon_steps + 1, rows.episode_start_rows[rows.episode_ids[event_rows]]
    )
    first_alert_rows = next_event_rows(rows, alert_mask)[window_start_rows]
    warned = (first_alert_rows >= 0) & (first_alert_rows <= event_rows)
    lead_steps = np.where(warned, event_rows - first_alert_rows + 1, 0)
    return event_rows, warned, lead_steps


def bootstrap_ratio_interval(numerators_by_episode, denominators_by_episode, episode_weights):
    """Percentile interval of sum(numerator) / sum(denominator) over episode-resampling weights."""
    numerators = episode_weights @ numerators_by_episode
    denominators = episode_weights @ denominators_by_episode
    ratios = numerators[denominators > 0] / denominators[denominators > 0]
    if len(ratios) == 0:
        return None
    tail = (1.0 - CONFIDENCE_LEVEL) / 2.0
    return [float(np.quantile(ratios, tail)), float(np.quantile(ratios, 1.0 - tail))]


def alert_metrics(rows, decision_indices, labels, event_mask, alert_mask, horizon_steps, episode_weights):
    """Row precision/recall and event warning recall/lead for one alert mask, with episode-bootstrap intervals."""
    decision_alerts = alert_mask[decision_indices]
    decision_labels = labels[decision_indices]
    decision_episodes = rows.sample_indices(decision_indices)
    episode_count = rows.sampled_episode_count
    alerted_positive_by_episode = np.bincount(
        decision_episodes, weights=decision_alerts & decision_labels, minlength=episode_count
    )
    alert_by_episode = np.bincount(decision_episodes, weights=decision_alerts, minlength=episode_count)
    positive_by_episode = np.bincount(decision_episodes, weights=decision_labels, minlength=episode_count)

    event_rows, warned, lead_steps = event_warnings(rows, event_mask, alert_mask, horizon_steps)
    event_episodes = rows.sample_indices(event_rows)
    warned_by_episode = np.bincount(event_episodes, weights=warned, minlength=episode_count)
    event_by_episode = np.bincount(event_episodes, minlength=episode_count).astype(np.float64)

    alert_count = int(decision_alerts.sum())
    positive_count = int(decision_labels.sum())
    event_count = len(event_rows)
    return {
        "alert_rate": alert_count / len(decision_indices),
        "precision": float(alerted_positive_by_episode.sum() / alert_count) if alert_count else None,
        "precision_ci": bootstrap_ratio_interval(alerted_positive_by_episode, alert_by_episode, episode_weights),
        "recall": float(alerted_positive_by_episode.sum() / positive_count) if positive_count else None,
        "recall_ci": bootstrap_ratio_interval(alerted_positive_by_episode, positive_by_episode, episode_weights),
        "event_count": event_count,
        "event_warning_recall": float(warned.mean()) if event_count else None,
        "event_warning_recall_ci": bootstrap_ratio_interval(warned_by_episode, event_by_episode, episode_weights),
        "median_lead_seconds": float(np.median(lead_steps[warned]) * rows.dt_seconds) if warned.any() else None,
    }


def realized_discounted_hazard(rows):
    """(1 - gamma_c) * sum_k gamma_c^k * active_hazard[t + k] within the episode: the critic's target in trace rows."""
    gamma = rows.gamma_c
    longest_episode_steps = int(rows.row_in_episode.max()) + 1
    if longest_episode_steps * -math.log(gamma) > MAX_DISCOUNT_EXPONENT:
        raise ValueError("episodes are too long for this gamma_c to discount without underflow")
    weights = gamma ** rows.row_in_episode.astype(np.float64)
    # training masks a stopped agent, so its hazard stops counting after the stopping event
    weighted_hazards = weights * rows.columns["active_hazard"].astype(np.float64) * rows.decision_rows
    suffix_sums = np.r_[np.cumsum(weighted_hazards[::-1])[::-1], 0.0]
    episode_end_rows = np.r_[rows.episode_start_rows[1:], rows.row_count]
    episode_suffix = suffix_sums[:-1] - suffix_sums[episode_end_rows[rows.episode_ids]]
    return (1.0 - gamma) * episode_suffix / weights


def calibration_bins(predictions, realized):
    """Mean prediction against mean realized target per prediction decile."""
    bin_edges = np.quantile(predictions, np.linspace(0.0, 1.0, CALIBRATION_BIN_COUNT + 1))
    bin_indices = np.clip(np.searchsorted(bin_edges, predictions, side="right") - 1, 0, CALIBRATION_BIN_COUNT - 1)
    bins = []
    for bin_index in range(CALIBRATION_BIN_COUNT):
        in_bin = bin_indices == bin_index
        if not in_bin.any():
            continue
        bins.append(
            {
                "row_count": int(in_bin.sum()),
                "mean_prediction": float(predictions[in_bin].mean()),
                "mean_realized": float(realized[in_bin].mean()),
            }
        )
    return bins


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
    rankings = {score_name: ScoreRanking(score[decision_indices]) for score_name, score in scores.items()}
    rule_alert_rate = float(rule_alerts[decision_indices].mean())
    named_alert_rates = {str(rate): rate for rate in alert_rates}
    if rule_alert_rate > 0.0:
        named_alert_rates[RULE_ALERT_RATE_NAME] = rule_alert_rate

    rng = np.random.default_rng(bootstrap_seed)
    episode_count = rows.sampled_episode_count
    episode_weights = rng.multinomial(
        episode_count, np.full(episode_count, 1.0 / episode_count), size=bootstrap_count
    ).astype(np.float64)

    alert_masks = {}
    for score_name, score in scores.items():
        for rate_name, rate in named_alert_rates.items():
            decision_alerts, threshold = fixed_alert_mask(score[decision_indices], rate)
            alert_mask = np.zeros(rows.row_count, dtype=np.bool_)
            alert_mask[decision_indices] = decision_alerts
            alert_masks[score_name, rate_name] = (alert_mask, threshold)

    score_reports = {score_name: {} for score_name in scores}
    rule_report = {}
    for event_name, event_mask in events.items():
        for score_name in scores:
            score_reports[score_name][event_name] = {}
        rule_report[event_name] = {}
        for horizon_seconds in warning_horizons_seconds:
            horizon_steps = rows.steps_for_seconds(horizon_seconds)
            labels = future_event_labels(rows, event_mask, horizon_steps)
            for score_name in scores:
                horizon_report = ranking_metrics(rankings[score_name], labels[decision_indices])
                horizon_report["horizon_steps"] = horizon_steps
                horizon_report["alert_rates"] = {}
                for rate_name in named_alert_rates:
                    alert_mask, threshold = alert_masks[score_name, rate_name]
                    horizon_report["alert_rates"][rate_name] = {
                        "threshold": threshold,
                        **alert_metrics(
                            rows, decision_indices, labels, event_mask, alert_mask, horizon_steps, episode_weights
                        ),
                    }
                score_reports[score_name][event_name][str(horizon_seconds)] = horizon_report
            rule_report[event_name][str(horizon_seconds)] = alert_metrics(
                rows, decision_indices, labels, event_mask, rule_alerts, horizon_steps, episode_weights
            )

    realized = realized_discounted_hazard(rows)
    return {
        "dt_seconds": rows.dt_seconds,
        "gamma_c": rows.gamma_c,
        "transition_count": rows.row_count,
        "decision_transition_count": len(decision_indices),
        "episode_count": rows.sampled_episode_count,
        "event_counts": {event_name: int(event_mask.sum()) for event_name, event_mask in events.items()},
        "alert_rates": named_alert_rates,
        "bootstrap": {"count": bootstrap_count, "seed": bootstrap_seed, "confidence_level": CONFIDENCE_LEVEL},
        "scores": score_reports,
        "ttc_dtc_rule": rule_report,
        "safety_value_calibration": calibration_bins(
            columns["safety_value"][decision_indices].astype(np.float64), realized[decision_indices]
        ),
    }
