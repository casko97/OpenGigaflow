import numpy as np
import pytest

from opengigaflow.ocean.evaluation_utils.safety_critic_metrics import (
    TraceRows,
    action_q_diagnostics,
    analyze_trace,
    event_warnings,
    future_event_labels,
    realized_discounted_hazard,
    reconstruct_scenario_ids,
    ttc_dtc_hazard_entry_alerts,
)


def _trace(row_count, gamma_c=0.5, **columns):
    trace = {
        "safety_value": np.zeros(row_count),
        "task_value": np.zeros(row_count),
        "ttc_seconds": np.full(row_count, 5.0),
        "clearance_meters": np.full(row_count, 10.0),
        "safety_cost": np.zeros(row_count),
        "collision": np.zeros(row_count),
        "offroad": np.zeros(row_count),
        "close_conflict": np.zeros(row_count),
        "active_hazard": np.zeros(row_count),
        "terminal": np.zeros(row_count, dtype=bool),
        "truncation": np.zeros(row_count, dtype=bool),
        "agent_id": np.zeros(row_count, dtype=np.int32),
        "decision_mask": np.ones(row_count, dtype=bool),
        "step_index": np.arange(row_count),
        "dt_seconds": np.float64(1.0),
        "gamma_c": np.float64(gamma_c),
    }
    trace.update(columns)
    return trace


def test_trace_rows_split_episodes_by_agent_and_episode_end():
    rows = TraceRows(
        _trace(
            6,
            agent_id=np.array([1, 0, 1, 0, 1, 0]),
            step_index=np.array([0, 0, 1, 1, 2, 2]),
            terminal=np.array([False, True, False, False, False, False]),
        )
    )

    assert rows.columns["agent_id"].tolist() == [0, 0, 0, 1, 1, 1]
    assert rows.episode_ids.tolist() == [0, 1, 1, 2, 2, 2]
    assert rows.row_in_episode.tolist() == [0, 0, 1, 0, 1, 2]


def test_only_episodes_with_decisions_are_resampled():
    rows = TraceRows(
        _trace(
            6,
            terminal=np.array([False, True, False, True, False, False]),
            decision_mask=np.array([True, True, False, False, True, False]),
        )
    )

    assert rows.episode_count == 3
    assert rows.sampled_episode_count == 2
    assert rows.sample_indices(np.array([0, 4])).tolist() == [0, 1]


def test_future_event_labels_include_the_row_outcome_and_stop_at_episode_end():
    rows = TraceRows(_trace(6, terminal=np.array([False, False, True, False, False, False])))
    events = np.array([False, False, False, True, False, False])

    assert future_event_labels(rows, events, horizon_steps=2).tolist() == [False, False, False, True, False, False]
    events = np.array([False, False, True, False, False, False])
    assert future_event_labels(rows, events, horizon_steps=2).tolist() == [False, True, True, False, False, False]


def test_event_warnings_count_alerts_within_the_horizon_and_report_lead():
    rows = TraceRows(_trace(6))
    events = np.array([False, False, False, True, False, False])
    alerts = np.array([True, True, False, False, False, False])

    _, warned, lead_steps = event_warnings(rows, events, alerts, horizon_steps=3)

    assert warned.tolist() == [True]
    assert lead_steps.tolist() == [3]
    _, warned, _ = event_warnings(rows, events, alerts, horizon_steps=2)
    assert warned.tolist() == [False]


def test_realized_discounted_hazard_matches_the_scaled_target_and_stops_after_a_stop():
    rows = TraceRows(
        _trace(
            4,
            gamma_c=0.5,
            active_hazard=np.array([0.0, 1.0, 1.0, 1.0]),
            collision=np.array([0.0, 1.0, 0.0, 0.0]),
            decision_mask=np.array([True, True, False, False]),
        )
    )

    np.testing.assert_allclose(realized_discounted_hazard(rows), [0.25, 0.5, 0.0, 0.0])


def test_ttc_dtc_rule_alerts_on_hazard_entry_and_rearms_after_safe_ttc():
    alerts = ttc_dtc_hazard_entry_alerts(
        ttc_seconds=np.array([4.0, 1.0, 1.0, 2.0, 4.0, 1.0]),
        clearance_meters=np.ones(6),
        agent_ids=np.zeros(6, dtype=np.int32),
        step_indices=np.arange(6),
        terminals=np.zeros(6, dtype=bool),
        truncations=np.zeros(6, dtype=bool),
    )

    assert alerts.tolist() == [False, True, False, False, False, True]


def _scored_trace():
    collision = np.zeros(20)
    collision[[4, 14]] = 1.0
    terminal = np.zeros(20, dtype=bool)
    terminal[[9, 19]] = True
    safety_value = np.full(20, 0.01)
    safety_value[[3, 4, 13, 14]] = 0.9
    ttc_seconds = np.full(20, 5.0)
    ttc_seconds[[0, 2, 10, 12]] = 1.0
    decision_mask = np.ones(20, dtype=bool)
    decision_mask[[5, 6, 7, 8, 9, 15, 16, 17, 18, 19]] = False
    return _trace(
        20,
        decision_mask=decision_mask,
        safety_value=safety_value,
        task_value=-safety_value,
        ttc_seconds=ttc_seconds,
        clearance_meters=np.ones(20),
        collision=collision,
        safety_cost=collision,
        active_hazard=collision,
        terminal=terminal,
    )


def test_analyze_trace_compares_scores_at_matched_alert_rates():
    report = analyze_trace(_scored_trace(), warning_horizons_seconds=(2.0,), alert_rates=(0.25,), bootstrap_count=50)

    assert report["event_counts"]["collision"] == 2
    assert report["decision_transition_count"] == 10
    assert report["alert_rates"]["rule"] == pytest.approx(0.4)
    critic = report["scores"]["safety_value"]["collision"]["2.0"]
    assert critic["auroc"] == 1.0
    assert critic["alert_rates"]["rule"]["event_warning_recall"] == 1.0
    assert critic["alert_rates"]["rule"]["median_lead_seconds"] == 2.0
    ttc = report["scores"]["negative_ttc_seconds"]["collision"]["2.0"]
    assert ttc["alert_rates"]["rule"]["event_warning_recall"] == 0.0
    assert report["ttc_dtc_rule"]["collision"]["2.0"]["event_warning_recall"] == 0.0
    assert set(report["scores"]) == {
        "safety_value",
        "negative_task_value",
        "negative_ttc_seconds",
        "negative_clearance_meters",
    }


def test_analyze_trace_bootstrap_intervals_are_seeded_and_bracket_the_estimate():
    first = analyze_trace(_scored_trace(), warning_horizons_seconds=(2.0,), alert_rates=(0.25,), bootstrap_count=50)
    second = analyze_trace(_scored_trace(), warning_horizons_seconds=(2.0,), alert_rates=(0.25,), bootstrap_count=50)

    first_rate = first["scores"]["safety_value"]["collision"]["2.0"]["alert_rates"]["0.25"]
    second_rate = second["scores"]["safety_value"]["collision"]["2.0"]["alert_rates"]["0.25"]
    assert first_rate["recall_ci"] == second_rate["recall_ci"]
    assert first_rate["recall_ci"][0] <= first_rate["recall"] <= first_rate["recall_ci"][1]


def test_analyze_trace_reports_calibration_bins():
    report = analyze_trace(_scored_trace(), warning_horizons_seconds=(1.0,), alert_rates=(0.25,), bootstrap_count=10)

    bins = report["safety_value_calibration"]
    assert sum(calibration_bin["row_count"] for calibration_bin in bins) == report["decision_transition_count"]
    assert bins[-1]["mean_prediction"] == pytest.approx(0.9)


def test_analyze_trace_rejects_traces_without_dt():
    trace = _scored_trace()
    trace.pop("dt_seconds")

    with pytest.raises(ValueError, match="dt_seconds"):
        analyze_trace(trace)


def test_calibrated_threshold_is_fit_on_leading_scenes_and_tested_on_the_rest():
    calibration = {
        "scenario_count": 1,
        "scenario_length_steps": 10,
        "agents_per_worker": 1,
        "worker_count": 1,
        "alert_rate": 0.4,
    }

    report = analyze_trace(
        _scored_trace(), warning_horizons_seconds=(2.0,), bootstrap_count=10, calibration=calibration
    )

    calibrated = report["fixed_threshold_calibration"]
    assert calibrated["test_scenario_count"] == 1
    assert calibrated["test"]["threshold"] == pytest.approx(0.9)
    assert calibrated["test"]["decision_transition_count"] == 5
    test_collision = calibrated["test"]["events"]["collision"]["2.0"]
    assert test_collision["event_count"] == 1
    assert test_collision["alert_rate"] == pytest.approx(0.4)
    assert test_collision["event_warning_recall"] == 1.0


def test_frozen_threshold_is_applied_without_re_ranking():
    report = analyze_trace(_scored_trace(), warning_horizons_seconds=(2.0,), bootstrap_count=10, risk_threshold=0.5)

    collision = report["fixed_threshold_evaluation"]["events"]["collision"]["2.0"]
    assert collision["alert_rate"] == pytest.approx(0.4)
    assert collision["event_warning_recall"] == 1.0


def test_threshold_options_are_exclusive_and_scenes_must_be_contiguous():
    with pytest.raises(ValueError, match="cannot be combined"):
        analyze_trace(_scored_trace(), risk_threshold=0.5, calibration={})
    with pytest.raises(ValueError, match="contiguous"):
        reconstruct_scenario_ids(np.array([0, 0]), np.array([0, 25]), 10, 1, 1)


def test_action_q_diagnostics_summarize_policy_and_shadow_choices():
    row_count = 4
    trace = _trace(
        row_count,
        decision_mask=np.array([True, True, True, False]),
        action_cost=np.array([0.4, 0.1, 0.3, 0.9]),
        policy_action=np.array([2, 0, 1, 1]),
        lowest_cost_action=np.array([1, 0, 1, 0]),
        policy_action_cost_rank=np.array([3, 1, 1, 5]),
        policy_action_excess_cost=np.array([0.3, 0.0, 0.0, 0.8]),
        shadow_action=np.array([1, 0, 1, 0]),
        shadow_cost=np.array([0.1, 0.1, 0.3, 0.1]),
        shadow_candidate_probability=np.full((row_count, 3), 0.25),
    )

    report = action_q_diagnostics(TraceRows(trace))

    assert report["decision_transition_count"] == 3
    assert report["policy_takes_lowest_cost_fraction"] == pytest.approx(2 / 3)
    assert report["shadow_override_fraction"] == pytest.approx(1 / 3)
    assert report["mean_shadow_cost_reduction"] == pytest.approx(0.1)
    assert report["mean_shadow_candidate_probability_mass"] == pytest.approx(0.75)
    assert action_q_diagnostics(TraceRows(_trace(row_count))) == {"available": False}
