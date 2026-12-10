import numpy as np
import pytest

from opengigaflow.ocean.evaluation_utils.safety_critic_metrics import (
    TraceRows,
    analyze_trace,
    event_warnings,
    future_event_labels,
    realized_discounted_hazard,
    ttc_dtc_hazard_entry_alerts,
    ttc_dtc_event_alignment,
    warning_metrics_for_events,
    post_event_detection_metrics,
    calibrate_active_hazard_threshold,
    evaluate_active_hazard_threshold,
    reconstruct_scenario_ids,
)


def test_future_safety_labels_do_not_cross_episode_boundaries():
    labels = future_safety_labels(
        safety_costs=np.array([0.0, 0.0, 1.0, 0.0]),
        agent_ids=np.array([0, 0, 0, 0]),
        step_indices=np.array([0, 1, 2, 3]),
        terminals=np.array([False, True, False, False]),
        truncations=np.zeros(4, dtype=bool),
        horizon_steps=2,
    )

    assert labels.tolist() == [False, False, True, False]


def test_analyze_trace_reports_perfect_ranking_and_fixed_alert_metrics():
    report = analyze_trace(
        {
            "prediction": np.array([0.1, 0.9, 0.2, 0.8]),
            "safety_cost": np.array([0.0, 1.0, 0.0, 1.0]),
            "agent_id": np.zeros(4, dtype=np.int32),
            "step_index": np.arange(4),
            "terminal": np.array([False, False, False, True]),
            "truncation": np.zeros(4, dtype=bool),
            "ttc_seconds": np.array([4.0, 1.0, 4.0, 1.0]),
            "clearance_meters": np.array([3.0, 1.0, 3.0, 1.0]),
            "close_conflict": np.array([0.0, 1.0, 0.0, 1.0]),
        },
        dt_seconds=1.0,
        horizon_seconds=1.0,
        alert_rate=0.5,
    )

    assert report["horizon_steps"] == 1
    assert report["positive_rate"] == 0.5
    assert report["auroc"] == 1.0
    assert report["average_precision"] == 1.0
    assert report["alert_precision"] == 1.0
    assert report["alert_recall"] == 1.0
    assert report["ttc_dtc_rule"]["alert_precision"] == 1.0
    assert report["ttc_dtc_rule"]["alert_recall"] == 1.0


def test_analyze_trace_reports_action_q_policy_choice_diagnostics():
    report = analyze_trace(
        {
            "prediction": np.array([0.2, 0.4, 0.3]),
            "safety_cost": np.zeros(3),
            "agent_id": np.zeros(3, dtype=np.int32),
            "step_index": np.arange(3),
            "terminal": np.array([False, False, True]),
            "truncation": np.zeros(3, dtype=bool),
            "ttc_seconds": np.full(3, 4.0),
            "clearance_meters": np.full(3, 4.0),
            "close_conflict": np.zeros(3),
            "action_q_available": np.array([True, True, True]),
            "policy_action": np.array([2, 1, 0]),
            "lowest_risk_action": np.array([2, 0, 0]),
            "policy_action_risk_rank": np.array([1, 3, 2]),
            "policy_action_excess_risk": np.array([0.0, 0.4, 0.0]),
            "shadow_available": np.array([True, True, True]),
            "shadow_action": np.array([2, 0, 0]),
            "shadow_risk": np.array([0.2, 0.1, 0.3]),
            "shadow_candidate_action": np.array([[2, 1, 0], [1, 0, 2], [0, 2, 1]]),
            "shadow_candidate_risk": np.array([[0.2, 0.3, 0.4], [0.4, 0.1, 0.5], [0.3, 0.4, 0.5]]),
            "shadow_candidate_probability": np.array([[0.7, 0.2, 0.1], [0.6, 0.3, 0.1], [0.5, 0.3, 0.2]]),
        },
        dt_seconds=1.0,
    )

    assert report["action_q"] == {
        "available": True,
        "transition_count": 3,
        "policy_selects_lowest_risk_fraction": pytest.approx(2 / 3),
        "mean_policy_action_risk_rank": pytest.approx(2.0),
        "median_policy_action_risk_rank": 2.0,
        "mean_policy_action_excess_risk": pytest.approx(2 / 15),
        "median_policy_action_excess_risk": 0.0,
        "shadow_selector": {
            "available": True,
            "transition_count": 3,
            "candidate_count": 3,
            "override_fraction": pytest.approx(1 / 3),
            "mean_risk_reduction": pytest.approx(0.1),
            "median_risk_reduction": 0.0,
            "mean_candidate_probability_mass": 1.0,
        },
    }


def test_analyze_trace_rejects_no_positive_or_negative_case_for_ranking_metrics():
    report = analyze_trace(
        {
            "prediction": np.array([0.1, 0.2]),
            "safety_cost": np.zeros(2),
            "agent_id": np.zeros(2, dtype=np.int32),
            "step_index": np.arange(2),
            "terminal": np.array([False, True]),
            "truncation": np.zeros(2, dtype=bool),
            "ttc_seconds": np.full(2, 3.0),
            "clearance_meters": np.full(2, 3.0),
            "close_conflict": np.zeros(2),
        },
        dt_seconds=1.0,
    )

    assert report["auroc"] is None
    assert report["average_precision"] is None


def test_analyze_trace_reports_warning_lead_time_before_new_safety_events():
    report = analyze_trace(
        {
            "prediction": np.array([0.9, 0.8, 0.1, 0.7, 0.2]),
            "safety_cost": np.array([0.0, 0.0, 1.0, 0.0, 1.0]),
            "agent_id": np.zeros(5, dtype=np.int32),
            "step_index": np.arange(5),
            "terminal": np.array([False, False, False, False, True]),
            "truncation": np.zeros(5, dtype=bool),
            "ttc_seconds": np.array([3.0, 3.0, 1.0, 3.0, 1.0]),
            "clearance_meters": np.array([3.0, 3.0, 1.0, 3.0, 1.0]),
            "close_conflict": np.array([0.0, 0.0, 1.0, 0.0, 1.0]),
        },
        dt_seconds=0.1,
        horizon_seconds=0.2,
        alert_rate=0.6,
    )

    assert report["event_count"] == 2
    assert report["warned_event_count"] == 2
    assert report["event_warning_recall"] == 1.0
    assert report["mean_warning_lead_seconds"] == pytest.approx(0.15)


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


def test_analyze_trace_reports_alert_coverage_while_hazards_are_active():
    report = analyze_trace(
        {
            "prediction": np.array([0.9, 0.8, 0.2, 0.1]),
            "safety_cost": np.array([0.0, 1.0, 0.0, 0.0]),
            "active_hazard": np.array([0.0, 1.0, 1.0, 0.0]),
            "agent_id": np.zeros(4, dtype=np.int32),
            "step_index": np.arange(4),
            "terminal": np.array([False, False, False, True]),
            "truncation": np.zeros(4, dtype=bool),
            "ttc_seconds": np.full(4, 4.0),
            "clearance_meters": np.ones(4),
            "close_conflict": np.array([0.0, 1.0, 0.0, 0.0]),
        },
        dt_seconds=1.0,
        alert_rate=0.5,
    )

    active_hazard = report["active_hazard"]
    assert active_hazard["current_alert_coverage"] == {
        "alert_count": 2,
        "alert_rate": 0.5,
        "alert_precision": 0.5,
        "alert_recall": 0.5,
    }
    assert active_hazard["future_hazard_ranking"]["positive_rate"] == 0.75


def test_fixed_threshold_calibration_uses_complete_reconstructed_scenes():
    agent_ids = np.tile(np.arange(4), 4)
    step_indices = np.repeat(np.arange(4), 4)
    scenario_ids = reconstruct_scenario_ids(agent_ids, step_indices, 2, 2, 2)
    np.testing.assert_array_equal(scenario_ids, np.repeat([0, 1, 0, 1, 2, 3, 2, 3], 2))

    prediction_by_scenario = np.array([0.1, 0.2, 0.3, 0.4])
    report = calibrate_active_hazard_threshold(
        {
            "prediction": prediction_by_scenario[scenario_ids],
            "active_hazard": scenario_ids == 2,
            "close_conflict": np.zeros(16),
            "agent_id": agent_ids,
            "step_index": step_indices,
            "terminal": np.isin(step_indices, [1, 3]),
            "truncation": np.zeros(16, dtype=bool),
        },
        dt_seconds=1.0,
        scenario_length_steps=2,
        agents_per_worker=2,
        num_workers=2,
        calibration_scenario_count=2,
        calibration_alert_rate=0.25,
    )

    assert report["threshold"] == 0.2
    assert report["calibration"] == {
        "scenario_count": 2,
        "transition_count": 8,
        "target_alert_rate": 0.25,
        "actual_alert_rate": 0.5,
    }
    assert report["test"]["scenario_count"] == 2
    assert report["test"]["alert_rate"] == 1.0


def test_fixed_threshold_evaluation_does_not_re_rank_trace_scores():
    report = evaluate_active_hazard_threshold(
        {
            "prediction": np.array([0.2, 0.4, 0.6, 0.8]),
            "active_hazard": np.array([0.0, 0.0, 1.0, 1.0]),
            "close_conflict": np.array([0.0, 0.0, 1.0, 0.0]),
            "agent_id": np.zeros(4, dtype=np.int32),
            "step_index": np.arange(4),
            "terminal": np.array([False, False, False, True]),
            "truncation": np.zeros(4, dtype=bool),
        },
        dt_seconds=1.0,
        threshold=0.5,
    )

    assert report["threshold"] == 0.5
    assert report["alert_rate"] == 0.5
    assert report["current_active_hazard"]["alert_recall"] == 1.0


def test_analyze_trace_excludes_held_truncated_rows_from_alert_ranking():
    report = analyze_trace(
        {
            "prediction": np.array([0.1, 0.9, 100.0, 100.0]),
            "safety_cost": np.zeros(4),
            "active_hazard": np.array([0.0, 1.0, 0.0, 0.0]),
            "agent_id": np.zeros(4, dtype=np.int32),
            "step_index": np.arange(4),
            "terminal": np.array([False, False, False, False]),
            "truncation": np.array([False, False, True, True]),
            "ttc_seconds": np.full(4, 4.0),
            "clearance_meters": np.ones(4),
            "close_conflict": np.zeros(4),
        },
        dt_seconds=1.0,
        alert_rate=0.5,
    )

    assert report["transition_count"] == 2
    assert report["active_hazard"]["current_alert_coverage"]["alert_recall"] == 1.0
