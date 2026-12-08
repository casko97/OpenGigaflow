import numpy as np
import pytest

from opengigaflow.ocean.evaluation_utils.safety_critic_metrics import (
    analyze_trace,
    future_safety_labels,
    ttc_dtc_hazard_entry_alerts,
    ttc_dtc_event_alignment,
    warning_metrics_for_events,
    post_event_detection_metrics,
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


def test_ttc_dtc_event_alignment_reports_observation_timing_around_an_event():
    alignment = ttc_dtc_event_alignment(
        safety_costs=np.array([0.0, 0.0, 1.0, 0.0]),
        ttc_seconds=np.array([4.0, 1.0, 4.0, 1.0]),
        clearance_meters=np.ones(4),
        agent_ids=np.zeros(4, dtype=np.int32),
        step_indices=np.arange(4),
        terminals=np.array([False, False, False, True]),
        truncations=np.zeros(4, dtype=bool),
    )

    assert alignment == {
        "event_count": 1,
        "previous_observation_hazard_fraction": 1.0,
        "current_observation_hazard_fraction": 0.0,
        "following_observation_hazard_fraction": 1.0,
    }


def test_critic_warning_metrics_measure_alerts_before_ttc_dtc_entries():
    metrics = warning_metrics_for_events(
        event_mask=np.array([False, False, True, False, True]),
        agent_ids=np.zeros(5, dtype=np.int32),
        step_indices=np.arange(5),
        terminals=np.array([False, False, False, False, True]),
        truncations=np.zeros(5, dtype=bool),
        alert_mask=np.array([True, False, False, True, False]),
        horizon_steps=2,
    )

    assert metrics["event_count"] == 2
    assert metrics["warned_event_count"] == 2
    assert metrics["event_warning_recall"] == 1.0
    assert metrics["mean_warning_lead_steps"] == pytest.approx(1.5)


def test_analyze_trace_reports_critic_warning_recall_across_horizons():
    report = analyze_trace(
        {
            "prediction": np.array([0.9, 0.1, 0.2, 0.8]),
            "safety_cost": np.zeros(4),
            "agent_id": np.zeros(4, dtype=np.int32),
            "step_index": np.arange(4),
            "terminal": np.array([False, False, False, True]),
            "truncation": np.zeros(4, dtype=bool),
            "ttc_seconds": np.array([4.0, 4.0, 1.0, 1.0]),
            "clearance_meters": np.ones(4),
            "close_conflict": np.zeros(4),
        },
        dt_seconds=1.0,
        alert_rate=0.25,
        warning_horizons_seconds=(1.0, 2.0),
    )

    by_horizon = report["critic_for_ttc_dtc_entries_by_horizon_seconds"]
    assert by_horizon["1.0"]["event_warning_recall"] == 0.0
    assert by_horizon["2.0"]["event_warning_recall"] == 1.0


def test_analyze_trace_reports_close_conflict_warning_recall_across_horizons():
    report = analyze_trace(
        {
            "prediction": np.array([0.9, 0.1, 0.2, 0.8]),
            "safety_cost": np.zeros(4),
            "agent_id": np.zeros(4, dtype=np.int32),
            "step_index": np.arange(4),
            "terminal": np.array([False, False, False, True]),
            "truncation": np.zeros(4, dtype=bool),
            "ttc_seconds": np.full(4, 4.0),
            "clearance_meters": np.ones(4),
            "close_conflict": np.array([0.0, 0.0, 1.0, 0.0]),
        },
        dt_seconds=1.0,
        alert_rate=0.25,
        warning_horizons_seconds=(1.0, 2.0),
    )

    by_horizon = report["critic_for_close_conflict_entries_by_horizon_seconds"]
    assert by_horizon["1.0"]["event_warning_recall"] == 0.0
    assert by_horizon["2.0"]["event_warning_recall"] == 1.0


def test_post_event_detection_metrics_exclude_alerts_before_the_event():
    metrics = post_event_detection_metrics(
        event_mask=np.array([False, False, True, False, False]),
        agent_ids=np.zeros(5, dtype=np.int32),
        step_indices=np.arange(5),
        terminals=np.array([False, False, False, False, True]),
        truncations=np.zeros(5, dtype=bool),
        alert_mask=np.array([True, False, False, True, False]),
        horizon_steps=1,
    )

    assert metrics["event_count"] == 1
    assert metrics["detected_event_count"] == 1
    assert metrics["post_event_detection_recall"] == 1.0
    assert metrics["mean_detection_delay_steps"] == 1.0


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
