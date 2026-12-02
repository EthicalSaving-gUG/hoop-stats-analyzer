import pytest
from hoop_stats.benchmark_evaluator import (
    BenchmarkEvaluator,
    OFFICIAL_GROUND_TRUTH_UFFENHEIM,
    get_ground_truth_for_match,
    has_ground_truth,
)


def test_benchmark_evaluator_init():
    evaluator = BenchmarkEvaluator()
    assert evaluator.gt["team"] == "SB Uffenheim"
    assert evaluator.gt["final_score"]["uffenheim"] == 55
    assert len(evaluator.gt["players"]) == 6


def test_evaluate_team_totals_exact_match():
    evaluator = BenchmarkEvaluator()
    perfect_detected = {
        "points": 55,
        "fgm": 17,
        "fga": 56,
        "fg2m": 10,
        "fg2a": 37,
        "fg3m": 7,
        "fg3a": 19,
        "efg_pct": 0.366,
        "ts_pct": 0.408,
    }
    res = evaluator.evaluate_team_totals(perfect_detected)
    assert res["points"]["delta"] == 0
    assert res["points"]["accuracy_pct"] == 100.0
    assert res["fgm"]["accuracy_pct"] == 100.0


def test_evaluate_player_recognition():
    evaluator = BenchmarkEvaluator()
    detected = ["11", "26", "20", "99", "Unknown"]
    res = evaluator.evaluate_player_recognition(detected)
    assert "11" in res["matched_jerseys"]
    assert "26" in res["matched_jerseys"]
    assert "20" in res["matched_jerseys"]
    assert res["recall_pct"] == 50.0  # 3 of 6
    assert res["precision_pct"] == 75.0  # 3 of 4 valid detected


def test_unregistered_match_has_no_ground_truth():
    assert has_ground_truth(2) is True
    assert has_ground_truth(4) is True
    assert has_ground_truth(5) is False
    assert get_ground_truth_for_match(5) is None
    ev5 = BenchmarkEvaluator(match_id=5)
    assert ev5.has_ground_truth is False
    assert ev5.evaluate_team_totals({"points": 73}) == {}
    rec = ev5.evaluate_player_recognition(["11", "20"])
    assert rec["gt_jerseys"] == []
    assert rec["matched_jerseys"] == []


def test_merge_worker_results_combines_quarters_chronologically():
    from run_game_evaluation import merge_worker_results, _empty_team_counters

    h1 = _empty_team_counters()
    h1["points"], h1["fgm"], h1["fga"] = 12, 5, 10
    h2 = _empty_team_counters()
    h2["points"], h2["fgm"], h2["fga"] = 18, 7, 14

    a1 = _empty_team_counters()
    a1["points"] = 10
    a2 = _empty_team_counters()
    a2["points"] = 15

    res = merge_worker_results(
        [
            {
                "seg_idx": 1,
                "processed_frames": 200,
                "home_events": h2,
                "away_events": a2,
                "detected_jerseys": ["20", "35"],
                "canonical_players": {
                    "20": {"jersey": "20", "points": 8, "fgm": 3, "fga": 6, "associated_tracks": [1000004]}
                },
                "clips": [
                    {
                        "clip_id": "x", "event_type": "SHOT_MAKE", "player_id": 4, "jersey": "20",
                        "team": "home", "event_frame": 45000, "start_frame": 44925, "end_frame": 45060,
                        "start_time_s": 1497.5, "end_time_s": 1502.0, "duration_s": 4.5,
                        "description": "Q2 2PT", "points": 2, "zone": "paint", "metadata": {}, "clip_filename": "x.mp4",
                    }
                ],
                "confirmed_refs_count": 3,
            },
            {
                "seg_idx": 0,
                "processed_frames": 180,
                "home_events": h1,
                "away_events": a1,
                "detected_jerseys": ["20"],
                "canonical_players": {
                    "20": {"jersey": "20", "points": 6, "fgm": 2, "fga": 4, "associated_tracks": [12]}
                },
                "clips": [
                    {
                        "clip_id": "y", "event_type": "SHOT_MAKE", "player_id": 12, "jersey": "20",
                        "team": "home", "event_frame": 15000, "start_frame": 14925, "end_frame": 15060,
                        "start_time_s": 497.5, "end_time_s": 502.0, "duration_s": 4.5,
                        "description": "Q1 3PT", "points": 3, "zone": "above_the_break_three", "metadata": {}, "clip_filename": "y.mp4",
                    }
                ],
                "confirmed_refs_count": 2,
            },
        ]
    )

    assert res["total_inferences"] == 380
    assert res["tracked_events"]["points"] == 30
    assert res["away_events"]["points"] == 25
    assert res["canonical_summary"]["20"]["points"] == 14
    assert res["canonical_summary"]["20"]["associated_tracks"] == [12, 1000004]
    assert [c.event_frame for c in res["clip_registry"].clips] == [15000, 45000]
    assert res["clip_registry"].clips[0].clip_id == "clip_0001_shot_make"
