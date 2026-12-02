"""
run_game_evaluation.py
======================
Runs the HoopStats video analytics pipeline on a match video
and generates team/player statistics, clip manifests, Coach Report,
and DBB Ground Truth comparison when official scoresheets exist.
Supports SwissTransfer cached downloads, panning single-camera gyms,
dynamic CIE-Lab jersey clustering, referee filtering, PlayerRegistry binding,
and multi-worker quarter parallelism (--workers).
"""

import argparse
from concurrent.futures import ProcessPoolExecutor
from dataclasses import asdict
import json
import math
import os
import warnings
import cv2
import numpy as np

warnings.filterwarnings("ignore", message=".*pin_memory.*")
warnings.filterwarnings("ignore", message=".*torch.ao.quantization.*")

from hoop_stats.benchmark_evaluator import (
    BenchmarkEvaluator,
    get_ground_truth_for_match,
    has_ground_truth,
)
from hoop_stats.coach_report import CoachReportGenerator
from hoop_stats.court_calibrator import AutomatedCourtCalibrator
from hoop_stats.detector import HoopDetector
from hoop_stats.event_detector import EventDetector
from hoop_stats.geometry import CourtGeometry
from hoop_stats.manual_stats import (
    DEFAULT_MATCHES_SCHEDULE,
    OFFICIAL_ROSTER_UFFENHEIM_26_27,
)
from hoop_stats.ocr import JerseyOCR
from hoop_stats.player_registry import PlayerRegistry
from hoop_stats.primitives import Point2D, bbox_to_player
from hoop_stats.referee_detector import RefereeDetector
from hoop_stats.shot_tracker import ShotTracker
from hoop_stats.swisstransfer import download_swisstransfer_video, resolve_swisstransfer_url
from hoop_stats.team_colors import (
    cluster_teams_from_features,
    extract_jersey_lab_signature,
)
from hoop_stats.video_clipper import StatClip, StatClipRegistry


_TURNOVER_COUNTER_KEYS = {
    "TRAVELING": "turnovers_traveling",
    "FEHLPASS_AUS": "turnovers_bad_pass",
    "THREE_SECONDS_VIOLATION": "turnovers_three_seconds",
    "BACKCOURT_VIOLATION": "turnovers_backcourt",
    "PLAYER_OUT_OF_BOUNDS": "turnovers_out_of_bounds",
    "DOUBLE_DRIBBLE": "turnovers_double_dribble",
    "EIGHT_SECONDS_VIOLATION": "turnovers_eight_seconds",
    "FIVE_SECONDS_VIOLATION": "turnovers_five_seconds",
}

_PLAYER_SUM_FIELDS = (
    "points", "fgm", "fga", "fg2m", "fg2a", "fg3m", "fg3a",
    "ftm", "fta", "oreb", "dreb", "reb", "assists", "turnovers",
    "turnovers_traveling", "turnovers_bad_pass", "turnovers_three_seconds",
    "turnovers_backcourt", "turnovers_out_of_bounds", "turnovers_double_dribble",
    "turnovers_eight_seconds", "turnovers_five_seconds",
    "steals", "blocks", "fouls_drawn",
)


def _empty_team_counters() -> dict:
    return {
        "points": 0,
        "fgm": 0,
        "fga": 0,
        "fg2m": 0,
        "fg2a": 0,
        "fg3m": 0,
        "fg3a": 0,
        "ftm": 0,
        "fta": 0,
        "reb": 0,
        "oreb": 0,
        "dreb": 0,
        "assists": 0,
        "turnovers": 0,
        "turnovers_traveling": 0,
        "turnovers_bad_pass": 0,
        "turnovers_three_seconds": 0,
        "turnovers_backcourt": 0,
        "turnovers_out_of_bounds": 0,
        "turnovers_double_dribble": 0,
        "turnovers_eight_seconds": 0,
        "turnovers_five_seconds": 0,
        "steals": 0,
        "blocks": 0,
        "fouls_drawn": 0,
    }


def _is_foreground_spectator(box, fw: int, fh: int) -> bool:
    """Filters oversized partial spectator detections along bottom balcony railings."""
    x1, y1, x2, y2 = float(box[0]), float(box[1]), float(box[2]), float(box[3])
    bw, bh = x2 - x1, y2 - y1
    touches_side_edge = x1 <= 6.0 or x2 >= (fw - 6.0)
    if y2 >= fh * 0.94 and touches_side_edge and y1 >= fh * 0.40:
        if bw > fw * 0.14 or bh > fh * 0.26:
            return True
    return False


def _build_segments(
    total_frames: int,
    multi_quarter: bool,
    full_game: bool,
    start_frame: int,
    max_frames: int,
    frames_per_quarter: int,
) -> list[tuple[str, int, int]]:
    """Builds frame processing windows scaled dynamically to video length."""
    if total_frames <= 0:
        return [("Haupt-Spielphase", start_frame, start_frame + max_frames)]

    if full_game:
        q1 = max(1, total_frames // 4)
        mid = max(q1 + 1, total_frames // 2)
        q3 = max(mid + 1, (total_frames * 3) // 4)
        return [
            ("1. Viertel (Q1)", 0, q1),
            ("2. Viertel (Q2)", q1, mid),
            ("Halbzeit Pause", -1, -1),
            ("3. Viertel (Q3)", mid, q3),
            ("4. Viertel (Q4)", q3, total_frames),
        ]

    if multi_quarter:
        q_len = min(max(300, frames_per_quarter), max(300, total_frames // 5))
        starts = [
            int(total_frames * 0.10),
            int(total_frames * 0.34),
            int(total_frames * 0.61),
            int(total_frames * 0.85),
        ]
        return [
            ("1. Viertel (Q1)", starts[0], min(total_frames, starts[0] + q_len)),
            ("2. Viertel (Q2)", starts[1], min(total_frames, starts[1] + q_len)),
            ("Halbzeit Pause", -1, -1),
            ("3. Viertel (Q3)", starts[2], min(total_frames, starts[2] + q_len)),
            ("4. Viertel (Q4)", starts[3], min(total_frames, starts[3] + q_len)),
        ]

    s_start = max(0, min(start_frame, max(0, total_frames - 1)))
    return [("Haupt-Spielphase", s_start, min(total_frames, s_start + max_frames))]


def _update_referee_vote(
    referee_detector: RefereeDetector,
    ref_votes: dict[int, list[int]],
    confirmed_refs: set[int],
    frame: np.ndarray,
    box,
    obj_id: int,
) -> bool:
    """Evaluates whether obj_id is an official and stabilizes classification by track voting."""
    hits, checks = ref_votes.get(obj_id, [0, 0])
    should_sample = checks < 5 or (checks % 6 == 0)
    if should_sample:
        ev = referee_detector.evaluate_person(frame, bbox=box)
        checks += 1
        if ev.is_referee:
            hits += 1
        ref_votes[obj_id] = [hits, checks]
        if hits >= 2 and (hits / checks) >= 0.50:
            confirmed_refs.add(obj_id)
        elif obj_id in confirmed_refs and checks >= 6 and (hits / checks) < 0.35:
            confirmed_refs.discard(obj_id)
    return obj_id in confirmed_refs or (checks == 1 and hits == 1)


def _record_shot_totals(counters: dict, status: str, is_three: bool, is_ft: bool) -> None:
    if is_three:
        counters["fg3a"] += 1
        counters["fga"] += 1
        if status == "made":
            counters["fg3m"] += 1
            counters["fgm"] += 1
            counters["points"] += 3
    elif is_ft:
        counters["fta"] += 1
        if status == "made":
            counters["ftm"] += 1
            counters["points"] += 1
    else:
        counters["fg2a"] += 1
        counters["fga"] += 1
        if status == "made":
            counters["fg2m"] += 1
            counters["fgm"] += 1
            counters["points"] += 2


def _record_turnover_totals(counters: dict, evt_type: str) -> None:
    counters["turnovers"] += 1
    sub_key = _TURNOVER_COUNTER_KEYS.get(evt_type)
    if sub_key:
        counters[sub_key] += 1


def _resolve_match_meta(match_id: int, target_gt: dict | None) -> tuple[str, str]:
    sched = next((m for m in DEFAULT_MATCHES_SCHEDULE if int(m["spt"]) == int(match_id)), None)
    if target_gt:
        home = target_gt.get("team", "SB Uffenheim")
        opp = target_gt.get("opponent", sched["opponent"] if sched else "Opponent")
        return home, opp
    opp = sched["opponent"] if sched else f"Gegner (SpT {match_id})"
    return "SB Uffenheim", opp


def _reset_tracker_between_segments(tracker) -> None:
    """Clears active stracks on segment jumps without resetting monotonic track IDs."""
    if tracker is None:
        return
    for attr in ("tracked_stracks", "lost_stracks", "removed_stracks"):
        buf = getattr(tracker, attr, None)
        if isinstance(buf, list):
            buf.clear()


def _flush_canonical_player_names(summary: dict, roster_list: list[dict]) -> None:
    name_map = {str(p["jersey"]): p["name"] for p in roster_list}
    for j_num, p_stats in summary.items():
        if not p_stats.get("name") and str(j_num) in name_map:
            p_stats["name"] = name_map[str(j_num)]


def _run_segment_loop(
    cap,
    seg_name: str,
    s_start: int,
    s_end: int,
    fw: int,
    fh: int,
    fps: float,
    total_frames: int,
    skip_frames: int,
    use_sahi: bool,
    home_color: str,
    use_global_homography: bool,
    court_geo: CourtGeometry,
    detector: HoopDetector,
    referee_detector: RefereeDetector,
    ocr: JerseyOCR,
    tracker,
    shot_tracker: ShotTracker,
    event_detector: EventDetector,
    player_registry: PlayerRegistry,
    away_registry: PlayerRegistry,
    clip_registry: StatClipRegistry,
    tracked_events: dict,
    away_events: dict,
    home_jerseys: dict,
    player_teams: dict,
    track_lab_features: dict,
    ref_votes: dict,
    confirmed_refs: set,
    roster_home: list[str],
    total_inferences: int = 0,
    last_foul_frame: int = -99999,
) -> tuple[int, int]:
    """Processes one contiguous frame range and mutates cumulative analytics state."""
    print(f"\n--- Verarbeite {seg_name} (Frames {s_start} bis {s_end}) ---", flush=True)
    _reset_tracker_between_segments(tracker)
    cap.set(cv2.CAP_PROP_POS_FRAMES, s_start)
    frame_idx = s_start
    shot_tracker.ball_history.clear()
    shot_tracker.ball_frame_history.clear()
    shot_tracker.active_shots.clear()
    shot_tracker.player_history.clear()

    prev_ft_mode = False
    last_ball_roi = None
    ball_miss_streak = 0
    rim_focus_boxes: list[tuple[int, int, int, int]] = []

    while cap.isOpened() and frame_idx < s_end:
        if not cap.grab():
            break

        if (frame_idx - s_start) % skip_frames != 0:
            frame_idx += 1
            continue

        ret, frame = cap.retrieve()
        if not ret:
            break

        total_inferences += 1

        # 1. Rim Detection & Active Visible Rim Synchronization (panning-aware)
        if not shot_tracker._rims_detected or (total_inferences % 15 == 1):
            rims = detector.detect_rims(frame)
            if rims:
                shot_tracker.update_rims(rims)
            cv_rim_det = getattr(detector, "_cv_rim_detector", None)
            if cv_rim_det is not None:
                active_rims = cv_rim_det.get_active_rims()
                shot_tracker.visible_rim_indices = {idx for idx, _ in active_rims}
                rim_focus_boxes = [
                    (
                        max(0, int(r.center.x - fw * (0.24 if r.center.x < fw * 0.5 else 0.34))),
                        max(0, int(r.center.y - fh * 0.12)),
                        min(fw, int(r.center.x + fw * (0.34 if r.center.x < fw * 0.5 else 0.24))),
                        min(fh, int(r.center.y + fh * 0.48)),
                    )
                    for _, r in active_rims
                ]
                if not rim_focus_boxes:
                    rim_focus_boxes = [(int(fw * 0.18), int(fh * 0.08), int(fw * 0.82), int(fh * 0.68))]
            elif shot_tracker._rims_detected:
                rim_focus_boxes = shot_tracker.get_rim_focus_boxes()

        # 2. Unified Single-Pass Player + Ball Detection + ByteTrack
        use_court_fallback = (ball_miss_streak <= 2) or (total_inferences % 3 == 0)
        det_res = detector.detect_frame(
            frame,
            rim_focus_boxes=rim_focus_boxes,
            tracker=tracker,
            ball_roi_box=last_ball_roi,
            use_sahi=use_sahi,
            fallback_court_crops=use_court_fallback,
        )

        balls = det_res["balls"]
        if balls:
            bx, by = balls[0].center.x, balls[0].center.y
            last_ball_roi = [
                max(0, bx - 200),
                max(0, by - 200),
                min(fw, bx + 200),
                min(fh, by + 200),
            ]
            ball_miss_streak = 0
        else:
            last_ball_roi = None
            ball_miss_streak += 1

        player_capsules = {}
        ocr_candidates = []

        for box, obj_id in det_res["players"]:
            if obj_id is None or _is_foreground_spectator(box, fw, fh):
                continue

            if _update_referee_vote(referee_detector, ref_votes, confirmed_refs, frame, box, obj_id):
                player_teams.pop(str(obj_id), None)
                track_lab_features.pop(obj_id, None)
                continue

            capsule = bbox_to_player(box[0], box[1], box[2], box[3], obj_id=obj_id)
            if use_global_homography:
                mx, my = court_geo.pixel_to_meter(capsule.ground_contact.x, capsule.ground_contact.y)
                capsule.meter_pos = Point2D(mx, my)
            else:
                capsule.meter_pos = None
            player_capsules[obj_id] = capsule

            if (obj_id not in track_lab_features) or (total_inferences % 10 == 0):
                sig = extract_jersey_lab_signature(frame, box)
                if sig is not None:
                    if obj_id in track_lab_features:
                        track_lab_features[obj_id] = 0.75 * track_lab_features[obj_id] + 0.25 * sig
                    else:
                        track_lab_features[obj_id] = sig

            p_team = player_teams.get(str(obj_id), "unknown")
            player_registry.register_track(obj_id, team=p_team)
            if p_team == "away":
                away_registry.register_track(obj_id, team="away")

            if p_team == "home" and (obj_id not in player_registry.track_to_jersey):
                ocr_candidates.append((box, obj_id, p_team))

        # Periodic or on-new-track 2-team Lab clustering
        needs_cluster = len(track_lab_features) >= 4 and (
            not player_teams
            or total_inferences % 25 == 0
            or any(str(pid) not in player_teams for pid in player_capsules)
        )
        if needs_cluster:
            clustered = cluster_teams_from_features(
                track_lab_features,
                referee_ids=confirmed_refs,
                home_color_hint=home_color,
            )
            for tid_str, assigned_team in clustered.items():
                player_teams[tid_str] = assigned_team
                tid_int = int(tid_str)
                player_registry.track_to_team[tid_int] = assigned_team
                if assigned_team == "away":
                    away_registry.register_track(tid_int, team="away")

        # Multi-candidate OCR on up to 2 largest unbound Home tracks
        all_found = len(player_registry.canonical_players) >= len(player_registry.roster_home)
        ocr_freq = 90 if all_found else 30
        if (total_inferences % ocr_freq == 0) and ocr_candidates:
            ocr_candidates.sort(key=lambda c: (c[0][2] - c[0][0]) * (c[0][3] - c[0][1]), reverse=True)
            for box, obj_id, p_team in ocr_candidates[:2]:
                crop = detector.get_jersey_crop(frame, box)
                num, conf = ocr.identify_number_with_conf(crop)
                if num and conf > 0.40:
                    bound = player_registry.record_ocr_observation(obj_id, num, confidence=conf, team=p_team)
                    if bound:
                        home_jerseys[obj_id] = bound
                        print(
                            f"  🎯 [PlayerRegistry] Track #{obj_id} -> #{bound} ({p_team}, Conf: {conf:.2f})",
                            flush=True,
                        )

        # 3. Free-Throw Formation Detection (edge-triggered with 90s cooldown)
        ft_detected = shot_tracker.detect_free_throw_formation(player_capsules, frame_idx)
        if ft_detected and not prev_ft_mode and (frame_idx - last_foul_frame) > int(fps * 90.0):
            tracked_events["fouls_drawn"] += 1
            last_foul_frame = frame_idx
        prev_ft_mode = ft_detected

        # 4. Shot & Rebound Tracking
        prev_completed = len(shot_tracker.completed_shots)
        shot_tracker.update(balls, player_capsules, frame_idx, player_teams=player_teams)

        if len(shot_tracker.completed_shots) > prev_completed:
            latest_shot = shot_tracker.completed_shots[-1]
            if latest_shot.get("type") != "HALFTIME":
                status = latest_shot.get("status")
                zone = latest_shot.get("zone", "")
                is_three = "three" in str(zone).lower()
                is_ft = bool(
                    latest_shot.get("is_free_throw", False)
                    and not is_three
                    and "paint" not in str(zone).lower()
                )
                shooter_id = latest_shot.get("shooter_id")
                mapped_team = player_teams.get(str(shooter_id)) if shooter_id is not None else None
                s_team = (
                    mapped_team
                    if mapped_team in ("home", "away")
                    else latest_shot.get("team", "home")
                )
                if s_team not in ("home", "away"):
                    s_team = "home"

                target_counters = tracked_events if s_team == "home" else away_events
                _record_shot_totals(target_counters, status, is_three, is_ft)

                shot_pts = 3 if is_three else (1 if is_ft else 2)
                clip_registry.add_event(
                    {
                        "type": "SHOT_MAKE" if status == "made" else "SHOT_MISS",
                        "shooter_id": shooter_id,
                        "team": s_team,
                        "frame": frame_idx,
                        "points": shot_pts if status == "made" else 0,
                        "zone": str(zone),
                        "description": f"{'3PT' if is_three else ('FT' if is_ft else '2PT')} {'Made' if status == 'made' else 'Missed'} ({zone})",
                    },
                    player_registry=player_registry if s_team == "home" else away_registry,
                    total_frames=total_frames,
                )

                if status == "made" and not is_ft and shooter_id is not None:
                    s_start_frame = latest_shot.get("start_frame", frame_idx)
                    assist_evt = event_detector.check_assist_on_made_shot(
                        shooter_id, frame_idx, shooter_team=s_team, shot_start_frame=s_start_frame
                    )
                    if assist_evt:
                        a_team = assist_evt.get("team", s_team)
                        if a_team == "home":
                            tracked_events["assists"] += 1
                        elif a_team == "away":
                            away_events["assists"] += 1
                        clip_registry.add_event(
                            assist_evt,
                            player_registry=player_registry if a_team == "home" else away_registry,
                            total_frames=total_frames,
                        )

                if status == "missed" and player_capsules:
                    rim_idx = latest_shot.get("target_hoop", 0)
                    rim = shot_tracker.rims[rim_idx]
                    closest_p = None
                    min_p_dist = 9999.0
                    for pid, p_cap in player_capsules.items():
                        d = math.hypot(p_cap.center.x - rim.center.x, p_cap.center.y - rim.center.y)
                        if d < min_p_dist:
                            min_p_dist = d
                            closest_p = pid

                    if closest_p is not None and min_p_dist < (fw * 0.38):
                        p_team = player_teams.get(str(closest_p), "unknown")
                        if p_team in ("home", "away"):
                            reb_counters = tracked_events if p_team == "home" else away_events
                            reb_counters["reb"] += 1
                            is_oreb = p_team == s_team
                            reb_counters["oreb" if is_oreb else "dreb"] += 1
                            act_name = "OFFENSIVE_REBOUND" if is_oreb else "DEFENSIVE_REBOUND"
                            (player_registry if p_team == "home" else away_registry).record_action(closest_p, act_name)

        # 5. Advanced Events & Rule Violations
        adv_events = event_detector.update(
            balls,
            player_capsules,
            frame_idx,
            player_teams=player_teams,
            active_shots=shot_tracker.active_shots,
        )
        for a_evt in adv_events:
            evt_t = a_evt["type"]
            evt_team = a_evt.get("team") or a_evt.get("passer_team") or "home"
            clip_registry.add_event(
                a_evt,
                player_registry=player_registry if evt_team == "home" else away_registry,
                total_frames=total_frames,
            )
            if evt_t in _TURNOVER_COUNTER_KEYS:
                p_team = a_evt.get("team", "home")
                if p_team == "home":
                    _record_turnover_totals(tracked_events, evt_t)
                elif p_team == "away":
                    _record_turnover_totals(away_events, evt_t)
            elif evt_t == "FEHLPASS_STEAL":
                if a_evt.get("passer_team") == "home":
                    _record_turnover_totals(tracked_events, "FEHLPASS_AUS")
                elif a_evt.get("passer_team") == "away":
                    _record_turnover_totals(away_events, "FEHLPASS_AUS")
                if a_evt.get("stealer_team") == "home":
                    tracked_events["steals"] += 1
                elif a_evt.get("stealer_team") == "away":
                    away_events["steals"] += 1
            elif evt_t == "BLOCK":
                if a_evt.get("blocker_team") == "home":
                    tracked_events["blocks"] += 1
                elif a_evt.get("blocker_team") == "away":
                    away_events["blocks"] += 1

        frame_idx += 1
        if total_inferences % 250 == 0:
            pct = ((frame_idx - s_start) / max(1, s_end - s_start)) * 100.0
            print(
                f"  [{seg_name}] Frame {frame_idx}/{s_end} ({pct:.1f}%) | "
                f"Shots: {len([s for s in shot_tracker.completed_shots if s.get('type') != 'HALFTIME'])} | "
                f"Score: {tracked_events['points']}:{away_events['points']} | "
                f"REB: {tracked_events['reb']} | TO: {tracked_events['turnovers']} | "
                f"Refs: {len(confirmed_refs)} | Roster: {len(player_registry.canonical_players)}/{len(roster_home)}",
                flush=True,
            )

    return total_inferences, last_foul_frame


def _segment_worker_entry(task_spec: dict) -> dict:
    """Isolated ProcessPoolExecutor worker processing one quarter segment."""
    threads_per_worker = str(task_spec.get("threads_per_worker", 4))
    os.environ["OMP_NUM_THREADS"] = threads_per_worker

    video_path = task_spec["video_path"]
    fw = task_spec["fw"]
    fh = task_spec["fh"]
    fps = task_spec["fps"]
    total_frames = task_spec["total_frames"]
    skip_frames = task_spec["skip_frames"]
    use_sahi = task_spec["use_sahi"]
    home_color = task_spec["home_color"]
    roster_home = task_spec["roster_home"]
    use_global_homography = task_spec["use_global_homography"]
    homography_list = task_spec["homography_list"]
    seg_idx = task_spec["seg_idx"]

    court_geo = CourtGeometry()
    if homography_list is not None:
        court_geo.homography_matrix = np.array(homography_list, dtype=float)

    detector = HoopDetector()
    referee_detector = RefereeDetector()
    ocr = JerseyOCR()
    tracker = detector.create_player_tracker(frame_rate=max(1.0, fps / max(1, skip_frames)))

    player_registry = PlayerRegistry(roster_home=roster_home, voting_threshold=0.85, single_hit_conf=0.65)
    away_registry = PlayerRegistry(roster_home=None, roster_away=None, voting_threshold=1.10, single_hit_conf=0.72)
    shot_tracker = ShotTracker(
        fw,
        fh,
        court_geometry=court_geo,
        fps=fps,
        player_registry=player_registry,
        halftime_frame=999999999,
        calibrated_court=use_global_homography,
    )
    if task_spec.get("sides_swapped"):
        shot_tracker.swap_sides()

    event_detector = EventDetector(
        fw,
        fh,
        court_geometry=court_geo,
        player_registry=player_registry,
        fps=fps,
        calibrated_court=use_global_homography,
    )
    clip_registry = StatClipRegistry(fps=fps, pre_pad_s=2.5, post_pad_s=2.0)

    tracked_events = _empty_team_counters()
    away_events = _empty_team_counters()
    home_jerseys: dict[int, str] = {}
    player_teams: dict[str, str] = {}
    track_lab_features: dict[int, np.ndarray] = {}
    ref_votes: dict[int, list[int]] = {}
    confirmed_refs: set[int] = set()

    cap = cv2.VideoCapture(video_path)
    processed_frames, _ = _run_segment_loop(
        cap=cap,
        seg_name=task_spec["seg_name"],
        s_start=task_spec["s_start"],
        s_end=task_spec["s_end"],
        fw=fw,
        fh=fh,
        fps=fps,
        total_frames=total_frames,
        skip_frames=skip_frames,
        use_sahi=use_sahi,
        home_color=home_color,
        use_global_homography=use_global_homography,
        court_geo=court_geo,
        detector=detector,
        referee_detector=referee_detector,
        ocr=ocr,
        tracker=tracker,
        shot_tracker=shot_tracker,
        event_detector=event_detector,
        player_registry=player_registry,
        away_registry=away_registry,
        clip_registry=clip_registry,
        tracked_events=tracked_events,
        away_events=away_events,
        home_jerseys=home_jerseys,
        player_teams=player_teams,
        track_lab_features=track_lab_features,
        ref_votes=ref_votes,
        confirmed_refs=confirmed_refs,
        roster_home=roster_home,
    )
    cap.release()

    track_offset = seg_idx * 1_000_000
    canonical_summary = player_registry.get_canonical_roster_summary(team="home")
    for p_stats in canonical_summary.values():
        p_stats["associated_tracks"] = [int(t) + track_offset for t in p_stats.get("associated_tracks", [])]

    return {
        "seg_idx": seg_idx,
        "processed_frames": processed_frames,
        "home_events": tracked_events,
        "away_events": away_events,
        "detected_jerseys": sorted(list(set(list(player_registry.canonical_players.keys()) + list(home_jerseys.values())))),
        "canonical_players": canonical_summary,
        "clips": [asdict(c) for c in clip_registry.clips],
        "confirmed_refs_count": len(confirmed_refs),
    }


def merge_worker_results(worker_outputs: list[dict], fps: float = 30.0) -> dict:
    """Merges quarter worker results chronologically into unified match totals and clips."""
    tracked_events = _empty_team_counters()
    away_events = _empty_team_counters()
    canonical_summary: dict[str, dict] = {}
    all_jerseys: set[str] = set()
    all_clip_dicts: list[dict] = []
    total_inferences = 0
    total_refs = 0

    for res in sorted(worker_outputs, key=lambda r: r["seg_idx"]):
        total_inferences += int(res.get("processed_frames", 0))
        total_refs += int(res.get("confirmed_refs_count", 0))
        all_jerseys.update(res.get("detected_jerseys", []))

        for k in tracked_events:
            tracked_events[k] += int(res["home_events"].get(k, 0))
            away_events[k] += int(res["away_events"].get(k, 0))

        for j_num, p_stats in res.get("canonical_players", {}).items():
            if j_num not in canonical_summary:
                canonical_summary[j_num] = dict(p_stats)
                canonical_summary[j_num]["associated_tracks"] = list(p_stats.get("associated_tracks", []))
            else:
                tgt = canonical_summary[j_num]
                for field in _PLAYER_SUM_FIELDS:
                    tgt[field] = int(tgt.get(field, 0)) + int(p_stats.get(field, 0))
                merged_tracks = set(tgt.get("associated_tracks", []))
                merged_tracks.update(p_stats.get("associated_tracks", []))
                tgt["associated_tracks"] = sorted(merged_tracks)

        all_clip_dicts.extend(res.get("clips", []))

    all_clip_dicts.sort(key=lambda c: (int(c.get("event_frame", 0)), int(c.get("start_frame", 0))))
    clip_registry = StatClipRegistry(fps=fps, pre_pad_s=2.5, post_pad_s=2.0)
    for idx, cd in enumerate(all_clip_dicts, start=1):
        cd_copy = dict(cd)
        evt_lower = str(cd_copy.get("event_type", "unknown")).lower()
        clip_id = f"clip_{idx:04d}_{evt_lower}"
        cd_copy["clip_id"] = clip_id
        jersey = cd_copy.get("jersey") or "Unknown"
        cd_copy["clip_filename"] = f"{clip_id}_j{jersey}_{cd_copy.get('start_frame', 0)}_{cd_copy.get('end_frame', 0)}.mp4"
        clip_registry.clips.append(StatClip(**cd_copy))
    clip_registry._clip_counter = len(clip_registry.clips) + 1

    return {
        "total_inferences": total_inferences,
        "tracked_events": tracked_events,
        "away_events": away_events,
        "canonical_summary": canonical_summary,
        "detected_jerseys": sorted(all_jerseys),
        "clip_registry": clip_registry,
        "confirmed_refs_count": total_refs,
    }


def run_evaluation(
    video_path: str,
    start_frame: int = 13000,
    max_frames: int = 4000,
    skip_frames: int = 4,
    use_sahi: bool = False,
    multi_quarter: bool = False,
    full_game: bool = False,
    frames_per_quarter: int = 1500,
    match_id: int = 2,
    output_path: str = None,
    home_color: str = "auto",
    calibrated: bool = False,
    stream_only: bool = False,
    workers: int = 1,
):
    target_gt = get_ground_truth_for_match(match_id) if has_ground_truth(match_id) else None
    home_name, away_name = _resolve_match_meta(match_id, target_gt)

    mode_key = "full_game" if full_game else ("multi_quarter" if multi_quarter else "single_segment")
    mode_str = (
        "Komplettes Spiel (Vollständige 4 Viertel Q1-Q4)"
        if full_game
        else (
            f"Multi-Quarter Scan ({frames_per_quarter} Frames / Viertel)"
            if multi_quarter
            else f"Fokussiertes Segment ({start_frame} bis {start_frame + max_frames})"
        )
    )
    gt_banner = (
        f"Ground Truth (SpT {match_id}): {home_name} vs. {away_name}"
        if target_gt
        else f"Match SpT {match_id} (Standalone CV Run): {home_name} vs. {away_name}"
    )

    print("\n=================================================================")
    print("🏀 HOOP-STATS MATCH ANALYSIS & BENCHMARK EVALUATOR")
    print(f"Video: {video_path}")
    print(f"Modus: {mode_str} | Workers: {workers}")
    print(f"Skip Frames: {skip_frames} | Home Color Hint: {home_color} | Stationary Calib: {calibrated}")
    print("Tracker: Unified Single-Pass YOLO+OpenVINO + ByteTrack + Referee Filter")
    print(f"{gt_banner}")
    print("=================================================================\n", flush=True)

    if "swisstransfer.com/dl/" in video_path:
        if stream_only:
            print(f"[SwissTransfer] Resolving stream URL: {video_path}...")
            resolved_url, meta = resolve_swisstransfer_url(video_path)
            if not resolved_url:
                print("[SwissTransfer] Error: Failed to resolve direct stream URL.")
                return None
            print(f"[SwissTransfer] Resolved stream ({meta.get('filename')}, {meta.get('size_gb')} GB)")
            video_path = resolved_url
        else:
            print(f"[SwissTransfer] Resolving/caching local file for: {video_path}...", flush=True)
            local_path, meta = download_swisstransfer_video(video_path)
            if local_path and os.path.exists(local_path):
                print(
                    f"[SwissTransfer] Ready: {local_path} ({meta.get('size_gb')} GB)",
                    flush=True,
                )
                video_path = local_path
            else:
                print("[SwissTransfer] Error: Could not download SwissTransfer video.")
                return None

    if not video_path.startswith(("http://", "https://")) and not os.path.exists(video_path):
        print(f"Error: Video file not found: {video_path}")
        return None

    cap = cv2.VideoCapture(video_path)
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    fw = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    fh = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    fps = cap.get(cv2.CAP_PROP_FPS) or 30.0

    print(f"Video Loaded: {fw}x{fh} @ {fps:.1f} FPS | Total Frames: {total_frames} ({total_frames/(fps*60):.1f} min)")

    # Court Calibration (kept uncalibrated on panning cameras unless --calibrated is set)
    calibrator = AutomatedCourtCalibrator()
    probe_pos = min(max(100, start_frame), max(0, total_frames - 1))
    cap.set(cv2.CAP_PROP_POS_FRAMES, probe_pos)
    ret, sample_frame = cap.read()
    court_geo = CourtGeometry()
    use_global_homography = False
    homography_list = None
    if ret:
        calib_res = calibrator.auto_calibrate(sample_frame)
        print(
            f"[Auto-Calibrator] Method={calib_res.method}, Confidence={calib_res.confidence:.2f}, "
            f"UseGlobalHomography={calibrated and calib_res.success}"
        )
        if calibrated and calib_res.success and calib_res.homography is not None:
            court_geo.homography_matrix = calib_res.homography
            homography_list = calib_res.homography.tolist()
            use_global_homography = True
    else:
        print("[Auto-Calibrator] Warning: Could not read sample frame for calibration.")

    if target_gt:
        roster_home = [str(k) for k in target_gt.get("players", {}).keys()]
    else:
        roster_home = [str(p["jersey"]) for p in OFFICIAL_ROSTER_UFFENHEIM_26_27]

    segments = _build_segments(
        total_frames=total_frames,
        multi_quarter=multi_quarter,
        full_game=full_game,
        start_frame=start_frame,
        max_frames=max_frames,
        frames_per_quarter=frames_per_quarter,
    )

    play_tasks = []
    swapped = False
    for seg_name, s_start, s_end in segments:
        if seg_name == "Halbzeit Pause":
            swapped = not swapped
            continue
        if s_end > s_start:
            play_tasks.append((seg_name, s_start, s_end, swapped))

    if workers > 1 and len(play_tasks) > 1 and not video_path.startswith(("http://", "https://")):
        cap.release()
        num_workers = min(workers, len(play_tasks))
        threads_each = max(2, (os.cpu_count() or 8) // num_workers)
        worker_specs = [
            {
                "seg_idx": idx,
                "seg_name": seg_name,
                "s_start": s_start,
                "s_end": s_end,
                "sides_swapped": is_swapped,
                "video_path": video_path,
                "fw": fw,
                "fh": fh,
                "fps": fps,
                "total_frames": total_frames,
                "skip_frames": skip_frames,
                "use_sahi": use_sahi,
                "home_color": home_color,
                "roster_home": roster_home,
                "use_global_homography": use_global_homography,
                "homography_list": homography_list,
                "threads_per_worker": threads_each,
            }
            for idx, (seg_name, s_start, s_end, is_swapped) in enumerate(play_tasks)
        ]
        print(f"[Parallel] Processing {len(worker_specs)} quarters across {num_workers} worker processes...", flush=True)
        with ProcessPoolExecutor(max_workers=num_workers) as executor:
            worker_outputs = list(executor.map(_segment_worker_entry, worker_specs))
        merged = merge_worker_results(worker_outputs, fps=fps)
        total_inferences = merged["total_inferences"]
        tracked_events = merged["tracked_events"]
        away_events = merged["away_events"]
        canonical_summary = merged["canonical_summary"]
        detected_jerseys = merged["detected_jerseys"]
        clip_registry = merged["clip_registry"]
        confirmed_refs_count = merged["confirmed_refs_count"]
    else:
        detector = HoopDetector()
        referee_detector = RefereeDetector()
        ocr = JerseyOCR()

        player_registry = PlayerRegistry(roster_home=roster_home, voting_threshold=0.85, single_hit_conf=0.65)
        away_registry = PlayerRegistry(roster_home=None, roster_away=None, voting_threshold=1.10, single_hit_conf=0.72)
        tracker = detector.create_player_tracker(frame_rate=max(1.0, fps / max(1, skip_frames)))

        shot_tracker = ShotTracker(
            fw,
            fh,
            court_geometry=court_geo,
            fps=fps,
            player_registry=player_registry,
            halftime_frame=999999999,
            calibrated_court=use_global_homography,
        )
        event_detector = EventDetector(
            fw,
            fh,
            court_geometry=court_geo,
            player_registry=player_registry,
            fps=fps,
            calibrated_court=use_global_homography,
        )
        clip_registry = StatClipRegistry(fps=fps, pre_pad_s=2.5, post_pad_s=2.0)

        home_jerseys: dict[int, str] = {}
        player_teams: dict[str, str] = {}
        track_lab_features: dict[int, np.ndarray] = {}
        ref_votes: dict[int, list[int]] = {}
        confirmed_refs: set[int] = set()
        tracked_events = _empty_team_counters()
        away_events = _empty_team_counters()

        total_inferences = 0
        last_foul_frame = -99999
        for seg_name, s_start, s_end in segments:
            if seg_name == "Halbzeit Pause":
                shot_tracker.swap_sides()
                _reset_tracker_between_segments(tracker)
                continue
            if s_end <= s_start:
                continue
            total_inferences, last_foul_frame = _run_segment_loop(
                cap=cap,
                seg_name=seg_name,
                s_start=s_start,
                s_end=s_end,
                fw=fw,
                fh=fh,
                fps=fps,
                total_frames=total_frames,
                skip_frames=skip_frames,
                use_sahi=use_sahi,
                home_color=home_color,
                use_global_homography=use_global_homography,
                court_geo=court_geo,
                detector=detector,
                referee_detector=referee_detector,
                ocr=ocr,
                tracker=tracker,
                shot_tracker=shot_tracker,
                event_detector=event_detector,
                player_registry=player_registry,
                away_registry=away_registry,
                clip_registry=clip_registry,
                tracked_events=tracked_events,
                away_events=away_events,
                home_jerseys=home_jerseys,
                player_teams=player_teams,
                track_lab_features=track_lab_features,
                ref_votes=ref_votes,
                confirmed_refs=confirmed_refs,
                roster_home=roster_home,
                total_inferences=total_inferences,
                last_foul_frame=last_foul_frame,
            )
        cap.release()

        detected_jerseys = sorted(
            list(set(list(player_registry.canonical_players.keys()) + list(home_jerseys.values())))
        )
        canonical_summary = player_registry.get_canonical_roster_summary(team="home")
        confirmed_refs_count = len(confirmed_refs)

    _flush_canonical_player_names(canonical_summary, OFFICIAL_ROSTER_UFFENHEIM_26_27)
    coach_reporter = CoachReportGenerator(team_name=home_name)

    comparison = {}
    player_rec = {
        "gt_jerseys": [],
        "detected_jerseys": detected_jerseys,
        "matched_jerseys": [],
        "recall_pct": None,
        "precision_pct": None,
    }

    if target_gt is not None:
        evaluator = BenchmarkEvaluator(ground_truth=target_gt, match_id=match_id)
        comparison = evaluator.evaluate_team_totals(tracked_events)
        player_rec = evaluator.evaluate_player_recognition(detected_jerseys)

        print("\n" + "=" * 82)
        print(f"📊 ERGEBNISSE DES TESTLAUFS & DBB-BENCHMARK ({home_name.upper()} vs. {away_name.upper()})")
        print("=" * 82)
        print(f"{'Kategorie / Event':<32} | {'Soll (DBB)':<10} | {'Ist (CV)':<10} | {'Diff':<8} | {'Erfassungsquote':<15}")
        print("-" * 82)
        for v in comparison.values():
            print(
                f"{v['label']:<32} | {v['ground_truth']:<10} | {v['detected']:<10} | "
                f"{v['delta']:<+8.1f} | {v['capture_rate_pct']:>6.1f} %"
            )
        print("-" * 82)
        print(
            f"Spielererkennung (Recall): {player_rec['recall_pct']}% "
            f"({len(player_rec['matched_jerseys'])} von {len(player_rec['gt_jerseys'])} Trikots: {player_rec['matched_jerseys']})"
        )
    else:
        print("\n" + "=" * 82)
        print(f"📊 ERGEBNISSE DES TESTLAUFS (SpT {match_id}: {home_name} vs. {away_name})")
        print("=" * 82)
        print(f"Endstand (CV): {home_name} {tracked_events['points']} : {away_events['points']} {away_name}")
        print(
            f"Home Shooting: {tracked_events['fgm']}/{tracked_events['fga']} FG | "
            f"{tracked_events['fg2m']}/{tracked_events['fg2a']} 2PT | "
            f"{tracked_events['fg3m']}/{tracked_events['fg3a']} 3PT | "
            f"{tracked_events['ftm']}/{tracked_events['fta']} FT"
        )
        print(
            f"Away Shooting: {away_events['fgm']}/{away_events['fga']} FG | "
            f"{away_events['fg2m']}/{away_events['fg2a']} 2PT | "
            f"{away_events['fg3m']}/{away_events['fg3a']} 3PT | "
            f"{away_events['ftm']}/{away_events['fta']} FT"
        )
        print(
            f"Home Hustle:   REB {tracked_events['reb']} (O:{tracked_events['oreb']}/D:{tracked_events['dreb']}) | "
            f"AST {tracked_events['assists']} | STL {tracked_events['steals']} | BLK {tracked_events['blocks']} | "
            f"TO {tracked_events['turnovers']}"
        )
        print(f"Erkannte Home-Trikots: {detected_jerseys} | Isolierte Schiedsrichter-Tracks: {confirmed_refs_count}")

    print(
        f"Turnovers Breakdown ({home_name}): {tracked_events['turnovers_traveling']} Schrittfehler, "
        f"{tracked_events['turnovers_bad_pass']} Fehlpässe, {tracked_events['turnovers_three_seconds']} 3-Sekunden, "
        f"{tracked_events['turnovers_backcourt']} Rückspiel, {tracked_events['turnovers_out_of_bounds']} Aus, "
        f"{tracked_events['turnovers_double_dribble']} Doppeldribbel, {tracked_events['turnovers_eight_seconds']} 8-Sek, "
        f"{tracked_events['turnovers_five_seconds']} 5-Sek"
    )

    if canonical_summary:
        print(f"\n📋 INDIVIDUELLE SPIELER-STATISTIKEN ({home_name.upper()}):")
        print(f"{'Trikot':<8} | {'Name':<22} | {'Pkt':<5} | {'FGM/FGA':<9} | {'REB (O/D)':<10} | {'Tracklets'}")
        print("-" * 78)
        for j_num, p_stats in sorted(canonical_summary.items()):
            p_name = p_stats.get("name") or f"Player #{j_num}"
            print(
                f"#{j_num:<7} | {p_name[:22]:<22} | {p_stats['points']:<5} | "
                f"{p_stats['fgm']}/{p_stats['fga']:<7} | "
                f"{p_stats['reb']} ({p_stats['oreb']}/{p_stats['dreb']})  | {p_stats['associated_tracks']}"
            )
    print("=" * 82 + "\n")

    os.makedirs("results", exist_ok=True)

    manifest_path = "results/stat_linked_clips_manifest.json"
    clip_registry.export_manifest(manifest_path)
    print(f"🎬 Stat-verknüpfte Video-Clips exportiert ({len(clip_registry.clips)} Clips): {manifest_path}")

    ai_events = [
        {
            "type": c.event_type,
            "team": c.team,
            "pts": c.points,
            "jersey": c.jersey or "",
            "time_s": round(c.start_time_s, 2),
            "desc": c.description,
            "conf": c.metadata.get("confidence", 0.88) if c.metadata else 0.88,
        }
        for c in clip_registry.clips
    ]
    with open("results/ai_events.json", "w", encoding="utf-8") as f:
        json.dump(ai_events, f, indent=2)

    coach_data = coach_reporter.generate_report(tracked_events, canonical_summary or {})
    coach_report_md_path = "results/coach_game_report.md"
    coach_reporter.export_markdown_report(coach_data, coach_report_md_path)
    coach_report_json_path = "results/coach_game_report.json"
    with open(coach_report_json_path, "w", encoding="utf-8") as f:
        json.dump(coach_data, f, indent=4)
    print(f"📊 AI Coach Game Report (Four Factors) exportiert: {coach_report_md_path}")

    report = {
        "match_id": match_id,
        "teams": {"home": home_name, "away": away_name},
        "video": video_path,
        "video_meta": {
            "width": fw,
            "height": fh,
            "fps": round(fps, 2),
            "total_frames": total_frames,
            "skip_frames": skip_frames,
            "calibrated_court": use_global_homography,
            "home_color_hint": home_color,
            "workers": workers,
        },
        "mode": mode_key,
        "processed_frames": total_inferences,
        "has_ground_truth": target_gt is not None,
        "comparison": comparison,
        "player_recognition": player_rec,
        "canonical_players": canonical_summary,
        "detected_totals": tracked_events,
        "away_totals": away_events,
        "referee_tracks_filtered": confirmed_refs_count,
        "four_factors": coach_data["four_factors"],
        "coach_summary": coach_data["summary"],
        "total_stat_clips": len(clip_registry.clips),
        "ground_truth": target_gt,
    }

    report_path = output_path or f"results/match_spt{match_id}_evaluation.json"

    def json_default(obj):
        if isinstance(obj, (np.integer, np.int64, np.int32)):
            return int(obj)
        if isinstance(obj, (np.floating, np.float32, np.float64)):
            return float(obj)
        if isinstance(obj, np.ndarray):
            return obj.tolist()
        return str(obj)

    with open(report_path, "w", encoding="utf-8") as f:
        json.dump(report, f, indent=4, default=json_default)
    print(f"Detaillierter JSON-Report gespeichert unter: {report_path}\n")

    if match_id == 2 and report_path != "results/match_oerlenbach_evaluation.json":
        with open("results/match_oerlenbach_evaluation.json", "w", encoding="utf-8") as f:
            json.dump(report, f, indent=4, default=json_default)
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--video", default="uploads/game_oerlenbach.mp4")
    parser.add_argument("--start", type=int, default=13000)
    parser.add_argument("--frames", type=int, default=4000)
    parser.add_argument("--skip", type=int, default=4)
    parser.add_argument("--sahi", action="store_true", default=False)
    parser.add_argument("--multi-quarter", action="store_true", default=False)
    parser.add_argument("--full-game", action="store_true", default=False)
    parser.add_argument("--frames-per-quarter", type=int, default=1500)
    parser.add_argument("--match-id", type=int, default=2, help="Spieltag ID (1-14)")
    parser.add_argument("--output", default=None, help="Custom output JSON path")
    parser.add_argument("--home-color", default="auto", choices=["auto", "black", "white", "yellow"])
    parser.add_argument("--calibrated", action="store_true", default=False, help="Enable fixed global court homography")
    parser.add_argument("--stream-only", action="store_true", default=False, help="Stream SwissTransfer URL instead of caching locally")
    parser.add_argument("--workers", type=int, default=1, help="Parallel worker processes across quarters")
    args = parser.parse_args()

    run_evaluation(
        args.video,
        start_frame=args.start,
        max_frames=args.frames,
        skip_frames=args.skip,
        use_sahi=args.sahi,
        multi_quarter=args.multi_quarter,
        full_game=args.full_game,
        frames_per_quarter=args.frames_per_quarter,
        match_id=args.match_id,
        output_path=args.output,
        home_color=args.home_color,
        calibrated=args.calibrated,
        stream_only=args.stream_only,
        workers=args.workers,
    )
