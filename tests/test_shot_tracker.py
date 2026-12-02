import pytest
from hoop_stats.shot_tracker import ShotTracker
from hoop_stats.primitives import Ball, Point2D, PlayerCapsule, Rim

@pytest.fixture
def detector():
    return ShotTracker(frame_w=1280, frame_h=720)


def _make_ball(x, y, r=10):
    """Helper to create a Ball primitive."""
    return Ball(center=Point2D(x, y), radius=r)


def _make_capsule(px, py, mx, my, obj_id=None, width=50):
    """Helper to create a PlayerCapsule with meter_pos set."""
    cap = PlayerCapsule(
        head=Point2D(px, py - 100),
        foot=Point2D(px, py),
        width=width,
        obj_id=obj_id,
        meter_pos=Point2D(mx, my),
    )
    return cap


class TestShotTracker:
    def test_initial_score_is_zero(self, detector):
        totals = detector.get_total_scores()
        assert totals["home_pts"] == 0
        assert totals["away_pts"] == 0
        assert totals["total_baskets"] == 0

    def test_update_no_ball_returns_empty(self, detector):
        events = detector.update([], {}, 0)
        assert events == []

    def test_shot_arc_detected(self):
        """Simulate a shot taken from the wing that rises and enters the hoop."""
        fw, fh = 1280, 720
        detector = ShotTracker(fw, fh)

        player_capsules = {1: _make_capsule(500, 500, 5.0, 5.0, obj_id=1)}
        
        # Frame 0-4: Ball rises (y decreases)
        y_vals = [400, 380, 360, 340, 320]
        x_vals = [500, 450, 400, 350, 300]
        for i in range(5):
            detector.update([_make_ball(x_vals[i], y_vals[i])], player_capsules, i)
            
        assert len(detector.active_shots) == 1
        shot = detector.active_shots[0]
        assert shot["shooter_id"] == 1
        assert shot["status"] == "rising"
        
        # Frame 5: Ball reaches apex
        detector.update([_make_ball(250, 300)], player_capsules, 5)
        
        # Frame 6-7: Ball starts falling
        detector.update([_make_ball(200, 305)], player_capsules, 6)
        detector.update([_make_ball(150, 315)], player_capsules, 7)
        assert detector.active_shots[0]["status"] == "falling"
        
        # Frame 8: Ball enters target rim zone
        # Ball starts at x=500 < frame_w/2=640, so target_hoop=1 (right rim)
        rim = detector.rims[1]
        events = detector.update(
            [_make_ball(rim.center.x, rim.center.y)], player_capsules, 8
        )
        
        assert len(events) == 1
        assert len(detector.completed_shots) == 1
        assert detector.completed_shots[0]["status"] == "made"
        assert detector.completed_shots[0]["team"] == "home"  # right basket = home before halftime
        assert detector.scores[1] == 2
        assert detector.team_scores["home"] == 2
        
    def test_missed_shot(self):
        """Simulate a shot that rises but falls below the hoop zone without entering it."""
        fw, fh = 1280, 720
        detector = ShotTracker(fw, fh)
        player_capsules = {2: _make_capsule(900, 500, 10.0, 5.0, obj_id=2)}
        
        # Rise
        y_vals = [400, 380, 360, 340, 320]
        x_vals = [900, 850, 800, 750, 700]
        for i in range(5):
            detector.update([_make_ball(x_vals[i], y_vals[i])], player_capsules, i)
            
        assert len(detector.active_shots) == 1
        
        # Fall quickly OUTSIDE the hoop boundaries
        rim_bottom = detector._rim_bottom_y[1]
        for i in range(5, 25):
            detector.update(
                [_make_ball(400, rim_bottom + (i - 5) * 10)],
                player_capsules, i
            )
            
        assert len(detector.active_shots) == 0
        # completed_shots may include the missed shot
        missed = [s for s in detector.completed_shots if s["status"] == "missed"]
        assert len(missed) == 1
        assert detector.team_scores["home"] == 0
        assert detector.team_scores["away"] == 0


class TestHalftimeSwap:
    def test_swap_sides(self):
        detector = ShotTracker(frame_w=1280, frame_h=720)
        assert detector._home_basket == 1
        assert detector._away_basket == 0
        
        detector.swap_sides()
        
        assert detector._home_basket == 0
        assert detector._away_basket == 1
        assert detector._sides_swapped is True

    def test_basket_to_team_before_swap(self):
        detector = ShotTracker(frame_w=1280, frame_h=720)
        # Before halftime: basket 0 = away, basket 1 = home
        assert detector._basket_to_team(0) == "away"
        assert detector._basket_to_team(1) == "home"

    def test_basket_to_team_after_swap(self):
        detector = ShotTracker(frame_w=1280, frame_h=720)
        detector.swap_sides()
        # After halftime: basket 0 = home, basket 1 = away
        assert detector._basket_to_team(0) == "home"
        assert detector._basket_to_team(1) == "away"

    def test_auto_halftime_trigger(self):
        """Halftime should auto-trigger at the configured frame."""
        detector = ShotTracker(frame_w=1280, frame_h=720, halftime_frame=100)
        assert detector._halftime_triggered is False
        
        # Process frames up to halftime
        for i in range(101):
            detector.update([], {}, i)
        
        assert detector._halftime_triggered is True
        assert detector._sides_swapped is True
        # Should have a HALFTIME event in completed_shots
        halftime_events = [s for s in detector.completed_shots if s.get("event") == "HALFTIME"]
        assert len(halftime_events) == 1

    def test_scores_correct_across_halftime(self):
        """
        Score into right basket before and after halftime.
        Before halftime: right basket = home team.
        After halftime:  right basket = away team.
        Total should be 2 home + 2 away.
        """
        fw, fh = 1280, 720
        detector = ShotTracker(fw, fh, halftime_frame=50)
        
        # --- 1st half: score into right basket (home scores) ---
        player_capsules = {1: _make_capsule(500, 500, 5.0, 5.0, obj_id=1)}
        # Rise
        for i in range(5):
            detector.update([_make_ball(500 - i*50, 400 - i*20)], player_capsules, i)
        # Apex + fall
        detector.update([_make_ball(250, 300)], player_capsules, 5)
        detector.update([_make_ball(200, 305)], player_capsules, 6)
        detector.update([_make_ball(150, 315)], player_capsules, 7)
        # Hit the right rim
        rim = detector.rims[1]
        detector.update([_make_ball(rim.center.x, rim.center.y)], player_capsules, 8)
        
        assert detector.team_scores["home"] == 2
        assert detector.team_scores["away"] == 0
        
        # --- Halftime passes at frame 50 ---
        for i in range(9, 55):
            detector.update([], {}, i)
        
        assert detector._sides_swapped is True
        
        # --- 2nd half: score into right basket AGAIN (now away scores) ---
        # Clear ball history for a clean arc
        detector.ball_history.clear()
        detector.ball_frame_history.clear()
        detector.active_shots.clear()
        detector.cooldown = {0: 0, 1: 0}
        
        for i in range(5):
            detector.update([_make_ball(500 - i*50, 400 - i*20)], player_capsules, 60 + i)
        detector.update([_make_ball(250, 300)], player_capsules, 65)
        detector.update([_make_ball(200, 305)], player_capsules, 66)
        detector.update([_make_ball(150, 315)], player_capsules, 67)
        detector.update([_make_ball(rim.center.x, rim.center.y)], player_capsules, 68)
        
        # Now the right basket belongs to away team
        assert detector.team_scores["home"] == 2
        assert detector.team_scores["away"] == 2

    def test_get_total_scores_includes_team_data(self):
        detector = ShotTracker(frame_w=1280, frame_h=720)
        totals = detector.get_total_scores()
        assert "home_pts" in totals
        assert "away_pts" in totals
        assert "sides_swapped" in totals
        assert totals["sides_swapped"] is False

    def test_takeoff_floor_contact_determines_three_vs_two_pointer(self):
        """FIBA Art. 16.2.3: Shot value is determined by shooter's takeoff floor contact."""
        from hoop_stats.geometry import CourtGeometry
        geo = CourtGeometry(config_path="non_existent.json")
        # Calibrate homography from 1280x720 video space to FIBA 28.0m x 15.0m court space
        video_pts = [(0, 0), (1280, 0), (1280, 720), (0, 720)]
        court_pts = [(0.0, 0.0), (28.0, 0.0), (28.0, 15.0), (0.0, 15.0)]
        geo.set_homography(video_pts, court_pts)

        detector = ShotTracker(frame_w=1280, frame_h=720, court_geometry=geo)

        # 1. Shooter 1 takes off from behind 3pt line:
        # Court meter (19.0m, 7.5m) -> pixel (19.0/28*1280 ≈ 868.57, 7.5/15*720 = 360.0)
        px, py = 868.57, 360.0
        p_three = _make_capsule(px=px, py=py, mx=19.0, my=7.5, obj_id=1, width=30)
        capsules_3 = {1: p_three}

        # Upward ball movement simulating 3pt shot release near shooter
        for i in range(5):
            b = _make_ball(x=px - i*10, y=py - 20 - i*20)
            detector.update([b], capsules_3, frame_idx=i)

        assert len(detector.active_shots) == 1
        active_shot = detector.active_shots[0]
        assert "three" in active_shot["zone"].lower()

        # Score the 3pt shot into right rim
        rim = detector.rims[1]
        evts = detector.update([_make_ball(rim.center.x, rim.center.y)], capsules_3, frame_idx=10)
        assert len(evts) == 1
        assert evts[0]["points"] == 3
        assert evts[0]["type"] == "SHOT_MAKE"

    def test_stale_active_shot_expires_instead_of_blocking(self):
        """An uncompleted rising shot expires after 3.5s so subsequent shots can still be detected."""
        tracker = ShotTracker(frame_w=1280, frame_h=720, fps=30.0, calibrated_court=False)
        rim = Rim(center=Point2D(860.0, 120.0), radius=15.0)
        tracker.update_rims([rim])
        p1 = _make_capsule(px=780.0, py=320.0, mx=18.0, my=7.5, obj_id=1)
        caps = {1: p1}

        for i in range(6):
            tracker.update([_make_ball(780.0 - i * 4, 280.0 - i * 16)], caps, frame_idx=i)
        assert len(tracker.active_shots) == 1

        # After 4 seconds (> 3.5s = 105 frames) with no completion, stale active shot is cleared
        tracker.update([_make_ball(600.0, 340.0)], caps, frame_idx=120)
        assert len(tracker.active_shots) == 0

    def test_visible_rim_indices_overrides_offscreen_default_hoop(self):
        """When only one panning rim is visible, shot targets that visible rim, not off-screen rim 0."""
        tracker = ShotTracker(frame_w=1280, frame_h=720, fps=30.0, calibrated_court=False)
        right_rim = Rim(center=Point2D(860.0, 120.0), radius=15.0)
        tracker.update_rims([right_rim])  # sets visible_rim_indices = {1}
        assert tracker.visible_rim_indices == {1}

        p1 = _make_capsule(px=350.0, py=340.0, mx=7.5, my=7.5, obj_id=1)
        caps = {1: p1}
        for i in range(5):
            tracker.update([_make_ball(350.0 + i * 5, 290.0 - i * 16)], caps, frame_idx=i)
        assert len(tracker.active_shots) == 1
        assert tracker.active_shots[0]["target_hoop"] == 1

    def test_net_exit_corridor_counts_made_shot_across_occlusion(self):
        """A shot disappearing briefly above the rim and emerging vertically from the net scores MADE."""
        tracker = ShotTracker(frame_w=1280, frame_h=720, fps=30.0, calibrated_court=False)
        left_rim = Rim(center=Point2D(285.0, 91.0), radius=17.0)
        tracker.update_rims([left_rim])
        p1 = _make_capsule(px=430.0, py=310.0, mx=6.0, my=7.5, obj_id=1)
        caps = {1: p1}

        arc = [(430, 95), (415, 78), (385, 52), (359, 37), (326, 38)]
        for i, (bx, by) in enumerate(arc):
            tracker.update([_make_ball(bx, by, r=8)], caps, frame_idx=i * 5)
        assert len(tracker.active_shots) == 1

        evts = tracker.update([_make_ball(290.0, 135.0, r=6)], caps, frame_idx=35)
        assert len(evts) == 1
        assert evts[0]["type"] == "SHOT_MAKE"

    def test_non_rim_pass_is_not_logged_as_missed_shot(self):
        """A rising pass that never enters the rim zone is cleared quietly instead of logging SHOT_MISS."""
        tracker = ShotTracker(frame_w=1280, frame_h=720, fps=30.0, calibrated_court=False)
        right_rim = Rim(center=Point2D(920.0, 100.0), radius=15.0)
        tracker.update_rims([right_rim])
        p1 = _make_capsule(px=500.0, py=340.0, mx=12.0, my=7.5, obj_id=1)
        caps = {1: p1}

        for i, (bx, by) in enumerate([(500, 310), (520, 290), (540, 270), (560, 250), (580, 235)]):
            tracker.update([_make_ball(bx, by)], caps, frame_idx=i * 5)
        evts = tracker.update([_make_ball(620.0, 310.0)], caps, frame_idx=40)
        assert evts == []
        assert len(tracker.completed_shots) == 0

