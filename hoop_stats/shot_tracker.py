import numpy as np
from .primitives import Ball, Rim, PlayerCapsule, Point2D, rim_contains_ball


class ShotTracker:
    """
    Detects basketball jump shots, arcs, and makes/misses.

    Strategy:
    1. Maintain history of ball positions.
    2. Detect an arc: ball travels upward (decreasing Y), reaches an apex, then falls.
    3. At the start of the upward motion, attach the shot to the closest player.
    4. If the falling ball intersects the hoop Rim circle -> MADE shot.
    5. If the falling ball falls below the rim zone without intersection -> MISSED shot.

    Halftime side-swap:
    Teams switch which basket they attack at halftime. The tracker
    maintains a team→basket mapping that can be flipped via swap_sides().
    Team scores are accumulated correctly across the whole game.
    """
    def __init__(self, frame_w, frame_h, court_geometry=None, cooldown_frames=45, player_registry=None,
                 halftime_frame=None, fps=30.0, quarter_length_min=10.0, calibrated_court=True):
        self.frame_w = frame_w
        self.frame_h = frame_h
        self.geometry = court_geometry
        self.calibrated_court = calibrated_court
        self.cooldown_frames = cooldown_frames
        self.player_registry = player_registry

        # Rim circles — initialized with fallback positions,
        # updated dynamically by RimDetector when available
        rim_radius = frame_w * 0.08
        self.rims = [
            Rim(center=Point2D(frame_w * 0.115, frame_h * 0.40), radius=rim_radius),  # Left  (index 0)
            Rim(center=Point2D(frame_w * 0.885, frame_h * 0.40), radius=rim_radius),  # Right (index 1)
        ]
        self._rim_bottom_y = [
            self.rims[0].center.y + rim_radius,
            self.rims[1].center.y + rim_radius,
        ]
        self._rims_detected = False
        self.visible_rim_indices: set[int] = set()

        # ── Team-to-basket mapping ───────────────────────────────────────
        # Before halftime: home attacks right basket (index 1),
        #                  away attacks left basket  (index 0).
        # After swap_sides(): these flip.
        self._home_basket = 1  # basket index that home team scores into
        self._away_basket = 0  # basket index that away team scores into
        self._sides_swapped = False

        # Halftime auto-detection
        self._halftime_frame = halftime_frame  # user-provided frame, or None
        self._fps = fps
        self._quarter_length_min = quarter_length_min
        self._halftime_triggered = False

        # Ball trajectory tracking
        self.ball_history = []
        self.ball_frame_history = []

        self.active_shots = []
        self.completed_shots = []

        # Per-basket raw scores (for backward compat)
        self.scores = [0, 0]
        # Per-team cumulative scores (correct across halftime)
        self.team_scores = {"home": 0, "away": 0}

        self.cooldown = {0: 0, 1: 0}
        self._last_update_frame = None
        self._jump_streak = 0
        self._last_jump_pos = None
        self.rim_focus_radius = frame_w * 0.16  # approx 200px Korb-Fokus
        self.is_free_throw_mode = False
        self.free_throws_made = {"home": 0, "away": 0}
        self.free_throws_attempted = {"home": 0, "away": 0}
        self.player_history = {}

    # ── Rim management ────────────────────────────────────────────────────

    def get_rim_focus_boxes(self, focus_radius=None):
        """Returns high-resolution focus boxes around the rims for Korb-Fokus-Tracking."""
        r = focus_radius or self.rim_focus_radius
        boxes = []
        for rim in self.rims:
            rx, ry = rim.center.x, rim.center.y
            x1 = max(0, int(rx - r))
            y1 = max(0, int(ry - r))
            x2 = min(self.frame_w, int(rx + r))
            y2 = min(self.frame_h, int(ry + r))
            boxes.append((x1, y1, x2, y2))
        return boxes

    def detect_free_throw_formation(self, player_capsules, frame_idx) -> bool:
        """Detects stationary dead-ball free-throw formation with lane rebounders on both sides."""
        if not player_capsules:
            self.is_free_throw_mode = False
            return False
        rim_indices = list(self.visible_rim_indices) if self.visible_rim_indices else [0, 1]
        for zi in rim_indices:
            rim = self.rims[zi]
            # For high balcony cameras (rim high in frame), project lane center down toward paint floor
            ref_y = (
                rim.center.y + self.frame_h * 0.16
                if (self._rims_detected and rim.center.y < self.frame_h * 0.25)
                else rim.center.y
            )
            shooters = []
            lane_top = []
            lane_bottom = []
            for pid, cap in player_capsules.items():
                dist_x = abs(cap.center.x - rim.center.x)
                dy = cap.center.y - ref_y
                if 140 < dist_x < 280 and abs(dy) <= 65:
                    shooters.append(pid)
                elif dist_x < 320:
                    if dy < -30:
                        lane_top.append(pid)
                    elif dy > 45:
                        lane_bottom.append(pid)

            if len(shooters) == 1 and len(lane_top) >= 1 and len(lane_bottom) >= 1:
                self.is_free_throw_mode = True
                return True
        self.is_free_throw_mode = False
        return False

    def update_rims(self, detected_rims: list):
        """Update rim positions from RimDetector output."""
        if not detected_rims:
            return
        mid_x = self.frame_w / 2
        seen_sides = set()
        for rim in detected_rims:
            if rim.center.x < mid_x:
                self.rims[0] = rim
                self._rim_bottom_y[0] = rim.center.y + max(rim.radius, self.frame_h * 0.03)
                seen_sides.add(0)
            else:
                self.rims[1] = rim
                self._rim_bottom_y[1] = rim.center.y + max(rim.radius, self.frame_h * 0.03)
                seen_sides.add(1)
        self.visible_rim_indices = seen_sides
        self._rims_detected = True

    # ── Side management ──────────────────────────────────────────────────

    def swap_sides(self):
        """Swap which basket each team attacks (called at halftime)."""
        self._home_basket, self._away_basket = self._away_basket, self._home_basket
        self._sides_swapped = not self._sides_swapped
        print("  🔄 HALFTIME: Teams swap sides!")

    def _basket_to_team(self, basket_idx: int) -> str:
        """Return 'home' or 'away' based on which team scores into this basket."""
        if basket_idx == self._home_basket:
            return "home"
        return "away"

    def _check_halftime(self, frame_idx):
        """Auto-trigger halftime swap if we've reached the halftime frame."""
        if self._halftime_triggered:
            return

        halftime_frame = self._halftime_frame
        if halftime_frame is None:
            # Estimate: halftime = 2 quarters worth of frames
            halftime_frame = int(self._fps * self._quarter_length_min * 60 * 2)

        if frame_idx >= halftime_frame:
            self.swap_sides()
            self._halftime_triggered = True
            self.completed_shots.append({
                "id": -1,
                "event": "HALFTIME",
                "frame": frame_idx,
                "status": "halftime",
                "shooter_id": None,
                "zone": None,
                "coord_m": None,
            })

    # ── Core update ──────────────────────────────────────────────────────

    def update(self, balls, player_capsules, frame_idx, player_teams=None):
        """
        balls: list of Ball primitives
        player_capsules: dict of {player_id: PlayerCapsule}
        player_teams: dict of {player_id_str: team_name}
        """
        events = []

        # Check for halftime
        self._check_halftime(frame_idx)

        # Decrement cooldowns scaled by actual elapsed video frames
        frame_delta = 1
        if self._last_update_frame is not None and frame_idx > self._last_update_frame:
            frame_delta = frame_idx - self._last_update_frame
        self._last_update_frame = frame_idx
        for zi in [0, 1]:
            if self.cooldown[zi] > 0:
                self.cooldown[zi] = max(0, self.cooldown[zi] - frame_delta)

        if player_capsules:
            self.player_history[frame_idx] = player_capsules
            if len(self.player_history) > 60:
                del self.player_history[next(iter(self.player_history))]

        # Track primary ball with motion continuity filtering (rejects teleporting background false positives)
        best_ball = None
        if balls:
            if self.ball_history:
                last_ball = self.ball_history[-1]
                last_f = self.ball_frame_history[-1] if self.ball_frame_history else frame_idx
                max_jump = min(420.0, 260.0 + max(0, frame_idx - last_f) * 8.0)
                active_rim_targets = [self.rims[s["target_hoop"]] for s in self.active_shots]
                valid_balls = [
                    b for b in balls
                    if b.center.distance_to(last_ball.center) < max_jump
                    or any(
                        b.center.distance_to(r.center) <= max(65.0, r.radius * 3.5)
                        for r in active_rim_targets
                    )
                ]
                if valid_balls:
                    best_ball = min(valid_balls, key=lambda b: b.center.distance_to(last_ball.center))
                    self._jump_streak = 0
                    self._last_jump_pos = None
                else:
                    cand = (
                        min(balls, key=lambda b: min(b.center.distance_to(p.center) for p in player_capsules.values()))
                        if player_capsules
                        else balls[0]
                    )
                    if self._last_jump_pos is not None and cand.center.distance_to(self._last_jump_pos) < 180.0:
                        self._jump_streak += 1
                    else:
                        self._jump_streak = 1
                    self._last_jump_pos = cand.center

                    if self.active_shots:
                        if self._jump_streak >= 3 or (frame_idx - last_f) >= int(self._fps * 0.65):
                            best_ball = cand
                            self._jump_streak = 0
                        else:
                            best_ball = None
                    elif self._jump_streak >= 2 or (frame_idx - last_f) >= max(4, int(self._fps * 0.15)):
                        best_ball = cand
                        self._jump_streak = 0
            else:
                best_ball = balls[0]
                self._jump_streak = 0

        if best_ball:
            ball = best_ball
            self.ball_history.append(ball)
            self.ball_frame_history.append(frame_idx)
            if len(self.ball_history) > 30:
                self.ball_history.pop(0)
                self.ball_frame_history.pop(0)

            # 1. Detect Shot Release
            self._detect_release(player_capsules, frame_idx, player_teams)

            # 2. Track Active Shots & Detect Outcomes
            events.extend(self._evaluate_active_shots(ball, frame_idx, player_teams=player_teams))

        return events

    def _detect_release(self, player_capsules, frame_idx, player_teams=None):
        """Looks for a strong upward movement pattern indicating a shot release."""
        if len(self.ball_history) < 3:
            return

        if any(s["status"] == "rising" for s in self.active_shots):
            return

        candidate_windows = [5, 4, 3] if len(self.ball_history) >= 5 else ([4, 3] if len(self.ball_history) >= 4 else [3])
        recent_balls = None
        recent_frames = None
        ydiff = 0.0
        standard_shot = False
        layup_shot = False
        max_step = self.frame_w * 0.18

        for win in candidate_windows:
            cand_balls = self.ball_history[-win:]
            cand_frames = self.ball_frame_history[-win:]
            if cand_frames[-1] - cand_frames[0] > int(self._fps * 2.5):
                continue
            if any(cand_balls[i].center.distance_to(cand_balls[i + 1].center) > max_step for i in range(win - 1)):
                continue

            y_vals = [b.center.y for b in cand_balls]
            cand_ydiff = y_vals[0] - y_vals[-1]
            cand_start = cand_balls[0]

            d0 = cand_start.center.distance_to(self.rims[0].center)
            d1 = cand_start.center.distance_to(self.rims[1].center)
            min_rim_y = min(self.rims[0].center.y, self.rims[1].center.y)
            is_near_rim_paint = min(d0, d1) < max(self.rims[0].radius * 2.5, self.frame_w * 0.14)

            steps_up = sum(1 for i in range(win - 1) if y_vals[i] >= y_vals[i + 1])
            if win >= 4:
                cand_std = (cand_ydiff > 16) and (steps_up == win - 1)
                cand_layup = is_near_rim_paint and (cand_ydiff > 13) and (steps_up >= win - 2)
            else:
                # 3-frame fast pull-up / skipped-frame window requires strong upward rise near upper court
                cand_std = (cand_ydiff >= 36) and (steps_up == 2) and (y_vals[-1] <= max(min_rim_y + 125.0, self.frame_h * 0.34))
                cand_layup = False
            if cand_std or cand_layup:
                recent_balls = cand_balls
                recent_frames = cand_frames
                ydiff = cand_ydiff
                standard_shot = cand_std
                layup_shot = cand_layup
                break

        if standard_shot or layup_shot:
            start_ball = recent_balls[0]
            start_frame = recent_frames[0]
            capsules_at_release = self.player_history.get(start_frame) or player_capsules
            shooter_id = self._get_closest_player(start_ball, capsules_at_release) or self._get_closest_player(start_ball, player_capsules)

            # Calculate defender distance at release moment
            defender_dist = 999.0
            if shooter_id is not None and shooter_id in capsules_at_release:
                shooter_cap = capsules_at_release[shooter_id]
                shooter_pos = shooter_cap.meter_pos
                if shooter_pos:
                    shooter_team = player_teams.get(str(shooter_id), "Unknown") if player_teams else "Unknown"
                    min_dist = float('inf')
                    for pid, cap in player_capsules.items():
                        if pid == shooter_id:
                            continue
                        if cap.meter_pos:
                            other_team = player_teams.get(str(pid), "Unknown") if player_teams else "Unknown"
                            if player_teams and shooter_team != "Unknown" and other_team != "Unknown":
                                if other_team == shooter_team:
                                    continue
                            d = shooter_pos.distance_to(cap.meter_pos)
                            if d < min_dist:
                                min_dist = d
                    if min_dist != float('inf'):
                        defender_dist = min_dist

            # Target hoop selection:
            # In panning single-hoop camera views, target the actively visible rim.
            if len(self.visible_rim_indices) == 1:
                target_hoop = next(iter(self.visible_rim_indices))
            elif start_ball.center.x > self.frame_w * 0.625:
                target_hoop = 1  # Right rim
            elif start_ball.center.x < self.frame_w * 0.375:
                target_hoop = 0  # Left rim
            else:
                target_hoop = 0 if start_ball.center.x > self.frame_w / 2 else 1

            # Free throw verification: must be in FT mode and at FT distance
            is_ft_shot = False
            if self.is_free_throw_mode:
                target_rim = self.rims[target_hoop]
                start_dist = start_ball.center.distance_to(target_rim.center)
                if (self.frame_w * 0.11) < start_dist < (self.frame_w * 0.25):
                    is_ft_shot = True
            shot = {
                "id": len(self.completed_shots) + len(self.active_shots),
                "shooter_id": shooter_id,
                "start_frame": start_frame,
                "start_px": start_ball.center.as_tuple(),
                "apex_y": start_ball.center.y,
                "status": "rising",
                "target_hoop": target_hoop,
                "defender_dist": defender_dist,
                "is_free_throw": is_ft_shot
            }

            # Determine Shot Zone (3-Point vs 2-Point) via Takeoff Floor Contact (FIBA Art. 16.2.3)
            shooter_takeoff_cap = capsules_at_release.get(shooter_id) if shooter_id is not None else None
            if shooter_takeoff_cap is None and shooter_id is not None:
                shooter_takeoff_cap = player_capsules.get(shooter_id)

            zone_determined = None
            if self.calibrated_court and shooter_takeoff_cap and self.geometry:
                if shooter_takeoff_cap.meter_pos:
                    mx, my = shooter_takeoff_cap.meter_pos.x, shooter_takeoff_cap.meter_pos.y
                else:
                    foot_pt = shooter_takeoff_cap.ground_contact
                    mx, my = self.geometry.pixel_to_meter(foot_pt.x, foot_pt.y)

                shot["coord_m"] = (float(mx), float(my))
                shot["takeoff_ground_m"] = (float(mx), float(my))

                if hasattr(self.geometry, "evaluate_player_floor_status"):
                    floor_status = self.geometry.evaluate_player_floor_status(shooter_takeoff_cap, attacking_basket=shot["target_hoop"])
                    shot["floor_status"] = floor_status
                    if floor_status.get("is_three"):
                        zone_determined = "above_the_break_three"
                    elif floor_status.get("in_paint"):
                        zone_determined = "paint"
                    else:
                        zone_determined = "mid_range"
                elif hasattr(self.geometry, "get_zone"):
                    z = self.geometry.get_zone(mx, my)
                    if z and z not in ("out_of_bounds", "Unknown"):
                        zone_determined = z
            else:
                shot["coord_m"] = None

            if zone_determined:
                shot["zone"] = zone_determined
            elif self.geometry is not None and (self._rims_detected or not self.calibrated_court):
                # Perspective-scaled local distance from active target rim using player height
                target_rim = self.rims[shot["target_hoop"]] if (self.rims and len(self.rims) > shot["target_hoop"]) else None
                if target_rim:
                    s_cap = shooter_takeoff_cap
                    pos_x = s_cap.ground_contact.x if s_cap else start_ball.center.x
                    pos_y = s_cap.ground_contact.y if s_cap else start_ball.center.y
                    px_per_m = (s_cap.height / 1.85) if (s_cap and s_cap.height > 20) else (self.frame_w * 0.032)
                    px_per_m = float(np.clip(px_per_m, 25.0, 80.0))

                    # Approximate floor projection directly below the 3.05m rim
                    rim_floor_x = target_rim.center.x
                    rim_floor_y = target_rim.center.y + 3.05 * px_per_m * 0.55
                    dx_m = (pos_x - rim_floor_x) / px_per_m
                    # Depth foreshortening (~0.55) on angled elevated gym cameras
                    dy_m = (pos_y - rim_floor_y) / (px_per_m * 0.55)
                    radial_m = float(np.hypot(dx_m, dy_m))

                    if radial_m >= 6.75:
                        shot["zone"] = "above_the_break_three"
                    elif radial_m <= 3.6:
                        shot["zone"] = "paint"
                    else:
                        shot["zone"] = "mid_range"
                else:
                    shot["zone"] = "paint_or_midrange"
            else:
                shot["zone"] = "paint_or_midrange"

            # Calculate Expected Points (xPTS) and Shot Quality
            is_three = shot.get("zone") and "three" in str(shot.get("zone")).lower()
            if defender_dist > 2.5:
                shot_quality = 0.38 if is_three else 0.65
            elif defender_dist < 1.2:
                shot_quality = 0.20 if is_three else 0.40
            else:
                # Interpolate between 1.2m and 2.5m
                t = (defender_dist - 1.2) / (2.5 - 1.2)
                q_min = 0.20 if is_three else 0.40
                q_max = 0.38 if is_three else 0.65
                shot_quality = q_min + t * (q_max - q_min)

            shot["shot_quality"] = shot_quality
            shot["expected_points"] = (3.0 if is_three else 2.0) * shot_quality

            self.active_shots.append(shot)

    def _trajectory_crosses_rim(self, rim_idx: int, prev_ball: Ball, curr_ball: Ball, shot_min_y: float = None) -> bool:
        """Checks whether the ball trajectory segment passed through the rim or emerged from the net."""
        if prev_ball is None or curr_ball is None:
            return False
        rim = self.rims[rim_idx]
        y1, y2 = prev_ball.center.y, curr_ball.center.y
        x_tol = max(24.0, rim.radius * 1.65)
        # 1. Trajectory chord crosses the rim horizontal plane while descending
        if y1 <= rim.center.y <= y2 and (y2 - y1) > 0:
            t = (rim.center.y - y1) / (y2 - y1)
            x_cross = prev_ball.center.x + t * (curr_ball.center.x - prev_ball.center.x)
            if abs(x_cross - rim.center.x) <= x_tol:
                return True
        # 2. Net-exit cylinder directly beneath the rim (catches brief net/backboard occlusions)
        in_net_x = abs(curr_ball.center.x - rim.center.x) <= x_tol
        in_net_y = (rim.center.y - 10) <= curr_ball.center.y <= (rim.center.y + max(65.0, rim.radius * 4.2))
        was_above_rim = (y1 <= rim.center.y + 32) or (shot_min_y is not None and shot_min_y <= rim.center.y + 28)
        if in_net_x and in_net_y and (y2 - y1) >= 0 and was_above_rim:
            return True
        return False

    def _evaluate_active_shots(self, ball: Ball, frame_idx, player_teams=None):
        events = []
        prev_ball = self.ball_history[-2] if len(self.ball_history) >= 2 else None

        for shot in self.active_shots[:]:
            if frame_idx - shot["start_frame"] > int(self._fps * 3.5):
                self.active_shots.remove(shot)
                continue
            zi = shot["target_hoop"]
            rim = self.rims[zi]

            shot["min_y"] = min(shot.get("min_y", ball.center.y), ball.center.y)
            shot["min_rim_dist"] = min(shot.get("min_rim_dist", 9999.0), ball.center.distance_to(rim.center))

            if ball.center.y < shot["apex_y"]:
                shot["apex_y"] = ball.center.y

            if ball.center.y > shot["apex_y"] + 10 and shot["status"] == "rising":
                shot["status"] = "falling"

            is_near_rim = abs(ball.center.x - rim.center.x) <= max(26.0, rim.radius * 1.65) and (
                rim.center.y - rim.radius - 15
            ) <= ball.center.y <= (rim.center.y + max(58.0, rim.radius * 3.8))
            is_falling_or_rim = (shot["status"] == "falling") or (is_near_rim and ball.center.y >= shot["apex_y"])
            if is_falling_or_rim:
                is_rim_make = rim_contains_ball(rim, ball) or self._trajectory_crosses_rim(
                    zi, prev_ball, ball, shot_min_y=shot["min_y"]
                )
                if is_rim_make and self.cooldown[zi] == 0:
                    # MADE SHOT
                    shot["status"] = "made"
                    shooter_team = (
                        player_teams.get(str(shot["shooter_id"]))
                        if (player_teams and shot.get("shooter_id") is not None)
                        else None
                    )
                    team = shooter_team if shooter_team in ("home", "away") else self._basket_to_team(zi)
                    shot["team"] = team
                    self.active_shots.remove(shot)
                    self.completed_shots.append(shot)
                    
                    is_three = shot.get("zone") and "three" in str(shot.get("zone")).lower()
                    is_ft = shot.get("is_free_throw", False) and not is_three
                    if is_ft:
                        points = 1
                        self.free_throws_made[team] += 1
                        self.free_throws_attempted[team] += 1
                        evt_type = "FREE_THROW_MAKE"
                    elif is_three:
                        points = 3
                        evt_type = "SHOT_MAKE"
                    else:
                        points = 2
                        evt_type = "SHOT_MAKE"

                    self.scores[zi] += points
                    self.team_scores[team] += points
                    self.cooldown[zi] = self.cooldown_frames
                    self.is_free_throw_mode = False
                    if self.player_registry and shot["shooter_id"] is not None:
                        self.player_registry.record_action(shot["shooter_id"], evt_type, points=points, details={"zone": shot["zone"]})
                    
                    events.append({
                        "type": evt_type,
                        "shooter_id": shot["shooter_id"],
                        "team": team,
                        "zone": "free_throw" if is_ft else shot["zone"],
                        "coord_m": shot["coord_m"],
                        "points": points,
                        "shot_quality": round(shot.get("shot_quality", 0.5), 2),
                        "expected_points": round(shot.get("expected_points", 1.0), 2),
                        "defender_dist": round(shot.get("defender_dist", 999.0), 2)
                    })
                    print(f"  🏀 MADE SHOT by Player {shot['shooter_id']} "
                          f"({team}) at zone {shot['zone']}!")

                elif ball.center.y > self._rim_bottom_y[zi] + max(18.0, rim.radius * 1.1) and frame_idx - shot["start_frame"] > 12:
                    approached_rim = (
                        shot["min_rim_dist"] <= max(rim.radius * 6.5, self.frame_w * 0.11)
                        and shot["min_y"] <= max(rim.center.y + 95.0, self.frame_h * 0.28)
                    )
                    self.active_shots.remove(shot)
                    if not approached_rim:
                        continue
                    shot["status"] = "missed"
                    shooter_team = (
                        player_teams.get(str(shot["shooter_id"]))
                        if (player_teams and shot.get("shooter_id") is not None)
                        else None
                    )
                    team = shooter_team if shooter_team in ("home", "away") else self._basket_to_team(zi)
                    shot["team"] = team
                    self.completed_shots.append(shot)
                    
                    is_three = shot.get("zone") and "three" in str(shot.get("zone")).lower()
                    is_ft = shot.get("is_free_throw", False) and not is_three
                    if is_ft:
                        self.free_throws_attempted[team] += 1
                        evt_type = "FREE_THROW_MISS"
                    else:
                        evt_type = "SHOT_MISS"
                    self.is_free_throw_mode = False
                    if self.player_registry and shot["shooter_id"] is not None:
                        self.player_registry.record_action(shot["shooter_id"], evt_type, points=0, details={"zone": shot["zone"]})

                    events.append({
                        "type": evt_type,
                        "shooter_id": shot["shooter_id"],
                        "team": team,
                        "zone": "free_throw" if is_ft else shot["zone"],
                        "coord_m": shot["coord_m"],
                        "points": 0,
                        "shot_quality": round(shot.get("shot_quality", 0.5), 2),
                        "expected_points": round(shot.get("expected_points", 1.0), 2),
                        "defender_dist": round(shot.get("defender_dist", 999.0), 2)
                    })
                    print(f"  ❌ MISSED SHOT by Player {shot['shooter_id']} "
                          f"({team}) from {shot['zone']}.")

        return events

    def _get_closest_player(self, ball: Ball, player_capsules):
        closest_id = None
        min_dist = float('inf')
        for pid, cap in player_capsules.items():
            d_head = ball.center.distance_to(cap.head)
            d_center = ball.center.distance_to(cap.center)
            d_foot = ball.center.distance_to(cap.foot)
            dist = min(d_head, d_center, d_foot)
            if dist < min_dist:
                min_dist = dist
                closest_id = pid

        if min_dist < 450:
            return closest_id
        return None

    def get_total_scores(self):
        return {
            "home_pts": self.team_scores["home"],
            "away_pts": self.team_scores["away"],
            "left_basket_pts": self.scores[0],
            "right_basket_pts": self.scores[1],
            "total_baskets": (self.team_scores["home"] + self.team_scores["away"]) // 2,
            "sides_swapped": self._sides_swapped,
        }
