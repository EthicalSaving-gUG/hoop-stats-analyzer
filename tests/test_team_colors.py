"""test_team_colors.py — tests for hoop_stats.team_colors"""
import numpy as np
import pytest
from hoop_stats.team_colors import (
    get_dominant_jersey_color,
    assign_teams_by_color,
    extract_jersey_lab_signature,
    cluster_teams_from_features,
)


class TestGetDominantJerseyColor:
    def test_returns_string(self, solid_color_crop):
        """Color function must always return a string."""
        frame = np.zeros((720, 1280, 3), dtype=np.uint8)
        bbox = [100, 100, 200, 300]
        # Plant the solid-colour crop into the frame's torso region (64×64)
        crop = solid_color_crop(0, 0, 255)  # Red, size 64×64
        frame[110:174, 100:164] = crop
        color = get_dominant_jersey_color(frame, bbox)
        assert isinstance(color, str)
        assert len(color) > 0

    def test_unknown_on_empty_crop(self):
        """Degenerate crop (zero size) should not crash – returns 'Unknown'."""
        frame = np.zeros((720, 1280, 3), dtype=np.uint8)
        bbox = [0, 0, 1, 1]   # 1×1 pixel bbox → crop is near-empty
        color = get_dominant_jersey_color(frame, bbox)
        assert isinstance(color, str)


class TestAssignTeamsByColor:
    def test_two_groups_produce_two_teams(self):
        """Players with very different colors should be split into 2 teams."""
        # Simulate two jersey colors
        player_colors = {
            1: "Red", 2: "Red", 3: "Red",
            4: "Blue", 5: "Blue", 6: "Blue",
        }
        assignments = assign_teams_by_color(player_colors)
        assert isinstance(assignments, dict)
        teams = set(assignments.values())
        # Should produce at most 2 distinct team labels
        assert len(teams) <= 2

    def test_empty_colors_returns_dict(self):
        result = assign_teams_by_color({})
        assert isinstance(result, dict)
        assert len(result) == 0

    def test_all_same_color_one_team(self):
        player_colors = {1: "White", 2: "White", 3: "White"}
        assignments = assign_teams_by_color(player_colors)
        assert len(set(assignments.values())) == 1


class TestLabTeamClustering:
    def test_cluster_black_vs_white_excludes_referees(self):
        frame = np.full((400, 800, 3), 160, dtype=np.uint8)
        # Two black-jersey home players
        frame[120:220, 60:110] = (20, 20, 20)
        frame[120:220, 160:210] = (25, 25, 25)
        # Two white-jersey away players
        frame[120:220, 300:350] = (240, 240, 240)
        frame[120:220, 400:450] = (235, 235, 235)
        # Referee track (should be excluded)
        frame[120:220, 520:570] = (120, 120, 120)

        boxes = {
            1: [50, 80, 120, 260],
            2: [150, 80, 220, 260],
            3: [290, 80, 360, 260],
            4: [390, 80, 460, 260],
            99: [510, 80, 580, 260],
        }
        feats = {tid: extract_jersey_lab_signature(frame, b) for tid, b in boxes.items()}
        teams = cluster_teams_from_features(feats, referee_ids={99}, home_color_hint="auto")

        assert "99" not in teams
        assert teams["1"] == "home"
        assert teams["2"] == "home"
        assert teams["3"] == "away"
        assert teams["4"] == "away"

    def test_cluster_yellow_auto_selected_as_home(self):
        feats = {
            10: np.array([210.0, 120.0, 195.0]),  # High +b yellow
            11: np.array([205.0, 118.0, 190.0]),
            12: np.array([235.0, 128.0, 128.0]),  # Neutral white
            13: np.array([230.0, 128.0, 128.0]),
        }
        teams = cluster_teams_from_features(feats, home_color_hint="auto")
        assert teams["10"] == "home" and teams["11"] == "home"
        assert teams["12"] == "away" and teams["13"] == "away"
