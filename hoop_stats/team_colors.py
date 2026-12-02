import numpy as np
import cv2
from sklearn.cluster import KMeans
from collections import Counter

# Human-readable color names mapped from HSV ranges
COLOR_RANGES = {
    "Red":     [(0, 85, 70), (10, 255, 255)],
    "Red2":    [(165, 85, 70), (180, 255, 255)],  # Red wraps in HSV
    "Orange":  [(11, 110, 90), (24, 255, 255)],
    "Yellow":  [(25, 95, 95), (36, 255, 255)],
    "Green":   [(37, 60, 60), (85, 255, 255)],
    "Blue":    [(86, 60, 60), (130, 255, 255)],
    "Purple":  [(131, 40, 40), (160, 255, 255)],
    "White":   [(0, 0, 145), (180, 72, 255)],
    "Black":   [(0, 0, 0), (180, 115, 78)],
    "Grey":    [(0, 0, 79), (180, 50, 144)],
}


def _classify_color_name(h, s, v):
    """Map a single HSV pixel to a color name."""
    if v <= 78 and s <= 115:
        return "Black"
    if s <= 72 and v >= 145:
        return "White"
    for name, (lo, hi) in COLOR_RANGES.items():
        if lo[0] <= h <= hi[0] and lo[1] <= s <= hi[1] and lo[2] <= v <= hi[2]:
            return name
    return "Mixed"


def _extract_torso_pixels_bgr(frame, bbox):
    """Extracts tightly cropped torso pixels, excluding warm wood floor when possible."""
    fh, fw = frame.shape[:2]
    x1, y1, x2, y2 = [int(v) for v in bbox]
    x1, y1 = max(0, x1), max(0, y1)
    x2, y2 = min(fw, x2), min(fh, y2)
    h_box = y2 - y1
    w_box = x2 - x1
    if h_box < 8 or w_box < 6:
        return None

    torso = frame[
        y1 + int(h_box * 0.22): y1 + int(h_box * 0.58),
        x1 + int(w_box * 0.26): x2 - int(w_box * 0.26),
    ]
    if torso.size == 0:
        return None

    hsv = cv2.cvtColor(torso, cv2.COLOR_BGR2HSV).reshape(-1, 3)
    bgr = torso.reshape(-1, 3)

    # Filter warm wooden parquet floor & skin highlights when enough jersey pixels remain
    h, s, v = hsv[:, 0], hsv[:, 1], hsv[:, 2]
    wood_or_skin = (h >= 10) & (h <= 23) & (s >= 45) & (s <= 170) & (v >= 90) & (v <= 235)
    fg_idx = np.where(~wood_or_skin)[0]
    if len(fg_idx) >= max(20, int(len(bgr) * 0.25)):
        bgr = bgr[fg_idx]
        hsv = hsv[fg_idx]

    return bgr, hsv


def get_dominant_jersey_color(frame, bbox):
    """
    Crops the jersey (torso area) and returns the dominant color name.
    """
    extracted = _extract_torso_pixels_bgr(frame, bbox)
    if extracted is None:
        return "Unknown"

    _, pixels = extracted
    if len(pixels) == 0:
        return "Unknown"

    if len(pixels) > 500:
        rng = np.random.default_rng(42)
        idx = rng.choice(len(pixels), 500, replace=False)
        pixels = pixels[idx]

    n_unique = len(np.unique(pixels, axis=0))
    if n_unique <= 2:
        center = np.median(pixels, axis=0)
        return _classify_color_name(int(center[0]), int(center[1]), int(center[2]))

    try:
        k = min(3, n_unique)
        km = KMeans(n_clusters=k, n_init=5, random_state=42)
        km.fit(pixels)
        counts = Counter(km.labels_)
        dominant_idx = counts.most_common(1)[0][0]
        center = km.cluster_centers_[dominant_idx]
        h, s, v = int(center[0]), int(center[1]), int(center[2])
        return _classify_color_name(h, s, v)
    except Exception:
        return "Unknown"


def extract_jersey_lab_signature(frame, bbox):
    """Returns median CIE-Lab [L, a, b] torso signature for robust team clustering."""
    extracted = _extract_torso_pixels_bgr(frame, bbox)
    if extracted is None:
        return None
    bgr, _ = extracted
    if len(bgr) == 0:
        return None
    lab = cv2.cvtColor(bgr.reshape(-1, 1, 3), cv2.COLOR_BGR2LAB).reshape(-1, 3)
    return np.median(lab, axis=0).astype(float)


def cluster_teams_from_features(track_features, referee_ids=None, home_color_hint=None):
    """
    Dynamically clusters player tracks into 'home' and 'away' from CIE-Lab torso
    signatures, handling dark vs light (Black vs White) and colored jerseys (Yellow vs Black/White).
    """
    ref_set = set(str(r) for r in (referee_ids or []))
    valid_items = [
        (str(tid), np.asarray(feat, dtype=float))
        for tid, feat in track_features.items()
        if str(tid) not in ref_set and feat is not None
    ]
    if len(valid_items) < 2:
        return {tid: "home" for tid, _ in valid_items}

    feats = np.stack([f for _, f in valid_items], axis=0)
    # Use L + chroma (a, b) with slightly stronger L weight for dark-vs-white separation
    weighted = feats * np.array([1.2, 1.0, 1.0])
    try:
        km = KMeans(n_clusters=2, n_init=10, random_state=42)
        labels = km.fit_predict(weighted)
    except Exception:
        return {tid: "home" for tid, _ in valid_items}

    c0 = feats[labels == 0].mean(axis=0) if np.any(labels == 0) else np.zeros(3)
    c1 = feats[labels == 1].mean(axis=0) if np.any(labels == 1) else np.zeros(3)

    hint = (home_color_hint or "auto").strip().lower()
    if hint in ("black", "dark", "schwarz"):
        home_cluster = 0 if c0[0] <= c1[0] else 1
    elif hint in ("white", "light", "weiss", "weiß"):
        home_cluster = 0 if c0[0] >= c1[0] else 1
    elif hint in ("yellow", "gold", "gelb"):
        # High +b channel in CIE-Lab corresponds to yellow
        home_cluster = 0 if c0[2] >= c1[2] else 1
    else:
        # Auto: if one cluster is strongly yellow (+b > 148), pick it; otherwise darker jersey = home
        if max(c0[2], c1[2]) > 148 and abs(c0[2] - c1[2]) > 15:
            home_cluster = 0 if c0[2] >= c1[2] else 1
        else:
            home_cluster = 0 if c0[0] <= c1[0] else 1

    assignments = {}
    for (tid, _), lbl in zip(valid_items, labels):
        assignments[tid] = "home" if lbl == home_cluster else "away"
    return assignments


def assign_teams_by_color(player_colors, referee_ids=None):
    """
    Given {player_id: color_name}, groups players into at most 2 teams.
    Referees (either listed in referee_ids or with color 'Referee') are
    explicitly isolated and assigned to 'Referee'.
    Returns {player_id: team_name}.
    """
    if not player_colors:
        return {}

    ref_set = set(referee_ids or [])

    candidate_colors = {
        pid: c for pid, c in player_colors.items()
        if pid not in ref_set and c not in ("Referee", "Unknown", "Mixed")
    }

    color_counts = Counter(candidate_colors.values())
    clean = {c: n for c, n in color_counts.items() if n > 0}

    if not clean:
        return {
            pid: ("Referee" if pid in ref_set or player_colors[pid] == "Referee" else "Unknown")
            for pid in player_colors
        }

    sorted_colors = sorted(clean, key=clean.get, reverse=True)
    team_a_color = sorted_colors[0]
    team_b_color = sorted_colors[1] if len(sorted_colors) > 1 else "Other"

    result = {}
    for pid, color in player_colors.items():
        if pid in ref_set or color == "Referee":
            result[pid] = "Referee"
        elif color == team_a_color:
            result[pid] = f"Team {team_a_color}"
        elif color == team_b_color:
            result[pid] = f"Team {team_b_color}"
        else:
            result[pid] = "Other"
    return result


def classify_person_referee_or_player(frame, bbox):
    """
    Convenience function to classify whether a detected person bounding box
    corresponds to a referee (grey shirt, long black pants) or a player.
    Returns: (is_referee: bool, details: dict)
    """
    from .referee_detector import RefereeDetector
    detector = RefereeDetector()
    res = detector.evaluate_person(frame, bbox=bbox)
    return res.is_referee, {
        "confidence": res.confidence,
        "shirt_color": res.shirt_color,
        "pants_type": res.pants_type,
        "has_skin_on_legs": res.has_skin_on_legs,
        "reasons": res.reasons
    }
