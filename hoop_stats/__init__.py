"""Lazy-loading package exports for hoop_stats to keep lightweight imports fast."""

from importlib import import_module

_EXPORTS = {
    "BasketballAnalyzer": (".analyzer", "BasketballAnalyzer"),
    "HoopDetector": (".detector", "HoopDetector"),
    "CourtGeometry": (".geometry", "CourtGeometry"),
    "PlayerMetrics": (".metrics", "PlayerMetrics"),
    "JerseyOCR": (".ocr", "JerseyOCR"),
    "DataExporter": (".exporter", "DataExporter"),
    "get_dominant_jersey_color": (".team_colors", "get_dominant_jersey_color"),
    "assign_teams_by_color": (".team_colors", "assign_teams_by_color"),
    "ShotTracker": (".shot_tracker", "ShotTracker"),
    "RimDetector": (".rim_detector", "RimDetector"),
    "PlayerRegistry": (".player_registry", "PlayerRegistry"),
    "PlayerStatSheet": (".player_registry", "PlayerStatSheet"),
    "EventDetector": (".event_detector", "EventDetector"),
    "Point2D": (".primitives", "Point2D"),
    "Ball": (".primitives", "Ball"),
    "Rim": (".primitives", "Rim"),
    "Backboard": (".primitives", "Backboard"),
    "PlayerCapsule": (".primitives", "PlayerCapsule"),
    "CourtLine": (".primitives", "CourtLine"),
    "bbox_to_ball": (".primitives", "bbox_to_ball"),
    "bbox_to_player": (".primitives", "bbox_to_player"),
    "bbox_to_rim": (".primitives", "bbox_to_rim"),
    "bbox_to_backboard": (".primitives", "bbox_to_backboard"),
    "ball_distance": (".primitives", "ball_distance"),
    "rim_contains_ball": (".primitives", "rim_contains_ball"),
    "capsule_distance": (".primitives", "capsule_distance"),
    "ball_near_player": (".primitives", "ball_near_player"),
    "Point3D": (".primitives", "Point3D"),
    "Sphere3D": (".primitives", "Sphere3D"),
    "Cylinder3D": (".primitives", "Cylinder3D"),
    "Ring3D": (".primitives", "Ring3D"),
    "Rect3D": (".primitives", "Rect3D"),
    "Camera3D": (".camera3d", "Camera3D"),
    "make_virtual_camera": (".camera3d", "make_virtual_camera"),
    "RefereeDetector": (".referee_detector", "RefereeDetector"),
    "RefereeClassification": (".referee_detector", "RefereeClassification"),
    "resolve_swisstransfer_url": (".swisstransfer", "resolve_swisstransfer_url"),
    "download_swisstransfer_video": (".swisstransfer", "download_swisstransfer_video"),
}

__all__ = list(_EXPORTS.keys())


def __getattr__(name: str):
    if name not in _EXPORTS:
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
    module_name, attr_name = _EXPORTS[name]
    value = getattr(import_module(module_name, __name__), attr_name)
    globals()[name] = value
    return value


def __dir__():
    return sorted(set(globals()) | set(__all__))
