from hoop_stats.game_state import GameState


def test_game_events_include_review_contract():
    state = GameState()

    event = state.append_event(
        "scoresheet",
        "SHOT_MAKE",
        {"shooter_id": "12"},
        frame_ref=42,
        confidence=0.87,
        evidence={"bbox": [1, 2, 3, 4]},
        source_camera="cam1",
    )
    snapshot = state.snapshot()
    recent = snapshot["recent_events"][0]

    assert event.event_id
    assert recent["id"] == event.event_id
    assert recent["confidence"] == 0.87
    assert recent["review_status"] == "pending"
    assert recent["evidence"] == {"bbox": [1, 2, 3, 4]}
    assert recent["source_camera"] == "cam1"


def test_analyzer_ocr_attempt_cooldown():
    from hoop_stats.analyzer import _attempt_jersey_ocr

    class DummyDetector:
        def get_jersey_crop(self, frame, target):
            return "crop"

    class DummyOCR:
        def __init__(self, seq):
            self.seq = list(seq)
            self.calls = 0

        def identify_number(self, crop):
            self.calls += 1
            return self.seq.pop(0)

    meta = {"jersey": "Unknown", "team": "TBD"}
    ocr = DummyOCR([None, "23"])
    det = DummyDetector()

    # First failed read triggers cooldown of 2
    _attempt_jersey_ocr(ocr, det, None, [0, 0, 10, 10], meta, cooldown_frames=2)
    assert ocr.calls == 1
    assert meta["ocr_cooldown"] == 2

    # Next 2 calls skip OCR while decrementing cooldown
    _attempt_jersey_ocr(ocr, det, None, [0, 0, 10, 10], meta, cooldown_frames=2)
    _attempt_jersey_ocr(ocr, det, None, [0, 0, 10, 10], meta, cooldown_frames=2)
    assert ocr.calls == 1
    assert meta["ocr_cooldown"] == 0

    # Fourth call retries OCR and resolves jersey
    _attempt_jersey_ocr(ocr, det, None, [0, 0, 10, 10], meta, cooldown_frames=2)
    assert ocr.calls == 2
    assert meta["jersey"] == "23"


def test_server_cors_allowed_origins_parsing(monkeypatch):
    import server

    monkeypatch.delenv("ALLOWED_ORIGINS", raising=False)
    defaults = server._get_allowed_origins()
    assert "http://localhost:5173" in defaults
    assert "http://127.0.0.1:5173" in defaults

    monkeypatch.setenv("ALLOWED_ORIGINS", "https://example.com, http://localhost:4173 ")
    assert server._get_allowed_origins() == ["https://example.com", "http://localhost:4173"]
