import os
from types import SimpleNamespace
import cv2
import numpy as np
from ultralytics import YOLO
from ultralytics.trackers.byte_tracker import BYTETracker
import torch
from .primitives import Ball, Rim, PlayerCapsule, bbox_to_ball, bbox_to_player, bbox_to_rim
from .rim_detector import RimDetector

try:
    from sahi import AutoDetectionModel
    from sahi.predict import get_sliced_prediction
    HAS_SAHI = True
except ImportError:
    HAS_SAHI = False


DEFAULT_MODEL_CANDIDATES = ("yolo26n.pt", "yolo11n.pt", "yolov8n.pt")


def resolve_model_variant(model_variant=None):
    if model_variant:
        return model_variant

    env_model = os.getenv("HOOP_STATS_YOLO_MODEL")
    if env_model:
        return env_model

    for candidate in DEFAULT_MODEL_CANDIDATES:
        if os.path.exists(candidate):
            return candidate

    return "yolov8n.pt"


class HoopDetector:
    def __init__(self, model_variant=None, hoop_model_variant=None):
        model_variant = resolve_model_variant(model_variant)
        hoop_model_variant = hoop_model_variant or os.getenv(
            "HOOP_STATS_HOOP_MODEL",
            "models/hoop_detector_yolo11.pt",
        )
        self.selected_model = model_variant
        self.optimized_model_path = model_variant
        self.hoop_model_variant = hoop_model_variant
        self.hoop_model = self._load_optional_hoop_model(hoop_model_variant)
        self._cv_rim_detector = None
        self._static_ball_hits = {}

        # Load the base PyTorch model first (needed to check/export)
        try:
            base_model = YOLO(model_variant)
        except Exception as exc:
            fallback_model = os.getenv("HOOP_STATS_YOLO_FALLBACK", "yolov8n.pt")
            print(f"  [HoopDetector] Could not load '{model_variant}': {exc}")
            print(f"  [HoopDetector] Falling back to '{fallback_model}'.")
            model_variant = fallback_model
            self.selected_model = fallback_model
            base_model = YOLO(fallback_model)

        self.device_name = "CPU"
        optimized_model_path = model_variant

        # ── Hardware Auto-Detection & Optimization ────────────────────

        # 1. Check for NVIDIA CUDA & ONNX Runtime CUDA Acceleration
        if torch.cuda.is_available():
            self.device_name = f"GPU (CUDA: {torch.cuda.get_device_name(0)})"
            try:
                import onnxruntime as ort
                if 'CUDAExecutionProvider' in ort.get_available_providers():
                    onnx_path = model_variant.replace('.pt', '.onnx')
                    if os.path.exists(onnx_path):
                        optimized_model_path = onnx_path
                        self.device_name += " [ONNX CUDA Accelerated]"
            except ImportError:
                pass
            self.model = YOLO(optimized_model_path if optimized_model_path != model_variant else base_model)

        # 2. Check for Windows DirectML / OpenVINO ONNX Execution Providers
        else:
            try:
                import onnxruntime as ort
                providers = ort.get_available_providers()
                if 'CUDAExecutionProvider' in providers:
                    self.device_name = "GPU (ONNX CUDA)"
                    onnx_path = model_variant.replace('.pt', '.onnx')
                    if os.path.exists(onnx_path):
                        optimized_model_path = onnx_path
                elif 'DmlExecutionProvider' in providers:
                    self.device_name = "GPU (DirectML / AMD)"
                    onnx_path = model_variant.replace('.pt', '.onnx')
                    if os.path.exists(onnx_path):
                        optimized_model_path = onnx_path
                    elif os.getenv("HOOP_STATS_AUTO_EXPORT", "0") == "1":
                        print(f"  [Optimizer] Exporting {model_variant} to ONNX for AMD/DirectML acceleration...")
                        base_model.export(format="onnx", dynamic=True)
                        optimized_model_path = onnx_path
                    else:
                        self.device_name = "CPU"
                elif 'OpenVINOExecutionProvider' in providers:
                    self.device_name = "CPU (ONNX OpenVINO)"
                    onnx_path = model_variant.replace('.pt', '.onnx')
                    if os.path.exists(onnx_path):
                        optimized_model_path = onnx_path
            except ImportError:
                pass

            # 3. If no GPU, optimize for CPU using OpenVINO
            if self.device_name == "CPU":
                try:
                    import openvino  # noqa: F401
                    ov_dir = model_variant.replace('.pt', '_openvino_model/')
                    if os.path.exists(ov_dir):
                        self.device_name = "CPU (OpenVINO Optimized)"
                        optimized_model_path = ov_dir
                    elif os.getenv("HOOP_STATS_AUTO_EXPORT", "0") == "1":
                        self.device_name = "CPU (OpenVINO Optimized)"
                        print(f"  [Optimizer] Exporting {model_variant} to OpenVINO for CPU acceleration...")
                        base_model.export(format="openvino")
                        optimized_model_path = ov_dir
                except ImportError:
                    pass

            if optimized_model_path != model_variant:
                self.model = YOLO(optimized_model_path, task='detect')
            else:
                self.model = base_model
            self.optimized_model_path = optimized_model_path

    def _load_optional_hoop_model(self, hoop_model_variant):
        if not hoop_model_variant or not os.path.exists(hoop_model_variant):
            print(
                "  [HoopDetector] Hoop-specific model not found; "
                "rim detection will use CV backboard/rim fallback."
            )
            return None

        try:
            return YOLO(hoop_model_variant)
        except Exception as exc:
            print(f"  [HoopDetector] Could not load hoop model '{hoop_model_variant}': {exc}")
            return None

    def create_player_tracker(self, frame_rate: float = 10.0):
        """Creates a dedicated Ultralytics BYTETracker instance for person detections only."""
        args = SimpleNamespace(
            tracker_type="bytetrack",
            track_high_thresh=0.30,
            track_low_thresh=0.10,
            new_track_thresh=0.30,
            track_buffer=max(20, int(frame_rate * 2.5)),
            match_thresh=0.80,
            fuse_score=True,
        )
        return BYTETracker(args)

    def _detect_ball_in_crops(
        self, frame, crop_boxes: list[list[float]], fw: int, fh: int, conf: float = 0.11
    ) -> list[list[float]]:
        """Runs high-sensitivity sports-ball YOLO pass on cropped frame regions."""
        found: list[list[float]] = []
        for box in crop_boxes:
            rx1, ry1, rx2, ry2 = [int(v) for v in box]
            rx1, ry1 = max(0, rx1), max(0, ry1)
            rx2, ry2 = min(fw, rx2), min(fh, ry2)
            if rx2 - rx1 > 32 and ry2 - ry1 > 32:
                patch = frame[ry1:ry2, rx1:rx2]
                patch_res = self.model(patch, classes=[32], verbose=False, conf=conf, imgsz=640)
                for r in patch_res:
                    for pbox in r.boxes:
                        bx1, by1, bx2, by2 = pbox.xyxy[0].tolist()
                        full_box = [bx1 + rx1, by1 + ry1, bx2 + rx1, by2 + ry1]
                        if self._is_plausible_ball_box(full_box, fw, fh, frame=frame):
                            found.append(full_box)
        return found

    def detect_frame(
        self,
        frame,
        rim_focus_boxes=None,
        player_conf: float = 0.32,
        ball_conf: float = 0.14,
        tracker=None,
        ball_roi_box=None,
        use_sahi: bool = False,
        fallback_court_crops: bool = False,
    ) -> dict:
        """
        Single-pass YOLO inference detecting both players (class 0) and sports balls
        (class 32) simultaneously, with optional ByteTrack tracking and high-res
        rim/ball ROI focus crops when no full-frame ball is found.
        """
        fh, fw = frame.shape[:2]
        min_conf = min(player_conf, ball_conf)
        results = self.model(frame, classes=[0, 32], verbose=False, conf=min_conf, imgsz=640)

        player_indices = []
        player_boxes = []
        raw_ball_boxes = []

        if results and len(results[0].boxes) > 0:
            boxes_obj = results[0].boxes
            boxes_xyxy = boxes_obj.xyxy.cpu().numpy()
            clss = boxes_obj.cls.cpu().numpy().astype(int)
            confs = boxes_obj.conf.cpu().numpy()
            for idx, (box, cls_id, conf) in enumerate(zip(boxes_xyxy, clss, confs)):
                if cls_id == 0 and conf >= player_conf:
                    player_indices.append(idx)
                    player_boxes.append(box.tolist())
                elif cls_id == 32 and conf >= ball_conf:
                    if self._is_plausible_ball_box(box, fw, fh, frame=frame):
                        raw_ball_boxes.append(box.tolist())

        # High-resolution crop pass around active rims or last known ball ROI (skip redundant ROI overlap)
        focus_crops = []
        if not raw_ball_boxes and rim_focus_boxes:
            focus_crops.extend(rim_focus_boxes)
        if not raw_ball_boxes and ball_roi_box is not None:
            bx1, by1, bx2, by2 = ball_roi_box
            bcx, bcy = (bx1 + bx2) / 2.0, (by1 + by2) / 2.0
            covered = any(fx1 <= bcx <= fx2 and fy1 <= bcy <= fy2 for fx1, fy1, fx2, fy2 in focus_crops)
            if not covered:
                focus_crops.append(ball_roi_box)

        if focus_crops:
            raw_ball_boxes.extend(self._detect_ball_in_crops(frame, focus_crops, fw, fh, conf=0.11))

        if not raw_ball_boxes and fallback_court_crops:
            court_crops = [
                [0, int(fh * 0.05), int(fw * 0.54), int(fh * 0.72)],
                [int(fw * 0.44), int(fh * 0.05), fw, int(fh * 0.72)],
            ]
            raw_ball_boxes.extend(self._detect_ball_in_crops(frame, court_crops, fw, fh, conf=0.11))

        if not raw_ball_boxes and (use_sahi or os.getenv("HOOP_STATS_USE_SAHI", "0") == "1"):
            raw_ball_boxes = self.detect_ball_raw(frame, rim_focus_boxes=None, use_sahi=True)

        deduped_balls = self._dedup_boxes(raw_ball_boxes)
        filtered_balls = self._filter_static_ball_false_positives(deduped_balls, fh=fh)
        balls = [bbox_to_ball(b[0], b[1], b[2], b[3]) for b in filtered_balls]

        tracked_players = []
        if player_indices:
            if tracker is not None:
                person_det_slice = results[0].boxes[player_indices]
                tracks = tracker.update(person_det_slice.cpu(), img=frame)
                for trk in tracks:
                    tracked_players.append(([float(trk[0]), float(trk[1]), float(trk[2]), float(trk[3])], int(trk[4])))
            else:
                for b in player_boxes:
                    tracked_players.append((b, None))

        return {
            "players": tracked_players,
            "balls": balls,
        }

    def _is_plausible_ball_box(self, box, fw: int, fh: int, frame=None) -> bool:
        bw = float(box[2] - box[0])
        bh = float(box[3] - box[1])
        if bw <= 2.0 or bh <= 2.0:
            return False
        aspect = max(bw, bh) / min(bw, bh)
        if aspect > 2.1:
            return False
        max_diam = max(48.0, fw * 0.055)
        if bw > max_diam or bh > max_diam:
            return False
        if frame is not None and frame.size > 0 and float(np.mean(frame)) >= 60.0:
            x1, y1 = max(0, int(box[0])), max(0, int(box[1]))
            x2, y2 = min(fw, int(box[2]) + 1), min(fh, int(box[3]) + 1)
            patch = frame[y1:y2, x1:x2]
            if patch.size > 0:
                ph, pw = patch.shape[:2]
                if ph >= 8 and pw >= 8:
                    core = patch[ph // 4 : (3 * ph) // 4, pw // 4 : (3 * pw) // 4]
                else:
                    core = patch
                hsv = cv2.cvtColor(core, cv2.COLOR_BGR2HSV)
                h, s, v = hsv[:, :, 0], hsv[:, :, 1], hsv[:, :, 2]
                h50 = float(np.median(h))
                s50 = float(np.median(s))
                orange_ratio = float(np.mean(((h <= 26) | (h >= 165)) & (s >= 40) & (v >= 40)))
                if not ((h50 <= 26 or h50 >= 165) and s50 >= 35 and orange_ratio >= 0.28):
                    return False
        return True

    def _filter_static_ball_false_positives(self, boxes: list[list[float]], fh: int = 720) -> list[list[float]]:
        """Suppresses stationary logos/door handles/shoes repeatedly misclassified as balls."""
        self._static_call_idx = getattr(self, "_static_call_idx", 0) + 1
        last_seen_map = getattr(self, "_static_ball_last_seen", None)
        if last_seen_map is None:
            last_seen_map = {}
            self._static_ball_last_seen = last_seen_map

        active_keys = set()
        kept = []
        upper_cutoff = fh * 0.28
        for b in boxes:
            cx_px = (b[0] + b[2]) / 2.0
            cy_px = (b[1] + b[3]) / 2.0
            key = (int(cx_px // 14), int(cy_px // 14))
            active_keys.add(key)
            self._static_ball_hits[key] = self._static_ball_hits.get(key, 0) + 1
            last_seen_map[key] = self._static_call_idx
            limit = 4 if cy_px < upper_cutoff else 8
            if self._static_ball_hits[key] < limit:
                kept.append(b)

        # Only decay static hit counts after >8 consecutive calls absent (handles alternating-frame flicker)
        for key in list(self._static_ball_hits.keys()):
            if key not in active_keys and (self._static_call_idx - last_seen_map.get(key, 0)) > 8:
                self._static_ball_hits[key] -= 1
                if self._static_ball_hits[key] <= 0:
                    del self._static_ball_hits[key]
                    last_seen_map.pop(key, None)
        return kept

    def detect_players(self, frame) -> list[PlayerCapsule]:
        """
        Detects players (class 0 in COCO) and returns PlayerCapsule primitives.
        """
        results = self.model(frame, classes=[0], verbose=False)
        detections = []
        for r in results:
            for box in r.boxes:
                x1, y1, x2, y2 = box.xyxy[0].tolist()
                detections.append(bbox_to_player(x1, y1, x2, y2))
        return detections

    def detect_players_raw(self, frame) -> list[list[float]]:
        """
        Detects players and returns raw bounding boxes [x1, y1, x2, y2].
        Kept for backward compatibility with ROI tracker init.
        """
        results = self.model(frame, classes=[0], verbose=False)
        detections = []
        for r in results:
            for box in r.boxes:
                detections.append(box.xyxy[0].tolist())
        return detections

    def detect_ball(self, frame, rim_focus_boxes=None, use_sahi: bool = False) -> list[Ball]:
        """
        Detects sports balls (class 32 in COCO) and returns Ball primitives.
        Supports:
        1. Korb-Fokus-Tracking: high-res inference on focused rim zones (radius ~220px).
        2. SAHI (Sliced Aided Hyper Inference) for small 12-16px balls in wide shots.
        3. Standard full-frame YOLO with adaptive confidence fallback.
        """
        raw_boxes = self.detect_ball_raw(frame, rim_focus_boxes=rim_focus_boxes, use_sahi=use_sahi)
        return [bbox_to_ball(b[0], b[1], b[2], b[3]) for b in raw_boxes]

    def detect_ball_raw(self, frame, rim_focus_boxes=None, use_sahi: bool = False) -> list[list[float]]:
        raw_boxes = []
        fh, fw = frame.shape[:2]

        # 1. Korb-Fokus-Tracking: If rim focus boxes provided, crop & run with high sensitivity
        if rim_focus_boxes:
            for box in rim_focus_boxes:
                rx1, ry1, rx2, ry2 = box
                rx1, ry1 = max(0, int(rx1)), max(0, int(ry1))
                rx2, ry2 = min(fw, int(rx2)), min(fh, int(ry2))
                if rx2 - rx1 > 20 and ry2 - ry1 > 20:
                    patch = frame[ry1:ry2, rx1:rx2]
                    patch_res = self.model(patch, classes=[32], verbose=False, conf=0.12)
                    for r in patch_res:
                        for pbox in r.boxes:
                            bx1, by1, bx2, by2 = pbox.xyxy[0].tolist()
                            raw_boxes.append([bx1 + rx1, by1 + ry1, bx2 + rx1, by2 + ry1])

        # 2. SAHI Sliced Inference
        if (use_sahi or os.getenv("HOOP_STATS_USE_SAHI", "0") == "1") and HAS_SAHI:
            if not hasattr(self, "sahi_model") or self.sahi_model is None:
                try:
                    self.sahi_model = AutoDetectionModel.from_pretrained(
                        model_type='yolov8',
                        model_path=self.selected_model,
                        confidence_threshold=0.15,
                        device='cuda:0' if torch.cuda.is_available() else 'cpu'
                    )
                except Exception:
                    self.sahi_model = None

            if getattr(self, "sahi_model", None) is not None:
                try:
                    sahi_res = get_sliced_prediction(
                        frame,
                        self.sahi_model,
                        slice_height=320,
                        slice_width=320,
                        overlap_height_ratio=0.2,
                        overlap_width_ratio=0.2,
                        verbose=0
                    )
                    for pred in sahi_res.object_prediction_list:
                        if pred.category.id == 32 or "ball" in str(pred.category.name).lower():
                            bbox = pred.bbox
                            raw_boxes.append([bbox.minx, bbox.miny, bbox.maxx, bbox.maxy])
                except Exception:
                    pass

        # 3. Standard full-frame YOLO detection (conf=0.15 for higher recall on balls)
        if not raw_boxes:
            results = self.model(frame, classes=[32], verbose=False, conf=0.15)
            for r in results:
                for rbox in r.boxes:
                    raw_boxes.append(rbox.xyxy[0].tolist())

        return self._dedup_boxes(raw_boxes)

    def _dedup_boxes(self, raw_boxes: list[list[float]]) -> list[list[float]]:
        if len(raw_boxes) <= 1:
            return raw_boxes

        deduped = []
        for b in raw_boxes:
            is_dup = False
            for d in deduped:
                ix1 = max(b[0], d[0])
                iy1 = max(b[1], d[1])
                ix2 = min(b[2], d[2])
                iy2 = min(b[3], d[3])
                inter = max(0, ix2 - ix1) * max(0, iy2 - iy1)
                area_b = (b[2] - b[0]) * (b[3] - b[1])
                area_d = (d[2] - d[0]) * (d[3] - d[1])
                union = area_b + area_d - inter
                if union > 0 and (inter / union) > 0.4:
                    is_dup = True
                    break
            if not is_dup:
                deduped.append(b)
        return deduped

    def get_jersey_crop(self, frame, bbox):
        """
        Crops the player's torso area where the jersey number is likely.
        Accepts either [x1, y1, x2, y2] list or a PlayerCapsule.
        """
        if isinstance(bbox, PlayerCapsule):
            x1 = int(bbox.head.x - bbox.width / 2)
            y1 = int(bbox.head.y)
            x2 = int(bbox.head.x + bbox.width / 2)
            y2 = int(bbox.foot.y)
        else:
            x1, y1, x2, y2 = map(int, bbox)
        h_frame, w_frame = frame.shape[:2]
        x1 = max(0, min(x1, w_frame - 1))
        x2 = max(0, min(x2, w_frame))
        y1 = max(0, min(y1, h_frame - 1))
        y2 = max(0, min(y2, h_frame))
        if x2 <= x1 or y2 <= y1:
            return frame[0:0, 0:0]

        h = y2 - y1
        crop = frame[y1 + int(h * 0.1): y1 + int(h * 0.5), x1:x2]
        return crop

    def detect_rims(self, frame) -> list[Rim]:
        """
        Detects basketball hoops (class 1 in custom model, falling back to
        backboard-anchored CV RimDetector when the custom model finds none).
        """
        fh, fw = frame.shape[:2]
        detections = []

        if self.hoop_model is not None:
            results = self.hoop_model(frame, classes=[1], verbose=False, conf=0.35)
            for r in results:
                for box in r.boxes:
                    x1, y1, x2, y2 = box.xyxy[0].tolist()
                    bw, bh = x2 - x1, y2 - y1
                    cy = (y1 + y2) / 2.0
                    # Reject degenerate giant or floor-level boxes
                    if bw <= fw * 0.35 and bh <= fh * 0.35 and cy <= fh * 0.60:
                        detections.append(bbox_to_rim(x1, y1, x2, y2))

        if not detections:
            if (
                self._cv_rim_detector is None
                or self._cv_rim_detector.frame_w != fw
                or self._cv_rim_detector.frame_h != fh
            ):
                self._cv_rim_detector = RimDetector(fw, fh, smoothing=0.45)
            self._cv_rim_detector.detect(frame)
            active = self._cv_rim_detector.get_active_rims()
            detections = [rim for _, rim in active]

        return detections
