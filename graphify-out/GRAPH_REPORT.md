# Graph Report - hoop-stats-analyzer  (2026-12-03)

## Corpus Check
- 109 files · ~137,657 words
- Verdict: corpus is large enough that graph structure adds value.

## Summary
- 1382 nodes · 2845 edges · 79 communities (75 shown, 4 thin omitted)
- Extraction: 88% EXTRACTED · 12% INFERRED · 0% AMBIGUOUS · INFERRED: 339 edges (avg confidence: 0.51)
- Token cost: 0 input · 0 output

## Graph Freshness
- Built from commit: `2883bcd4`
- Run `git rev-parse HEAD` and compare to check if the graph is stale.
- Run `graphify update .` after code changes (no API cost).

## Community Hubs (Navigation)
- PrimitiveRenderer
- ShotTracker
- devDependencies
- App.jsx
- StreamManager
- RimDetector
- server.py
- FramePrescreener
- GameState
- grounding.py
- MultiRoiTracker
- PlayerCapsule
- CourtGeometry
- Camera3D
- __init__.py
- Point2D
- HoopDetector
- Path
- get_dominant_jersey_color
- Sphere3D
- primitives.py
- Ball
- ManualPlayer
- BasketballAnalyzer
- _segment_worker
- primitive_renderer.py
- conftest.py
- BaseAgent
- RefereeAgent
- Point3D
- PoseAnalysisAgent
- ground_image
- .render_frame_3d
- WhistleDetector
- bbox_to_player
- Cylinder3D
- base_agent.py
- Backboard
- dependencies
- RefereeSignalsAgent
- ScoresheetAgent
- TestHoopDetector
- bbox_to_ball
- TestDataExporter
- TestJerseyOCR
- ball_near_player
- TestCamera3DCalibration
- primitives.py
- BenchmarkEvaluator
- CoachReportGenerator
- API Reference
- metrics.py
- Hoop Stats Pro Agent Guide
- Roadmap
- Manuelle Einrichtung
- _TemplateBackedTracker
- 🌟 Highlights & Features
- 🏀 Hoop Stats Pro
- 🏀 AI Coach Game Report: SB Uffenheim
- Offline Analyse
- Live Game
- Grounding
- .calibrate
- 🔄 Hoop-Stats Pipeline Optimization Report
- Calibration & Quality
- React + Vite
- __init__.py
- graphify.md
- graphify.md
- ground_image
- grounding_status
- ManualDashboard.jsx
- .test_camera_position_reasonable
- TestFibaFloorContact
- base_agent.py

## God Nodes (most connected - your core abstractions)
1. `Point2D` - 129 edges
2. `Ball` - 87 edges
3. `PlayerCapsule` - 74 edges
4. `Rim` - 69 edges
5. `ShotTracker` - 58 edges
6. `CourtGeometry` - 52 edges
7. `PrimitiveRenderer` - 50 edges
8. `Point3D` - 46 edges
9. `Camera3D` - 40 edges
10. `HoopDetector` - 40 edges

## Surprising Connections (you probably didn't know these)
- `ManualPlayer` --uses--> `PoseAnalysisAgent`  [INFERRED]
  server.py → hoop_stats/agents/pose_agent.py
- `ManualState` --uses--> `PoseAnalysisAgent`  [INFERRED]
  server.py → hoop_stats/agents/pose_agent.py
- `ManualPlayer` --uses--> `RefereeAgent`  [INFERRED]
  server.py → hoop_stats/agents/referee_agent.py
- `ManualState` --uses--> `RefereeAgent`  [INFERRED]
  server.py → hoop_stats/agents/referee_agent.py
- `ManualPlayer` --uses--> `RefereeSignalsAgent`  [INFERRED]
  server.py → hoop_stats/agents/referee_signals_agent.py

## Import Cycles
- None detected.

## Communities (79 total, 4 thin omitted)

### Community 0 - "PrimitiveRenderer"
Cohesion: 0.13
Nodes (15): PrimitiveRenderer, Renders a simplified geometric view of a basketball game frame., _make_ball(), _make_capsule(), _make_rim(), overlay_renderer(), test_primitive_renderer.py — unit tests for hoop_stats.primitive_renderer, renderer() (+7 more)

### Community 1 - "ShotTracker"
Cohesion: 0.06
Nodes (27): Update rim positions from RimDetector output., Swap which basket each team attacks (called at halftime)., Return 'home' or 'away' based on which team scores into this basket., Auto-trigger halftime swap if we've reached the halftime frame., balls: list of Ball primitives         player_capsules: dict of {player_id: Pla, Looks for a strong upward movement pattern indicating a shot release., Detects basketball jump shots, arcs, and makes/misses.      Strategy:     1., Returns high-resolution focus boxes around the rims for Korb-Fokus-Tracking. (+19 more)

### Community 2 - "devDependencies"
Cohesion: 0.08
Nodes (23): devDependencies, autoprefixer, eslint, @eslint/js, eslint-plugin-react-hooks, eslint-plugin-react-refresh, globals, postcss (+15 more)

### Community 3 - "App.jsx"
Cohesion: 0.06
Nodes (28): dependencies, axios, framer-motion, lucide-react, @mediapipe/tasks-vision, onnxruntime-web, protobufjs, react (+20 more)

### Community 4 - "StreamManager"
Cohesion: 0.10
Nodes (5): CameraReader, Multi-camera stream manager with audio support. Opens each camera source in a d, Continuously reads frames from a single video source., Manages multiple camera + audio sources.      Usage:         mgr = StreamMana, StreamManager

### Community 5 - "RimDetector"
Cohesion: 0.08
Nodes (28): ndarray, Detects bright rectangular backboards with dark border/shooter's box and, Find potential rim circles in the frame using color + shape.         Returns lis, Detects basketball rims in video frames using backboard + color + shape analysis, Assign candidates to left/right rim and update EMA positions., frame_w, frame_h: video dimensions         smoothing: EMA factor (0 = no update,, Apply exponential moving average to rim position., Return (left_confidence, right_confidence). (+20 more)

### Community 6 - "server.py"
Cohesion: 0.08
Nodes (20): _event_to_review_dict(), export_grounding_yolo(), _get_allowed_origins(), get_calibration(), list_review_events(), _load_calibration(), _load_review_state(), _offline_events_from_result() (+12 more)

### Community 7 - "FramePrescreener"
Cohesion: 0.09
Nodes (18): FramePrescreener, ndarray, prescreener.py ============== Lightweight pre-screening pass applied to every, Reset internal state (call after a scene cut or seek)., Summarise a list of ScreenResults for logging / benchmarking., Fast per-frame quality and activity filter.      Parameters     ----------, ScreenResult, test_prescreener.py — tests for hoop_stats.prescreener (+10 more)

### Community 8 - "GameState"
Cohesion: 0.08
Nodes (19): BasketballRules, get_rules(), Basketball Rule Sets — FIBA 2024 and NBA 2024/25.  Provides dataclass-based ru, All rule parameters that differ between FIBA and NBA., Return a rule set by key ('fiba' or 'nba')., GameEvent, GameState, Thread-safe shared game state and event bus for multi-agent Kampfgericht. All a (+11 more)

### Community 9 - "grounding.py"
Cohesion: 0.12
Nodes (23): boxes_to_yolo_labels(), build_prompt(), create_grounder(), GroundingBox, GroundingPoint, GroundingUnavailable, _image_to_data_url(), LocalLocateAnythingGrounder (+15 more)

### Community 10 - "MultiRoiTracker"
Cohesion: 0.12
Nodes (12): _KalmanFilter2D, MultiRoiTracker, roi_tracker.py ============== Multi-object optical tracker with OpenCV tracker, Lightweight 2D Constant Velocity Kalman Filter for tracking bounding box center, Initializes a CSRT tracker and Kalman Filter for a given bounding box., Updates all tracked objects with the new frame, leveraging Kalman prediction, Remove all trackers (e.g., before refreshing from YOLO)., test_add_tracker_invalid_box() (+4 more)

### Community 11 - "PlayerCapsule"
Cohesion: 0.10
Nodes (18): Backboard, ball_distance(), bbox_to_backboard(), bbox_to_ball(), capsule_distance(), CourtLine, A single court marking line segment., Convert a YOLO bounding box [x1, y1, x2, y2] to a Ball primitive. (+10 more)

### Community 12 - "CourtGeometry"
Cohesion: 0.12
Nodes (9): Given a real-world coordinate (mx, my) in meters, returns the name of the shot z, FIBA Art. 23: The boundary lines belong to OUT OF BOUNDS.         Any player fl, FIBA Art. 2.4.3: Restricted Area (Key / Paint).         Standard dimensions: 5., FIBA Art. 16.2.3 & Art. 2.4.4: 3-Point Field Goal Area.         - Radius: 6.75m, FIBA Art. 2.2: Centerline (Mittellinie) is located at x=14.0m.         The cent, FIBA Art. 30: Returns True if the point is in the team's backcourt.         Not, FIBA Art. 30: Returns True if the point is strictly in the frontcourt., Evaluates physical floor contact points for a player according to FIBA rules: (+1 more)

### Community 13 - "Camera3D"
Cohesion: 0.29
Nodes (4): Project a pixel (px, py) onto the ground plane (Y = ground_y).         Returns, Estimate the real-world height (meters) of an object given its foot         and, Lift a 2D PlayerCapsule to a 3D Cylinder., Lift a 2D Ball to a 3D Sphere.          If nearby_players are given, estimate

### Community 14 - "__init__.py"
Cohesion: 0.15
Nodes (5): DataExporter, Export everything including shots., exporter(), test_exporter.py — tests for hoop_stats.exporter (DataExporter), TestDataExporter

### Community 15 - "Point2D"
Cohesion: 0.09
Nodes (13): Point2D, The central foot point — used for court-coordinate transforms., Estimated left foot ground contact point (~quarter width left of center)., Estimated right foot ground contact point (~quarter width right of center)., A 2-D point in pixel or meter space., metrics(), test_metrics.py — pure unit tests for hoop_stats.metrics (no video needed), update_position still accepts (mx, my) tuples. (+5 more)

### Community 16 - "HoopDetector"
Cohesion: 0.07
Nodes (16): HoopDetector, Creates a dedicated Ultralytics BYTETracker instance for person detections only., Runs high-sensitivity sports-ball YOLO pass on cropped frame regions., Single-pass YOLO inference detecting both players (class 0) and sports balls, Suppresses stationary logos/door handles/shoes repeatedly misclassified as balls, Detects players (class 0 in COCO) and returns PlayerCapsule primitives., Detects players and returns raw bounding boxes [x1, y1, x2, y2].         Kept fo, Detects sports balls (class 32 in COCO) and returns Ball primitives.         Sup (+8 more)

### Community 17 - "Path"
Cohesion: 0.19
Nodes (21): BackgroundTasks, Exception, analyze_file(), analyze_swisstransfer(), export3d_file(), manual_upload_video(), _mark_job_failed(), Path (+13 more)

### Community 18 - "get_dominant_jersey_color"
Cohesion: 0.06
Nodes (34): assign_teams_by_color(), _classify_color_name(), classify_person_referee_or_player(), cluster_teams_from_features(), extract_jersey_lab_signature(), _extract_torso_pixels_bgr(), get_dominant_jersey_color(), Returns median CIE-Lab [L, a, b] torso signature for robust team clustering. (+26 more)

### Community 19 - "Sphere3D"
Cohesion: 0.09
Nodes (30): Camera3D, Project a 3D world point to pixel coordinates in this camera., Create a 3D Ring for the basket rim at its known real-world position.         s, Camera model estimated from known court reference points.      Coordinate syst, Cylinder3D, Point3D, A point in 3D world space. Y is up, X is right, Z is forward (into the scene)., Return (x, z) ground-plane position. (+22 more)

### Community 20 - "primitives.py"
Cohesion: 0.25
Nodes (3): PlayerMetrics, Update a player's position.         pos: Point2D (meter-space coordinates) or (, Returns simplified movement points for the player as (x, y) tuples.

### Community 21 - "Ball"
Cohesion: 0.28
Nodes (4): Returns True if the ball overlaps the rim circle     (center-to-center distance, rim_contains_ball(), Checks whether the ball trajectory segment passed through the rim or emerged fro, TestRimContainsBall

### Community 22 - "ManualPlayer"
Cohesion: 0.16
Nodes (8): BaseModel, GameClockAgent, Whistle detected → stop clocks (dead ball)., ShotClockAgent, manual_add_player(), manual_start(), ManualPlayer, ManualState

### Community 23 - "BasketballAnalyzer"
Cohesion: 0.21
Nodes (8): BasketballAnalyzer, Accelerated pipeline that splits the video into segments processed in, main(), test_integration.py =================== End-to-end integration test: runs Bask, run_fast() on the first 300 frames should produce:     - a .json file that is v, Speed benchmark: run_fast() should be at least 1.5× faster than run()     on th, test_run_fast_is_faster_than_run(), test_run_fast_produces_valid_output()

### Community 24 - "_segment_worker"
Cohesion: 0.13
Nodes (17): _attempt_jersey_ocr(), Attempts jersey OCR for an unidentified player while throttling consecutive fail, Processes one video segment using Detect-Validate-Track paradigm.     Runs YOLO, _segment_worker(), JerseyOCR, Processes a crop of a player and attempts to find a number.         Uses adapti, Processes player crop and returns (number_str, confidence_float) or (None, 0.0)., get_segment_ranges() (+9 more)

### Community 25 - "primitive_renderer.py"
Cohesion: 0.29
Nodes (5): make_virtual_camera(), ndarray, Project a 3D world point to a different (virtual) camera., Create virtual camera parameters (rvec, tvec, K) for a preset viewing angle., TestVirtualCamera

### Community 26 - "conftest.py"
Cohesion: 0.13
Nodes (16): camera3d.py =========== Camera pose estimation and 2D → 3D lifting for the bas, Detects basketball hoops (class 1 in custom model, falling back to         backb, primitive_renderer.py ===================== Renders simplified geometric views, bbox_to_rim(), PlayerCapsule, primitives.py ============= Lightweight geometric primitives for representing, Horizontal center (same as bbox center-X)., Convert a bounding rectangle to a Rim circle (inscribed). (+8 more)

### Community 27 - "BaseAgent"
Cohesion: 0.18
Nodes (7): calculate_angle(), downsample_densepose_labels(), PoseAnalysisAgent, Pose Analysis Agent supporting both MediaPipe Pose (lightweight) and DensePose, Calculate the 2D angle between three landmarks: a, b, c.     Returns the angle, Vectorized downsampling of DensePose body-part labels to normalized 3D mesh poin, test_downsample_densepose_labels_matches_scalar_math()

### Community 28 - "RefereeAgent"
Cohesion: 0.10
Nodes (36): EventDetector, Processes current frame detections and emits newly recognized events., Detects complex basketball game events and rule violations:     1. Traveling (S, When a shot is made, checks if the shooter received a pass leading to the basket, Swaps attacking court halves at halftime., Ball, Basketball reduced to a center point and radius., create_player() (+28 more)

### Community 29 - "Point3D"
Cohesion: 0.12
Nodes (12): Referee Agent — Schiedsrichter-Modus. Watches for rule violations and flags war, NBA Rule: Defensive player cannot remain in the paint for > 3 seconds         w, FIBA Rule: 2 unsportsmanlike fouls OR 1 technical + 1 unsportsmanlike         =, Whistle detected → log referee whistle event., Scan new events from other agents for referee-relevant triggers., RefereeAgent, _make_ball(), _make_capsule() (+4 more)

### Community 30 - "PoseAnalysisAgent"
Cohesion: 0.15
Nodes (7): CourtGeometry, Loads physical court zones from JSON and converts them to OpenCV contours., Calculates the homography matrix and its inverse.         :param video_points:, Handles the transformation between video pixel coordinates and real-world basket, Transforms real-world court coordinate (Mx, My) back to camera pixel (x, y)., Calculates distance in meters between two transformed points., TestCourtGeometry

### Community 31 - "ground_image"
Cohesion: 0.11
Nodes (22): BoxscoreCalculator, format_seconds_to_time(), parse_time_to_seconds(), ProtocolEntry, manual_stats.py =============== Backend logic and data models for manual baske, Computes comprehensive individual and team basketball statistics., Calculates a full box score line for a single player.         Handles both Vari, Computes entire team boxscore and control balance. (+14 more)

### Community 32 - ".render_frame_3d"
Cohesion: 0.21
Nodes (6): Project a 3D point to pixel. Returns None if behind camera., Draw a 3D sphere as a projected circle with shading., Draw a 3D cylinder as a projected vertical shape with head circle., Draw a 3D ring as a projected ellipse., Draw court floor as a 3D projected grid., Render a 3D scene from a virtual camera angle.

### Community 33 - "WhistleDetector"
Cohesion: 0.20
Nodes (6): ndarray, Return the latest whistle-band confidence ratio (0.0 to ~10.0)., Analyses audio chunks for high-frequency whistle peaks.          Usage:, Args:             sample_rate: Audio sample rate in Hz.             min_freq /, Analyse an audio chunk and return True if a whistle is detected., WhistleDetector

### Community 34 - "bbox_to_player"
Cohesion: 0.19
Nodes (6): BaseAgent, Abstract agent. Subclasses implement `process_frame()`.     The run-loop grabs, Process a single frame from one camera. Implement in subclass., Called when a referee whistle is detected. Override in subclass., Optional hook called once when the agent starts., Optional hook called once when the agent stops.

### Community 35 - "Cylinder3D"
Cohesion: 0.12
Nodes (17): AutomatedCourtCalibrator, CourtCalibrationResult, ndarray, court_calibrator.py =================== Automated basketball court line detect, Calculates homography matrix given at least 4 corresponding pixel coordinates., Performs end-to-end automated court calibration from a raw video frame., Creates Roboflow Supervision PolygonZone instances for basketball zones, Automated calibration of basketball court geometry without manual corner clickin (+9 more)

### Community 36 - "base_agent.py"
Cohesion: 0.18
Nodes (13): Referee Signals Agent.  Uses Google MediaPipe PoseLandmarker (Tasks API) to tr, Any, ndarray, referee_detector.py =================== Computer vision classifier for detecting, Analyzes the leg area to distinguish referees' long black pants ("lange Hose"), Evaluates whether a person detected in the frame is a referee.         Supports, Helper to evaluate directly from MediaPipe landmarks., Evaluates visual characteristics of persons on court to identify referees. (+5 more)

### Community 37 - "Backboard"
Cohesion: 0.08
Nodes (23): event_detector.py ================= Event Detector for Advanced Basketball Eve, # NOTE: self.geometry.get_zone() checks offensive shooting zones (paint, mid, 3p, PlayerRegistry, PlayerStatSheet, player_registry.py ================== Dynamic Player Registry with Late Identi, Registers or updates a tracklet with its team and on-court state., Updates whether a tracklet is currently on the court or on the bench., Records an OCR number observation for track_id.         Applies roster constrai (+15 more)

### Community 38 - "dependencies"
Cohesion: 0.22
Nodes (8): dependencies, axios, framer-motion, lucide-react, devDependencies, autoprefixer, postcss, tailwindcss

### Community 39 - "RefereeSignalsAgent"
Cohesion: 0.11
Nodes (12): Any, ndarray, Public evaluation method for a single person pose.         Enforces referee ver, Evaluate heuristics for FIBA/NBA hand signals using 3D coordinates.         Not, RefereeSignalsAgent, create_pose_landmarks(), When a basketball player (e.g. shooting or calling for ball with arm up) makes a, When a verified referee (grey shirt, long pants) raises an arm,         the gest (+4 more)

### Community 40 - "ScoresheetAgent"
Cohesion: 0.12
Nodes (15): video_clipper.py ================ Stat-Linked Video Clip Generator & Registry., Returns all clips associated with a specific jersey number., Returns all clips matching an event type (e.g. 'SHOT_MAKE', 'TRAVELING')., Exports JSON clip manifest., Extracts individual MP4 video clips from the source game video., Represents a discrete stat-linked video clip., Maintains the catalog of stat-linked video clips across a basketball game., Converts a detected event (shot, turnover, steal, assist, block) into a stat-lin (+7 more)

### Community 41 - "TestHoopDetector"
Cohesion: 0.14
Nodes (23): _build_segments(), _empty_team_counters(), _flush_canonical_player_names(), _is_foreground_spectator(), merge_worker_results(), ndarray, run_game_evaluation.py ====================== Runs the HoopStats video analytics, Filters oversized partial spectator detections along bottom balcony railings. (+15 more)

### Community 42 - "bbox_to_ball"
Cohesion: 0.15
Nodes (13): PipelineOptimizer, Any, optimizer.py ============ Automated Ground-Truth Hyperparameter Tuning and AI Pi, Executes parameter space exploration to find optimal threshold configuration., Persists best configuration to JSON., Generates a comprehensive Markdown optimization audit report., Automated Parameter Optimizer for Basketball Computer Vision Analytics.     Runs, Loads all ground truth JSON files from the ground_truth directory. (+5 more)

### Community 43 - "TestDataExporter"
Cohesion: 0.10
Nodes (11): ndarray, Draw all court lines., Draw the ball as a filled circle with a soft glow., Draw fading trail behind the ball., Draw a player capsule as a rounded rectangle (tube)., Draw the rim as a circle outline with glow., Draw a heads-up display bar at the top., Render one complete frame with all primitives.          team_assignments: {pla (+3 more)

### Community 45 - "ball_near_player"
Cohesion: 0.18
Nodes (9): create_person_frame(), DBB / FIBA referee wearing grey jersey and long black pants is classified as ref, Traditional striped referee shirt + long black pants is classified as referee., Player with red jersey and shorts with exposed skin is NOT a referee., Player with blue jersey and shorts is NOT a referee., A person wearing a grey shirt but basketball shorts (exposed skin) is rejected., A player wearing long black compression tights but a colored team jersey is reje, Creates a synthetic 720x1280 frame containing a person with specific clothing: (+1 more)

### Community 46 - "TestCamera3DCalibration"
Cohesion: 0.19
Nodes (14): _download_ranged(), _download_sequential(), download_swisstransfer_video(), Path, SwissTransfer Link Resolver & Resumable Cache Downloader =======================, Resolves and caches a SwissTransfer video locally (multi-stream ranged download, Selects the largest video file in a transfer, falling back to files[0]., Extracts the direct presigned download/streaming URL from a SwissTransfer link. (+6 more)

### Community 51 - "primitives.py"
Cohesion: 0.23
Nodes (6): ball_near_player(), bbox_to_player(), Convert a YOLO bounding box [x1, y1, x2, y2] to a PlayerCapsule.      Head = t, True if the ball center is within `threshold` pixels of the player center., TestBallNearPlayer, TestBboxToPlayer

### Community 52 - "BenchmarkEvaluator"
Cohesion: 0.18
Nodes (13): BenchmarkEvaluator, get_ground_truth_for_match(), has_ground_truth(), benchmark_evaluator.py ====================== Ground Truth Benchmarking and Au, Returns True if an official DBB ground-truth scoresheet is registered for match_, Returns the official DBB ground truth for match_id, or None when none is registe, Compares detected match metrics against official Ground Truth., Computes metric deltas and accuracy percentages between detected and ground trut (+5 more)

### Community 53 - "CoachReportGenerator"
Cohesion: 0.19
Nodes (8): CoachReportGenerator, coach_report.py =============== Automated AI Coach Game Summary & Four Factors, Writes a formatted GitHub-style markdown coach report., Generates comprehensive coach reports and Four Factors analytics., Computes all advanced coach metrics and returns a structured report dictionary., test_coach_report.py ==================== Unit tests for AI Coach Report and F, test_coach_report_export_markdown(), test_coach_report_four_factors_calculation()

### Community 54 - "API Reference"
Cohesion: 0.17
Nodes (12): API Reference, `GET /health`, `GET /review/events`, Health, Manual Mode, `POST /manual/start`, `POST /manual/update-player`, `POST /manual/upload-video` (+4 more)

### Community 55 - "metrics.py"
Cohesion: 0.23
Nodes (9): Exports advanced basketball analytics including shooting splits, efficiency,, calculate_shooting_splits(), calculate_team_ratings(), get_game_analytics_payload(), Computes advanced pace and efficiency ratings:     Offensive Rating (ORtg), Def, Computes real-time advanced basketball analytics from active GameState., Computes professional basketball shooting splits and efficiency:     FG%, 2P%,, get_game_analytics() (+1 more)

### Community 56 - "Hoop Stats Pro Agent Guide"
Cohesion: 0.18
Nodes (11): Agenten-Vertrag, API-Gruppen, Architekturueberblick, Bekannte Risiken, Entwicklungsregeln fuer Agenten, Event-Konventionen, Hoop Stats Pro Agent Guide, Modell-Konfiguration (+3 more)

### Community 57 - "Roadmap"
Cohesion: 0.20
Nodes (6): Done, Implementierungsprinzip, Next, Planned, Research, Roadmap

### Community 58 - "Manuelle Einrichtung"
Cohesion: 0.25
Nodes (8): 1. Backend (Python API), 2. Frontend (React), 🚀 Installation & Schnellstart, LocateAnything Grounding, Manuelle Einrichtung, Modell-Auswahl, Schnellstart (Windows), Voraussetzungen

### Community 59 - "_TemplateBackedTracker"
Cohesion: 0.38
Nodes (3): _create_opencv_tracker(), Return the best available OpenCV tracker, or None if none are installed., _TemplateBackedTracker

### Community 60 - "🌟 Highlights & Features"
Cohesion: 0.33
Nodes (6): 1. 🏟️ Live-Kampfgericht (Echtzeit KI-Board), 2. 🛑 AI Referee Pro (Erweiterte Regelüberwachung) `[NEU]`, 3. 🏀 Live Shot Map (Interaktive Wurfkarte) `[NEU]`, 4. 🧍‍♂️ Biometrics AI (Duales 3D-Körper-HUD), 5. 🧪 Browser-KI Benchmark (Client-Side AI), 🌟 Highlights & Features

### Community 61 - "🏀 Hoop Stats Pro"
Cohesion: 0.33
Nodes (6): Dokumentation fuer Entwickler und Agenten, 🏀 Hoop Stats Pro, 📄 Lizenz, Realistischer Projektstatus, 🏗️ Systemarchitektur, 🔍 Tests & Verifikation

### Community 62 - "🏀 AI Coach Game Report: SB Uffenheim"
Cohesion: 0.33
Nodes (5): 1. Executive Summary & Pace, 2. Dean Oliver's Four Factors of Basketball, 3. Detaillierte Turnover-Diagnose (FIBA Rules), 4. Taktische Coach-Takeaways, 🏀 AI Coach Game Report: SB Uffenheim

### Community 63 - "Offline Analyse"
Cohesion: 0.40
Nodes (5): `GET /analyze/progress/{job_id}`, Offline Analyse, `POST /analyze/export3d`, `POST /analyze/file`, `POST /analyze/visualize`

### Community 64 - "Live Game"
Cohesion: 0.40
Nodes (5): `GET /game/highlights`, `GET /game/state`, Live Game, `POST /game/start`, `POST /game/stop`

### Community 65 - "Grounding"
Cohesion: 0.40
Nodes (5): `GET /grounding/status`, Grounding, `POST /grounding/annotation/{annotation_file}/boxes/{box_id}/review`, `POST /grounding/export-yolo/{annotation_file}`, `POST /grounding/image`

### Community 66 - ".calibrate"
Cohesion: 0.40
Nodes (3): Convenience: calibrate from 4 visible court floor corners.         Order: top-l, Solve camera pose from ≥4 known 2D↔3D correspondences.          pixel_points:, RuntimeError

### Community 67 - "🔄 Hoop-Stats Pipeline Optimization Report"
Cohesion: 0.40
Nodes (4): 📊 Benchmark-Zusammenfassung, 📂 Geprüfte Ground-Truth Spiele (2), 🔄 Hoop-Stats Pipeline Optimization Report, ⚙️ Optimierte Parameter (`config/pipeline_params.json`)

### Community 68 - "Calibration & Quality"
Cohesion: 0.50
Nodes (4): Calibration & Quality, `GET /calibration`, `GET /quality`, `POST /calibration`

### Community 69 - "React + Vite"
Cohesion: 0.50
Nodes (3): Expanding the ESLint configuration, React Compiler, React + Vite

### Community 73 - "ground_image"
Cohesion: 0.25
Nodes (8): Request, extract_frame(), _get_grounder(), get_highlights(), ground_image(), _image_size(), Scan GAME_STATE.events for SHOT_MAKE or VIOLATION_ALERT events,     slice the s, _resolve_video_source()

### Community 74 - "grounding_status"
Cohesion: 0.33
Nodes (7): resolve_model_variant(), grounding_status(), get_grounding_status(), health(), quality(), _quality_summary(), test_grounding_status_defaults_to_disabled()

### Community 75 - "ManualDashboard.jsx"
Cohesion: 0.20
Nodes (5): Scoresheet Agent — Kampfbericht (Anschreiber). Records all baskets, fouls, subs, Generate the Kampfbericht JSON on stop., Tracks player entries and exits with missing-frame hysteresis against flicker., ScoresheetAgent, test_scoresheet_substitution_flicker_tolerance()

### Community 76 - ".test_camera_position_reasonable"
Cohesion: 0.21
Nodes (6): AudioReader, ndarray, Extract audio from a video file using ffmpeg subprocess., Record from system microphone using sounddevice., Returns the latest audio chunk or None., Extracts audio from a video file using ffmpeg or records from a microphone.

### Community 77 - "TestFibaFloorContact"
Cohesion: 0.18
Nodes (6): Tests two-feet ground contact rules:         - 3-second rule: 1 foot in paint =, FIBA 6.75m line: floor contact determines 2PM vs 3PM., FIBA Art. 2.4.3: Restricted area (paint) dimensions and floor contact., FIBA Art. 23: Boundary lines belong to out-of-bounds., FIBA Art. 30: Centerline (x=14.0) belongs to the backcourt., TestFibaFloorContact

### Community 78 - "base_agent.py"
Cohesion: 0.22
Nodes (5): ABC, Abstract base class for all Kampfgericht agents. Each agent runs in its own thr, Game Clock Agent — Spielzeiterfassung. Manages the game clock (4×10min quarters, 24-Sekunden Shot Clock Agent. Tracks ball possession and manages the 24-second, Whistle Detector — Schiedsrichter-Pfiff-Erkennung.  Detects referee whistles i

## Knowledge Gaps
- **104 isolated node(s):** `name`, `private`, `version`, `type`, `dev` (+99 more)
  These have ≤1 connection - possible missing edges or undocumented components.
- **4 thin communities (<3 nodes) omitted from report** — run `graphify query` to explore isolated nodes.

## Suggested Questions
_Questions this graph is uniquely positioned to answer:_

- **Why does `Point2D` connect `Point2D` to `PrimitiveRenderer`, `ShotTracker`, `RimDetector`, `PlayerCapsule`, `Sphere3D`, `primitives.py`, `Ball`, `BasketballAnalyzer`, `_segment_worker`, `primitive_renderer.py`, `conftest.py`, `RefereeAgent`, `Point3D`, `PoseAnalysisAgent`, `Backboard`, `TestHoopDetector`, `TestDataExporter`, `primitives.py`, `metrics.py`, `ManualDashboard.jsx`, `TestFibaFloorContact`?**
  _High betweenness centrality (0.102) - this node is a cross-community bridge._
- **Why does `PrimitiveRenderer` connect `PrimitiveRenderer` to `.render_frame_3d`, `ShotTracker`, `RimDetector`, `server.py`, `TestDataExporter`, `PlayerCapsule`, `Point2D`, `HoopDetector`, `Path`, `Sphere3D`, `ManualPlayer`, `conftest.py`, `RefereeAgent`, `PoseAnalysisAgent`?**
  _High betweenness centrality (0.060) - this node is a cross-community bridge._
- **Why does `ShotTracker` connect `ShotTracker` to `PrimitiveRenderer`, `TestHoopDetector`, `ManualDashboard.jsx`, `TestDataExporter`, `Point2D`, `HoopDetector`, `Ball`, `BasketballAnalyzer`, `_segment_worker`, `conftest.py`, `RefereeAgent`, `Point3D`?**
  _High betweenness centrality (0.060) - this node is a cross-community bridge._
- **Are the 43 inferred relationships involving `Point2D` (e.g. with `BasketballAnalyzer` and `Camera3D`) actually correct?**
  _`Point2D` has 43 INFERRED edges - model-reasoned connections that need verification._
- **Are the 35 inferred relationships involving `Ball` (e.g. with `Camera3D` and `HoopDetector`) actually correct?**
  _`Ball` has 35 INFERRED edges - model-reasoned connections that need verification._
- **Are the 38 inferred relationships involving `PlayerCapsule` (e.g. with `Camera3D` and `HoopDetector`) actually correct?**
  _`PlayerCapsule` has 38 INFERRED edges - model-reasoned connections that need verification._
- **Are the 35 inferred relationships involving `Rim` (e.g. with `Camera3D` and `HoopDetector`) actually correct?**
  _`Rim` has 35 INFERRED edges - model-reasoned connections that need verification._