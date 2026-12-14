"""
FeatherIQ Computer Vision Pipeline
Processes a stationary rear-court badminton video (30/60/120+ fps):
  1. Reads FPS and sets shuttle speed confidence tier.
  2. Builds court-plane homography from 4 user-selected corners (13.4m x 6.1m).
  3. Tracks players and footwork using YOLO-Pose + ByteTrack.
  4. Tracks shuttlecock trajectory, detects hit events, estimates drag-adjusted speed,
     classifies shot types, and grades shot quality.
  5. Renders HUD overlays (rings, speed card, shot counter, distance, 2D court minimap).
"""

from __future__ import annotations

import math
import subprocess
from dataclasses import dataclass, asdict
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import cv2
import numpy as np
from ultralytics import YOLO

COURT_WIDTH_M = 6.1
COURT_LENGTH_M = 13.4
PLAYER_COLORS = {
    "P1": (80, 230, 140),   # Yellow-green
    "P2": (235, 200, 60),   # Cyan
    "P3": (220, 130, 120),  # Purple-blue
    "P4": (190, 110, 240),  # Pink
}


@dataclass
class ShotEvent:
    shot_number: int
    player_label: str
    shot_type: str
    speed_kmh: float
    speed_mph: float
    quality_score: float
    landing_x_m: float
    landing_y_m: float
    timestamp_sec: float
    is_unforced_error: bool = False
    notes: str = ""


def classify_fps_confidence(fps: float) -> str:
    """Return speed confidence tier based on source video frame rate."""
    if fps >= 100.0:
        return "high"
    if fps >= 50.0:
        return "medium"
    return "estimated"


def build_homography(
    norm_corners: List[List[float]], frame_w: int, frame_h: int
) -> np.ndarray:
    """Map normalized [TL, TR, BR, BL] image corners to court meters (6.1m x 13.4m)."""
    src = np.array(
        [[pt[0] * frame_w, pt[1] * frame_h] for pt in norm_corners],
        dtype=np.float32,
    )
    dst = np.array(
        [
            [0.0, 0.0],
            [COURT_WIDTH_M, 0.0],
            [COURT_WIDTH_M, COURT_LENGTH_M],
            [0.0, COURT_LENGTH_M],
        ],
        dtype=np.float32,
    )
    matrix, _ = cv2.findHomography(src, dst)
    return matrix


def project_to_court(H: np.ndarray, px: float, py: float) -> Tuple[float, float]:
    """Project pixel coordinate (px, py) onto court plane in meters."""
    pt = np.array([[[px, py]]], dtype=np.float32)
    mapped = cv2.perspectiveTransform(pt, H)[0][0]
    return float(mapped[0]), float(mapped[1])


class ShuttleTracker:
    """
    Shuttlecock tracker.
    Uses lightweight motion + bright-object contour detection as an out-of-the-box
    baseline, with a clean hook to swap in TrackNetV2/V3 weights when available.
    """

    def __init__(self) -> None:
        self.bg_sub = cv2.createBackgroundSubtractorMOG2(
            history=60, varThreshold=28, detectShadows=False
        )

    def detect(self, frame: np.ndarray) -> Optional[Tuple[float, float]]:
        mask = self.bg_sub.apply(frame)
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        bright = cv2.inRange(gray, 190, 255)
        combined = cv2.bitwise_and(mask, bright)
        combined = cv2.morphologyEx(
            combined, cv2.MORPH_OPEN, np.ones((3, 3), np.uint8)
        )
        contours, _ = cv2.findContours(
            combined, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE
        )
        best = None
        best_score = 0.0
        for c in contours:
            area = cv2.contourArea(c)
            if 4.0 <= area <= 180.0:
                x, y, w, h = cv2.boundingRect(c)
                aspect = max(w, h) / max(1, min(w, h))
                if aspect <= 3.5:
                    score = area
                    if score > best_score:
                        best_score = score
                        best = (x + w / 2.0, y + h / 2.0)
        return best


def classify_and_score_shot(
    dy_court: float, speed_kmh: float, landing_x: float, landing_y: float
) -> Tuple[str, float, bool]:
    """Classify shot type and compute a 0..10 execution/tactical quality score."""
    if speed_kmh >= 140.0 and abs(dy_court) > 3.5:
        shot_type = "Smash"
    elif speed_kmh >= 95.0 and abs(dy_court) <= 4.5:
        shot_type = "Drive"
    elif abs(dy_court) >= 6.5:
        shot_type = "Clear"
    elif 4.5 <= landing_y <= 8.9:
        shot_type = "Net" if speed_kmh < 55.0 else "Drop"
    else:
        shot_type = "Drop"

    in_bounds = (0.0 <= landing_x <= COURT_WIDTH_M) and (0.0 <= landing_y <= COURT_LENGTH_M)
    if not in_bounds:
        return shot_type, 2.5, True

    # Reward deep clears/smashes and tight net/drop placement
    depth_bonus = 0.0
    if shot_type == "Clear" and (landing_y < 2.0 or landing_y > COURT_LENGTH_M - 2.0):
        depth_bonus = 2.0
    elif shot_type in ("Drop", "Net") and 4.7 <= landing_y <= 8.7:
        depth_bonus = 1.8
    elif shot_type == "Smash":
        depth_bonus = min(2.5, speed_kmh / 90.0)

    score = min(10.0, round(6.2 + depth_bonus, 1))
    return shot_type, score, False


def draw_hud(
    frame: np.ndarray,
    player_positions_px: Dict[str, Tuple[int, int]],
    player_positions_m: Dict[str, Tuple[float, float]],
    distances_ft: Dict[str, float],
    active_shot: Optional[ShotEvent],
    shot_count: int,
    speed_confidence: str,
) -> np.ndarray:
    """Render FeatherIQ HUD overlays onto the video frame."""
    h, w = frame.shape[:2]

    # Player floor rings & labels
    for label, (px, py) in player_positions_px.items():
        color = PLAYER_COLORS.get(label, (255, 255, 255))
        cv2.ellipse(frame, (px, py), (28, 12), 0, 0, 360, color, 2)
        cv2.putText(
            frame, label, (px - 14, py - 18),
            cv2.FONT_HERSHEY_SIMPLEX, 0.55, color, 2, cv2.LINE_AA
        )

    # Top-left: Shuttle Speed card
    cv2.rectangle(frame, (20, 20), (275, 118), (15, 23, 42), -1)
    cv2.rectangle(frame, (20, 20), (275, 118), (51, 65, 85), 1)
    cv2.putText(
        frame, f"SHUTTLE SPEED ({speed_confidence.upper()})",
        (32, 44), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (148, 163, 184), 1, cv2.LINE_AA
    )
    speed_str = f"~{int(active_shot.speed_mph)} MPH" if active_shot else "-- MPH"
    cv2.putText(
        frame, speed_str, (32, 84),
        cv2.FONT_HERSHEY_SIMPLEX, 1.0, (248, 250, 252), 2, cv2.LINE_AA
    )
    if active_shot:
        cv2.putText(
            frame,
            f"{active_shot.shot_type.upper()}  {active_shot.player_label} · SHOT {active_shot.shot_number}",
            (32, 108), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (56, 189, 248), 1, cv2.LINE_AA
        )

    # Top-right: Shot Count card
    cv2.rectangle(frame, (w - 205, 20), (w - 20, 95), (15, 23, 42), -1)
    cv2.rectangle(frame, (w - 205, 20), (w - 20, 95), (51, 65, 85), 1)
    cv2.putText(
        frame, "SHOT COUNT", (w - 190, 44),
        cv2.FONT_HERSHEY_SIMPLEX, 0.48, (148, 163, 184), 1, cv2.LINE_AA
    )
    cv2.putText(
        frame, f"{shot_count:02d}", (w - 190, 82),
        cv2.FONT_HERSHEY_SIMPLEX, 1.1, (248, 250, 252), 2, cv2.LINE_AA
    )

    # Bottom-left: Distance Covered
    cv2.rectangle(frame, (20, h - 135), (255, h - 20), (15, 23, 42), -1)
    cv2.putText(
        frame, "DISTANCE COVERED", (32, h - 110),
        cv2.FONT_HERSHEY_SIMPLEX, 0.45, (148, 163, 184), 1, cv2.LINE_AA
    )
    y_off = h - 85
    for label in sorted(distances_ft.keys()):
        color = PLAYER_COLORS.get(label, (255, 255, 255))
        cv2.putText(
            frame, f"{label}: ~{int(distances_ft[label])} ft",
            (32, y_off), cv2.FONT_HERSHEY_SIMPLEX, 0.5, color, 1, cv2.LINE_AA
        )
        y_off += 20

    # Bottom-right: 2D Court Minimap
    map_w, map_h = 100, 210
    mx0, my0 = w - map_w - 20, h - map_h - 20
    cv2.rectangle(frame, (mx0, my0), (mx0 + map_w, my0 + map_h), (15, 65, 110), -1)
    cv2.rectangle(frame, (mx0, my0), (mx0 + map_w, my0 + map_h), (248, 250, 252), 1)
    cv2.line(frame, (mx0, my0 + map_h // 2), (mx0 + map_w, my0 + map_h // 2), (226, 232, 240), 1)
    for label, (cx_m, cy_m) in player_positions_m.items():
        if 0 <= cx_m <= COURT_WIDTH_M and 0 <= cy_m <= COURT_LENGTH_M:
            dot_x = int(mx0 + (cx_m / COURT_WIDTH_M) * map_w)
            dot_y = int(my0 + (cy_m / COURT_LENGTH_M) * map_h)
            cv2.circle(frame, (dot_x, dot_y), 5, PLAYER_COLORS.get(label, (255, 255, 255)), -1)

    return frame


def analyze_video(
    input_path: Path,
    output_path: Path,
    court_corners: List[List[float]],
    match_format: str = "doubles",
    model_weights: str = "yolo11n-pose.pt",
) -> Dict:
    """Run the full Vision AI pipeline and return structured metrics + shots."""
    cap = cv2.VideoCapture(str(input_path))
    if not cap.isOpened():
        raise RuntimeError(f"Could not open video: {input_path}")

    fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    speed_confidence = classify_fps_confidence(fps)

    H = build_homography(court_corners, width, height)
    pose_model = YOLO(model_weights)
    shuttle_tracker = ShuttleTracker()

    raw_out = output_path.with_suffix(".raw.mp4")
    writer = cv2.VideoWriter(
        str(raw_out), cv2.VideoWriter_fourcc(*"mp4v"), fps, (width, height)
    )

    max_players = 2 if match_format == "singles" else 4
    track_to_label: Dict[int, str] = {}
    prev_pos_m: Dict[str, Tuple[float, float]] = {}
    distances_m: Dict[str, float] = {}

    shuttle_history: List[Tuple[int, float, float]] = []
    shots: List[ShotEvent] = []
    active_shot: Optional[ShotEvent] = None
    last_hit_frame = -999
    frame_idx = 0

    while True:
        ret, frame = cap.read()
        if not ret:
            break

        results = pose_model.track(
            frame, persist=True, tracker="bytetrack.yaml", verbose=False
        )
        player_px: Dict[str, Tuple[int, int]] = {}
        player_m: Dict[str, Tuple[float, float]] = {}

        if results and results[0].boxes is not None and results[0].boxes.id is not None:
            boxes = results[0].boxes.xyxy.cpu().numpy()
            ids = results[0].boxes.id.int().cpu().tolist()
            for box, tid in zip(boxes, ids):
                if tid not in track_to_label and len(track_to_label) < max_players:
                    track_to_label[tid] = f"P{len(track_to_label) + 1}"
                label = track_to_label.get(tid)
                if not label:
                    continue

                foot_x = float((box[0] + box[2]) / 2.0)
                foot_y = float(box[3])
                cx_m, cy_m = project_to_court(H, foot_x, foot_y)

                if -1.0 <= cx_m <= COURT_WIDTH_M + 1.0 and -1.0 <= cy_m <= COURT_LENGTH_M + 1.0:
                    player_px[label] = (int(foot_x), int(foot_y))
                    player_m[label] = (cx_m, cy_m)
                    if label in prev_pos_m:
                        step = math.hypot(cx_m - prev_pos_m[label][0], cy_m - prev_pos_m[label][1])
                        if step < 1.2:  # filter tracking jumps
                            distances_m[label] = distances_m.get(label, 0.0) + step
                    prev_pos_m[label] = (cx_m, cy_m)

        # Shuttle tracking & hit-event detection
        shuttle_pt = shuttle_tracker.detect(frame)
        if shuttle_pt is not None:
            sx_m, sy_m = project_to_court(H, shuttle_pt[0], shuttle_pt[1])
            shuttle_history.append((frame_idx, sx_m, sy_m))
            if len(shuttle_history) >= 4 and (frame_idx - last_hit_frame) > int(fps * 0.35):
                f0, x0, y0 = shuttle_history[-4]
                f1, x1, y1 = shuttle_history[-2]
                f2, x2, y2 = shuttle_history[-1]
                dy1, dy2 = y1 - y0, y2 - y1
                # Direction reversal or sharp acceleration signals a racket contact
                if (dy1 * dy2 < 0) or (math.hypot(x2 - x1, y2 - y1) > 0.65):
                    dt = max(1e-3, (f2 - f1) / fps)
                    dist_m = math.hypot(x2 - x1, y2 - y1)
                    # Apply mild aerodynamic drag correction factor (1.15x) for horizontal estimate
                    speed_mps = min(95.0, (dist_m / dt) * 1.15)
                    speed_kmh = round(speed_mps * 3.6, 1)
                    speed_mph = round(speed_kmh * 0.621371, 1)

                    hitter = "P1"
                    if player_m:
                        hitter = min(
                            player_m.keys(),
                            key=lambda lbl: math.hypot(
                                player_m[lbl][0] - x1, player_m[lbl][1] - y1
                            ),
                        )

                    shot_type, quality, is_err = classify_and_score_shot(
                        y2 - y1, speed_kmh, x2, y2
                    )
                    if len(shots) == 0:
                        shot_type = "Serve"

                    active_shot = ShotEvent(
                        shot_number=len(shots) + 1,
                        player_label=hitter,
                        shot_type=shot_type,
                        speed_kmh=speed_kmh,
                        speed_mph=speed_mph,
                        quality_score=quality,
                        landing_x_m=round(x2, 2),
                        landing_y_m=round(y2, 2),
                        timestamp_sec=round(frame_idx / fps, 2),
                        is_unforced_error=is_err,
                    )
                    shots.append(active_shot)
                    last_hit_frame = frame_idx

        distances_ft = {k: v * 3.28084 for k, v in distances_m.items()}
        annotated = draw_hud(
            frame, player_px, player_m, distances_ft,
            active_shot, len(shots), speed_confidence
        )
        writer.write(annotated)
        frame_idx += 1

    cap.release()
    writer.release()

    # Re-encode with FFmpeg for browser-compatible H.264 playback
    subprocess.run(
        [
            "ffmpeg", "-y", "-i", str(raw_out),
            "-c:v", "libx264", "-preset", "fast", "-crf", "23",
            "-pix_fmt", "yuv420p", "-movflags", "+faststart",
            str(output_path),
        ],
        check=True,
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
    )
    raw_out.unlink(missing_ok=True)

    summary = {
        "fps": round(fps, 2),
        "speed_confidence": speed_confidence,
        "total_shots": len(shots),
        "max_speed_kmh": max((s.speed_kmh for s in shots), default=0.0),
        "avg_quality_score": round(
            sum(s.quality_score for s in shots) / len(shots), 1
        ) if shots else 0.0,
        "distance_covered_ft": {k: round(v * 3.28084, 1) for k, v in distances_m.items()},
    }

    return {
        "summary": summary,
        "shots": [asdict(s) for s in shots],
    }
