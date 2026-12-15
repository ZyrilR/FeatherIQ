"""
FeatherIQ Computer Vision Pipeline (v2)
Processes a stationary rear-court badminton video (30/60/120+ fps):
  1. Reads FPS and sets shuttle speed confidence tier.
  2. Builds court-plane homography from 4 user-selected corners + calibration preset.
  3. Pass 1: Tracks shuttlecock (TrackNetV3 with court-masked motion fallback) and
     on-court players (YOLO11n-pose + ByteTrack with court-ROI spectator filtering).
  4. Cleans trajectory, detects hit events (rejecting gravity apexes), computes
     aerodynamic drag-adjusted shuttle speed, and classifies/grades shots.
  5. Pass 2: Renders HUD overlays (wireframe, shuttle trail, rings, cards, minimap)
     and re-encodes to browser-compatible H.264 MP4.
"""

from __future__ import annotations

import argparse
import json
import math
import subprocess
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import cv2
import numpy as np
from ultralytics import YOLO

from tracknet import (
    MotionShuttleTracker,
    TrackNetV3ShuttleTracker,
    ensure_tracknet_weights,
)

COURT_WIDTH_M = 6.1
COURT_LENGTH_M = 13.4
SINGLES_INSET_M = 0.46
NET_Y_M = 6.7
FAR_SHORT_SERVICE_Y_M = 4.72
NEAR_SHORT_SERVICE_Y_M = 8.68
FAR_DOUBLES_LONG_SERVICE_Y_M = 0.76
NEAR_DOUBLES_LONG_SERVICE_Y_M = 12.64

CALIBRATION_PRESETS: Dict[str, List[List[float]]] = {
    "full_doubles": [
        [0.0, 0.0],
        [COURT_WIDTH_M, 0.0],
        [COURT_WIDTH_M, COURT_LENGTH_M],
        [0.0, COURT_LENGTH_M],
    ],
    "full_singles": [
        [SINGLES_INSET_M, 0.0],
        [COURT_WIDTH_M - SINGLES_INSET_M, 0.0],
        [COURT_WIDTH_M - SINGLES_INSET_M, COURT_LENGTH_M],
        [SINGLES_INSET_M, COURT_LENGTH_M],
    ],
    "cropped_near_doubles": [
        [0.0, 0.0],
        [COURT_WIDTH_M, 0.0],
        [COURT_WIDTH_M, NEAR_SHORT_SERVICE_Y_M],
        [0.0, NEAR_SHORT_SERVICE_Y_M],
    ],
    "inner_service_box": [
        [SINGLES_INSET_M, 0.0],
        [COURT_WIDTH_M - SINGLES_INSET_M, 0.0],
        [COURT_WIDTH_M - SINGLES_INSET_M, NEAR_SHORT_SERVICE_Y_M],
        [SINGLES_INSET_M, NEAR_SHORT_SERVICE_Y_M],
    ],
}

COURT_WIREFRAME_SEGMENTS: List[Tuple[float, float, float, float, bool]] = [
    (0.0, 0.0, COURT_WIDTH_M, 0.0, False),
    (COURT_WIDTH_M, 0.0, COURT_WIDTH_M, COURT_LENGTH_M, False),
    (COURT_WIDTH_M, COURT_LENGTH_M, 0.0, COURT_LENGTH_M, False),
    (0.0, COURT_LENGTH_M, 0.0, 0.0, False),
    (SINGLES_INSET_M, 0.0, SINGLES_INSET_M, COURT_LENGTH_M, False),
    (COURT_WIDTH_M - SINGLES_INSET_M, 0.0, COURT_WIDTH_M - SINGLES_INSET_M, COURT_LENGTH_M, False),
    (0.0, FAR_DOUBLES_LONG_SERVICE_Y_M, COURT_WIDTH_M, FAR_DOUBLES_LONG_SERVICE_Y_M, False),
    (0.0, NEAR_DOUBLES_LONG_SERVICE_Y_M, COURT_WIDTH_M, NEAR_DOUBLES_LONG_SERVICE_Y_M, False),
    (0.0, FAR_SHORT_SERVICE_Y_M, COURT_WIDTH_M, FAR_SHORT_SERVICE_Y_M, False),
    (0.0, NEAR_SHORT_SERVICE_Y_M, COURT_WIDTH_M, NEAR_SHORT_SERVICE_Y_M, False),
    (COURT_WIDTH_M / 2.0, 0.0, COURT_WIDTH_M / 2.0, FAR_SHORT_SERVICE_Y_M, False),
    (COURT_WIDTH_M / 2.0, NEAR_SHORT_SERVICE_Y_M, COURT_WIDTH_M / 2.0, COURT_LENGTH_M, False),
    (0.0, NET_Y_M, COURT_WIDTH_M, NET_Y_M, True),
]

PLAYER_COLORS = {
    "P1": (80, 230, 140),   # Yellow-green
    "P2": (235, 200, 60),   # Cyan
    "P3": (220, 130, 120),  # Purple-blue
    "P4": (190, 110, 240),  # Pink
}

COCO_LEFT_WRIST = 9
COCO_RIGHT_WRIST = 10
COCO_LEFT_ANKLE = 15
COCO_RIGHT_ANKLE = 16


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
    hit_frame: int = 0


def classify_fps_confidence(fps: float) -> str:
    """Return speed confidence tier based on source video frame rate."""
    if fps >= 100.0:
        return "high"
    if fps >= 50.0:
        return "medium"
    return "estimated"


def build_homography(
    norm_corners: List[List[float]],
    frame_w: int,
    frame_h: int,
    calibration_preset: str = "full_doubles",
) -> np.ndarray:
    """Map normalized [TL, TR, BR, BL] image points to BWF court meters."""
    dst_coords = CALIBRATION_PRESETS.get(
        calibration_preset, CALIBRATION_PRESETS["full_doubles"]
    )
    src = np.array(
        [[pt[0] * frame_w, pt[1] * frame_h] for pt in norm_corners],
        dtype=np.float32,
    )
    dst = np.array(dst_coords, dtype=np.float32)
    matrix, _ = cv2.findHomography(src, dst)
    if matrix is None:
        raise RuntimeError("Could not compute valid homography from court corners.")
    return matrix


def project_to_court(H: np.ndarray, px: float, py: float) -> Tuple[float, float]:
    """Project pixel coordinate (px, py) onto court plane in meters."""
    pt = np.array([[[px, py]]], dtype=np.float32)
    mapped = cv2.perspectiveTransform(pt, H)[0][0]
    return float(mapped[0]), float(mapped[1])


def project_to_image(H_inv: np.ndarray, mx: float, my: float) -> Optional[Tuple[float, float]]:
    """Project court meter coordinate (mx, my) back to image pixels."""
    denom = float(H_inv[2, 0] * mx + H_inv[2, 1] * my + H_inv[2, 2])
    if abs(denom) < 1e-6:
        return None
    px = float((H_inv[0, 0] * mx + H_inv[0, 1] * my + H_inv[0, 2]) / denom)
    py = float((H_inv[1, 0] * mx + H_inv[1, 1] * my + H_inv[1, 2]) / denom)
    if not (math.isfinite(px) and math.isfinite(py)):
        return None
    return px, py


def build_court_airspace_bbox(
    H_inv: np.ndarray, frame_w: int, frame_h: int
) -> Tuple[int, int, int, int]:
    """Build pixel ROI covering the court and upper flight airspace (masks sideline spectators)."""
    court_corners_m = [
        (0.0, 0.0),
        (COURT_WIDTH_M, 0.0),
        (COURT_WIDTH_M, COURT_LENGTH_M),
        (0.0, COURT_LENGTH_M),
    ]
    xs: List[float] = []
    ys: List[float] = []
    for mx, my in court_corners_m:
        pt = project_to_image(H_inv, mx, my)
        if pt is not None:
            xs.append(pt[0])
            ys.append(pt[1])

    if len(xs) < 2:
        return (0, 0, frame_w, frame_h)

    min_x, max_x = min(xs), max(xs)
    max_y = max(ys)
    court_px_w = max(1.0, max_x - min_x)
    x_margin = court_px_w * 0.25
    y_bottom_margin = max(frame_h * 0.12, court_px_w * 0.12)

    x0 = max(0, int(math.floor(min_x - x_margin)))
    x1 = min(frame_w, int(math.ceil(max_x + x_margin)))
    y0 = 0  # Allow full vertical headroom for high clears and lobs
    y1 = min(frame_h, int(math.ceil(max_y + y_bottom_margin)))

    if x1 - x0 < 50 or y1 - y0 < 50:
        return (0, 0, frame_w, frame_h)
    return (x0, y0, x1, y1)


def _extract_player_geometry(
    box: np.ndarray,
    kpts_xy: Optional[np.ndarray],
    kpts_conf: Optional[np.ndarray],
) -> Tuple[float, float, List[Tuple[float, float]], Tuple[float, float, float, float]]:
    """Extract foot point, wrist/racket points, and expanded upper-body racket zone."""
    x1, y1, x2, y2 = float(box[0]), float(box[1]), float(box[2]), float(box[3])
    bw = max(1.0, x2 - x1)
    bh = max(1.0, y2 - y1)

    foot_x = (x1 + x2) / 2.0
    foot_y = y2
    racket_pts: List[Tuple[float, float]] = [((x1 + x2) / 2.0, y1 + 0.32 * bh)]

    if kpts_xy is not None and kpts_conf is not None and len(kpts_xy) > COCO_RIGHT_ANKLE:
        la_c = float(kpts_conf[COCO_LEFT_ANKLE])
        ra_c = float(kpts_conf[COCO_RIGHT_ANKLE])
        if la_c > 0.35 and ra_c > 0.35:
            foot_x = float((kpts_xy[COCO_LEFT_ANKLE][0] + kpts_xy[COCO_RIGHT_ANKLE][0]) / 2.0)
            foot_y = float((kpts_xy[COCO_LEFT_ANKLE][1] + kpts_xy[COCO_RIGHT_ANKLE][1]) / 2.0)
        elif la_c > 0.35:
            foot_x, foot_y = float(kpts_xy[COCO_LEFT_ANKLE][0]), float(kpts_xy[COCO_LEFT_ANKLE][1])
        elif ra_c > 0.35:
            foot_x, foot_y = float(kpts_xy[COCO_RIGHT_ANKLE][0]), float(kpts_xy[COCO_RIGHT_ANKLE][1])

        for wrist_idx in (COCO_LEFT_WRIST, COCO_RIGHT_WRIST):
            if float(kpts_conf[wrist_idx]) > 0.30:
                racket_pts.append(
                    (float(kpts_xy[wrist_idx][0]), float(kpts_xy[wrist_idx][1]))
                )

    racket_box = (x1 - 0.18 * bw, y1 - 0.25 * bh, x2 + 0.18 * bw, y1 + 0.65 * bh)
    return foot_x, foot_y, racket_pts, racket_box


def _preferred_slots_for_position(
    cx_m: float, cy_m: float, match_format: str
) -> List[str]:
    """Order P1..P4 slots deterministically by court half and left-to-right side."""
    is_near = cy_m >= NET_Y_M
    is_left = cx_m < (COURT_WIDTH_M / 2.0)
    if match_format == "singles":
        return ["P1", "P2"] if is_near else ["P2", "P1"]
    if is_near and is_left:
        return ["P1", "P2", "P3", "P4"]
    if is_near and not is_left:
        return ["P2", "P1", "P4", "P3"]
    if not is_near and is_left:
        return ["P3", "P4", "P1", "P2"]
    return ["P4", "P3", "P2", "P1"]


def _savgol_5_2(values: np.ndarray) -> np.ndarray:
    """Exact Savitzky-Golay filter (window=5, polyorder=2) in pure NumPy."""
    n = len(values)
    if n < 5:
        return values.copy()
    out = np.empty_like(values, dtype=np.float64)
    out[0] = (31.0 * values[0] + 9.0 * values[1] - 3.0 * values[2] - 5.0 * values[3] + 3.0 * values[4]) / 35.0
    out[1] = (9.0 * values[0] + 13.0 * values[1] + 12.0 * values[2] + 6.0 * values[3] - 5.0 * values[4]) / 35.0
    out[2:-2] = (
        -3.0 * values[:-4]
        + 12.0 * values[1:-3]
        + 17.0 * values[2:-2]
        + 12.0 * values[3:-1]
        - 3.0 * values[4:]
    ) / 35.0
    out[-2] = (-5.0 * values[-5] + 6.0 * values[-4] + 12.0 * values[-3] + 13.0 * values[-2] + 9.0 * values[-1]) / 35.0
    out[-1] = (3.0 * values[-5] - 5.0 * values[-4] - 3.0 * values[-3] + 9.0 * values[-2] + 31.0 * values[-1]) / 35.0
    return out


def clean_shuttle_trajectory(
    raw_pts: List[Optional[Tuple[float, float, float]]],
    fps: float,
    frame_w: int,
    frame_h: int,
) -> List[Optional[Tuple[float, float]]]:
    """Remove teleport outliers, interpolate short gaps, and SavGol-smooth flight curves."""
    n = len(raw_pts)
    if n == 0:
        return []

    diag = math.hypot(frame_w, frame_h)
    max_step_px = 0.18 * diag * (30.0 / max(fps, 15.0))
    pts: List[Optional[Tuple[float, float]]] = [
        (p[0], p[1]) if p is not None else None for p in raw_pts
    ]

    # Step 1: Remove isolated teleport outliers
    filtered: List[Optional[Tuple[float, float]]] = list(pts)
    last_valid_idx: Optional[int] = None
    for i in range(n):
        p = pts[i]
        if p is None:
            continue
        if last_valid_idx is not None:
            dt_f = max(1, i - last_valid_idx)
            prev_p = filtered[last_valid_idx]
            if prev_p is not None:
                dist = math.hypot(p[0] - prev_p[0], p[1] - prev_p[1])
                if dist > max_step_px * min(dt_f, 4):
                    # Check if next frame continues near p; if not, p is an outlier
                    supported = False
                    for j in range(i + 1, min(n, i + 3)):
                        if pts[j] is not None:
                            if math.hypot(pts[j][0] - p[0], pts[j][1] - p[1]) <= max_step_px * 1.5:
                                supported = True
                            break
                    if not supported:
                        filtered[i] = None
                        continue
        last_valid_idx = i

    # Step 2: Linearly interpolate short gaps up to ~0.15s
    max_gap = max(4, int(round(fps * 0.15)))
    valid_indices = [i for i, p in enumerate(filtered) if p is not None]
    for idx_pos in range(len(valid_indices) - 1):
        i0 = valid_indices[idx_pos]
        i1 = valid_indices[idx_pos + 1]
        gap = i1 - i0 - 1
        if 1 <= gap <= max_gap:
            p0 = filtered[i0]
            p1 = filtered[i1]
            assert p0 is not None and p1 is not None
            dist = math.hypot(p1[0] - p0[0], p1[1] - p0[1])
            if dist <= 0.25 * diag * (gap / float(max_gap) + 0.5):
                for k in range(1, gap + 1):
                    t = k / float(gap + 1)
                    filtered[i0 + k] = (
                        p0[0] + t * (p1[0] - p0[0]),
                        p0[1] + t * (p1[1] - p0[1]),
                    )

    # Step 3: Smooth contiguous segments using Savitzky-Golay filter
    smoothed: List[Optional[Tuple[float, float]]] = list(filtered)
    seg_start: Optional[int] = None
    for i in range(n + 1):
        is_valid = i < n and filtered[i] is not None
        if is_valid and seg_start is None:
            seg_start = i
        elif not is_valid and seg_start is not None:
            seg_len = i - seg_start
            if seg_len >= 5:
                xs = np.array([filtered[j][0] for j in range(seg_start, i)], dtype=np.float64)  # type: ignore[index]
                ys = np.array([filtered[j][1] for j in range(seg_start, i)], dtype=np.float64)  # type: ignore[index]
                xs_s = _savgol_5_2(xs)
                ys_s = _savgol_5_2(ys)
                for offset, j in enumerate(range(seg_start, i)):
                    smoothed[j] = (float(xs_s[offset]), float(ys_s[offset]))
            seg_start = None

    return smoothed


def _point_near_player_racket(
    px: float,
    py: float,
    frame_players: List[Dict[str, Dict]],
    frame_idx: int,
    frame_h: int,
) -> Tuple[bool, Optional[str]]:
    """Return (is_near_racket, closest_player_label) searching t-2..t+2."""
    best_label: Optional[str] = None
    best_dist = float("inf")
    in_racket_zone = False
    racket_thresh = 0.12 * frame_h

    for f in range(max(0, frame_idx - 2), min(len(frame_players), frame_idx + 3)):
        for label, pdata in frame_players[f].items():
            bx0, by0, bx1, by1 = pdata["racket_box_px"]
            if bx0 <= px <= bx1 and by0 <= py <= by1:
                in_racket_zone = True
            for rx, ry in pdata["racket_pts_px"]:
                d = math.hypot(px - rx, py - ry)
                if d < best_dist:
                    best_dist = d
                    best_label = label
            fx, fy = pdata["foot_px"]
            d_foot = math.hypot(px - fx, py - fy)
            if d_foot < best_dist:
                best_dist = d_foot
                best_label = label

    if best_dist <= racket_thresh:
        in_racket_zone = True
    return in_racket_zone, best_label


def detect_hit_events(
    cleaned_pts: List[Optional[Tuple[float, float]]],
    frame_players: List[Dict[str, Dict]],
    fps: float,
    frame_h: int,
) -> List[Tuple[int, str]]:
    """Detect racket contact frames and assign hitting player while rejecting gravity apexes."""
    n = len(cleaned_pts)
    if n < 5:
        return []

    k = max(2, int(round(fps / 15.0)))
    cooldown = max(4, int(round(fps * 0.28)))
    min_burst_px = 0.015 * frame_h

    hits: List[Tuple[int, str]] = []
    last_hit_f = -999

    for t in range(k, n - k):
        if t - last_hit_f <= cooldown:
            continue
        p0 = cleaned_pts[t - k]
        p1 = cleaned_pts[t]
        p2 = cleaned_pts[t + k]
        if p0 is None or p1 is None or p2 is None:
            continue

        vx1, vy1 = (p1[0] - p0[0]) / float(k), (p1[1] - p0[1]) / float(k)
        vx2, vy2 = (p2[0] - p1[0]) / float(k), (p2[1] - p1[1]) / float(k)
        s1 = math.hypot(vx1, vy1)
        s2 = math.hypot(vx2, vy2)
        if s1 < 1.5 and s2 < 1.5:
            continue

        dot = vx1 * vx2 + vy1 * vy2
        cos_theta = dot / max(s1 * s2, 1e-6)
        is_reversal = cos_theta < 0.35
        is_burst = s2 > max(s1 * 2.4, min_burst_px)

        if not (is_reversal or is_burst):
            continue

        near_racket, closest_player = _point_near_player_racket(
            p1[0], p1[1], frame_players, t, frame_h
        )

        # Reject passive gravity apexes (going up -> coming down without speed burst or player nearby)
        is_gravity_apex = (vy1 < 0.0) and (vy2 > 0.0) and (s2 <= s1 * 1.35)
        if is_gravity_apex and not near_racket:
            continue

        hitter = closest_player or "P1"
        hits.append((t, hitter))
        last_hit_f = t

    return hits


def _clamp_to_court(mx: float, my: float, margin: float = 1.5) -> Tuple[float, float]:
    return (
        max(-margin, min(COURT_WIDTH_M + margin, mx)),
        max(-margin, min(COURT_LENGTH_M + margin, my)),
    )


def build_shot_events(
    hits: List[Tuple[int, str]],
    cleaned_pts: List[Optional[Tuple[float, float]]],
    frame_players: List[Dict[str, Dict]],
    H: np.ndarray,
    fps: float,
    frame_h: int,
) -> List[ShotEvent]:
    """Convert hit events into drag-corrected speeds, classifications, and quality scores."""
    shots: List[ShotEvent] = []
    n = len(cleaned_pts)

    for idx, (t_i, hitter) in enumerate(hits):
        is_terminal = idx == len(hits) - 1
        if not is_terminal:
            t_end = hits[idx + 1][0]
            next_hitter: Optional[str] = hits[idx + 1][1]
        else:
            next_hitter = None
            max_tail = min(n - 1, t_i + int(round(fps * 2.5)))
            t_end = t_i
            for f in range(t_i + 1, max_tail + 1):
                if cleaned_pts[f] is not None:
                    t_end = f
                elif f - t_end > max(3, int(round(fps * 0.15))):
                    break
            t_end = max(t_i + 1, min(n - 1, t_end))

        # Start position in court meters
        if t_i < len(frame_players) and hitter in frame_players[t_i]:
            start_x, start_y = frame_players[t_i][hitter]["court_m"]
        elif cleaned_pts[t_i] is not None:
            start_x, start_y = _clamp_to_court(*project_to_court(H, *cleaned_pts[t_i]))  # type: ignore[misc]
        else:
            start_x, start_y = COURT_WIDTH_M / 2.0, COURT_LENGTH_M * 0.75

        # End/landing position in court meters
        if (
            next_hitter is not None
            and t_end < len(frame_players)
            and next_hitter in frame_players[t_end]
        ):
            end_x, end_y = frame_players[t_end][next_hitter]["court_m"]
        elif cleaned_pts[t_end] is not None:
            end_x, end_y = _clamp_to_court(*project_to_court(H, *cleaned_pts[t_end]))  # type: ignore[misc]
        else:
            end_x, end_y = COURT_WIDTH_M / 2.0, NET_Y_M

        d_court = math.hypot(end_x - start_x, end_y - start_y)
        dt = max(0.08, (t_end - t_i) / max(fps, 1.0))

        # Cohen et al. aerodynamic drag launch speed (L_d = 4.6 m)
        v0_mps = (4.6 / dt) * (math.exp(min(d_court, 12.5) / 4.6) - 1.0)
        speed_kmh = round(min(340.0, max(15.0, v0_mps * 3.6)), 1)
        speed_mph = round(speed_kmh * 0.621371, 1)

        # Normalized upward arc rise above chord in image space
        p_start = cleaned_pts[t_i]
        p_end = cleaned_pts[t_end]
        arc_rise_norm = 0.0
        if p_start is not None and p_end is not None and t_end > t_i:
            span = float(t_end - t_i)
            max_rise_px = 0.0
            for f in range(t_i, t_end + 1):
                pf = cleaned_pts[f]
                if pf is None:
                    continue
                y_chord = p_start[1] + ((f - t_i) / span) * (p_end[1] - p_start[1])
                rise_px = max(0.0, y_chord - pf[1])
                if rise_px > max_rise_px:
                    max_rise_px = rise_px
            arc_rise_norm = max_rise_px / max(1.0, float(frame_h))

        # Shot classification
        if idx == 0:
            shot_type = "Serve"
        elif speed_kmh >= 155.0 and arc_rise_norm < 0.08 and d_court >= 3.5:
            shot_type = "Smash"
        elif speed_kmh >= 105.0 and arc_rise_norm < 0.06 and d_court >= 3.0:
            shot_type = "Drive"
        elif d_court >= 7.0 and (arc_rise_norm >= 0.07 or dt >= 0.85):
            shot_type = "Clear"
        elif (
            d_court < 4.2
            and abs(start_y - NET_Y_M) <= 2.6
            and abs(end_y - NET_Y_M) <= 2.6
        ):
            shot_type = "Net"
        else:
            shot_type = "Drop"

        # Unforced error check ONLY on terminal rally-ending shot
        is_err = False
        if is_terminal:
            out_of_bounds = (
                end_x < -0.15
                or end_x > COURT_WIDTH_M + 0.15
                or end_y < -0.15
                or end_y > COURT_LENGTH_M + 0.15
            )
            failed_net = (start_y < NET_Y_M and end_y < NET_Y_M - 0.2) or (
                start_y > NET_Y_M and end_y > NET_Y_M + 0.2
            )
            is_err = out_of_bounds or failed_net

        if is_err:
            quality = 2.5
        else:
            bonus = 0.0
            if shot_type == "Clear" and (end_y < 2.0 or end_y > COURT_LENGTH_M - 2.0):
                bonus = 2.2
            elif shot_type in ("Drop", "Net") and FAR_SHORT_SERVICE_Y_M <= end_y <= NEAR_SHORT_SERVICE_Y_M:
                bonus = 2.0
            elif shot_type == "Smash":
                bonus = min(2.8, speed_kmh / 100.0)
            elif shot_type == "Drive":
                bonus = min(2.0, speed_kmh / 95.0)
            elif shot_type == "Serve":
                bonus = 1.6
            quality = min(10.0, round(6.2 + bonus, 1))

        shots.append(
            ShotEvent(
                shot_number=idx + 1,
                player_label=hitter,
                shot_type=shot_type,
                speed_kmh=speed_kmh,
                speed_mph=speed_mph,
                quality_score=quality,
                landing_x_m=round(end_x, 2),
                landing_y_m=round(end_y, 2),
                timestamp_sec=round(t_i / max(fps, 1.0), 2),
                is_unforced_error=is_err,
                hit_frame=t_i,
            )
        )

    return shots


def draw_court_wireframe(frame: np.ndarray, H_inv: np.ndarray) -> None:
    """Draw subtle projected BWF court lines onto the video frame."""
    overlay = frame.copy()
    for x1, y1, x2, y2, is_net in COURT_WIREFRAME_SEGMENTS:
        p1 = project_to_image(H_inv, x1, y1)
        p2 = project_to_image(H_inv, x2, y2)
        if p1 is None or p2 is None:
            continue
        color = (30, 175, 245) if is_net else (235, 190, 55)
        thickness = 2 if is_net else 1
        cv2.line(
            overlay,
            (int(round(p1[0])), int(round(p1[1]))),
            (int(round(p2[0])), int(round(p2[1]))),
            color,
            thickness,
            cv2.LINE_AA,
        )
    cv2.addWeighted(overlay, 0.35, frame, 0.65, 0, frame)


def draw_hud(
    frame: np.ndarray,
    H_inv: np.ndarray,
    player_positions_px: Dict[str, Tuple[int, int]],
    player_positions_m: Dict[str, Tuple[float, float]],
    distances_ft: Dict[str, float],
    shuttle_trail: List[Tuple[float, float]],
    is_hit_flash: bool,
    active_shot: Optional[ShotEvent],
    shot_count: int,
    speed_confidence: str,
) -> np.ndarray:
    """Render FeatherIQ HUD overlays onto the video frame."""
    h, w = frame.shape[:2]

    draw_court_wireframe(frame, H_inv)

    # Fading shuttlecock trail + current marker + hit flash
    if shuttle_trail:
        trail_len = len(shuttle_trail)
        for i in range(1, trail_len):
            alpha = i / float(trail_len)
            pt0 = (int(round(shuttle_trail[i - 1][0])), int(round(shuttle_trail[i - 1][1])))
            pt1 = (int(round(shuttle_trail[i][0])), int(round(shuttle_trail[i][1])))
            color = (int(60 * alpha), int(220 * alpha), int(255 * alpha))
            cv2.line(frame, pt0, pt1, color, max(1, int(round(3 * alpha))), cv2.LINE_AA)
        cur = (int(round(shuttle_trail[-1][0])), int(round(shuttle_trail[-1][1])))
        cv2.circle(frame, cur, 7, (56, 220, 255), 2, cv2.LINE_AA)
        if is_hit_flash:
            cv2.circle(frame, cur, 18, (0, 215, 255), 2, cv2.LINE_AA)

    # Player floor rings & labels
    for label, (px, py) in player_positions_px.items():
        color = PLAYER_COLORS.get(label, (255, 255, 255))
        cv2.ellipse(frame, (px, py), (28, 12), 0, 0, 360, color, 2)
        cv2.putText(
            frame, label, (px - 14, py - 18),
            cv2.FONT_HERSHEY_SIMPLEX, 0.55, color, 2, cv2.LINE_AA
        )

    # Top-left: Shuttle Speed card
    cv2.rectangle(frame, (20, 20), (295, 118), (15, 23, 42), -1)
    cv2.rectangle(frame, (20, 20), (295, 118), (51, 65, 85), 1)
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
            (32, 108), cv2.FONT_HERSHEY_SIMPLEX, 0.44, (56, 189, 248), 1, cv2.LINE_AA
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
        if -0.5 <= cx_m <= COURT_WIDTH_M + 0.5 and -0.5 <= cy_m <= COURT_LENGTH_M + 0.5:
            dot_x = int(mx0 + max(0.0, min(1.0, cx_m / COURT_WIDTH_M)) * map_w)
            dot_y = int(my0 + max(0.0, min(1.0, cy_m / COURT_LENGTH_M)) * map_h)
            cv2.circle(frame, (dot_x, dot_y), 5, PLAYER_COLORS.get(label, (255, 255, 255)), -1)

    if active_shot is not None:
        lx = active_shot.landing_x_m
        ly = active_shot.landing_y_m
        if -0.5 <= lx <= COURT_WIDTH_M + 0.5 and -0.5 <= ly <= COURT_LENGTH_M + 0.5:
            dot_x = int(mx0 + max(0.0, min(1.0, lx / COURT_WIDTH_M)) * map_w)
            dot_y = int(my0 + max(0.0, min(1.0, ly / COURT_LENGTH_M)) * map_h)
            cv2.circle(frame, (dot_x, dot_y), 4, (0, 220, 255), -1)

    return frame


def analyze_video(
    input_path: Path,
    output_path: Path,
    court_corners: List[List[float]],
    match_format: str = "doubles",
    calibration_preset: str = "full_doubles",
    model_weights: Optional[str] = None,
    use_tracknet: bool = True,
) -> Dict:
    """Run the full 2-pass Vision AI pipeline and return structured metrics + shots."""
    cap = cv2.VideoCapture(str(input_path))
    if not cap.isOpened():
        raise RuntimeError(f"Could not open video: {input_path}")

    fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    cap.release()

    speed_confidence = classify_fps_confidence(fps)
    H = build_homography(court_corners, width, height, calibration_preset=calibration_preset)
    H_inv = np.linalg.inv(H)
    airspace_bbox = build_court_airspace_bbox(H_inv, width, height)

    pose_weights = model_weights or str(Path(__file__).resolve().parent / "yolo11n-pose.pt")
    pose_model = YOLO(pose_weights)

    # Shuttle tracking (TrackNetV3 primary, court-masked motion fallback)
    shuttle_engine_name = "MotionFallback"
    shuttle_tracker: object
    if use_tracknet:
        weights_file = ensure_tracknet_weights()
        if weights_file is not None:
            shuttle_tracker = TrackNetV3ShuttleTracker(weights_file)
            shuttle_engine_name = "TrackNetV3"
        else:
            shuttle_tracker = MotionShuttleTracker()
    else:
        shuttle_tracker = MotionShuttleTracker()

    print(f"[FeatherIQ] Pass 1a: Running {shuttle_engine_name} shuttle tracker...")
    raw_shuttle = shuttle_tracker.track_video(input_path, airspace_bbox=airspace_bbox)  # type: ignore[attr-defined]

    # Pass 1b: Player pose tracking with court-ROI spectator filtering & deterministic P1..P4 slots
    print("[FeatherIQ] Pass 1b: Running YOLO11n-pose + ByteTrack with court-ROI filtering...")
    max_players = 2 if match_format == "singles" else 4
    track_to_label: Dict[int, str] = {}
    used_slots: set[str] = set()
    prev_pos_m: Dict[str, Tuple[float, float]] = {}
    distances_m: Dict[str, float] = {}

    frame_players: List[Dict[str, Dict]] = []
    frame_distances_ft: List[Dict[str, float]] = []

    cap = cv2.VideoCapture(str(input_path))
    while True:
        ret, frame = cap.read()
        if not ret:
            break

        results = pose_model.track(
            frame,
            persist=True,
            tracker="bytetrack.yaml",
            classes=[0],
            conf=0.30,
            verbose=False,
        )

        # Collect only on-court detections BEFORE assigning P1..P4
        on_court_candidates: List[Dict] = []
        if results and results[0].boxes is not None and results[0].boxes.id is not None:
            boxes = results[0].boxes.xyxy.cpu().numpy()
            ids = results[0].boxes.id.int().cpu().tolist()
            kpts_xy_all = (
                results[0].keypoints.xy.cpu().numpy()
                if results[0].keypoints is not None
                else None
            )
            kpts_conf_all = (
                results[0].keypoints.conf.cpu().numpy()
                if results[0].keypoints is not None and results[0].keypoints.conf is not None
                else None
            )

            for idx, (box, tid) in enumerate(zip(boxes, ids)):
                k_xy = kpts_xy_all[idx] if kpts_xy_all is not None else None
                k_cf = kpts_conf_all[idx] if kpts_conf_all is not None else None
                foot_x, foot_y, racket_pts, racket_box = _extract_player_geometry(
                    box, k_xy, k_cf
                )
                cx_m, cy_m = project_to_court(H, foot_x, foot_y)

                # Filter out sideline spectators outside the court boundary margin
                if not (
                    -1.1 <= cx_m <= COURT_WIDTH_M + 1.1
                    and -1.5 <= cy_m <= COURT_LENGTH_M + 1.5
                ):
                    continue

                on_court_candidates.append(
                    {
                        "tid": tid,
                        "foot_px": (int(round(foot_x)), int(round(foot_y))),
                        "court_m": (cx_m, cy_m),
                        "racket_pts_px": racket_pts,
                        "racket_box_px": racket_box,
                    }
                )

        # Sort candidates deterministically: near half first, left-to-right within each half
        on_court_candidates.sort(
            key=lambda c: (0 if c["court_m"][1] >= NET_Y_M else 1, c["court_m"][0])
        )

        active_labels_this_frame: set[str] = {
            track_to_label[c["tid"]]
            for c in on_court_candidates
            if c["tid"] in track_to_label
        }

        current_frame_players: Dict[str, Dict] = {}
        for cand in on_court_candidates:
            tid = cand["tid"]
            label = track_to_label.get(tid)
            if label is None:
                if len(used_slots) < max_players:
                    for preferred in _preferred_slots_for_position(
                        cand["court_m"][0], cand["court_m"][1], match_format
                    ):
                        if preferred not in used_slots:
                            label = preferred
                            used_slots.add(preferred)
                            track_to_label[tid] = label
                            break
                else:
                    # Re-associate ByteTrack ID switch to nearest missing slot within 2.8m
                    missing_slots = [
                        s for s in used_slots if s not in active_labels_this_frame
                    ]
                    best_slot: Optional[str] = None
                    best_dist = 2.8
                    cand_near = cand["court_m"][1] >= NET_Y_M
                    for slot in missing_slots:
                        if slot not in prev_pos_m:
                            continue
                        px_m, py_m = prev_pos_m[slot]
                        same_half = (py_m >= NET_Y_M) == cand_near
                        dist = math.hypot(cand["court_m"][0] - px_m, cand["court_m"][1] - py_m)
                        effective_dist = dist if same_half else dist + 1.5
                        if dist <= 2.8 and effective_dist < best_dist:
                            best_dist = effective_dist
                            best_slot = slot
                    if best_slot is not None:
                        label = best_slot
                        track_to_label[tid] = label

            if label is None:
                continue

            active_labels_this_frame.add(label)
            cx_m, cy_m = cand["court_m"]
            if label in prev_pos_m:
                step = math.hypot(cx_m - prev_pos_m[label][0], cy_m - prev_pos_m[label][1])
                if step < 1.2:
                    distances_m[label] = distances_m.get(label, 0.0) + step
            prev_pos_m[label] = (cx_m, cy_m)

            current_frame_players[label] = {
                "foot_px": cand["foot_px"],
                "court_m": cand["court_m"],
                "racket_pts_px": cand["racket_pts_px"],
                "racket_box_px": cand["racket_box_px"],
            }

        frame_players.append(current_frame_players)
        frame_distances_ft.append({k: v * 3.28084 for k, v in distances_m.items()})

    cap.release()
    total_frames = len(frame_players)

    # Align shuttle detection length with decoded frames
    if len(raw_shuttle) < total_frames:
        raw_shuttle.extend([None] * (total_frames - len(raw_shuttle)))
    elif len(raw_shuttle) > total_frames:
        raw_shuttle = raw_shuttle[:total_frames]

    raw_detected_count = sum(1 for p in raw_shuttle if p is not None)
    detection_rate = round(raw_detected_count / max(1, total_frames), 3)

    cleaned_shuttle = clean_shuttle_trajectory(raw_shuttle, fps, width, height)
    hits = detect_hit_events(cleaned_shuttle, frame_players, fps, height)
    shots = build_shot_events(hits, cleaned_shuttle, frame_players, H, fps, height)

    # Pass 2: Render HUD overlays and encode H.264 MP4
    print(f"[FeatherIQ] Pass 2: Rendering HUD ({len(shots)} shots detected)...")
    output_path.parent.mkdir(parents=True, exist_ok=True)
    raw_out = output_path.with_suffix(".raw.mp4")
    writer = cv2.VideoWriter(
        str(raw_out), cv2.VideoWriter_fourcc(*"mp4v"), fps, (width, height)
    )

    cap = cv2.VideoCapture(str(input_path))
    trail: List[Tuple[float, float]] = []
    shot_ptr = 0
    active_shot: Optional[ShotEvent] = None
    active_shot_count = 0

    frame_idx = 0
    while True:
        ret, frame = cap.read()
        if not ret:
            break

        while shot_ptr < len(shots) and shots[shot_ptr].hit_frame <= frame_idx:
            active_shot = shots[shot_ptr]
            active_shot_count = shot_ptr + 1
            shot_ptr += 1

        is_hit_flash = any(abs(frame_idx - s.hit_frame) <= 3 for s in shots)
        s_pt = cleaned_shuttle[frame_idx] if frame_idx < len(cleaned_shuttle) else None
        if s_pt is not None:
            trail.append(s_pt)
            if len(trail) > 12:
                trail.pop(0)
        elif trail:
            trail.pop(0)

        p_data = frame_players[frame_idx] if frame_idx < len(frame_players) else {}
        p_px = {lbl: d["foot_px"] for lbl, d in p_data.items()}
        p_m = {lbl: d["court_m"] for lbl, d in p_data.items()}
        d_ft = frame_distances_ft[frame_idx] if frame_idx < len(frame_distances_ft) else {}

        annotated = draw_hud(
            frame,
            H_inv,
            p_px,
            p_m,
            d_ft,
            trail,
            is_hit_flash,
            active_shot,
            active_shot_count,
            speed_confidence,
        )
        writer.write(annotated)
        frame_idx += 1

    cap.release()
    writer.release()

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
        "shuttle_tracker": shuttle_engine_name,
        "shuttle_detection_rate": detection_rate,
        "calibration_preset": calibration_preset,
        "total_frames": total_frames,
    }

    return {
        "summary": summary,
        "shots": [asdict(s) for s in shots],
    }


def _parse_corners_arg(raw: str) -> List[List[float]]:
    path = Path(raw)
    text = path.read_text(encoding="utf-8") if path.exists() else raw
    parsed = json.loads(text)
    if not isinstance(parsed, list) or len(parsed) != 4:
        raise ValueError("--corners must be a JSON array of 4 [x, y] pairs.")
    return parsed


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Run FeatherIQ Vision AI locally on a video.")
    parser.add_argument("--video", required=True, help="Path to input video file.")
    parser.add_argument(
        "--output",
        default="",
        help="Path to output annotated MP4 (defaults to <video>_annotated.mp4).",
    )
    parser.add_argument(
        "--corners",
        default="[[0.15,0.15],[0.85,0.15],[0.95,0.92],[0.05,0.92]]",
        help="4 normalized [x,y] corners as JSON string or path to JSON file.",
    )
    parser.add_argument(
        "--preset",
        default="full_doubles",
        choices=list(CALIBRATION_PRESETS.keys()),
        help="Court calibration preset.",
    )
    parser.add_argument(
        "--format",
        default="doubles",
        choices=["singles", "doubles"],
        help="Match format.",
    )
    parser.add_argument(
        "--no-tracknet",
        action="store_true",
        help="Disable TrackNetV3 and use court-masked MotionShuttleTracker.",
    )
    parser.add_argument(
        "--weights",
        default="",
        help="Optional path to YOLO11-pose weights.",
    )
    args = parser.parse_args()

    in_path = Path(args.video)
    out_path = (
        Path(args.output)
        if args.output
        else in_path.with_name(f"{in_path.stem}_annotated.mp4")
    )
    corners = _parse_corners_arg(args.corners)

    result = analyze_video(
        input_path=in_path,
        output_path=out_path,
        court_corners=corners,
        match_format=args.format,
        calibration_preset=args.preset,
        model_weights=args.weights or None,
        use_tracknet=not args.no_tracknet,
    )

    print("\n=== FeatherIQ Analysis Summary ===")
    print(json.dumps(result["summary"], indent=2))
    print(f"\nOutput video: {out_path}")
    if result["shots"]:
        print("\nShots:")
        for s in result["shots"]:
            err_tag = " [ERR]" if s["is_unforced_error"] else ""
            print(
                f"  #{s['shot_number']:02d} {s['timestamp_sec']:5.2f}s | {s['player_label']} | "
                f"{s['shot_type']:<5} | {s['speed_kmh']:5.1f} km/h | Q={s['quality_score']}/10 | "
                f"({s['landing_x_m']:.2f}m, {s['landing_y_m']:.2f}m){err_tag}"
            )
    else:
        print("\nNo shots detected.")
