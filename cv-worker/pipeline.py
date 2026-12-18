"""
FeatherIQ Computer Vision Pipeline (v2.2)
Processes a stationary rear-court badminton video (30/60/120+ fps):
  1. Calibrates court homography, perspective court-airspace polygon, and 3D pinhole
     focal-length depth scale from the 4 user-selected court corners.
  2. Pass 1a: Runs court-masked TrackNetV3 with static-hotspot suppression and links
     multi-peak detections into gravity-constrained ballistic flight arcs.
  3. Pass 1b: Runs 2-zone (foreground Near + zoomed Far) YOLO11n-pose tracking to
     recognize all 4 court players (P1, P2 near; P3, P4 far) while rejecting seated
     and back-fence spectators.
  4. Detects shots via multi-signal arc rebounds + pose wrist swings + badminton
     Near <-> Far rally alternation, computing dynamic per-shot km/h speeds.
  5. Pass 2: Renders sleek semi-transparent glassmorphic HUD cards (Shuttle Speed in
     km/h, Shot Count, Shot Type), perspective foot rings & labels, minimal ballistic
     shuttle trail, and an enlarged 2D court map with 4 colored player dots + moving
     white shuttlecock trajectory dot.
"""

from __future__ import annotations

import argparse
import json
import math
import os
import subprocess
import tempfile
import threading
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Callable, Dict, List, Optional, Tuple

import cv2
import numpy as np
from ultralytics import YOLO

from tracknet import (
    MotionShuttleTracker,
    TrackNetV3ShuttleTracker,
    YoloBallDetector,
    ensure_ball_weights,
    ensure_tracknet_weights,
    fuse_shuttle_candidates,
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

ALL_SHOT_TYPES = ("Serve", "Clear", "Lift", "Drop", "Drive", "Smash", "Net")
SHOT_SHORT_CODE = {
    "Serve": "SRV",
    "Clear": "CLR",
    "Lift": "LFT",
    "Drop": "DRP",
    "Drive": "DRV",
    "Smash": "SMH",
    "Net": "NET",
}

# OpenCV BGR palette (sleek glassmorphic sports HUD)
HUD_GLASS_BG = (24, 20, 18)
HUD_GLASS_BORDER = (115, 105, 96)
HUD_TEXT_MUTED = (190, 182, 172)
HUD_TEXT_WHITE = (252, 252, 250)
HUD_ACCENT_CYAN = (245, 210, 75)
HUD_COURT_FILL = (72, 118, 30)
HUD_COURT_BORDER = (242, 242, 240)
HUD_COURT_LINE = (225, 230, 222)
HUD_NET_LINE = (130, 215, 255)

# 4 distinct vibrant player colors (BGR) shared between foot circles and 2D court map
PLAYER_COLORS = {
    "P1": (120, 240, 80),   # Neon mint-green (Near-Left)
    "P2": (248, 205, 55),   # Electric cyan-blue (Near-Right / Far in singles)
    "P3": (70, 155, 255),   # Warm coral-orange (Far-Left)
    "P4": (235, 115, 220),  # Violet-magenta (Far-Right)
}

COCO_NOSE = 0
COCO_LEFT_EYE = 1
COCO_RIGHT_EYE = 2
COCO_LEFT_SHOULDER = 5
COCO_RIGHT_SHOULDER = 6
COCO_LEFT_ELBOW = 7
COCO_RIGHT_ELBOW = 8
COCO_LEFT_WRIST = 9
COCO_RIGHT_WRIST = 10
COCO_LEFT_HIP = 11
COCO_RIGHT_HIP = 12
COCO_LEFT_KNEE = 13
COCO_RIGHT_KNEE = 14
COCO_LEFT_ANKLE = 15
COCO_RIGHT_ANKLE = 16


@dataclass
class ShotEvent:
    shot_number: int
    player_label: str
    shot_type: str
    speed_kmh: Optional[float]
    speed_mph: Optional[float]
    quality_score: float
    landing_x_m: float
    landing_y_m: float
    timestamp_sec: float
    is_unforced_error: bool = False
    notes: str = ""
    hit_frame: int = 0
    end_frame: int = 0
    start_x_m: float = 3.05
    start_y_m: float = 10.0
    contact_posture: str = "unknown"
    court_zone: str = "mid"
    speed_provenance: str = "unavailable"


@dataclass
class FlightArc:
    arc_id: int
    start_f: int
    end_f: int
    start_xy: Tuple[float, float]
    end_xy: Tuple[float, float]
    vx_start: float
    vy_start: float
    vx_end: float
    vy_end: float
    peak_px_per_sec: float
    arc_rise_px: float
    mean_conf: float
    cx_poly: Tuple[float, float, float] = (0.0, 0.0, 0.0)
    cy_poly: Tuple[float, float, float] = (0.0, 0.0, 0.0)
    poly_f0: int = 0


def classify_fps_confidence(fps: float) -> str:
    """Return speed confidence tier based on source video frame rate."""
    if fps >= 100.0:
        return "high"
    if fps >= 50.0:
        return "medium"
    return "estimated"


def _resolve_calibration_points(
    norm_corners: List[List[float]],
    frame_w: int,
    frame_h: int,
    calibration_preset: str = "full_doubles",
) -> Tuple[np.ndarray, np.ndarray]:
    """Resolve image pixel points and court meter targets for 4-point preset or N>=4 custom calibration."""
    if len(norm_corners) >= 4 and all(len(pt) >= 4 for pt in norm_corners):
        src = np.array(
            [[pt[0] * frame_w, pt[1] * frame_h] for pt in norm_corners],
            dtype=np.float32,
        )
        dst = np.array([[pt[2], pt[3]] for pt in norm_corners], dtype=np.float32)
        return src, dst

    dst_coords = CALIBRATION_PRESETS.get(
        calibration_preset, CALIBRATION_PRESETS["full_doubles"]
    )
    src = np.array(
        [[pt[0] * frame_w, pt[1] * frame_h] for pt in norm_corners],
        dtype=np.float32,
    )
    dst = np.array(dst_coords, dtype=np.float32)
    return src, dst


def _normalize_points_2d(pts: np.ndarray) -> np.ndarray:
    """Compute Hartley 2D similarity normalization matrix T (3x3 float64)."""
    pts_f = np.asarray(pts, dtype=np.float64)
    mean = np.mean(pts_f, axis=0)
    shifted = pts_f - mean
    mean_dist = float(np.mean(np.hypot(shifted[:, 0], shifted[:, 1])))
    scale = math.sqrt(2.0) / max(mean_dist, 1e-9)
    return np.array(
        [
            [scale, 0.0, -scale * mean[0]],
            [0.0, scale, -scale * mean[1]],
            [0.0, 0.0, 1.0],
        ],
        dtype=np.float64,
    )


def _apply_norm_2d(T: np.ndarray, pts: np.ndarray) -> np.ndarray:
    """Apply 3x3 similarity normalization matrix T to Nx2 points."""
    pts_f = np.asarray(pts, dtype=np.float64)
    return (pts_f @ T[:2, :2].T) + T[:2, 2]


def _triangle_area_2d(a: np.ndarray, b: np.ndarray, c: np.ndarray) -> float:
    return 0.5 * abs(
        float(a[0]) * (float(b[1]) - float(c[1]))
        + float(b[0]) * (float(c[1]) - float(a[1]))
        + float(c[0]) * (float(a[1]) - float(b[1]))
    )


def _has_non_collinear_quad_subset(
    img_norm_pts: np.ndarray,
    court_norm_pts: np.ndarray,
    min_area: float = 1e-4,
) -> bool:
    """Return True if at least one 4-point subset forms non-collinear quads in both spaces."""
    n = len(img_norm_pts)
    if n < 4 or len(court_norm_pts) != n:
        return False
    for i in range(n - 3):
        for j in range(i + 1, n - 2):
            for k in range(j + 1, n - 1):
                if (
                    _triangle_area_2d(img_norm_pts[i], img_norm_pts[j], img_norm_pts[k]) <= min_area
                    or _triangle_area_2d(court_norm_pts[i], court_norm_pts[j], court_norm_pts[k]) <= min_area
                ):
                    continue
                for l in range(k + 1, n):
                    ok_img = (
                        _triangle_area_2d(img_norm_pts[i], img_norm_pts[j], img_norm_pts[l]) > min_area
                        and _triangle_area_2d(img_norm_pts[i], img_norm_pts[k], img_norm_pts[l]) > min_area
                        and _triangle_area_2d(img_norm_pts[j], img_norm_pts[k], img_norm_pts[l]) > min_area
                    )
                    if not ok_img:
                        continue
                    ok_court = (
                        _triangle_area_2d(court_norm_pts[i], court_norm_pts[j], court_norm_pts[l]) > min_area
                        and _triangle_area_2d(court_norm_pts[i], court_norm_pts[k], court_norm_pts[l]) > min_area
                        and _triangle_area_2d(court_norm_pts[j], court_norm_pts[k], court_norm_pts[l]) > min_area
                    )
                    if ok_court:
                        return True
    return False


def _validate_calibration_points(src_px: np.ndarray, dst_m: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    """Validate uniqueness and non-collinear quad coverage, returning (T_src, T_dst)."""
    src_f = np.asarray(src_px, dtype=np.float64)
    dst_f = np.asarray(dst_m, dtype=np.float64)
    n_pts = len(src_f)
    if n_pts < 4 or len(dst_f) != n_pts:
        raise ValueError("Homography validation requires at least 4 matched point pairs.")
    if not (np.all(np.isfinite(src_f)) and np.all(np.isfinite(dst_f))):
        raise ValueError("Calibration points contain non-finite coordinates.")

    for i in range(n_pts):
        for j in range(i + 1, n_pts):
            if math.hypot(float(dst_f[i, 0] - dst_f[j, 0]), float(dst_f[i, 1] - dst_f[j, 1])) < 1e-4:
                raise ValueError("Duplicate court coordinates selected in calibration.")
            if math.hypot(float(src_f[i, 0] - src_f[j, 0]), float(src_f[i, 1] - src_f[j, 1])) < 1e-4:
                raise ValueError("Duplicate image points selected in calibration.")

    T_src = _normalize_points_2d(src_f)
    T_dst = _normalize_points_2d(dst_f)
    if not _has_non_collinear_quad_subset(_apply_norm_2d(T_src, src_f), _apply_norm_2d(T_dst, dst_f)):
        raise ValueError(
            "Calibration points do not span a non-collinear quadrilateral in image and court space."
        )
    return T_src, T_dst


def validate_homography(
    H: np.ndarray,
    src_px: np.ndarray,
    dst_m: np.ndarray,
) -> Tuple[np.ndarray, float, float, Optional[float]]:
    """
    Validate image-to-court homography H (src_px -> dst_m):
      1. Unique court/image coordinates and non-collinear quad coverage.
      2. Finite matrix, oriented so median depth denom > 0 and all points have denom > 0.
      3. det(H) > 0 after sign orientation (rejects reflected / crossed-order clicks).
      4. Normalized condition number cond(T_dst @ H @ inv(T_src)) <= 1e6.
      5. For N >= 5 points, leave-one-out RMS metric reprojection error <= 1.5 m across
         all removable folds (skipping structurally required points that leave no quad).
    Returns (oriented_H, cond_num, det_h, loo_rms_m).
    """
    if H is None or H.shape != (3, 3) or not np.all(np.isfinite(H)):
        raise ValueError("Homography matrix is non-finite or invalid.")

    H_out = np.asarray(H, dtype=np.float64).copy()
    src_f = np.asarray(src_px, dtype=np.float64)
    dst_f = np.asarray(dst_m, dtype=np.float64)
    n_pts = len(src_f)
    T_src, T_dst = _validate_calibration_points(src_f, dst_f)

    denoms = H_out[2, 0] * src_f[:, 0] + H_out[2, 1] * src_f[:, 1] + H_out[2, 2]
    if float(np.median(denoms)) < 0.0:
        H_out = -H_out
        denoms = -denoms
    if not np.all(denoms > 1e-4):
        raise ValueError("Homography horizon check failed: calibration point has non-positive depth.")

    det_h = float(np.linalg.det(H_out))
    if not math.isfinite(det_h) or det_h <= 1e-12:
        raise ValueError(
            f"Homography orientation check failed: det(H)={det_h:.4e} <= 0 (check corner winding order)."
        )

    H_norm = T_dst @ H_out @ np.linalg.inv(T_src)
    cond_num = float(np.linalg.cond(H_norm))
    if not math.isfinite(cond_num) or cond_num > 1e6:
        raise ValueError(f"Homography is ill-conditioned (cond={cond_num:.2e} > 1e6).")

    loo_rms_m: Optional[float] = None
    if n_pts >= 5:
        sq_errs: List[float] = []
        eval_count = 0
        for i in range(n_pts):
            sub_src = np.delete(src_f, i, axis=0)
            sub_dst = np.delete(dst_f, i, axis=0)
            sub_T_src = _normalize_points_2d(sub_src)
            sub_T_dst = _normalize_points_2d(sub_dst)
            if not _has_non_collinear_quad_subset(
                _apply_norm_2d(sub_T_src, sub_src),
                _apply_norm_2d(sub_T_dst, sub_dst),
            ):
                # Point i is structurally required because removing it leaves no non-collinear quad
                continue

            eval_count += 1
            H_loo, _ = cv2.findHomography(sub_src.astype(np.float32), sub_dst.astype(np.float32), 0)
            if H_loo is None or not np.all(np.isfinite(H_loo)):
                raise ValueError(f"Leave-one-out homography degenerate at point {i}.")
            H_loo = np.asarray(H_loo, dtype=np.float64)
            sub_den = H_loo[2, 0] * sub_src[:, 0] + H_loo[2, 1] * sub_src[:, 1] + H_loo[2, 2]
            if float(np.median(sub_den)) < 0.0:
                H_loo = -H_loo
                sub_den = -sub_den
            if not np.all(sub_den > 1e-4) or float(np.linalg.det(H_loo)) <= 1e-12:
                raise ValueError(f"Leave-one-out homography invalid orientation/depth at point {i}.")

            px, py = float(src_f[i, 0]), float(src_f[i, 1])
            denom_i = float(H_loo[2, 0] * px + H_loo[2, 1] * py + H_loo[2, 2])
            if denom_i <= 1e-4:
                raise ValueError(f"Leave-one-out point {i} has non-positive projective depth.")
            pred_x = float((H_loo[0, 0] * px + H_loo[0, 1] * py + H_loo[0, 2]) / denom_i)
            pred_y = float((H_loo[1, 0] * px + H_loo[1, 1] * py + H_loo[1, 2]) / denom_i)
            if not (math.isfinite(pred_x) and math.isfinite(pred_y)):
                raise ValueError(f"Leave-one-out reprojection non-finite at point {i}.")
            err_sq = (pred_x - float(dst_f[i, 0])) ** 2 + (pred_y - float(dst_f[i, 1])) ** 2
            sq_errs.append(err_sq)

        if eval_count == 0:
            raise ValueError(
                "Leave-one-out cross-check failed: no removable point leaves a non-collinear quad."
            )
        loo_rms_m = math.sqrt(sum(sq_errs) / float(eval_count))
        if not math.isfinite(loo_rms_m) or loo_rms_m > 1.5:
            raise ValueError(
                f"Homography leave-one-out RMS error too high ({loo_rms_m:.2f} m > 1.5 m)."
            )

    return H_out, cond_num, det_h, loo_rms_m


def build_homography(
    norm_corners: List[List[float]],
    frame_w: int,
    frame_h: int,
    calibration_preset: str = "full_doubles",
) -> np.ndarray:
    """Map normalized [TL, TR, BR, BL] or N>=4 custom [nx, ny, mx, my] points to BWF court meters."""
    src, dst = _resolve_calibration_points(
        norm_corners, frame_w, frame_h, calibration_preset=calibration_preset
    )
    _validate_calibration_points(src, dst)
    matrix, _ = cv2.findHomography(src, dst, 0)
    if matrix is None:
        raise RuntimeError("Could not compute valid homography from court corners.")
    validated, _, _, _ = validate_homography(matrix, src, dst)
    return validated


def invert_homography(
    H: np.ndarray,
    calibration_preset: str = "full_doubles",
    dst_coords: Optional[np.ndarray] = None,
) -> np.ndarray:
    """Invert H and orient sign so points inside the calibrated court have positive depth."""
    H_inv = np.linalg.inv(H)
    if dst_coords is None:
        dst_coords = np.array(
            CALIBRATION_PRESETS.get(calibration_preset, CALIBRATION_PRESETS["full_doubles"]),
            dtype=np.float64,
        )
    else:
        dst_coords = np.asarray(dst_coords, dtype=np.float64)
    cx_m, cy_m = float(dst_coords[:, 0].mean()), float(dst_coords[:, 1].mean())
    if (H_inv[2, 0] * cx_m + H_inv[2, 1] * cy_m + H_inv[2, 2]) < 0:
        H_inv = -H_inv
    return H_inv


def project_to_court(H: np.ndarray, px: float, py: float) -> Tuple[float, float]:
    """Project pixel coordinate (px, py) onto court plane in meters."""
    pt = np.array([[[px, py]]], dtype=np.float32)
    mapped = cv2.perspectiveTransform(pt, H)[0][0]
    return float(mapped[0]), float(mapped[1])


def project_to_court_safe(
    H: np.ndarray, px: float, py: float
) -> Optional[Tuple[float, float]]:
    """Project pixel coordinate to court meters, returning None near/above the horizon."""
    denom = float(H[2, 0] * px + H[2, 1] * py + H[2, 2])
    if denom <= 1e-4:
        return None
    mx = float((H[0, 0] * px + H[0, 1] * py + H[0, 2]) / denom)
    my = float((H[1, 0] * px + H[1, 1] * py + H[1, 2]) / denom)
    if not (math.isfinite(mx) and math.isfinite(my)):
        return None
    return mx, my


def project_to_image(
    H_inv: np.ndarray, mx: float, my: float
) -> Optional[Tuple[float, float]]:
    """Project court meter coordinate (mx, my) back to image pixels."""
    denom = float(H_inv[2, 0] * mx + H_inv[2, 1] * my + H_inv[2, 2])
    if denom <= 1e-5:
        return None
    px = float((H_inv[0, 0] * mx + H_inv[0, 1] * my + H_inv[0, 2]) / denom)
    py = float((H_inv[1, 0] * mx + H_inv[1, 1] * my + H_inv[1, 2]) / denom)
    if not (math.isfinite(px) and math.isfinite(py)):
        return None
    return px, py


def calibrate_camera_pinhole(H_inv: np.ndarray, frame_w: int) -> Tuple[float, float]:
    """
    Estimate horizontal focal length f_px and camera distance to far baseline Z_far (m)
    from projected court widths across multiple depth pairs. Prevents near-baseline
    click flare and supports both portrait (9:16) and landscape (16:9) focal scales.
    """
    depth_pairs = ((0.0, 6.7), (0.0, 4.72), (4.72, 8.68), (0.0, 8.68))
    estimates: List[Tuple[float, float]] = []
    for y_a, y_b in depth_pairs:
        al = project_to_image(H_inv, 0.0, y_a)
        ar = project_to_image(H_inv, COURT_WIDTH_M, y_a)
        bl = project_to_image(H_inv, 0.0, y_b)
        br = project_to_image(H_inv, COURT_WIDTH_M, y_b)
        if not (al and ar and bl and br):
            continue
        w_a = math.hypot(ar[0] - al[0], ar[1] - al[1])
        w_b = math.hypot(br[0] - bl[0], br[1] - bl[1])
        if w_a <= 32.0 or w_b <= w_a * 1.04:
            continue
        inv_diff = (1.0 / w_a) - (1.0 / w_b)
        if inv_diff <= 1e-8:
            continue
        f_est = (y_b - y_a) / (COURT_WIDTH_M * inv_diff)
        f_est = max(0.45 * frame_w, min(2.2 * frame_w, f_est))
        z_a = (f_est * COURT_WIDTH_M) / w_a
        z_far_est = max(13.8, min(30.0, z_a + y_a))
        estimates.append((f_est, z_far_est))

    if estimates:
        f_px = float(np.median([e[0] for e in estimates]))
        z_far = float(np.median([e[1] for e in estimates]))
        return f_px, z_far

    return 0.85 * frame_w, 18.0


def pinhole_ppm_at_y(f_px: float, z_far_m: float, y_m: float) -> float:
    """Return physically calibrated pixels-per-meter at court depth y_m (0=far, 13.4=near)."""
    y_clamped = max(0.0, min(COURT_LENGTH_M, y_m))
    z_m = max(3.4, z_far_m - y_clamped)
    return max(12.0, f_px / z_m)


def pixels_per_meter_at_court(H_inv: np.ndarray, mx: float, my: float) -> float:
    """Measure local image pixel scale (px/m) horizontally at court depth (mx, my)."""
    p1 = project_to_image(H_inv, mx - 0.5, my)
    p2 = project_to_image(H_inv, mx + 0.5, my)
    if p1 is None or p2 is None:
        return 90.0
    return max(12.0, min(260.0, math.hypot(p2[0] - p1[0], p2[1] - p1[1])))


def _clip_near_sideline_ray(
    H_inv: np.ndarray,
    frame_w: int,
    frame_h: int,
    x_m: float,
    net_pt: Tuple[float, float],
    far_pt: Tuple[float, float],
    near_pt: Optional[Tuple[float, float]],
    side: str,
) -> List[List[float]]:
    """Clip a near sideline ray against the frame boundary so cropped courts keep full bottom coverage."""
    fw, fh = float(frame_w), float(frame_h)
    if near_pt is not None and 0.0 <= near_pt[0] <= fw and 0.0 <= near_pt[1] <= fh:
        return [[near_pt[0], max(0.0, min(fh, near_pt[1] + 0.04 * fh))]]

    dx, dy = 0.0, 0.0
    if near_pt is not None and near_pt[1] > net_pt[1] + 2.0:
        dx = near_pt[0] - net_pt[0]
        dy = near_pt[1] - net_pt[1]
    else:
        found = False
        for probe_y in (12.0, 10.5, NEAR_SHORT_SERVICE_Y_M):
            probe = project_to_image(H_inv, x_m, probe_y)
            if probe is not None and probe[1] > net_pt[1] + 2.0:
                dx = probe[0] - net_pt[0]
                dy = probe[1] - net_pt[1]
                found = True
                break
        if not found:
            dx = net_pt[0] - far_pt[0]
            dy = net_pt[1] - far_pt[1]

    if dy <= 1e-4:
        return [[0.0 if side == "left" else fw, fh]]

    best_t = float("inf")
    exit_x = max(0.0, min(fw, net_pt[0]))
    exit_y = fh

    t_bottom = (fh - net_pt[1]) / dy
    if t_bottom > 0.0:
        xb = net_pt[0] + t_bottom * dx
        if -1.0 <= xb <= fw + 1.0 and t_bottom < best_t:
            best_t = t_bottom
            exit_x = max(0.0, min(fw, xb))
            exit_y = fh

    if dx < -1e-4:
        t_left = (0.0 - net_pt[0]) / dx
        if t_left > 0.0:
            yl = net_pt[1] + t_left * dy
            if -1.0 <= yl <= fh + 1.0 and t_left < best_t:
                best_t = t_left
                exit_x = 0.0
                exit_y = max(0.0, min(fh, yl))
    elif dx > 1e-4:
        t_right = (fw - net_pt[0]) / dx
        if t_right > 0.0:
            yr = net_pt[1] + t_right * dy
            if -1.0 <= yr <= fh + 1.0 and t_right < best_t:
                best_t = t_right
                exit_x = fw
                exit_y = max(0.0, min(fh, yr))

    if not math.isfinite(best_t):
        return [[0.0 if side == "left" else fw, fh]]

    if side == "left" and exit_x <= 1.0 and exit_y < fh - 1.0:
        return [[0.0, exit_y], [0.0, fh]]
    if side == "right" and exit_x >= fw - 1.0 and exit_y < fh - 1.0:
        return [[fw, exit_y], [fw, fh]]
    return [[exit_x, exit_y]]


def build_court_airspace_polygon(
    H_inv: np.ndarray, frame_w: int, frame_h: int
) -> np.ndarray:
    """
    Build a perspective polygon covering ONLY the calibrated court floor and its
    vertical flight airspace, excluding adjacent courts and sideline bleachers,
    while ray-clipping cropped near sidelines cleanly to the frame edges.
    """
    left_m = -0.45
    right_m = COURT_WIDTH_M + 0.45
    far_l = project_to_image(H_inv, left_m, -0.5)
    far_r = project_to_image(H_inv, right_m, -0.5)
    net_l = project_to_image(H_inv, left_m, NET_Y_M)
    net_r = project_to_image(H_inv, right_m, NET_Y_M)
    near_l = project_to_image(H_inv, left_m, COURT_LENGTH_M + 0.4)
    near_r = project_to_image(H_inv, right_m, COURT_LENGTH_M + 0.4)
    mid_near_l = project_to_image(H_inv, left_m, 10.2)
    mid_near_r = project_to_image(H_inv, right_m, 10.2)

    if not all([far_l, far_r, net_l, net_r]):
        return np.array(
            [[0, 0], [frame_w, 0], [frame_w, frame_h], [0, frame_h]], dtype=np.int32
        )

    assert far_l and far_r and net_l and net_r
    left_floor_pts = _clip_near_sideline_ray(
        H_inv, frame_w, frame_h, left_m, net_l, far_l, near_l, "left"
    )
    right_floor_pts = _clip_near_sideline_ray(
        H_inv, frame_w, frame_h, right_m, net_r, far_r, near_r, "right"
    )

    mid_w = max(80.0, net_r[0] - net_l[0])
    ref_near_l_x = max(0.0, min(float(frame_w), mid_near_l[0])) if mid_near_l else left_floor_pts[0][0]
    ref_near_r_x = max(0.0, min(float(frame_w), mid_near_r[0])) if mid_near_r else right_floor_pts[0][0]

    ceil_l_x = max(0.0, (0.70 * net_l[0] + 0.30 * min(net_l[0], ref_near_l_x)) - 0.06 * mid_w)
    ceil_r_x = min(float(frame_w), (0.70 * net_r[0] + 0.30 * max(net_r[0], ref_near_r_x)) + 0.06 * mid_w)

    net_l_x = max(0.0, min(float(frame_w), net_l[0] - 0.06 * mid_w))
    net_l_y = max(0.0, min(float(frame_h), net_l[1]))
    net_r_x = max(0.0, min(float(frame_w), net_r[0] + 0.06 * mid_w))
    net_r_y = max(0.0, min(float(frame_h), net_r[1]))

    poly_pts: List[List[float]] = [
        [ceil_l_x, 0.0],
        [ceil_r_x, 0.0],
        [net_r_x, net_r_y],
        *right_floor_pts,
        *reversed(left_floor_pts),
        [net_l_x, net_l_y],
    ]
    poly = np.array(poly_pts, dtype=np.float32)
    return np.round(poly).astype(np.int32)


def build_player_crop_bbox(
    H_inv: np.ndarray, frame_w: int, frame_h: int
) -> Tuple[int, int, int, int]:
    """Tight pixel crop around the user's court for foreground player detection."""
    far_l = project_to_image(H_inv, -1.25, -0.5)
    far_r = project_to_image(H_inv, COURT_WIDTH_M + 1.25, -0.5)
    net_l = project_to_image(H_inv, -1.25, NET_Y_M)
    net_r = project_to_image(H_inv, COURT_WIDTH_M + 1.25, NET_Y_M)
    near_l = project_to_image(H_inv, -1.25, COURT_LENGTH_M + 0.4)
    near_r = project_to_image(H_inv, COURT_WIDTH_M + 1.25, COURT_LENGTH_M + 0.4)

    if not all([far_l, far_r, net_l, net_r]):
        return (0, 0, frame_w, frame_h)

    assert far_l and far_r and net_l and net_r
    mid_w = max(80.0, net_r[0] - net_l[0])

    x0 = max(0, int(math.floor(min(net_l[0], far_l[0]) - 0.36 * mid_w)))
    x1 = min(frame_w, int(math.ceil(max(net_r[0], far_r[0]) + 0.36 * mid_w)))

    if near_l is None or near_l[0] <= 0.05 * frame_w:
        x0 = 0
    else:
        x0 = max(0, min(x0, int(math.floor(near_l[0] - 0.12 * mid_w))))

    if near_r is None or near_r[0] >= 0.95 * frame_w:
        x1 = frame_w
    else:
        x1 = min(frame_w, max(x1, int(math.ceil(near_r[0] + 0.12 * mid_w))))

    if near_l is None or near_r is None or max(near_l[1], near_r[1]) >= 0.88 * frame_h:
        max_near_y = float(frame_h)
    else:
        max_near_y = max(near_l[1], near_r[1])

    f_px_c, z_far_c = calibrate_camera_pinhole(H_inv, frame_w)
    h_net_c = 1.65 * pinhole_ppm_at_y(f_px_c, z_far_c, NET_Y_M)
    top_pad = max(2.6 * h_net_c, 0.22 * frame_h)
    bot_pad = max(0.9 * h_net_c, 0.08 * frame_h)
    y0 = max(0, int(math.floor(min(far_l[1], far_r[1]) - top_pad)))
    y1 = min(frame_h, int(math.ceil(max_near_y + bot_pad)))

    if x1 - x0 < 64 or y1 - y0 < 64:
        return (0, 0, frame_w, frame_h)
    return (x0, y0, x1, y1)


def point_in_polygon(px: float, py: float, poly: Optional[np.ndarray]) -> bool:
    if poly is None or len(poly) < 3:
        return True
    return cv2.pointPolygonTest(poly, (float(px), float(py)), False) >= 0


def _extract_player_geometry(
    box: np.ndarray,
    kpts_xy: Optional[np.ndarray],
    kpts_conf: Optional[np.ndarray],
) -> Tuple[float, float, List[Tuple[float, float]], Tuple[float, float, float, float]]:
    """
    Extract grounded shoe-sole point (box[3] for Y, ankle-weighted X during lunges),
    wrist/racket points, and upper-body racket box.
    Always uses box[3] for floor Y so low-angle cameras do not lift ankles onto the horizon.
    """
    x1, y1, x2, y2 = float(box[0]), float(box[1]), float(box[2]), float(box[3])
    bw = max(1.0, x2 - x1)
    bh = max(1.0, y2 - y1)

    box_cx = (x1 + x2) / 2.0
    foot_x = box_cx
    foot_y = y2
    racket_pts: List[Tuple[float, float]] = [(box_cx, y1 + 0.30 * bh)]

    if kpts_xy is not None and kpts_conf is not None and len(kpts_xy) > COCO_RIGHT_ANKLE:
        ankles: List[Tuple[float, float, float]] = []
        for ankle_idx in (COCO_LEFT_ANKLE, COCO_RIGHT_ANKLE):
            a_conf = float(kpts_conf[ankle_idx])
            ax = float(kpts_xy[ankle_idx][0])
            ay = float(kpts_xy[ankle_idx][1])
            if (
                a_conf >= 0.30
                and (x1 - 0.05 * bw) <= ax <= (x2 + 0.05 * bw)
                and (y1 + 0.55 * bh) <= ay <= (y2 + 0.08 * bh)
            ):
                ankles.append((ax, ay, a_conf))

        if len(ankles) == 2:
            weighted_sum = 0.0
            weight_total = 0.0
            for ax, ay, a_conf in ankles:
                w_i = a_conf * (0.5 + max(0.0, (ay - y1) / bh))
                weighted_sum += ax * w_i
                weight_total += w_i
            if weight_total > 1e-6:
                foot_x = weighted_sum / weight_total
        elif len(ankles) == 1:
            foot_x = 0.75 * ankles[0][0] + 0.25 * box_cx

        foot_x = max(x1 + 0.08 * bw, min(x2 - 0.08 * bw, foot_x))

    if kpts_xy is not None and kpts_conf is not None and len(kpts_xy) > COCO_RIGHT_WRIST:
        for wrist_idx in (COCO_LEFT_WRIST, COCO_RIGHT_WRIST):
            if float(kpts_conf[wrist_idx]) > 0.28:
                racket_pts.append(
                    (float(kpts_xy[wrist_idx][0]), float(kpts_xy[wrist_idx][1]))
                )

    racket_box = (x1 - 0.22 * bw, y1 - 0.30 * bh, x2 + 0.22 * bw, y1 + 0.68 * bh)
    return foot_x, foot_y, racket_pts, racket_box


def _extract_head_point(
    box: np.ndarray,
    kpts_xy: Optional[np.ndarray],
    kpts_conf: Optional[np.ndarray],
) -> Tuple[float, float]:
    """Return top-of-head anchor (head_x, head_y) for placing minimal head labels."""
    x1, y1, x2, y2 = float(box[0]), float(box[1]), float(box[2]), float(box[3])
    bw = max(1.0, x2 - x1)
    bh = max(1.0, y2 - y1)
    head_x = 0.5 * (x1 + x2)
    head_y = y1

    if kpts_xy is not None and kpts_conf is not None and len(kpts_xy) > COCO_RIGHT_EYE:
        face_xs = [
            float(kpts_xy[idx][0])
            for idx in (COCO_NOSE, COCO_LEFT_EYE, COCO_RIGHT_EYE)
            if float(kpts_conf[idx]) >= 0.28
            and (x1 - 0.05 * bw) <= float(kpts_xy[idx][0]) <= (x2 + 0.05 * bw)
        ]
        if face_xs:
            head_x = max(x1 + 0.12 * bw, min(x2 - 0.12 * bw, float(np.median(face_xs))))
        face_ys = [
            float(kpts_xy[idx][1])
            for idx in (COCO_NOSE, COCO_LEFT_EYE, COCO_RIGHT_EYE)
            if float(kpts_conf[idx]) >= 0.28
            and (y1 - 0.05 * bh) <= float(kpts_xy[idx][1]) <= (y1 + 0.30 * bh)
        ]
        if face_ys:
            head_y = min(y1 + 0.04 * bh, max(y1 - 0.04 * bh, float(np.min(face_ys)) - 0.08 * bh))

    return head_x, head_y


def _extract_pose_landmarks(
    box: np.ndarray,
    kpts_xy: Optional[np.ndarray],
    kpts_conf: Optional[np.ndarray],
) -> Dict[str, float]:
    """Extract upper/lower body Y landmarks and wrist extremes for pose-gated shot analysis."""
    y1, y2 = float(box[1]), float(box[3])
    bh = max(1.0, y2 - y1)

    shoulder_y = y1 + 0.22 * bh
    hip_y = y1 + 0.52 * bh
    knee_y = y1 + 0.74 * bh
    min_wrist_y = y1 + 0.35 * bh
    max_wrist_y = y1 + 0.45 * bh
    has_upper_kpts = 0.0

    if kpts_xy is not None and kpts_conf is not None and len(kpts_xy) > COCO_RIGHT_ANKLE:
        sh_ys = [
            float(kpts_xy[idx][1])
            for idx in (COCO_LEFT_SHOULDER, COCO_RIGHT_SHOULDER)
            if float(kpts_conf[idx]) >= 0.25
        ]
        if sh_ys:
            shoulder_y = float(np.median(sh_ys))
            has_upper_kpts = 1.0
        elif float(kpts_conf[COCO_NOSE]) >= 0.25:
            has_upper_kpts = 1.0

        hip_ys = [
            float(kpts_xy[idx][1])
            for idx in (COCO_LEFT_HIP, COCO_RIGHT_HIP)
            if float(kpts_conf[idx]) >= 0.25
        ]
        if hip_ys:
            hip_y = float(np.median(hip_ys))

        knee_ys = [
            float(kpts_xy[idx][1])
            for idx in (COCO_LEFT_KNEE, COCO_RIGHT_KNEE)
            if float(kpts_conf[idx]) >= 0.25
        ]
        if knee_ys:
            knee_y = float(np.median(knee_ys))

        wrist_ys = [
            float(kpts_xy[idx][1])
            for idx in (COCO_LEFT_WRIST, COCO_RIGHT_WRIST)
            if float(kpts_conf[idx]) >= 0.25
        ]
        if wrist_ys:
            min_wrist_y = min(wrist_ys)
            max_wrist_y = max(wrist_ys)

    return {
        "shoulder_y": shoulder_y,
        "hip_y": hip_y,
        "knee_y": knee_y,
        "min_wrist_y": min_wrist_y,
        "max_wrist_y": max_wrist_y,
        "box_top_y": y1,
        "box_bottom_y": y2,
        "box_h": bh,
        "has_upper_kpts": has_upper_kpts,
    }


def _extract_torso_descriptor(
    frame: np.ndarray,
    box: np.ndarray,
    kpts_xy: Optional[np.ndarray],
    kpts_conf: Optional[np.ndarray],
) -> Optional[np.ndarray]:
    """Extract green-masked CIELAB median jersey appearance descriptor [L, a, b] from the torso ROI."""
    fh, fw = frame.shape[:2]
    x1, y1, x2, y2 = float(box[0]), float(box[1]), float(box[2]), float(box[3])
    bw = max(1.0, x2 - x1)
    bh = max(1.0, y2 - y1)

    rx0, ry0 = x1 + 0.26 * bw, y1 + 0.20 * bh
    rx1, ry1 = x2 - 0.26 * bw, y1 + 0.48 * bh

    if kpts_xy is not None and kpts_conf is not None and len(kpts_xy) > COCO_RIGHT_HIP:
        torso_pts = [
            (float(kpts_xy[idx][0]), float(kpts_xy[idx][1]))
            for idx in (COCO_LEFT_SHOULDER, COCO_RIGHT_SHOULDER, COCO_LEFT_HIP, COCO_RIGHT_HIP)
            if float(kpts_conf[idx]) >= 0.30
            and (x1 - 0.05 * bw) <= float(kpts_xy[idx][0]) <= (x2 + 0.05 * bw)
            and (y1 - 0.05 * bh) <= float(kpts_xy[idx][1]) <= (y2 + 0.05 * bh)
        ]
        if len(torso_pts) >= 2:
            xs = [p[0] for p in torso_pts]
            ys = [p[1] for p in torso_pts]
            tx0, tx1 = min(xs), max(xs)
            ty0, ty1 = min(ys), max(ys)
            tw, th = tx1 - tx0, ty1 - ty0
            if tw >= 8.0 and th >= 8.0:
                rx0, rx1 = tx0 + 0.10 * tw, tx1 - 0.10 * tw
                ry0, ry1 = ty0 + 0.10 * th, ty1 - 0.10 * th

    ix0 = max(0, min(fw - 1, int(round(rx0))))
    iy0 = max(0, min(fh - 1, int(round(ry0))))
    ix1 = max(ix0, min(fw, int(round(rx1))))
    iy1 = max(iy0, min(fh, int(round(ry1))))
    if (ix1 - ix0) < 6 or (iy1 - iy0) < 6:
        return None

    roi = frame[iy0:iy1, ix0:ix1]
    hsv = cv2.cvtColor(roi, cv2.COLOR_BGR2HSV)
    green_mask = (
        (hsv[:, :, 0] >= 36)
        & (hsv[:, :, 0] <= 92)
        & (hsv[:, :, 1] >= 30)
        & (hsv[:, :, 2] >= 25)
    )
    keep = ~green_mask
    roi_pixels = int(roi.shape[0] * roi.shape[1])
    if int(np.sum(keep)) < max(6, int(0.25 * roi_pixels)):
        keep = np.ones((roi.shape[0], roi.shape[1]), dtype=bool)
    lab = cv2.cvtColor(roi.astype(np.float32) / 255.0, cv2.COLOR_BGR2LAB)
    return np.median(lab[keep], axis=0).astype(np.float32)


def _appearance_distance(
    hist_a: Optional[np.ndarray],
    hist_b: Optional[np.ndarray],
) -> float:
    """Normalized CIELAB Delta-E distance (or cosine fallback) in [0, 1]; 0.0 if unavailable."""
    if hist_a is None or hist_b is None:
        return 0.0
    if len(hist_a) == 3 and len(hist_b) == 3:
        delta_e = float(np.linalg.norm(hist_a - hist_b))
        return float(min(1.0, delta_e / 60.0))
    sim = float(np.dot(hist_a, hist_b))
    return float(max(0.0, min(1.0, 1.0 - sim)))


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


# ---------------------------------------------------------------------------
# Ballistic Shuttlecock Arc Builder (Downward-Gravity Physics Fit)
# ---------------------------------------------------------------------------

def _fit_gravity_ballistic_arc(
    obs: List[Tuple[int, float, float, float]],
    fps: float,
    frame_w: int,
    arc_id: int,
) -> Optional[ Tuple[FlightArc, Dict[int, Tuple[float, float]]] ]:
    """
    Fit a single-shot ballistic trajectory x(t), y(t) with downward gravity constraint
    (d^2y/dt^2 >= 0 in pixel space, preventing unphysical upward bends in mid-air).
    """
    if len(obs) < 3:
        return None

    def _solve_poly(pts_list: List[Tuple[int, float, float, float]]) -> Tuple[np.ndarray, np.ndarray, int]:
        f0 = pts_list[0][0]
        taus = np.array([p[0] - f0 for p in pts_list], dtype=np.float64)
        xs = np.array([p[1] for p in pts_list], dtype=np.float64)
        ys = np.array([p[2] for p in pts_list], dtype=np.float64)
        ws = np.array([max(0.2, p[3]) for p in pts_list], dtype=np.float64)

        # Force linear X to prevent perspective/noise sideways curve fitting
        lin_x = np.polyfit(taus, xs, 1, w=ws)
        cx = np.array([0.0, lin_x[0], lin_x[1]], dtype=np.float64)

        if len(pts_list) >= 4 and (taus[-1] - taus[0]) >= 3:
            cy = np.polyfit(taus, ys, 2, w=ws)
            # In image space (+y down), gravity requires quadratic term cy[0] >= 0
            if cy[0] < 0.0:
                lin_y = np.polyfit(taus, ys, 1, w=ws)
                cy = np.array([0.0, lin_y[0], lin_y[1]], dtype=np.float64)
        else:
            lin_y = np.polyfit(taus, ys, 1, w=ws)
            cy = np.array([0.0, lin_y[0], lin_y[1]], dtype=np.float64)
        return cx, cy, f0

    cx, cy, f0 = _solve_poly(obs)
    max_resid = 0.022 * frame_w
    inliers = [
        p
        for p in obs
        if math.hypot(
            p[1] - float(np.polyval(cx, p[0] - f0)),
            p[2] - float(np.polyval(cy, p[0] - f0)),
        )
        <= max_resid
    ]
    if len(inliers) < 3:
        return None
    if len(inliers) < len(obs):
        cx, cy, f0 = _solve_poly(inliers)

    f_start = inliers[0][0]
    f_end = inliers[-1][0]
    if f_end <= f_start:
        return None

    fitted_map: Dict[int, Tuple[float, float]] = {}
    inlier_frames = [p[0] for p in inliers]
    for idx_i in range(len(inlier_frames) - 1):
        fa = inlier_frames[idx_i]
        fb = inlier_frames[idx_i + 1]
        if fb - fa <= 4:
            for f in range(fa, fb + 1):
                tau = float(f - f0)
                fitted_map[f] = (
                    float(np.polyval(cx, tau)),
                    float(np.polyval(cy, tau)),
                )
        else:
            for f in (fa, fb):
                tau = float(f - f0)
                fitted_map[f] = (
                    float(np.polyval(cx, tau)),
                    float(np.polyval(cy, tau)),
                )

    tau_s = float(f_start - f0)
    tau_e = float(f_end - f0)
    vx_s = float(2.0 * cx[0] * tau_s + cx[1])
    vy_s = float(2.0 * cy[0] * tau_s + cy[1])
    vx_e = float(2.0 * cx[0] * tau_e + cx[1])
    vy_e = float(2.0 * cy[0] * tau_e + cy[1])

    # Peak launch speed over first ~0.20s of the arc
    probe_end = min(f_end, f_start + max(2, int(round(fps * 0.20))))
    peak_px_per_frame = math.hypot(vx_s, vy_s)
    for f in range(f_start, probe_end + 1):
        tau = float(f - f0)
        vxf = float(2.0 * cx[0] * tau + cx[1])
        vyf = float(2.0 * cy[0] * tau + cy[1])
        peak_px_per_frame = max(peak_px_per_frame, math.hypot(vxf, vyf))

    p_start = fitted_map[f_start]
    p_end = fitted_map[f_end]
    span = float(max(1, f_end - f_start))
    max_rise_px = 0.0
    for f, (px, py) in fitted_map.items():
        y_chord = p_start[1] + ((f - f_start) / span) * (p_end[1] - p_start[1])
        max_rise_px = max(max_rise_px, y_chord - py)

    arc = FlightArc(
        arc_id=arc_id,
        start_f=f_start,
        end_f=f_end,
        start_xy=p_start,
        end_xy=p_end,
        vx_start=vx_s,
        vy_start=vy_s,
        vx_end=vx_e,
        vy_end=vy_e,
        peak_px_per_sec=peak_px_per_frame * fps,
        arc_rise_px=max_rise_px,
        mean_conf=float(np.mean([p[3] for p in inliers])),
        cx_poly=(float(cx[0]), float(cx[1]), float(cx[2])),
        cy_poly=(float(cy[0]), float(cy[1]), float(cy[2])),
        poly_f0=int(f0),
    )
    return arc, fitted_map


def build_ballistic_arcs(
    frame_candidates: List[List[Tuple[float, float, float]]],
    fps: float,
    frame_w: int,
    frame_h: int,
    net_tape_y: float,
) -> Tuple[List[Optional[Tuple[float, float]]], List[int], List[FlightArc]]:
    """
    Link multi-peak shuttle detections into physics-validated FlightArcs using a
    Global Dynamic-Programming (DP) path solver with stationary blob suppression,
    FPS-normalized gap penalties, and bounded dirty-interval re-solve.
    """
    n_frames = len(frame_candidates)
    if n_frames == 0:
        return [], [], []

    eff_fps = max(float(fps), 15.0)
    nodes: List[Tuple[int, float, float, float]] = []
    for f, cands in enumerate(frame_candidates):
        for cx, cy, conf in cands:
            nodes.append((f, float(cx), float(cy), float(conf)))

    m_nodes = len(nodes)
    if m_nodes < 3:
        return [None] * n_frames, [0] * n_frames, []

    nodes.sort(key=lambda item: item[0])
    f_arr = np.array([n[0] for n in nodes], dtype=np.int64)
    x_arr = np.array([n[1] for n in nodes], dtype=np.float64)
    y_arr = np.array([n[2] for n in nodes], dtype=np.float64)
    c_arr = np.array([n[3] for n in nodes], dtype=np.float64)
    f_list = f_arr.tolist()
    frame_lo = np.searchsorted(f_arr, np.arange(n_frames), side="left").tolist()
    frame_hi = np.searchsorted(f_arr, np.arange(n_frames), side="right").tolist()

    # 1. Stationary blob suppression (0.65-0.80 s in place)
    stat_r_px = max(10.0, 0.010 * float(frame_w))
    stat_win_f = max(3, int(round(0.80 * eff_fps)))
    min_stat_frames = max(3, int(round(0.50 * eff_fps)))
    stationary = np.zeros(m_nodes, dtype=bool)

    for i in range(m_nodes):
        fi = f_list[i]
        lo = frame_lo[max(0, fi - stat_win_f)]
        hi = frame_hi[min(n_frames - 1, fi + stat_win_f)]
        if hi - lo < min_stat_frames:
            continue
        dists = np.hypot(x_arr[lo:hi] - x_arr[i], y_arr[lo:hi] - y_arr[i])
        support_f = f_arr[lo:hi][dists <= stat_r_px]
        if len(support_f) >= min_stat_frames:
            ptp_s = float(support_f[-1] - support_f[0]) / eff_fps
            if ptp_s >= 0.65:
                uniq_n = 1 + int(np.count_nonzero(support_f[1:] != support_f[:-1]))
                if uniq_n >= min_stat_frames:
                    stationary[i] = True

    base_weight = c_arr * np.where(stationary, 0.05, 1.0)
    base_weight_list = base_weight.tolist()

    # 2. Precompute vectorized predecessor links within max_gap_frames
    max_gap_frames = max(4, int(round(eff_fps * 0.40)))
    max_speed_pps = max(1400.0, 2.15 * float(frame_w))
    min_moving_pps = max(22.0, 0.018 * float(frame_w))

    preds_pairs: List[List[Tuple[int, float]]] = [[] for _ in range(m_nodes)]

    for i in range(m_nodes):
        fi = f_list[i]
        if fi <= 0:
            continue
        lo = frame_lo[max(0, fi - max_gap_frames)]
        hi = frame_lo[fi]
        if hi <= lo:
            continue
        dt_s = (fi - f_arr[lo:hi]).astype(np.float64) / eff_fps
        dist = np.hypot(x_arr[i] - x_arr[lo:hi], y_arr[i] - y_arr[lo:hi])
        valid_mask = dist <= (max_speed_pps * dt_s)
        if not np.any(valid_mask):
            continue

        j_indices = np.arange(lo, hi, dtype=np.int32)[valid_mask]
        dt_v = dt_s[valid_mask]
        dist_v = dist[valid_mask]
        speed_v = dist_v / dt_v
        gap_sec = (fi - f_arr[j_indices] - 1).astype(np.float64) / eff_fps

        stat_j = stationary[j_indices]
        both_stat = (stationary[i] & stat_j) | ((speed_v < min_moving_pps) & stat_j)
        any_stat_or_slow = (speed_v < min_moving_pps) | stationary[i] | stat_j

        rew = np.where(
            both_stat,
            -0.05,
            np.where(
                any_stat_or_slow,
                base_weight_list[i] * 0.05,
                base_weight_list[i] - 0.80 * gap_sec,
            ),
        )
        preds_pairs[i] = list(zip(j_indices.tolist(), rew.tolist()))

    # 3. Bounded iterative DP multi-chain extraction (pure Python lists for fast inner loop)
    used_list: List[bool] = [False] * m_nodes
    score_list: List[float] = list(base_weight_list)
    prev_list: List[int] = [-1] * m_nodes

    def _recompute_dp(start_f: int, dirty_end_f: int) -> None:
        start_node = frame_lo[max(0, min(n_frames - 1, start_f))]
        last_changed_f = dirty_end_f
        for idx_n in range(start_node, m_nodes):
            fn = f_list[idx_n]
            if used_list[idx_n]:
                if score_list[idx_n] != -1e9 or prev_list[idx_n] != -1:
                    score_list[idx_n] = -1e9
                    prev_list[idx_n] = -1
                    last_changed_f = fn
                continue
            best_s = base_weight_list[idx_n]
            best_j = -1
            for j, rw in preds_pairs[idx_n]:
                if used_list[j]:
                    continue
                cand_s = score_list[j] + rw
                if cand_s > best_s:
                    best_s = cand_s
                    best_j = j
            if score_list[idx_n] != best_s or prev_list[idx_n] != best_j:
                score_list[idx_n] = best_s
                prev_list[idx_n] = best_j
                last_changed_f = fn
            if fn > dirty_end_f and (fn - last_changed_f) > max_gap_frames:
                break

    _recompute_dp(0, n_frames - 1)

    min_span_px = 0.032 * float(frame_w)
    valid_chains: List[List[Tuple[int, float, float, float, bool]]] = []
    max_chains = max(60, n_frames // 2)
    accepted_count = 0
    max_iters = m_nodes + 10
    x_list = x_arr.tolist()
    y_list = y_arr.tolist()
    c_list = c_arr.tolist()
    stat_list = stationary.tolist()

    for _ in range(max_iters):
        if accepted_count >= max_chains:
            break
        best_end = -1
        best_val = 0.0
        for idx_n in range(m_nodes):
            if not used_list[idx_n] and prev_list[idx_n] >= 0 and score_list[idx_n] > best_val:
                best_val = score_list[idx_n]
                best_end = idx_n
        if best_end < 0:
            break

        chain_indices: List[int] = []
        cur = best_end
        while cur >= 0 and not used_list[cur]:
            chain_indices.append(cur)
            cur = prev_list[cur]
        chain_indices.reverse()

        if not chain_indices:
            used_list[best_end] = True
            score_list[best_end] = -1e9
            prev_list[best_end] = -1
            _recompute_dp(f_list[best_end], f_list[best_end] + max_gap_frames)
            continue

        min_f_p = f_list[chain_indices[0]]
        max_f_p = f_list[chain_indices[-1]]

        for idx_n in chain_indices:
            used_list[idx_n] = True
            score_list[idx_n] = -1e9
            prev_list[idx_n] = -1

        keep_chain = len(chain_indices) >= 3 and not all(
            stat_list[idx_n] for idx_n in chain_indices
        )
        if keep_chain:
            xs = [x_list[idx_n] for idx_n in chain_indices]
            ys = [y_list[idx_n] for idx_n in chain_indices]
            span = math.hypot(max(xs) - min(xs), max(ys) - min(ys))
            if span < min_span_px:
                keep_chain = False
            else:
                med_y = float(np.median(ys))
                if med_y > net_tape_y + 15.0:
                    if len(chain_indices) < 4 or (max(ys) - min(ys)) < 0.038 * float(frame_h):
                        keep_chain = False

        if keep_chain:
            accepted_count += 1
            # Claim all duplicate candidates on frames used by this accepted chain
            for idx_n in chain_indices:
                fn = f_list[idx_n]
                lo_fn, hi_fn = frame_lo[fn], frame_hi[fn]
                for u_idx in range(lo_fn, hi_fn):
                    used_list[u_idx] = True
                    score_list[u_idx] = -1e9
                    prev_list[u_idx] = -1
            valid_chains.append(
                [
                    (f_list[idx_n], x_list[idx_n], y_list[idx_n], c_list[idx_n], stat_list[idx_n])
                    for idx_n in chain_indices
                ]
            )
            _recompute_dp(
                max(0, min_f_p),
                min(n_frames - 1, max_f_p + max_gap_frames),
            )
        else:
            # Skip dirty-interval recompute when no downstream unused node depends on chain_indices
            check_lo = frame_lo[min(n_frames - 1, min_f_p + 1)] if min_f_p + 1 < n_frames else m_nodes
            check_hi = frame_hi[min(n_frames - 1, max_f_p + max_gap_frames)]
            has_dependent = False
            if check_hi > check_lo:
                chain_set = set(chain_indices)
                for k_idx in range(check_lo, check_hi):
                    if not used_list[k_idx] and prev_list[k_idx] in chain_set:
                        has_dependent = True
                        break
            if has_dependent:
                _recompute_dp(
                    max(0, min_f_p),
                    min(n_frames - 1, max_f_p + max_gap_frames),
                )

    valid_chains.sort(key=lambda ch: ch[0][0])

    # Split chains at internal racket-contact direction reversals (FPS-normalized to px/sec)
    def _is_valid_sub_arc(sub_pts: List[Tuple[int, float, float, float, bool]]) -> bool:
        if len(sub_pts) < 3:
            return False
        if all(p[4] for p in sub_pts):
            return False
        sxs = [p[1] for p in sub_pts]
        sys_y = [p[2] for p in sub_pts]
        sub_span = math.hypot(max(sxs) - min(sxs), max(sys_y) - min(sys_y))
        if sub_span < min_span_px or sub_span <= stat_r_px:
            return False
        return True

    raw_sub_arcs: List[List[Tuple[int, float, float, float]]] = []
    for chain in valid_chains:
        start_idx = 0
        i = 2
        while i <= len(chain) - 3:
            p_a = chain[i - 2]
            p_b = chain[i]
            p_c = chain[i + 2]
            dt1 = max(1, p_b[0] - p_a[0])
            dt2 = max(1, p_c[0] - p_b[0])
            vx1, vy1 = (p_b[1] - p_a[1]) / dt1, (p_b[2] - p_a[2]) / dt1
            vx2, vy2 = (p_c[1] - p_b[1]) / dt2, (p_c[2] - p_b[2]) / dt2
            s1, s2 = math.hypot(vx1, vy1), math.hypot(vx2, vy2)
            cos_t = (vx1 * vx2 + vy1 * vy2) / max(1e-5, s1 * s2)

            vx1_pps, vy1_pps = vx1 * fps, vy1 * fps
            vx2_pps, vy2_pps = vx2 * fps, vy2 * fps
            s1_pps, s2_pps = s1 * fps, s2 * fps

            # Reject passive gravity apex (rising -> falling with same horizontal direction)
            is_apex = (vy1 < 0.0 and vy2 > 0.0) and (vx1 * vx2 >= 0.0) and (s2 <= s1 * 1.35)
            is_gravity_fall = (vy1 < 0.0 and vy2 > 0.0) and (vx1 * vx2 >= 0.0)
            is_hit_turn = (
                (not is_apex)
                and (s1_pps > 65.0 or s2_pps > 65.0)
                and (
                    cos_t < 0.32
                    or (vy1_pps > 45.0 and vy2_pps < -65.0)
                    or (vx1_pps * vx2_pps < -6000.0)
                    or ((not is_gravity_fall) and s1_pps > 1e-3 and s2_pps > s1_pps * 1.85 and s2_pps > 0.40 * frame_w)
                )
            )
            if is_hit_turn:
                sub = chain[start_idx : i + 1]
                if _is_valid_sub_arc(sub):
                    raw_sub_arcs.append([(p[0], p[1], p[2], p[3]) for p in sub])
                start_idx = i
                i += 2
            else:
                i += 1
        tail = chain[start_idx:]
        if _is_valid_sub_arc(tail):
            raw_sub_arcs.append([(p[0], p[1], p[2], p[3]) for p in tail])

    # Fit gravity-constrained parabolas and resolve frame collisions by arc quality
    fitted_candidates: List[Tuple[float, FlightArc, Dict[int, Tuple[float, float]]]] = []
    next_id = 1
    for sub in raw_sub_arcs:
        res = _fit_gravity_ballistic_arc(sub, fps, frame_w, next_id)
        if res is not None:
            arc, fmap = res
            fxs = [pt[0] for pt in fmap.values()]
            fys = [pt[1] for pt in fmap.values()]
            fit_bbox_span = math.hypot(max(fxs) - min(fxs), max(fys) - min(fys))
            end_span = math.hypot(
                arc.end_xy[0] - arc.start_xy[0],
                arc.end_xy[1] - arc.start_xy[1],
            )
            if (
                fit_bbox_span < min_span_px
                or (end_span < 0.5 * min_span_px and arc.arc_rise_px < 0.5 * min_span_px)
                or arc.peak_px_per_sec < min_moving_pps
            ):
                continue
            quality = len(fmap) * (0.5 + arc.mean_conf)
            fitted_candidates.append((quality, arc, fmap))
            next_id += 1

    fitted_candidates.sort(key=lambda item: item[0], reverse=True)

    ballistic_pts: List[Optional[Tuple[float, float]]] = [None] * n_frames
    arc_ids: List[int] = [0] * n_frames
    kept_arcs: List[FlightArc] = []

    for _, arc, fmap in fitted_candidates:
        overlap = sum(1 for f in fmap if ballistic_pts[f] is not None)
        if overlap > len(fmap) * 0.4:
            continue
        for f, pt in fmap.items():
            if 0 <= f < n_frames and ballistic_pts[f] is None:
                ballistic_pts[f] = pt
                arc_ids[f] = arc.arc_id
        kept_arcs.append(arc)

    kept_arcs.sort(key=lambda a: a.start_f)
    return ballistic_pts, arc_ids, kept_arcs


def _detect_corridor_motion_peak(
    prev_gray: np.ndarray,
    curr_gray: np.ndarray,
    next_gray: np.ndarray,
    pred_xy: Tuple[float, float],
    radius_px: int,
    airspace_polygon: Optional[np.ndarray] = None,
    max_floor_y_px: Optional[int] = None,
) -> Optional[Tuple[float, float, float]]:
    """Find a moving bright shuttle streak inside a ballistic prediction corridor."""
    h, w = curr_gray.shape[:2]
    px, py = pred_xy
    x0 = max(0, int(math.floor(px - radius_px)))
    y0 = max(0, int(math.floor(py - radius_px)))
    x1 = min(w, int(math.ceil(px + radius_px)) + 1)
    y1 = min(h, int(math.ceil(py + radius_px)) + 1)
    if x1 - x0 < 5 or y1 - y0 < 5:
        return None

    prev_roi = prev_gray[y0:y1, x0:x1]
    curr_roi = curr_gray[y0:y1, x0:x1]
    next_roi = next_gray[y0:y1, x0:x1]

    pos_diff = cv2.min(
        cv2.subtract(curr_roi, prev_roi),
        cv2.subtract(curr_roi, next_roi),
    )
    binary = ((pos_diff >= 22) & (curr_roi >= 135)).astype(np.uint8) * 255
    contours, _ = cv2.findContours(binary, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if not contours:
        return None

    best_cand: Optional[Tuple[float, float, float]] = None
    best_cost = float("inf")
    for c in contours:
        area = cv2.contourArea(c)
        if not (3.0 <= area <= 280.0):
            continue
        bx, by, bw, bh = cv2.boundingRect(c)
        cx = x0 + bx + bw / 2.0
        cy = y0 + by + bh / 2.0
        dist = math.hypot(cx - px, cy - py)
        if dist > float(radius_px):
            continue
        if max_floor_y_px is not None and cy > float(max_floor_y_px):
            continue
        if not point_in_polygon(cx, cy, airspace_polygon):
            continue
        roi_diff = pos_diff[by : by + bh, bx : bx + bw]
        peak_diff = float(np.amax(roi_diff)) if roi_diff.size > 0 else 0.0
        cost = (dist / max(1.0, float(radius_px))) - 0.4 * (peak_diff / 255.0)
        if cost < best_cost:
            best_cost = cost
            conf = round(min(0.45, 0.22 + peak_diff / 255.0), 3)
            best_cand = (cx, cy, conf)

    return best_cand


def rescue_blurred_shuttle_candidates(
    video_path: Path,
    frame_candidates: List[List[Tuple[float, float, float]]],
    flight_arcs: List[FlightArc],
    fps: float,
    frame_w: int,
    frame_h: int,
    airspace_polygon: Optional[np.ndarray] = None,
    max_floor_y_px: Optional[int] = None,
) -> Tuple[List[List[Tuple[float, float, float]]], int]:
    """
    Rescue motion-blurred shuttle frames along 1-3 frame extensions and internal gaps of
    fitted FlightArcs using 3-frame positive brightening inside the ballistic corridor.
    """
    n_frames = len(frame_candidates)
    if n_frames < 3 or not flight_arcs:
        return frame_candidates, 0

    match_tol = 0.025 * frame_w
    queries: Dict[int, List[Tuple[float, float]]] = {}

    def _add_query(f_idx: int, arc: FlightArc) -> None:
        if f_idx < 1 or f_idx >= n_frames - 1:
            return
        tau = float(f_idx - arc.poly_f0)
        pred_x = float(np.polyval(arc.cx_poly, tau))
        pred_y = float(np.polyval(arc.cy_poly, tau))
        if not (0.0 <= pred_x < frame_w and 0.0 <= pred_y < frame_h):
            return
        if max_floor_y_px is not None and pred_y > float(max_floor_y_px):
            return
        if not point_in_polygon(pred_x, pred_y, airspace_polygon):
            return
        for cx, cy, _ in frame_candidates[f_idx]:
            if math.hypot(cx - pred_x, cy - pred_y) <= match_tol:
                return
        queries.setdefault(f_idx, []).append((pred_x, pred_y))

    for arc in flight_arcs:
        for df in range(1, 4):
            _add_query(arc.start_f - df, arc)
            _add_query(arc.end_f + df, arc)
        for f_idx in range(arc.start_f, arc.end_f + 1):
            _add_query(f_idx, arc)

    if not queries:
        return frame_candidates, 0

    needed_frames = set()
    for f_idx in queries:
        needed_frames.update((f_idx - 1, f_idx, f_idx + 1))

    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        return frame_candidates, 0

    updated_candidates = [list(cands) for cands in frame_candidates]
    radius_px = max(24, int(round(0.032 * frame_w)))
    gray_cache: Dict[int, np.ndarray] = {}
    rescued_count = 0
    max_target_f = max(needed_frames)

    f_cur = 0
    while f_cur <= max_target_f:
        ret, frame = cap.read()
        if not ret:
            break
        if f_cur in needed_frames:
            gray_cache[f_cur] = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)

        check_f = f_cur - 1
        if check_f in queries and (check_f - 1) in gray_cache and check_f in gray_cache and (check_f + 1) in gray_cache:
            prev_g = gray_cache[check_f - 1]
            curr_g = gray_cache[check_f]
            next_g = gray_cache[check_f + 1]
            for pred_xy in queries[check_f]:
                peak = _detect_corridor_motion_peak(
                    prev_g,
                    curr_g,
                    next_g,
                    pred_xy,
                    radius_px=radius_px,
                    airspace_polygon=airspace_polygon,
                    max_floor_y_px=max_floor_y_px,
                )
                if peak is not None:
                    updated_candidates[check_f].append(peak)
                    rescued_count += 1
        gray_cache.pop(check_f - 1, None)

        f_cur += 1

    cap.release()
    return updated_candidates, rescued_count


def clean_shuttle_trajectory(
    raw_pts: List[Optional[Tuple[float, float, float]]],
    fps: float,
    frame_w: int,
    frame_h: int,
) -> List[Optional[Tuple[float, float]]]:
    """Backward-compatible wrapper cleaning single-candidate shuttle lists."""
    cands = [[p] if p is not None else [] for p in raw_pts]
    pts, _, _ = build_ballistic_arcs(cands, fps, frame_w, frame_h, frame_h * 0.65)
    return pts


# ---------------------------------------------------------------------------
# 2-Zone All-Court 4-Player Tracker (Near Foreground + Far High-Zoom)
# ---------------------------------------------------------------------------

def _link_zone_detections(
    dets_per_frame: List[List[Dict]],
    max_gap: int,
    gate_px: float,
) -> List[List[Tuple[int, Dict]]]:
    """Link per-frame person detections into spatial-temporal tracklets."""
    active: List[List[Tuple[int, Dict]]] = []
    finished: List[List[Tuple[int, Dict]]] = []

    for f, dets in enumerate(dets_per_frame):
        still: List[List[Tuple[int, Dict]]] = []
        for trk in active:
            if f - trk[-1][0] > max_gap:
                finished.append(trk)
            else:
                still.append(trk)
        active = still
        active.sort(key=lambda t: (len(t), t[-1][0]), reverse=True)

        used = [False] * len(dets)
        for trk in active:
            f_last, d_last = trk[-1]
            dt = max(1, f - f_last)
            lx, ly = d_last["foot_xy"]
            best_j = -1
            best_d = gate_px * min(dt, 4)
            for j, d in enumerate(dets):
                if used[j]:
                    continue
                fx, fy = d["foot_xy"]
                dist = math.hypot(fx - lx, (fy - ly) * 0.6)
                if dist <= best_d:
                    best_d = dist
                    best_j = j
            if best_j >= 0:
                used[best_j] = True
                trk.append((f, dets[best_j]))

        for j, d in enumerate(dets):
            if not used[j]:
                active.append([(f, d)])

    finished.extend(active)
    return finished


def _is_occluded_by_near_player(
    fbox: Tuple[float, float, float, float],
    near_fg_boxes: List[Tuple[float, float, float, float]],
    iou_thresh: float = 0.15,
    contain_thresh: float = 0.28,
    foot_x: Optional[float] = None,
    has_upper_kpts: bool = True,
) -> bool:
    """Return True when a far-zone detection overlaps or sits inside a foreground player box."""
    fx1, fy1, fx2, fy2 = fbox
    f_area = max(1.0, (fx2 - fx1) * (fy2 - fy1))
    for nbx1, nby1, nbx2, nby2 in near_fg_boxes:
        pad_x = 0.04 * max(1.0, nbx2 - nbx1)
        pad_y = 0.04 * max(1.0, nby2 - nby1)
        px1, py1, px2, py2 = nbx1 - pad_x, nby1 - pad_y, nbx2 + pad_x, nby2 + pad_y

        ix1 = max(fx1, px1)
        iy1 = max(fy1, py1)
        ix2 = min(fx2, px2)
        iy2 = min(fy2, py2)
        if ix2 <= ix1 or iy2 <= iy1:
            continue
        inter = (ix2 - ix1) * (iy2 - iy1)
        n_area = max(1.0, (px2 - px1) * (py2 - py1))
        iou = inter / max(1.0, f_area + n_area - inter)
        contain = inter / f_area
        if iou >= iou_thresh or contain >= contain_thresh:
            return True
        if (not has_upper_kpts) and foot_x is not None and (px1 <= foot_x <= px2) and contain >= 0.18:
            return True
    return False


def _detections_distinct(da: Dict, db: Dict) -> bool:
    """Check 2D foot separation and box IoU so front/back partners stay distinct while duplicates collapse."""
    min_sep = 0.35 * min(da["box_h"], db["box_h"])
    sep_2d = math.hypot(
        da["foot_xy"][0] - db["foot_xy"][0],
        da["foot_xy"][1] - db["foot_xy"][1],
    )
    if sep_2d < min_sep:
        return False
    if "box_xyxy" in da and "box_xyxy" in db:
        ax1, ay1, ax2, ay2 = da["box_xyxy"]
        bx1, by1, bx2, by2 = db["box_xyxy"]
        ix1, iy1 = max(ax1, bx1), max(ay1, by1)
        ix2, iy2 = min(ax2, bx2), min(ay2, by2)
        if ix2 > ix1 and iy2 > iy1:
            inter = (ix2 - ix1) * (iy2 - iy1)
            area_a = max(1.0, (ax2 - ax1) * (ay2 - ay1))
            area_b = max(1.0, (bx2 - bx1) * (by2 - by1))
            iou = inter / max(1.0, area_a + area_b - inter)
            if iou >= 0.65:
                return False
    return True


def _update_slot_hist(
    slot_hist: Dict[str, Optional[np.ndarray]],
    slot_name: str,
    new_hist: Optional[np.ndarray],
) -> None:
    if new_hist is None:
        return
    prev = slot_hist.get(slot_name)
    if prev is None:
        slot_hist[slot_name] = new_hist.astype(np.float32)
    else:
        blended = (0.88 * prev + 0.12 * new_hist).astype(np.float32)
        if len(blended) == 3:
            slot_hist[slot_name] = blended
        else:
            norm = float(np.linalg.norm(blended))
            if norm > 1e-6:
                slot_hist[slot_name] = (blended / norm).astype(np.float32)


def stitch_court_tracklets(
    tracklets: List[List[Tuple[int, Dict]]],
    fps: float,
    max_gap_s: float = 1.5,
    max_speed_mps: float = 9.0,
) -> List[List[Tuple[int, Dict]]]:
    """
    Stitch fragmented player tracklets across brief occlusions or edge dropouts
    using cost-ordered 1-to-1 matching in calibrated court space + CIELAB Re-ID.
    """
    non_empty = [sorted(trk, key=lambda item: item[0]) for trk in tracklets if trk]
    n_trks = len(non_empty)
    if n_trks <= 1:
        return non_empty

    eff_fps = max(float(fps), 1.0)
    starts = [trk[0][0] for trk in non_empty]
    ends = [trk[-1][0] for trk in non_empty]
    start_m = [trk[0][1].get("raw_court_m", trk[0][1]["court_m"]) for trk in non_empty]
    end_m = [trk[-1][1].get("raw_court_m", trk[-1][1]["court_m"]) for trk in non_empty]

    rep_desc: List[Optional[np.ndarray]] = []
    for trk in non_empty:
        hists = [d["torso_hist"] for _, d in trk if d.get("torso_hist") is not None]
        if hists:
            rep_desc.append(np.median(np.stack(hists, axis=0), axis=0).astype(np.float32))
        else:
            rep_desc.append(None)

    candidates: List[Tuple[float, int, int]] = []
    for i in range(n_trks):
        for j in range(n_trks):
            if i == j:
                continue
            gap_f = starts[j] - ends[i]
            if gap_f <= 0:
                continue
            gap_s = gap_f / eff_fps
            if gap_s > max_gap_s:
                continue
            dist_m = math.hypot(
                start_m[j][0] - end_m[i][0],
                start_m[j][1] - end_m[i][1],
            )
            if (dist_m / max(gap_s, 1e-3)) > max_speed_mps:
                continue
            app_dist = _appearance_distance(rep_desc[i], rep_desc[j])
            if app_dist > 0.45:
                continue
            cost = dist_m + 2.0 * app_dist + 0.5 * gap_s
            candidates.append((cost, i, j))

    candidates.sort(key=lambda item: item[0])
    next_of: Dict[int, int] = {}
    prev_of: Dict[int, int] = {}
    for _, i, j in candidates:
        if i in next_of or j in prev_of:
            continue
        # Guard against cycles
        cur = i
        creates_cycle = False
        while cur in prev_of:
            cur = prev_of[cur]
            if cur == j:
                creates_cycle = True
                break
        if creates_cycle:
            continue
        next_of[i] = j
        prev_of[j] = i

    stitched: List[List[Tuple[int, Dict]]] = []
    for i in range(n_trks):
        if i in prev_of:
            continue
        merged_trk: List[Tuple[int, Dict]] = []
        cur: Optional[int] = i
        while cur is not None:
            merged_trk.extend(non_empty[cur])
            cur = next_of.get(cur)
        stitched.append(merged_trk)

    return stitched


def _parse_slot_anchors(
    player_anchors: Optional[Dict[str, Dict]],
    slot_names: List[str],
    eff_fps: float,
    n_frames: int,
) -> Tuple[int, Dict[str, Dict]]:
    """Extract normalized anchor dict keyed by slot_name and anchor frame index."""
    if not player_anchors or not isinstance(player_anchors, dict):
        return 0, {}
    raw_players = player_anchors.get("players") if "players" in player_anchors else player_anchors
    if not isinstance(raw_players, dict):
        return 0, {}
    seek_sec = player_anchors.get("seek_sec", player_anchors.get("seekSec", 0.0))
    try:
        anchor_f = max(0, min(max(0, n_frames - 1), int(round(float(seek_sec) * eff_fps))))
    except Exception:
        anchor_f = 0

    parsed: Dict[str, Dict] = {}
    for sname in slot_names:
        entry = raw_players.get(sname)
        if not isinstance(entry, dict):
            continue
        cm = entry.get("court_m", entry.get("courtM"))
        fn = entry.get("foot_norm", entry.get("footNorm"))
        tl = entry.get("torso_lab", entry.get("torsoLab"))
        item: Dict = {}
        if isinstance(cm, (list, tuple)) and len(cm) >= 2:
            item["court_m"] = (float(cm[0]), float(cm[1]))
        if isinstance(fn, (list, tuple)) and len(fn) >= 2:
            item["foot_norm"] = (float(fn[0]), float(fn[1]))
        if isinstance(tl, (list, tuple)) and len(tl) >= 3:
            item["torso_lab"] = np.array([float(tl[0]), float(tl[1]), float(tl[2])], dtype=np.float32)
        if item:
            parsed[sname] = item
    return anchor_f, parsed


def _assign_zone_slots(
    tracklets: List[List[Tuple[int, Dict]]],
    slot_names: List[str],
    n_frames: int,
    min_travel_px: float,
    default_positions_m: Dict[str, Tuple[float, float]],
    H_inv: np.ndarray,
    max_interp_gap: int,
    min_std_px: Optional[float] = None,
    fps: float = 30.0,
    player_anchors: Optional[Dict[str, Dict]] = None,
) -> Tuple[List[Dict[str, Dict]], Dict[str, float]]:
    """
    Filter out out-of-court stationary spectators while retaining stationary in-court
    players, assign active players to dedicated slots using 2D spatial prediction +
    CIELAB jersey cues (seeded bidirectionally from user-confirmed player anchors when
    provided), reject single-frame court-space spikes, and smooth contiguous runs.
    """
    k_slots = len(slot_names)
    if not tracklets or k_slots == 0:
        return [{} for _ in range(n_frames)], {}

    eff_fps = max(float(fps), 1.0)
    eff_min_std = min_std_px if min_std_px is not None else 0.28 * min_travel_px
    scored_trks: List[Tuple[bool, bool, float, float, List[Tuple[int, Dict]]]] = []
    for trk in tracklets:
        if len(trk) < 3:
            continue
        xs = np.array([d["foot_xy"][0] for _, d in trk], dtype=np.float64)
        ys = np.array([d["foot_xy"][1] for _, d in trk], dtype=np.float64)
        bhs = np.array([d["box_h"] for _, d in trk], dtype=np.float64)
        raw_cxs = np.array(
            [d.get("raw_court_m", d["court_m"])[0] for _, d in trk], dtype=np.float64
        )
        raw_cys = np.array(
            [d.get("raw_court_m", d["court_m"])[1] for _, d in trk], dtype=np.float64
        )
        span_x = float(np.percentile(xs, 95) - np.percentile(xs, 5))
        span_y = float(np.percentile(ys, 95) - np.percentile(ys, 5))
        travel = math.hypot(span_x, span_y)
        std_xy = math.hypot(float(np.std(xs)), float(np.std(ys)))
        med_bh = float(np.median(bhs))

        med_cx_m = float(np.median(raw_cxs))
        med_cy_m = float(np.median(raw_cys))
        in_court_polygon = (
            0.0 <= med_cx_m <= COURT_WIDTH_M
            and 0.0 <= med_cy_m <= COURT_LENGTH_M
        )

        is_static_spectator = (
            (not in_court_polygon)
            and len(trk) >= 15
            and std_xy < 0.65 * eff_min_std
        )
        is_moving = (travel >= min_travel_px) and (std_xy >= eff_min_std)
        score = (
            len(trk)
            * med_bh
            * (1.0 + std_xy / max(1.0, eff_min_std))
            * (1.0 + travel / 60.0)
        )
        scored_trks.append((is_moving, is_static_spectator, std_xy, score, trk))

    # Reject stationary spectators if we have genuinely moving players
    moving = sorted(
        [item for item in scored_trks if item[0]],
        key=lambda x: x[3],
        reverse=True,
    )
    if len(moving) >= k_slots:
        pool = moving
    else:
        non_static = sorted(
            [item for item in scored_trks if not item[1]],
            key=lambda x: (x[2], x[3]),
            reverse=True,
        )
        pool = non_static if non_static else sorted(
            scored_trks, key=lambda x: (x[2], x[3]), reverse=True
        )

    # Pool valid per-frame detections from non-spectator tracklets
    valid_per_frame: List[List[Dict]] = [[] for _ in range(n_frames)]
    allowed_set = {id(item[4]) for item in pool[: max(k_slots * 3, 6)]}
    for trk in tracklets:
        if id(trk) not in allowed_set:
            continue
        for f, d in trk:
            valid_per_frame[f].append(d)

    # Initialize 2D slot anchors, velocities, and jersey templates (user anchors or earliest clear frame)
    slot_last_xy: Dict[str, Tuple[float, float]] = {}
    slot_vel: Dict[str, Tuple[float, float]] = {s: (0.0, 0.0) for s in slot_names}
    slot_last_seen: Dict[str, int] = {s: -1 for s in slot_names}
    slot_hist: Dict[str, Optional[np.ndarray]] = {s: None for s in slot_names}

    anchor_f, parsed_anchors = _parse_slot_anchors(player_anchors, slot_names, eff_fps, n_frames)
    init_frame_idx = 0
    init_done = False

    if parsed_anchors:
        max_probe = int(round(1.5 * eff_fps))
        probe_order: List[int] = []
        for delta in range(0, max_probe + 1):
            if 0 <= anchor_f + delta < n_frames:
                probe_order.append(anchor_f + delta)
            if delta > 0 and 0 <= anchor_f - delta < n_frames:
                probe_order.append(anchor_f - delta)

        def _anchor_det_cost(sname: str, det: Dict) -> float:
            anc = parsed_anchors.get(sname)
            if not anc:
                return 0.5
            cost = 0.0
            if "court_m" in anc:
                dm = det.get("raw_court_m", det["court_m"])
                cost += math.hypot(dm[0] - anc["court_m"][0], dm[1] - anc["court_m"][1])
            elif "foot_norm" in anc:
                p_img = project_to_image(H_inv, det["court_m"][0], det["court_m"][1])
                if p_img is not None:
                    cost += math.hypot(det["foot_xy"][0] - p_img[0], det["foot_xy"][1] - p_img[1]) / max(40.0, float(det["box_h"]))
            if "torso_lab" in anc and det.get("torso_hist") is not None:
                cost += 2.2 * _appearance_distance(det.get("torso_hist"), anc["torso_lab"])
            return cost

        for f_idx in probe_order:
            f_dets = valid_per_frame[f_idx]
            if not f_dets:
                continue
            sorted_c = sorted(f_dets, key=lambda d: d["conf"], reverse=True)
            if k_slots == 1:
                best_d = min(sorted_c, key=lambda d: _anchor_det_cost(slot_names[0], d))
                s0 = slot_names[0]
                slot_last_xy[s0] = best_d["foot_xy"]
                slot_last_seen[s0] = f_idx
                slot_hist[s0] = best_d.get("torso_hist") if best_d.get("torso_hist") is not None else parsed_anchors.get(s0, {}).get("torso_lab")
                init_frame_idx = f_idx
                init_done = True
                break
            elif len(sorted_c) >= 2:
                best_pair: Optional[Tuple[Dict, Dict]] = None
                best_cost = float("inf")
                s0, s1 = slot_names[0], slot_names[1]
                for i in range(len(sorted_c)):
                    for j in range(i + 1, len(sorted_c)):
                        da, db = sorted_c[i], sorted_c[j]
                        if not _detections_distinct(da, db):
                            continue
                        c_dir = _anchor_det_cost(s0, da) + _anchor_det_cost(s1, db)
                        c_swp = _anchor_det_cost(s0, db) + _anchor_det_cost(s1, da)
                        if c_dir <= c_swp and c_dir < best_cost:
                            best_cost = c_dir
                            best_pair = (da, db)
                        elif c_swp < c_dir and c_swp < best_cost:
                            best_cost = c_swp
                            best_pair = (db, da)
                if best_pair is not None:
                    for sname, det in zip(slot_names, best_pair):
                        slot_last_xy[sname] = det["foot_xy"]
                        slot_last_seen[sname] = f_idx
                        slot_hist[sname] = det.get("torso_hist") if det.get("torso_hist") is not None else parsed_anchors.get(sname, {}).get("torso_lab")
                    init_frame_idx = f_idx
                    init_done = True
                    break

        if not init_done:
            # Project user-supplied court_m anchors directly as starting positions
            for sname in slot_names:
                anc = parsed_anchors.get(sname)
                if anc and "court_m" in anc:
                    p_img = project_to_image(H_inv, anc["court_m"][0], anc["court_m"][1])
                    if p_img is not None:
                        slot_last_xy[sname] = p_img
                        slot_last_seen[sname] = anchor_f
                        slot_hist[sname] = anc.get("torso_lab")
                        init_done = True
            if init_done:
                init_frame_idx = anchor_f
                for sname in slot_names:
                    if sname not in slot_last_xy:
                        def_m = default_positions_m[sname]
                        p_img = project_to_image(H_inv, def_m[0], def_m[1])
                        slot_last_xy[sname] = p_img if p_img else (960.0, 540.0)

    if not init_done:
        for f_idx, f_dets in enumerate(valid_per_frame):
            if not f_dets:
                continue
            sorted_c = sorted(f_dets, key=lambda d: d["conf"], reverse=True)
            if k_slots == 1:
                d0 = sorted_c[0]
                slot_last_xy[slot_names[0]] = d0["foot_xy"]
                slot_last_seen[slot_names[0]] = f_idx
                slot_hist[slot_names[0]] = d0.get("torso_hist")
                init_frame_idx = f_idx
                init_done = True
                break
            if len(sorted_c) >= 2:
                chosen_pair: Optional[Tuple[Dict, Dict]] = None
                for i in range(len(sorted_c)):
                    for j in range(i + 1, len(sorted_c)):
                        if _detections_distinct(sorted_c[i], sorted_c[j]):
                            chosen_pair = (sorted_c[i], sorted_c[j])
                            break
                    if chosen_pair is not None:
                        break
                if chosen_pair is not None:
                    ordered = sorted(chosen_pair, key=lambda d: d["foot_xy"][0])
                    for sname, det in zip(slot_names, ordered):
                        slot_last_xy[sname] = det["foot_xy"]
                        slot_last_seen[sname] = f_idx
                        slot_hist[sname] = det.get("torso_hist")
                    init_frame_idx = f_idx
                    init_done = True
                    break

    if not init_done:
        all_xs = sorted(d["foot_xy"][0] for f_dets in valid_per_frame for d in f_dets)
        all_ys = [d["foot_xy"][1] for f_dets in valid_per_frame for d in f_dets]
        med_y = float(np.median(all_ys)) if all_ys else 540.0
        if all_xs:
            for idx, sname in enumerate(slot_names):
                q = (idx + 0.5) / float(k_slots)
                slot_last_xy[sname] = (float(np.quantile(all_xs, q)), med_y)
        else:
            for sname in slot_names:
                def_m = default_positions_m[sname]
                p_img = project_to_image(H_inv, def_m[0], def_m[1])
                slot_last_xy[sname] = p_img if p_img else (960.0, 540.0)

    init_xy_snap = dict(slot_last_xy)
    init_seen_snap = dict(slot_last_seen)
    init_hist_snap = {
        s: (h.copy() if h is not None else None) for s, h in slot_hist.items()
    }

    def _slot_cost(sname: str, det: Dict, frame_idx: int) -> float:
        last_f = slot_last_seen[sname]
        dt_s = abs(frame_idx - last_f) if last_f >= 0 else 1
        dt_s = max(1, dt_s)
        vx, vy = slot_vel[sname]
        pred_x = slot_last_xy[sname][0] + vx * min(dt_s, 6)
        pred_y = slot_last_xy[sname][1] + vy * min(dt_s, 6)
        spatial_norm = math.hypot(
            det["foot_xy"][0] - pred_x,
            det["foot_xy"][1] - pred_y,
        ) / max(40.0, float(det["box_h"]))
        app_dist = _appearance_distance(det.get("torso_hist"), slot_hist.get(sname))
        return spatial_norm + 2.8 * app_dist

    def _record_match(sname: str, det: Dict, frame_idx: int, update_hist: bool) -> None:
        raw_slot_frames[frame_idx][sname] = det
        prev_xy = slot_last_xy[sname]
        prev_f = slot_last_seen[sname]
        new_xy = det["foot_xy"]
        if prev_f >= 0 and frame_idx != prev_f:
            dt = float(abs(frame_idx - prev_f))
            if dt <= 8.0:
                inst_vx = (new_xy[0] - prev_xy[0]) / dt
                inst_vy = (new_xy[1] - prev_xy[1]) / dt
                old_vx, old_vy = slot_vel[sname]
                slot_vel[sname] = (0.4 * inst_vx + 0.6 * old_vx, 0.4 * inst_vy + 0.6 * old_vy)
            else:
                slot_vel[sname] = (0.0, 0.0)
        slot_last_xy[sname] = (0.20 * prev_xy[0] + 0.80 * new_xy[0], 0.20 * prev_xy[1] + 0.80 * new_xy[1])
        slot_last_seen[sname] = frame_idx
        if update_hist:
            _update_slot_hist(slot_hist, sname, det.get("torso_hist"))

    def _step_frame(f: int) -> None:
        cands = sorted(valid_per_frame[f], key=lambda d: d["conf"], reverse=True)[: k_slots + 2]
        if not cands:
            return
        if k_slots == 1:
            best = min(cands, key=lambda d: _slot_cost(slot_names[0], d, f))
            _record_match(slot_names[0], best, f, update_hist=True)
        elif len(cands) == 1:
            d0 = cands[0]
            best_s = min(slot_names, key=lambda s: _slot_cost(s, d0, f))
            hist_ok = (
                slot_hist.get(best_s) is None
                or d0.get("torso_hist") is None
                or _appearance_distance(d0.get("torso_hist"), slot_hist.get(best_s)) <= 0.45
            )
            _record_match(best_s, d0, f, update_hist=hist_ok)
        else:
            s0, s1 = slot_names[0], slot_names[1]
            best_pair_cost = float("inf")
            best_assignment: Optional[Tuple[Dict, Dict]] = None

            for i in range(len(cands)):
                for j in range(i + 1, len(cands)):
                    da, db = cands[i], cands[j]
                    if not _detections_distinct(da, db):
                        continue
                    c_direct = _slot_cost(s0, da, f) + _slot_cost(s1, db, f)
                    c_swap = _slot_cost(s0, db, f) + _slot_cost(s1, da, f)
                    if c_direct <= c_swap and c_direct < best_pair_cost:
                        best_pair_cost = c_direct
                        best_assignment = (da, db)
                    elif c_swap < c_direct and c_swap < best_pair_cost:
                        best_pair_cost = c_swap
                        best_assignment = (db, da)

            if best_assignment is None:
                d_a = cands[0]
                best_s = min(slot_names, key=lambda s: _slot_cost(s, d_a, f))
                hist_ok = (
                    slot_hist.get(best_s) is None
                    or d_a.get("torso_hist") is None
                    or _appearance_distance(d_a.get("torso_hist"), slot_hist.get(best_s)) <= 0.45
                )
                _record_match(best_s, d_a, f, update_hist=hist_ok)
            else:
                d_s0, d_s1 = best_assignment
                sep = math.hypot(
                    d_s0["foot_xy"][0] - d_s1["foot_xy"][0],
                    d_s0["foot_xy"][1] - d_s1["foot_xy"][1],
                )
                well_separated = sep >= 0.60 * max(d_s0["box_h"], d_s1["box_h"])
                _record_match(s0, d_s0, f, update_hist=well_separated)
                _record_match(s1, d_s1, f, update_hist=well_separated)

    raw_slot_frames: List[Dict[str, Dict]] = [{} for _ in range(n_frames)]
    for f in range(init_frame_idx, n_frames):
        _step_frame(f)
    if init_frame_idx > 0:
        slot_last_xy = dict(init_xy_snap)
        slot_vel = {s: (0.0, 0.0) for s in slot_names}
        slot_last_seen = dict(init_seen_snap)
        slot_hist = {
            s: (h.copy() if h is not None else None) for s, h in init_hist_snap.items()
        }
        for f in range(init_frame_idx - 1, -1, -1):
            _step_frame(f)

    # Reject spikes, smooth contiguous observed runs with odd centered rolling mean, and fill short gaps
    out_frames: List[Dict[str, Dict]] = [{} for _ in range(n_frames)]
    distances_m: Dict[str, float] = {}
    roll_win = max(1, int(round(0.25 * eff_fps)))
    if roll_win % 2 == 0:
        roll_win += 1
    half_w = roll_win // 2
    hold_max = min(12, max(1, int(round(0.5 * eff_fps))))

    for sname in slot_names:
        seen_f = [f for f in range(n_frames) if sname in raw_slot_frames[f]]
        if not seen_f:
            continue

        obs_entries: Dict[int, Dict] = {}
        for f in seen_f:
            d_copy = dict(raw_slot_frames[f][sname])
            raw_m = d_copy.get("raw_court_m", d_copy["court_m"])
            d_copy["raw_court_m"] = (float(raw_m[0]), float(raw_m[1]))
            if "head_xy" not in d_copy:
                fx_0, fy_0 = d_copy["foot_xy"]
                d_copy["head_xy"] = (float(fx_0), float(fy_0) - float(d_copy.get("box_h", 120.0)))
            d_copy["head_px"] = (int(round(d_copy["head_xy"][0])), int(round(d_copy["head_xy"][1])))
            d_copy["observed"] = True
            obs_entries[f] = d_copy

        # Two-sided neighbor court-space speed spike rejection (max_speed_mps = 12.0 m/s)
        if len(seen_f) >= 3:
            spike_frames = set()
            for idx_k in range(1, len(seen_f) - 1):
                f_prev, f_cur, f_next = seen_f[idx_k - 1], seen_f[idx_k], seen_f[idx_k + 1]
                mp = obs_entries[f_prev]["raw_court_m"]
                mc = obs_entries[f_cur]["raw_court_m"]
                mn = obs_entries[f_next]["raw_court_m"]
                dt1 = max(1, f_cur - f_prev) / eff_fps
                dt2 = max(1, f_next - f_cur) / eff_fps
                sp1 = math.hypot(mc[0] - mp[0], mc[1] - mp[1]) / dt1
                sp2 = math.hypot(mn[0] - mc[0], mn[1] - mc[1]) / dt2
                if sp1 > 12.0 and sp2 > 12.0:
                    spike_frames.add(f_cur)
            if spike_frames:
                for sf in spike_frames:
                    obs_entries.pop(sf, None)
                seen_f = [f for f in seen_f if f not in spike_frames]
                if not seen_f:
                    continue

        # Partition observed frames into contiguous runs and apply odd centered rolling mean
        runs: List[List[int]] = []
        for f in seen_f:
            if not runs or f != runs[-1][-1] + 1:
                runs.append([f])
            else:
                runs[-1].append(f)

        filled: Dict[int, Dict] = {}
        for run in runs:
            r_len = len(run)
            rmx = np.array([obs_entries[f]["raw_court_m"][0] for f in run], dtype=np.float64)
            rmy = np.array([obs_entries[f]["raw_court_m"][1] for f in run], dtype=np.float64)
            rfx = np.array([obs_entries[f]["foot_xy"][0] for f in run], dtype=np.float64)
            rfy = np.array([obs_entries[f]["foot_xy"][1] for f in run], dtype=np.float64)
            rhx = np.array([obs_entries[f]["head_xy"][0] for f in run], dtype=np.float64)
            rhy = np.array([obs_entries[f]["head_xy"][1] for f in run], dtype=np.float64)
            for idx_r, f in enumerate(run):
                lo = max(0, idx_r - half_w)
                hi = min(r_len, idx_r + half_w + 1)
                sm_mx = float(np.mean(rmx[lo:hi]))
                sm_my = float(np.mean(rmy[lo:hi]))
                sm_fx = float(np.mean(rfx[lo:hi]))
                sm_fy = float(np.mean(rfy[lo:hi]))
                sm_hx = float(np.mean(rhx[lo:hi]))
                sm_hy = float(np.mean(rhy[lo:hi]))
                d_out = dict(obs_entries[f])
                d_out["raw_court_m"] = (sm_mx, sm_my)
                d_out["court_m"] = (
                    max(0.05, min(COURT_WIDTH_M - 0.05, sm_mx)),
                    max(0.05, min(COURT_LENGTH_M - 0.05, sm_my)),
                )
                d_out["foot_xy"] = (sm_fx, sm_fy)
                d_out["foot_px"] = (int(round(sm_fx)), int(round(sm_fy)))
                d_out["head_xy"] = (sm_hx, sm_hy)
                d_out["head_px"] = (int(round(sm_hx)), int(round(sm_hy)))
                d_out["observed"] = True
                filled[f] = d_out

        first_f, last_f = seen_f[0], seen_f[-1]
        if 0 < first_f <= hold_max:
            d_first = filled[first_f]
            for fk in range(0, first_f):
                hold_d = dict(d_first)
                hold_d["swing_px"] = 0.0
                hold_d["observed"] = False
                filled[fk] = hold_d
        if 0 < (n_frames - 1 - last_f) <= hold_max:
            d_last = filled[last_f]
            for fk in range(last_f + 1, n_frames):
                hold_d = dict(d_last)
                hold_d["swing_px"] = 0.0
                hold_d["observed"] = False
                filled[fk] = hold_d

        for idx_s in range(len(seen_f) - 1):
            f0, f1 = seen_f[idx_s], seen_f[idx_s + 1]
            gap = f1 - f0 - 1
            if 1 <= gap <= max_interp_gap:
                d0, d1 = filled[f0], filled[f1]
                for fk in range(f0 + 1, f1):
                    u = (fk - f0) / float(f1 - f0)
                    fx = d0["foot_xy"][0] + u * (d1["foot_xy"][0] - d0["foot_xy"][0])
                    fy = d0["foot_xy"][1] + u * (d1["foot_xy"][1] - d0["foot_xy"][1])
                    hx = d0["head_xy"][0] + u * (d1["head_xy"][0] - d0["head_xy"][0])
                    hy = d0["head_xy"][1] + u * (d1["head_xy"][1] - d0["head_xy"][1])
                    mx = d0["court_m"][0] + u * (d1["court_m"][0] - d0["court_m"][0])
                    my = d0["court_m"][1] + u * (d1["court_m"][1] - d0["court_m"][1])
                    bh = d0["box_h"] + u * (d1["box_h"] - d0["box_h"])
                    ref_d = d0 if u < 0.5 else d1
                    interp_entry = {
                        "foot_px": (int(round(fx)), int(round(fy))),
                        "foot_xy": (fx, fy),
                        "head_px": (int(round(hx)), int(round(hy))),
                        "head_xy": (hx, hy),
                        "court_m": (
                            max(0.05, min(COURT_WIDTH_M - 0.05, mx)),
                            max(0.05, min(COURT_LENGTH_M - 0.05, my)),
                        ),
                        "box_h": bh,
                        "racket_pts_px": ref_d["racket_pts_px"],
                        "racket_box_px": ref_d["racket_box_px"],
                        "swing_px": 0.0,
                        "observed": False,
                    }
                    if "pose_landmarks" in ref_d:
                        interp_entry["pose_landmarks"] = ref_d["pose_landmarks"]
                    filled[fk] = interp_entry

        prev_m: Optional[Tuple[float, float]] = None
        for f in sorted(filled.keys()):
            d = filled[f]
            cur_m = d["court_m"]
            if prev_m is not None:
                step = math.hypot(cur_m[0] - prev_m[0], cur_m[1] - prev_m[1])
                if step < 1.1:
                    distances_m[sname] = distances_m.get(sname, 0.0) + step
            prev_m = cur_m
            out_frames[f][sname] = d

    return out_frames, distances_m


def _is_valid_far_court_detection(
    foot_x: float,
    foot_y: float,
    box_h: float,
    H: np.ndarray,
    f_px: float,
    z_far_m: float,
    far_floor_y: float,
    net_floor_y: float,
    frame_h: int,
) -> Optional[Tuple[float, float]]:
    """
    Validate a far-court player detection via homography projection and pinhole height,
    rejecting players on adjacent background courts behind the far baseline while keeping
    diagonal far-court players near the net (scale-calibrated for portrait & landscape).
    """
    h_at_far = 1.65 * pinhole_ppm_at_y(f_px, z_far_m, 0.0)
    h_at_net = 1.65 * pinhole_ppm_at_y(f_px, z_far_m, NET_Y_M)
    top_tol = max(10.0, 0.22 * h_at_far)
    bot_tol = max(14.0, 0.25 * h_at_net)
    if foot_y < far_floor_y - top_tol or foot_y > net_floor_y + bot_tol:
        return None
    mapped = project_to_court_safe(H, foot_x, foot_y)
    if mapped is None:
        return None
    mx, my = mapped
    if not (-0.45 <= mx <= COURT_WIDTH_M + 0.45 and -0.45 <= my <= NET_Y_M + 0.35):
        return None
    cy_m = max(0.0, min(NET_Y_M, my))
    exp_bh = 1.65 * pinhole_ppm_at_y(f_px, z_far_m, cy_m)
    min_bh = max(20.0, 0.44 * exp_bh)
    max_bh = max(min_bh + 24.0, 1.50 * exp_bh)
    if not (min_bh <= box_h <= max_bh):
        return None
    return (mx, my)


def track_court_players_two_zone(
    video_path: Path,
    pose_model: YOLO,
    H: np.ndarray,
    H_inv: np.ndarray,
    match_format: str,
    fps: float,
    width: int,
    height: int,
    progress_callback: Optional[Callable[[float], None]] = None,
    player_anchors: Optional[Dict[str, Dict]] = None,
) -> Tuple[List[Dict[str, Dict]], Dict[str, float]]:
    """
    Track all on-court players by separating Near foreground players (P1, P2)
    from zoomed Far-court players behind the net (P3, P4 in doubles; P2 in singles),
    using pinhole scale gating, near-court boundary guards, jersey appearance cues,
    and optional user-confirmed calibration-frame anchors.
    """
    near_crop = build_player_crop_bbox(H_inv, width, height)
    nx0, ny0, nx1, ny1 = near_crop

    far_l = project_to_image(H_inv, 0.0, 0.0) or (width * 0.35, height * 0.75)
    far_r = project_to_image(H_inv, COURT_WIDTH_M, 0.0) or (width * 0.65, height * 0.75)
    net_l = project_to_image(H_inv, 0.0, NET_Y_M) or (width * 0.28, height * 0.77)
    net_r = project_to_image(H_inv, COURT_WIDTH_M, NET_Y_M) or (width * 0.72, height * 0.77)

    far_floor_y = 0.5 * (far_l[1] + far_r[1])
    net_floor_y = 0.5 * (net_l[1] + net_r[1])
    mid_w = max(80.0, net_r[0] - net_l[0])

    f_px, z_far_m = calibrate_camera_pinhole(H_inv, width)
    h_at_far = 1.65 * pinhole_ppm_at_y(f_px, z_far_m, 0.0)
    h_at_net = 1.65 * pinhole_ppm_at_y(f_px, z_far_m, NET_Y_M)

    # High-zoom crop around the far court behind the net (scaled by pinhole player height)
    fx0 = max(0, int(math.floor(min(far_l[0], net_l[0]) - 0.04 * mid_w)))
    fx1 = min(width, int(math.ceil(max(far_r[0], net_r[0]) + 0.04 * mid_w)))
    fy0 = max(0, int(math.floor(far_floor_y - max(1.65 * h_at_net, 0.10 * height))))
    fy1 = min(height, int(math.ceil(net_floor_y + max(0.28 * h_at_net, 0.02 * height))))
    use_far_zoom = (fx1 - fx0 >= 80) and (fy1 - fy0 >= 64)

    near_dets_all: List[List[Dict]] = []
    far_dets_all: List[List[Dict]] = []

    cap = cv2.VideoCapture(str(video_path))
    total_frames_est = max(1, int(cap.get(cv2.CAP_PROP_FRAME_COUNT)) or 0)
    last_near_grounded_y = net_floor_y + max(12.0, 0.18 * h_at_net)

    while True:
        ret, frame = cap.read()
        if not ret:
            break

        # 1) Near-court foreground detection
        ncrop = frame[ny0:ny1, nx0:nx1]
        res_near = pose_model.predict(
            ncrop, classes=[0], conf=0.20, imgsz=960, verbose=False
        )
        near_frame: List[Dict] = []
        near_fg_boxes: List[Tuple[float, float, float, float]] = []

        if res_near and res_near[0].boxes is not None:
            boxes = res_near[0].boxes.xyxy.cpu().numpy()
            confs = res_near[0].boxes.conf.cpu().numpy()
            kxy_all = (
                res_near[0].keypoints.xy.cpu().numpy()
                if res_near[0].keypoints is not None
                else None
            )
            kcf_all = (
                res_near[0].keypoints.conf.cpu().numpy()
                if res_near[0].keypoints is not None and res_near[0].keypoints.conf is not None
                else None
            )

            min_near_bh = max(36.0, 0.72 * h_at_net)
            min_jump_bh = max(48.0, 0.92 * h_at_net)
            near_top_margin = max(10.0, 0.16 * h_at_net)

            for i, (b_loc, c_val) in enumerate(zip(boxes, confs)):
                box = b_loc.copy()
                box[0] += nx0
                box[1] += ny0
                box[2] += nx0
                box[3] += ny0
                bh = float(box[3] - box[1])
                if bh < min_near_bh:
                    continue

                k_xy = None
                if kxy_all is not None:
                    k_xy = kxy_all[i].copy()
                    k_xy[:, 0] += nx0
                    k_xy[:, 1] += ny0
                k_cf = kcf_all[i] if kcf_all is not None else None

                foot_x, foot_y, racket_pts, racket_box = _extract_player_geometry(
                    box, k_xy, k_cf
                )
                head_x, head_y = _extract_head_point(box, k_xy, k_cf)

                # Collect foreground near-sized boxes before sideline filtering so wide/jumping players mask far detections
                if foot_y >= net_floor_y - 0.52 * bh:
                    near_fg_boxes.append((float(box[0]), float(box[1]), float(box[2]), float(box[3])))

                # Strict near-court gate: prevent near slots from ever jumping across the net
                mapped_raw = project_to_court_safe(H, foot_x, foot_y)
                is_grounded_near = (
                    foot_y >= net_floor_y - near_top_margin
                    and mapped_raw is not None
                    and mapped_raw[1] >= NET_Y_M - 0.35
                )
                is_jumping_near = (
                    bh >= min_jump_bh
                    and foot_y >= net_floor_y - 0.48 * bh
                )
                if not (is_grounded_near or is_jumping_near):
                    continue

                # Project to near-court meters (holding grounded floor Y if player jumps)
                eff_foot_y = foot_y
                if foot_y < net_floor_y:
                    eff_foot_y = max(
                        last_near_grounded_y,
                        min(float(height), max(foot_y + 0.25 * bh, net_floor_y + 0.12 * h_at_net)),
                    )
                mapped = project_to_court_safe(H, foot_x, eff_foot_y)
                if mapped is None:
                    continue

                # Compute accurate horizontal cx_m from sidelines at eff_foot_y
                cy_m = max(NET_Y_M + 0.25, min(COURT_LENGTH_M - 0.05, mapped[1]))
                p_sl_l = project_to_image(H_inv, 0.0, cy_m)
                p_sl_r = project_to_image(H_inv, COURT_WIDTH_M, cy_m)
                if p_sl_l and p_sl_r and (p_sl_r[0] - p_sl_l[0]) > 40.0:
                    cx_m = COURT_WIDTH_M * (foot_x - p_sl_l[0]) / (p_sl_r[0] - p_sl_l[0])
                else:
                    cx_m = mapped[0]

                if not (-1.20 <= cx_m <= COURT_WIDTH_M + 1.20):
                    continue

                if foot_y >= net_floor_y - 4.0:
                    last_near_grounded_y = 0.8 * last_near_grounded_y + 0.2 * foot_y

                pose_lm = _extract_pose_landmarks(box, k_xy, k_cf)
                torso_hist = _extract_torso_descriptor(frame, box, k_xy, k_cf)

                near_frame.append(
                    {
                        "foot_px": (int(round(foot_x)), int(round(eff_foot_y))),
                        "foot_xy": (foot_x, eff_foot_y),
                        "head_px": (int(round(head_x)), int(round(head_y))),
                        "head_xy": (head_x, head_y),
                        "raw_court_m": (float(cx_m), float(cy_m)),
                        "court_m": (max(0.05, min(COURT_WIDTH_M - 0.05, cx_m)), cy_m),
                        "box_h": bh,
                        "box_xyxy": (float(box[0]), float(box[1]), float(box[2]), float(box[3])),
                        "conf": float(c_val),
                        "racket_pts_px": racket_pts,
                        "racket_box_px": racket_box,
                        "pose_landmarks": pose_lm,
                        "torso_hist": torso_hist,
                    }
                )

        near_dets_all.append(near_frame)

        # 2) Far-court zoomed detection (opponents behind the net)
        far_frame: List[Dict] = []
        if use_far_zoom:
            fcrop = frame[fy0:fy1, fx0:fx1]
            res_far = pose_model.predict(
                fcrop, classes=[0], conf=0.10, imgsz=640, verbose=False
            )
            if res_far and res_far[0].boxes is not None:
                fboxes = res_far[0].boxes.xyxy.cpu().numpy()
                fconfs = res_far[0].boxes.conf.cpu().numpy()
                fkxy = (
                    res_far[0].keypoints.xy.cpu().numpy()
                    if res_far[0].keypoints is not None
                    else None
                )
                fkcf = (
                    res_far[0].keypoints.conf.cpu().numpy()
                    if res_far[0].keypoints is not None and res_far[0].keypoints.conf is not None
                    else None
                )

                for i, (fb_loc, fc_val) in enumerate(zip(fboxes, fconfs)):
                    fbox = fb_loc.copy()
                    fbox[0] += fx0
                    fbox[1] += fy0
                    fbox[2] += fx0
                    fbox[3] += fy0
                    fbh = float(fbox[3] - fbox[1])

                    fk_xy = None
                    if fkxy is not None:
                        fk_xy = fkxy[i].copy()
                        fk_xy[:, 0] += fx0
                        fk_xy[:, 1] += fy0
                    fk_cf = fkcf[i] if fkcf is not None else None

                    foot_x, foot_y, racket_pts, racket_box = _extract_player_geometry(
                        fbox, fk_xy, fk_cf
                    )
                    head_x, head_y = _extract_head_point(fbox, fk_xy, fk_cf)

                    mapped_far = _is_valid_far_court_detection(
                        foot_x,
                        foot_y,
                        fbh,
                        H,
                        f_px,
                        z_far_m,
                        far_floor_y,
                        net_floor_y,
                        height,
                    )
                    if mapped_far is None:
                        continue

                    # Secondary bottom-edge truncation guard for foreground torso slices
                    if fy1 < height and float(fbox[3]) >= fy1 - 2.0 and foot_y > net_floor_y + max(8.0, 0.14 * h_at_net):
                        continue

                    pose_lm = _extract_pose_landmarks(fbox, fk_xy, fk_cf)

                    # Ignore detections overlapping or contained inside an occluding foreground near player
                    if _is_occluded_by_near_player(
                        (float(fbox[0]), float(fbox[1]), float(fbox[2]), float(fbox[3])),
                        near_fg_boxes,
                        foot_x=foot_x,
                        has_upper_kpts=bool(pose_lm["has_upper_kpts"] > 0.5),
                    ):
                        continue

                    # Fuse homography depth with floor-Y/pinhole-height depth for stable far-court positioning
                    mapped_cy = max(0.2, min(NET_Y_M - 0.2, mapped_far[1]))
                    y_span = max(8.0, net_floor_y - far_floor_y + 10.0)
                    y_ratio = max(0.0, min(1.0, (foot_y - (far_floor_y - 6.0)) / y_span))
                    h_ratio = max(
                        0.0,
                        min(1.0, (fbh - 0.85 * h_at_far) / max(12.0, h_at_net - 0.85 * h_at_far)),
                    )
                    est_cy = 0.9 + (0.45 * y_ratio + 0.55 * h_ratio) * 5.0
                    cy_m = max(0.2, min(NET_Y_M - 0.2, 0.55 * mapped_cy + 0.45 * est_cy))

                    p_sl_l = project_to_image(H_inv, 0.0, cy_m)
                    p_sl_r = project_to_image(H_inv, COURT_WIDTH_M, cy_m)
                    if p_sl_l and p_sl_r and (p_sl_r[0] - p_sl_l[0]) > 35.0:
                        raw_cx_m = COURT_WIDTH_M * (foot_x - p_sl_l[0]) / (p_sl_r[0] - p_sl_l[0])
                    else:
                        raw_cx_m = mapped_far[0]
                    cx_m = max(0.15, min(COURT_WIDTH_M - 0.15, raw_cx_m))

                    torso_hist = _extract_torso_descriptor(frame, fbox, fk_xy, fk_cf)

                    far_frame.append(
                        {
                            "foot_px": (int(round(foot_x)), int(round(foot_y))),
                            "foot_xy": (foot_x, foot_y),
                            "head_px": (int(round(head_x)), int(round(head_y))),
                            "head_xy": (head_x, head_y),
                            "raw_court_m": (float(raw_cx_m), float(cy_m)),
                            "court_m": (cx_m, cy_m),
                            "box_h": fbh,
                            "box_xyxy": (float(fbox[0]), float(fbox[1]), float(fbox[2]), float(fbox[3])),
                            "conf": float(fc_val),
                            "racket_pts_px": racket_pts,
                            "racket_box_px": racket_box,
                            "pose_landmarks": pose_lm,
                            "torso_hist": torso_hist,
                        }
                    )

        far_dets_all.append(far_frame)
        if progress_callback is not None and len(near_dets_all) % 10 == 0:
            progress_callback(min(0.99, float(len(near_dets_all)) / float(total_frames_est)))

    cap.release()
    if progress_callback is not None:
        progress_callback(1.0)
    n_frames = len(near_dets_all)

    near_slots = ["P1"] if match_format == "singles" else ["P1", "P2"]
    far_slots = ["P2"] if match_format == "singles" else ["P3", "P4"]

    defaults_m = {
        "P1": (1.6, 10.4) if match_format == "doubles" else (3.05, 10.4),
        "P2": (4.5, 10.4) if match_format == "doubles" else (3.05, 3.0),
        "P3": (1.6, 3.0),
        "P4": (4.5, 3.0),
    }

    near_trks = _link_zone_detections(
        near_dets_all, max_gap=max(6, int(round(fps * 0.5))), gate_px=0.09 * width
    )
    far_trks = _link_zone_detections(
        far_dets_all, max_gap=max(8, int(round(fps * 0.7))), gate_px=0.05 * width
    )
    near_trks = stitch_court_tracklets(near_trks, fps=fps, max_gap_s=1.5, max_speed_mps=9.0)
    far_trks = stitch_court_tracklets(far_trks, fps=fps, max_gap_s=1.5, max_speed_mps=9.0)

    near_frames, near_dist = _assign_zone_slots(
        near_trks,
        near_slots,
        n_frames,
        min_travel_px=0.032 * width,
        default_positions_m=defaults_m,
        H_inv=H_inv,
        max_interp_gap=max(10, int(round(fps * 0.8))),
        min_std_px=0.0085 * width,
        fps=fps,
        player_anchors=player_anchors,
    )
    far_frames, far_dist = _assign_zone_slots(
        far_trks,
        far_slots,
        n_frames,
        min_travel_px=0.010 * width,
        default_positions_m=defaults_m,
        H_inv=H_inv,
        max_interp_gap=max(15, int(round(fps * 1.6))),
        min_std_px=0.0028 * width,
        fps=fps,
        player_anchors=player_anchors,
    )

    merged_frames: List[Dict[str, Dict]] = []
    for f in range(n_frames):
         combined = {}
         combined.update(near_frames[f])
         combined.update(far_frames[f])
         merged_frames.append(combined)

    # Compute per-frame wrist/racket swing speed for hit confirmation (observed frames only)
    prev_racket: Dict[str, Tuple[float, float]] = {}
    for f in range(n_frames):
        for lbl, pdata in merged_frames[f].items():
            if not pdata.get("observed", True):
                pdata["swing_px"] = 0.0
                continue
            rpts = pdata["racket_pts_px"]
            cur_r = rpts[-1] if rpts else (float(pdata["foot_px"][0]), float(pdata["foot_px"][1]))
            if lbl in prev_racket:
                pdata["swing_px"] = math.hypot(cur_r[0] - prev_racket[lbl][0], cur_r[1] - prev_racket[lbl][1])
            else:
                pdata["swing_px"] = 0.0
            prev_racket[lbl] = cur_r

    distances_m = {**near_dist, **far_dist}
    return merged_frames, distances_m


# ---------------------------------------------------------------------------
# Multi-Signal Rally Shot Engine & Pinhole Dynamic km/h Speed
# ---------------------------------------------------------------------------

def _classify_hit_player_and_side(
    px: float,
    py: float,
    vy_out: float,
    frame_players: List[Dict[str, Dict]],
    frame_idx: int,
    match_format: str,
    far_corridor_x: Tuple[float, float],
    frame_h: int,
    forced_side: Optional[str] = None,
) -> Tuple[str, str]:
    """Identify hitting player (P1..P4) and court side ('NEAR' or 'FAR')."""
    near_labels = {"P1"} if match_format == "singles" else {"P1", "P2"}
    far_labels = {"P2"} if match_format == "singles" else {"P3", "P4"}

    best_near = ("P1", float("inf"))
    best_far = ("P2" if match_format == "singles" else "P3", float("inf"))

    for f in range(max(0, frame_idx - 3), min(len(frame_players), frame_idx + 4)):
        for lbl, pdata in frame_players[f].items():
            bh = max(40.0, float(pdata.get("box_h", 150.0)))
            swing_bonus = min(0.35, float(pdata.get("swing_px", 0.0)) / max(1.0, 0.04 * frame_h))
            for rx, ry in pdata["racket_pts_px"]:
                norm_d = (math.hypot(px - rx, py - ry) / bh) - swing_bonus
                if lbl in near_labels and norm_d < best_near[1]:
                    best_near = (lbl, norm_d)
                elif lbl in far_labels and norm_d < best_far[1]:
                    best_far = (lbl, norm_d)

    if forced_side == "NEAR":
        return best_near[0], "NEAR"
    if forced_side == "FAR":
        return best_far[0], "FAR"

    in_far_x = (far_corridor_x[0] - 55.0) <= px <= (far_corridor_x[1] + 55.0)
    if best_near[1] <= 0.95 and (best_near[1] < best_far[1] - 0.15 or not in_far_x):
        return best_near[0], "NEAR"
    if in_far_x and best_far[1] <= 1.65:
        return best_far[0], "FAR"
    if best_near[1] <= best_far[1]:
        return best_near[0], "NEAR"
    return best_far[0], "FAR"


def _min_player_racket_dist_norm(
    px: float,
    py: float,
    frame_players: List[Dict[str, Dict]],
    frame_idx: int,
    frame_h: int,
) -> Tuple[float, bool]:
    """Return (min_normalized_distance_to_any_racket, has_any_players) near frame_idx."""
    best_d = float("inf")
    has_players = False
    for f in range(max(0, frame_idx - 3), min(len(frame_players), frame_idx + 4)):
        for pdata in frame_players[f].values():
            has_players = True
            bh = max(40.0, float(pdata.get("box_h", 150.0)))
            for rx, ry in pdata["racket_pts_px"]:
                d = math.hypot(px - rx, py - ry) / bh
                if d < best_d:
                    best_d = d
            rbox = pdata.get("racket_box_px")
            if rbox is not None and len(rbox) == 4:
                cx = max(float(rbox[0]), min(float(rbox[2]), px))
                cy = max(float(rbox[1]), min(float(rbox[3]), py))
                d_box = math.hypot(px - cx, py - cy) / bh
                if d_box < best_d:
                    best_d = d_box
    return best_d, has_players


def segment_rally_hits_state_machine(
    flight_arcs: List[FlightArc],
    ballistic_pts: List[Optional[Tuple[float, float]]],
    frame_players: List[Dict[str, Dict]],
    fps: float,
    frame_w: int,
    frame_h: int,
    match_format: str,
    far_corridor_x: Tuple[float, float],
    airspace_polygon: Optional[np.ndarray] = None,
    net_tape_y: Optional[float] = None,
    net_floor_y: Optional[float] = None,
    H: Optional[np.ndarray] = None,
) -> Tuple[List[Tuple[int, str, str, Optional[FlightArc]]], List[Tuple[int, int]]]:
    """
    Rally state machine (IDLE vs. ACTIVE) + shot detection:
      - IDLE -> ACTIVE on a validated flight crossing the net plane OR sustained travel
        from a player with visible swing motion.
      - ACTIVE -> IDLE when the shuttle drops below net height and stays stationary or
        absent for > 1.0 s, or after an unconditional absence > 1.5 s.
      - Enforces cooldown and badminton's Near <-> Far rally alternation rule.
    Returns (rally_hits, active_intervals).
    """
    if not flight_arcs:
        return [], []

    eff_fps = max(float(fps), 1.0)
    eff_net_tape_y = net_tape_y if net_tape_y is not None else float(frame_h) * 0.58
    eff_net_floor_y = net_floor_y if net_floor_y is not None else float(frame_h) * 0.72

    cooldown = max(7, int(round(eff_fps * 0.30)))
    max_rebound_gap = max(10, int(round(eff_fps * 0.55)))
    min_moving_pps = max(22.0, 0.018 * float(frame_w))
    dead_walk_pps = max(min_moving_pps * 2.5, 0.055 * float(frame_w))
    below_net_timeout_f = int(round(eff_fps * 1.0))
    absent_timeout_f = int(round(eff_fps * 1.5))

    n_pts = max(
        len(ballistic_pts),
        max((a.end_f for a in flight_arcs), default=0) + 1,
    )

    def _can_start_rally(arc: FlightArc) -> Tuple[bool, bool]:
        hx, hy = arc.start_xy
        arc_span = math.hypot(arc.end_xy[0] - hx, arc.end_xy[1] - hy)
        arc_frames = arc.end_f - arc.start_f
        min_d, has_players = _min_player_racket_dist_norm(
            hx, hy, frame_players, arc.start_f, frame_h
        )

        is_clip_start = arc.start_f <= max(2, int(round(eff_fps * 0.10)))
        if is_clip_start and len(flight_arcs) > 1 and has_players and min_d > 1.25:
            return False, False

        y0, y1 = arc.start_xy[1], arc.end_xy[1]
        crosses_img = min(y0, y1) <= eff_net_tape_y <= max(y0, y1)
        crosses_court = False
        if H is not None:
            ms = project_to_court_safe(H, arc.start_xy[0], arc.start_xy[1])
            me = project_to_court_safe(H, arc.end_xy[0], arc.end_xy[1])
            if (
                ms is not None
                and me is not None
                and (0.0 <= ms[1] <= COURT_LENGTH_M)
                and (0.0 <= me[1] <= COURT_LENGTH_M)
            ):
                crosses_court = (ms[1] <= NET_Y_M <= me[1]) or (
                    me[1] <= NET_Y_M <= ms[1]
                )
                same_side_court = (
                    (ms[1] > NET_Y_M + 0.5 and me[1] > NET_Y_M + 0.5)
                    or (ms[1] < NET_Y_M - 0.5 and me[1] < NET_Y_M - 0.5)
                )
                if same_side_court:
                    crosses_img = crosses_img and (min(y0, y1) < eff_net_tape_y - 0.03 * frame_h)

        min_net_frames = max(3, int(round(eff_fps * 0.06)))
        min_clean_frames = max(4, int(round(eff_fps * 0.10)))
        net_crossing_ok = (
            (crosses_img or crosses_court)
            and arc_frames >= min_net_frames
            and arc.peak_px_per_sec >= 0.20 * frame_w
            and arc_span >= 0.06 * frame_w
            and (
                (not has_players or min_d <= 1.85)
                or (arc_span >= 0.11 * frame_w and arc_frames >= min_clean_frames)
            )
        )

        has_swing_key = False
        swing_confirmed = False
        if frame_players:
            for f_p in range(max(0, arc.start_f - 4), min(len(frame_players), arc.start_f + 5)):
                for pdata in frame_players[f_p].values():
                    if "swing_px" in pdata:
                        has_swing_key = True
                        bh_p = max(40.0, float(pdata.get("box_h", 150.0)))
                        swing_thresh = min(0.012 * frame_h, 0.08 * bh_p)
                        if float(pdata.get("swing_px", 0.0)) >= swing_thresh:
                            swing_confirmed = True

        vel_ok = arc.peak_px_per_sec >= 0.18 * frame_w
        len_ok = arc_frames >= 3 and (arc_span >= 0.045 * frame_w)
        if has_players:
            if has_swing_key:
                swing_ok = (min_d <= 1.35) and swing_confirmed
            else:
                swing_ok = (min_d <= 1.25) and (arc_span >= 0.06 * frame_w)
        else:
            swing_ok = False

        upward_or_net = (
            (arc.vy_start * eff_fps < -35.0)
            or (arc.arc_rise_px >= 0.018 * frame_h)
            or (min(y0, y1) <= eff_net_tape_y + 0.05 * frame_h)
        )
        fast_drive_or_smash = (
            (arc.peak_px_per_sec >= 0.35 * frame_w)
            and (arc_span >= 0.09 * frame_w)
        )
        sustained_swing_ok = vel_ok and len_ok and swing_ok and (upward_or_net or fast_drive_or_smash)
        return (net_crossing_ok or sustained_swing_ok), net_crossing_ok

    state = "IDLE"
    active_start_f: Optional[int] = None
    last_live_f = 0
    sim_f = 0
    last_y = eff_net_tape_y
    prev_active_arc: Optional[FlightArc] = None
    active_intervals: List[Tuple[int, int]] = []
    raw_hits: List[Tuple[int, str, str, float, Optional[FlightArc]]] = []
    cur_interval_hits: List[Tuple[int, str, str, float, Optional[FlightArc]]] = []

    consec_below_dead = 0
    consec_absent = 0
    prev_pt_f: Optional[int] = None
    prev_pt_xy: Optional[Tuple[float, float]] = None

    def _reset_idle_timers() -> None:
        nonlocal consec_below_dead, consec_absent, prev_pt_f, prev_pt_xy
        consec_below_dead = 0
        consec_absent = 0
        prev_pt_f = None
        prev_pt_xy = None

    def _close_active_interval() -> None:
        nonlocal state, active_start_f, prev_active_arc
        if active_start_f is None:
            state = "IDLE"
            return
        s_f = active_start_f
        e_f = max(s_f, last_live_f)
        keep_interval = True
        if len(cur_interval_hits) == 1:
            only_arc = cur_interval_hits[0][4]
            if only_arc is not None:
                only_span = math.hypot(
                    only_arc.end_xy[0] - only_arc.start_xy[0],
                    only_arc.end_xy[1] - only_arc.start_xy[1],
                )
                only_frames = only_arc.end_f - only_arc.start_f
                if only_frames < max(6, int(round(eff_fps * 0.14))) and only_span < 0.14 * frame_w:
                    keep_interval = False
        elif len(cur_interval_hits) == 0:
            keep_interval = False

        if keep_interval:
            active_intervals.append((s_f, e_f))
            raw_hits.extend(cur_interval_hits)
        cur_interval_hits.clear()
        state = "IDLE"
        active_start_f = None
        prev_active_arc = None
        _reset_idle_timers()

    def _advance_idle_check(end_f_excl: int) -> None:
        nonlocal last_y, last_live_f, consec_below_dead, consec_absent, prev_pt_f, prev_pt_xy
        if state != "ACTIVE" or active_start_f is None:
            return

        for f in range(max(0, sim_f), min(n_pts, end_f_excl)):
            pt = ballistic_pts[f] if f < len(ballistic_pts) else None
            if pt is None:
                consec_absent += 1
                if last_y > eff_net_tape_y:
                    consec_below_dead += 1
                else:
                    consec_below_dead = 0
            else:
                spd_pps: Optional[float] = None
                if prev_pt_xy is not None and prev_pt_f is not None and 0 < (f - prev_pt_f) <= 4:
                    spd_pps = (
                        math.hypot(pt[0] - prev_pt_xy[0], pt[1] - prev_pt_xy[1])
                        * eff_fps
                        / float(f - prev_pt_f)
                    )
                prev_pt_f = f
                prev_pt_xy = pt

                # Isolated single-frame blips (gap > 4 frames) must not reset idle timers or extend active rally
                if spd_pps is None:
                    consec_absent += 1
                    if last_y > eff_net_tape_y or pt[1] > eff_net_tape_y:
                        consec_below_dead += 1
                    else:
                        consec_below_dead = 0
                else:
                    consec_absent = 0
                    last_y = pt[1]
                    stat_thresh = dead_walk_pps if pt[1] > eff_net_tape_y else min_moving_pps
                    is_stat = spd_pps < stat_thresh
                    if pt[1] > eff_net_tape_y and is_stat:
                        consec_below_dead += 1
                    else:
                        consec_below_dead = 0
                    if not is_stat:
                        last_live_f = max(last_live_f, f)

            if consec_below_dead > below_net_timeout_f or consec_absent > absent_timeout_f:
                _close_active_interval()
                break

    for idx, arc in enumerate(flight_arcs):
        _advance_idle_check(arc.start_f)

        hx, hy = arc.start_xy
        if not point_in_polygon(hx, hy, airspace_polygon):
            _advance_idle_check(arc.end_f + 1)
            sim_f = max(sim_f, arc.end_f + 1)
            continue

        arc_span = math.hypot(arc.end_xy[0] - hx, arc.end_xy[1] - hy)
        vy_start_pps = arc.vy_start * eff_fps
        is_hit = False
        hit_f = arc.start_f
        score = arc.mean_conf
        is_sharp_reversal = False
        dead_ball_gap = False
        net_start_ok = False
        was_idle_start = state == "IDLE"

        if was_idle_start:
            can_start, net_start_ok = _can_start_rally(arc)
            if can_start:
                state = "ACTIVE"
                active_start_f = arc.start_f
                last_live_f = arc.end_f
                last_y = arc.end_xy[1]
                cur_interval_hits.clear()
                _reset_idle_timers()
                is_hit = True
                score += 0.4
                if idx > 0:
                    prev_arc_any = flight_arcs[idx - 1]
                    gap_prev = arc.start_f - prev_arc_any.end_f
                    if 0 <= gap_prev <= max_rebound_gap:
                        s1 = math.hypot(prev_arc_any.vx_end, prev_arc_any.vy_end)
                        s2 = math.hypot(arc.vx_start, arc.vy_start)
                        cos_t = (
                            prev_arc_any.vx_end * arc.vx_start
                            + prev_arc_any.vy_end * arc.vy_start
                        ) / max(1e-5, s1 * s2)
                        if cos_t < 0.65 or (s2 > s1 * 1.45):
                            hit_f = (prev_arc_any.end_f + arc.start_f) // 2
                            is_sharp_reversal = (
                                cos_t < -0.25 and arc.peak_px_per_sec >= 0.28 * frame_w
                            )
                prev_active_arc = arc
            else:
                sim_f = max(sim_f, arc.end_f + 1)
                continue
        else:
            is_sharp_net_drop = False
            if prev_active_arc is None:
                if arc.peak_px_per_sec >= dead_walk_pps:
                    is_hit = True
                    score += 0.4
            else:
                gap = arc.start_f - prev_active_arc.end_f
                vy_prev_end_pps = prev_active_arc.vy_end * eff_fps
                vx_prev_end_pps = prev_active_arc.vx_end * eff_fps
                vx_start_pps = arc.vx_start * eff_fps

                if gap <= max_rebound_gap:
                    s1 = math.hypot(prev_active_arc.vx_end, prev_active_arc.vy_end)
                    s2 = math.hypot(arc.vx_start, arc.vy_start)
                    cos_t = (
                        prev_active_arc.vx_end * arc.vx_start
                        + prev_active_arc.vy_end * arc.vy_start
                    ) / max(1e-5, s1 * s2)
                    is_apex = (
                        prev_active_arc.vy_end < 0.0
                        and arc.vy_start > 0.0
                        and (prev_active_arc.vx_end * arc.vx_start >= 0.0)
                        and s2 <= s1 * 1.35
                    )
                    is_sharp_net_drop = (
                        not is_apex
                        and cos_t < 0.0
                        and arc_span > 0.045 * frame_w
                    )
                    if not is_apex and (arc.peak_px_per_sec >= dead_walk_pps or is_sharp_net_drop) and (
                        cos_t < 0.65
                        or (vy_prev_end_pps > 25.0 and vy_start_pps < -38.0)
                        or (vx_prev_end_pps * vx_start_pps < -4000.0)
                        or (s2 > s1 * 1.45)
                    ):
                        is_hit = True
                        hit_f = (prev_active_arc.end_f + arc.start_f) // 2
                        score += 0.5
                        is_sharp_reversal = (
                            cos_t < -0.25 and arc.peak_px_per_sec >= 0.28 * frame_w
                        )
                else:
                    dead_ball_gap = (
                        vy_prev_end_pps > 45.0
                        and prev_active_arc.end_xy[1] >= 0.55 * frame_h
                        and gap > int(round(eff_fps * 0.90))
                    )
                    if (
                        arc.peak_px_per_sec >= dead_walk_pps
                        and (arc.peak_px_per_sec >= 0.20 * frame_w or vy_start_pps < -85.0)
                        and arc_span >= 0.045 * frame_w
                    ):
                        is_hit = True
                        score += 0.35

            if arc.peak_px_per_sec < dead_walk_pps and not is_sharp_net_drop:
                _advance_idle_check(arc.end_f + 1)
                sim_f = max(sim_f, arc.end_f + 1)
                continue

        hit_accepted = False
        if is_hit:
            p_pt = (
                ballistic_pts[hit_f]
                if hit_f < len(ballistic_pts) and ballistic_pts[hit_f] is not None
                else arc.start_xy
            )
            min_d, has_players = _min_player_racket_dist_norm(
                p_pt[0], p_pt[1], frame_players, hit_f, frame_h
            )
            reject_hit = False
            if dead_ball_gap:
                if arc_span < 0.075 * frame_w or (arc.end_f - arc.start_f) < 4:
                    reject_hit = True
                elif has_players and min_d > 1.55:
                    reject_hit = True
            elif has_players and min_d > 1.85 and not is_sharp_reversal and not net_start_ok:
                reject_hit = True

            if not reject_hit:
                lbl, side = _classify_hit_player_and_side(
                    p_pt[0],
                    p_pt[1],
                    arc.vy_start,
                    frame_players,
                    hit_f,
                    match_format,
                    far_corridor_x,
                    frame_h,
                )
                cur_interval_hits.append((hit_f, lbl, side, score, arc))
                hit_accepted = True

        is_airborne_cont = (
            (arc.peak_px_per_sec >= 0.16 * frame_w)
            and (arc_span >= 0.045 * frame_w)
        )
        if hit_accepted or (not is_hit and is_airborne_cont):
            last_live_f = max(last_live_f, arc.end_f)
            last_y = arc.end_xy[1]
            prev_active_arc = arc
            _reset_idle_timers()
        else:
            if was_idle_start and not hit_accepted:
                state = "IDLE"
                active_start_f = None
                prev_active_arc = None
                cur_interval_hits.clear()
                _reset_idle_timers()
            else:
                _advance_idle_check(arc.end_f + 1)
        sim_f = max(sim_f, arc.end_f + 1)

    _advance_idle_check(n_pts)
    if state == "ACTIVE" and active_start_f is not None:
        _close_active_interval()

    if not raw_hits:
        return [], active_intervals

    # Enforce cooldown & badminton Near <-> Far rally alternation (without fabricating phantom hits)
    rally_hits: List[Tuple[int, str, str, float, Optional[FlightArc]]] = []
    max_rally_gap_f = int(round(eff_fps * 2.4))
    min_turnaround_f = int(round(eff_fps * 0.85))

    for hf, lbl, side, sc, arc in raw_hits:
        if not rally_hits:
            rally_hits.append((hf, lbl, side, sc, arc))
            continue

        prev_f, prev_lbl, prev_side, prev_sc, prev_arc = rally_hits[-1]
        df = hf - prev_f

        if df < cooldown:
            if sc > prev_sc:
                rally_hits[-1] = (hf, lbl, side, sc, arc)
            continue

        if side == prev_side and df < max_rally_gap_f:
            if df < min_turnaround_f:
                if sc > prev_sc:
                    rally_hits[-1] = (hf, lbl, side, sc, arc)
                continue

            opp_side = "FAR" if side == "NEAR" else "NEAR"
            mid_f = (prev_f + hf) // 2
            opp_swing_ok = False
            opp_labels = {"P2"} if (match_format == "singles" and opp_side == "FAR") else (
                {"P1"} if match_format == "singles" else ({"P1", "P2"} if opp_side == "NEAR" else {"P3", "P4"})
            )
            for f_probe in range(max(0, mid_f - 4), min(len(frame_players), mid_f + 5)):
                for plbl, pdata in frame_players[f_probe].items():
                    bh_p = max(40.0, float(pdata.get("box_h", 150.0)))
                    opp_thresh = min(0.018 * frame_h, 0.11 * bh_p)
                    if plbl in opp_labels and float(pdata.get("swing_px", 0.0)) >= opp_thresh:
                        opp_swing_ok = True
                        break
                if opp_swing_ok:
                    break

            opp_shuttle_ok = False
            for f_probe in range(prev_f + 4, hf - 3):
                if 0 <= f_probe < len(ballistic_pts) and ballistic_pts[f_probe] is not None:
                    by = ballistic_pts[f_probe][1]  # type: ignore[index]
                    if (opp_side == "FAR" and by < 0.52 * frame_h) or (
                        opp_side == "NEAR" and by >= 0.48 * frame_h
                    ):
                        opp_shuttle_ok = True
                        break

            if opp_swing_ok and opp_shuttle_ok:
                mid_pt = (
                    ballistic_pts[mid_f]
                    or (prev_arc.end_xy if prev_arc else (frame_w * 0.5, frame_h * 0.55))
                )
                opp_lbl, _ = _classify_hit_player_and_side(
                    mid_pt[0],
                    mid_pt[1],
                    0.0,
                    frame_players,
                    mid_f,
                    match_format,
                    far_corridor_x,
                    frame_h,
                    forced_side=opp_side,
                )
                rally_hits.append((mid_f, opp_lbl, opp_side, 0.5, None))
            else:
                if sc > prev_sc:
                    rally_hits[-1] = (hf, lbl, side, sc, arc)
                continue

        rally_hits.append((hf, lbl, side, sc, arc))

    return [(hf, lbl, side, arc) for (hf, lbl, side, _, arc) in rally_hits], active_intervals


def detect_rally_hits(
    flight_arcs: List[FlightArc],
    ballistic_pts: List[Optional[Tuple[float, float]]],
    frame_players: List[Dict[str, Dict]],
    fps: float,
    frame_w: int,
    frame_h: int,
    match_format: str,
    far_corridor_x: Tuple[float, float],
    airspace_polygon: Optional[np.ndarray] = None,
    net_tape_y: Optional[float] = None,
    net_floor_y: Optional[float] = None,
    H: Optional[np.ndarray] = None,
) -> List[Tuple[int, str, str, Optional[FlightArc]]]:
    """Backward-compatible rally hit detector backed by the IDLE/ACTIVE state machine."""
    hits, _ = segment_rally_hits_state_machine(
        flight_arcs,
        ballistic_pts,
        frame_players,
        fps,
        frame_w,
        frame_h,
        match_format,
        far_corridor_x,
        airspace_polygon=airspace_polygon,
        net_tape_y=net_tape_y,
        net_floor_y=net_floor_y,
        H=H,
    )
    return hits


def detect_hit_events(
    cleaned_pts: List[Optional[Tuple[float, float]]],
    frame_players: List[Dict[str, Dict]],
    fps: float,
    frame_h: int,
    airspace_polygon: Optional[np.ndarray] = None,
) -> List[Tuple[int, str]]:
    """Backward-compatible hit-event wrapper for unit tests."""
    cands = [[(p[0], p[1], 0.8)] if p is not None else [] for p in cleaned_pts]
    pts, _, arcs = build_ballistic_arcs(cands, fps, 1280, frame_h, frame_h * 0.65)
    hits = detect_rally_hits(
        arcs, pts, frame_players, fps, 1280, frame_h, "doubles", (400.0, 880.0), airspace_polygon
    )
    return [(hf, lbl) for (hf, lbl, _, _) in hits]


SHUTTLE_DRAG_LEN_M = 4.65
G_MPS2 = 9.81


def _integrate_shuttle_ode(
    v0x: float,
    v0z: float,
    dt_s: float,
    z0_m: float,
    n_steps: int = 18,
) -> Tuple[float, float, float]:
    """RK4 integrate 2D quadratic-drag shuttle trajectory; return (x_end, z_end, z_max)."""
    h = dt_s / float(n_steps)
    x = 0.0
    z = z0_m
    vx = v0x
    vz = v0z
    z_max = z0_m
    inv_l = 1.0 / SHUTTLE_DRAG_LEN_M

    def _deriv(cvx: float, cvz: float) -> Tuple[float, float, float, float]:
        spd = math.hypot(cvx, cvz)
        ax = -spd * cvx * inv_l
        az = -G_MPS2 - spd * cvz * inv_l
        return cvx, cvz, ax, az

    for _ in range(n_steps):
        dx1, dz1, ax1, az1 = _deriv(vx, vz)
        dx2, dz2, ax2, az2 = _deriv(vx + 0.5 * h * ax1, vz + 0.5 * h * az1)
        dx3, dz3, ax3, az3 = _deriv(vx + 0.5 * h * ax2, vz + 0.5 * h * az2)
        dx4, dz4, ax4, az4 = _deriv(vx + h * ax3, vz + h * az3)
        x += (h / 6.0) * (dx1 + 2.0 * dx2 + 2.0 * dx3 + dx4)
        z += (h / 6.0) * (dz1 + 2.0 * dz2 + 2.0 * dz3 + dz4)
        vx += (h / 6.0) * (ax1 + 2.0 * ax2 + 2.0 * ax3 + ax4)
        vz += (h / 6.0) * (az1 + 2.0 * az2 + 2.0 * az3 + az4)
        if z > z_max:
            z_max = z

    return x, z, z_max


def solve_shuttle_launch_physics(
    d_horiz_m: float,
    dt_s: float,
    z0_m: float,
    z1_m: float,
) -> Tuple[float, float, float]:
    """
    Solve the 2D quadratic-drag shuttlecock boundary-value problem for
    (v0_mps, launch_angle_deg, z_apex_m) matching horizontal travel d_horiz_m
    and endpoint heights z0_m -> z1_m in flight time dt_s.
    """
    if dt_s < 0.08 or d_horiz_m < 0.25:
        v_fb = max(2.0, min(85.0, d_horiz_m / max(dt_s, 0.10)))
        return v_fb, 0.0, max(z0_m, z1_m)

    d_clamped = min(14.2, max(0.25, d_horiz_m))
    v0x = (SHUTTLE_DRAG_LEN_M / max(dt_s, 0.10)) * (math.exp(min(d_clamped, 9.8) / SHUTTLE_DRAG_LEN_M) - 1.0)
    v0x = max(1.5, min(90.0, v0x))
    v0z = (z1_m - z0_m + 0.5 * G_MPS2 * dt_s * dt_s) / max(dt_s, 0.10)
    if v0z > 0.0:
        v0z *= 1.15
    v0z = max(-45.0, min(65.0, v0z))

    x_end, z_end, z_max = _integrate_shuttle_ode(v0x, v0z, dt_s, z0_m)
    err = math.hypot(x_end - d_clamped, z_end - z1_m)
    eps = 1e-3

    for _ in range(8):
        if err < 0.01:
            break
        rx = x_end - d_clamped
        rz = z_end - z1_m
        xx, zx, _ = _integrate_shuttle_ode(v0x + eps, v0z, dt_s, z0_m)
        xz, zz, _ = _integrate_shuttle_ode(v0x, v0z + eps, dt_s, z0_m)
        j11 = (xx - x_end) / eps
        j21 = (zx - z_end) / eps
        j12 = (xz - x_end) / eps
        j22 = (zz - z_end) / eps
        det = j11 * j22 - j12 * j21
        if abs(det) < 1e-9:
            break
        dvx = (-j22 * rx + j12 * rz) / det
        dvz = (j21 * rx - j11 * rz) / det
        step_norm = math.hypot(dvx, dvz)
        if step_norm > 12.0:
            scale = 12.0 / step_norm
            dvx *= scale
            dvz *= scale

        accepted = False
        for alpha in (1.0, 0.5, 0.25):
            cand_x = max(0.5, min(92.0, v0x + alpha * dvx))
            cand_z = max(-55.0, min(70.0, v0z + alpha * dvz))
            cx_e, cz_e, cz_m = _integrate_shuttle_ode(cand_x, cand_z, dt_s, z0_m)
            cand_err = math.hypot(cx_e - d_clamped, cz_e - z1_m)
            if cand_err < err:
                v0x, v0z = cand_x, cand_z
                x_end, z_end, z_max = cx_e, cz_e, cz_m
                err = cand_err
                accepted = True
                break
        if not accepted:
            break

    if err > 0.65:
        v_cohen = (SHUTTLE_DRAG_LEN_M / max(dt_s, 0.14)) * (math.exp(min(d_clamped, 9.2) / SHUTTLE_DRAG_LEN_M) - 1.0)
        v_avg = math.hypot(d_clamped, z1_m - z0_m) / max(dt_s, 0.14)
        v_fb = max(v_avg * 1.1, min(88.0, v_cohen))
        return v_fb, math.degrees(math.atan2(v0z, max(0.5, v0x))), max(z0_m, z1_m)

    v0 = min(92.0, math.hypot(v0x, v0z))
    angle_deg = math.degrees(math.atan2(v0z, max(1e-4, v0x)))
    return v0, angle_deg, z_max


def _posture_contact_height_m(posture: str) -> float:
    if posture == "overhead":
        return 2.40
    if posture == "underhand":
        return 0.78
    if posture == "mid":
        return 1.45
    return 1.55


def _infer_pose_contact_posture(
    pdata: Optional[Dict],
    p_ref: Optional[Tuple[float, float]] = None,
) -> str:
    if pdata is None or "pose_landmarks" not in pdata:
        return "unknown"
    lm = pdata["pose_landmarks"]
    bh = max(40.0, float(lm.get("box_h", pdata.get("box_h", 150.0))))
    shoulder_y = lm["shoulder_y"]
    hip_y = lm["hip_y"]
    min_wrist_y = lm["min_wrist_y"]
    max_wrist_y = lm["max_wrist_y"]
    foot_xy = pdata.get("foot_xy") or pdata.get("foot_px")
    shuttle_near = (
        p_ref is not None
        and foot_xy is not None
        and math.hypot(p_ref[0] - foot_xy[0], p_ref[1] - (foot_xy[1] - 0.5 * bh)) <= 1.3 * bh
    )
    if min_wrist_y < shoulder_y - 0.04 * bh or (
        shuttle_near and p_ref is not None and p_ref[1] < shoulder_y - 0.02 * bh
    ):
        return "overhead"
    if (
        (shuttle_near and p_ref is not None and p_ref[1] >= hip_y - 0.06 * bh)
        or (max_wrist_y >= hip_y - 0.05 * bh and min_wrist_y >= shoulder_y + 0.04 * bh)
    ):
        return "underhand"
    return "mid"


def build_shot_events(
    hits: List[Tuple[int, str]],
    cleaned_pts: List[Optional[Tuple[float, float]]],
    frame_players: List[Dict[str, Dict]],
    H: np.ndarray,
    H_inv: np.ndarray,
    fps: float,
    frame_h: int,
    frame_w: int = 1920,
    arc_by_hit: Optional[Dict[int, Optional[FlightArc]]] = None,
    net_tape_y: Optional[float] = None,
) -> List[ShotEvent]:
    """Compute 2D aerodynamic shuttle speeds, resolution-independent shot types, and quality grades."""
    shots: List[ShotEvent] = []
    n = len(cleaned_pts)
    f_px, z_far_m = calibrate_camera_pinhole(H_inv, frame_w)
    eff_net_tape_y = net_tape_y if net_tape_y is not None else frame_h * 0.58
    ppm_net = pinhole_ppm_at_y(f_px, z_far_m, NET_Y_M)

    for idx, (t_i, hitter) in enumerate(hits):
        is_terminal = idx == len(hits) - 1
        arc = arc_by_hit.get(t_i) if arc_by_hit else None

        if not is_terminal:
            t_end = hits[idx + 1][0]
            next_hitter: Optional[str] = hits[idx + 1][1]
        else:
            next_hitter = None
            if arc is not None and arc.end_f > t_i:
                t_end = arc.end_f
            else:
                max_tail = min(n - 1, t_i + int(round(fps * 1.8)))
                t_end = t_i
                for f in range(t_i + 1, max_tail + 1):
                    if cleaned_pts[f] is not None:
                        t_end = f
                    elif f - t_end > max(3, int(round(fps * 0.15))):
                        break
                t_end = max(t_i + 1, min(n - 1, t_end))

        # Hitter grounded start position & pose landmarks (search nearest frame within +-3)
        start_pos: Optional[Tuple[float, float]] = None
        hitter_pdata: Optional[Dict] = None
        for f_probe in (t_i, t_i - 1, t_i + 1, t_i - 2, t_i + 2):
            if 0 <= f_probe < len(frame_players) and hitter in frame_players[f_probe]:
                hitter_pdata = frame_players[f_probe][hitter]
                start_pos = hitter_pdata["court_m"]
                break
        if start_pos is not None:
            start_x, start_y = start_pos
            hitter_grounded = True
        else:
            hitter_grounded = False
            is_far_lbl = hitter in ("P3", "P4")
            start_x = COURT_WIDTH_M / 2.0
            start_y = 3.0 if is_far_lbl else 10.5

        # Receiver grounded end position & pose
        end_pos: Optional[Tuple[float, float]] = None
        receiver_pdata: Optional[Dict] = None
        if next_hitter is not None:
            for f_probe in (t_end, t_end - 1, t_end + 1, t_end - 2, t_end + 2):
                if 0 <= f_probe < len(frame_players) and next_hitter in frame_players[f_probe]:
                    receiver_pdata = frame_players[f_probe][next_hitter]
                    end_pos = receiver_pdata["court_m"]
                    break

        mapped_e = None
        receiver_grounded = end_pos is not None
        if end_pos is not None:
            end_x, end_y = end_pos
        else:
            p_e = cleaned_pts[min(n - 1, t_end)] if n > 0 else None
            mapped_e = project_to_court_safe(H, p_e[0], p_e[1]) if p_e is not None else None
            if mapped_e is not None and -0.5 <= mapped_e[0] <= COURT_WIDTH_M + 0.5 and -0.5 <= mapped_e[1] <= COURT_LENGTH_M + 0.5:
                end_x, end_y = mapped_e
            else:
                mapped_e = None
                end_x = max(0.5, min(COURT_WIDTH_M - 0.5, COURT_WIDTH_M - start_x))
                end_y = 3.2 if start_y >= NET_Y_M else 10.2

        d_court = math.hypot(end_x - start_x, end_y - start_y)
        dt = max(0.10, (t_end - t_i) / max(fps, 1.0))

        # Upward arc height in pixels and calibrated meters
        max_rise_px = arc.arc_rise_px if arc is not None else 0.0
        p_start = cleaned_pts[t_i] if t_i < n else None
        p_end = cleaned_pts[min(n - 1, t_end)] if n > 0 else None
        arc_min_y: Optional[float] = None
        if p_start is not None and p_end is not None and t_end > t_i:
            span = float(t_end - t_i)
            for f in range(t_i, min(n, t_end + 1)):
                pf = cleaned_pts[f]
                if pf is not None:
                    if arc_min_y is None or pf[1] < arc_min_y:
                        arc_min_y = pf[1]
                    if max_rise_px == 0.0:
                        y_chord = p_start[1] + ((f - t_i) / span) * (p_end[1] - p_start[1])
                        max_rise_px = max(max_rise_px, y_chord - pf[1])
        arc_rise_norm = max_rise_px / max(1.0, float(frame_h))
        mid_ppm = pinhole_ppm_at_y(f_px, z_far_m, 0.5 * (start_y + end_y))
        h_arc_m = max_rise_px / mid_ppm

        contact_posture = _infer_pose_contact_posture(hitter_pdata, p_start)
        receiver_posture = _infer_pose_contact_posture(receiver_pdata, p_end) if receiver_grounded else "unknown"

        if abs(start_y - NET_Y_M) <= 2.5:
            court_zone = "front"
        elif start_y <= 2.8 or start_y >= COURT_LENGTH_M - 2.8:
            court_zone = "rear"
        else:
            court_zone = "mid"

        vy_start_pps = (arc.vy_start * fps) if arc is not None else 0.0

        # 1) Peak off-the-strings 2D transverse launch velocity using pinhole depth scale
        ppm_hit = pinhole_ppm_at_y(f_px, z_far_m, start_y)
        vy_start_mps = vy_start_pps / max(12.0, ppm_hit)
        max_trans_pps = 85.0 * ppm_hit  # ~306 km/h transverse upper bound
        peak_px_s = min(arc.peak_px_per_sec, max_trans_pps) if arc is not None else 0.0
        if peak_px_s <= 1.0 and t_i < n:
            # Measure validated step velocity over first 0.22s post-hit with two-sided spike rejection
            probe_lim = min(n - 1, min(t_end, t_i + max(3, int(round(fps * 0.22)))))
            raw_pts_win: List[Tuple[int, float, float]] = [
                (f, float(cleaned_pts[f][0]), float(cleaned_pts[f][1]))  # type: ignore[index]
                for f in range(t_i, probe_lim + 1)
                if cleaned_pts[f] is not None
            ]
            if len(raw_pts_win) >= 3:
                keep_mask = [True] * len(raw_pts_win)
                for k_pt in range(1, len(raw_pts_win) - 1):
                    fa, xa, ya = raw_pts_win[k_pt - 1]
                    fb, xb, yb = raw_pts_win[k_pt]
                    fc, xc, yc = raw_pts_win[k_pt + 1]
                    v_l = math.hypot(xb - xa, yb - ya) * fps / float(max(1, fb - fa))
                    v_r = math.hypot(xc - xb, yc - yb) * fps / float(max(1, fc - fb))
                    if v_l > max_trans_pps and v_r > max_trans_pps:
                        keep_mask[k_pt] = False
                validated_win = [pt for pt, ok in zip(raw_pts_win, keep_mask) if ok]
            else:
                validated_win = raw_pts_win

            if len(validated_win) >= 2:
                step_vs = [
                    math.hypot(
                        validated_win[k + 1][1] - validated_win[k][1],
                        validated_win[k + 1][2] - validated_win[k][2],
                    )
                    * fps
                    / float(max(1, validated_win[k + 1][0] - validated_win[k][0]))
                    for k in range(len(validated_win) - 1)
                ]
                med_step_v = float(np.median(step_vs)) if len(step_vs) >= 4 else None
                valid_step_vs: List[float] = []
                for k, sv in enumerate(step_vs):
                    if sv > max_trans_pps:
                        continue
                    if med_step_v is not None:
                        left_spike = k > 0 and step_vs[k - 1] > 2.5 * max(1.0, med_step_v) and sv > 2.5 * max(1.0, med_step_v)
                        right_spike = (k + 1) < len(step_vs) and sv > 2.5 * max(1.0, med_step_v) and step_vs[k + 1] > 2.5 * max(1.0, med_step_v)
                        if left_spike or right_spike:
                            continue
                    valid_step_vs.append(sv)
                if valid_step_vs:
                    peak_px_s = max(valid_step_vs)

        v_trans_mps = min(68.0, peak_px_s / ppm_hit) if peak_px_s > 0.0 else 0.0
        if arc is not None and ((arc.end_f - arc.start_f) < 3 or arc.mean_conf < 0.30):
            v_trans_mps = min(v_trans_mps, 40.0)

        # 2) 2D Aerodynamic Shuttlecock ODE launch speed from court endpoints & flight time
        z0_m = _posture_contact_height_m(contact_posture)
        z1_m = _posture_contact_height_m(receiver_posture) if receiver_grounded else 0.18
        v_long_mps = 0.0
        z_apex_ode = max(z0_m, z1_m)
        has_ode = False
        opposite_halves = (start_y >= NET_Y_M) != (end_y >= NET_Y_M)
        has_real_endpoint = receiver_grounded or (mapped_e is not None)
        if has_real_endpoint and (opposite_halves or d_court >= 1.8) and dt >= 0.14:
            eff_dt = dt
            if arc is not None and dt > 1.85:
                arc_dur_s = max(0.14, (arc.end_f - arc.start_f) / max(fps, 1.0))
                if arc_dur_s < dt * 0.6:
                    eff_dt = max(arc_dur_s, min(dt, 1.65))
            v_ode, _, z_apex_ode = solve_shuttle_launch_physics(d_court, eff_dt, z0_m, z1_m)
            has_ode = True
            if arc is None:
                v_long_mps = min(42.0, v_ode * 0.92)
            else:
                v_long_mps = v_ode
                if dt < 0.25 and d_court > 6.5 and (vy_start_pps < 0.0 and arc.peak_px_per_sec < 0.35 * frame_w):
                    v_avg_3d = math.hypot(d_court, z1_m - z0_m) / max(dt, 0.14)
                    v_long_mps = min(v_long_mps, v_avg_3d * 1.25)

        if v_trans_mps > 0.0 and v_long_mps > 0.0:
            v_launch_mps = max(v_long_mps, min(v_trans_mps * 1.12, v_long_mps * 1.35))
        elif v_trans_mps > 0.0:
            v_launch_mps = v_trans_mps * 1.18
        else:
            v_launch_mps = v_long_mps

        # Internal non-null speed estimate (NO 38.0 floor clamp) for classification & quality
        est_speed_kmh = round(min(305.0, v_launch_mps * 3.6), 1)
        if contact_posture == "underhand":
            est_speed_kmh = min(est_speed_kmh, 138.0)

        # Resolution-independent shot classification (Serve, Clear, Lift, Drop, Drive, Smash, Net)
        is_clip_start = idx == 0 and t_i <= int(round(fps * 0.25))
        if idx == 0:
            is_new_rally = True
        else:
            prev_hit_f = hits[idx - 1][0]
            max_absent_f = 0
            cur_absent = 0
            for f_chk in range(max(0, prev_hit_f + 1), min(n, t_i)):
                if cleaned_pts[f_chk] is None:
                    cur_absent += 1
                    if cur_absent > max_absent_f:
                        max_absent_f = cur_absent
                else:
                    cur_absent = 0
            max_absent_sec = max_absent_f / max(fps, 1.0)
            is_new_rally = (t_i - prev_hit_f) > int(round(fps * 2.2)) and max_absent_sec >= 1.3
        not_steep_downward = (arc is None) or (vy_start_mps <= 1.8)
        serve_ok = (
            is_new_rally
            and not_steep_downward
            and contact_posture != "overhead"
            and est_speed_kmh <= 125.0
            and 2.4 <= start_y <= 11.4
        )
        if serve_ok and is_clip_start:
            serve_ok = hitter_grounded and (arc is None or vy_start_mps <= 1.3)

        eff_apex_m = max(z_apex_ode if has_ode else 0.0, z0_m + h_arc_m)
        net_clear_thresh_px = max(1.6 * ppm_net, 0.12 * frame_h)
        is_high_arc = (
            h_arc_m >= 1.35
            or arc_rise_norm >= 0.055
            or (arc is not None and vy_start_mps < -5.5)
            or (dt >= 0.85 and d_court >= 5.2 and eff_apex_m >= 3.2)
            or (arc_min_y is not None and arc_min_y < eff_net_tape_y - net_clear_thresh_px)
        )
        is_deep = (
            d_court >= 5.8
            or (start_y >= NET_Y_M and end_y <= 3.5)
            or (start_y < NET_Y_M and end_y >= COURT_LENGTH_M - 3.5)
        )
        is_short_landing = abs(end_y - NET_Y_M) <= 3.2
        is_front_to_front = (
            d_court <= 4.6
            and abs(start_y - NET_Y_M) <= 3.1
            and abs(end_y - NET_Y_M) <= 3.1
        )

        if serve_ok:
            shot_type = "Serve"
        elif (
            arc is not None
            and est_speed_kmh >= 155.0
            and h_arc_m < 1.25
            and arc_rise_norm < 0.068
            and d_court >= 3.2
            and contact_posture != "underhand"
            and vy_start_mps >= -2.2
        ):
            shot_type = "Smash"
        elif (
            est_speed_kmh >= 110.0
            and h_arc_m < 1.15
            and arc_rise_norm < 0.055
            and d_court >= 3.0
            and not is_high_arc
        ):
            shot_type = "Drive"
        elif is_high_arc and (
            contact_posture == "underhand"
            or (contact_posture == "mid" and abs(start_y - NET_Y_M) <= 3.4 and vy_start_mps < -3.5)
        ):
            shot_type = "Lift"
        elif is_high_arc and (is_deep or h_arc_m >= 1.9 or vy_start_mps < -7.0):
            shot_type = "Clear"
        elif is_front_to_front and est_speed_kmh < 105.0 and not is_high_arc:
            shot_type = "Net"
        elif is_short_landing and not is_deep and est_speed_kmh < 155.0:
            shot_type = "Drop"
        elif arc is not None and vy_start_mps < -4.5 and is_deep:
            shot_type = "Lift" if contact_posture == "underhand" else "Clear"
        else:
            shot_type = "Drop"

        def _cap_shot_speed(val_kmh: float) -> float:
            if contact_posture == "underhand":
                val_kmh = min(val_kmh, 138.0)
            if shot_type == "Serve":
                val_kmh = min(val_kmh, 125.0)
            elif shot_type == "Net":
                val_kmh = min(val_kmh, 95.0)
            elif shot_type == "Drop":
                val_kmh = min(val_kmh, 145.0)
            elif shot_type == "Clear":
                val_kmh = min(val_kmh, 185.0)
            elif shot_type == "Lift":
                val_kmh = min(val_kmh, 165.0)
            elif shot_type == "Drive":
                val_kmh = min(val_kmh, 220.0)
            return round(val_kmh, 1)

        est_speed_kmh = _cap_shot_speed(est_speed_kmh)

        # Speed provenance contract
        has_verified_arc = arc is not None and (arc.end_f - arc.start_f) >= 2
        if has_verified_arc and v_launch_mps > 0.0:
            speed_provenance = "arc"
            speed_kmh: Optional[float] = est_speed_kmh
            speed_mph: Optional[float] = round(est_speed_kmh * 0.621371, 1)
        elif (
            (not has_verified_arc)
            and has_real_endpoint
            and opposite_halves
            and dt >= 0.14
            and d_court >= 2.2
            and v_long_mps > 0.0
        ):
            speed_provenance = "net_crossing_est"
            nc_kmh = _cap_shot_speed(min(305.0, v_long_mps * 3.6))
            speed_kmh = nc_kmh
            speed_mph = round(nc_kmh * 0.621371, 1)
        else:
            speed_provenance = "unavailable"
            speed_kmh = None
            speed_mph = None

        is_err = False
        if is_terminal and has_real_endpoint:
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

        eff_speed_kmh = speed_kmh if speed_kmh is not None else est_speed_kmh
        if is_err:
            quality = 2.5
        else:
            bonus = 0.0
            if shot_type == "Clear" and (end_y < 2.2 or end_y > COURT_LENGTH_M - 2.2):
                bonus = 2.2
            elif shot_type == "Lift":
                bonus = 2.0 if (end_y < 2.2 or end_y > COURT_LENGTH_M - 2.2) else 0.4
            elif shot_type in ("Drop", "Net") and (FAR_SHORT_SERVICE_Y_M - 0.3) <= end_y <= (NEAR_SHORT_SERVICE_Y_M + 0.3):
                bonus = 2.0
            elif shot_type == "Smash":
                bonus = min(2.8, eff_speed_kmh / 95.0)
            elif shot_type == "Drive":
                bonus = min(2.1, eff_speed_kmh / 90.0)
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
                end_frame=t_end,
                start_x_m=round(start_x, 2),
                start_y_m=round(start_y, 2),
                contact_posture=contact_posture,
                court_zone=court_zone,
                speed_provenance=speed_provenance,
            )
        )

    return shots


def compute_doubles_formation_stats(
    frame_players: List[Dict[str, Dict]],
    active_frame_range: Optional[Tuple[int, int]] = None,
) -> Dict[str, float]:
    """Classify near-court doubles rotation spacing (front-back vs side-by-side vs bunched)."""
    if not frame_players:
        return {"front_back_pct": 0.0, "side_by_side_pct": 0.0, "bunched_pct": 0.0, "samples": 0}
    start_f = max(0, active_frame_range[0]) if active_frame_range else 0
    end_f = min(len(frame_players) - 1, active_frame_range[1]) if active_frame_range else len(frame_players) - 1

    front_back = 0
    side_by_side = 0
    bunched = 0
    samples = 0
    for f in range(start_f, end_f + 1):
        pdata = frame_players[f]
        if "P1" not in pdata or "P2" not in pdata:
            continue
        p1_m = pdata["P1"]["court_m"]
        p2_m = pdata["P2"]["court_m"]
        dx = abs(p1_m[0] - p2_m[0])
        dy = abs(p1_m[1] - p2_m[1])
        samples += 1
        if math.hypot(dx, dy) < 1.35:
            bunched += 1
        elif dy >= dx * 1.15 and dy >= 1.6:
            front_back += 1
        else:
            side_by_side += 1

    if samples == 0:
        return {"front_back_pct": 0.0, "side_by_side_pct": 0.0, "bunched_pct": 0.0, "samples": 0}
    return {
        "front_back_pct": round(100.0 * front_back / samples, 1),
        "side_by_side_pct": round(100.0 * side_by_side / samples, 1),
        "bunched_pct": round(100.0 * bunched / samples, 1),
        "samples": samples,
    }


def compute_minimap_shuttle_positions(
    shots: List[ShotEvent],
    ballistic_pts: List[Optional[Tuple[float, float]]],
    H_inv: np.ndarray,
    total_frames: int,
) -> List[Optional[Tuple[float, float]]]:
    """
    Compute straight-line 2D top-down court coordinates (sx_m, sy_m) along the
    chord from (start_x_m, start_y_m) to (landing_x_m, landing_y_m) with smooth
    aerodynamic drag deceleration (no noisy pixel-X jitter).
    """
    positions: List[Optional[Tuple[float, float]]] = [None] * total_frames

    for s in shots:
        f0 = max(0, s.hit_frame)
        f1 = min(total_frames - 1, max(f0 + 1, s.end_frame))
        span = float(max(1, f1 - f0))
        d_court = math.hypot(s.landing_x_m - s.start_x_m, s.landing_y_m - s.start_y_m)
        drag_k = max(0.8, min(4.5, (d_court / SHUTTLE_DRAG_LEN_M) * 1.45 if d_court > 0.5 else 2.4))
        denom_drag = math.log1p(drag_k)
        for f in range(f0, f1 + 1):
            tau = (f - f0) / span
            u = math.log1p(drag_k * tau) / denom_drag
            sx_m = s.start_x_m + u * (s.landing_x_m - s.start_x_m)
            sy_m = s.start_y_m + u * (s.landing_y_m - s.start_y_m)
            positions[f] = (
                max(0.05, min(COURT_WIDTH_M - 0.05, sx_m)),
                max(0.05, min(COURT_LENGTH_M - 0.05, sy_m)),
            )

    return positions


# ---------------------------------------------------------------------------
# Glassmorphic Viral Sports-HUD Renderer
# ---------------------------------------------------------------------------

def _rounded_rect_mask(w: int, h: int, r: int) -> np.ndarray:
    mask = np.zeros((h, w), dtype=np.uint8)
    r = max(2, min(r, w // 2 - 1, h // 2 - 1))
    cv2.rectangle(mask, (r, 0), (w - r, h), 255, -1)
    cv2.rectangle(mask, (0, r), (w, h - r), 255, -1)
    for cx, cy in ((r, r), (w - r - 1, r), (r, h - r - 1), (w - r - 1, h - r - 1)):
        cv2.circle(mask, (cx, cy), r, 255, -1, cv2.LINE_AA)
    return mask


def _draw_glass_card(
    frame: np.ndarray,
    x0: int,
    y0: int,
    x1: int,
    y1: int,
    alpha: float = 0.62,
    radius: int = 14,
) -> None:
    """Blend a rounded frosted dark-glass card with a crisp translucent border onto frame."""
    fh, fw = frame.shape[:2]
    x0, y0 = max(0, x0), max(0, y0)
    x1, y1 = min(fw, x1), min(fh, y1)
    cw, ch = x1 - x0, y1 - y0
    if cw < 10 or ch < 10:
        return

    roi = frame[y0:y1, x0:x1]
    mask = _rounded_rect_mask(cw, ch, radius)
    bg = np.full_like(roi, HUD_GLASS_BG)
    blended = cv2.addWeighted(bg, alpha, roi, 1.0 - alpha, 0)
    roi[mask > 0] = blended[mask > 0]

    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    border_layer = roi.copy()
    cv2.drawContours(border_layer, contours, -1, HUD_GLASS_BORDER, 1, cv2.LINE_AA)
    cv2.addWeighted(border_layer, 0.75, roi, 0.25, 0, roi)


def draw_hud(
    frame: np.ndarray,
    H_inv: np.ndarray,
    player_positions_px: Dict[str, Tuple[int, int]],
    player_positions_m: Dict[str, Tuple[float, float]],
    shot_type_counts: Dict[str, int],
    shuttle_trail: List[Tuple[float, float]],
    minimap_shuttle_trail: List[Tuple[float, float]],
    active_shot: Optional[ShotEvent],
    shot_count: int,
    speed_confidence: str,
    player_observed: Optional[Dict[str, bool]] = None,
    player_heads_px: Optional[Dict[str, Tuple[int, int]]] = None,
) -> np.ndarray:
    """Render sleek glassmorphic HUD cards, foot circles, head labels, shuttle arc, and 2D court map."""
    h, w = frame.shape[:2]
    is_portrait = h > w
    s = max(0.72, min(1.12, w / 960.0)) if is_portrait else max(0.85, min(1.45, h / 720.0))
    m = int(round(20 * s))
    rad = int(round(14 * s))

    # 1. Minimal, physics-true shuttlecock comet trail on main video (no bulky rings)
    if shuttle_trail:
        t_len = len(shuttle_trail)
        if t_len >= 2:
            overlay_tr = frame.copy()
            for i in range(1, t_len):
                frac = i / float(t_len)
                p0 = (int(round(shuttle_trail[i - 1][0])), int(round(shuttle_trail[i - 1][1])))
                p1 = (int(round(shuttle_trail[i][0])), int(round(shuttle_trail[i][1])))
                thick = max(1, int(round((1.0 + 1.4 * frac) * s)))
                col = (
                    int(220 + 35 * frac),
                    int(230 + 25 * frac),
                    int(235 + 20 * frac),
                )
                cv2.line(overlay_tr, p0, p1, col, thick, cv2.LINE_AA)
            cv2.addWeighted(overlay_tr, 0.72, frame, 0.28, 0, frame)
        head = (int(round(shuttle_trail[-1][0])), int(round(shuttle_trail[-1][1])))
        cv2.circle(frame, head, max(2, int(round(2.5 * s))), (255, 255, 255), -1, cv2.LINE_AA)

    # 2. Perspective-scaled player foot circles & minimal P1..P4 badges on top of player heads
    has_any_observed = any(
        (True if player_observed is None else player_observed.get(lbl, True))
        for lbl in player_positions_px.keys()
    )
    if has_any_observed:
        foot_glow = frame.copy()
        for label in sorted(player_positions_px.keys()):
            is_obs = True if player_observed is None else player_observed.get(label, True)
            if not is_obs:
                continue
            px, py = player_positions_px[label]
            color = PLAYER_COLORS.get(label, HUD_TEXT_WHITE)
            cy_m = player_positions_m.get(label, (3.0, 10.0))[1]
            is_far = cy_m < NET_Y_M
            rx = int(round((16 if is_far else 28) * s))
            ry = int(round((6 if is_far else 10) * s))
            cv2.ellipse(foot_glow, (px, py), (rx, ry), 0, 0, 360, color, -1, cv2.LINE_AA)
        cv2.addWeighted(foot_glow, 0.20, frame, 0.80, 0, frame)

    placed_pills: List[Tuple[int, int, int, int]] = []
    for label in sorted(player_positions_px.keys()):
        is_obs = True if player_observed is None else player_observed.get(label, True)
        px, py = player_positions_px[label]
        color = PLAYER_COLORS.get(label, HUD_TEXT_WHITE)
        cy_m = player_positions_m.get(label, (3.0, 10.0))[1]
        is_far = cy_m < NET_Y_M
        rx = int(round((16 if is_far else 28) * s))
        ry = int(round((6 if is_far else 10) * s))

        f_scale = (0.36 if is_far else 0.44) * s
        (tw, th), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_DUPLEX, f_scale, 1)
        pad_x, pad_y = int(5 * s), int(3 * s)
        pill_w = tw + pad_x * 2
        pill_h = th + pad_y * 2

        if player_heads_px and label in player_heads_px:
            hx, hy = player_heads_px[label]
        else:
            hx, hy = px, py - int(round(ry + 18 * s))

        bx0 = max(8, min(w - pill_w - 8, int(round(hx - pill_w / 2.0))))
        by0 = max(8, min(h - pill_h - 8, int(round(hy - pill_h - 6 * s))))
        for ox0, oy0, ox1, oy1 in placed_pills:
            if not (bx0 + pill_w + 4 < ox0 or bx0 > ox1 + 4 or by0 + pill_h + 2 < oy0 or by0 > oy1 + 2):
                by0 = max(8, oy0 - pill_h - 4)
        placed_pills.append((bx0, by0, bx0 + pill_w, by0 + pill_h))

        if is_obs:
            cv2.ellipse(frame, (px, py), (rx, ry), 0, 0, 360, color, max(2, int(round(1.6 * s))), cv2.LINE_AA)
            _draw_glass_card(frame, bx0, by0, bx0 + pill_w, by0 + pill_h, alpha=0.68, radius=int(6 * s))
            cv2.putText(
                frame, label, (bx0 + pad_x, by0 + th + pad_y - 1),
                cv2.FONT_HERSHEY_DUPLEX, f_scale, color, 1, cv2.LINE_AA
            )
        else:
            faded = frame.copy()
            cv2.ellipse(faded, (px, py), (rx, ry), 0, 0, 360, color, max(1, int(round(1.2 * s))), cv2.LINE_AA)
            _draw_glass_card(faded, bx0, by0, bx0 + pill_w, by0 + pill_h, alpha=0.45, radius=int(6 * s))
            cv2.putText(
                faded, label, (bx0 + pad_x, by0 + th + pad_y - 1),
                cv2.FONT_HERSHEY_DUPLEX, f_scale, color, 1, cv2.LINE_AA
            )
            cv2.addWeighted(faded, 0.38, frame, 0.62, 0, frame)

    # 3. Top-Left Card: SHUTTLE SPEED (updates every shot in km/h)
    tl_w = int(round(275 * s))
    tl_h = int(round(98 * s))
    _draw_glass_card(frame, m, m, m + tl_w, m + tl_h, alpha=0.62, radius=rad)
    cv2.putText(
        frame, "SHUTTLE SPEED",
        (m + int(16 * s), m + int(25 * s)),
        cv2.FONT_HERSHEY_DUPLEX, 0.44 * s, HUD_TEXT_MUTED, 1, cv2.LINE_AA
    )
    if (
        active_shot is None
        or active_shot.speed_provenance == "unavailable"
        or active_shot.speed_kmh is None
    ):
        speed_str = "-- km/h"
    else:
        speed_str = f"{int(round(active_shot.speed_kmh))} km/h"
    cv2.putText(
        frame, speed_str,
        (m + int(16 * s), m + int(62 * s)),
        cv2.FONT_HERSHEY_DUPLEX, 0.96 * s, HUD_TEXT_WHITE, 2, cv2.LINE_AA
    )
    if active_shot is None:
        sub_tl = f"FPS TIER: {speed_confidence.upper()}"
    elif active_shot.speed_provenance == "unavailable" or active_shot.speed_kmh is None:
        sub_tl = f"{active_shot.player_label}  |  SHOT {active_shot.shot_number:02d}  |  NO ARC"
    elif active_shot.speed_provenance == "net_crossing_est":
        sub_tl = f"{active_shot.player_label}  |  SHOT {active_shot.shot_number:02d}  |  EST."
    else:
        tier_tag = "PEAK" if speed_confidence == "high" else "ARC"
        sub_tl = f"{active_shot.player_label}  |  SHOT {active_shot.shot_number:02d}  |  {tier_tag}"
    sub_col = PLAYER_COLORS.get(active_shot.player_label, HUD_ACCENT_CYAN) if active_shot else HUD_TEXT_MUTED
    cv2.putText(
        frame, sub_tl,
        (m + int(16 * s), m + int(85 * s)),
        cv2.FONT_HERSHEY_DUPLEX, 0.40 * s, sub_col, 1, cv2.LINE_AA
    )

    # 4. Top-Right Card: SHOT COUNT
    tr_w = int(round(162 * s))
    tr_h = int(round(88 * s))
    _draw_glass_card(frame, w - m - tr_w, m, w - m, m + tr_h, alpha=0.62, radius=rad)
    cv2.putText(
        frame, "SHOT COUNT",
        (w - m - tr_w + int(16 * s), m + int(25 * s)),
        cv2.FONT_HERSHEY_DUPLEX, 0.44 * s, HUD_TEXT_MUTED, 1, cv2.LINE_AA
    )
    cv2.putText(
        frame, f"{shot_count:02d}",
        (w - m - tr_w + int(16 * s), m + int(68 * s)),
        cv2.FONT_HERSHEY_DUPLEX, 1.08 * s, HUD_TEXT_WHITE, 2, cv2.LINE_AA
    )

    # Compute 2D Court Map geometry early so bottom-left card never collides on narrow portrait frames
    court_aspect = COURT_WIDTH_M / COURT_LENGTH_M
    if is_portrait:
        map_h = max(180, min(int(round(h * 0.21)), int(round((w * 0.19) / court_aspect))))
    else:
        map_h = max(220, min(int(round(h * 0.34)), int(round((w * 0.16) / court_aspect))))
    map_w = int(round(map_h * court_aspect))
    pad_m = int(round(8 * s))
    box_x0 = w - m - map_w - pad_m * 2
    box_y0 = h - m - map_h - pad_m * 2

    # 5. Bottom-Left Card: SHOT TYPE
    max_bl_w = max(180, box_x0 - m - int(round(12 * s)))
    bl_w = min(int(round(316 * s)), max_bl_w)
    bl_s = min(s, bl_w / 316.0)
    bl_h = int(round(126 * bl_s))
    bl_x0, bl_y0 = m, h - m - bl_h
    _draw_glass_card(frame, bl_x0, bl_y0, bl_x0 + bl_w, h - m, alpha=0.62, radius=rad)
    cv2.putText(
        frame, "SHOT TYPE",
        (bl_x0 + int(16 * bl_s), bl_y0 + int(25 * bl_s)),
        cv2.FONT_HERSHEY_DUPLEX, 0.44 * bl_s, HUD_TEXT_MUTED, 1, cv2.LINE_AA
    )
    main_shot_str = active_shot.shot_type.upper() if active_shot else "--"
    cv2.putText(
        frame, main_shot_str,
        (bl_x0 + int(16 * bl_s), bl_y0 + int(60 * bl_s)),
        cv2.FONT_HERSHEY_DUPLEX, 0.88 * bl_s, HUD_TEXT_WHITE, 2, cv2.LINE_AA
    )
    if active_shot:
        p_col = PLAYER_COLORS.get(active_shot.player_label, HUD_ACCENT_CYAN)
        (ms_w, _), _ = cv2.getTextSize(main_shot_str, cv2.FONT_HERSHEY_DUPLEX, 0.88 * bl_s, 2)
        cv2.putText(
            frame, active_shot.player_label,
            (bl_x0 + int(26 * bl_s) + ms_w, bl_y0 + int(59 * bl_s)),
            cv2.FONT_HERSHEY_DUPLEX, 0.52 * bl_s, p_col, 1, cv2.LINE_AA
        )

    # Compact 2-row all-player shot tally (4 columns: SRV CLR LFT DRP / DRV SMH NET)
    for idx_t, stype in enumerate(ALL_SHOT_TYPES):
        row = idx_t // 4
        col = idx_t % 4
        tx = bl_x0 + int((16 + col * 74) * bl_s)
        ty = bl_y0 + int((88 + row * 22) * bl_s)
        cnt = shot_type_counts.get(stype, 0)
        code = SHOT_SHORT_CODE[stype]
        t_col = HUD_TEXT_WHITE if cnt > 0 else HUD_TEXT_MUTED
        cv2.putText(
            frame, f"{code} {cnt}",
            (tx, ty),
            cv2.FONT_HERSHEY_DUPLEX, 0.38 * bl_s, t_col, 1, cv2.LINE_AA
        )

    # 6. Bottom-Right: Compact 2D Court Map (4 labeled player dots + straight-path white shuttle dot)
    _draw_glass_card(frame, box_x0, box_y0, w - m, h - m, alpha=0.62, radius=rad)

    mx0, my0 = box_x0 + pad_m, box_y0 + pad_m
    court_roi = frame[my0 : my0 + map_h, mx0 : mx0 + map_w]
    green_fill = np.full_like(court_roi, HUD_COURT_FILL)
    cv2.addWeighted(green_fill, 0.85, court_roi, 0.15, 0, court_roi)
    cv2.rectangle(frame, (mx0, my0), (mx0 + map_w, my0 + map_h), HUD_COURT_BORDER, 2, cv2.LINE_AA)

    def _to_map(mx_m: float, my_m: float) -> Tuple[int, int]:
        cx = max(0.0, min(COURT_WIDTH_M, mx_m))
        cy = max(0.0, min(COURT_LENGTH_M, my_m))
        return (
            int(round(mx0 + (cx / COURT_WIDTH_M) * map_w)),
            int(round(my0 + (cy / COURT_LENGTH_M) * map_h)),
        )

    for x1, y1, x2, y2, is_net in COURT_WIREFRAME_SEGMENTS:
        p1 = _to_map(x1, y1)
        p2 = _to_map(x2, y2)
        if is_net:
            cv2.line(frame, p1, p2, HUD_NET_LINE, 2, cv2.LINE_AA)
        else:
            cv2.line(frame, p1, p2, HUD_COURT_LINE, 1, cv2.LINE_AA)

    # 4 distinct colored & numbered player dots on the 2D court map
    dot_r = max(7, int(round(6.8 * s)))
    id_scale = max(0.28, 0.30 * s)
    for label in sorted(player_positions_m.keys()):
        is_obs = True if player_observed is None else player_observed.get(label, True)
        cx_m, cy_m = player_positions_m[label]
        p_dot = _to_map(cx_m, cy_m)
        col = PLAYER_COLORS.get(label, HUD_TEXT_WHITE)
        p_digit = label[-1] if label else "?"
        if is_obs:
            cv2.circle(frame, p_dot, dot_r, col, -1, cv2.LINE_AA)
            cv2.circle(frame, p_dot, dot_r, (255, 255, 255), 1, cv2.LINE_AA)
            (dw, dh), _ = cv2.getTextSize(p_digit, cv2.FONT_HERSHEY_DUPLEX, id_scale, 1)
            cv2.putText(
                frame, p_digit, (p_dot[0] - dw // 2, p_dot[1] + dh // 2),
                cv2.FONT_HERSHEY_DUPLEX, id_scale, (15, 20, 24), 1, cv2.LINE_AA
            )
        else:
            cv2.circle(frame, p_dot, dot_r, col, max(2, int(round(1.5 * s))), cv2.LINE_AA)
            (dw, dh), _ = cv2.getTextSize(p_digit, cv2.FONT_HERSHEY_DUPLEX, id_scale, 1)
            cv2.putText(
                frame, p_digit, (p_dot[0] - dw // 2, p_dot[1] + dh // 2),
                cv2.FONT_HERSHEY_DUPLEX, id_scale, col, 1, cv2.LINE_AA
            )

    # Minimal moving white shuttlecock dot + short fading straight white trail on the 2D court map
    if minimap_shuttle_trail:
        mt_len = len(minimap_shuttle_trail)
        if mt_len >= 2:
            map_tr = frame.copy()
            for i in range(1, mt_len):
                p0 = _to_map(*minimap_shuttle_trail[i - 1])
                p1 = _to_map(*minimap_shuttle_trail[i])
                cv2.line(map_tr, p0, p1, (255, 255, 255), max(1, int(round(1.5 * s))), cv2.LINE_AA)
            cv2.addWeighted(map_tr, 0.55, frame, 0.45, 0, frame)
        s_dot = _to_map(*minimap_shuttle_trail[-1])
        s_r = max(3, int(round(3.5 * s)))
        cv2.circle(frame, s_dot, s_r, (255, 255, 255), -1, cv2.LINE_AA)

    return frame


def has_audio_track(video_path: Path) -> bool:
    """Return True if the video container contains at least one audio stream."""
    try:
        proc = subprocess.run(
            [
                "ffprobe",
                "-v",
                "quiet",
                "-print_format",
                "json",
                "-show_streams",
                str(video_path),
            ],
            capture_output=True,
            text=True,
            timeout=15,
        )
        if proc.returncode != 0 or not proc.stdout:
            return False
        info = json.loads(proc.stdout)
        streams = info.get("streams", [])
        return any(s.get("codec_type") == "audio" for s in streams)
    except Exception:
        return False


def compute_normalized_dimensions(
    disp_w: int,
    disp_h: int,
    max_long: int = 1920,
    max_short: int = 1080,
) -> Tuple[int, int, bool]:
    """Return even (width, height, scaled) clamped to max_long x max_short without upscaling."""
    if disp_w <= 0 or disp_h <= 0:
        return (0, 0, False)

    long_edge = max(disp_w, disp_h)
    short_edge = min(disp_w, disp_h)
    scale = min(1.0, float(max_long) / float(long_edge), float(max_short) / float(short_edge))
    scaled = scale < 1.0

    def _to_even(dim: int) -> int:
        if scaled:
            return max(2, int(round((dim * scale) / 2.0)) * 2)
        return max(2, (dim // 2) * 2)

    return (_to_even(disp_w), _to_even(disp_h), scaled)


_STANDARD_CFR_RATES: Tuple[Tuple[float, str], ...] = (
    (24000.0 / 1001.0, "24000/1001"),
    (24.0, "24"),
    (25.0, "25"),
    (30000.0 / 1001.0, "30000/1001"),
    (30.0, "30"),
    (48.0, "48"),
    (50.0, "50"),
    (60000.0 / 1001.0, "60000/1001"),
    (60.0, "60"),
    (100.0, "100"),
    (120000.0 / 1001.0, "120000/1001"),
    (120.0, "120"),
    (240.0, "240"),
)


def _parse_ffprobe_rate(rate_str: Optional[str]) -> float:
    """Parse an ffprobe rational frame rate like '11079/200' or '60/1'."""
    if not rate_str:
        return 0.0
    try:
        if "/" in rate_str:
            num_s, den_s = rate_str.split("/", 1)
            num, den = float(num_s), float(den_s)
            if den > 0.0 and num > 0.0:
                val = num / den
                return val if math.isfinite(val) else 0.0
            return 0.0
        val = float(rate_str)
        return val if (math.isfinite(val) and val > 0.0) else 0.0
    except Exception:
        return 0.0


def _is_standard_cfr_rate(fps_val: float) -> bool:
    if fps_val <= 0.0 or not math.isfinite(fps_val):
        return False
    return any(abs(fps_val - std) / std <= 0.005 for std, _ in _STANDARD_CFR_RATES)


def _select_cfr_fps(avg_fps: float, r_fps: float = 0.0) -> Tuple[float, str]:
    """Choose a clean standard constant frame rate and FFmpeg -r string."""
    ref = avg_fps if avg_fps > 0.0 else r_fps
    if ref <= 0.0 or not math.isfinite(ref):
        return (30.0, "30")
    for std, std_str in _STANDARD_CFR_RATES:
        if abs(ref - std) / std <= 0.005:
            return (std, std_str)
    if ref <= 36.0:
        return (30.0, "30")
    if ref <= 72.0:
        return (60.0, "60")
    if ref <= 144.0:
        return (120.0, "120")
    rounded = max(24, int(round(ref)))
    return (float(rounded), str(rounded))


def probe_video_stream(video_path: Path) -> Optional[Dict]:
    """Probe container, codec, pixel format, HDR transfer, rotation, VFR, A/V offset, and bitrate via ffprobe."""
    try:
        proc = subprocess.run(
            [
                "ffprobe",
                "-v",
                "quiet",
                "-print_format",
                "json",
                "-show_format",
                "-show_streams",
                str(video_path),
            ],
            capture_output=True,
            text=True,
            timeout=20,
        )
        if proc.returncode != 0 or not proc.stdout:
            return None
        info = json.loads(proc.stdout)
        streams = info.get("streams", [])
        fmt = info.get("format", {})
        vstream = next((s for s in streams if s.get("codec_type") == "video"), None)
        if not vstream:
            return None
        astream = next((s for s in streams if s.get("codec_type") == "audio"), None)

        coded_w = int(vstream.get("width") or 0)
        coded_h = int(vstream.get("height") or 0)

        raw_rot = (vstream.get("tags") or {}).get("rotate")
        if raw_rot is None:
            for sd in vstream.get("side_data_list") or []:
                if "rotation" in sd:
                    raw_rot = sd.get("rotation")
                    break
        try:
            rot_deg = abs(int(round(float(raw_rot)))) % 360 if raw_rot is not None else 0
        except Exception:
            rot_deg = 0

        if rot_deg in (90, 270):
            disp_w, disp_h = coded_h, coded_w
        else:
            disp_w, disp_h = coded_w, coded_h

        try:
            duration = float(vstream.get("duration") or fmt.get("duration") or 0.0)
        except Exception:
            duration = 0.0

        try:
            bit_rate = int(float(vstream.get("bit_rate") or fmt.get("bit_rate") or 0))
        except Exception:
            bit_rate = 0
        if bit_rate <= 0 and duration > 0.0 and video_path.exists():
            bit_rate = int((video_path.stat().st_size * 8) / duration)

        r_fps = _parse_ffprobe_rate(vstream.get("r_frame_rate"))
        avg_fps = _parse_ffprobe_rate(vstream.get("avg_frame_rate"))
        if avg_fps <= 0.0:
            avg_fps = r_fps
        if r_fps <= 0.0:
            r_fps = avg_fps

        try:
            v_start_time = float(vstream.get("start_time") or 0.0)
        except Exception:
            v_start_time = 0.0
        try:
            a_start_time = float(astream.get("start_time") or 0.0) if astream else 0.0
        except Exception:
            a_start_time = 0.0

        is_vfr = False
        if r_fps > 0.0 and avg_fps > 0.0 and abs(r_fps - avg_fps) / max(avg_fps, 1.0) > 0.01:
            is_vfr = True
        elif avg_fps > 0.0 and not _is_standard_cfr_rate(avg_fps):
            is_vfr = True
        else:
            # Lightweight PTS jitter check over first 3s when header rates appear standard
            try:
                pkt_proc = subprocess.run(
                    [
                        "ffprobe",
                        "-v",
                        "quiet",
                        "-select_streams",
                        "v:0",
                        "-read_intervals",
                        "%+3",
                        "-show_entries",
                        "packet=pts_time",
                        "-of",
                        "json",
                        str(video_path),
                    ],
                    capture_output=True,
                    text=True,
                    timeout=8,
                )
                if pkt_proc.returncode == 0 and pkt_proc.stdout:
                    pkts = json.loads(pkt_proc.stdout).get("packets") or []
                    pts_vals = sorted(
                        float(p["pts_time"])
                        for p in pkts
                        if p.get("pts_time") is not None
                    )
                    if len(pts_vals) >= 12:
                        deltas = np.diff(np.array(pts_vals, dtype=np.float64))
                        deltas = deltas[deltas > 1e-4]
                        if len(deltas) >= 8:
                            med_dt = float(np.median(deltas))
                            if med_dt > 0.0 and (float(np.std(deltas)) / med_dt) > 0.08:
                                is_vfr = True
            except Exception:
                pass

        has_audio = astream is not None
        has_av_offset = bool(
            has_audio
            and (
                abs(v_start_time - a_start_time) > 0.025
                or abs(v_start_time) > 0.05
                or abs(a_start_time) > 0.05
            )
        )

        return {
            "codec_name": (vstream.get("codec_name") or "").lower(),
            "pix_fmt": (vstream.get("pix_fmt") or "").lower(),
            "color_transfer": (vstream.get("color_transfer") or "").lower(),
            "coded_w": coded_w,
            "coded_h": coded_h,
            "disp_w": disp_w,
            "disp_h": disp_h,
            "rotation": rot_deg,
            "duration": duration,
            "bit_rate": bit_rate,
            "has_audio": has_audio,
            "r_fps": r_fps,
            "avg_fps": avg_fps,
            "is_vfr": is_vfr,
            "v_start_time": v_start_time,
            "a_start_time": a_start_time,
            "has_av_offset": has_av_offset,
        }
    except Exception:
        return None


def needs_worker_normalization(meta: Dict, file_suffix: str) -> Tuple[bool, List[str]]:
    """Return (needs_norm, reasons) for skipping already-compact <=1080p 8-bit CFR H.264 MP4 inputs."""
    reasons: List[str] = []
    if file_suffix.lower() != ".mp4":
        reasons.append("container")
    if meta.get("codec_name") != "h264":
        reasons.append("codec")
    if meta.get("pix_fmt") not in ("yuv420p", "yuvj420p"):
        reasons.append("pix_fmt")
    if meta.get("color_transfer") in ("arib-std-b67", "smpte2084"):
        reasons.append("hdr")
    if int(meta.get("rotation", 0) or 0) != 0:
        reasons.append("rotation")
    if bool(meta.get("is_vfr", False)):
        reasons.append("vfr")
    if bool(meta.get("has_av_offset", False)):
        reasons.append("av_offset")

    disp_w = int(meta.get("disp_w", 0) or 0)
    disp_h = int(meta.get("disp_h", 0) or 0)
    _, _, scaled = compute_normalized_dimensions(disp_w, disp_h)
    if scaled:
        reasons.append("resolution")
    if int(meta.get("bit_rate", 0) or 0) > 16_000_000:
        reasons.append("bitrate")

    return (len(reasons) > 0, reasons)


def normalize_input_video_if_needed(
    input_path: Path,
    work_dir: Path,
    progress_callback: Optional[Callable[[int, str], None]] = None,
) -> Tuple[Path, Optional[Path]]:
    """
    Normalize non-MP4 / >1080p / non-H.264 / 10-bit HDR / rotated / VFR / A-V offset /
    high-bitrate videos to max-1080p 8-bit yuv420p CFR H.264 MP4 + synced AAC.
    Returns (path_to_use, temp_file_to_cleanup_or_None).
    """
    meta = probe_video_stream(input_path)
    if meta is None:
        return (input_path, None)

    needs_norm, reasons = needs_worker_normalization(meta, input_path.suffix)
    if not needs_norm:
        return (input_path, None)

    if progress_callback is not None:
        progress_callback(10, "Normalizing & syncing video/audio")

    disp_w = int(meta.get("disp_w", 0) or 0)
    disp_h = int(meta.get("disp_h", 0) or 0)
    tw, th, scaled = compute_normalized_dimensions(disp_w, disp_h)
    target_fps, target_fps_str = _select_cfr_fps(
        float(meta.get("avg_fps", 0.0) or 0.0),
        float(meta.get("r_fps", 0.0) or 0.0),
    )

    work_dir.mkdir(parents=True, exist_ok=True)
    fd, tmp_name = tempfile.mkstemp(prefix="feiq_norm_", suffix=".mp4", dir=str(work_dir))
    os.close(fd)
    norm_path = Path(tmp_name)

    vf_parts: List[str] = []
    if tw > 0 and th > 0 and (scaled or tw != disp_w or th != disp_h):
        vf_parts.append(f"scale={tw}:{th}:flags=lanczos")
    vf_parts.append("format=yuv420p")
    vf_str = ",".join(vf_parts)

    base_cmd = [
        "ffmpeg",
        "-y",
        "-fflags",
        "+genpts",
        "-i",
        str(input_path),
        "-vf",
        vf_str,
        "-fps_mode",
        "cfr",
        "-r",
        target_fps_str,
        "-avoid_negative_ts",
        "make_zero",
        "-c:v",
        "libx264",
        "-preset",
        "veryfast",
        "-crf",
        "22",
        "-pix_fmt",
        "yuv420p",
        "-movflags",
        "+faststart",
    ]

    try:
        if meta.get("has_audio"):
            proc = subprocess.run(
                base_cmd
                + [
                    "-map",
                    "0:v:0",
                    "-map",
                    "0:a:0?",
                    "-af",
                    "aresample=async=1:first_pts=0",
                    "-c:a",
                    "aac",
                    "-b:a",
                    "160k",
                    "-shortest",
                    str(norm_path),
                ],
                capture_output=True,
                text=True,
            )
            if proc.returncode != 0:
                proc = subprocess.run(
                    base_cmd + ["-map", "0:v:0", "-an", str(norm_path)],
                    capture_output=True,
                    text=True,
                )
        else:
            proc = subprocess.run(
                base_cmd + ["-map", "0:v:0", "-an", str(norm_path)],
                capture_output=True,
                text=True,
            )

        if proc.returncode == 0 and norm_path.exists() and norm_path.stat().st_size > 0:
            in_mb = input_path.stat().st_size / (1024 * 1024)
            out_mb = norm_path.stat().st_size / (1024 * 1024)
            print(
                f"[FeatherIQ] Normalized input ({', '.join(reasons)}): "
                f"{in_mb:.1f} MB -> {out_mb:.1f} MB ({tw}x{th} @ {target_fps:.2f} fps CFR)"
            )
            return (norm_path, norm_path)

        print(
            f"[FeatherIQ] Input normalization failed; using original file: "
            f"{(proc.stderr or '')[-400:]}"
        )
        norm_path.unlink(missing_ok=True)
        return (input_path, None)
    except Exception as exc:
        print(f"[FeatherIQ] Input normalization skipped ({exc}); using original file.")
        norm_path.unlink(missing_ok=True)
        return (input_path, None)


def analyze_video(
    input_path: Path,
    output_path: Path,
    court_corners: List[List[float]],
    match_format: str = "doubles",
    calibration_preset: str = "full_doubles",
    model_weights: Optional[str] = None,
    use_tracknet: bool = True,
    progress_callback: Optional[Callable[[int, str], None]] = None,
    player_anchors: Optional[Dict[str, Dict]] = None,
) -> Dict:
    """Run the full 2-pass Vision AI pipeline and return structured metrics + shots."""
    def _report(pct: int, stage: str) -> None:
        if progress_callback is not None:
            progress_callback(max(0, min(100, int(pct))), stage)

    work_input_path, temp_norm_path = normalize_input_video_if_needed(
        input_path, output_path.parent, progress_callback=_report
    )

    try:
        if temp_norm_path is None:
            _report(10, "Initializing court calibration & AI models")
        else:
            _report(12, "Initializing court calibration & AI models")
        cap = cv2.VideoCapture(str(work_input_path))
        if not cap.isOpened():
            raise RuntimeError(f"Could not open video: {work_input_path}")

        fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
        width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        cap.release()
        work_meta = probe_video_stream(work_input_path)
        if work_meta is not None:
            _, out_fps_str = _select_cfr_fps(
                float(work_meta.get("avg_fps", fps) or fps),
                float(work_meta.get("r_fps", fps) or fps),
            )
        else:
            _, out_fps_str = _select_cfr_fps(float(fps), float(fps))

        speed_confidence = classify_fps_confidence(fps)
        _, cal_dst = _resolve_calibration_points(
            court_corners, width, height, calibration_preset=calibration_preset
        )
        H = build_homography(court_corners, width, height, calibration_preset=calibration_preset)
        H_inv = invert_homography(H, calibration_preset=calibration_preset, dst_coords=cal_dst)
        airspace_poly = build_court_airspace_polygon(H_inv, width, height)

        far_l = project_to_image(H_inv, 0.0, 0.0) or (width * 0.35, height * 0.75)
        far_r = project_to_image(H_inv, COURT_WIDTH_M, 0.0) or (width * 0.65, height * 0.75)
        near_l = project_to_image(H_inv, 0.0, COURT_LENGTH_M)
        near_r = project_to_image(H_inv, COURT_WIDTH_M, COURT_LENGTH_M)

        far_floor_y = 0.5 * (far_l[1] + far_r[1])
        f_px_cal, z_far_cal = calibrate_camera_pinhole(H_inv, width)
        net_l = project_to_image(H_inv, 0.0, NET_Y_M)
        net_r = project_to_image(H_inv, COURT_WIDTH_M, NET_Y_M)
        if net_l is not None and net_r is not None:
            net_floor_y = 0.5 * (net_l[1] + net_r[1])
            net_tape_y = max(
                0.05 * height,
                min(
                    0.90 * height,
                    net_floor_y - 1.55 * pinhole_ppm_at_y(f_px_cal, z_far_cal, NET_Y_M),
                ),
            )
        else:
            net_floor_y = far_floor_y + 0.02 * height
            net_tape_y = far_floor_y - 0.16 * height

        if near_l is None or near_r is None or max(near_l[1], near_r[1]) >= height * 0.92:
            max_floor_y_px = height
        else:
            max_floor_y_px = min(height, int(round(max(near_l[1], near_r[1]) + 0.02 * height)))

        pose_weights = model_weights or str(Path(__file__).resolve().parent / "yolo11n-pose.pt")
        pose_model = YOLO(pose_weights)

        # Pass 1a: Court-masked shuttle candidate extraction + optional YOLO11s-ball fusion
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

        print(f"[FeatherIQ] Pass 1a: Running {shuttle_engine_name} shuttle tracker (court-masked)...")
        ball_weights = ensure_ball_weights() if use_tracknet else None
        shuttle_end_pct = 26 if ball_weights is not None else 34
        frame_candidates = shuttle_tracker.track_video_candidates(  # type: ignore[attr-defined]
            work_input_path,
            airspace_polygon=airspace_poly,
            max_floor_y_px=max_floor_y_px,
            progress_callback=lambda frac: _report(
                14 + int(round((shuttle_end_pct - 14) * frac)),
                f"Tracking shuttlecock ({shuttle_engine_name})",
            ),
        )

        if use_tracknet and ball_weights is not None:
            try:
                yolo_ball = YoloBallDetector(ball_weights)
                yolo_cands = yolo_ball.track_video_candidates(
                    work_input_path,
                    airspace_polygon=airspace_poly,
                    max_floor_y_px=max_floor_y_px,
                    progress_callback=lambda frac: _report(
                        26 + int(round(8 * frac)),
                        "Detecting shuttlecock (YOLO11s-Ball)",
                    ),
                )
                frame_candidates = fuse_shuttle_candidates(
                    frame_candidates, yolo_cands, width, max_per_frame=6
                )
                shuttle_engine_name = f"{shuttle_engine_name}+YOLO11sBall"
            except Exception as exc:
                print(f"[FeatherIQ] YoloBallDetector skipped ({exc}); using {shuttle_engine_name} only.")

        # Pass 1b: 2-zone Near + zoomed Far player tracking (recognizes all 4 court players)
        print("[FeatherIQ] Pass 1b: Running 2-zone (Near + zoomed Far) YOLO11n-pose player tracking...")
        frame_players, distances_m = track_court_players_two_zone(
            work_input_path,
            pose_model,
            H,
            H_inv,
            match_format,
            fps,
            width,
            height,
            progress_callback=lambda frac: _report(
                34 + int(round(24 * frac)),
                "Tracking players & footwork",
            ),
            player_anchors=player_anchors,
        )
        total_frames = len(frame_players)

        if len(frame_candidates) < total_frames:
            frame_candidates.extend([[]] * (total_frames - len(frame_candidates)))
        elif len(frame_candidates) > total_frames:
            frame_candidates = frame_candidates[:total_frames]

        _report(58, "Solving ballistic shuttle arcs")
        ballistic_pts, arc_ids, flight_arcs = build_ballistic_arcs(
            frame_candidates, fps, width, height, net_tape_y=net_tape_y
        )
        frame_candidates, rescued_n = rescue_blurred_shuttle_candidates(
            work_input_path,
            frame_candidates,
            flight_arcs,
            fps,
            width,
            height,
            airspace_polygon=airspace_poly,
            max_floor_y_px=max_floor_y_px,
        )
        if rescued_n > 0:
            print(f"[FeatherIQ] Rescued {rescued_n} blurred shuttle detections in ballistic corridors.")
            ballistic_pts, arc_ids, flight_arcs = build_ballistic_arcs(
                frame_candidates, fps, width, height, net_tape_y=net_tape_y
            )
        detection_rate = round(
            sum(1 for p in ballistic_pts if p is not None) / max(1, total_frames), 3
        )

        _report(61, "Segmenting rallies & classifying shots")
        rally_hits_full, active_intervals = segment_rally_hits_state_machine(
            flight_arcs,
            ballistic_pts,
            frame_players,
            fps,
            width,
            height,
            match_format,
            far_corridor_x=(far_l[0], far_r[0]),
            airspace_polygon=airspace_poly,
            net_tape_y=net_tape_y,
            net_floor_y=net_floor_y,
            H=H,
        )
        hits_simple = [(hf, lbl) for (hf, lbl, _, _) in rally_hits_full]
        arc_by_hit = {hf: arc for (hf, _, _, arc) in rally_hits_full}

        shots = build_shot_events(
            hits_simple,
            ballistic_pts,
            frame_players,
            H,
            H_inv,
            fps,
            height,
            frame_w=width,
            arc_by_hit=arc_by_hit,
            net_tape_y=net_tape_y,
        )

        minimap_shuttle_pts = compute_minimap_shuttle_positions(
            shots, ballistic_pts, H_inv, total_frames
        )

        shot_type_counts: Dict[str, int] = {t: 0 for t in ALL_SHOT_TYPES}
        for s in shots:
            shot_type_counts[s.shot_type] = shot_type_counts.get(s.shot_type, 0) + 1
        players_tracked = sorted(
            {lbl for p_map in frame_players for lbl in p_map.keys()}
        )
        active_range = (shots[0].hit_frame, shots[-1].end_frame) if shots else None
        doubles_formation = (
            compute_doubles_formation_stats(frame_players, active_range)
            if match_format == "doubles"
            else None
        )
        if active_intervals:
            rally_active_sec = round(
                sum(max(1, e - s + 1) for s, e in active_intervals) / max(fps, 1.0),
                1,
            )
        elif shots:
            rally_active_sec = round(
                (shots[-1].end_frame - shots[0].hit_frame) / max(fps, 1.0), 1
            )
        else:
            rally_active_sec = 0.0
        dead_time_sec = round(max(0.0, (total_frames / max(fps, 1.0)) - rally_active_sec), 1)

        # Pass 2: Render glassmorphic HUD overlays directly into synced FFmpeg H.264/AAC pipe
        _report(64, "Rendering analytics HUD overlay & encoding MP4")
        print(
            f"[FeatherIQ] Pass 2: Rendering HUD ({len(shots)} shots, players={players_tracked})..."
        )
        output_path.parent.mkdir(parents=True, exist_ok=True)
        src_has_audio = has_audio_track(work_input_path)

        def _render_pass_to_ffmpeg(with_audio: bool) -> Tuple[bool, str]:
            cmd = [
                "ffmpeg",
                "-y",
                "-loglevel",
                "warning",
                "-nostats",
                "-f",
                "rawvideo",
                "-pix_fmt",
                "bgr24",
                "-s",
                f"{width}x{height}",
                "-framerate",
                out_fps_str,
                "-i",
                "pipe:0",
            ]
            if with_audio:
                cmd.extend(["-i", str(work_input_path)])
            cmd.extend(["-map", "0:v:0"])
            if with_audio:
                cmd.extend(["-map", "1:a:0?"])
            cmd.extend(
                [
                    "-c:v",
                    "libx264",
                    "-preset",
                    "fast",
                    "-crf",
                    "23",
                    "-pix_fmt",
                    "yuv420p",
                    "-fps_mode",
                    "cfr",
                ]
            )
            if with_audio:
                cmd.extend(
                    [
                        "-c:a",
                        "aac",
                        "-b:a",
                        "160k",
                        "-af",
                        "aresample=async=1:first_pts=0",
                        "-shortest",
                    ]
                )
            else:
                cmd.extend(["-an"])
            cmd.extend(["-movflags", "+faststart", str(output_path)])

            proc = subprocess.Popen(
                cmd,
                stdin=subprocess.PIPE,
                stdout=subprocess.DEVNULL,
                stderr=subprocess.PIPE,
            )
            stderr_chunks: List[bytes] = []

            def _drain_stderr() -> None:
                if proc.stderr is None:
                    return
                try:
                    while True:
                        chunk = proc.stderr.read(4096)
                        if not chunk:
                            break
                        stderr_chunks.append(chunk)
                except Exception:
                    pass

            err_thread = threading.Thread(target=_drain_stderr, daemon=True)
            err_thread.start()

            cap_p2 = cv2.VideoCapture(str(work_input_path))
            trail: List[Tuple[float, float]] = []
            trail_arc_id = 0
            minimap_trail: List[Tuple[float, float]] = []
            shot_ptr = 0
            active_shot: Optional[ShotEvent] = None
            active_shot_count = 0
            running_type_counts: Dict[str, int] = {t: 0 for t in ALL_SHOT_TYPES}

            max_trail_step = 0.11 * width
            frame_idx = 0
            pipe_broken = False
            try:
                while True:
                    ret, frame = cap_p2.read()
                    if not ret:
                        break

                    hit_just_happened = False
                    while shot_ptr < len(shots) and shots[shot_ptr].hit_frame <= frame_idx:
                        active_shot = shots[shot_ptr]
                        active_shot_count = shot_ptr + 1
                        running_type_counts[active_shot.shot_type] = (
                            running_type_counts.get(active_shot.shot_type, 0) + 1
                        )
                        shot_ptr += 1
                        hit_just_happened = True

                    # Reset trail across gaps, arc changes, or hits so it NEVER draws false lines/hooks
                    s_pt = ballistic_pts[frame_idx] if frame_idx < len(ballistic_pts) else None
                    cur_arc_id = arc_ids[frame_idx] if frame_idx < len(arc_ids) else 0
                    if s_pt is None or cur_arc_id == 0:
                        trail.clear()
                        trail_arc_id = 0
                    else:
                        if (
                            hit_just_happened
                            or cur_arc_id != trail_arc_id
                            or (
                                trail
                                and math.hypot(s_pt[0] - trail[-1][0], s_pt[1] - trail[-1][1]) > max_trail_step
                            )
                        ):
                            trail.clear()
                            trail_arc_id = cur_arc_id
                        trail.append(s_pt)
                        if len(trail) > 7:
                            trail.pop(0)

                    m_pt = minimap_shuttle_pts[frame_idx] if frame_idx < len(minimap_shuttle_pts) else None
                    if m_pt is None:
                        minimap_trail.clear()
                    else:
                        if hit_just_happened:
                            minimap_trail = [m_pt]
                        else:
                            minimap_trail.append(m_pt)
                            if len(minimap_trail) > 6:
                                minimap_trail.pop(0)

                    p_data = frame_players[frame_idx] if frame_idx < len(frame_players) else {}
                    p_px = {lbl: d["foot_px"] for lbl, d in p_data.items()}
                    p_m = {lbl: d["court_m"] for lbl, d in p_data.items()}
                    p_obs = {lbl: bool(d.get("observed", True)) for lbl, d in p_data.items()}
                    p_heads = {lbl: d["head_px"] for lbl, d in p_data.items() if "head_px" in d}

                    annotated = draw_hud(
                        frame,
                        H_inv,
                        p_px,
                        p_m,
                        running_type_counts,
                        trail,
                        minimap_trail,
                        active_shot,
                        active_shot_count,
                        speed_confidence,
                        player_observed=p_obs,
                        player_heads_px=p_heads,
                    )
                    if proc.stdin is not None:
                        try:
                            proc.stdin.write(annotated.tobytes())
                        except BrokenPipeError:
                            pipe_broken = True
                            break
                    frame_idx += 1
                    if total_frames > 0 and frame_idx % 15 == 0:
                        _report(
                            64 + int(round(19 * min(1.0, float(frame_idx) / float(total_frames)))),
                            "Rendering analytics HUD overlay & encoding MP4",
                        )
            finally:
                cap_p2.release()
                if proc.stdin is not None:
                    try:
                        proc.stdin.close()
                    except Exception:
                        pass

            proc.wait()
            err_thread.join(timeout=2.0)
            if proc.stderr is not None:
                try:
                    proc.stderr.close()
                except Exception:
                    pass
            stderr_txt = b"".join(stderr_chunks).decode("utf-8", errors="replace")
            ok = (not pipe_broken) and proc.returncode == 0 and output_path.exists() and output_path.stat().st_size > 0
            return ok, stderr_txt

        ok_render, err_txt = _render_pass_to_ffmpeg(src_has_audio)
        if not ok_render and src_has_audio:
            print(
                "[FeatherIQ] Audio muxing failed; falling back to video-only export: "
                + err_txt[-500:]
            )
            ok_render, err_txt = _render_pass_to_ffmpeg(False)
        if not ok_render:
            raise RuntimeError(f"FFmpeg video export failed: {err_txt[-500:]}")

        _report(85, "Video analysis complete")

        summary = {
            "fps": round(fps, 2),
            "speed_confidence": speed_confidence,
            "total_shots": len(shots),
            "max_speed_kmh": max((s.speed_kmh for s in shots if s.speed_kmh is not None), default=None),
            "avg_quality_score": round(
                sum(s.quality_score for s in shots) / len(shots), 1
            ) if shots else 0.0,
            "distance_covered_ft": {k: round(v * 3.28084, 1) for k, v in distances_m.items()},
            "shot_type_counts": shot_type_counts,
            "players_tracked": players_tracked,
            "shuttle_tracker": shuttle_engine_name,
            "shuttle_detection_rate": detection_rate,
            "calibration_preset": calibration_preset,
            "total_frames": total_frames,
            "rally_active_sec": rally_active_sec,
            "dead_time_sec": dead_time_sec,
            **({"doubles_formation_pct": doubles_formation} if doubles_formation is not None else {}),
        }

        return {
            "summary": summary,
            "shots": [asdict(s) for s in shots],
        }
    finally:
        if temp_norm_path is not None:
            temp_norm_path.unlink(missing_ok=True)


def _parse_corners_arg(raw: str) -> List[List[float]]:
    path = Path(raw)
    text = path.read_text(encoding="utf-8") if path.exists() else raw
    parsed = json.loads(text)
    if not isinstance(parsed, list) or len(parsed) < 4:
        raise ValueError("--corners must be a JSON array of at least 4 calibration points.")
    if len(parsed) > 4 and not all(isinstance(pt, (list, tuple)) and len(pt) >= 4 for pt in parsed):
        raise ValueError("--corners with >4 points requires [nx, ny, mx, my] tuples.")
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
        choices=list(CALIBRATION_PRESETS.keys()) + ["custom"],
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
            speed_disp = f"{s['speed_kmh']:5.1f} km/h" if s["speed_kmh"] is not None else "   -- km/h"
            prov_tag = s.get("speed_provenance", "unavailable")
            print(
                f"  #{s['shot_number']:02d} {s['timestamp_sec']:5.2f}s | {s['player_label']} | "
                f"{s['shot_type']:<5} | {speed_disp} ({prov_tag}) | Q={s['quality_score']}/10 | "
                f"({s['landing_x_m']:.2f}m, {s['landing_y_m']:.2f}m){err_tag}"
            )
    else:
        print("\nNo shots detected.")
