"""
FeatherIQ Computer Vision Pipeline (v3)
Decoupled SAM 2.1 + Audio Impact DSP + Gemini Multimodal Video/Audio architecture:
  1. Validates and builds court homography from 4 preset corners or 4-22 custom BWF points.
  2. Normalizes VFR / HDR / rotated / non-H.264 / A-V-offset inputs to CFR H.264 + synced AAC.
  3. Tracks P1-P4 (or P1-P2 singles) continuously via SAM 2.1 Video Predictor
     (initialized from player_anchors boxes or single-frame YOLO person boxes).
  4. Extracts sharp acoustic racket-impact peaks and sends a compact P1-P4 labeled
     preview video + audio track to Gemini for shot timing, hitter ID, and shot typing.
  5. Computes honest AVG HORIZONTAL EST. speeds between consecutive opposite-side contacts
     (no TrackNetV3, no shuttle trail, no minimap shuttle dot).
  6. Renders a clean @badmintines-style glassmorphic HUD (Shuttle Speed, Active Shot Badge,
     Shot Count / Rally Total, Shot Types Breakdown, 2D Court Map) directly into a synced
     FFmpeg H.264/AAC pipe, and optionally saves/rerenders from a JSON cache.
"""

from __future__ import annotations

import argparse
import json
import math
import os
import subprocess
import tempfile
import threading
import time
from dataclasses import asdict, dataclass
from functools import lru_cache
from pathlib import Path
from typing import Callable, Dict, List, Optional, Tuple

import cv2
import numpy as np

from gemini_shots import (
    ALL_SHOT_TYPES,
    analyze_shots_with_gemini,
    build_shots_and_speeds,
    detect_audio_impact_peaks,
    gate_and_augment_candidates_with_pose,
    prepare_shot_candidates,
    render_labeled_preview_video,
)
from cv_shot_detector import (
    classify_shots_kinematics,
    detect_shots_deterministic,
)
from sam_tracker import (
    extract_player_swing_kinematics,
    reproject_tracks_with_homographies,
    track_players_sam2,
)
from shuttle_window import track_shuttle_full_clip, track_shuttle_post_hit_windows


def _resolve_shot_detector(shot_detector: Optional[str]) -> str:
    raw = (shot_detector or os.getenv("FEATHERIQ_SHOT_DETECTOR", "cv") or "cv").strip().lower()
    if raw not in ("gemini", "cv"):
        raise ValueError(f"Unsupported shot_detector '{raw}'. Expected 'gemini' or 'cv'.")
    return raw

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

SHOT_SHORT_CODE = {
    "Serve": "SRV",
    "Clear": "CLR",
    "Lift": "LFT",
    "Drop": "DRP",
    "Drive": "DRV",
    "Smash": "SMH",
    "Net": "NET",
}

# OpenCV BGR palette matching @badmintines (DfBjqZqNzr2) dark glass HUD
HUD_GLASS_BG = (22, 22, 24)
HUD_GLASS_BORDER = (118, 120, 124)
HUD_TEXT_MUTED = (176, 178, 182)
HUD_TEXT_WHITE = (250, 250, 250)
HUD_LIME_ACCENT = (76, 230, 200)     # Neon lime-yellow (BGR)
HUD_COURT_FILL = (42, 62, 34)        # Dark slate-green court fill
HUD_COURT_BORDER = (225, 228, 224)
HUD_COURT_LINE = (195, 202, 198)
HUD_NET_LINE = (225, 228, 224)

# 4 player colors (BGR) matching reference reel
PLAYER_COLORS = {
    "P1": (76, 230, 200),   # Neon lime-yellow
    "P2": (197, 209, 79),   # Cyan-teal
    "P3": (248, 140, 124),  # Periwinkle / lavender-blue
    "P4": (120, 113, 240),  # Coral / salmon
}

# Shot-type accent colors (BGR)
SHOT_TYPE_COLORS = {
    "Smash": (120, 113, 240),  # Coral
    "Drive": (248, 140, 124),  # Periwinkle
    "Lift": (76, 230, 200),    # Lime-yellow
    "Clear": (197, 209, 79),   # Cyan-teal
    "Drop": (80, 195, 250),    # Amber
    "Net": (165, 235, 130),    # Mint
    "Serve": (235, 235, 235),  # Off-white
}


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
    contact_posture: str = "mid"
    court_zone: str = "mid"
    speed_provenance: str = "unavailable"


def classify_fps_confidence(fps: float) -> str:
    """Return speed confidence tier based on source video frame rate."""
    if fps >= 100.0:
        return "high"
    if fps >= 50.0:
        return "medium"
    return "estimated"


# ---------------------------------------------------------------------------
# Homography Calibration & Pinhole Depth Scaling
# ---------------------------------------------------------------------------

def _resolve_calibration_points(
    norm_corners: List[List[float]],
    frame_w: int,
    frame_h: int,
    calibration_preset: str = "full_doubles",
) -> Tuple[np.ndarray, np.ndarray]:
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
            sq_errs.append((pred_x - float(dst_f[i, 0])) ** 2 + (pred_y - float(dst_f[i, 1])) ** 2)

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
    pt = np.array([[[px, py]]], dtype=np.float32)
    mapped = cv2.perspectiveTransform(pt, H)[0][0]
    return float(mapped[0]), float(mapped[1])


def project_to_court_safe(
    H: np.ndarray, px: float, py: float
) -> Optional[Tuple[float, float]]:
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
    denom = float(H_inv[2, 0] * mx + H_inv[2, 1] * my + H_inv[2, 2])
    if denom <= 1e-5:
        return None
    px = float((H_inv[0, 0] * mx + H_inv[0, 1] * my + H_inv[0, 2]) / denom)
    py = float((H_inv[1, 0] * mx + H_inv[1, 1] * my + H_inv[1, 2]) / denom)
    if not (math.isfinite(px) and math.isfinite(py)):
        return None
    return px, py


def calibrate_camera_pinhole(H_inv: np.ndarray, frame_w: int) -> Tuple[float, float]:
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
        return (
            float(np.median([e[0] for e in estimates])),
            float(np.median([e[1] for e in estimates])),
        )
    return 0.85 * frame_w, 18.0


def pinhole_ppm_at_y(f_px: float, z_far_m: float, y_m: float) -> float:
    y_clamped = max(0.0, min(COURT_LENGTH_M, y_m))
    z_m = max(3.4, z_far_m - y_clamped)
    return max(12.0, f_px / z_m)


def pixels_per_meter_at_court(H_inv: np.ndarray, mx: float, my: float) -> float:
    p1 = project_to_image(H_inv, mx - 0.5, my)
    p2 = project_to_image(H_inv, mx + 0.5, my)
    if p1 is not None and p2 is not None:
        return max(10.0, math.hypot(p2[0] - p1[0], p2[1] - p1[1]))
    return 60.0


# ---------------------------------------------------------------------------
# Telemetry Helpers
# ---------------------------------------------------------------------------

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


def compute_distance_covered_ft(
    frame_players: List[Dict[str, Dict]],
    rally_start_frame: int,
    rally_end_frame: int,
) -> Dict[str, float]:
    """Compute smoothed total court displacement in feet per player within the rally window."""
    if not frame_players:
        return {}
    s_f = max(0, min(len(frame_players) - 1, rally_start_frame))
    e_f = max(s_f, min(len(frame_players) - 1, rally_end_frame))
    dist_m: Dict[str, float] = {}
    prev_pos: Dict[str, Tuple[float, float]] = {}

    for f in range(s_f, e_f + 1):
        pdata = frame_players[f]
        for lbl, d in pdata.items():
            if not d.get("observed", True):
                continue
            cur = d["court_m"]
            if lbl in prev_pos:
                step = math.hypot(cur[0] - prev_pos[lbl][0], cur[1] - prev_pos[lbl][1])
                if 0.015 <= step <= 0.45:
                    dist_m[lbl] = dist_m.get(lbl, 0.0) + step
            prev_pos[lbl] = cur

    return {k: round(v * 3.28084, 1) for k, v in sorted(dist_m.items())}


# ---------------------------------------------------------------------------
# Glassmorphic HUD Renderer (@badmintines layout + Shot Types)
# ---------------------------------------------------------------------------

@lru_cache(maxsize=64)
def _rounded_rect_mask_and_contours(w: int, h: int, r: int) -> Tuple[np.ndarray, Tuple[np.ndarray, ...]]:
    mask = np.zeros((h, w), dtype=np.uint8)
    r = max(2, min(r, w // 2 - 1, h // 2 - 1))
    cv2.rectangle(mask, (r, 0), (w - r, h), 255, -1)
    cv2.rectangle(mask, (0, r), (w, h - r), 255, -1)
    for cx, cy in ((r, r), (w - r - 1, r), (r, h - r - 1), (w - r - 1, h - r - 1)):
        cv2.circle(mask, (cx, cy), r, 255, -1, cv2.LINE_AA)
    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    return mask, tuple(contours)


def _rounded_rect_mask(w: int, h: int, r: int) -> np.ndarray:
    mask, _ = _rounded_rect_mask_and_contours(w, h, r)
    return mask


def _draw_glass_card(
    frame: np.ndarray,
    x0: int,
    y0: int,
    x1: int,
    y1: int,
    alpha: float = 0.72,
    radius: int = 12,
) -> None:
    fh, fw = frame.shape[:2]
    x0, y0 = max(0, x0), max(0, y0)
    x1, y1 = min(fw, x1), min(fh, y1)
    cw, ch = x1 - x0, y1 - y0
    if cw < 10 or ch < 10:
        return

    roi = frame[y0:y1, x0:x1]
    mask, contours = _rounded_rect_mask_and_contours(cw, ch, radius)
    bg = np.full_like(roi, HUD_GLASS_BG)
    blended = cv2.addWeighted(bg, alpha, roi, 1.0 - alpha, 0)
    roi[mask > 0] = blended[mask > 0]

    border_layer = roi.copy()
    cv2.drawContours(border_layer, contours, -1, HUD_GLASS_BORDER, 1, cv2.LINE_AA)
    cv2.addWeighted(border_layer, 0.55, roi, 0.45, 0, roi)


def _draw_dashed_line(
    img: np.ndarray,
    p1: Tuple[int, int],
    p2: Tuple[int, int],
    color: Tuple[int, int, int],
    thickness: int = 1,
    dash_px: int = 6,
    gap_px: int = 4,
) -> None:
    x1, y1 = p1
    x2, y2 = p2
    length = math.hypot(x2 - x1, y2 - y1)
    if length < 1.0:
        return
    dx = (x2 - x1) / length
    dy = (y2 - y1) / length
    pos = 0.0
    while pos < length:
        end = min(length, pos + dash_px)
        a = (int(round(x1 + dx * pos)), int(round(y1 + dy * pos)))
        b = (int(round(x1 + dx * end)), int(round(y1 + dy * end)))
        cv2.line(img, a, b, color, thickness, cv2.LINE_AA)
        pos += dash_px + gap_px


def estimate_camera_homographies(
    video_path: Path,
    H_ref: np.ndarray,
    H_inv_ref: np.ndarray,
    frame_players: List[Dict[str, Dict]],
    orig_w: int,
    orig_h: int,
    ref_frame_idx: int = 0,
    static_thresh_px: float = 1.0,
) -> Tuple[List[np.ndarray], List[np.ndarray], Dict]:
    """
    Lightweight per-frame background stabilization compensating for camera shake / micro-pan:
      - Masks out P1-P4 padded SAM boxes
      - Tracks static court/background Shi-Tomasi corners bidirectionally from ref_frame_idx
        via forward-backward calcOpticalFlowPyrLK
      - Fast static-frame bypass (H_t = H_ref) whenever median pixel shift < static_thresh_px
      - RANSAC homography fit (with similarity/affine partial fallback) & periodic corner refresh
    """
    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        n = max(1, len(frame_players))
        return (
            [H_ref.copy() for _ in range(n)],
            [H_inv_ref.copy() for _ in range(n)],
            {"camera_stabilized": False, "moved_frames_pct": 0.0, "median_shift_px": 0.0, "max_shift_px": 0.0},
        )

    grays: List[np.ndarray] = []
    scale = min(1.0, 640.0 / float(max(1, max(orig_w, orig_h))))
    sw = max(2, int(round(orig_w * scale)))
    sh = max(2, int(round(orig_h * scale)))
    try:
        while True:
            ok, fr = cap.read()
            if not ok or fr is None:
                break
            g = cv2.cvtColor(fr, cv2.COLOR_BGR2GRAY)
            if scale < 0.999:
                g = cv2.resize(g, (sw, sh), interpolation=cv2.INTER_AREA)
            grays.append(g)
    finally:
        cap.release()

    total = len(grays)
    if total == 0:
        return [], [], {"camera_stabilized": False, "moved_frames_pct": 0.0, "median_shift_px": 0.0, "max_shift_px": 0.0}

    ref_idx = max(0, min(total - 1, int(ref_frame_idx)))
    inv_scale = 1.0 / max(1e-6, scale)
    lk_params = dict(
        winSize=(21, 21),
        maxLevel=3,
        criteria=(cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_COUNT, 20, 0.03),
    )

    # Restrict static-background corners strictly to the calibrated court-floor polygon
    # (plus a 0.45m apron) so broadcast overlays, pillarboxes, and crowd never corrupt H_t.
    court_floor_mask = np.zeros((sh, sw), dtype=np.uint8)
    floor_pts: List[List[int]] = []
    for mx in np.linspace(-0.45, COURT_WIDTH_M + 0.45, 13):
        for my in np.linspace(-0.45, COURT_LENGTH_M + 0.45, 25):
            denom = float(H_inv_ref[2, 0] * mx + H_inv_ref[2, 1] * my + H_inv_ref[2, 2])
            if denom <= 0.05:
                continue
            px = float(H_inv_ref[0, 0] * mx + H_inv_ref[0, 1] * my + H_inv_ref[0, 2]) / denom
            py = float(H_inv_ref[1, 0] * mx + H_inv_ref[1, 1] * my + H_inv_ref[1, 2]) / denom
            if -0.02 * orig_w <= px <= 1.02 * orig_w and -0.02 * orig_h <= py <= 1.02 * orig_h:
                sx = max(0, min(sw - 1, int(round(px * scale))))
                sy = max(0, min(sh - 1, int(round(py * scale))))
                floor_pts.append([sx, sy])
    if len(floor_pts) >= 4:
        hull = cv2.convexHull(np.array(floor_pts, dtype=np.int32))
        cv2.fillConvexPoly(court_floor_mask, hull, 255)
    else:
        court_floor_mask[:, :] = 255

    def _build_static_mask(f_i: int) -> np.ndarray:
        mask = court_floor_mask.copy()
        pdata = frame_players[f_i] if f_i < len(frame_players) else {}
        for d in pdata.values():
            bb = d.get("bbox")
            if isinstance(bb, (list, tuple)) and len(bb) == 4:
                x1, y1, x2, y2 = float(bb[0]), float(bb[1]), float(bb[2]), float(bb[3])
            else:
                fx, fy = float(d["foot_px"][0]), float(d["foot_px"][1])
                hy = float(d.get("head_px", (fx, fy - 120.0))[1])
                mh = max(30.0, fy - hy)
                x1, y1, x2, y2 = fx - 0.25 * mh, hy, fx + 0.25 * mh, fy
            bw = max(6.0, x2 - x1)
            bh = max(12.0, y2 - y1)
            ix0 = max(0, min(sw - 1, int(round((x1 - 0.15 * bw) * scale))))
            ix1 = max(ix0 + 1, min(sw, int(round((x2 + 0.15 * bw) * scale))))
            iy0 = max(0, min(sh - 1, int(round((y1 - 0.15 * bh) * scale))))
            iy1 = max(iy0 + 1, min(sh, int(round((y2 + 0.10 * bh) * scale))))
            mask[iy0:iy1, ix0:ix1] = 0
        return mask

    def _detect_corners(gray_img: np.ndarray, mask: np.ndarray) -> Optional[np.ndarray]:
        pts = cv2.goodFeaturesToTrack(
            gray_img,
            maxCorners=250,
            qualityLevel=0.01,
            minDistance=12,
            mask=mask,
            blockSize=5,
        )
        return pts

    def _fit_transform_to_ref(cur_full: np.ndarray, ref_full: np.ndarray) -> Optional[np.ndarray]:
        if len(cur_full) < 8:
            return None
        M_h, inl = cv2.findHomography(cur_full, ref_full, cv2.RANSAC, 2.5)
        if M_h is not None and inl is not None and np.all(np.isfinite(M_h)):
            n_inl = int(np.count_nonzero(inl))
            ratio = float(n_inl) / float(max(1, len(cur_full)))
            det2 = float(np.linalg.det(M_h[:2, :2]))
            if (
                n_inl >= 10
                and ratio >= 0.45
                and 0.75 <= det2 <= 1.35
                and abs(float(M_h[2, 0])) < 1e-4
                and abs(float(M_h[2, 1])) < 1e-4
            ):
                return M_h.astype(np.float64)
        M_aff, inl_a = cv2.estimateAffinePartial2D(
            cur_full, ref_full, method=cv2.RANSAC, ransacReprojThreshold=2.5
        )
        if M_aff is not None and inl_a is not None and int(np.count_nonzero(inl_a)) >= 6:
            M3 = np.eye(3, dtype=np.float64)
            M3[:2, :] = M_aff
            if np.all(np.isfinite(M3)):
                return M3
        return None

    M_list: List[np.ndarray] = [np.eye(3, dtype=np.float64) for _ in range(total)]
    shifts_px: List[float] = [0.0 for _ in range(total)]

    # Fast zero-drift direct-to-reference tripod check across evenly spaced frames:
    # avoids cumulative frame-to-frame LK drift on moving players/overlays/crowd.
    ref_gray = grays[ref_idx]
    ref_mask_0 = _build_static_mask(ref_idx)
    ref_pts_0 = _detect_corners(ref_gray, ref_mask_0)
    if ref_pts_0 is not None and len(ref_pts_0) >= 8 and total > 1:
        n_probe = min(total, 16)
        probe_indices = sorted(
            {int(round(x)) for x in np.linspace(0, total - 1, n_probe)} - {ref_idx}
        )
        probe_shifts: List[float] = []
        p0_xy = ref_pts_0.reshape(-1, 2)
        for f_p in probe_indices:
            g_p = grays[f_p]
            nxt_p, st_f, _ = cv2.calcOpticalFlowPyrLK(ref_gray, g_p, ref_pts_0, None, **lk_params)
            if nxt_p is None or st_f is None:
                continue
            bwd_p, st_b, _ = cv2.calcOpticalFlowPyrLK(g_p, ref_gray, nxt_p, None, **lk_params)
            if bwd_p is None or st_b is None:
                continue
            pn_xy = nxt_p.reshape(-1, 2)
            pb_xy = bwd_p.reshape(-1, 2)
            fb_e = np.hypot(pb_xy[:, 0] - p0_xy[:, 0], pb_xy[:, 1] - p0_xy[:, 1])
            ok_p = (st_f.reshape(-1) == 1) & (st_b.reshape(-1) == 1) & (fb_e < 1.5)
            mask_p = _build_static_mask(f_p)
            for k in range(len(pn_xy)):
                if not ok_p[k]:
                    continue
                ix = int(round(pn_xy[k, 0]))
                iy = int(round(pn_xy[k, 1]))
                if ix < 0 or ix >= sw or iy < 0 or iy >= sh or mask_p[iy, ix] == 0:
                    ok_p[k] = False
            if int(np.count_nonzero(ok_p)) >= 8:
                disp = np.hypot(pn_xy[ok_p, 0] - p0_xy[ok_p, 0], pn_xy[ok_p, 1] - p0_xy[ok_p, 1]) * inv_scale
                probe_shifts.append(float(np.median(disp)))
        if len(probe_shifts) >= max(3, len(probe_indices) // 2):
            med_probe = round(float(np.median(probe_shifts)), 2)
            p85 = float(np.percentile(probe_shifts, 85))
            max_probe = round(float(np.max(probe_shifts)), 2)
            if med_probe < static_thresh_px:
                print(
                    f"[FeatherIQ] Camera stabilization: static bypass (direct-ref median={med_probe:.2f}px, "
                    f"p85={p85:.2f}px, max={max_probe:.2f}px < {static_thresh_px:.1f}px).",
                    flush=True,
                )
                return (
                    [H_ref.copy() for _ in range(total)],
                    [H_inv_ref.copy() for _ in range(total)],
                    {
                        "camera_stabilized": False,
                        "moved_frames_pct": 0.0,
                        "median_shift_px": med_probe,
                        "max_shift_px": max_probe,
                    },
                )

    def _track_direction(indices: List[int]) -> None:
        if not indices:
            return
        prev_gray = grays[ref_idx]
        ref_mask = _build_static_mask(ref_idx)
        cur_pts = _detect_corners(prev_gray, ref_mask)
        if cur_pts is None or len(cur_pts) < 8:
            return
        ref_pts_full = cur_pts.reshape(-1, 2).astype(np.float64) * inv_scale
        cur_M = np.eye(3, dtype=np.float64)

        for f_i in indices:
            g_cur = grays[f_i]
            mask_cur = _build_static_mask(f_i)
            nxt_pts, st_f, _ = cv2.calcOpticalFlowPyrLK(prev_gray, g_cur, cur_pts, None, **lk_params)
            if nxt_pts is None or st_f is None:
                prev_gray = g_cur
                cur_pts = _detect_corners(g_cur, mask_cur)
                if cur_pts is None:
                    break
                cur_full_new = cur_pts.reshape(-1, 2).astype(np.float64) * inv_scale
                ones = np.ones((len(cur_full_new), 1), dtype=np.float64)
                hom = (cur_M @ np.hstack([cur_full_new, ones]).T).T
                denom = np.where(np.abs(hom[:, 2]) < 1e-6, 1.0, hom[:, 2])
                ref_pts_full = hom[:, :2] / denom[:, None]
                M_list[f_i] = cur_M.copy()
                continue

            bwd_pts, st_b, _ = cv2.calcOpticalFlowPyrLK(g_cur, prev_gray, nxt_pts, None, **lk_params)
            if bwd_pts is None or st_b is None:
                prev_gray = g_cur
                M_list[f_i] = cur_M.copy()
                continue

            p_prev = cur_pts.reshape(-1, 2)
            p_nxt = nxt_pts.reshape(-1, 2)
            p_bwd = bwd_pts.reshape(-1, 2)
            fb_err = np.hypot(p_bwd[:, 0] - p_prev[:, 0], p_bwd[:, 1] - p_prev[:, 1])
            ok_mask = (st_f.reshape(-1) == 1) & (st_b.reshape(-1) == 1) & (fb_err < 1.5)

            # Exclude points inside foreground player boxes in current frame
            for k in range(len(p_nxt)):
                if not ok_mask[k]:
                    continue
                ix = int(round(p_nxt[k, 0]))
                iy = int(round(p_nxt[k, 1]))
                if ix < 0 or ix >= sw or iy < 0 or iy >= sh or mask_cur[iy, ix] == 0:
                    ok_mask[k] = False

            if int(np.count_nonzero(ok_mask)) >= 8:
                kept_nxt = p_nxt[ok_mask]
                kept_ref_full = ref_pts_full[ok_mask]
                kept_cur_full = kept_nxt.astype(np.float64) * inv_scale
                med_shift = float(
                    np.median(np.hypot(kept_cur_full[:, 0] - kept_ref_full[:, 0], kept_cur_full[:, 1] - kept_ref_full[:, 1]))
                )
                shifts_px[f_i] = med_shift
                if med_shift < static_thresh_px:
                    cur_M = np.eye(3, dtype=np.float64)
                else:
                    fit = _fit_transform_to_ref(kept_cur_full, kept_ref_full)
                    if fit is not None:
                        cur_M = fit

                cur_pts = kept_nxt.reshape(-1, 1, 2).astype(np.float32)
                ref_pts_full = kept_ref_full
            else:
                cur_pts = np.empty((0, 1, 2), dtype=np.float32)
                ref_pts_full = np.empty((0, 2), dtype=np.float64)

            M_list[f_i] = cur_M.copy()

            # Refresh static corners when track count drops below 45
            if len(cur_pts) < 45:
                fresh = _detect_corners(g_cur, mask_cur)
                if fresh is not None and len(fresh) >= 8:
                    fresh_full = fresh.reshape(-1, 2).astype(np.float64) * inv_scale
                    ones = np.ones((len(fresh_full), 1), dtype=np.float64)
                    hom = (cur_M @ np.hstack([fresh_full, ones]).T).T
                    denom = np.where(np.abs(hom[:, 2]) < 1e-6, 1.0, hom[:, 2])
                    cur_pts = fresh.astype(np.float32)
                    ref_pts_full = hom[:, :2] / denom[:, None]

            prev_gray = g_cur

    _track_direction(list(range(ref_idx + 1, total)))
    _track_direction(list(range(ref_idx - 1, -1, -1)))

    moved_flags = [s >= static_thresh_px for s in shifts_px]
    any_moved = any(moved_flags)
    moved_pct = round(100.0 * sum(1 for m in moved_flags if m) / max(1, total), 1)
    med_shift_all = round(float(np.median(shifts_px)), 2)
    max_shift_all = round(float(np.max(shifts_px)), 2)

    if not any_moved:
        print(
            f"[FeatherIQ] Camera stabilization: static bypass (median={med_shift_all:.2f}px, "
            f"max={max_shift_all:.2f}px < {static_thresh_px:.1f}px).",
            flush=True,
        )
        return (
            [H_ref.copy() for _ in range(total)],
            [H_inv_ref.copy() for _ in range(total)],
            {
                "camera_stabilized": False,
                "moved_frames_pct": 0.0,
                "median_shift_px": med_shift_all,
                "max_shift_px": max_shift_all,
            },
        )

    # Light EMA smoothing strictly on moving segments (leave static frames exact I)
    M_smooth = [m.copy() for m in M_list]
    for f_i in range(1, total):
        if moved_flags[f_i] and moved_flags[f_i - 1]:
            M_smooth[f_i] = 0.65 * M_list[f_i] + 0.35 * M_smooth[f_i - 1]

    H_list: List[np.ndarray] = []
    H_inv_list: List[np.ndarray] = []
    cx_m, cy_m = COURT_WIDTH_M * 0.5, COURT_LENGTH_M * 0.5
    for f_i in range(total):
        if not moved_flags[f_i]:
            H_list.append(H_ref.copy())
            H_inv_list.append(H_inv_ref.copy())
            continue
        M_f = M_smooth[f_i]
        try:
            M_inv = np.linalg.inv(M_f)
            H_t = H_ref @ M_f
            H_inv_t = M_inv @ H_inv_ref
            if (H_inv_t[2, 0] * cx_m + H_inv_t[2, 1] * cy_m + H_inv_t[2, 2]) < 0.0:
                H_inv_t = -H_inv_t
            if not (np.all(np.isfinite(H_t)) and np.all(np.isfinite(H_inv_t))):
                raise ValueError("non-finite")
        except Exception:
            H_t = H_ref.copy()
            H_inv_t = H_inv_ref.copy()
        H_list.append(H_t)
        H_inv_list.append(H_inv_t)

    print(
        f"[FeatherIQ] Camera stabilization ACTIVE: {moved_pct:.1f}% frames moved "
        f"(median={med_shift_all:.2f}px, max={max_shift_all:.2f}px).",
        flush=True,
    )
    return (
        H_list,
        H_inv_list,
        {
            "camera_stabilized": True,
            "moved_frames_pct": moved_pct,
            "median_shift_px": med_shift_all,
            "max_shift_px": max_shift_all,
        },
    )


def _stabilize_hud_player_tracks(
    frame_players: List[Dict[str, Dict]],
    fps: float,
    max_hold_sec: float = 0.35,
) -> List[Dict[str, Dict]]:
    """
    Bridge brief missing player-slot dropouts (<= max_hold_sec) via linear interpolation
    (or boundary hold) and ensure every player entry carries a smooth `obs_alpha` in [0.42, 1.0].
    """
    n_frames = len(frame_players)
    if n_frames == 0:
        return frame_players
    max_hold_f = max(6, int(round(max_hold_sec * max(1.0, float(fps)))))
    slots = sorted({lbl for pdata in frame_players for lbl in pdata.keys()})
    out = [dict(pdata) for pdata in frame_players]

    for sl in slots:
        present = [f for f in range(n_frames) if sl in out[f]]
        if not present:
            continue

        # Normalize obs_alpha on existing frames (preserve occluded=True -> alpha=0.0)
        for f in present:
            d = dict(out[f][sl])
            if bool(d.get("occluded", False)):
                d["observed"] = False
                d["obs_alpha"] = 0.0
            elif "obs_alpha" not in d:
                d["obs_alpha"] = 1.0 if bool(d.get("observed", True)) else 0.45
            out[f][sl] = d

        # Bridge internal short gaps (<= max_hold_f)
        for i in range(len(present) - 1):
            f_a = present[i]
            f_b = present[i + 1]
            gap = f_b - f_a - 1
            if 1 <= gap <= max_hold_f:
                da = out[f_a][sl]
                db = out[f_b][sl]
                for f in range(f_a + 1, f_b):
                    u = float(f - f_a) / float(f_b - f_a)
                    interp: Dict = {
                        "foot_px": (
                            da["foot_px"][0] + u * (db["foot_px"][0] - da["foot_px"][0]),
                            da["foot_px"][1] + u * (db["foot_px"][1] - da["foot_px"][1]),
                        ),
                        "court_m": (
                            da["court_m"][0] + u * (db["court_m"][0] - da["court_m"][0]),
                            da["court_m"][1] + u * (db["court_m"][1] - da["court_m"][1]),
                        ),
                        "observed": True,
                        "obs_alpha": round(
                            max(0.45, float(da.get("obs_alpha", 1.0)) * (1.0 - u) + float(db.get("obs_alpha", 1.0)) * u),
                            3,
                        ),
                    }
                    if "head_px" in da and "head_px" in db:
                        interp["head_px"] = (
                            da["head_px"][0] + u * (db["head_px"][0] - da["head_px"][0]),
                            da["head_px"][1] + u * (db["head_px"][1] - da["head_px"][1]),
                        )
                    if "bbox" in da and "bbox" in db:
                        interp["bbox"] = tuple(
                            float(da["bbox"][k]) + u * (float(db["bbox"][k]) - float(da["bbox"][k]))
                            for k in range(4)
                        )
                    out[f][sl] = interp

        # Brief leading/trailing edge hold for single-frame dropouts at clip edges
        f_first = present[0]
        if 1 <= f_first <= min(6, max_hold_f):
            for f in range(0, f_first):
                out[f][sl] = dict(out[f_first][sl])
        f_last = present[-1]
        if 1 <= (n_frames - 1 - f_last) <= min(6, max_hold_f):
            for f in range(f_last + 1, n_frames):
                out[f][sl] = dict(out[f_last][sl])

    return out


def _rects_overlap_area(
    a: Tuple[int, int, int, int],
    b: Tuple[int, int, int, int],
    pad: int = 0,
) -> int:
    ix0 = max(a[0] - pad, b[0] - pad)
    iy0 = max(a[1] - pad, b[1] - pad)
    ix1 = min(a[2] + pad, b[2] + pad)
    iy1 = min(a[3] + pad, b[3] + pad)
    if ix1 <= ix0 or iy1 <= iy0:
        return 0
    return (ix1 - ix0) * (iy1 - iy0)


def _resolve_pill_placements(
    items: List[Dict],
    frame_w: int,
    frame_h: int,
    s: float,
    exclusion_rects: List[Tuple[int, int, int, int]],
    prev_offsets: Optional[Dict[str, Tuple[float, float]]] = None,
) -> Dict[str, Tuple[int, int, int, int, bool]]:
    """
    2D horizontal + vertical collision-avoidance solver for P1-P4 overhead pills.
    Avoids pill-to-pill stacking AND top HUD card exclusion zones.
    """
    placed: List[Tuple[int, int, int, int]] = []
    result: Dict[str, Tuple[int, int, int, int, bool]] = {}
    pad_pill = 5

    # Process far players first (smaller foot_y) so foreground pills tuck cleanly beside/above
    ordered = sorted(items, key=lambda d: (d["foot_y"], d["label"]))
    for it in ordered:
        lbl = it["label"]
        hx = float(it["hx"])
        hy = float(it["hy"])
        pw = int(it["pw"])
        ph = int(it["ph"])

        def _clamp_rect(ox: float, oy: float) -> Tuple[int, int, int, int]:
            bx0 = int(round(max(6.0, min(float(frame_w - pw - 6), hx - 0.5 * pw + ox))))
            by0 = int(round(max(6.0, min(float(frame_h - ph - 6), hy + oy))))
            return (bx0, by0, bx0 + pw, by0 + ph)

        cand_offsets = [
            (0.0, -ph - 8.0 * s),
            (-0.78 * pw, -ph - 8.0 * s),
            (0.78 * pw, -ph - 8.0 * s),
            (-1.18 * pw, -0.5 * ph),
            (1.18 * pw, -0.5 * ph),
            (-0.45 * pw, -2.1 * ph - 10.0 * s),
            (0.45 * pw, -2.1 * ph - 10.0 * s),
            (0.0, -2.2 * ph - 10.0 * s),
            (-1.25 * pw, -1.6 * ph - 6.0 * s),
            (1.25 * pw, -1.6 * ph - 6.0 * s),
            (0.0, -3.3 * ph - 12.0 * s),
            (-1.18 * pw, 0.45 * ph),
            (1.18 * pw, 0.45 * ph),
            (-1.85 * pw, -ph - 8.0 * s),
            (1.85 * pw, -ph - 8.0 * s),
        ]

        chosen: Optional[Tuple[int, int, int, int]] = None
        chosen_offset = cand_offsets[0]
        best_cost = float("inf")
        best_rect = _clamp_rect(*cand_offsets[0])
        best_off = cand_offsets[0]

        for ox, oy in cand_offsets:
            rect = _clamp_rect(ox, oy)
            ov_p = sum(_rects_overlap_area(rect, r, pad=pad_pill) for r in placed)
            ov_e = sum(_rects_overlap_area(rect, er, pad=4) for er in exclusion_rects)
            total_ov = ov_p + ov_e
            dist = math.hypot((rect[0] + 0.5 * pw) - hx, (rect[1] + ph) - hy)
            if total_ov == 0:
                chosen = rect
                chosen_offset = (ox, oy)
                break
            cost = 100.0 * float(total_ov) + dist
            if cost < best_cost:
                best_cost = cost
                best_rect = rect
                best_off = (ox, oy)

        if chosen is None:
            chosen = best_rect
            chosen_offset = best_off

        # Gentle EMA temporal damping if smoothed position remains collision-free
        if prev_offsets is not None and lbl in prev_offsets:
            px_o, py_o = prev_offsets[lbl]
            sm_ox = 0.60 * chosen_offset[0] + 0.40 * px_o
            sm_oy = 0.60 * chosen_offset[1] + 0.40 * py_o
            sm_rect = _clamp_rect(sm_ox, sm_oy)
            if (
                sum(_rects_overlap_area(sm_rect, r, pad=pad_pill) for r in placed) == 0
                and sum(_rects_overlap_area(sm_rect, er, pad=4) for er in exclusion_rects) == 0
            ):
                chosen = sm_rect
                chosen_offset = (sm_ox, sm_oy)
            prev_offsets[lbl] = chosen_offset
        elif prev_offsets is not None:
            prev_offsets[lbl] = chosen_offset

        cx_p = chosen[0] + 0.5 * pw
        cy_p = chosen[1] + ph
        needs_leader = math.hypot(cx_p - hx, cy_p - hy) > (ph * 0.9 + 14.0 * s)
        placed.append(chosen)
        result[lbl] = (chosen[0], chosen[1], chosen[2], chosen[3], needs_leader)

    return result


def draw_hud(
    frame: np.ndarray,
    H_inv: np.ndarray,
    player_positions_px: Dict[str, Tuple[float, float]],
    player_positions_m: Dict[str, Tuple[float, float]],
    shot_type_counts: Dict[str, int],
    active_shot: Optional[ShotEvent],
    shot_count: int,
    t_sec: float,
    rally_end_sec: float,
    player_observed: Optional[Dict[str, bool]] = None,
    player_heads_px: Optional[Dict[str, Tuple[float, float]]] = None,
    recent_shots: Optional[List[ShotEvent]] = None,
    player_alpha: Optional[Dict[str, float]] = None,
    prev_pill_offsets: Optional[Dict[str, Tuple[float, float]]] = None,
    engine_footer: Optional[str] = None,
) -> np.ndarray:
    """
    Render clean @badmintines-style HUD (with live SHOT FLOW feed replacing Shot Types):
      - Grounded foot ellipses + 2D collision-avoiding overhead dark P1-P4 badges
      - Top-left: RALLY / INSIGHTS tag + SHUTTLE SPEED card + active SHOT TYPE badge
      - Top-right: SHOT COUNT / RALLY TOTAL card
      - Bottom-left: SHOT FLOW live rally feed (latest 5 shots, newest on top)
      - Bottom-right: COURT MAP with 4 colored numbered player dots (no shuttle dot)
    """
    h, w = frame.shape[:2]
    is_portrait = h > w
    if is_portrait:
        s = max(0.88, min(1.55, w / 720.0))
    else:
        s = max(0.85, min(1.58, min(w / 1080.0, h / 610.0)))
    m = int(round(20 * s))
    rad = max(8, int(round(12 * s)))

    # Precompute top HUD card exclusion rectangles so overhead pills never hide behind them
    tag_y = m + int(round(14 * s))
    tl_y0 = tag_y + int(round(10 * s))
    tl_w = int(round(256 * s))
    tl_h = int(round(98 * s))
    tr_w = int(round(166 * s))
    tr_h = int(round(98 * s))
    tr_x0 = w - m - tr_w
    rally_over = shot_count > 0 and t_sec >= rally_end_sec
    show_active_badge = (
        active_shot is not None
        and not rally_over
        and (t_sec - active_shot.timestamp_sec) <= 2.4
    )
    tl_excl_y1 = (
        tl_y0 + tl_h + int(round(10 * s)) + int(round(64 * s))
        if show_active_badge
        else tl_y0 + tl_h
    )
    exclusion_rects: List[Tuple[int, int, int, int]] = [
        (m, m, m + tl_w, tl_excl_y1),
        (tr_x0, tl_y0, w - m, tl_y0 + tr_h),
    ]

    # 1. On-court player foot ellipses + 2D collision-avoiding overhead P1-P4 pills
    f_scale = max(0.45, 0.46 * s)
    f_thick = max(1, int(round(1.4 * s)))
    stripe_w = max(3, int(round(3.5 * s)))
    pad_x = max(5, int(round(6 * s)))
    pad_y = max(4, int(round(4.5 * s)))

    pill_items: List[Dict] = []
    player_draw_meta: Dict[str, Dict] = {}
    for label in sorted(player_positions_px.keys()):
        is_obs = True if player_observed is None else bool(player_observed.get(label, True))
        if player_alpha is not None and label in player_alpha:
            raw_alpha = float(player_alpha[label])
            if raw_alpha <= 0.05:
                # Occluded behind a near-court player: hide video ring & pill (keep court map dot)
                continue
            alpha = max(0.35, min(1.0, raw_alpha))
        else:
            alpha = 1.0 if is_obs else 0.42
        px = int(round(player_positions_px[label][0]))
        py = int(round(player_positions_px[label][1]))
        color = PLAYER_COLORS.get(label, HUD_TEXT_WHITE)
        cm = player_positions_m.get(label, (3.05, 6.7))
        ppm = pixels_per_meter_at_court(H_inv, cm[0], cm[1])
        rx = max(14, min(int(64 * s), int(round(ppm * 0.36))))
        ry = max(5, min(int(20 * s), int(round(rx * 0.30))))
        (tw, th), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_DUPLEX, f_scale, f_thick)
        pill_w = stripe_w + pad_x + tw + pad_x
        pill_h = th + pad_y * 2
        if player_heads_px and label in player_heads_px:
            hx = int(round(player_heads_px[label][0]))
            hy = int(round(player_heads_px[label][1]))
        else:
            hx, hy = px, py - int(round(ry + 20 * s))
        pill_items.append(
            {"label": label, "hx": hx, "hy": hy, "pw": pill_w, "ph": pill_h, "foot_y": py}
        )
        player_draw_meta[label] = {
            "px": px, "py": py, "rx": rx, "ry": ry, "hx": hx, "hy": hy,
            "color": color, "alpha": alpha, "th": th,
        }

    placements = _resolve_pill_placements(
        pill_items, w, h, s, exclusion_rects=exclusion_rects, prev_offsets=prev_pill_offsets
    )

    for label in sorted(player_draw_meta.keys()):
        dm = player_draw_meta[label]
        px, py, rx, ry = dm["px"], dm["py"], dm["rx"], dm["ry"]
        hx, hy, color, alpha, th = dm["hx"], dm["hy"], dm["color"], dm["alpha"], dm["th"]
        bx0, by0, bx1, by1, needs_leader = placements[label]

        def _draw_marker(target: np.ndarray, ox: int = 0, oy: int = 0) -> None:
            cv2.ellipse(
                target,
                (px - ox, py - oy),
                (rx, ry),
                0,
                0,
                360,
                color,
                max(2, int(round(1.8 * s))),
                cv2.LINE_AA,
            )
            cv2.circle(target, (px - ox, py - oy), max(2, int(round(2.5 * s))), color, -1, cv2.LINE_AA)
            if needs_leader:
                ax = int(round(0.5 * (bx0 + bx1))) - ox
                ay = (by1 if by1 < hy else by0) - oy
                cv2.line(target, (ax, ay), (hx - ox, hy - oy), color, 1, cv2.LINE_AA)
            _draw_glass_card(target, bx0 - ox, by0 - oy, bx1 - ox, by1 - oy, alpha=0.78, radius=max(4, int(5 * s)))
            cv2.rectangle(
                target,
                (bx0 - ox + 1, by0 - oy + 2),
                (bx0 - ox + stripe_w, by1 - oy - 2),
                color,
                -1,
            )
            cv2.putText(
                target,
                label,
                (bx0 - ox + stripe_w + pad_x, by0 - oy + th + pad_y - 1),
                cv2.FONT_HERSHEY_DUPLEX,
                f_scale,
                HUD_TEXT_WHITE,
                f_thick,
                cv2.LINE_AA,
            )

        if alpha >= 0.98:
            _draw_marker(frame)
        else:
            pad_b = max(6, int(round(6 * s)))
            rx0 = max(0, min(px - rx, bx0, hx) - pad_b)
            ry0 = max(0, min(py - ry, by0, hy) - pad_b)
            rx1 = min(w, max(px + rx, bx1, hx) + pad_b)
            ry1 = min(h, max(py + ry, by1, hy) + pad_b)
            if rx1 > rx0 + 4 and ry1 > ry0 + 4:
                roi_dst = frame[ry0:ry1, rx0:rx1]
                roi_faded = roi_dst.copy()
                _draw_marker(roi_faded, ox=rx0, oy=ry0)
                cv2.addWeighted(roi_faded, alpha, roi_dst, 1.0 - alpha, 0, roi_dst)

    # 2. Top-Left brand tag: RALLY / INSIGHTS
    tag_y = m + int(round(14 * s))
    cv2.putText(
        frame,
        "RALLY",
        (m + 2, tag_y),
        cv2.FONT_HERSHEY_DUPLEX,
        0.38 * s,
        HUD_TEXT_WHITE,
        1,
        cv2.LINE_AA,
    )
    (rw, _), _ = cv2.getTextSize("RALLY", cv2.FONT_HERSHEY_DUPLEX, 0.38 * s, 1)
    cv2.putText(
        frame,
        " / INSIGHTS",
        (m + 2 + rw, tag_y),
        cv2.FONT_HERSHEY_DUPLEX,
        0.38 * s,
        HUD_TEXT_MUTED,
        1,
        cv2.LINE_AA,
    )

    # 3. Top-Left Card: SHUTTLE SPEED (~XX km/h, AVG HORIZONTAL . EST.)
    tl_y0 = tag_y + int(round(10 * s))
    tl_w = int(round(256 * s))
    tl_h = int(round(98 * s))
    _draw_glass_card(frame, m, tl_y0, m + tl_w, tl_y0 + tl_h, alpha=0.72, radius=rad)
    # Neon lime-yellow vertical accent bar on header
    bar_x = m + int(round(14 * s))
    bar_y0 = tl_y0 + int(round(13 * s))
    bar_y1 = tl_y0 + int(round(27 * s))
    cv2.rectangle(frame, (bar_x, bar_y0), (bar_x + max(3, int(round(3 * s))), bar_y1), HUD_LIME_ACCENT, -1)
    cv2.putText(
        frame,
        "SHUTTLE SPEED",
        (bar_x + int(round(10 * s)), tl_y0 + int(round(25 * s))),
        cv2.FONT_HERSHEY_DUPLEX,
        0.41 * s,
        HUD_TEXT_MUTED,
        1,
        cv2.LINE_AA,
    )

    rally_over = shot_count > 0 and t_sec >= rally_end_sec
    has_speed = (
        not rally_over
        and active_shot is not None
        and active_shot.speed_provenance != "unavailable"
        and active_shot.speed_kmh is not None
    )
    if has_speed and active_shot is not None and active_shot.speed_kmh is not None:
        spd_val = f"~{int(round(active_shot.speed_kmh))}"
        cv2.putText(
            frame,
            spd_val,
            (m + int(round(14 * s)), tl_y0 + int(round(65 * s))),
            cv2.FONT_HERSHEY_DUPLEX,
            1.15 * s,
            HUD_TEXT_WHITE,
            2,
            cv2.LINE_AA,
        )
        (sw, _), _ = cv2.getTextSize(spd_val, cv2.FONT_HERSHEY_DUPLEX, 1.15 * s, 2)
        cv2.putText(
            frame,
            "KM/H",
            (m + int(round(22 * s)) + sw, tl_y0 + int(round(63 * s))),
            cv2.FONT_HERSHEY_DUPLEX,
            0.46 * s,
            HUD_LIME_ACCENT,
            1,
            cv2.LINE_AA,
        )
    else:
        cv2.putText(
            frame,
            "--",
            (m + int(round(14 * s)), tl_y0 + int(round(64 * s))),
            cv2.FONT_HERSHEY_DUPLEX,
            1.10 * s,
            HUD_TEXT_WHITE,
            2,
            cv2.LINE_AA,
        )
    cv2.putText(
        frame,
        "EST. LAUNCH SPEED",
        (m + int(round(14 * s)), tl_y0 + int(round(86 * s))),
        cv2.FONT_HERSHEY_DUPLEX,
        0.33 * s,
        HUD_TEXT_MUTED,
        1,
        cv2.LINE_AA,
    )

    # Active SHOT TYPE badge directly below Shuttle Speed during active rally
    if active_shot is not None and not rally_over:
        show_badge = (t_sec - active_shot.timestamp_sec) <= 2.4
        if show_badge:
            sb_y0 = tl_y0 + tl_h + int(round(10 * s))
            sb_w = int(round(202 * s))
            sb_h = int(round(64 * s))
            _draw_glass_card(frame, m, sb_y0, m + sb_w, sb_y0 + sb_h, alpha=0.72, radius=rad)
            s_col = SHOT_TYPE_COLORS.get(active_shot.shot_type, HUD_LIME_ACCENT)
            cv2.putText(
                frame,
                active_shot.shot_type.upper(),
                (m + int(round(14 * s)), sb_y0 + int(round(36 * s))),
                cv2.FONT_HERSHEY_DUPLEX,
                0.86 * s,
                s_col,
                2,
                cv2.LINE_AA,
            )
            sub_badge = f"{active_shot.player_label}  SHOT {active_shot.shot_number:02d}"
            cv2.putText(
                frame,
                sub_badge,
                (m + int(round(14 * s)), sb_y0 + int(round(54 * s))),
                cv2.FONT_HERSHEY_DUPLEX,
                0.34 * s,
                HUD_TEXT_MUTED,
                1,
                cv2.LINE_AA,
            )

    # 4. Top-Right Card: SHOT COUNT / RALLY TOTAL
    tr_w = int(round(166 * s))
    tr_h = int(round(98 * s))
    tr_x0 = w - m - tr_w
    tr_y0 = tl_y0
    _draw_glass_card(frame, tr_x0, tr_y0, w - m, tr_y0 + tr_h, alpha=0.72, radius=rad)
    tr_header = "RALLY TOTAL" if rally_over else "SHOT COUNT"
    cv2.putText(
        frame,
        tr_header,
        (tr_x0 + int(round(14 * s)), tr_y0 + int(round(25 * s))),
        cv2.FONT_HERSHEY_DUPLEX,
        0.41 * s,
        HUD_TEXT_MUTED,
        1,
        cv2.LINE_AA,
    )
    cv2.putText(
        frame,
        f"{shot_count:02d}",
        (tr_x0 + int(round(14 * s)), tr_y0 + int(round(68 * s))),
        cv2.FONT_HERSHEY_DUPLEX,
        1.18 * s,
        HUD_TEXT_WHITE,
        2,
        cv2.LINE_AA,
    )
    cv2.putText(
        frame,
        "OBSERVED CONTACTS",
        (tr_x0 + int(round(14 * s)), tr_y0 + int(round(86 * s))),
        cv2.FONT_HERSHEY_DUPLEX,
        0.31 * s,
        HUD_TEXT_MUTED,
        1,
        cv2.LINE_AA,
    )

    # 5. Compute Bottom-Right 2D COURT MAP geometry first so bottom-left avoids overlap
    court_aspect = COURT_WIDTH_M / COURT_LENGTH_M
    if is_portrait:
        map_h = max(200, min(int(round(h * 0.235)), int(round((w * 0.25) / court_aspect))))
    else:
        map_h = max(240, min(int(round(h * 0.38)), int(round((w * 0.185) / court_aspect))))
    map_w = int(round(map_h * court_aspect))
    pad_m = int(round(10 * s))
    hdr_h = int(round(26 * s))
    ftr_h = int(round(18 * s))
    box_w = map_w + pad_m * 2
    box_h = hdr_h + map_h + ftr_h + pad_m
    box_x0 = w - m - box_w
    box_y0 = h - m - box_h

    # 6. Bottom-Left Card: SHOT FLOW (live reverse-chronological feed of latest 5 shots)
    max_bl_w = max(210, box_x0 - m - int(round(12 * s)))
    bl_w = min(int(round(336 * s)), max_bl_w)
    bl_s = min(s, bl_w / 336.0)
    bl_h = int(round(190 * bl_s))
    bl_x0 = m
    bl_y0 = h - m - bl_h - int(round(16 * s))
    _draw_glass_card(frame, bl_x0, bl_y0, bl_x0 + bl_w, bl_y0 + bl_h, alpha=0.74, radius=rad)

    hdr_y = bl_y0 + int(round(24 * bl_s))
    cv2.putText(
        frame,
        "SHOT FLOW",
        (bl_x0 + int(round(14 * bl_s)), hdr_y),
        cv2.FONT_HERSHEY_DUPLEX,
        0.43 * bl_s,
        HUD_TEXT_WHITE,
        1,
        cv2.LINE_AA,
    )
    if active_shot is not None and not rally_over:
        cv2.circle(
            frame,
            (bl_x0 + bl_w - int(round(16 * bl_s)), bl_y0 + int(round(19 * bl_s))),
            max(3, int(round(3.2 * bl_s))),
            HUD_LIME_ACCENT,
            -1,
            cv2.LINE_AA,
        )
    else:
        cv2.circle(
            frame,
            (bl_x0 + bl_w - int(round(16 * bl_s)), bl_y0 + int(round(19 * bl_s))),
            max(2, int(round(2.8 * bl_s))),
            HUD_TEXT_MUTED,
            -1,
            cv2.LINE_AA,
        )

    cv2.line(
        frame,
        (bl_x0 + int(round(14 * bl_s)), bl_y0 + int(round(34 * bl_s))),
        (bl_x0 + bl_w - int(round(14 * bl_s)), bl_y0 + int(round(34 * bl_s))),
        (68, 72, 76),
        1,
        cv2.LINE_AA,
    )

    feed_shots: List[ShotEvent] = list(recent_shots) if recent_shots is not None else (
        [active_shot] if active_shot is not None else []
    )
    feed_shots = feed_shots[-5:][::-1]  # newest on top, up to 5 rows

    if not feed_shots:
        wait_txt = "WAITING FOR SERVE..."
        (ww, _), _ = cv2.getTextSize(wait_txt, cv2.FONT_HERSHEY_DUPLEX, 0.40 * bl_s, 1)
        cv2.putText(
            frame,
            wait_txt,
            (bl_x0 + (bl_w - ww) // 2, bl_y0 + int(round(102 * bl_s))),
            cv2.FONT_HERSHEY_DUPLEX,
            0.40 * bl_s,
            HUD_TEXT_MUTED,
            1,
            cv2.LINE_AA,
        )
    else:
        row_h = int(round(25 * bl_s))
        row_top_0 = bl_y0 + int(round(41 * bl_s))
        col_num_x = bl_x0 + int(round(16 * bl_s))
        col_plr_x = bl_x0 + int(round(64 * bl_s))
        col_typ_x = bl_x0 + int(round(110 * bl_s))
        right_edge_x = bl_x0 + bl_w - int(round(14 * bl_s))

        for row_i, sh in enumerate(feed_shots):
            ry_top = row_top_0 + row_i * row_h
            ry_bot = ry_top + int(round(20 * bl_s))
            ry_txt = ry_top + int(round(14 * bl_s))
            is_latest = row_i == 0
            s_col = SHOT_TYPE_COLORS.get(sh.shot_type, HUD_LIME_ACCENT)
            p_col = PLAYER_COLORS.get(sh.player_label, HUD_TEXT_WHITE)

            if is_latest:
                hi_roi = frame[ry_top:ry_bot, bl_x0 + int(round(10 * bl_s)) : bl_x0 + bl_w - int(round(10 * bl_s))]
                if hi_roi.size > 0:
                    hi_bg = np.full_like(hi_roi, (54, 58, 62))
                    cv2.addWeighted(hi_bg, 0.68, hi_roi, 0.32, 0, hi_roi)
                cv2.rectangle(
                    frame,
                    (bl_x0 + int(round(10 * bl_s)), ry_top),
                    (bl_x0 + int(round(10 * bl_s)) + max(2, int(round(3 * bl_s))), ry_bot),
                    s_col,
                    -1,
                )

            f_row = 0.42 * bl_s if is_latest else 0.38 * bl_s
            num_col = HUD_TEXT_WHITE if is_latest else HUD_TEXT_MUTED
            spd_col = HUD_TEXT_WHITE if is_latest else (188, 190, 194)

            cv2.putText(
                frame,
                f"#{sh.shot_number:02d}",
                (col_num_x, ry_txt),
                cv2.FONT_HERSHEY_DUPLEX,
                f_row,
                num_col,
                1,
                cv2.LINE_AA,
            )
            cv2.putText(
                frame,
                sh.player_label,
                (col_plr_x, ry_txt),
                cv2.FONT_HERSHEY_DUPLEX,
                f_row,
                p_col,
                1,
                cv2.LINE_AA,
            )
            cv2.putText(
                frame,
                sh.shot_type.upper(),
                (col_typ_x, ry_txt),
                cv2.FONT_HERSHEY_DUPLEX,
                f_row,
                s_col,
                1,
                cv2.LINE_AA,
            )

            has_sh_spd = sh.speed_kmh is not None and sh.speed_provenance != "unavailable"
            spd_txt = f"{int(round(sh.speed_kmh))} km/h" if (has_sh_spd and sh.speed_kmh is not None) else "-- km/h"
            (sv_w, _), _ = cv2.getTextSize(spd_txt, cv2.FONT_HERSHEY_DUPLEX, f_row, 1)
            cv2.putText(
                frame,
                spd_txt,
                (right_edge_x - sv_w, ry_txt),
                cv2.FONT_HERSHEY_DUPLEX,
                f_row,
                spd_col if has_sh_spd else HUD_TEXT_MUTED,
                1,
                cv2.LINE_AA,
            )

    cv2.putText(
        frame,
        engine_footer or "SAM 2.1 + GEMINI  DRAG PHYSICS EST.",
        (bl_x0 + int(round(14 * bl_s)), bl_y0 + bl_h - int(round(9 * bl_s))),
        cv2.FONT_HERSHEY_DUPLEX,
        0.28 * bl_s,
        HUD_TEXT_MUTED,
        1,
        cv2.LINE_AA,
    )
    cv2.putText(
        frame,
        "VISUAL-TRACKED SHOTS  LIVE RALLY FEED",
        (bl_x0 + 2, h - m - int(round(2 * s))),
        cv2.FONT_HERSHEY_DUPLEX,
        0.29 * s,
        (165, 168, 172),
        1,
        cv2.LINE_AA,
    )

    # 7. Bottom-Right Card: COURT MAP (4 numbered colored player dots ONLY, no shuttle dot)
    _draw_glass_card(frame, box_x0, box_y0, box_x0 + box_w, box_y0 + box_h, alpha=0.72, radius=rad)
    cv2.putText(
        frame,
        "COURT MAP",
        (box_x0 + pad_m, box_y0 + int(round(19 * s))),
        cv2.FONT_HERSHEY_DUPLEX,
        0.37 * s,
        HUD_TEXT_WHITE,
        1,
        cv2.LINE_AA,
    )
    cv2.circle(
        frame,
        (box_x0 + box_w - pad_m - int(round(3 * s)), box_y0 + int(round(15 * s))),
        max(2, int(round(2.5 * s))),
        HUD_LIME_ACCENT,
        -1,
        cv2.LINE_AA,
    )

    mx0 = box_x0 + pad_m
    my0 = box_y0 + hdr_h
    court_roi = frame[my0 : my0 + map_h, mx0 : mx0 + map_w]
    green_fill = np.full_like(court_roi, HUD_COURT_FILL)
    cv2.addWeighted(green_fill, 0.85, court_roi, 0.15, 0, court_roi)
    cv2.rectangle(frame, (mx0, my0), (mx0 + map_w, my0 + map_h), HUD_COURT_BORDER, 1, cv2.LINE_AA)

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
            _draw_dashed_line(frame, p1, p2, HUD_NET_LINE, thickness=1, dash_px=5, gap_px=4)
        else:
            cv2.line(frame, p1, p2, HUD_COURT_LINE, 1, cv2.LINE_AA)

    dot_r = max(7, int(round(7.0 * s)))
    id_scale = max(0.32, 0.32 * s)
    for label in sorted(player_positions_m.keys()):
        is_obs = True if player_observed is None else bool(player_observed.get(label, True))
        p_alpha = (
            max(0.35, min(1.0, float(player_alpha[label])))
            if (player_alpha is not None and label in player_alpha)
            else (1.0 if is_obs else 0.42)
        )
        cx_m, cy_m = player_positions_m[label]
        p_dot = _to_map(cx_m, cy_m)
        col = PLAYER_COLORS.get(label, HUD_TEXT_WHITE)
        p_digit = label[-1] if label else "?"
        if p_alpha >= 0.72:
            cv2.circle(frame, p_dot, dot_r, col, -1, cv2.LINE_AA)
            cv2.circle(frame, p_dot, dot_r, (255, 255, 255), 1, cv2.LINE_AA)
            (dw, dh), _ = cv2.getTextSize(p_digit, cv2.FONT_HERSHEY_DUPLEX, id_scale, 1)
            cv2.putText(
                frame,
                p_digit,
                (p_dot[0] - dw // 2, p_dot[1] + dh // 2),
                cv2.FONT_HERSHEY_DUPLEX,
                id_scale,
                (16, 18, 20),
                1,
                cv2.LINE_AA,
            )
        else:
            cv2.circle(frame, p_dot, dot_r, col, max(1, int(round(1.5 * s))), cv2.LINE_AA)
            (dw, dh), _ = cv2.getTextSize(p_digit, cv2.FONT_HERSHEY_DUPLEX, id_scale, 1)
            cv2.putText(
                frame,
                p_digit,
                (p_dot[0] - dw // 2, p_dot[1] + dh // 2),
                cv2.FONT_HERSHEY_DUPLEX,
                id_scale,
                col,
                1,
                cv2.LINE_AA,
            )

    ftr_txt = "PLAYER POSITIONS"
    (fw_t, _), _ = cv2.getTextSize(ftr_txt, cv2.FONT_HERSHEY_DUPLEX, 0.28 * s, 1)
    cv2.putText(
        frame,
        ftr_txt,
        (box_x0 + (box_w - fw_t) // 2, box_y0 + box_h - int(round(8 * s))),
        cv2.FONT_HERSHEY_DUPLEX,
        0.28 * s,
        HUD_TEXT_MUTED,
        1,
        cv2.LINE_AA,
    )

    return frame


# ---------------------------------------------------------------------------
# Video Probing, CFR Normalization & FFmpeg Pipe Export
# ---------------------------------------------------------------------------

def has_audio_track(video_path: Path) -> bool:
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
        return any(s.get("codec_type") == "audio" for s in info.get("streams", []))
    except Exception:
        return False


def compute_normalized_dimensions(
    disp_w: int,
    disp_h: int,
    max_long: int = 1920,
    max_short: int = 1080,
) -> Tuple[int, int, bool]:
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

        disp_w, disp_h = (coded_h, coded_w) if rot_deg in (90, 270) else (coded_w, coded_h)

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
                        float(p["pts_time"]) for p in pkts if p.get("pts_time") is not None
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
        vf_parts.append(f"scale={tw}:{th}:flags=fast_bilinear")
    vf_parts.append("format=yuv420p")

    base_cmd = [
        "ffmpeg",
        "-y",
        "-fflags",
        "+genpts",
        "-i",
        str(input_path),
        "-vf",
        ",".join(vf_parts),
        "-fps_mode",
        "cfr",
        "-r",
        target_fps_str,
        "-avoid_negative_ts",
        "make_zero",
        "-c:v",
        "libx264",
        "-preset",
        "ultrafast",
        "-crf",
        "23",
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


def _render_hud_video(
    work_input_path: Path,
    output_path: Path,
    H_inv: np.ndarray,
    frame_players: List[Dict[str, Dict]],
    shots: List[ShotEvent],
    rally_end_sec: float,
    fps: float,
    out_fps_str: str,
    width: int,
    height: int,
    total_frames: int,
    progress_callback: Optional[Callable[[int, str], None]] = None,
    H_inv_list: Optional[List[np.ndarray]] = None,
    engine_footer: Optional[str] = None,
) -> None:
    output_path.parent.mkdir(parents=True, exist_ok=True)
    src_has_audio = has_audio_track(work_input_path)
    hud_tracks = _stabilize_hud_player_tracks(frame_players, fps, max_hold_sec=0.35)

    def _render_pass(with_audio: bool) -> Tuple[bool, str]:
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
                "veryfast",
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

        def _drain() -> None:
            if proc.stderr is None:
                return
            try:
                while True:
                    ch = proc.stderr.read(4096)
                    if not ch:
                        break
                    stderr_chunks.append(ch)
            except Exception:
                pass

        err_thread = threading.Thread(target=_drain, daemon=True)
        err_thread.start()

        cap = cv2.VideoCapture(str(work_input_path))
        shot_ptr = 0
        active_shot: Optional[ShotEvent] = None
        active_shot_count = 0
        running_type_counts: Dict[str, int] = {t: 0 for t in ALL_SHOT_TYPES}
        prev_pill_offsets: Dict[str, Tuple[float, float]] = {}
        frame_idx = 0
        pipe_broken = False
        try:
            while True:
                ret, frame = cap.read()
                if not ret:
                    break

                t_sec = frame_idx / max(1.0, float(fps))
                while shot_ptr < len(shots) and shots[shot_ptr].hit_frame <= frame_idx:
                    active_shot = shots[shot_ptr]
                    active_shot_count = shot_ptr + 1
                    running_type_counts[active_shot.shot_type] = (
                        running_type_counts.get(active_shot.shot_type, 0) + 1
                    )
                    shot_ptr += 1

                p_data = hud_tracks[frame_idx] if frame_idx < len(hud_tracks) else {}
                p_px = {lbl: d["foot_px"] for lbl, d in p_data.items()}
                p_m = {lbl: d["court_m"] for lbl, d in p_data.items()}
                p_obs = {lbl: bool(d.get("observed", True)) for lbl, d in p_data.items()}
                p_alpha = {lbl: float(d.get("obs_alpha", 1.0 if p_obs[lbl] else 0.45)) for lbl, d in p_data.items()}
                p_heads = {lbl: d["head_px"] for lbl, d in p_data.items() if "head_px" in d}
                H_inv_f = (
                    H_inv_list[min(frame_idx, len(H_inv_list) - 1)]
                    if H_inv_list
                    else H_inv
                )

                annotated = draw_hud(
                    frame=frame,
                    H_inv=H_inv_f,
                    player_positions_px=p_px,
                    player_positions_m=p_m,
                    shot_type_counts=running_type_counts,
                    active_shot=active_shot,
                    shot_count=active_shot_count,
                    t_sec=t_sec,
                    rally_end_sec=rally_end_sec,
                    player_observed=p_obs,
                    player_heads_px=p_heads,
                    recent_shots=shots[:shot_ptr],
                    player_alpha=p_alpha,
                    prev_pill_offsets=prev_pill_offsets,
                    engine_footer=engine_footer,
                )
                if proc.stdin is not None:
                    try:
                        proc.stdin.write(annotated.tobytes())
                    except BrokenPipeError:
                        pipe_broken = True
                        break
                frame_idx += 1
                if progress_callback is not None and total_frames > 0 and frame_idx % 15 == 0:
                    progress_callback(
                        72 + int(round(13.0 * min(1.0, float(frame_idx) / float(total_frames)))),
                        "Rendering HUD video",
                    )
        finally:
            cap.release()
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
        ok = (
            (not pipe_broken)
            and proc.returncode == 0
            and output_path.exists()
            and output_path.stat().st_size > 0
        )
        return ok, stderr_txt

    ok_render, err_txt = _render_pass(src_has_audio)
    if not ok_render and src_has_audio:
        print(
            "[FeatherIQ] Audio muxing failed; falling back to video-only export: "
            + err_txt[-400:]
        )
        ok_render, err_txt = _render_pass(False)
    if not ok_render:
        raise RuntimeError(f"FFmpeg video export failed: {err_txt[-500:]}")


# ---------------------------------------------------------------------------
# Public Entrypoints: analyze_video & rerender_from_cache
# ---------------------------------------------------------------------------

def analyze_video(
    input_path: Path,
    output_path: Path,
    court_corners: List[List[float]],
    match_format: str = "doubles",
    calibration_preset: str = "full_doubles",
    progress_callback: Optional[Callable[[int, str], None]] = None,
    player_anchors: Optional[Dict] = None,
    sam_model: Optional[str] = None,
    sam_imgsz: Optional[int] = None,
    sam_hz: Optional[float] = None,
    cache_json_path: Optional[Path] = None,
    use_audio_peaks: bool = True,
    skip_render: bool = False,
    shot_detector: Optional[str] = None,
) -> Dict:
    """Run the FeatherIQ pipeline (`gemini` v3.10.1 or deterministic `cv` v4.0)."""
    detector_mode = _resolve_shot_detector(shot_detector)
    t_pipe_start = time.monotonic()
    stage_timings: Dict[str, float] = {}

    def _report(pct: int, stage: str) -> None:
        if progress_callback is not None:
            progress_callback(max(0, min(100, int(pct))), stage)

    t0 = time.monotonic()
    work_input_path, temp_norm_path = normalize_input_video_if_needed(
        input_path, output_path.parent, progress_callback=_report
    )
    stage_timings["norm"] = round(time.monotonic() - t0, 1)

    try:
        _report(12, "Calibrating court homography")
        cap = cv2.VideoCapture(str(work_input_path))
        if not cap.isOpened():
            raise RuntimeError(f"Could not open video: {work_input_path}")
        fps = float(cap.get(cv2.CAP_PROP_FPS) or 30.0)
        width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
        if total_frames <= 0:
            cnt = 0
            while cap.read()[0]:
                cnt += 1
            total_frames = cnt
        cap.release()

        work_meta = probe_video_stream(work_input_path)
        if work_meta is not None:
            _, out_fps_str = _select_cfr_fps(
                float(work_meta.get("avg_fps", fps) or fps),
                float(work_meta.get("r_fps", fps) or fps),
            )
        else:
            _, out_fps_str = _select_cfr_fps(fps, fps)

        duration_sec = total_frames / max(1.0, fps)
        speed_confidence = classify_fps_confidence(fps)

        _, dst_pts = _resolve_calibration_points(
            court_corners, width, height, calibration_preset=calibration_preset
        )
        H = build_homography(
            court_corners, width, height, calibration_preset=calibration_preset
        )
        H_inv = invert_homography(H, calibration_preset=calibration_preset, dst_coords=dst_pts)

        # Stage 1 (12% - 42%): SAM 2.1 Video Player Tracking
        t0 = time.monotonic()
        frame_players, players_tracked, observed_pct = track_players_sam2(
            video_path=work_input_path,
            H=H,
            H_inv=H_inv,
            fps=fps,
            total_frames=total_frames,
            orig_w=width,
            orig_h=height,
            match_format=match_format,
            player_anchors=player_anchors,
            sam_model=sam_model,
            sam_imgsz=sam_imgsz,
            sam_hz=sam_hz,
            progress_callback=_report,
        )
        stage_timings["sam2"] = round(time.monotonic() - t0, 1)

        # Stage 1b (42% - 46%): Camera-Shake / Micro-Pan Stabilization
        t0 = time.monotonic()
        _report(43, "Checking camera stability")
        seek_sec = 0.0
        if isinstance(player_anchors, dict):
            try:
                seek_sec = float(player_anchors.get("seekSec") or 0.0)
            except Exception:
                seek_sec = 0.0
        ref_f_idx = max(0, min(max(0, total_frames - 1), int(round(seek_sec * fps))))
        H_list, H_inv_list, cam_stats = estimate_camera_homographies(
            video_path=work_input_path,
            H_ref=H,
            H_inv_ref=H_inv,
            frame_players=frame_players,
            orig_w=width,
            orig_h=height,
            ref_frame_idx=ref_f_idx,
            static_thresh_px=1.0,
        )
        if cam_stats.get("camera_stabilized"):
            reproject_tracks_with_homographies(
                frame_players=frame_players,
                H_list=H_list,
                H_inv_ref=H_inv,
                fps=fps,
                match_format=match_format,
                orig_w=width,
            )
        f_px, z_far_m = calibrate_camera_pinhole(H_inv, width)
        stage_timings["cam"] = round(time.monotonic() - t0, 1)

        # Stage 2 (46% - 54%): Audio Impact DSP + Pose Swing Signals + Preview
        t0 = time.monotonic()
        use_audio_eff = bool(use_audio_peaks) and os.getenv("FEATHERIQ_VISUAL_ONLY", "").strip() != "1"
        shuttle_turnarounds = None
        shuttle_moving_times = None
        has_audio = has_audio_track(work_input_path)
        if use_audio_eff and has_audio:
            _report(48, "Extracting audio & pose swing signals")
            audio_peaks = detect_audio_impact_peaks(work_input_path)
        else:
            _report(48, "Extracting visual pose swing signals")
            audio_peaks = []
            if use_audio_eff and not has_audio:
                use_audio_eff = False

        swing_kinematics = extract_player_swing_kinematics(
            video_path=work_input_path,
            frame_players=frame_players,
            fps=fps,
            total_frames=total_frames,
            audio_peaks=audio_peaks,
        )
        gated_candidates = gate_and_augment_candidates_with_pose(
            audio_peaks=audio_peaks,
            swing_kinematics=swing_kinematics,
            player_tracks=frame_players,
            fps=fps,
            match_format=match_format,
        )
        stage_timings["pose"] = round(time.monotonic() - t0, 1)

        full_tracknet: Optional[Dict] = None
        if detector_mode == "cv":
            t0 = time.monotonic()
            _report(52, "Scanning shuttle trajectory (TrackNetV3)")
            full_tracknet = track_shuttle_full_clip(
                video_path=work_input_path,
                player_tracks=frame_players,
                H_inv_list=H_inv_list,
                fps=fps,
                total_frames=total_frames,
                orig_w=width,
                orig_h=height,
                match_format=match_format,
                f_px=f_px,
                z_far_m=z_far_m,
                target_fps=30.0,
                force_cpu=True,
            )
            stage_timings["tracknet_full"] = round(time.monotonic() - t0, 1)
            if isinstance(full_tracknet, dict):
                shuttle_turnarounds = full_tracknet.get("turnarounds")
                shuttle_moving_times = full_tracknet.get("moving_times")
            stage_timings["preview"] = 0.0
            stage_timings["gemini"] = 0.0

            # Stage 3 (54% - 65%): Deterministic CV Multi-Sensor Shot Detection
            t0 = time.monotonic()
            _report(56, "Detecting shots deterministically (CV)")
            prepared_shots, cv_r_start, cv_r_end = detect_shots_deterministic(
                full_tracknet=full_tracknet,
                audio_peaks=audio_peaks,
                swing_kinematics=swing_kinematics,
                player_tracks=frame_players,
                fps=fps,
                total_frames=total_frames,
                match_format=match_format,
            )
            stage_timings["cv_shots"] = round(time.monotonic() - t0, 1)
            print(
                f"[FeatherIQ] Deterministic CV detector: {len(prepared_shots)} shot(s) "
                f"(audio={len(audio_peaks)}, turnarounds={len(shuttle_turnarounds or [])}, "
                f"rally={cv_r_start:.2f}s..{cv_r_end:.2f}s).",
                flush=True,
            )

            # Stage 3b (65% - 72%): Reuse precomputed TrackNetV3 in Post-Hit Windows + 7-Class Kinematics
            t0 = time.monotonic()
            _report(66, "Tracking post-hit shuttle windows")
            shuttle_windows = track_shuttle_post_hit_windows(
                video_path=work_input_path,
                shots_raw=prepared_shots,
                player_tracks=frame_players,
                H_inv_list=H_inv_list,
                fps=fps,
                total_frames=total_frames,
                orig_w=width,
                orig_h=height,
                f_px=f_px,
                z_far_m=z_far_m,
                swing_kinematics=swing_kinematics,
                precomputed_tracknet=full_tracknet,
            )
            gemini_result, prepared_shots = classify_shots_kinematics(
                prepared_shots=prepared_shots,
                shuttle_windows=shuttle_windows,
                player_tracks=frame_players,
                H_inv_list=H_inv_list,
                H_list=H_list,
                swing_kinematics=swing_kinematics,
                fps=fps,
                total_frames=total_frames,
                match_format=match_format,
                rally_start_sec=cv_r_start,
                rally_end_sec=cv_r_end,
                full_tracknet=full_tracknet,
            )
            shots, rally_start_sec, rally_end_sec = build_shots_and_speeds(
                gemini_result=gemini_result,
                player_tracks=frame_players,
                audio_peaks=gated_candidates,
                fps=fps,
                total_frames=total_frames,
                match_format=match_format,
                shot_event_cls=ShotEvent,
                swing_kinematics=swing_kinematics,
                shuttle_windows=shuttle_windows,
                H_inv_list=H_inv_list,
                prepared_shots=prepared_shots,
                H_list=H_list,
                shuttle_turnarounds=shuttle_turnarounds,
                shuttle_moving_times=shuttle_moving_times,
                skip_viterbi=True,
            )
            stage_timings["shuttle"] = round(time.monotonic() - t0, 1)
        else:
            if use_audio_eff:
                print(
                    f"[FeatherIQ] Audio peaks: {len(audio_peaks)} raw -> "
                    f"{len(gated_candidates)} pose-gated candidate(s)."
                )
            else:
                print(
                    "[FeatherIQ] Shot detection mode: visual_only "
                    "(clean video pass; pose kinematics used for post-audit & tie-breaking)."
                )

            with tempfile.TemporaryDirectory(prefix="feiq_gem_") as tmpdir:
                t0 = time.monotonic()
                preview_path = Path(tmpdir) / "preview_labeled.mp4"
                render_labeled_preview_video(
                    video_path=work_input_path,
                    player_tracks=frame_players,
                    fps=fps,
                    out_preview_path=preview_path,
                    include_audio=use_audio_eff,
                    H_inv=H_inv,
                )
                stage_timings["preview"] = round(time.monotonic() - t0, 1)

                # Stage 3 (54% - 65%): Gemini Multimodal Pass 1 + 15 fps Target-Side Zoomed Audit Pass 2
                t0 = time.monotonic()
                _report(54, "Analyzing shots with Gemini AI")
                gemini_result = analyze_shots_with_gemini(
                    preview_path=preview_path,
                    duration_sec=duration_sec,
                    match_format=match_format,
                    players_tracked=players_tracked,
                    audio_peaks=audio_peaks,
                    player_tracks=frame_players,
                    fps=fps,
                    progress_callback=_report,
                    source_video_path=work_input_path,
                    swing_kinematics=swing_kinematics,
                    gated_candidates=gated_candidates,
                    visual_only=not use_audio_eff,
                    shuttle_turnarounds=shuttle_turnarounds,
                )
                stage_timings["gemini"] = round(time.monotonic() - t0, 1)

            # Stage 3b (65% - 72%): Pose Tie-Breaker + Post-Hit Shuttle Windows + 2D Drag ODE
            t0 = time.monotonic()
            _report(66, "Tracking post-hit shuttle windows")
            prepared_shots = prepare_shot_candidates(
                gemini_result=gemini_result,
                player_tracks=frame_players,
                audio_peaks=gated_candidates,
                fps=fps,
                total_frames=total_frames,
                match_format=match_format,
                swing_kinematics=swing_kinematics,
                shuttle_turnarounds=shuttle_turnarounds,
                shuttle_moving_times=shuttle_moving_times,
            )
            shuttle_windows = track_shuttle_post_hit_windows(
                video_path=work_input_path,
                shots_raw=prepared_shots,
                player_tracks=frame_players,
                H_inv_list=H_inv_list,
                fps=fps,
                total_frames=total_frames,
                orig_w=width,
                orig_h=height,
                f_px=f_px,
                z_far_m=z_far_m,
                swing_kinematics=swing_kinematics,
            )
            shots, rally_start_sec, rally_end_sec = build_shots_and_speeds(
                gemini_result=gemini_result,
                player_tracks=frame_players,
                audio_peaks=gated_candidates,
                fps=fps,
                total_frames=total_frames,
                match_format=match_format,
                shot_event_cls=ShotEvent,
                swing_kinematics=swing_kinematics,
                shuttle_windows=shuttle_windows,
                H_inv_list=H_inv_list,
                prepared_shots=prepared_shots,
                H_list=H_list,
                shuttle_turnarounds=shuttle_turnarounds,
                shuttle_moving_times=shuttle_moving_times,
            )
            stage_timings["shuttle"] = round(time.monotonic() - t0, 1)

        r_start_f = max(0, min(max(0, total_frames - 1), int(round(rally_start_sec * fps))))
        r_end_f = max(r_start_f, min(max(0, total_frames - 1), int(round(rally_end_sec * fps))))
        rally_active_sec = round(max(0.0, rally_end_sec - rally_start_sec), 1)
        dead_time_sec = round(max(0.0, duration_sec - rally_active_sec), 1)
        distances_ft = compute_distance_covered_ft(frame_players, r_start_f, r_end_f)
        doubles_formation = (
            compute_doubles_formation_stats(frame_players, (r_start_f, r_end_f))
            if match_format == "doubles"
            else None
        )

        shot_type_counts = {t: 0 for t in ALL_SHOT_TYPES}
        for s in shots:
            shot_type_counts[s.shot_type] = shot_type_counts.get(s.shot_type, 0) + 1

        speeds = [s.speed_kmh for s in shots if s.speed_kmh is not None]
        tracked_speed_shots = sum(1 for s in shots if s.speed_provenance == "tracked_drag_ode")
        speed_method = "tracked_drag_ode" if tracked_speed_shots > 0 else "unavailable"
        model_used = gemini_result.get("_model_used") if isinstance(gemini_result, dict) else None
        if detector_mode == "cv":
            engine_label = "SAM 2.1 + TrackNetV3 + Pose (CV)"
            shuttle_tracker_label = (
                "TrackNetV3 Full+Windowed"
                if full_tracknet
                else ("TrackNetV3 Windowed" if tracked_speed_shots > 0 else "Windowed Motion-Blob")
            )
            shot_det_mode = "cv_deterministic"
            hud_footer = "SAM 2.1 + TRACKNETV3  DRAG PHYSICS EST."
        else:
            engine_label = f"SAM 2.1 + {model_used}" if model_used else "SAM 2.1 + Gemini Video"
            shuttle_tracker_label = "TrackNetV3 Windowed" if tracked_speed_shots > 0 else engine_label
            shot_det_mode = "audio_plus_pose" if use_audio_eff else "visual_only"
            hud_footer = "SAM 2.1 + GEMINI  DRAG PHYSICS EST."

        summary = {
            "fps": round(fps, 2),
            "speed_confidence": speed_confidence,
            "speed_method": speed_method,
            "tracked_speed_shots": tracked_speed_shots,
            "engine": engine_label,
            "shuttle_tracker": shuttle_tracker_label,
            "total_shots": len(shots),
            "max_speed_kmh": max(speeds) if speeds else None,
            "avg_quality_score": round(
                sum(s.quality_score for s in shots) / len(shots), 1
            )
            if shots
            else 0.0,
            "distance_covered_ft": distances_ft,
            "shot_type_counts": shot_type_counts,
            "players_tracked": players_tracked,
            "player_observed_pct": observed_pct,
            "audio_peaks_count": len(audio_peaks),
            "shot_detection_mode": shot_det_mode,
            "pose_gated_peaks_count": len(gated_candidates),
            "camera_stabilized": bool(cam_stats.get("camera_stabilized", False)),
            "camera_median_shift_px": float(cam_stats.get("median_shift_px", 0.0)),
            "calibration_preset": calibration_preset,
            "total_frames": total_frames,
            "rally_start_sec": rally_start_sec,
            "rally_end_sec": rally_end_sec,
            "rally_active_sec": rally_active_sec,
            "dead_time_sec": dead_time_sec,
            **({"doubles_formation_pct": doubles_formation} if doubles_formation is not None else {}),
        }

        # Stage 4 (72% - 85%): Render HUD video (optional skip_render for cache-only benchmarks)
        t0 = time.monotonic()
        if skip_render:
            print(
                f"[FeatherIQ] Skipping HUD video render (skip_render=True; {len(shots)} shots, "
                f"tracked_speeds={tracked_speed_shots}, rally={rally_start_sec:.2f}s..{rally_end_sec:.2f}s).",
                flush=True,
            )
        else:
            _report(72, "Rendering HUD video")
            print(
                f"[FeatherIQ] Rendering HUD ({len(shots)} shots, tracked_speeds={tracked_speed_shots}, "
                f"players={players_tracked}, rally={rally_start_sec:.2f}s..{rally_end_sec:.2f}s)...",
                flush=True,
            )
            _render_hud_video(
                work_input_path=work_input_path,
                output_path=output_path,
                H_inv=H_inv,
                frame_players=frame_players,
                shots=shots,
                rally_end_sec=rally_end_sec,
                fps=fps,
                out_fps_str=out_fps_str,
                width=width,
                height=height,
                total_frames=total_frames,
                progress_callback=_report,
                H_inv_list=H_inv_list,
                engine_footer=hud_footer,
            )
        stage_timings["render"] = round(time.monotonic() - t0, 1)
        stage_timings["total"] = round(time.monotonic() - t_pipe_start, 1)
        summary["stage_timings_sec"] = stage_timings
        timing_str = ", ".join(f"{k}={v:.1f}s" for k, v in stage_timings.items())
        print(f"[FeatherIQ] Stage timings: {timing_str}", flush=True)

        # Optional cache dump for instant shot-edit rerendering
        if cache_json_path is not None:
            cache_json_path.parent.mkdir(parents=True, exist_ok=True)
            cache_payload = {
                "version": 3,
                "fps": fps,
                "out_fps_str": out_fps_str,
                "width": width,
                "height": height,
                "total_frames": total_frames,
                "match_format": match_format,
                "calibration_preset": calibration_preset,
                "court_corners": court_corners,
                "rally_start_sec": rally_start_sec,
                "rally_end_sec": rally_end_sec,
                "summary": summary,
                "shots": [asdict(s) for s in shots],
                "player_tracks": frame_players,
            }
            cache_json_path.write_text(json.dumps(cache_payload), encoding="utf-8")
            print(f"[FeatherIQ] Saved cache JSON to {cache_json_path}")

        _report(85, "Video analysis complete")
        return {
            "summary": summary,
            "shots": [asdict(s) for s in shots],
        }
    finally:
        if temp_norm_path is not None:
            temp_norm_path.unlink(missing_ok=True)


def rerender_from_cache(
    video_path: Path,
    cache_json_path: Path,
    output_path: Path,
) -> Dict:
    """Re-render HUD video directly from a cached JSON file without re-running SAM 2 or Gemini."""
    data = json.loads(cache_json_path.read_text(encoding="utf-8"))
    court_corners = data["court_corners"]
    calibration_preset = data.get("calibration_preset", "full_doubles")
    fps = float(data["fps"])
    out_fps_str = str(data.get("out_fps_str") or _select_cfr_fps(fps, fps)[1])
    width = int(data["width"])
    height = int(data["height"])
    total_frames = int(data["total_frames"])
    rally_end_sec = float(data.get("rally_end_sec", total_frames / max(1.0, fps)))

    _, dst_pts = _resolve_calibration_points(
        court_corners, width, height, calibration_preset=calibration_preset
    )
    H = build_homography(court_corners, width, height, calibration_preset=calibration_preset)
    H_inv = invert_homography(H, calibration_preset=calibration_preset, dst_coords=dst_pts)

    frame_players_raw = data["player_tracks"]
    frame_players: List[Dict[str, Dict]] = []
    for fdata in frame_players_raw:
        conv = {}
        for lbl, d in fdata.items():
            entry = {
                "foot_px": (float(d["foot_px"][0]), float(d["foot_px"][1])),
                "head_px": (float(d["head_px"][0]), float(d["head_px"][1])),
                "court_m": (float(d["court_m"][0]), float(d["court_m"][1])),
                "observed": bool(d.get("observed", True)),
            }
            if "bbox" in d and isinstance(d["bbox"], (list, tuple)) and len(d["bbox"]) == 4:
                entry["bbox"] = tuple(float(v) for v in d["bbox"])
            if "obs_alpha" in d:
                entry["obs_alpha"] = float(d["obs_alpha"])
            conv[lbl] = entry
        frame_players.append(conv)

    shots: List[ShotEvent] = []
    for s in data.get("shots", []):
        hit_f = int(s.get("hit_frame", round(float(s["timestamp_sec"]) * fps)))
        shots.append(
            ShotEvent(
                shot_number=int(s["shot_number"]),
                player_label=str(s["player_label"]),
                shot_type=str(s["shot_type"]),
                speed_kmh=None if s.get("speed_kmh") is None else float(s["speed_kmh"]),
                speed_mph=None if s.get("speed_mph") is None else float(s["speed_mph"]),
                quality_score=float(s.get("quality_score", 6.5)),
                landing_x_m=float(s.get("landing_x_m", 3.05)),
                landing_y_m=float(s.get("landing_y_m", 6.7)),
                timestamp_sec=float(s["timestamp_sec"]),
                is_unforced_error=bool(s.get("is_unforced_error", False)),
                notes=str(s.get("notes", "")),
                hit_frame=hit_f,
                end_frame=int(s.get("end_frame", hit_f)),
                start_x_m=float(s.get("start_x_m", 3.05)),
                start_y_m=float(s.get("start_y_m", 10.0)),
                contact_posture=str(s.get("contact_posture", "mid")),
                court_zone=str(s.get("court_zone", "mid")),
                speed_provenance=str(s.get("speed_provenance", "unavailable")),
            )
        )
    shots.sort(key=lambda s: (s.hit_frame, s.shot_number))

    hud_footer = (
        "SAM 2.1 + TRACKNETV3  DRAG PHYSICS EST."
        if (data.get("summary") or {}).get("shot_detection_mode") == "cv_deterministic"
        else "SAM 2.1 + GEMINI  DRAG PHYSICS EST."
    )
    work_input_path, temp_norm_path = normalize_input_video_if_needed(video_path, output_path.parent)
    try:
        _render_hud_video(
            work_input_path=work_input_path,
            output_path=output_path,
            H_inv=H_inv,
            frame_players=frame_players,
            shots=shots,
            rally_end_sec=rally_end_sec,
            fps=fps,
            out_fps_str=out_fps_str,
            width=width,
            height=height,
            total_frames=total_frames,
            engine_footer=hud_footer,
        )
    finally:
        if temp_norm_path is not None:
            temp_norm_path.unlink(missing_ok=True)

    return {"summary": data.get("summary", {}), "shots": [asdict(s) for s in shots]}


def _parse_json_arg(raw: str, is_corners: bool = False):
    path = Path(raw)
    text = path.read_text(encoding="utf-8") if path.exists() else raw
    parsed = json.loads(text)
    if is_corners:
        if not isinstance(parsed, list) or len(parsed) < 4:
            raise ValueError("--corners must be a JSON array of at least 4 calibration points.")
        if len(parsed) > 4 and not all(isinstance(pt, (list, tuple)) and len(pt) >= 4 for pt in parsed):
            raise ValueError("--corners with >4 points requires [nx, ny, mx, my] tuples.")
    return parsed


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Run FeatherIQ v3 (SAM 2.1 + Gemini) locally.")
    parser.add_argument("--video", required=True, help="Path to input video file.")
    parser.add_argument(
        "--output",
        default="",
        help="Path to output annotated MP4 (defaults to <video>_annotated.mp4).",
    )
    parser.add_argument(
        "--corners",
        default="[[0.15,0.15],[0.85,0.15],[0.95,0.92],[0.05,0.92]]",
        help="4 normalized [x,y] corners (or N>=4 [nx,ny,mx,my] tuples) as JSON string or file.",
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
        "--anchors",
        default="",
        help="Optional player_anchors JSON string or path to JSON file.",
    )
    parser.add_argument(
        "--sam-model",
        default="",
        help="Optional SAM 2.1 model weight (default: sam2.1_s.pt on CUDA, sam2.1_t.pt on CPU).",
    )
    parser.add_argument(
        "--sam-imgsz",
        type=int,
        default=0,
        help="Optional SAM 2.1 image size (default: 640 on CUDA, 512 on CPU).",
    )
    parser.add_argument(
        "--sam-hz",
        type=float,
        default=0.0,
        help="Optional SAM 2.1 keyframe rate in Hz (default: 15.0 on CUDA, 4.0 on CPU).",
    )
    parser.add_argument(
        "--save-json",
        default="",
        help="Optional path to save tracking + shots cache JSON for instant rerendering.",
    )
    parser.add_argument(
        "--rerender-from-json",
        default="",
        help="Re-render HUD video from a cached JSON file without re-running SAM 2.1 or Gemini.",
    )
    parser.add_argument(
        "--use-audio-peaks",
        action="store_true",
        default=True,
        help="Use audio impact peak DSP alongside visual pose cues (enabled by default).",
    )
    parser.add_argument(
        "--visual-only",
        action="store_true",
        help="Disable audio impact peaks and run pure visual-only Gemini shot detection.",
    )
    parser.add_argument(
        "--shot-detector",
        default="",
        choices=["", "gemini", "cv"],
        help="Shot detection backend: cv (default, deterministic v4.3) or gemini (BYOK multimodal).",
    )
    args = parser.parse_args()

    in_path = Path(args.video)
    out_path = (
        Path(args.output)
        if args.output
        else in_path.with_name(f"{in_path.stem}_annotated.mp4")
    )

    if args.rerender_from_json:
        result = rerender_from_cache(
            video_path=in_path,
            cache_json_path=Path(args.rerender_from_json),
            output_path=out_path,
        )
    else:
        corners = _parse_json_arg(args.corners, is_corners=True)
        anchors = _parse_json_arg(args.anchors) if args.anchors else None
        cache_path = Path(args.save_json) if args.save_json else None
        result = analyze_video(
            input_path=in_path,
            output_path=out_path,
            court_corners=corners,
            match_format=args.format,
            calibration_preset=args.preset,
            player_anchors=anchors,
            sam_model=args.sam_model or None,
            sam_imgsz=args.sam_imgsz or None,
            sam_hz=args.sam_hz or None,
            cache_json_path=cache_path,
            use_audio_peaks=bool(args.use_audio_peaks) and not bool(args.visual_only),
            shot_detector=args.shot_detector or None,
        )

    print("\n=== FeatherIQ Analysis Summary ===")
    print(json.dumps(result["summary"], indent=2))
    print(f"\nOutput video: {out_path}")
    if result["shots"]:
        print("\nShots:")
        for s in result["shots"]:
            err_tag = " [ERR]" if s["is_unforced_error"] else ""
            speed_disp = f"~{s['speed_kmh']:4.1f} km/h" if s["speed_kmh"] is not None else "    -- km/h"
            prov_tag = s.get("speed_provenance", "unavailable")
            print(
                f"  #{s['shot_number']:02d} {s['timestamp_sec']:5.2f}s | {s['player_label']} | "
                f"{s['shot_type']:<5} | {speed_disp} ({prov_tag}) | Q={s['quality_score']}/10 | "
                f"({s['landing_x_m']:.2f}m, {s['landing_y_m']:.2f}m){err_tag}"
            )
    else:
        print("\nNo shots detected.")
