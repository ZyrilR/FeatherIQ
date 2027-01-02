"""
FeatherIQ SAM 2.1 Video Player Tracker (v3.1)
Uses ultralytics.models.sam.SAM2VideoPredictor to track P1-P4 continuously
through net occlusion, lighting glare, and mid-rally crossovers without
picking up spectators or adjacent-court players.

v3.1 improvements:
  - Ignores un-detected synthetic fallback anchors (`detected: false`)
  - Enforces court-half & pairwise IoU checks on prompt boxes
  - Auto-scans 0-6s for the cleanest unoccluded anchor frame (plus per-slot recovery)
  - Guards SAM 2.1 propagation against court-half crossing & near-occludes-far snapping
  - Applies a dedicated kinematic court-map filter (airborne jump/net-cutoff guard,
    hard court-half bounds, 5.5 m/s velocity despiking, zero-phase smoothing, and
    0.20 m stationary hysteresis deadband) separate from pixel foot rings
"""

from __future__ import annotations

import math
import tempfile
from pathlib import Path
from typing import Callable, Dict, List, Optional, Tuple

import cv2
import numpy as np
import torch
from scipy.signal import savgol_filter
from ultralytics import YOLO
from ultralytics.models.sam import SAM2VideoPredictor

COURT_WIDTH_M = 6.1
COURT_LENGTH_M = 13.4
NET_Y_M = 6.7
MAX_HUMAN_SPEED_MPS = 5.5
DEADBAND_M = 0.16
RAMP_M = 0.32
WEIGHTS_DIR = Path(__file__).resolve().parent / "weights"


def _resolve_weights_path(model_name: str) -> str:
    p = Path(model_name)
    if p.is_absolute() or p.parent != Path("."):
        return str(p)
    in_weights = WEIGHTS_DIR / p.name
    if in_weights.exists():
        return str(in_weights)
    in_root = Path(__file__).resolve().parent / p.name
    if in_root.exists():
        return str(in_root)
    WEIGHTS_DIR.mkdir(parents=True, exist_ok=True)
    return str(in_weights)


DEFAULT_SLOT_COURT_POS: Dict[str, Dict[str, Tuple[float, float]]] = {
    "singles": {
        "P1": (3.05, 10.4),
        "P2": (3.05, 3.0),
    },
    "doubles": {
        "P1": (1.6, 10.4),
        "P2": (4.5, 10.4),
        "P3": (1.6, 3.0),
        "P4": (4.5, 3.0),
    },
}


def _expected_side_for_slot(slot: str, match_format: str) -> str:
    if match_format == "singles":
        return "near" if slot == "P1" else "far"
    return "near" if slot in ("P1", "P2") else "far"


def _project_to_court_safe(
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


def _project_to_image(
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


def _calibrate_pinhole(H_inv: np.ndarray, frame_w: int) -> Tuple[float, float]:
    depth_pairs = ((0.0, 6.7), (0.0, 4.72), (4.72, 8.68), (0.0, 8.68))
    estimates: List[Tuple[float, float]] = []
    for y_a, y_b in depth_pairs:
        al = _project_to_image(H_inv, 0.0, y_a)
        ar = _project_to_image(H_inv, COURT_WIDTH_M, y_a)
        bl = _project_to_image(H_inv, 0.0, y_b)
        br = _project_to_image(H_inv, COURT_WIDTH_M, y_b)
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


def _pinhole_ppm_at_y(f_px: float, z_far_m: float, y_m: float) -> float:
    y_clamped = max(0.0, min(COURT_LENGTH_M, y_m))
    z_m = max(3.4, z_far_m - y_clamped)
    return max(12.0, f_px / z_m)


def _clamp_box(
    box: Tuple[float, float, float, float], w: int, h: int
) -> List[float]:
    x1, y1, x2, y2 = box
    x1 = max(0.0, min(float(w - 2), x1))
    y1 = max(0.0, min(float(h - 2), y1))
    x2 = max(x1 + 2.0, min(float(w - 1), x2))
    y2 = max(y1 + 2.0, min(float(h - 1), y2))
    return [float(x1), float(y1), float(x2), float(y2)]


def _box_iou(
    a: Tuple[float, float, float, float] | List[float],
    b: Tuple[float, float, float, float] | List[float],
) -> float:
    ix1 = max(float(a[0]), float(b[0]))
    iy1 = max(float(a[1]), float(b[1]))
    ix2 = min(float(a[2]), float(b[2]))
    iy2 = min(float(a[3]), float(b[3]))
    if ix2 <= ix1 or iy2 <= iy1:
        return 0.0
    inter = (ix2 - ix1) * (iy2 - iy1)
    aa = max(1e-6, (float(a[2]) - float(a[0])) * (float(a[3]) - float(a[1])))
    ba = max(1e-6, (float(b[2]) - float(b[0])) * (float(b[3]) - float(b[1])))
    return inter / max(1e-6, aa + ba - inter)


def _box_horiz_overlap_ratio(
    a: Tuple[float, float, float, float] | List[float],
    b: Tuple[float, float, float, float] | List[float],
) -> float:
    """Return 1D horizontal X-overlap divided by the narrower box's width."""
    ox = max(0.0, min(float(a[2]), float(b[2])) - max(float(a[0]), float(b[0])))
    if ox <= 0.0:
        return 0.0
    min_w = max(1.0, min(float(a[2]) - float(a[0]), float(b[2]) - float(b[0])))
    return ox / min_w


def _far_max_height_px(f_px: float, z_far_m: float) -> float:
    """Maximum plausible pixel height for a far-court player standing right behind the net."""
    return 1.38 * 1.65 * _pinhole_ppm_at_y(f_px, z_far_m, NET_Y_M)


def _box_side_ok(
    box: Tuple[float, float, float, float] | List[float],
    H: np.ndarray,
    expected_side: str,
    y_margin_m: float = 0.15,
    f_px: Optional[float] = None,
    z_far_m: Optional[float] = None,
) -> bool:
    """Return True if box bottom-center projects onto the expected court half without crossing the net."""
    fx = 0.5 * (float(box[0]) + float(box[2]))
    fy = float(box[3])
    cm = _project_to_court_safe(H, fx, fy)
    if cm is None:
        return False
    mx, my = cm
    if not (-1.35 <= mx <= COURT_WIDTH_M + 1.35 and -0.9 <= my <= COURT_LENGTH_M + 1.8):
        return False
    if expected_side == "near":
        return my >= (NET_Y_M - y_margin_m)
    if my > (NET_Y_M + y_margin_m):
        return False
    if f_px is not None and z_far_m is not None:
        bh = float(box[3]) - float(box[1])
        if bh > _far_max_height_px(f_px, z_far_m):
            return False
    return True


def _sample_torso_lab(
    frame_bgr: np.ndarray,
    box: Tuple[float, float, float, float] | List[float],
) -> Optional[Tuple[float, float, float]]:
    """Compute green-masked median CIELAB color of a player's torso for slot matching."""
    fh, fw = frame_bgr.shape[:2]
    x1, y1, x2, y2 = float(box[0]), float(box[1]), float(box[2]), float(box[3])
    bw = max(1.0, x2 - x1)
    bh = max(1.0, y2 - y1)
    rx0 = max(0, min(fw - 1, int(round(x1 + 0.26 * bw))))
    ry0 = max(0, min(fh - 1, int(round(y1 + 0.20 * bh))))
    rx1 = max(rx0 + 1, min(fw, int(round(x2 - 0.26 * bw))))
    ry1 = max(ry0 + 1, min(fh, int(round(y1 + 0.48 * bh))))
    crop = frame_bgr[ry0:ry1, rx0:rx1]
    if crop.size == 0 or crop.shape[0] < 4 or crop.shape[1] < 4:
        return None
    hsv = cv2.cvtColor(crop, cv2.COLOR_BGR2HSV)
    # Exclude green court mat pixels
    green_mask = (hsv[:, :, 0] >= 36) & (hsv[:, :, 0] <= 92) & (hsv[:, :, 1] >= 40)
    lab = cv2.cvtColor(crop, cv2.COLOR_BGR2LAB).astype(np.float64)
    # Convert OpenCV LAB to standard CIE L*(0..100), a*(-128..127), b*(-128..127)
    l_ch = lab[:, :, 0] * (100.0 / 255.0)
    a_ch = lab[:, :, 1] - 128.0
    b_ch = lab[:, :, 2] - 128.0
    keep = ~green_mask
    if int(np.count_nonzero(keep)) >= max(6, int(0.25 * keep.size)):
        return (
            float(np.median(l_ch[keep])),
            float(np.median(a_ch[keep])),
            float(np.median(b_ch[keep])),
        )
    return (
        float(np.median(l_ch)),
        float(np.median(a_ch)),
        float(np.median(b_ch)),
    )


def _lab_distance(
    a: Optional[Tuple[float, float, float]],
    b: Optional[Tuple[float, float, float]],
) -> float:
    if a is None or b is None:
        return 0.0
    return math.sqrt((a[0] - b[0]) ** 2 + (a[1] - b[1]) ** 2 + (a[2] - b[2]) ** 2)


def _detect_anchor_person_boxes(
    anchor_frame: np.ndarray,
    H: np.ndarray,
    H_inv: np.ndarray,
    f_px: float,
    z_far_m: float,
    device: str,
    yolo_model: Optional[YOLO] = None,
) -> List[Dict]:
    """Run single-frame YOLO person detection on full frame + zoomed far-court band."""
    fh, fw = anchor_frame.shape[:2]
    if yolo_model is None:
        det_weights = _resolve_weights_path("yolo11m.pt" if device == "cuda" else "yolo11n.pt")
        yolo_model = YOLO(det_weights)

    raw_boxes: List[Tuple[float, float, float, float, float]] = []

    def _collect(img: np.ndarray, x_off: int, y_off: int, sx: float, sy: float, conf: float) -> None:
        results = yolo_model.predict(
            img,
            classes=[0],
            conf=conf,
            verbose=False,
            device=device,
            imgsz=960 if device == "cuda" else 640,
        )
        if not results:
            return
        res = results[0]
        if res.boxes is None or len(res.boxes) == 0:
            return
        xyxy = res.boxes.xyxy.cpu().numpy()
        confs = res.boxes.conf.cpu().numpy()
        for box, c in zip(xyxy, confs):
            x1 = x_off + float(box[0]) / sx
            y1 = y_off + float(box[1]) / sy
            x2 = x_off + float(box[2]) / sx
            y2 = y_off + float(box[3]) / sy
            raw_boxes.append((x1, y1, x2, y2, float(c)))

    # 1) Full-frame pass
    _collect(anchor_frame, 0, 0, 1.0, 1.0, conf=0.15)

    # 2) Zoomed far-court band pass (catches ~90px far players P3/P4 behind net mesh)
    far_l = _project_to_image(H_inv, 0.0, 0.0) or (0.3 * fw, 0.52 * fh)
    far_r = _project_to_image(H_inv, COURT_WIDTH_M, 0.0) or (0.7 * fw, 0.52 * fh)
    net_l = _project_to_image(H_inv, 0.0, NET_Y_M) or (0.2 * fw, 0.65 * fh)
    net_r = _project_to_image(H_inv, COURT_WIDTH_M, NET_Y_M) or (0.8 * fw, 0.65 * fh)
    h_at_far = 1.65 * _pinhole_ppm_at_y(f_px, z_far_m, 0.0)
    h_at_net = 1.65 * _pinhole_ppm_at_y(f_px, z_far_m, NET_Y_M)

    cx0 = max(0, int(min(far_l[0], net_l[0]) - 0.12 * fw))
    cx1 = min(fw, int(max(far_r[0], net_r[0]) + 0.12 * fw))
    cy0 = max(0, int(min(far_l[1], far_r[1]) - max(1.9 * h_at_far, 0.10 * fh)))
    cy1 = min(fh, int(max(net_l[1], net_r[1]) + max(0.35 * h_at_net, 0.06 * fh)))
    if (cx1 - cx0) >= 64 and (cy1 - cy0) >= 48:
        crop = anchor_frame[cy0:cy1, cx0:cx1]
        up_scale = min(3.0, max(1.5, 960.0 / float(max(crop.shape[1], crop.shape[0]))))
        crop_up = cv2.resize(
            crop,
            (int(round(crop.shape[1] * up_scale)), int(round(crop.shape[0] * up_scale))),
            interpolation=cv2.INTER_CUBIC,
        )
        _collect(crop_up, cx0, cy0, up_scale, up_scale, conf=0.14)

    # Deduplicate overlapping boxes (keep higher confidence)
    raw_boxes.sort(key=lambda b: b[4], reverse=True)
    kept: List[Tuple[float, float, float, float, float]] = []
    for cand in raw_boxes:
        if all(_box_iou(cand[:4], k[:4]) < 0.55 for k in kept):
            kept.append(cand)

    detections: List[Dict] = []
    for x1, y1, x2, y2, c in kept:
        bh = y2 - y1
        bw = x2 - x1
        if bh < max(24.0, 0.40 * h_at_far) or bw < 10.0:
            continue
        fx = 0.5 * (x1 + x2)
        fy = y2
        court_pt = _project_to_court_safe(H, fx, fy)
        detections.append(
            {
                "box": (x1, y1, x2, y2),
                "foot_px": (fx, fy),
                "court_m": court_pt,
                "conf": c,
                "bh": bh,
                "torso_lab": _sample_torso_lab(anchor_frame, (x1, y1, x2, y2)),
            }
        )
    return detections


def _synthesize_fallback_box(
    slot: str,
    match_format: str,
    foot_px: Optional[Tuple[float, float]],
    court_m: Optional[Tuple[float, float]],
    H_inv: np.ndarray,
    f_px: float,
    z_far_m: float,
    frame_w: int,
    frame_h: int,
) -> List[float]:
    defaults = DEFAULT_SLOT_COURT_POS.get(match_format, DEFAULT_SLOT_COURT_POS["doubles"])
    def_m = defaults.get(slot, (3.05, 10.4))
    my = court_m[1] if court_m is not None else def_m[1]
    if foot_px is None:
        proj = _project_to_image(H_inv, def_m[0], def_m[1])
        if proj is not None:
            fx, fy = proj
        else:
            fx = (def_m[0] / COURT_WIDTH_M) * frame_w
            fy = (def_m[1] / COURT_LENGTH_M) * frame_h
    else:
        fx, fy = foot_px

    ppm = _pinhole_ppm_at_y(f_px, z_far_m, my)
    h_exp = max(40.0, 1.65 * ppm)
    box_h = 0.95 * h_exp
    box_w = 0.38 * h_exp
    return _clamp_box(
        (fx - 0.5 * box_w, fy - box_h, fx + 0.5 * box_w, fy),
        frame_w,
        frame_h,
    )


def _match_dets_to_side_slots(
    side_slots: List[str],
    dets: List[Dict],
    used_idx: set[int],
    resolved: Dict[str, List[float]],
    valid_flags: Dict[str, bool],
    players_map: Dict,
    fw: int,
    fh: int,
    expected_side: str,
    max_iou: float = 0.25,
) -> None:
    """Assign top non-overlapping detections on one court half to side_slots."""
    if not side_slots:
        return
    cands: List[Tuple[int, Dict]] = []
    for idx, d in enumerate(dets):
        if idx in used_idx:
            continue
        cm = d["court_m"]
        if cm is None:
            continue
        if not (-1.25 <= cm[0] <= COURT_WIDTH_M + 1.25 and -0.8 <= cm[1] <= COURT_LENGTH_M + 1.6):
            continue
        my = cm[1]
        if expected_side == "near" and my < (NET_Y_M - 0.18):
            continue
        if expected_side == "far" and my > (NET_Y_M + 0.15):
            continue
        # Reject detections overlapping already-resolved slots
        if any(_box_iou(d["box"], r_box) >= max_iou for r_box in resolved.values()):
            continue
        cands.append((idx, d))

    # Score by in-court first, then higher confidence
    cands.sort(
        key=lambda item: (
            0 if (0.0 <= item[1]["court_m"][0] <= COURT_WIDTH_M and 0.0 <= item[1]["court_m"][1] <= COURT_LENGTH_M) else 1,
            -item[1]["conf"],
        )
    )

    # Greedily select up to len(side_slots) mutually non-overlapping detections
    picked: List[Tuple[int, Dict]] = []
    for idx, d in cands:
        if all(_box_iou(d["box"], p[1]["box"]) < max_iou for p in picked):
            picked.append((idx, d))
            if len(picked) == len(side_slots):
                break

    if not picked:
        return

    # If we have 2 slots and 2 picks, check whether anchor torsoLab/X gives a better ordering
    if len(side_slots) == 2 and len(picked) == 2:
        s0, s1 = side_slots[0], side_slots[1]
        e0 = players_map.get(s0) if isinstance(players_map, dict) else None
        e1 = players_map.get(s1) if isinstance(players_map, dict) else None
        lab0 = tuple(e0["torsoLab"]) if (isinstance(e0, dict) and e0.get("detected", True) is not False and isinstance(e0.get("torsoLab"), (list, tuple)) and len(e0["torsoLab"]) == 3) else None
        lab1 = tuple(e1["torsoLab"]) if (isinstance(e1, dict) and e1.get("detected", True) is not False and isinstance(e1.get("torsoLab"), (list, tuple)) and len(e1["torsoLab"]) == 3) else None
        x0 = float(e0["footNorm"][0]) * fw if (isinstance(e0, dict) and e0.get("detected", True) is not False and isinstance(e0.get("footNorm"), (list, tuple)) and len(e0["footNorm"]) == 2) else None
        x1 = float(e1["footNorm"][0]) * fw if (isinstance(e1, dict) and e1.get("detected", True) is not False and isinstance(e1.get("footNorm"), (list, tuple)) and len(e1["footNorm"]) == 2) else None

        p_a, p_b = picked[0], picked[1]
        if lab0 is not None or lab1 is not None or x0 is not None or x1 is not None:
            def _pair_cost(d_first: Dict, d_second: Dict) -> float:
                cost = 0.0
                if lab0 is not None:
                    cost += _lab_distance(lab0, d_first.get("torso_lab")) * 0.8
                if lab1 is not None:
                    cost += _lab_distance(lab1, d_second.get("torso_lab")) * 0.8
                if x0 is not None:
                    cost += abs(d_first["foot_px"][0] - x0) / max(1.0, float(fw)) * 40.0
                if x1 is not None:
                    cost += abs(d_second["foot_px"][0] - x1) / max(1.0, float(fw)) * 40.0
                return cost

            if _pair_cost(p_b[1], p_a[1]) < _pair_cost(p_a[1], p_b[1]):
                picked = [p_b, p_a]
        else:
            picked.sort(key=lambda item: item[1]["foot_px"][0])

    for s, (idx, d) in zip(side_slots, picked):
        used_idx.add(idx)
        resolved[s] = _clamp_box(d["box"], fw, fh)
        valid_flags[s] = True


def resolve_player_prompt_boxes(
    anchor_frame: np.ndarray,
    H: np.ndarray,
    H_inv: np.ndarray,
    match_format: str,
    player_anchors: Optional[Dict],
    device: str = "cpu",
    yolo_model: Optional[YOLO] = None,
    trust_anchor_boxes: bool = True,
    max_iou: float = 0.25,
    allow_synthetic_fallback: bool = True,
    cached_dets: Optional[List[Dict]] = None,
) -> Tuple[List[str], List[List[float]], List[bool]]:
    """
    Resolve one pixel bounding box [x1, y1, x2, y2] per player slot (P1-P2 or P1-P4)
    on anchor_frame. Rejects `detected: false` synthetic anchors, wrong-half boxes,
    and overlapping boxes (IoU >= max_iou).

    Returns (slots, boxes, valid_flags) where valid_flags[i] is True only when
    boxes[i] came from a verified non-overlapping detection (never synthetic fallback).
    """
    fh, fw = anchor_frame.shape[:2]
    slots = ["P1", "P2"] if match_format == "singles" else ["P1", "P2", "P3", "P4"]
    f_px, z_far_m = _calibrate_pinhole(H_inv, fw)
    players_map = (
        player_anchors.get("players", {})
        if isinstance(player_anchors, dict) and isinstance(player_anchors.get("players"), dict)
        else {}
    )

    resolved: Dict[str, List[float]] = {}
    valid_flags: Dict[str, bool] = {s: False for s in slots}
    need_match: List[Tuple[str, Optional[Tuple[float, float]], Optional[Tuple[float, float]]]] = []

    if trust_anchor_boxes:
        for slot in slots:
            entry = players_map.get(slot)
            if not isinstance(entry, dict):
                need_match.append((slot, None, None))
                continue

            # NEVER blindly trust synthetic fallback boxes where detected is explicitly False
            if entry.get("detected") is False:
                need_match.append((slot, None, None))
                continue

            exp_side = _expected_side_for_slot(slot, match_format)
            bn = entry.get("boxNorm")
            if (
                isinstance(bn, (list, tuple))
                and len(bn) == 4
                and all(isinstance(v, (int, float)) and math.isfinite(v) for v in bn)
            ):
                area = max(0.0, float(bn[2]) - float(bn[0])) * max(0.0, float(bn[3]) - float(bn[1]))
                if area >= 0.0005:
                    cand_box = _clamp_box(
                        (
                            float(bn[0]) * fw,
                            float(bn[1]) * fh,
                            float(bn[2]) * fw,
                            float(bn[3]) * fh,
                        ),
                        fw,
                        fh,
                    )
                    if (
                        _box_side_ok(cand_box, H, exp_side)
                        and all(_box_iou(cand_box, r_box) < max_iou for r_box in resolved.values())
                    ):
                        resolved[slot] = cand_box
                        valid_flags[slot] = True
                        continue

            fn = entry.get("footNorm")
            cm = entry.get("courtM")
            foot_px = (
                (float(fn[0]) * fw, float(fn[1]) * fh)
                if isinstance(fn, (list, tuple)) and len(fn) == 2
                else None
            )
            court_m = (
                (float(cm[0]), float(cm[1]))
                if isinstance(cm, (list, tuple)) and len(cm) == 2
                else (_project_to_court_safe(H, foot_px[0], foot_px[1]) if foot_px else None)
            )
            need_match.append((slot, foot_px, court_m))
    else:
        for slot in slots:
            need_match.append((slot, None, None))

    if need_match:
        dets = (
            cached_dets
            if cached_dets is not None
            else _detect_anchor_person_boxes(anchor_frame, H, H_inv, f_px, z_far_m, device, yolo_model=yolo_model)
        )
        used_idx: set[int] = set()

        # First reject detections already claimed by accepted explicit boxNorm entries
        for idx, d in enumerate(dets):
            if any(_box_iou(d["box"], r_box) >= max_iou for r_box in resolved.values()):
                used_idx.add(idx)

        # 1) Match slots with verified footNorm to closest unused non-overlapping box on their half
        with_foot = [item for item in need_match if item[1] is not None]
        still_unmatched: List[str] = []

        for slot, foot_px, court_m in with_foot:
            assert foot_px is not None
            exp_side = _expected_side_for_slot(slot, match_format)
            best_i = -1
            best_dist = float("inf")
            my = court_m[1] if court_m is not None else NET_Y_M
            max_match_px = max(90.0, 0.95 * 1.65 * _pinhole_ppm_at_y(f_px, z_far_m, my))
            for idx, d in enumerate(dets):
                if idx in used_idx:
                    continue
                if not _box_side_ok(d["box"], H, exp_side):
                    continue
                if any(_box_iou(d["box"], r_box) >= max_iou for r_box in resolved.values()):
                    continue
                dist = math.hypot(d["foot_px"][0] - foot_px[0], d["foot_px"][1] - foot_px[1])
                if dist < best_dist and dist <= max_match_px:
                    best_dist = dist
                    best_i = idx
            if best_i >= 0:
                used_idx.add(best_i)
                resolved[slot] = _clamp_box(dets[best_i]["box"], fw, fh)
                valid_flags[slot] = True
            else:
                still_unmatched.append(slot)

        for slot, foot_px, _ in need_match:
            if foot_px is None and slot not in resolved:
                still_unmatched.append(slot)

        # 2) Assign remaining slots using near/far court-half split + appearance/X matching
        if still_unmatched:
            near_slots = [s for s in still_unmatched if _expected_side_for_slot(s, match_format) == "near"]
            far_slots = [s for s in still_unmatched if _expected_side_for_slot(s, match_format) == "far"]
            # Assign near slots first so foreground players always win occlusion boundaries
            _match_dets_to_side_slots(
                near_slots, dets, used_idx, resolved, valid_flags, players_map, fw, fh, "near", max_iou=max_iou
            )
            _match_dets_to_side_slots(
                far_slots, dets, used_idx, resolved, valid_flags, players_map, fw, fh, "far", max_iou=max_iou
            )

        if allow_synthetic_fallback:
            for slot in slots:
                if slot not in resolved:
                    resolved[slot] = _synthesize_fallback_box(
                        slot, match_format, None, None, H_inv, f_px, z_far_m, fw, fh
                    )
                    valid_flags[slot] = False
        else:
            for slot in slots:
                if slot not in resolved:
                    resolved[slot] = [0.0, 0.0, 0.0, 0.0]
                    valid_flags[slot] = False

    boxes = [resolved[s] for s in slots]
    flags = [valid_flags[s] for s in slots]
    return slots, boxes, flags


def _score_candidate_boxes(
    boxes: List[List[float]],
    valid_flags: List[bool],
) -> Tuple[int, float, float]:
    """Score candidate anchor frame: (num_valid_slots, -max_pairwise_iou, min_foot_sep_px)."""
    valid_boxes = [b for b, ok in zip(boxes, valid_flags) if ok]
    n_valid = len(valid_boxes)
    if n_valid <= 1:
        return (n_valid, 0.0, 0.0)
    max_iou = 0.0
    min_sep = float("inf")
    for i in range(n_valid):
        fx_i = 0.5 * (valid_boxes[i][0] + valid_boxes[i][2])
        fy_i = valid_boxes[i][3]
        for j in range(i + 1, n_valid):
            iou = _box_iou(valid_boxes[i], valid_boxes[j])
            if iou > max_iou:
                max_iou = iou
            fx_j = 0.5 * (valid_boxes[j][0] + valid_boxes[j][2])
            fy_j = valid_boxes[j][3]
            sep = math.hypot(fx_i - fx_j, fy_i - fy_j)
            if sep < min_sep:
                min_sep = sep
    return (n_valid, -max_iou, min_sep if math.isfinite(min_sep) else 0.0)


def _extract_anchor_torso_lab(
    player_anchors: Optional[Dict],
    slot: str,
) -> Optional[Tuple[float, float, float]]:
    if not isinstance(player_anchors, dict):
        return None
    players_map = player_anchors.get("players")
    if not isinstance(players_map, dict):
        return None
    entry = players_map.get(slot)
    if not isinstance(entry, dict) or entry.get("detected", True) is False:
        return None
    tl = entry.get("torsoLab")
    if isinstance(tl, (list, tuple)) and len(tl) == 3 and all(isinstance(v, (int, float)) and math.isfinite(v) for v in tl):
        return (float(tl[0]), float(tl[1]), float(tl[2]))
    return None


def _select_clean_anchor_frame(
    cap: cv2.VideoCapture,
    initial_anchor_idx: int,
    H: np.ndarray,
    H_inv: np.ndarray,
    fps: float,
    total_frames: int,
    match_format: str,
    player_anchors: Optional[Dict],
    device: str,
) -> Tuple[int, List[str], List[List[float]], List[bool], Dict[str, Optional[Tuple[float, float, float]]], YOLO]:
    """
    Pick the cleanest unoccluded anchor frame where all expected slots are detected
    on their proper court halves with minimal overlap. Falls back to scanning 0-6s
    at ~2 Hz when the initial calibration frame has missing/overlapping slots.
    Also extracts reference torso CIELAB appearance for each slot.
    """
    det_weights = _resolve_weights_path("yolo11m.pt" if device == "cuda" else "yolo11n.pt")
    yolo_model = YOLO(det_weights)

    cap.set(cv2.CAP_PROP_POS_FRAMES, initial_anchor_idx)
    ok, init_frame = cap.read()
    if not ok or init_frame is None:
        cap.set(cv2.CAP_PROP_POS_FRAMES, 0)
        ok, init_frame = cap.read()
        initial_anchor_idx = 0
    if not ok or init_frame is None:
        raise RuntimeError("Could not read anchor frame for SAM 2.1 tracking.")

    slots, init_boxes, init_flags = resolve_player_prompt_boxes(
        anchor_frame=init_frame,
        H=H,
        H_inv=H_inv,
        match_format=match_format,
        player_anchors=player_anchors,
        device=device,
        yolo_model=yolo_model,
        trust_anchor_boxes=True,
        max_iou=0.25,
        allow_synthetic_fallback=True,
    )
    init_score = _score_candidate_boxes(init_boxes, init_flags)
    if init_score[0] == len(slots) and (-init_score[1]) < 0.25:
        ref_labs: Dict[str, Optional[Tuple[float, float, float]]] = {}
        for s_lbl, b_box, ok_f in zip(slots, init_boxes, init_flags):
            lab = _sample_torso_lab(init_frame, b_box) if ok_f else None
            ref_labs[s_lbl] = lab if lab is not None else _extract_anchor_torso_lab(player_anchors, s_lbl)
        return initial_anchor_idx, slots, init_boxes, init_flags, ref_labs, yolo_model

    # Otherwise scan 0-6s at ~2 Hz (up to 13 candidate frames)
    print(
        f"[FeatherIQ] Anchor frame {initial_anchor_idx} had {init_score[0]}/{len(slots)} "
        f"clean slots (max_iou={-init_score[1]:.2f}); scanning 0-6s for unoccluded frame...",
        flush=True,
    )
    max_scan_f = min(max(0, total_frames - 1), int(round(6.0 * fps)))
    step_f = max(1, int(round(0.5 * fps)))
    cand_indices = list(range(0, max_scan_f + 1, step_f))[:13]
    if initial_anchor_idx not in cand_indices and 0 <= initial_anchor_idx < total_frames:
        cand_indices.append(initial_anchor_idx)

    best_idx = initial_anchor_idx
    best_boxes = init_boxes
    best_flags = init_flags
    best_score = init_score
    best_frame = init_frame

    for c_idx in cand_indices:
        if c_idx == initial_anchor_idx:
            continue
        cap.set(cv2.CAP_PROP_POS_FRAMES, int(c_idx))
        ok_c, frame_c = cap.read()
        if not ok_c or frame_c is None:
            continue
        _, c_boxes, c_flags = resolve_player_prompt_boxes(
            anchor_frame=frame_c,
            H=H,
            H_inv=H_inv,
            match_format=match_format,
            player_anchors=player_anchors,
            device=device,
            yolo_model=yolo_model,
            trust_anchor_boxes=False,
            max_iou=0.25,
            allow_synthetic_fallback=True,
        )
        c_score = _score_candidate_boxes(c_boxes, c_flags)
        if c_score > best_score:
            best_score = c_score
            best_idx = int(c_idx)
            best_boxes = c_boxes
            best_flags = c_flags
            best_frame = frame_c
        if best_score[0] == len(slots) and (-best_score[1]) < 0.08:
            break

    ref_labs = {}
    for s_lbl, b_box, ok_f in zip(slots, best_boxes, best_flags):
        lab = _sample_torso_lab(best_frame, b_box) if ok_f else None
        ref_labs[s_lbl] = lab if lab is not None else _extract_anchor_torso_lab(player_anchors, s_lbl)

    print(
        f"[FeatherIQ] Selected clean anchor frame {best_idx} ({best_idx / max(1.0, fps):.2f}s): "
        f"{best_score[0]}/{len(slots)} clean slots (max_iou={-best_score[1]:.2f})",
        flush=True,
    )
    return best_idx, slots, best_boxes, best_flags, ref_labs, yolo_model


def _find_single_slot_frame(
    cap: cv2.VideoCapture,
    missing_slot: str,
    existing_observations: Dict[int, Dict[str, Dict]],
    H: np.ndarray,
    H_inv: np.ndarray,
    fps: float,
    total_frames: int,
    match_format: str,
    player_anchors: Optional[Dict],
    device: str,
    yolo_model: YOLO,
) -> Optional[Tuple[int, List[float]]]:
    """Scan 0-12s at 1 Hz to find the first clear, unoccluded frame for a single missing slot."""
    exp_side = _expected_side_for_slot(missing_slot, match_format)
    max_scan_f = min(max(0, total_frames - 1), int(round(12.0 * fps)))
    step_f = max(1, int(round(fps)))
    fh_ref = 0
    fw_ref = 0

    for c_idx in range(0, max_scan_f + 1, step_f):
        cap.set(cv2.CAP_PROP_POS_FRAMES, int(c_idx))
        ok, frame = cap.read()
        if not ok or frame is None:
            continue
        fh_ref, fw_ref = frame.shape[:2]
        f_px, z_far_m = _calibrate_pinhole(H_inv, fw_ref)
        dets = _detect_anchor_person_boxes(frame, H, H_inv, f_px, z_far_m, device, yolo_model=yolo_model)

        # Avoid boxes overlapping any player already tracked near c_idx
        near_boxes: List[Tuple[float, float, float, float]] = []
        if existing_observations:
            closest_f = min(existing_observations.keys(), key=lambda f: abs(f - c_idx))
            if abs(closest_f - c_idx) <= max(step_f, int(round(0.5 * fps))):
                for d_obs in existing_observations[closest_f].values():
                    if "bbox" in d_obs:
                        near_boxes.append(tuple(d_obs["bbox"]))

        best_box: Optional[List[float]] = None
        best_conf = -1.0
        for d in dets:
            if not _box_side_ok(d["box"], H, exp_side, y_margin_m=0.12, f_px=f_px, z_far_m=z_far_m):
                continue
            if any(_box_iou(d["box"], nb) >= 0.20 for nb in near_boxes):
                continue
            if d["conf"] > best_conf:
                best_conf = d["conf"]
                best_box = _clamp_box(d["box"], fw_ref, fh_ref)

        if best_box is not None:
            return int(c_idx), best_box
    return None


def _mask_to_player_obs(
    mask_bool: np.ndarray,
    orig_w: int,
    orig_h: int,
    H: np.ndarray,
) -> Optional[Dict]:
    area = int(np.count_nonzero(mask_bool))
    if area < 16 or area > int(0.35 * orig_w * orig_h):
        return None

    ys, xs = np.nonzero(mask_bool)
    x_min = int(xs.min())
    x_max = int(xs.max())
    y_min = int(ys.min())
    y_max = int(ys.max())
    mask_h = max(1, y_max - y_min + 1)

    top_cut = y_min + max(3, int(round(0.15 * mask_h)))
    top_sel = ys <= top_cut
    hx = float(np.median(xs[top_sel])) if np.any(top_sel) else float(np.median(xs))
    hy = float(np.percentile(ys, 2))

    bot_cut = y_max - max(4, int(round(0.08 * mask_h)))
    bot_sel = ys >= bot_cut
    fx = float(np.median(xs[bot_sel])) if np.any(bot_sel) else float(np.median(xs))
    fy = float(np.percentile(ys, 98))

    court_pt = _project_to_court_safe(H, fx, fy)
    if court_pt is None:
        return None
    mx = max(-1.0, min(7.1, float(court_pt[0])))
    my = max(-0.5, min(14.5, float(court_pt[1])))
    return {
        "foot_px": (fx, fy),
        "head_px": (hx, hy),
        "court_m": (mx, my),
        "bbox": (float(x_min), float(y_min), float(x_max), float(y_max)),
        "mask_h": float(mask_h),
    }


def _mask_overlap_stats(mask_a: np.ndarray, mask_b: np.ndarray) -> Tuple[float, float]:
    """Return (iou, containment_of_a_in_b) for two boolean masks."""
    area_a = int(np.count_nonzero(mask_a))
    if area_a == 0:
        return 0.0, 0.0
    area_b = int(np.count_nonzero(mask_b))
    if area_b == 0:
        return 0.0, 0.0
    inter = int(np.count_nonzero(mask_a & mask_b))
    if inter == 0:
        return 0.0, 0.0
    union = area_a + area_b - inter
    return inter / float(max(1, union)), inter / float(area_a)


def _write_sampled_clip(
    cap: cv2.VideoCapture,
    frame_indices: List[int],
    out_path: Path,
    fps: float,
    orig_w: int,
    orig_h: int,
    max_long_edge: int = 960,
) -> Tuple[int, float, int, int]:
    """
    Write selected frame indices in exact order to a temp mp4 for SAM2VideoPredictor.
    Uses sequential grab/retrieve when indices are strictly ascending (avoiding slow H.264
    GOP random seeks) and downscales to max_long_edge to cut mask transfer & CPU cost ~4x.
    Returns (written_count, scale, clip_w, clip_h).
    """
    scale = min(1.0, float(max_long_edge) / float(max(1, max(orig_w, orig_h))))
    clip_w = max(2, int(round((orig_w * scale) / 2.0)) * 2)
    clip_h = max(2, int(round((orig_h * scale) / 2.0)) * 2)
    eff_scale = float(clip_w) / float(max(1, orig_w))

    fourcc = cv2.VideoWriter_fourcc(*"mp4v")
    writer = cv2.VideoWriter(str(out_path), fourcc, max(1.0, fps), (clip_w, clip_h))
    written = 0
    is_ascending = len(frame_indices) > 1 and all(
        frame_indices[k] > frame_indices[k - 1] for k in range(1, len(frame_indices))
    )

    if is_ascending:
        cur_f = int(frame_indices[0])
        cap.set(cv2.CAP_PROP_POS_FRAMES, cur_f)
        target_set = set(frame_indices)
        max_f = int(frame_indices[-1])
        while cur_f <= max_f:
            if cur_f in target_set:
                ok, frame = cap.read()
                if not ok or frame is None:
                    break
                if clip_w != orig_w or clip_h != orig_h:
                    frame = cv2.resize(frame, (clip_w, clip_h), interpolation=cv2.INTER_AREA)
                writer.write(frame)
                written += 1
            else:
                if not cap.grab():
                    break
            cur_f += 1
    else:
        for idx in frame_indices:
            cap.set(cv2.CAP_PROP_POS_FRAMES, int(idx))
            ok, frame = cap.read()
            if not ok or frame is None:
                break
            if clip_w != orig_w or clip_h != orig_h:
                frame = cv2.resize(frame, (clip_w, clip_h), interpolation=cv2.INTER_AREA)
            writer.write(frame)
            written += 1
    writer.release()
    return written, eff_scale, clip_w, clip_h


def _point_in_shrunk_box(
    pt: Tuple[float, float],
    box: Tuple[float, float, float, float],
    shrink_x_frac: float = 0.04,
) -> bool:
    x1, y1, x2, y2 = float(box[0]), float(box[1]), float(box[2]), float(box[3])
    inset = max(0.0, (x2 - x1) * shrink_x_frac)
    return (x1 + inset) <= float(pt[0]) <= (x2 - inset) and y1 <= float(pt[1]) <= y2


def _filter_frame_slot_collisions(
    frame_obs: Dict[str, Dict],
    frame_masks: Dict[str, np.ndarray],
    match_format: str,
    last_valid_foot: Dict[str, Tuple[float, float]],
    ref_labs: Optional[Dict[str, Optional[Tuple[float, float, float]]]] = None,
) -> Tuple[Dict[str, Dict], Dict[str, np.ndarray]]:
    """
    Enforce stricter per-frame occlusion & collapse guards:
      1. Near-occludes-far: drop far mask if IoU >= 0.20, containment >= 0.22,
         or far foot/bbox-center falls inside near player's horizontally shrunk bbox.
      2. Same-side collapse: trigger if mask IoU >= 0.32, containment >= 0.45,
         or (box_iou >= 0.42 and foot_m_dist <= 0.55m); drop the slot with highest
         combined jump + torso CIELAB appearance penalty.
    """
    near_slots = [s for s in frame_obs if _expected_side_for_slot(s, match_format) == "near"]
    far_slots = [s for s in frame_obs if _expected_side_for_slot(s, match_format) == "far"]

    for fs in list(far_slots):
        if fs not in frame_obs or fs not in frame_masks:
            continue
        f_obs = frame_obs[fs]
        fb = f_obs["bbox"]
        f_center = (0.5 * (float(fb[0]) + float(fb[2])), 0.5 * (float(fb[1]) + float(fb[3])))
        f_foot = f_obs["foot_px"]
        for ns in near_slots:
            if ns not in frame_obs or ns not in frame_masks:
                continue
            nb = frame_obs[ns]["bbox"]
            nb_h = max(1.0, float(nb[3]) - float(nb[1]))
            iou, contain_fs = _mask_overlap_stats(frame_masks[fs], frame_masks[ns])
            x_ov_nf = _box_horiz_overlap_ratio(fb, nb)
            waist_snap_ov = (
                x_ov_nf >= 0.45
                and float(fb[3]) >= float(nb[1]) + 0.15 * nb_h
                and float(fb[3]) <= float(nb[3]) + 0.08 * nb_h
            )
            if (
                iou >= 0.20
                or contain_fs >= 0.22
                or _point_in_shrunk_box(f_foot, nb, 0.0)
                or _point_in_shrunk_box(f_center, nb, 0.0)
                or waist_snap_ov
            ):
                frame_obs.pop(fs, None)
                frame_masks.pop(fs, None)
                break

    for side_group in (
        [s for s in frame_obs if _expected_side_for_slot(s, match_format) == "near"],
        [s for s in frame_obs if _expected_side_for_slot(s, match_format) == "far"],
    ):
        if len(side_group) == 2:
            s_a, s_b = side_group[0], side_group[1]
            if s_a in frame_masks and s_b in frame_masks and s_a in frame_obs and s_b in frame_obs:
                iou, contain_a = _mask_overlap_stats(frame_masks[s_a], frame_masks[s_b])
                _, contain_b = _mask_overlap_stats(frame_masks[s_b], frame_masks[s_a])
                box_a = frame_obs[s_a]["bbox"]
                box_b = frame_obs[s_b]["bbox"]
                b_iou = _box_iou(box_a, box_b)
                x_ov = _box_horiz_overlap_ratio(box_a, box_b)
                cm_a = frame_obs[s_a]["court_m"]
                cm_b = frame_obs[s_b]["court_m"]
                foot_m_dist = math.hypot(cm_a[0] - cm_b[0], cm_a[1] - cm_b[1])

                # Check partial-body collapse (e.g. P2 riding on P1's shorts/legs with low mask IoU)
                lab_collapse = False
                if ref_labs:
                    ra, rb = ref_labs.get(s_a), ref_labs.get(s_b)
                    la, lb = frame_obs[s_a].get("torso_lab"), frame_obs[s_b].get("torso_lab")
                    if ra is not None and rb is not None and _lab_distance(ra, rb) >= 16.0:
                        a_matches_b = la is not None and (_lab_distance(la, rb) + 12.0 < _lab_distance(la, ra))
                        b_matches_a = lb is not None and (_lab_distance(lb, ra) + 12.0 < _lab_distance(lb, rb))
                        # Collapse onto one partner's shirt (XOR: one is right, the other stole their shirt)
                        if a_matches_b != b_matches_a:
                            lab_collapse = True

                nested_body = (
                    x_ov >= 0.55
                    and (
                        _point_in_shrunk_box(frame_obs[s_a]["foot_px"], box_b, 0.06)
                        or _point_in_shrunk_box(frame_obs[s_b]["foot_px"], box_a, 0.06)
                    )
                )
                if (
                    iou >= 0.30
                    or max(contain_a, contain_b) >= 0.42
                    or (b_iou >= 0.38 and foot_m_dist <= 0.65)
                    or (x_ov >= 0.55 and foot_m_dist <= 0.90)
                    or (nested_body and (lab_collapse or b_iou >= 0.25))
                    or (lab_collapse and (x_ov >= 0.35 or foot_m_dist <= 1.25))
                ):
                    def _drop_penalty(sl: str) -> float:
                        prev = last_valid_foot.get(sl)
                        jump_px = 0.0
                        if prev is not None:
                            cur = frame_obs[sl]["foot_px"]
                            jump_px = math.hypot(cur[0] - prev[0], cur[1] - prev[1])
                        mh = float(frame_obs[sl].get("mask_h", 120.0))
                        pen = jump_px / max(30.0, 0.25 * mh)
                        if ref_labs:
                            r_lab = ref_labs.get(sl)
                            o_lab = frame_obs[sl].get("torso_lab")
                            if r_lab is not None and o_lab is not None:
                                pen += _lab_distance(o_lab, r_lab) / 18.0
                        return pen

                    drop_slot = s_a if _drop_penalty(s_a) > _drop_penalty(s_b) else s_b
                    frame_obs.pop(drop_slot, None)
                    frame_masks.pop(drop_slot, None)

    return frame_obs, frame_masks


def _run_sam2_clip(
    clip_path: Path,
    frame_indices: List[int],
    slots: List[str],
    prompt_bboxes: List[List[float]],
    orig_w: int,
    orig_h: int,
    H: np.ndarray,
    match_format: str,
    sam_model: str,
    sam_imgsz: int,
    device: str,
    f_px: float,
    z_far_m: float,
    ref_labs: Optional[Dict[str, Optional[Tuple[float, float, float]]]] = None,
    on_frame_done: Optional[Callable[[int, int], None]] = None,
    clip_w: Optional[int] = None,
    clip_h: Optional[int] = None,
) -> Dict[int, Dict[str, Dict]]:
    """Run SAM2VideoPredictor with pinhole size, court-half, near-occludes-far, and collision guards."""
    cw = int(clip_w or orig_w)
    ch = int(clip_h or orig_h)
    sx_to_clip = float(cw) / float(max(1, orig_w))
    sy_to_clip = float(ch) / float(max(1, orig_h))
    sx_to_orig = float(orig_w) / float(max(1, cw))
    sy_to_orig = float(orig_h) / float(max(1, ch))
    scaled_bboxes = [
        [
            float(b[0]) * sx_to_clip,
            float(b[1]) * sy_to_clip,
            float(b[2]) * sx_to_clip,
            float(b[3]) * sy_to_clip,
        ]
        for b in prompt_bboxes
    ]
    # Transform H so clip-space pixels project directly into court meters
    S_clip_to_orig = np.array(
        [[sx_to_orig, 0.0, 0.0], [0.0, sy_to_orig, 0.0], [0.0, 0.0, 1.0]],
        dtype=np.float64,
    )
    H_clip = H @ S_clip_to_orig

    predictor = SAM2VideoPredictor(
        overrides=dict(
            model=sam_model,
            imgsz=sam_imgsz,
            device=device,
            save=False,
            verbose=False,
            conf=0.25,
        )
    )
    n_expected = len(frame_indices)
    observations: Dict[int, Dict[str, Dict]] = {}
    last_valid_foot: Dict[str, Tuple[float, float]] = {}

    results_iter = predictor(
        source=str(clip_path),
        bboxes=scaled_bboxes,
        stream=True,
    )
    for local_i, result in enumerate(results_iter):
        if local_i >= n_expected:
            break
        orig_idx = frame_indices[local_i]
        frame_obs: Dict[str, Dict] = {}
        frame_masks: Dict[str, np.ndarray] = {}
        orig_img = getattr(result, "orig_img", None)

        if result.masks is not None and result.masks.data is not None:
            masks_t = result.masks.data
            n_masks = int(masks_t.shape[0])
            for m_i in range(min(n_masks, len(slots))):
                slot = slots[m_i]
                m_np = masks_t[m_i].detach().cpu().numpy()
                if m_np.shape[0] != ch or m_np.shape[1] != cw:
                    m_np = cv2.resize(
                        m_np.astype(np.float32),
                        (cw, ch),
                        interpolation=cv2.INTER_NEAREST,
                    )
                m_bool = m_np > 0.5
                obs_clip = _mask_to_player_obs(m_bool, cw, ch, H_clip)
                if obs_clip is None:
                    continue

                # Map clip-space pixel coordinates back to full original frame coordinates
                bx1, by1, bx2, by2 = obs_clip["bbox"]
                obs = {
                    "foot_px": (obs_clip["foot_px"][0] * sx_to_orig, obs_clip["foot_px"][1] * sy_to_orig),
                    "head_px": (obs_clip["head_px"][0] * sx_to_orig, obs_clip["head_px"][1] * sy_to_orig),
                    "court_m": obs_clip["court_m"],
                    "bbox": (bx1 * sx_to_orig, by1 * sy_to_orig, bx2 * sx_to_orig, by2 * sy_to_orig),
                    "mask_h": obs_clip["mask_h"] * sy_to_orig,
                }

                # Pinhole mask-height sanity guard + far-court near-player height ceiling
                exp_side = _expected_side_for_slot(slot, match_format)
                h_exp = 1.65 * _pinhole_ppm_at_y(f_px, z_far_m, obs["court_m"][1])
                if obs["mask_h"] > 2.25 * h_exp or obs["mask_h"] < 0.28 * h_exp:
                    continue
                if exp_side == "far" and obs["mask_h"] > _far_max_height_px(f_px, z_far_m):
                    continue

                # 1) Strict court-half guard: prevent far slots from claiming near-court net players
                my = obs["court_m"][1]
                if exp_side == "near" and my < (NET_Y_M - 0.18):
                    continue
                if exp_side == "far" and my > (NET_Y_M + 0.15):
                    continue

                if orig_img is not None:
                    obs["torso_lab"] = _sample_torso_lab(orig_img, obs_clip["bbox"])

                frame_obs[slot] = obs
                frame_masks[slot] = m_bool

        # 2) & 3) Near-occludes-far & same-side collapse guards
        frame_obs, frame_masks = _filter_frame_slot_collisions(
            frame_obs=frame_obs,
            frame_masks=frame_masks,
            match_format=match_format,
            last_valid_foot=last_valid_foot,
            ref_labs=ref_labs,
        )

        if frame_obs:
            observations[orig_idx] = frame_obs
            for sl, obs in frame_obs.items():
                last_valid_foot[sl] = obs["foot_px"]

        if on_frame_done is not None:
            on_frame_done(local_i + 1, n_expected)
        done = local_i + 1
        if done == 1 or done % 10 == 0 or done == n_expected:
            print(f"[FeatherIQ]   SAM 2.1 keyframe {done}/{n_expected}", flush=True)

    return observations


def _smooth_series(vals: np.ndarray, fps: float, window_sec: float = 0.18) -> np.ndarray:
    n = len(vals)
    win = max(5, int(round(fps * window_sec)))
    if win % 2 == 0:
        win += 1
    if n < win:
        return vals.copy()
    try:
        return savgol_filter(vals, window_length=win, polyorder=2, mode="nearest")
    except Exception:
        kernel = np.ones(win, dtype=np.float64) / float(win)
        padded = np.pad(vals, (win // 2, win // 2), mode="edge")
        return np.convolve(padded, kernel, mode="valid")


def _filter_court_map_track(
    kf: np.ndarray,
    mx_kf: np.ndarray,
    my_kf: np.ndarray,
    foot_y_kf: np.ndarray,
    head_y_kf: np.ndarray,
    mask_h_kf: np.ndarray,
    total_frames: int,
    fps: float,
    expected_side: str,
    f_px: float,
    z_far_m: float,
    max_speed_mps: float = MAX_HUMAN_SPEED_MPS,
    deadband_m: float = DEADBAND_M,
    ramp_m: float = RAMP_M,
) -> Tuple[np.ndarray, np.ndarray]:
    """
    Dedicated kinematic court-map filter for a single player slot:
      1. Airborne jump & net-tape foot-cutoff guard (bridges unreliable depth keyframes)
      2. Hard court-half bounds
      3. Physical velocity despiking on sparse keyframes + dense rate limiter
      4. Zero-phase Savitzky-Golay smoothing (~0.35s)
      5. Stationary hysteresis deadband (~0.20m) so standing dots stay rock-steady
    """
    n_kf = len(kf)
    mx = mx_kf.astype(np.float64).copy()
    my = my_kf.astype(np.float64).copy()

    y_min_bound = (NET_Y_M + 0.15) if expected_side == "near" else 0.0
    y_max_bound = COURT_LENGTH_M if expected_side == "near" else (NET_Y_M - 0.15)
    x_min_bound = 0.10
    x_max_bound = COURT_WIDTH_M - 0.10

    # 1) Airborne jump & net-tape foot-cutoff guard (on sparse keyframes)
    if n_kf >= 3:
        reliable_depth = np.ones(n_kf, dtype=bool)
        half_win_f = fps * 1.0
        for k in range(n_kf):
            in_win = np.abs(kf - kf[k]) <= half_win_f
            med_fy = float(np.median(foot_y_kf[in_win]))
            med_hy = float(np.median(head_y_kf[in_win]))
            med_mh = float(np.median(mask_h_kf[in_win]))
            h_exp = 1.65 * _pinhole_ppm_at_y(f_px, z_far_m, float(my[k]))

            is_jump = (
                (med_fy - float(foot_y_kf[k])) > 0.14 * h_exp
                and (med_hy - float(head_y_kf[k])) > 0.10 * h_exp
            )
            is_net_cutoff = (
                expected_side == "far"
                and med_mh > 12.0
                and float(mask_h_kf[k]) < 0.72 * med_mh
                and (med_fy - float(foot_y_kf[k])) > 0.08 * h_exp
            )
            if is_jump or is_net_cutoff:
                reliable_depth[k] = False

        if np.any(reliable_depth) and not np.all(reliable_depth):
            good_idx = np.flatnonzero(reliable_depth)
            my = np.interp(kf, kf[good_idx], my[good_idx])
            # Damp horizontal noise during airborne jump/cutoff keyframes
            mx_bridged = np.interp(kf, kf[good_idx], mx[good_idx])
            bad = ~reliable_depth
            mx[bad] = 0.55 * mx_bridged[bad] + 0.45 * mx[bad]

    # 2) Hard court-half clamping on keyframes
    mx = np.clip(mx, x_min_bound, x_max_bound)
    my = np.clip(my, y_min_bound, y_max_bound)

    # 3) Physical velocity despiking on sparse keyframes (reject single-frame teleports)
    if n_kf >= 3:
        for _ in range(2):
            keep = np.ones(n_kf, dtype=bool)
            for k in range(1, n_kf - 1):
                dt_l = max(1e-3, (float(kf[k]) - float(kf[k - 1])) / max(1.0, fps))
                dt_r = max(1e-3, (float(kf[k + 1]) - float(kf[k])) / max(1.0, fps))
                sp_l = math.hypot(mx[k] - mx[k - 1], my[k] - my[k - 1]) / dt_l
                sp_r = math.hypot(mx[k + 1] - mx[k], my[k + 1] - my[k]) / dt_r
                sp_lr = math.hypot(mx[k + 1] - mx[k - 1], my[k + 1] - my[k - 1]) / (dt_l + dt_r)
                if sp_l > max_speed_mps and sp_r > max_speed_mps and sp_lr < max_speed_mps * 0.9:
                    keep[k] = False
            if np.count_nonzero(keep) >= 2 and not np.all(keep):
                good = np.flatnonzero(keep)
                mx = np.interp(kf, kf[good], mx[good])
                my = np.interp(kf, kf[good], my[good])
            else:
                break

    # Dense interpolation across all frames
    all_f = np.arange(total_frames, dtype=np.float64)
    mx_d = np.interp(all_f, kf, mx)
    my_d = np.interp(all_f, kf, my)

    # Forward-backward rate limiter so instantaneous teleports are mathematically impossible
    max_step = (max_speed_mps + 0.3) / max(1.0, fps)
    for f in range(1, total_frames):
        dx = mx_d[f] - mx_d[f - 1]
        dy = my_d[f] - my_d[f - 1]
        d = math.hypot(dx, dy)
        if d > max_step:
            ratio = max_step / d
            mx_d[f] = mx_d[f - 1] + dx * ratio
            my_d[f] = my_d[f - 1] + dy * ratio

    # 4) Zero-phase low-pass smoothing (~0.35s)
    mx_s = np.clip(_smooth_series(mx_d, fps, window_sec=0.35), x_min_bound, x_max_bound)
    my_s = np.clip(_smooth_series(my_d, fps, window_sec=0.35), y_min_bound, y_max_bound)

    # 5) Stationary hysteresis deadband (eliminates micro-jitter while keeping dashes crisp)
    out_x = np.empty(total_frames, dtype=np.float64)
    out_y = np.empty(total_frames, dtype=np.float64)
    disp_x = float(mx_s[0]) if total_frames > 0 else 3.05
    disp_y = float(my_s[0]) if total_frames > 0 else (10.4 if expected_side == "near" else 3.0)
    span = max(1e-4, ramp_m - deadband_m)
    for f in range(total_frames):
        tx = float(mx_s[f])
        ty = float(my_s[f])
        d = math.hypot(tx - disp_x, ty - disp_y)
        if d <= deadband_m:
            pass  # hold rock-steady
        elif d < ramp_m:
            u = (d - deadband_m) / span
            alpha = (u * u) * 0.22
            disp_x += alpha * (tx - disp_x)
            disp_y += alpha * (ty - disp_y)
        else:
            alpha = 0.28
            disp_x += alpha * (tx - disp_x)
            disp_y += alpha * (ty - disp_y)
        disp_x = max(x_min_bound, min(x_max_bound, disp_x))
        disp_y = max(y_min_bound, min(y_max_bound, disp_y))
        out_x[f] = disp_x
        out_y[f] = disp_y

    return out_x, out_y


def _despike_pixel_keyframes(
    kf: np.ndarray,
    xs: np.ndarray,
    ys: np.ndarray,
    fps: float,
    max_px_speed: float,
) -> Tuple[np.ndarray, np.ndarray]:
    """Reject isolated single-keyframe pixel teleports (2-pass check)."""
    x_out = xs.astype(np.float64).copy()
    y_out = ys.astype(np.float64).copy()
    n_kf = len(kf)
    if n_kf < 3 or max_px_speed <= 0.0:
        return x_out, y_out
    for _ in range(2):
        keep = np.ones(n_kf, dtype=bool)
        for k in range(1, n_kf - 1):
            dt_l = max(1e-3, (float(kf[k]) - float(kf[k - 1])) / max(1.0, fps))
            dt_r = max(1e-3, (float(kf[k + 1]) - float(kf[k])) / max(1.0, fps))
            sp_l = math.hypot(x_out[k] - x_out[k - 1], y_out[k] - y_out[k - 1]) / dt_l
            sp_r = math.hypot(x_out[k + 1] - x_out[k], y_out[k + 1] - y_out[k]) / dt_r
            sp_lr = math.hypot(x_out[k + 1] - x_out[k - 1], y_out[k + 1] - y_out[k - 1]) / (dt_l + dt_r)
            if sp_l > max_px_speed and sp_r > max_px_speed and sp_lr < max_px_speed * 0.9:
                keep[k] = False
        if np.count_nonzero(keep) >= 2 and not np.all(keep):
            good = np.flatnonzero(keep)
            x_out = np.interp(kf, kf[good], x_out[good])
            y_out = np.interp(kf, kf[good], y_out[good])
        else:
            break
    return x_out, y_out


def _interpolate_and_smooth_tracks(
    slots: List[str],
    observations: Dict[int, Dict[str, Dict]],
    total_frames: int,
    fps: float,
    stride: int,
    H_inv: Optional[np.ndarray] = None,
    f_px: Optional[float] = None,
    z_far_m: Optional[float] = None,
    match_format: str = "doubles",
    orig_w: int = 1080,
) -> Tuple[List[Dict[str, Dict]], List[str], Dict[str, float]]:
    """
    Linearly interpolate sparse SAM keyframes to all frames, mark observed vs held,
    apply light Savitzky-Golay smoothing to foot_px/head_px, and apply the dedicated
    kinematic court-map filter to court_m.
    """
    if (f_px is None or z_far_m is None) and H_inv is not None:
        f_px, z_far_m = _calibrate_pinhole(H_inv, orig_w)
    f_px_val = float(f_px if f_px is not None else 0.85 * orig_w)
    z_far_val = float(z_far_m if z_far_m is not None else 18.0)

    obs_window = max(stride, int(round(fps * 0.45)))
    frame_players: List[Dict[str, Dict]] = [{} for _ in range(total_frames)]
    players_tracked: List[str] = []
    observed_pct: Dict[str, float] = {}
    all_f = np.arange(total_frames, dtype=np.float64)

    for slot in slots:
        slot_frames = sorted(f for f, d in observations.items() if slot in d)
        if not slot_frames:
            observed_pct[slot] = 0.0
            continue

        players_tracked.append(slot)
        kf = np.array(slot_frames, dtype=np.float64)
        fx = np.array([observations[f][slot]["foot_px"][0] for f in slot_frames], dtype=np.float64)
        fy = np.array([observations[f][slot]["foot_px"][1] for f in slot_frames], dtype=np.float64)
        hx = np.array([observations[f][slot]["head_px"][0] for f in slot_frames], dtype=np.float64)
        hy = np.array([observations[f][slot]["head_px"][1] for f in slot_frames], dtype=np.float64)
        mx = np.array([observations[f][slot]["court_m"][0] for f in slot_frames], dtype=np.float64)
        my = np.array([observations[f][slot]["court_m"][1] for f in slot_frames], dtype=np.float64)
        mh = np.array(
            [
                float(observations[f][slot].get("mask_h", max(10.0, fy[i] - hy[i])))
                for i, f in enumerate(slot_frames)
            ],
            dtype=np.float64,
        )

        # Extract keyframe bboxes (fall back to tight box from foot/head/mask_h if omitted)
        bx1 = np.empty(len(slot_frames), dtype=np.float64)
        by1 = np.empty(len(slot_frames), dtype=np.float64)
        bx2 = np.empty(len(slot_frames), dtype=np.float64)
        by2 = np.empty(len(slot_frames), dtype=np.float64)
        for i, f in enumerate(slot_frames):
            bb = observations[f][slot].get("bbox")
            if isinstance(bb, (list, tuple)) and len(bb) == 4:
                bx1[i], by1[i], bx2[i], by2[i] = float(bb[0]), float(bb[1]), float(bb[2]), float(bb[3])
            else:
                half_w = max(8.0, 0.19 * mh[i])
                bx1[i] = fx[i] - half_w
                bx2[i] = fx[i] + half_w
                by1[i] = hy[i]
                by2[i] = max(hy[i] + 8.0, fy[i])

        # Despike + light smoothing for tight video foot rings, head pills, and bboxes
        med_my = float(np.median(my)) if len(my) > 0 else NET_Y_M
        max_px_speed = (MAX_HUMAN_SPEED_MPS + 1.8) * _pinhole_ppm_at_y(f_px_val, z_far_val, med_my)
        fx_d, fy_d = _despike_pixel_keyframes(kf, fx, fy, fps, max_px_speed)
        hx_d, hy_d = _despike_pixel_keyframes(kf, hx, hy, fps, max_px_speed)
        bx1_d, by1_d = _despike_pixel_keyframes(kf, bx1, by1, fps, max_px_speed)
        bx2_d, by2_d = _despike_pixel_keyframes(kf, bx2, by2, fps, max_px_speed)
        fx_s = _smooth_series(np.interp(all_f, kf, fx_d), fps, window_sec=0.16)
        fy_s = _smooth_series(np.interp(all_f, kf, fy_d), fps, window_sec=0.16)
        hx_s = _smooth_series(np.interp(all_f, kf, hx_d), fps, window_sec=0.16)
        hy_s = _smooth_series(np.interp(all_f, kf, hy_d), fps, window_sec=0.16)
        bx1_s = _smooth_series(np.interp(all_f, kf, bx1_d), fps, window_sec=0.16)
        by1_s = _smooth_series(np.interp(all_f, kf, by1_d), fps, window_sec=0.16)
        bx2_s = _smooth_series(np.interp(all_f, kf, bx2_d), fps, window_sec=0.16)
        by2_s = _smooth_series(np.interp(all_f, kf, by2_d), fps, window_sec=0.16)

        # Dedicated kinematic court-map filter for minimap & physics speed coordinates
        exp_side = _expected_side_for_slot(slot, match_format)
        mx_s, my_s = _filter_court_map_track(
            kf=kf,
            mx_kf=mx,
            my_kf=my,
            foot_y_kf=fy,
            head_y_kf=hy,
            mask_h_kf=mh,
            total_frames=total_frames,
            fps=fps,
            expected_side=exp_side,
            f_px=f_px_val,
            z_far_m=z_far_val,
        )

        obs_arr = np.array(slot_frames, dtype=np.int64)
        insert_pos = np.searchsorted(obs_arr, np.arange(total_frames, dtype=np.int64))
        obs_count = 0
        fps_safe = max(1.0, float(fps))
        for f in range(total_frames):
            dist = total_frames
            pos = int(insert_pos[f])
            if pos < len(obs_arr):
                dist = min(dist, abs(int(obs_arr[pos]) - f))
            if pos > 0:
                dist = min(dist, abs(f - int(obs_arr[pos - 1])))
            is_obs = dist <= obs_window
            if is_obs:
                obs_count += 1
            dist_sec = float(dist) / fps_safe
            if dist_sec <= 0.35:
                alpha_val = 1.0
            else:
                alpha_val = max(0.45, 1.0 - ((dist_sec - 0.35) / 0.25) * 0.55)
            x1_v = float(bx1_s[f])
            y1_v = float(by1_s[f])
            x2_v = max(x1_v + 4.0, float(bx2_s[f]))
            y2_v = max(y1_v + 8.0, float(by2_s[f]))
            frame_players[f][slot] = {
                "foot_px": (float(fx_s[f]), float(fy_s[f])),
                "head_px": (float(hx_s[f]), float(hy_s[f])),
                "court_m": (float(mx_s[f]), float(my_s[f])),
                "bbox": (x1_v, y1_v, x2_v, y2_v),
                "observed": bool(is_obs),
                "obs_alpha": round(float(alpha_val), 3),
            }
        observed_pct[slot] = round(100.0 * obs_count / max(1, total_frames), 1)

    # Dense per-frame near-occludes-far visibility pass: when a far player's foot or bbox
    # center lies behind a near player's bbox, mark occluded (observed=False, obs_alpha=0.0)
    # so HUD rings hide cleanly on video while keeping smooth court_m dots on the minimap.
    _mark_occluded_far_players(frame_players, match_format)

    return frame_players, players_tracked, observed_pct


def _mark_occluded_far_players(
    frame_players: List[Dict[str, Dict]],
    match_format: str,
) -> int:
    """Mark far-court players whose 2D foot/bbox-center lies inside any near-court bbox as occluded."""
    occluded_count = 0
    for fdata in frame_players:
        if not isinstance(fdata, dict) or not fdata:
            continue
        near_boxes: List[Tuple[float, float, float, float]] = []
        far_slots: List[str] = []
        for lbl, d in fdata.items():
            if not isinstance(d, dict):
                continue
            side = _expected_side_for_slot(lbl, match_format)
            bb = d.get("bbox")
            if side == "near" and isinstance(bb, (list, tuple)) and len(bb) == 4:
                near_boxes.append((float(bb[0]), float(bb[1]), float(bb[2]), float(bb[3])))
            elif side == "far":
                far_slots.append(lbl)
        if not near_boxes or not far_slots:
            continue
        for fs in far_slots:
            fd = fdata[fs]
            foot = fd.get("foot_px")
            bb = fd.get("bbox")
            center = None
            if isinstance(bb, (list, tuple)) and len(bb) == 4:
                center = (0.5 * (float(bb[0]) + float(bb[2])), 0.5 * (float(bb[1]) + float(bb[3])))
            is_occ = False
            for nb in near_boxes:
                if (foot is not None and _point_in_shrunk_box((foot[0], foot[1]), nb, 0.0)) or (
                    center is not None and _point_in_shrunk_box(center, nb, 0.0)
                ):
                    is_occ = True
                    break
            if is_occ:
                fd["observed"] = False
                fd["occluded"] = True
                fd["obs_alpha"] = 0.0
                occluded_count += 1
    return occluded_count


def reproject_tracks_with_homographies(
    frame_players: List[Dict[str, Dict]],
    H_list: List[np.ndarray],
    H_inv_ref: np.ndarray,
    fps: float,
    match_format: str = "doubles",
    orig_w: int = 1080,
) -> List[Dict[str, Dict]]:
    """
    Re-project each tracked player's pixel foot positions through per-frame stabilized
    homographies H_list[f] and re-run the kinematic court-map filter.
    """
    total_frames = len(frame_players)
    if total_frames == 0 or not H_list:
        return frame_players

    f_px, z_far_m = _calibrate_pinhole(H_inv_ref, orig_w)
    slots = sorted({lbl for pdata in frame_players for lbl in pdata.keys()})

    for slot in slots:
        slot_frames = [f for f in range(total_frames) if slot in frame_players[f]]
        if not slot_frames:
            continue
        kf = np.array(slot_frames, dtype=np.float64)
        mx_arr = np.empty(len(slot_frames), dtype=np.float64)
        my_arr = np.empty(len(slot_frames), dtype=np.float64)
        fy_arr = np.empty(len(slot_frames), dtype=np.float64)
        hy_arr = np.empty(len(slot_frames), dtype=np.float64)
        mh_arr = np.empty(len(slot_frames), dtype=np.float64)

        for i, f in enumerate(slot_frames):
            d = frame_players[f][slot]
            fx, fy = float(d["foot_px"][0]), float(d["foot_px"][1])
            hx, hy = float(d["head_px"][0]), float(d["head_px"][1])
            H_f = H_list[min(f, len(H_list) - 1)]
            pt = _project_to_court_safe(H_f, fx, fy)
            if pt is None:
                pt = (float(d["court_m"][0]), float(d["court_m"][1]))
            mx_arr[i] = max(-1.0, min(7.1, float(pt[0])))
            my_arr[i] = max(-0.5, min(14.5, float(pt[1])))
            fy_arr[i] = fy
            hy_arr[i] = hy
            if "bbox" in d and len(d["bbox"]) == 4:
                mh_arr[i] = max(10.0, float(d["bbox"][3]) - float(d["bbox"][1]))
            else:
                mh_arr[i] = max(10.0, fy - hy)

        exp_side = _expected_side_for_slot(slot, match_format)
        mx_s, my_s = _filter_court_map_track(
            kf=kf,
            mx_kf=mx_arr,
            my_kf=my_arr,
            foot_y_kf=fy_arr,
            head_y_kf=hy_arr,
            mask_h_kf=mh_arr,
            total_frames=total_frames,
            fps=fps,
            expected_side=exp_side,
            f_px=f_px,
            z_far_m=z_far_m,
        )
        for f in slot_frames:
            frame_players[f][slot]["court_m"] = (float(mx_s[f]), float(my_s[f]))

    return frame_players


def _derive_player_bbox_from_obs(d: Dict, orig_w: int, orig_h: int) -> Tuple[float, float, float, float]:
    bb = d.get("bbox")
    if isinstance(bb, (list, tuple)) and len(bb) == 4:
        return (
            max(0.0, min(float(orig_w - 2), float(bb[0]))),
            max(0.0, min(float(orig_h - 2), float(bb[1]))),
            max(2.0, min(float(orig_w - 1), float(bb[2]))),
            max(2.0, min(float(orig_h - 1), float(bb[3]))),
        )
    fx, fy = float(d["foot_px"][0]), float(d["foot_px"][1])
    hy = float(d.get("head_px", (fx, fy - 120.0))[1])
    mh = max(32.0, fy - hy)
    hw = 0.22 * mh
    return (
        max(0.0, fx - hw),
        max(0.0, hy),
        min(float(orig_w - 1), fx + hw),
        min(float(orig_h - 1), fy),
    )


def _select_pose_sample_frames(
    video_path: Path,
    frame_players: List[Dict[str, Dict]],
    fps: float,
    total_frames: int,
    audio_peaks: Optional[List[Dict]],
    device: str,
) -> Tuple[List[int], float, Dict[str, Dict[int, float]]]:
    """
    Pick frames for pose inference.
    - CUDA (<= 60s): uniform 15 Hz.
    - CPU (or > 60s): cheap sequential 10 Hz upper-body ROI diff burst scan,
      unioned with +-0.45s windows around all raw audio peaks.
    """
    fps_safe = max(1.0, float(fps))
    duration_sec = float(total_frames) / fps_safe
    motion_energy: Dict[str, Dict[int, float]] = {}

    if total_frames <= 0:
        return [], 10.0, motion_energy

    if device == "cuda" and duration_sec <= 60.0:
        target_hz = 12.0
        step = max(1, int(round(fps_safe / target_hz)))
        return list(range(0, total_frames, step)), fps_safe / float(step), motion_energy

    target_hz = 15.0 if device == "cuda" else 10.0
    step = max(1, int(round(fps_safe / target_hz)))
    eff_hz = fps_safe / float(step)
    scan_frames = list(range(0, total_frames, step))

    # Sequential cheap upper-body frame-diff scan to discover quiet visual swings/lunges
    cap = cv2.VideoCapture(str(video_path))
    prev_patches: Dict[str, np.ndarray] = {}
    raw_motion: Dict[str, List[Tuple[int, float]]] = {}
    if cap.isOpened():
        orig_w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH) or 0)
        orig_h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT) or 0)
        f_idx = 0
        try:
            while f_idx < total_frames:
                ok, frame = cap.read()
                if not ok or frame is None:
                    break
                if f_idx % step == 0:
                    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
                    pdata = frame_players[f_idx] if f_idx < len(frame_players) else {}
                    for slot, d in pdata.items():
                        x1, y1, x2, y2 = _derive_player_bbox_from_obs(d, orig_w, orig_h)
                        bh = max(8.0, y2 - y1)
                        # Upper 72% captures racket arm, torso, and lunge
                        ix0 = max(0, min(orig_w - 1, int(round(x1))))
                        ix1 = max(ix0 + 1, min(orig_w, int(round(x2))))
                        iy0 = max(0, min(orig_h - 1, int(round(y1))))
                        iy1 = max(iy0 + 1, min(orig_h, int(round(y1 + 0.72 * bh))))
                        crop = gray[iy0:iy1, ix0:ix1]
                        if crop.size == 0:
                            continue
                        patch = cv2.resize(crop, (32, 32), interpolation=cv2.INTER_AREA).astype(np.float32)
                        prev = prev_patches.get(slot)
                        if prev is not None:
                            diff = float(np.mean(np.abs(patch - prev)))
                        else:
                            diff = 0.0
                        prev_patches[slot] = patch
                        raw_motion.setdefault(slot, []).append((f_idx, diff))
                f_idx += 1
        finally:
            cap.release()

    burst_times: List[float] = []
    for slot, seq in raw_motion.items():
        if not seq:
            continue
        vals = np.array([v for _, v in seq], dtype=np.float64)
        med = float(np.median(vals))
        scale_den = max(6.0, med)
        slot_map: Dict[int, float] = {}
        for f_i, v in seq:
            slot_map[f_i] = v / scale_den
        motion_energy[slot] = slot_map

        thresh = max(1.8 * med, 6.0)
        last_burst_k = -10
        for k in range(1, len(seq) - 1):
            v = vals[k]
            if v >= thresh and v >= vals[k - 1] and v >= vals[k + 1] and (k - last_burst_k) >= 3:
                burst_times.append(float(seq[k][0]) / fps_safe)
                last_burst_k = k

    center_times: List[float] = [float(p["t_sec"]) for p in (audio_peaks or []) if "t_sec" in p]
    center_times.extend(burst_times)

    if not center_times:
        # Uniform fallback if no audio peaks and no strong diff bursts were found
        if len(scan_frames) > 220:
            idx_pick = np.linspace(0, len(scan_frames) - 1, 220, dtype=int)
            return [scan_frames[int(i)] for i in idx_pick], eff_hz, motion_energy
        return scan_frames, eff_hz, motion_energy

    selected_set: set[int] = set()
    half_win_f = int(round(0.45 * fps_safe))
    for t_c in center_times:
        f_c = int(round(t_c * fps_safe))
        f_lo = max(0, ((f_c - half_win_f) // step) * step)
        f_hi = min(total_frames - 1, f_c + half_win_f)
        for f_s in range(f_lo, f_hi + 1, step):
            selected_set.add(f_s)

    selected = sorted(selected_set)
    # Keep CPU wall-time bounded while preserving frames nearest audio peaks & bursts
    max_frames = 450 if device == "cpu" else 900
    if len(selected) > max_frames:
        scored = [
            (min(abs(float(f) / fps_safe - t_c) for t_c in center_times), f)
            for f in selected
        ]
        scored.sort(key=lambda item: item[0])
        selected = sorted(f for _, f in scored[:max_frames])

    return selected, eff_hz, motion_energy


def _extract_kp_pt(
    kp_tuple, idx: int, min_conf: float = 0.25
) -> Optional[Tuple[float, float]]:
    if kp_tuple is None:
        return None
    xy, cf = kp_tuple
    if idx >= len(xy) or float(cf[idx]) < min_conf:
        return None
    x, y = float(xy[idx, 0]), float(xy[idx, 1])
    if not (math.isfinite(x) and math.isfinite(y)):
        return None
    return (x, y)


def _sanitize_wrist_sequence(
    seq: List[Dict],
) -> Tuple[List[Optional[Tuple[float, float]]], List[Optional[Tuple[float, float]]]]:
    """
    Sanitize per-player wrist keypoints across a temporal sequence:
      1. Scale-aware confidence threshold (0.28 on small far-court boxes < 140px, else 0.25).
      2. Anatomical reach filter (> 0.72 * h_box from same-side shoulder).
      3. Small-box (< 140px) Left/Right wrist swap consistency pass.
      4. Small-box (< 140px) 2-pass 3-point confidence-aware / teleport-gated spike despiker.
    """
    n = len(seq)
    lw_seq: List[Optional[Tuple[float, float]]] = [None] * n
    rw_seq: List[Optional[Tuple[float, float]]] = [None] * n
    lw_cf: List[float] = [0.0] * n
    rw_cf: List[float] = [0.0] * n

    for i, item in enumerate(seq):
        h_box = max(24.0, float(item.get("h_box", 120.0)))
        kp = item.get("kp")
        wrist_conf = 0.28 if h_box < 140.0 else 0.25
        lw = _extract_kp_pt(kp, 9, wrist_conf)
        rw = _extract_kp_pt(kp, 10, wrist_conf)
        ls = _extract_kp_pt(kp, 5, 0.22)
        rs = _extract_kp_pt(kp, 6, 0.22)

        if lw is not None and ls is not None:
            if math.hypot(lw[0] - ls[0], lw[1] - ls[1]) > 0.72 * h_box:
                lw = None
        if rw is not None and rs is not None:
            if math.hypot(rw[0] - rs[0], rw[1] - rs[1]) > 0.72 * h_box:
                rw = None

        lw_seq[i] = lw
        rw_seq[i] = rw
        if lw is not None and kp is not None and len(kp[1]) > 9:
            lw_cf[i] = float(kp[1][9])
        if rw is not None and kp is not None and len(kp[1]) > 10:
            rw_cf[i] = float(kp[1][10])

    # L/R swap consistency pass
    for i in range(1, n):
        dt = float(seq[i]["t_sec"]) - float(seq[i - 1]["t_sec"])
        if dt <= 0.0 or dt > 0.28:
            continue
        p_lw, p_rw = lw_seq[i - 1], rw_seq[i - 1]
        c_lw, c_rw = lw_seq[i], rw_seq[i]
        if p_lw is None or p_rw is None or c_lw is None or c_rw is None:
            continue
        h_box = max(24.0, float(seq[i].get("h_box", 120.0)))
        if h_box >= 140.0:
            continue
        d_keep = math.hypot(c_lw[0] - p_lw[0], c_lw[1] - p_lw[1]) + math.hypot(
            c_rw[0] - p_rw[0], c_rw[1] - p_rw[1]
        )
        d_swap = math.hypot(c_lw[0] - p_rw[0], c_lw[1] - p_rw[1]) + math.hypot(
            c_rw[0] - p_lw[0], c_rw[1] - p_lw[1]
        )
        if d_swap < 0.72 * d_keep and d_keep > 0.25 * h_box:
            lw_seq[i], rw_seq[i] = c_rw, c_lw
            lw_cf[i], rw_cf[i] = rw_cf[i], lw_cf[i]

    # 3-point single-frame spike despiker (2 passes per wrist channel)
    for w_seq, w_cf in ((lw_seq, lw_cf), (rw_seq, rw_cf)):
        for _ in range(2):
            replacements: List[Tuple[int, Tuple[float, float]]] = []
            for i in range(1, n - 1):
                wp, wc, wn = w_seq[i - 1], w_seq[i], w_seq[i + 1]
                if wp is None or wc is None or wn is None:
                    continue
                dt_l = float(seq[i]["t_sec"]) - float(seq[i - 1]["t_sec"])
                dt_r = float(seq[i + 1]["t_sec"]) - float(seq[i]["t_sec"])
                if not (1e-3 < dt_l <= 0.28 and 1e-3 < dt_r <= 0.28):
                    continue
                h_box = max(24.0, float(seq[i].get("h_box", 120.0)))
                if h_box >= 140.0:
                    continue
                sp_l = math.hypot(wc[0] - wp[0], wc[1] - wp[1]) / (h_box * dt_l)
                sp_r = math.hypot(wn[0] - wc[0], wn[1] - wc[1]) / (h_box * dt_r)
                sp_lr = math.hypot(wn[0] - wp[0], wn[1] - wp[1]) / (h_box * (dt_l + dt_r))
                c_conf = w_cf[i]
                is_low_conf_spike = (
                    (c_conf < 0.55)
                    and (sp_l >= 1.80)
                    and (sp_r >= 1.80)
                    and (sp_lr <= 0.35 * min(sp_l, sp_r))
                )
                is_teleport_spike = (
                    (sp_l >= 5.50)
                    and (sp_r >= 5.50)
                    and (sp_lr <= 0.25 * min(sp_l, sp_r))
                )
                if is_low_conf_spike or is_teleport_spike:
                    frac = dt_l / (dt_l + dt_r)
                    interp_pt = (
                        wp[0] + frac * (wn[0] - wp[0]),
                        wp[1] + frac * (wn[1] - wp[1]),
                    )
                    replacements.append((i, interp_pt))
            for idx_r, pt_r in replacements:
                w_seq[idx_r] = pt_r

    return lw_seq, rw_seq


def extract_player_swing_kinematics(
    video_path: Path,
    frame_players: List[Dict[str, Dict]],
    fps: float,
    total_frames: int,
    audio_peaks: Optional[List[Dict]] = None,
    device: Optional[str] = None,
    pose_model_path: Optional[str] = None,
) -> Dict:
    """
    Run Ultralytics pose (yolo11m-pose.pt on CUDA / yolo11n-pose.pt on CPU) on padded
    P1-P4 bounding boxes to measure scale-normalized wrist/arm swing acceleration,
    arm extension deltas, lunge impulses, contact posture, and active wrist pixels.
    """
    fps_safe = max(1.0, float(fps))
    empty_res: Dict = {"fps": fps_safe, "sampled_hz": 0.0, "players": {}}
    if not frame_players or total_frames <= 0:
        return empty_res

    dev = device or ("cuda" if torch.cuda.is_available() else "cpu")
    model_name = pose_model_path or ("yolo11m-pose.pt" if dev == "cuda" else "yolo11n-pose.pt")
    resolved_weights = _resolve_weights_path(model_name)

    try:
        pose_model = YOLO(resolved_weights)
    except Exception as exc:
        print(f"[FeatherIQ] Warning: could not load pose model {resolved_weights} ({exc}); skipping pose kinematics.")
        return empty_res

    sample_frames, eff_hz, motion_energy = _select_pose_sample_frames(
        video_path=video_path,
        frame_players=frame_players,
        fps=fps_safe,
        total_frames=total_frames,
        audio_peaks=audio_peaks,
        device=dev,
    )
    if not sample_frames:
        return empty_res

    print(
        f"[FeatherIQ] Pose swing kinematics: model={Path(resolved_weights).name}, "
        f"device={dev}, frames={len(sample_frames)} @ ~{eff_hz:.1f} Hz",
        flush=True,
    )

    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        return empty_res

    orig_w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH) or 0)
    orig_h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT) or 0)
    sample_set = set(sample_frames)
    batch_size = 32 if dev == "cuda" else 16

    crop_imgs: List[np.ndarray] = []
    crop_meta: List[Tuple[int, str, int, int, float]] = []
    raw_kps: Dict[str, List[Dict]] = {}

    def _flush_batch() -> None:
        if not crop_imgs:
            return
        try:
            results = pose_model.predict(
                crop_imgs,
                imgsz=256,
                conf=0.20,
                verbose=False,
                device=dev,
            )
        except Exception as exc:
            print(f"[FeatherIQ] Warning: pose batch failed ({exc}); skipping batch.")
            crop_imgs.clear()
            crop_meta.clear()
            return

        for res, (f_i, slot, ox, oy, h_box) in zip(results, crop_meta):
            kp_data = None
            if res.keypoints is not None and res.keypoints.xy is not None and len(res.keypoints.xy) > 0:
                xy_all = res.keypoints.xy.cpu().numpy()
                if res.keypoints.conf is not None:
                    cf_all = res.keypoints.conf.cpu().numpy()
                else:
                    cf_all = np.ones(xy_all.shape[:2], dtype=np.float32)

                ch_c, cw_c = res.orig_shape if hasattr(res, "orig_shape") else (256, 256)
                cx_ref, cy_ref = 0.5 * float(cw_c), 0.5 * float(ch_c)
                best_p = -1
                best_d = float("inf")
                for p_i in range(len(xy_all)):
                    valid = cf_all[p_i] >= 0.20
                    if int(np.count_nonzero(valid)) < 3:
                        continue
                    pts = xy_all[p_i][valid]
                    kp_span_y = float(pts[:, 1].max() - pts[:, 1].min())
                    d_c = math.hypot(float(pts[:, 0].mean()) - cx_ref, float(pts[:, 1].mean()) - cy_ref)
                    if kp_span_y > 1.55 * float(h_box) or d_c > 0.55 * max(float(cw_c), float(ch_c)):
                        continue
                    if d_c < best_d:
                        best_d = d_c
                        best_p = p_i
                if best_p >= 0:
                    pts_xy = xy_all[best_p].copy()
                    pts_xy[:, 0] += float(ox)
                    pts_xy[:, 1] += float(oy)
                    kp_data = (pts_xy, cf_all[best_p].copy())

            m_en = float(motion_energy.get(slot, {}).get(f_i, 0.0))
            raw_kps.setdefault(slot, []).append(
                {
                    "frame": int(f_i),
                    "t_sec": float(f_i) / fps_safe,
                    "h_box": float(h_box),
                    "kp": kp_data,
                    "motion_norm": m_en,
                }
            )
        crop_imgs.clear()
        crop_meta.clear()

    max_sample_f = sample_frames[-1]
    try:
        f_idx = 0
        while f_idx <= max_sample_f:
            ok, frame = cap.read()
            if not ok or frame is None:
                break
            if f_idx in sample_set:
                pdata = frame_players[f_idx] if f_idx < len(frame_players) else {}
                for slot in sorted(pdata.keys()):
                    d_slot = pdata[slot]
                    if bool(d_slot.get("occluded", False)) or float(d_slot.get("obs_alpha", 1.0)) <= 0.10:
                        continue
                    x1, y1, x2, y2 = _derive_player_bbox_from_obs(d_slot, orig_w, orig_h)
                    bw = max(12.0, x2 - x1)
                    bh = max(24.0, y2 - y1)
                    cx0 = max(0, int(round(x1 - 0.35 * bw)))
                    cx1 = min(orig_w, int(round(x2 + 0.35 * bw)))
                    cy0 = max(0, int(round(y1 - 0.25 * bh)))
                    cy1 = min(orig_h, int(round(y2 + 0.15 * bh)))
                    if (cx1 - cx0) < 12 or (cy1 - cy0) < 16:
                        continue
                    crop = frame[cy0:cy1, cx0:cx1]
                    crop_imgs.append(crop.copy())
                    crop_meta.append((f_idx, slot, cx0, cy0, bh))
                    if len(crop_imgs) >= batch_size:
                        _flush_batch()
            f_idx += 1
        _flush_batch()
    finally:
        cap.release()

    def _kp_pt(kp_tuple, idx: int, min_conf: float = 0.25) -> Optional[Tuple[float, float]]:
        if kp_tuple is None:
            return None
        xy, cf = kp_tuple
        if idx >= len(xy) or float(cf[idx]) < min_conf:
            return None
        x, y = float(xy[idx, 0]), float(xy[idx, 1])
        if not (math.isfinite(x) and math.isfinite(y)):
            return None
        return (x, y)

    players_out: Dict[str, List[Dict]] = {}
    for slot, seq in raw_kps.items():
        seq.sort(key=lambda item: item["frame"])
        n = len(seq)
        lw_seq, rw_seq = _sanitize_wrist_sequence(seq)
        out_list: List[Dict] = []
        prev_wrist_speed = 0.0
        prev_arm_ext: Optional[float] = None
        prev_hip_center: Optional[Tuple[float, float]] = None
        prev_sh_center: Optional[Tuple[float, float]] = None
        prev_wrists: Tuple[Optional[Tuple[float, float]], Optional[Tuple[float, float]]] = (None, None)
        prev_t: Optional[float] = None

        for i in range(n):
            item = seq[i]
            t_cur = float(item["t_sec"])
            h_box = max(24.0, float(item["h_box"]))
            kp = item["kp"]
            m_norm = float(item["motion_norm"])

            lw = lw_seq[i]
            rw = rw_seq[i]
            ls = _kp_pt(kp, 5, 0.22)
            rs = _kp_pt(kp, 6, 0.22)
            lh = _kp_pt(kp, 11, 0.22)
            rh = _kp_pt(kp, 12, 0.22)
            nose = _kp_pt(kp, 0, 0.22)

            # Max shoulder-to-wrist reach normalized by bbox height
            exts: List[float] = []
            if ls is not None and lw is not None:
                exts.append(math.hypot(lw[0] - ls[0], lw[1] - ls[1]) / h_box)
            if rs is not None and rw is not None:
                exts.append(math.hypot(rw[0] - rs[0], rw[1] - rs[1]) / h_box)
            cur_arm_ext = max(exts) if exts else None

            hip_pts = [p for p in (lh, rh) if p is not None]
            cur_hip = (
                (sum(p[0] for p in hip_pts) / len(hip_pts), sum(p[1] for p in hip_pts) / len(hip_pts))
                if hip_pts
                else None
            )
            sh_pts = [p for p in (ls, rs) if p is not None]
            cur_sh = (
                (sum(p[0] for p in sh_pts) / len(sh_pts), sum(p[1] for p in sh_pts) / len(sh_pts))
                if sh_pts
                else None
            )

            wrist_speed = 0.0
            wrist_accel = 0.0
            arm_ext_delta = 0.0
            lunge_impulse = 0.0
            active_wrist: Optional[Tuple[float, float]] = None

            if prev_t is not None and 1e-3 < (t_cur - prev_t) <= 0.28:
                dt = t_cur - prev_t
                w_speeds: List[Tuple[float, Tuple[float, float]]] = []
                if lw is not None and prev_wrists[0] is not None:
                    sp_l = math.hypot(lw[0] - prev_wrists[0][0], lw[1] - prev_wrists[0][1]) / (h_box * dt)
                    w_speeds.append((min(20.0, sp_l), lw))
                if rw is not None and prev_wrists[1] is not None:
                    sp_r = math.hypot(rw[0] - prev_wrists[1][0], rw[1] - prev_wrists[1][1]) / (h_box * dt)
                    w_speeds.append((min(20.0, sp_r), rw))
                if w_speeds:
                    w_speeds.sort(key=lambda x: x[0], reverse=True)
                    wrist_speed, active_wrist = w_speeds[0]
                    wrist_accel = min(60.0, abs(wrist_speed - prev_wrist_speed) / dt)
                if cur_arm_ext is not None and prev_arm_ext is not None:
                    arm_ext_delta = min(10.0, abs(cur_arm_ext - prev_arm_ext) / dt)

                l_vals: List[float] = []
                if cur_hip is not None and prev_hip_center is not None:
                    d_hip = math.hypot(cur_hip[0] - prev_hip_center[0], cur_hip[1] - prev_hip_center[1]) / (h_box * dt)
                    drop_hip = max(0.0, cur_hip[1] - prev_hip_center[1]) / (h_box * dt)
                    l_vals.append(min(10.0, d_hip + 0.6 * drop_hip))
                if cur_sh is not None and prev_sh_center is not None:
                    d_sh = math.hypot(cur_sh[0] - prev_sh_center[0], cur_sh[1] - prev_sh_center[1]) / (h_box * dt)
                    l_vals.append(min(10.0, d_sh))
                if l_vals:
                    lunge_impulse = max(l_vals)
            else:
                if rw is not None:
                    active_wrist = rw
                elif lw is not None:
                    active_wrist = lw

            if active_wrist is None:
                active_wrist = rw if rw is not None else lw

            # Composite normalized swing score (with small ROI-motion fallback if wrists are occluded)
            wrist_visible = (lw is not None) or (rw is not None)
            swing_score = (
                0.40 * (wrist_accel / 12.0)
                + 0.30 * (wrist_speed / 2.2)
                + 0.15 * (arm_ext_delta / 1.4)
                + 0.15 * (lunge_impulse / 1.5)
            )
            if not wrist_visible:
                swing_score += 0.15 * min(4.0, m_norm)
            else:
                swing_score += 0.05 * min(3.0, m_norm)

            # Classify contact posture from active wrist vs shoulders/hips
            pose_posture = "mid"
            if active_wrist is not None:
                wy = active_wrist[1]
                sh_y_vals = [p[1] for p in (ls, rs) if p is not None]
                hip_y_vals = [p[1] for p in (lh, rh) if p is not None]
                if (sh_y_vals and wy < min(sh_y_vals) - 0.05 * h_box) or (nose is not None and wy < nose[1]):
                    pose_posture = "overhead"
                elif hip_y_vals and wy > max(hip_y_vals) - 0.05 * h_box:
                    pose_posture = "underhand"

            out_list.append(
                {
                    "frame": int(item["frame"]),
                    "t_sec": round(t_cur, 4),
                    "swing_score": round(float(swing_score), 3),
                    "wrist_speed": round(float(wrist_speed), 3),
                    "wrist_accel": round(float(wrist_accel), 3),
                    "lunge_impulse": round(float(lunge_impulse), 3),
                    "pose_posture": pose_posture,
                    "wrist_px": (round(active_wrist[0], 1), round(active_wrist[1], 1)) if active_wrist is not None else None,
                }
            )

            prev_wrist_speed = wrist_speed
            prev_arm_ext = cur_arm_ext
            prev_hip_center = cur_hip
            prev_sh_center = cur_sh
            prev_wrists = (lw, rw)
            prev_t = t_cur

        players_out[slot] = out_list

    return {
        "fps": fps_safe,
        "sampled_hz": round(eff_hz, 2),
        "players": players_out,
    }


def query_swing_activity(
    swing_kinematics: Optional[Dict],
    t_sec: float,
    half_win_before: float = 0.18,
    half_win_after: float = 0.14,
) -> Dict[str, Dict]:
    """Return peak swing activity per player inside [t_sec - half_win_before, t_sec + half_win_after]."""
    out: Dict[str, Dict] = {}
    if not isinstance(swing_kinematics, dict):
        return out
    players_map = swing_kinematics.get("players")
    if not isinstance(players_map, dict):
        return out
    t_lo = float(t_sec) - float(half_win_before)
    t_hi = float(t_sec) + float(half_win_after)

    for slot, samples in players_map.items():
        if not samples:
            continue
        best: Optional[Dict] = None
        for s in samples:
            ts = float(s.get("t_sec", -99.0))
            if t_lo <= ts <= t_hi:
                if best is None or float(s.get("swing_score", 0.0)) > float(best.get("swing_score", 0.0)):
                    best = s
        if best is not None:
            out[slot] = {
                "swing_score": float(best.get("swing_score", 0.0)),
                "wrist_speed": float(best.get("wrist_speed", 0.0)),
                "lunge_impulse": float(best.get("lunge_impulse", 0.0)),
                "pose_posture": str(best.get("pose_posture", "mid")),
                "wrist_px": best.get("wrist_px"),
                "t_peak": float(best.get("t_sec", t_sec)),
            }
        else:
            out[slot] = {
                "swing_score": 0.0,
                "wrist_speed": 0.0,
                "lunge_impulse": 0.0,
                "pose_posture": "mid",
                "wrist_px": None,
                "t_peak": float(t_sec),
            }
    return out


def _run_bidirectional_sam2(
    cap: cv2.VideoCapture,
    anchor_idx: int,
    total_frames: int,
    stride: int,
    fps: float,
    orig_w: int,
    orig_h: int,
    slots: List[str],
    prompt_bboxes: List[List[float]],
    H: np.ndarray,
    match_format: str,
    model_name: str,
    imgsz: int,
    device: str,
    tmpdir: Path,
    f_px: float,
    z_far_m: float,
    ref_labs: Optional[Dict[str, Optional[Tuple[float, float, float]]]] = None,
    min_frame: int = 0,
    max_frame: Optional[int] = None,
    progress_callback: Optional[Callable[[int, str], None]] = None,
    prog_start: int = 14,
    prog_span: int = 32,
    tag: str = "",
) -> Dict[int, Dict[str, Dict]]:
    """Run forward + optional reverse SAM 2.1 propagation anchored at anchor_idx inside [min_frame, max_frame]."""
    lo_f = max(0, min(anchor_idx, int(min_frame)))
    raw_hi = (total_frames - 1) if max_frame is None else int(max_frame)
    hi_f = min(max(0, total_frames - 1), max(anchor_idx, raw_hi))

    fwd_indices = list(range(anchor_idx, hi_f + 1, stride))
    if fwd_indices and fwd_indices[-1] != hi_f and hi_f >= anchor_idx:
        fwd_indices.append(hi_f)
    bwd_indices = list(range(anchor_idx, lo_f - 1, -stride)) if anchor_idx > lo_f else []
    if bwd_indices and bwd_indices[-1] != lo_f:
        bwd_indices.append(lo_f)

    total_work = max(1, len(fwd_indices) + len(bwd_indices))
    observations: Dict[int, Dict[str, Dict]] = {}

    fwd_clip = tmpdir / f"fwd{tag}.mp4"
    fwd_written, _, fwd_cw, fwd_ch = _write_sampled_clip(
        cap, fwd_indices, fwd_clip, fps=max(1.0, fps / stride), orig_w=orig_w, orig_h=orig_h
    )
    fwd_indices = fwd_indices[:fwd_written]

    def _fwd_prog(done: int, _tot: int) -> None:
        if progress_callback is not None:
            frac = float(done) / float(total_work)
            pct = prog_start + int(round(prog_span * min(1.0, frac)))
            progress_callback(pct, "Tracking players with SAM 2.1")

    if fwd_indices:
        fwd_obs = _run_sam2_clip(
            clip_path=fwd_clip,
            frame_indices=fwd_indices,
            slots=slots,
            prompt_bboxes=prompt_bboxes,
            orig_w=orig_w,
            orig_h=orig_h,
            H=H,
            match_format=match_format,
            sam_model=model_name,
            sam_imgsz=imgsz,
            device=device,
            f_px=f_px,
            z_far_m=z_far_m,
            ref_labs=ref_labs,
            on_frame_done=_fwd_prog,
            clip_w=fwd_cw,
            clip_h=fwd_ch,
        )
        observations.update(fwd_obs)

    if len(bwd_indices) > 1:
        bwd_clip = tmpdir / f"bwd{tag}.mp4"
        bwd_written, _, bwd_cw, bwd_ch = _write_sampled_clip(
            cap, bwd_indices, bwd_clip, fps=max(1.0, fps / stride), orig_w=orig_w, orig_h=orig_h
        )
        bwd_indices = bwd_indices[:bwd_written]
        fwd_done = len(fwd_indices)

        def _bwd_prog(done: int, _tot: int) -> None:
            if progress_callback is not None:
                frac = float(fwd_done + done) / float(total_work)
                pct = prog_start + int(round(prog_span * min(1.0, frac)))
                progress_callback(pct, "Tracking players with SAM 2.1 (reverse pass)")

        if len(bwd_indices) > 1:
            bwd_obs = _run_sam2_clip(
                clip_path=bwd_clip,
                frame_indices=bwd_indices,
                slots=slots,
                prompt_bboxes=prompt_bboxes,
                orig_w=orig_w,
                orig_h=orig_h,
                H=H,
                match_format=match_format,
                sam_model=model_name,
                sam_imgsz=imgsz,
                device=device,
                f_px=f_px,
                z_far_m=z_far_m,
                ref_labs=ref_labs,
                on_frame_done=_bwd_prog,
                clip_w=bwd_cw,
                clip_h=bwd_ch,
            )
            for k, v in bwd_obs.items():
                if k not in observations:
                    observations[k] = v
                else:
                    for sl, d in v.items():
                        if sl not in observations[k]:
                            observations[k][sl] = d

    return observations


def _audit_and_prune_sam_drift_with_yolo(
    cap: Optional[cv2.VideoCapture],
    observations: Dict[int, Dict[str, Dict]],
    H: np.ndarray,
    H_inv: np.ndarray,
    fps: float,
    match_format: str,
    f_px: float,
    z_far_m: float,
    ref_labs: Dict[str, Optional[Tuple[float, float, float]]],
    device: str = "cpu",
    yolo_model: Optional[YOLO] = None,
    precomputed_dets: Optional[Dict[int, List[Dict]]] = None,
) -> int:
    """
    Closed-loop ~2 Hz YOLO drift audit for doubles same-side slots.
    Detects when two same-side slots (e.g. P1+P2) have collapsed onto one person
    while a second unclaimed on-court YOLO player is visible on that court half,
    and prunes the drifted slot's poisoned keyframes so gap recovery re-seeds it cleanly.
    """
    if match_format != "doubles" or not observations:
        return 0
    sorted_frames = sorted(observations.keys())
    if len(sorted_frames) < 4:
        return 0

    if precomputed_dets is not None:
        audit_frames = sorted(f for f in precomputed_dets.keys() if f in observations)
        dets_by_frame = precomputed_dets
    else:
        if cap is None or yolo_model is None:
            return 0
        step_f = max(1, int(round(0.5 * max(1.0, float(fps)))))
        audit_frames = []
        last_picked = -10**9
        for f_i in sorted_frames:
            if (f_i - last_picked) >= step_f:
                audit_frames.append(f_i)
                last_picked = f_i
        if sorted_frames[-1] not in audit_frames:
            audit_frames.append(sorted_frames[-1])
        if len(audit_frames) > 64:
            pick = np.linspace(0, len(audit_frames) - 1, 64, dtype=int)
            audit_frames = [audit_frames[int(i)] for i in pick]

        dets_by_frame = {}
        for f_i in audit_frames:
            cap.set(cv2.CAP_PROP_POS_FRAMES, int(f_i))
            ok, frame = cap.read()
            if not ok or frame is None:
                continue
            dets_by_frame[f_i] = _detect_anchor_person_boxes(
                frame, H, H_inv, f_px, z_far_m, device, yolo_model=yolo_model
            )

    if len(audit_frames) < 2:
        return 0

    flagged: Dict[str, List[int]] = {}
    for f_i in audit_frames:
        f_obs = observations.get(f_i, {})
        dets = dets_by_frame.get(f_i, [])
        if not dets:
            continue

        for side_name, (s_a, s_b) in (("near", ("P1", "P2")), ("far", ("P3", "P4"))):
            if s_a not in f_obs or s_b not in f_obs:
                continue
            side_dets = [
                d
                for d in dets
                if float(d.get("conf", 0.0)) >= 0.30
                and _box_side_ok(d["box"], H, side_name, y_margin_m=0.12, f_px=f_px, z_far_m=z_far_m)
            ]
            if len(side_dets) < 2:
                continue

            oa, ob = f_obs[s_a], f_obs[s_b]
            box_a, box_b = oa["bbox"], ob["bbox"]
            x_ov = _box_horiz_overlap_ratio(box_a, box_b)
            cm_a, cm_b = oa["court_m"], ob["court_m"]
            foot_dist_m = math.hypot(cm_a[0] - cm_b[0], cm_a[1] - cm_b[1])

            best_da = max(range(len(side_dets)), key=lambda idx: _box_iou(box_a, side_dets[idx]["box"]))
            best_db = max(range(len(side_dets)), key=lambda idx: _box_iou(box_b, side_dets[idx]["box"]))
            iou_a = _box_iou(box_a, side_dets[best_da]["box"])
            iou_b = _box_iou(box_b, side_dets[best_db]["box"])

            collapsed = (
                (best_da == best_db and min(iou_a, iou_b) >= 0.22)
                or (x_ov >= 0.45 and foot_dist_m <= 1.05)
            )
            if not collapsed:
                continue

            # Verify there is a genuinely unclaimed on-court person on the same court half
            unclaimed = [
                d
                for idx, d in enumerate(side_dets)
                if idx != best_da
                and idx != best_db
                and _box_iou(d["box"], box_a) < 0.20
                and _box_iou(d["box"], box_b) < 0.20
            ]
            if not unclaimed:
                continue

            # Pick the highest-confidence unclaimed person and identify which slot belongs on it
            free_det = max(unclaimed, key=lambda d: float(d.get("conf", 0.0)))
            free_lab = free_det.get("torso_lab")
            ra, rb = ref_labs.get(s_a), ref_labs.get(s_b)
            la, lb = oa.get("torso_lab"), ob.get("torso_lab")

            score_a_drifted = 0.0
            score_b_drifted = 0.0
            if ra is not None and rb is not None and _lab_distance(ra, rb) >= 14.0:
                if free_lab is not None:
                    score_a_drifted += (_lab_distance(free_lab, rb) - _lab_distance(free_lab, ra)) / 10.0
                    score_b_drifted += (_lab_distance(free_lab, ra) - _lab_distance(free_lab, rb)) / 10.0
                if la is not None:
                    score_a_drifted += (_lab_distance(la, ra) - _lab_distance(la, rb)) / 12.0
                if lb is not None:
                    score_b_drifted += (_lab_distance(lb, rb) - _lab_distance(lb, ra)) / 12.0
            # Tie-break by lower IoU to the shared YOLO detection (partial/trailing ghost mask)
            score_a_drifted += (iou_b - iou_a) * 2.0
            score_b_drifted += (iou_a - iou_b) * 2.0

            drifted_slot = s_a if score_a_drifted >= score_b_drifted else s_b
            flagged.setdefault(drifted_slot, []).append(f_i)

    # Prune contiguous sustained runs (>= 2 consecutive audit frames)
    total_pruned = 0
    audit_index = {f_i: idx for idx, f_i in enumerate(audit_frames)}
    for sl, f_list in flagged.items():
        if len(f_list) < 2:
            continue
        f_list.sort()
        runs: List[Tuple[int, int]] = []
        r_start = f_list[0]
        r_prev = f_list[0]
        r_len = 1
        for f_cur in f_list[1:]:
            if audit_index[f_cur] - audit_index[r_prev] <= 2:
                r_prev = f_cur
                r_len += 1
            else:
                if r_len >= 2:
                    runs.append((r_start, r_prev))
                r_start = f_cur
                r_prev = f_cur
                r_len = 1
        if r_len >= 2:
            runs.append((r_start, r_prev))

        for lo_f, hi_f in runs:
            # Extend to clip end if drift persists on the final audit frame
            eff_hi = sorted_frames[-1] if hi_f == audit_frames[-1] else hi_f
            eff_lo = max(0, lo_f - max(1, int(round(0.25 * max(1.0, float(fps))))))
            pruned_run = 0
            for kf in sorted_frames:
                if eff_lo <= kf <= eff_hi and sl in observations[kf]:
                    observations[kf].pop(sl, None)
                    pruned_run += 1
            if pruned_run > 0:
                total_pruned += pruned_run
                print(
                    f"[FeatherIQ] YOLO drift audit pruned {pruned_run} collapsed keyframe(s) "
                    f"for {sl} [{eff_lo}..{eff_hi}].",
                    flush=True,
                )

    return total_pruned


def _recover_slot_dropout_gaps(
    cap: cv2.VideoCapture,
    slots: List[str],
    observations: Dict[int, Dict[str, Dict]],
    H: np.ndarray,
    H_inv: np.ndarray,
    fps: float,
    total_frames: int,
    orig_w: int,
    orig_h: int,
    stride: int,
    match_format: str,
    model_name: str,
    imgsz: int,
    device: str,
    tmpdir: Path,
    f_px: float,
    z_far_m: float,
    ref_labs: Dict[str, Optional[Tuple[float, float, float]]],
    yolo_model: YOLO,
) -> None:
    """Re-seed SAM 2.1 on up to 2 longest dropout gaps (>= 1.5s) per slot (max 4 total), near side first."""
    min_gap_frames = max(4, int(round(1.50 * fps)))
    step_f = max(1, int(round(0.5 * fps)))
    ordered_slots = sorted(
        slots,
        key=lambda sl: (0 if _expected_side_for_slot(sl, match_format) == "near" else 1, sl),
    )
    total_recoveries = 0
    max_total_recoveries = 4

    for sl in ordered_slots:
        if total_recoveries >= max_total_recoveries:
            break
        slot_frames = sorted(f for f, d in observations.items() if sl in d)
        gaps: List[Tuple[int, int]] = []
        if not slot_frames:
            continue
        if slot_frames[0] >= min_gap_frames:
            gaps.append((0, slot_frames[0] - 1))
        for k in range(len(slot_frames) - 1):
            g_start = slot_frames[k] + 1
            g_end = slot_frames[k + 1] - 1
            if (g_end - g_start + 1) >= min_gap_frames:
                gaps.append((g_start, g_end))
        if (total_frames - 1 - slot_frames[-1]) >= min_gap_frames:
            gaps.append((slot_frames[-1] + 1, total_frames - 1))

        if not gaps:
            continue
        gaps.sort(key=lambda g: g[1] - g[0], reverse=True)
        exp_side = _expected_side_for_slot(sl, match_format)
        r_lab = ref_labs.get(sl)
        partner_slot: Optional[str] = None
        if match_format == "doubles":
            partner_map = {"P1": "P2", "P2": "P1", "P3": "P4", "P4": "P3"}
            partner_slot = partner_map.get(sl)
        partner_lab = ref_labs.get(partner_slot) if partner_slot else None
        distinct_partner = (
            r_lab is not None
            and partner_lab is not None
            and _lab_distance(r_lab, partner_lab) >= 16.0
        )

        for g_idx, (g_start, g_end) in enumerate(gaps[:2]):
            if total_recoveries >= max_total_recoveries:
                break
            scan_lo = g_start + int(round(0.20 * fps))
            scan_hi = g_end - int(round(0.10 * fps))
            if scan_hi < scan_lo:
                scan_lo, scan_hi = g_start, g_end

            best_cand: Optional[Tuple[int, List[float], float]] = None
            for c_idx in range(scan_lo, scan_hi + 1, step_f):
                cap.set(cv2.CAP_PROP_POS_FRAMES, int(c_idx))
                ok, frame = cap.read()
                if not ok or frame is None:
                    continue
                dets = _detect_anchor_person_boxes(frame, H, H_inv, f_px, z_far_m, device, yolo_model=yolo_model)
                near_boxes: List[Tuple[float, float, float, float]] = []
                if observations:
                    closest_f = min(observations.keys(), key=lambda f: abs(f - c_idx))
                    if abs(closest_f - c_idx) <= max(step_f, int(round(0.5 * fps))):
                        for o_sl, d_obs in observations[closest_f].items():
                            if o_sl != sl and "bbox" in d_obs:
                                near_boxes.append(tuple(d_obs["bbox"]))

                for d in dets:
                    if not _box_side_ok(d["box"], H, exp_side, y_margin_m=0.12, f_px=f_px, z_far_m=z_far_m):
                        continue
                    if any(_box_iou(d["box"], nb) >= 0.20 for nb in near_boxes):
                        continue
                    d_lab = d.get("torso_lab")
                    if distinct_partner and d_lab is not None and r_lab is not None and partner_lab is not None:
                        if _lab_distance(d_lab, partner_lab) + 10.0 < _lab_distance(d_lab, r_lab):
                            continue
                    score = float(d["conf"])
                    if r_lab is not None and d_lab is not None:
                        score -= 0.012 * _lab_distance(d_lab, r_lab)
                    if best_cand is None or score > best_cand[2]:
                        best_cand = (int(c_idx), _clamp_box(d["box"], orig_w, orig_h), score)

            if best_cand is None:
                continue

            seed_f, seed_box, seed_score = best_cand
            win_lo = max(0, g_start - int(round(0.5 * fps)))
            win_hi = min(max(0, total_frames - 1), g_end + int(round(0.5 * fps)))
            total_recoveries += 1
            print(
                f"[FeatherIQ] Recovering dropout gap for {sl} [{g_start}..{g_end}] "
                f"from frame {seed_f} ({seed_f / max(1.0, fps):.2f}s, score={seed_score:.2f})",
                flush=True,
            )
            rec_obs = _run_bidirectional_sam2(
                cap=cap,
                anchor_idx=seed_f,
                total_frames=total_frames,
                stride=stride,
                fps=fps,
                orig_w=orig_w,
                orig_h=orig_h,
                slots=[sl],
                prompt_bboxes=[seed_box],
                H=H,
                match_format=match_format,
                model_name=model_name,
                imgsz=imgsz,
                device=device,
                tmpdir=tmpdir,
                f_px=f_px,
                z_far_m=z_far_m,
                ref_labs=ref_labs,
                min_frame=win_lo,
                max_frame=win_hi,
                progress_callback=None,
                tag=f"_gap_{sl}_{g_idx}",
            )
            merged = 0
            for f_i, d_map in rec_obs.items():
                if sl not in d_map:
                    continue
                cur_map = observations.get(f_i, {})
                if sl in cur_map:
                    continue
                cand_obs = d_map[sl]
                if any(_box_iou(cand_obs["bbox"], cur_map[o_sl]["bbox"]) >= 0.30 for o_sl in cur_map if "bbox" in cur_map[o_sl]):
                    continue
                # Enforce near-occludes-far on recovered far-slot keyframes too
                if exp_side == "far":
                    cb = cand_obs["bbox"]
                    c_foot = cand_obs["foot_px"]
                    c_center = (0.5 * (float(cb[0]) + float(cb[2])), 0.5 * (float(cb[1]) + float(cb[3])))
                    occ_near = False
                    for o_sl, o_d in cur_map.items():
                        if _expected_side_for_slot(o_sl, match_format) == "near" and "bbox" in o_d:
                            nb = o_d["bbox"]
                            if _point_in_shrunk_box(c_foot, nb, 0.0) or _point_in_shrunk_box(c_center, nb, 0.0):
                                occ_near = True
                                break
                    if occ_near:
                        continue
                observations.setdefault(f_i, {})[sl] = cand_obs
                merged += 1
            print(f"[FeatherIQ] Gap recovery merged {merged} keyframe(s) for {sl}.", flush=True)


def _correct_sustained_same_side_swaps(
    observations: Dict[int, Dict[str, Dict]],
    ref_labs: Dict[str, Optional[Tuple[float, float, float]]],
    match_format: str,
) -> int:
    """
    Auto-correct sustained doubles same-side ID swaps (P1<->P2 or P3<->P4)
    when anchor shirt CIELAB colors differ clearly (>= 18.0) and a swap holds
    with margin >= 12.0 for >= 3 consecutive separated keyframes.
    """
    if match_format != "doubles" or not observations:
        return 0
    sorted_frames = sorted(observations.keys())
    total_swapped = 0

    for s_a, s_b in (("P1", "P2"), ("P3", "P4")):
        ref_a = ref_labs.get(s_a)
        ref_b = ref_labs.get(s_b)
        if ref_a is None or ref_b is None:
            continue
        if _lab_distance(ref_a, ref_b) < 18.0:
            continue

        checked: List[Tuple[int, float]] = []
        for f_i in sorted_frames:
            d = observations[f_i]
            if s_a not in d or s_b not in d:
                continue
            oa, ob = d[s_a], d[s_b]
            la = oa.get("torso_lab")
            lb = ob.get("torso_lab")
            if la is None or lb is None:
                continue
            if _box_iou(oa["bbox"], ob["bbox"]) >= 0.15:
                continue
            orig_cost = _lab_distance(la, ref_a) + _lab_distance(lb, ref_b)
            swap_cost = _lab_distance(la, ref_b) + _lab_distance(lb, ref_a)
            checked.append((f_i, orig_cost - swap_cost))

        if len(checked) < 3:
            continue

        # Identify contiguous swapped runs
        swapped_ranges: List[Tuple[int, int]] = []
        in_swap = False
        swap_start_f = 0
        pos_streak = 0
        pos_streak_start_f = 0
        neg_streak = 0
        neg_streak_start_f = 0
        prev_f = checked[0][0]

        for f_i, margin in checked:
            if not in_swap:
                if margin >= 12.0:
                    if pos_streak == 0:
                        pos_streak_start_f = f_i
                    pos_streak += 1
                    if pos_streak >= 3:
                        in_swap = True
                        swap_start_f = pos_streak_start_f
                        neg_streak = 0
                else:
                    pos_streak = 0
            else:
                if margin <= -6.0:
                    if neg_streak == 0:
                        neg_streak_start_f = prev_f
                    neg_streak += 1
                    if neg_streak >= 2:
                        swapped_ranges.append((swap_start_f, neg_streak_start_f))
                        in_swap = False
                        pos_streak = 0
                        neg_streak = 0
                else:
                    neg_streak = 0
            prev_f = f_i

        if in_swap:
            swapped_ranges.append((swap_start_f, checked[-1][0]))

        for f_lo, f_hi in swapped_ranges:
            run_count = 0
            for f_i in sorted_frames:
                if f_lo <= f_i <= f_hi:
                    d = observations[f_i]
                    if s_a in d and s_b in d:
                        d[s_a], d[s_b] = d[s_b], d[s_a]
                        run_count += 1
            if run_count > 0:
                total_swapped += run_count
                print(
                    f"[FeatherIQ] Auto-corrected sustained swap {s_a}<->{s_b} "
                    f"across frames [{f_lo}..{f_hi}] ({run_count} keyframes).",
                    flush=True,
                )

    return total_swapped


def track_players_sam2(
    video_path: Path,
    H: np.ndarray,
    H_inv: np.ndarray,
    fps: float,
    total_frames: int,
    orig_w: int,
    orig_h: int,
    match_format: str = "doubles",
    player_anchors: Optional[Dict] = None,
    sam_model: Optional[str] = None,
    sam_imgsz: Optional[int] = None,
    sam_hz: Optional[float] = None,
    progress_callback: Optional[Callable[[int, str], None]] = None,
) -> Tuple[List[Dict[str, Dict]], List[str], Dict[str, float]]:
    """
    Track P1-P2 (singles) or P1-P4 (doubles) across the full video using SAM 2.1.
    Returns (frame_players, players_tracked, observed_pct_by_slot).
    """
    has_cuda = torch.cuda.is_available()
    device = "cuda" if has_cuda else "cpu"
    model_name = _resolve_weights_path(sam_model or "sam2.1_t.pt")
    imgsz = int(sam_imgsz or 512)
    target_hz = float(sam_hz or (6.0 if has_cuda else 2.5))
    stride = max(1, int(round(fps / max(1.0, target_hz))))
    f_px, z_far_m = _calibrate_pinhole(H_inv, orig_w)

    seek_sec = 0.0
    if isinstance(player_anchors, dict):
        try:
            seek_sec = float(player_anchors.get("seekSec") or 0.0)
        except Exception:
            seek_sec = 0.0
    initial_anchor_idx = max(0, min(max(0, total_frames - 1), int(round(seek_sec * fps))))

    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        raise RuntimeError(f"Could not open video for SAM 2.1 tracking: {video_path}")

    try:
        if progress_callback is not None:
            progress_callback(13, "Selecting cleanest player anchor frame")

        anchor_idx, slots, prompt_bboxes, valid_flags, ref_labs, yolo_model = _select_clean_anchor_frame(
            cap=cap,
            initial_anchor_idx=initial_anchor_idx,
            H=H,
            H_inv=H_inv,
            fps=fps,
            total_frames=total_frames,
            match_format=match_format,
            player_anchors=player_anchors,
            device=device,
        )

        # Prompt only verified (non-fallback) slots on the primary pass
        primary_slots = [s for s, ok in zip(slots, valid_flags) if ok]
        primary_boxes = [b for b, ok in zip(prompt_bboxes, valid_flags) if ok]
        missing_slots = [s for s, ok in zip(slots, valid_flags) if not ok]
        if not primary_slots:
            primary_slots = list(slots)
            primary_boxes = list(prompt_bboxes)
            missing_slots = []

        print(
            f"[FeatherIQ] SAM 2.1 tracking: model={model_name}, device={device}, "
            f"imgsz={imgsz}, hz={target_hz:.1f} (stride={stride}), anchor_frame={anchor_idx}, "
            f"primary_slots={primary_slots}, missing_slots={missing_slots}"
        )

        with tempfile.TemporaryDirectory(prefix="feiq_sam2_") as tmpdir:
            tmp = Path(tmpdir)
            observations = _run_bidirectional_sam2(
                cap=cap,
                anchor_idx=anchor_idx,
                total_frames=total_frames,
                stride=stride,
                fps=fps,
                orig_w=orig_w,
                orig_h=orig_h,
                slots=primary_slots,
                prompt_bboxes=primary_boxes,
                H=H,
                match_format=match_format,
                model_name=model_name,
                imgsz=imgsz,
                device=device,
                tmpdir=tmp,
                f_px=f_px,
                z_far_m=z_far_m,
                ref_labs=ref_labs,
                progress_callback=progress_callback,
                prog_start=14,
                prog_span=26 if missing_slots else 29,
                tag="_main",
            )

            # Per-slot recovery pass if a slot was hidden across the initial 0-6s scan
            for m_idx, m_slot in enumerate(missing_slots):
                found = _find_single_slot_frame(
                    cap=cap,
                    missing_slot=m_slot,
                    existing_observations=observations,
                    H=H,
                    H_inv=H_inv,
                    fps=fps,
                    total_frames=total_frames,
                    match_format=match_format,
                    player_anchors=player_anchors,
                    device=device,
                    yolo_model=yolo_model,
                )
                if found is None:
                    print(f"[FeatherIQ] Could not find unoccluded frame for missing slot {m_slot}.")
                    continue
                rec_idx, rec_box = found
                print(f"[FeatherIQ] Recovering missing slot {m_slot} from frame {rec_idx} ({rec_idx / max(1.0, fps):.2f}s)")
                rec_obs = _run_bidirectional_sam2(
                    cap=cap,
                    anchor_idx=rec_idx,
                    total_frames=total_frames,
                    stride=stride,
                    fps=fps,
                    orig_w=orig_w,
                    orig_h=orig_h,
                    slots=[m_slot],
                    prompt_bboxes=[rec_box],
                    H=H,
                    match_format=match_format,
                    model_name=model_name,
                    imgsz=imgsz,
                    device=device,
                    tmpdir=tmp,
                    f_px=f_px,
                    z_far_m=z_far_m,
                    ref_labs=ref_labs,
                    progress_callback=None,
                    tag=f"_rec_{m_idx}",
                )
                for f_i, d_map in rec_obs.items():
                    if m_slot in d_map:
                        observations.setdefault(f_i, {})[m_slot] = d_map[m_slot]

            # Closed-loop 2 Hz YOLO drift audit (prunes collapsed tails before gap recovery)
            _audit_and_prune_sam_drift_with_yolo(
                cap=cap,
                observations=observations,
                H=H,
                H_inv=H_inv,
                fps=fps,
                match_format=match_format,
                f_px=f_px,
                z_far_m=z_far_m,
                ref_labs=ref_labs,
                device=device,
                yolo_model=yolo_model,
            )

            # Mid-video dropout gap recovery (>= 0.75s missing runs, near side strictly first)
            _recover_slot_dropout_gaps(
                cap=cap,
                slots=slots,
                observations=observations,
                H=H,
                H_inv=H_inv,
                fps=fps,
                total_frames=total_frames,
                orig_w=orig_w,
                orig_h=orig_h,
                stride=stride,
                match_format=match_format,
                model_name=model_name,
                imgsz=imgsz,
                device=device,
                tmpdir=tmp,
                f_px=f_px,
                z_far_m=z_far_m,
                ref_labs=ref_labs,
                yolo_model=yolo_model,
            )

        # Auto-correct sustained same-side doubles ID swaps
        _correct_sustained_same_side_swaps(observations, ref_labs, match_format)
    finally:
        cap.release()

    frame_players, players_tracked, observed_pct = _interpolate_and_smooth_tracks(
        slots=slots,
        observations=observations,
        total_frames=total_frames,
        fps=fps,
        stride=stride,
        H_inv=H_inv,
        f_px=f_px,
        z_far_m=z_far_m,
        match_format=match_format,
        orig_w=orig_w,
    )
    print(f"[FeatherIQ] SAM 2.1 observed coverage: {observed_pct}")
    # Dense per-frame near-occludes-far visibility pass: when a far player's foot or bbox
    # center lies behind a near player's bbox, mark occluded (observed=False, obs_alpha=0.0)
    # so HUD rings hide cleanly on video while keeping smooth court_m dots on the minimap.
    _mark_occluded_far_players(frame_players, match_format)

    return frame_players, players_tracked, observed_pct


def _mark_occluded_far_players(
    frame_players: List[Dict[str, Dict]],
    match_format: str,
) -> int:
    """Mark far-court players whose 2D foot/bbox-center lies inside any near-court bbox as occluded."""
    occluded_count = 0
    for fdata in frame_players:
        if not isinstance(fdata, dict) or not fdata:
            continue
        near_boxes: List[Tuple[float, float, float, float]] = []
        far_slots: List[str] = []
        for lbl, d in fdata.items():
            if not isinstance(d, dict):
                continue
            side = _expected_side_for_slot(lbl, match_format)
            bb = d.get("bbox")
            if side == "near" and isinstance(bb, (list, tuple)) and len(bb) == 4:
                near_boxes.append((float(bb[0]), float(bb[1]), float(bb[2]), float(bb[3])))
            elif side == "far":
                far_slots.append(lbl)
        if not near_boxes or not far_slots:
            continue
        for fs in far_slots:
            fd = fdata[fs]
            foot = fd.get("foot_px")
            bb = fd.get("bbox")
            center = None
            if isinstance(bb, (list, tuple)) and len(bb) == 4:
                center = (0.5 * (float(bb[0]) + float(bb[2])), 0.5 * (float(bb[1]) + float(bb[3])))
            is_occ = False
            for nb in near_boxes:
                if (foot is not None and _point_in_shrunk_box((foot[0], foot[1]), nb, 0.0)) or (
                    center is not None and _point_in_shrunk_box(center, nb, 0.0)
                ):
                    is_occ = True
                    break
            if is_occ:
                fd["observed"] = False
                fd["occluded"] = True
                fd["obs_alpha"] = 0.0
                occluded_count += 1
    return occluded_count
