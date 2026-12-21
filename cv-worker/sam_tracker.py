"""
FeatherIQ SAM 2.1 Video Player Tracker
Uses ultralytics.models.sam.SAM2VideoPredictor to track P1-P4 continuously
through net occlusion, lighting glare, and mid-rally crossovers without
picking up spectators or adjacent-court players.
"""

from __future__ import annotations

import math
import os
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
WEIGHTS_DIR = Path(__file__).resolve().parent / "weights"


def _resolve_weights_path(model_name: str) -> str:
    p = Path(model_name)
    if p.is_absolute() or p.parent != Path("."):
        return str(p)
    WEIGHTS_DIR.mkdir(parents=True, exist_ok=True)
    return str(WEIGHTS_DIR / p.name)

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
    a: Tuple[float, float, float, float],
    b: Tuple[float, float, float, float],
) -> float:
    ix1 = max(a[0], b[0])
    iy1 = max(a[1], b[1])
    ix2 = min(a[2], b[2])
    iy2 = min(a[3], b[3])
    if ix2 <= ix1 or iy2 <= iy1:
        return 0.0
    inter = (ix2 - ix1) * (iy2 - iy1)
    aa = max(1e-6, (a[2] - a[0]) * (a[3] - a[1]))
    ba = max(1e-6, (b[2] - b[0]) * (b[3] - b[1]))
    return inter / max(1e-6, aa + ba - inter)


def _detect_anchor_person_boxes(
    anchor_frame: np.ndarray,
    H: np.ndarray,
    H_inv: np.ndarray,
    f_px: float,
    z_far_m: float,
    device: str,
) -> List[Dict]:
    """Run single-frame YOLO person detection on full frame + zoomed far-court band."""
    fh, fw = anchor_frame.shape[:2]
    det_weights = _resolve_weights_path("yolo11m.pt" if device == "cuda" else "yolo11n.pt")
    yolo = YOLO(det_weights)

    raw_boxes: List[Tuple[float, float, float, float, float]] = []

    def _collect(img: np.ndarray, x_off: int, y_off: int, sx: float, sy: float, conf: float) -> None:
        results = yolo.predict(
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


def resolve_player_prompt_boxes(
    anchor_frame: np.ndarray,
    H: np.ndarray,
    H_inv: np.ndarray,
    match_format: str,
    player_anchors: Optional[Dict],
    device: str = "cpu",
) -> Tuple[List[str], List[List[float]]]:
    """
    Resolve one pixel bounding box [x1, y1, x2, y2] per player slot (P1-P2 or P1-P4)
    on the anchor frame. Never prompts SAM 2 with a bare floor pixel.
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
    need_match: List[Tuple[str, Optional[Tuple[float, float]], Optional[Tuple[float, float]]]] = []

    for slot in slots:
        entry = players_map.get(slot)
        if isinstance(entry, dict):
            bn = entry.get("boxNorm")
            if (
                isinstance(bn, (list, tuple))
                and len(bn) == 4
                and all(isinstance(v, (int, float)) and math.isfinite(v) for v in bn)
            ):
                area = max(0.0, float(bn[2]) - float(bn[0])) * max(0.0, float(bn[3]) - float(bn[1]))
                if area >= 0.0005:
                    resolved[slot] = _clamp_box(
                        (
                            float(bn[0]) * fw,
                            float(bn[1]) * fh,
                            float(bn[2]) * fw,
                            float(bn[3]) * fh,
                        ),
                        fw,
                        fh,
                    )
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
            need_match.append((slot, None, None))

    if need_match:
        dets = _detect_anchor_person_boxes(anchor_frame, H, H_inv, f_px, z_far_m, device)
        used_idx: set[int] = set()

        # First reject detections already claimed by explicit boxNorm entries
        for idx, d in enumerate(dets):
            for r_box in resolved.values():
                if _box_iou(d["box"], tuple(r_box)) >= 0.55:
                    used_idx.add(idx)
                    break

        # 1) Match slots that have user-supplied footNorm to their closest unused person box
        with_foot = [item for item in need_match if item[1] is not None]
        without_foot = [item for item in need_match if item[1] is None]

        for slot, foot_px, court_m in with_foot:
            assert foot_px is not None
            best_i = -1
            best_dist = float("inf")
            my = court_m[1] if court_m is not None else NET_Y_M
            max_match_px = max(90.0, 0.95 * 1.65 * _pinhole_ppm_at_y(f_px, z_far_m, my))
            for idx, d in enumerate(dets):
                if idx in used_idx:
                    continue
                dist = math.hypot(d["foot_px"][0] - foot_px[0], d["foot_px"][1] - foot_px[1])
                if dist < best_dist and dist <= max_match_px:
                    best_dist = dist
                    best_i = idx
            if best_i >= 0:
                used_idx.add(best_i)
                resolved[slot] = _clamp_box(dets[best_i]["box"], fw, fh)
            else:
                resolved[slot] = _synthesize_fallback_box(
                    slot, match_format, foot_px, court_m, H_inv, f_px, z_far_m, fw, fh
                )

        # 2) Match slots without player_anchors via near/far court-Y split + left-to-right X sort
        if without_foot:
            near_cands: List[Tuple[int, Dict]] = []
            far_cands: List[Tuple[int, Dict]] = []
            for idx, d in enumerate(dets):
                if idx in used_idx:
                    continue
                cm = d["court_m"]
                if cm is None:
                    continue
                # Generous sideline margin to catch players slightly outside lines, excluding spectators
                if not (-1.25 <= cm[0] <= COURT_WIDTH_M + 1.25 and -0.8 <= cm[1] <= COURT_LENGTH_M + 1.6):
                    continue
                if cm[1] >= NET_Y_M:
                    near_cands.append((idx, d))
                else:
                    far_cands.append((idx, d))

            def _pick_top(cands: List[Tuple[int, Dict]], k: int) -> List[Tuple[int, Dict]]:
                def _score(item: Tuple[int, Dict]) -> Tuple[int, float]:
                    cm = item[1]["court_m"]
                    in_court = 0 if (0.0 <= cm[0] <= COURT_WIDTH_M and 0.0 <= cm[1] <= COURT_LENGTH_M) else 1
                    return (in_court, -item[1]["conf"])

                picked = sorted(cands, key=_score)[:k]
                return sorted(picked, key=lambda item: item[1]["foot_px"][0])

            slot_names_no_foot = [s for s, _, _ in without_foot]
            if match_format == "singles":
                near_pick = _pick_top(near_cands, 1)
                far_pick = _pick_top(far_cands, 1)
                if "P1" in slot_names_no_foot and near_pick:
                    used_idx.add(near_pick[0][0])
                    resolved["P1"] = _clamp_box(near_pick[0][1]["box"], fw, fh)
                if "P2" in slot_names_no_foot and far_pick:
                    used_idx.add(far_pick[0][0])
                    resolved["P2"] = _clamp_box(far_pick[0][1]["box"], fw, fh)
            else:
                near_pick = _pick_top(near_cands, 2)
                far_pick = _pick_top(far_cands, 2)
                near_slots = [s for s in ("P1", "P2") if s in slot_names_no_foot]
                far_slots = [s for s in ("P3", "P4") if s in slot_names_no_foot]
                for s, p in zip(near_slots, near_pick):
                    used_idx.add(p[0])
                    resolved[s] = _clamp_box(p[1]["box"], fw, fh)
                for s, p in zip(far_slots, far_pick):
                    used_idx.add(p[0])
                    resolved[s] = _clamp_box(p[1]["box"], fw, fh)

            for slot, _, _ in without_foot:
                if slot not in resolved:
                    resolved[slot] = _synthesize_fallback_box(
                        slot, match_format, None, None, H_inv, f_px, z_far_m, fw, fh
                    )

    boxes = [resolved[s] for s in slots]
    return slots, boxes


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
    }


def _write_sampled_clip(
    cap: cv2.VideoCapture,
    frame_indices: List[int],
    out_path: Path,
    fps: float,
    orig_w: int,
    orig_h: int,
) -> int:
    """Write selected frame indices in exact order to a temp mp4 for SAM2VideoPredictor."""
    fourcc = cv2.VideoWriter_fourcc(*"mp4v")
    writer = cv2.VideoWriter(str(out_path), fourcc, max(1.0, fps), (orig_w, orig_h))
    written = 0
    for idx in frame_indices:
        cap.set(cv2.CAP_PROP_POS_FRAMES, int(idx))
        ok, frame = cap.read()
        if not ok:
            break
        writer.write(frame)
        written += 1
    writer.release()
    return written


def _run_sam2_clip(
    clip_path: Path,
    frame_indices: List[int],
    slots: List[str],
    prompt_bboxes: List[List[float]],
    orig_w: int,
    orig_h: int,
    H: np.ndarray,
    sam_model: str,
    sam_imgsz: int,
    device: str,
    on_frame_done: Optional[Callable[[int, int], None]] = None,
) -> Dict[int, Dict[str, Dict]]:
    """Run SAM2VideoPredictor on a temp video clip where frame 0 is the anchor frame."""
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

    results_iter = predictor(
        source=str(clip_path),
        bboxes=prompt_bboxes,
        stream=True,
    )
    for local_i, result in enumerate(results_iter):
        if local_i >= n_expected:
            break
        orig_idx = frame_indices[local_i]
        frame_obs: Dict[str, Dict] = {}
        if result.masks is not None and result.masks.data is not None:
            masks_t = result.masks.data
            n_masks = int(masks_t.shape[0])
            for m_i in range(min(n_masks, len(slots))):
                m_np = masks_t[m_i].detach().cpu().numpy()
                if m_np.shape[0] != orig_h or m_np.shape[1] != orig_w:
                    m_np = cv2.resize(
                        m_np.astype(np.float32),
                        (orig_w, orig_h),
                        interpolation=cv2.INTER_NEAREST,
                    )
                obs = _mask_to_player_obs(m_np > 0.5, orig_w, orig_h, H)
                if obs is not None:
                    frame_obs[slots[m_i]] = obs
        if frame_obs:
            observations[orig_idx] = frame_obs
        if on_frame_done is not None:
            on_frame_done(local_i + 1, n_expected)
        done = local_i + 1
        if done == 1 or done % 10 == 0 or done == n_expected:
            print(f"[FeatherIQ]   SAM 2.1 keyframe {done}/{n_expected}", flush=True)

    return observations


def _smooth_series(vals: np.ndarray, fps: float) -> np.ndarray:
    n = len(vals)
    win = max(5, int(round(fps * 0.18)))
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


def _interpolate_and_smooth_tracks(
    slots: List[str],
    observations: Dict[int, Dict[str, Dict]],
    total_frames: int,
    fps: float,
    stride: int,
) -> Tuple[List[Dict[str, Dict]], List[str], Dict[str, float]]:
    """
    Linearly interpolate sparse SAM keyframes to all frames, mark observed vs held,
    and apply centered Savitzky-Golay smoothing on foot_px, head_px, and court_m.
    """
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

        fx_s = _smooth_series(np.interp(all_f, kf, fx), fps)
        fy_s = _smooth_series(np.interp(all_f, kf, fy), fps)
        hx_s = _smooth_series(np.interp(all_f, kf, hx), fps)
        hy_s = _smooth_series(np.interp(all_f, kf, hy), fps)
        mx_s = np.clip(_smooth_series(np.interp(all_f, kf, mx), fps), -1.0, 7.1)
        my_s = np.clip(_smooth_series(np.interp(all_f, kf, my), fps), -0.5, 14.5)

        # Nearest observed keyframe distance for each frame
        obs_arr = np.array(slot_frames, dtype=np.int64)
        insert_pos = np.searchsorted(obs_arr, np.arange(total_frames, dtype=np.int64))
        obs_count = 0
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
            frame_players[f][slot] = {
                "foot_px": (float(fx_s[f]), float(fy_s[f])),
                "head_px": (float(hx_s[f]), float(hy_s[f])),
                "court_m": (float(mx_s[f]), float(my_s[f])),
                "observed": bool(is_obs),
            }
        observed_pct[slot] = round(100.0 * obs_count / max(1, total_frames), 1)

    return frame_players, players_tracked, observed_pct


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
    model_name = _resolve_weights_path(sam_model or ("sam2.1_s.pt" if has_cuda else "sam2.1_t.pt"))
    imgsz = int(sam_imgsz or (640 if has_cuda else 512))
    target_hz = float(sam_hz or (15.0 if has_cuda else 2.5))
    stride = max(1, int(round(fps / max(1.0, target_hz))))

    seek_sec = 0.0
    if isinstance(player_anchors, dict):
        try:
            seek_sec = float(player_anchors.get("seekSec") or 0.0)
        except Exception:
            seek_sec = 0.0
    anchor_idx = max(0, min(max(0, total_frames - 1), int(round(seek_sec * fps))))

    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        raise RuntimeError(f"Could not open video for SAM 2.1 tracking: {video_path}")

    try:
        cap.set(cv2.CAP_PROP_POS_FRAMES, anchor_idx)
        ok, anchor_frame = cap.read()
        if not ok or anchor_frame is None:
            cap.set(cv2.CAP_PROP_POS_FRAMES, 0)
            ok, anchor_frame = cap.read()
            anchor_idx = 0
        if not ok or anchor_frame is None:
            raise RuntimeError("Could not read anchor frame for SAM 2.1 tracking.")

        if progress_callback is not None:
            progress_callback(13, "Detecting initial player boxes for SAM 2.1")

        slots, prompt_bboxes = resolve_player_prompt_boxes(
            anchor_frame=anchor_frame,
            H=H,
            H_inv=H_inv,
            match_format=match_format,
            player_anchors=player_anchors,
            device=device,
        )
        print(
            f"[FeatherIQ] SAM 2.1 tracking: model={model_name}, device={device}, "
            f"imgsz={imgsz}, hz={target_hz:.1f} (stride={stride}), anchor_frame={anchor_idx}, "
            f"slots={slots}"
        )

        # Build forward + optional backward sampled indices anchored at anchor_idx
        fwd_indices = list(range(anchor_idx, total_frames, stride))
        if fwd_indices and fwd_indices[-1] != total_frames - 1 and total_frames > 0:
            fwd_indices.append(total_frames - 1)
        bwd_indices = list(range(anchor_idx, -1, -stride)) if anchor_idx > 0 else []
        if bwd_indices and bwd_indices[-1] != 0:
            bwd_indices.append(0)

        total_work = max(1, len(fwd_indices) + len(bwd_indices))
        observations: Dict[int, Dict[str, Dict]] = {}

        with tempfile.TemporaryDirectory(prefix="feiq_sam2_") as tmpdir:
            tmp = Path(tmpdir)

            # Forward pass
            fwd_clip = tmp / "fwd.mp4"
            fwd_written = _write_sampled_clip(
                cap, fwd_indices, fwd_clip, fps=max(1.0, fps / stride), orig_w=orig_w, orig_h=orig_h
            )
            fwd_indices = fwd_indices[:fwd_written]

            def _fwd_prog(done: int, _tot: int) -> None:
                if progress_callback is not None:
                    frac = float(done) / float(total_work)
                    pct = 14 + int(round(32.0 * min(1.0, frac)))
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
                    sam_model=model_name,
                    sam_imgsz=imgsz,
                    device=device,
                    on_frame_done=_fwd_prog,
                )
                observations.update(fwd_obs)

            # Backward pass (only when user calibrated past frame 0)
            if len(bwd_indices) > 1:
                bwd_clip = tmp / "bwd.mp4"
                bwd_written = _write_sampled_clip(
                    cap, bwd_indices, bwd_clip, fps=max(1.0, fps / stride), orig_w=orig_w, orig_h=orig_h
                )
                bwd_indices = bwd_indices[:bwd_written]
                fwd_done = len(fwd_indices)

                def _bwd_prog(done: int, _tot: int) -> None:
                    if progress_callback is not None:
                        frac = float(fwd_done + done) / float(total_work)
                        pct = 14 + int(round(32.0 * min(1.0, frac)))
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
                        sam_model=model_name,
                        sam_imgsz=imgsz,
                        device=device,
                        on_frame_done=_bwd_prog,
                    )
                    for k, v in bwd_obs.items():
                        if k not in observations:
                            observations[k] = v
    finally:
        cap.release()

    frame_players, players_tracked, observed_pct = _interpolate_and_smooth_tracks(
        slots=slots,
        observations=observations,
        total_frames=total_frames,
        fps=fps,
        stride=stride,
    )
    print(f"[FeatherIQ] SAM 2.1 observed coverage: {observed_pct}")
    return frame_players, players_tracked, observed_pct
