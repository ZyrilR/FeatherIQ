"""
FeatherIQ Windowed Pixel-Level Shuttle Tracker & Observation-Anchored 2D Drag ODE (v3.3)
1. Tracks the shuttlecock strictly inside short post-hit windows [t_hit - 0.04s, t_hit + 0.45s]
   masked to the calibrated active-court airspace ROI (excluding adjacent courts).
2. Uses TrackNetV3 (`cv-worker/weights/TrackNet_best.pt`, auto-downloaded on Colab if missing)
   with static-hotspot suppression, and falls back to a lightweight OpenCV background-subtracted
   3-frame temporal-diff bright-blob tracker whenever weights are unavailable or sparse.
3. Anchors the Cohen & Clanet (2015) 2D quadratic-drag ODE (`scipy.optimize.least_squares`)
   directly to observed 2D shuttle coordinates + per-frame homography + BWF net clearance.
"""

from __future__ import annotations

import math
import os
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import cv2
import numpy as np
import requests
import torch
import torch.nn as nn
from scipy.optimize import least_squares

COURT_WIDTH_M = 6.1
COURT_LENGTH_M = 13.4
NET_Y_M = 6.7
NET_CENTER_HEIGHT_M = 1.524

GRAVITY_MPS2 = 9.81
SHUTTLE_TERMINAL_VEL_MPS = 6.75
BASE_DRAG_K = GRAVITY_MPS2 / (SHUTTLE_TERMINAL_VEL_MPS ** 2)

TRACKNET_WIDTH = 512
TRACKNET_HEIGHT = 288
MIN_WEIGHTS_BYTES = 50 * 1024 * 1024
DEFAULT_WEIGHTS_URL = (
    "https://huggingface.co/rahulanantharama/TrackNetV3-badminton/resolve/main/TrackNet_best.pt"
)
DEFAULT_WEIGHTS_PATH = Path(__file__).resolve().parent / "weights" / "TrackNet_best.pt"

NOMINAL_LAUNCH_DEG: Dict[str, float] = {
    "Smash": -10.0,
    "Drive": 4.0,
    "Clear": 40.0,
    "Lift": 48.0,
    "Drop": 8.0,
    "Serve": 24.0,
    "Net": 30.0,
}

SHOT_PHYSICS_PRIORS: Dict[str, Tuple[float, float, float, float]] = {
    "Smash": (-28.0, 5.0, 0.14, 1.05),
    "Drive": (-8.0, 18.0, 0.16, 1.10),
    "Clear": (15.0, 72.0, 0.55, 2.65),
    "Lift": (22.0, 76.0, 0.55, 2.75),
    "Drop": (-15.0, 32.0, 0.35, 1.75),
    "Serve": (4.0, 68.0, 0.30, 2.25),
    "Net": (5.0, 65.0, 0.20, 1.45),
}

POSTURE_HEIGHT_M = {"overhead": 2.45, "mid": 1.50, "underhand": 0.75}
POSTURE_HEIGHT_BANDS: Dict[str, Tuple[float, float]] = {
    "overhead": (1.85, 2.85),
    "mid": (0.85, 1.95),
    "underhand": (0.35, 1.35),
}


# ---------------------------------------------------------------------------
# TrackNetV3 U-Net Architecture (matches weights/TrackNet_best.pt)
# ---------------------------------------------------------------------------

class Conv2DBlock(nn.Module):
    def __init__(self, in_dim: int, out_dim: int) -> None:
        super().__init__()
        self.conv = nn.Conv2d(in_dim, out_dim, kernel_size=3, padding="same", bias=False)
        self.bn = nn.BatchNorm2d(out_dim)
        self.relu = nn.ReLU()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.relu(self.bn(self.conv(x)))


class Double2DConv(nn.Module):
    def __init__(self, in_dim: int, out_dim: int) -> None:
        super().__init__()
        self.conv_1 = Conv2DBlock(in_dim, out_dim)
        self.conv_2 = Conv2DBlock(out_dim, out_dim)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.conv_2(self.conv_1(x))


class Triple2DConv(nn.Module):
    def __init__(self, in_dim: int, out_dim: int) -> None:
        super().__init__()
        self.conv_1 = Conv2DBlock(in_dim, out_dim)
        self.conv_2 = Conv2DBlock(out_dim, out_dim)
        self.conv_3 = Conv2DBlock(out_dim, out_dim)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.conv_3(self.conv_2(self.conv_1(x)))


class TrackNet(nn.Module):
    """U-Net encoder-decoder heatmap model from qaz812345/TrackNetV3."""

    def __init__(self, in_dim: int, out_dim: int) -> None:
        super().__init__()
        self.down_block_1 = Double2DConv(in_dim, 64)
        self.down_block_2 = Double2DConv(64, 128)
        self.down_block_3 = Triple2DConv(128, 256)
        self.bottleneck = Triple2DConv(256, 512)
        self.up_block_1 = Triple2DConv(768, 256)
        self.up_block_2 = Double2DConv(384, 128)
        self.up_block_3 = Double2DConv(192, 64)
        self.predictor = nn.Conv2d(64, out_dim, (1, 1))
        self.sigmoid = nn.Sigmoid()
        self._pool = nn.MaxPool2d((2, 2), stride=(2, 2))
        self._up = nn.Upsample(scale_factor=2)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x1 = self.down_block_1(x)
        x = self._pool(x1)
        x2 = self.down_block_2(x)
        x = self._pool(x2)
        x3 = self.down_block_3(x)
        x = self._pool(x3)
        x = self.bottleneck(x)
        x = torch.cat([self._up(x), x3], dim=1)
        x = self.up_block_1(x)
        x = torch.cat([self._up(x), x2], dim=1)
        x = self.up_block_2(x)
        x = torch.cat([self._up(x), x1], dim=1)
        x = self.up_block_3(x)
        return self.sigmoid(self.predictor(x))


def _select_device() -> torch.device:
    if torch.cuda.is_available():
        return torch.device("cuda")
    if hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def ensure_tracknet_weights(weights_path: Optional[Path] = None) -> Optional[Path]:
    """Return local TrackNetV3 weights path, auto-downloading from HuggingFace if missing."""
    env_override = os.getenv("TRACKNET_WEIGHTS_PATH")
    target = Path(env_override) if env_override else (weights_path or DEFAULT_WEIGHTS_PATH)
    if target.exists() and target.stat().st_size >= MIN_WEIGHTS_BYTES:
        return target

    url = os.getenv("TRACKNET_WEIGHTS_URL", DEFAULT_WEIGHTS_URL)
    target.parent.mkdir(parents=True, exist_ok=True)
    part_path = target.with_suffix(".pt.part")
    print(f"[FeatherIQ] Downloading TrackNetV3 weights to {target}...", flush=True)
    try:
        with requests.get(url, stream=True, timeout=60) as resp:
            resp.raise_for_status()
            with open(part_path, "wb") as f:
                for chunk in resp.iter_content(chunk_size=1024 * 1024):
                    if chunk:
                        f.write(chunk)
        if part_path.stat().st_size < MIN_WEIGHTS_BYTES:
            raise RuntimeError(f"Downloaded weights too small ({part_path.stat().st_size} bytes)")
        part_path.replace(target)
        print("[FeatherIQ] TrackNetV3 weights ready.", flush=True)
        return target
    except Exception as exc:
        print(f"[FeatherIQ] TrackNetV3 download skipped ({exc}); using motion-blob fallback.", flush=True)
        part_path.unlink(missing_ok=True)
        return None


# ---------------------------------------------------------------------------
# Homography + Pinhole 3D-to-2D Projection & Active-Court Airspace Mask
# ---------------------------------------------------------------------------

def _project_ground_to_image(H_inv: np.ndarray, mx: float, my: float) -> Optional[Tuple[float, float]]:
    denom = float(H_inv[2, 0] * mx + H_inv[2, 1] * my + H_inv[2, 2])
    if denom <= 1e-5:
        return None
    px = float((H_inv[0, 0] * mx + H_inv[0, 1] * my + H_inv[0, 2]) / denom)
    py = float((H_inv[1, 0] * mx + H_inv[1, 1] * my + H_inv[1, 2]) / denom)
    if not (math.isfinite(px) and math.isfinite(py)):
        return None
    return px, py


def _project_image_to_ground(H: np.ndarray, px: float, py: float) -> Optional[Tuple[float, float]]:
    denom = float(H[2, 0] * px + H[2, 1] * py + H[2, 2])
    if denom <= 1e-4:
        return None
    mx = float((H[0, 0] * px + H[0, 1] * py + H[0, 2]) / denom)
    my = float((H[1, 0] * px + H[1, 1] * py + H[1, 2]) / denom)
    if not (math.isfinite(mx) and math.isfinite(my)):
        return None
    return mx, my


def compute_vertical_ppm(H_inv: np.ndarray, x_m: float, y_m: float) -> Tuple[float, float]:
    """Return (ppm_x, ppm_z) at court position (x_m, y_m) via homography foreshortening."""
    xc = max(-1.5, min(COURT_WIDTH_M + 1.5, float(x_m)))
    yc = max(0.0, min(COURT_LENGTH_M, float(y_m)))

    pl = _project_ground_to_image(H_inv, xc - 0.5, yc)
    pr = _project_ground_to_image(H_inv, xc + 0.5, yc)
    ppm_x = max(12.0, math.hypot(pr[0] - pl[0], pr[1] - pl[1])) if (pl and pr) else 60.0

    y_lo = max(0.0, yc - 0.5)
    y_hi = min(COURT_LENGTH_M, yc + 0.5)
    span_y = max(0.2, y_hi - y_lo)
    pb = _project_ground_to_image(H_inv, xc, y_lo)
    pf = _project_ground_to_image(H_inv, xc, y_hi)
    ppm_y_floor = (math.hypot(pf[0] - pb[0], pf[1] - pb[1]) / span_y) if (pb and pf) else (0.35 * ppm_x)

    sin_elev = max(0.08, min(0.90, ppm_y_floor / max(1.0, ppm_x)))
    ppm_z = ppm_x * math.sqrt(max(0.20, 1.0 - sin_elev * sin_elev))
    return ppm_x, max(10.0, ppm_z)


def project_3d_court_to_image(
    H_inv: np.ndarray,
    x_m: float,
    y_m: float,
    z_m: float,
) -> Optional[Tuple[float, float, float]]:
    """Project 3D court coordinates (X, Y, Z) -> (u_px, v_px, ppm_x)."""
    g_pt = _project_ground_to_image(H_inv, x_m, y_m)
    if g_pt is None:
        return None
    ppm_x, ppm_z = compute_vertical_ppm(H_inv, x_m, y_m)
    u_px = g_pt[0]
    v_px = g_pt[1] - float(z_m) * ppm_z
    if not (math.isfinite(u_px) and math.isfinite(v_px)):
        return None
    return u_px, v_px, ppm_x


def build_active_court_airspace_mask(
    H_inv: np.ndarray,
    orig_w: int,
    orig_h: int,
    f_px: Optional[float] = None,
    z_far_m: Optional[float] = None,
    margin_x_m: float = 0.85,
    ceiling_m: float = 8.5,
) -> np.ndarray:
    """
    Build a binary uint8 mask (orig_h, orig_w) covering ONLY the calibrated active court
    plus its upward airspace (~ceiling_m), masking out adjacent left/right courts.
    """
    mask = np.zeros((orig_h, orig_w), dtype=np.uint8)
    x_l = -float(margin_x_m)
    x_r = COURT_WIDTH_M + float(margin_x_m)

    fl = _project_ground_to_image(H_inv, x_l, 0.0)
    fr = _project_ground_to_image(H_inv, x_r, 0.0)
    ml = _project_ground_to_image(H_inv, x_l, NET_Y_M)
    mr = _project_ground_to_image(H_inv, x_r, NET_Y_M)
    nl = _project_ground_to_image(H_inv, x_l, COURT_LENGTH_M)
    nr = _project_ground_to_image(H_inv, x_r, COURT_LENGTH_M)

    if not (fl and fr and nl and nr):
        # Safe generous fallback if corners fall behind camera
        mask[:, max(0, int(0.08 * orig_w)) : min(orig_w, int(0.92 * orig_w))] = 255
        return mask

    _, ppm_z_far = compute_vertical_ppm(H_inv, COURT_WIDTH_M * 0.5, 0.0)
    _, ppm_z_mid = compute_vertical_ppm(H_inv, COURT_WIDTH_M * 0.5, NET_Y_M)
    _, ppm_z_near = compute_vertical_ppm(H_inv, COURT_WIDTH_M * 0.5, COURT_LENGTH_M)

    if f_px is not None and z_far_m is not None:
        ppm_z_far = max(ppm_z_far, f_px / max(3.5, z_far_m))

    top_fl = (fl[0], max(0.0, fl[1] - ceiling_m * ppm_z_far))
    top_fr = (fr[0], max(0.0, fr[1] - ceiling_m * ppm_z_far))
    top_ml = (ml[0], max(0.0, ml[1] - ceiling_m * ppm_z_mid)) if ml else top_fl
    top_mr = (mr[0], max(0.0, mr[1] - ceiling_m * ppm_z_mid)) if mr else top_fr
    top_nl = (nl[0], max(0.0, nl[1] - ceiling_m * ppm_z_near))
    top_nr = (nr[0], max(0.0, nr[1] - ceiling_m * ppm_z_near))

    poly_pts = [nl, ml or nl, fl, top_fl, top_ml, top_nl, top_nr, top_mr, top_fr, fr, mr or nr, nr]
    arr = np.array(
        [
            [max(0.0, min(float(orig_w - 1), p[0])), max(0.0, min(float(orig_h - 1), p[1]))]
            for p in poly_pts
        ],
        dtype=np.int32,
    )
    hull = cv2.convexHull(arr)
    cv2.fillConvexPoly(mask, hull, 255)
    return mask


# ---------------------------------------------------------------------------
# TrackNetV3 Loader & Candidate Extraction
# ---------------------------------------------------------------------------

class _TrackNetWindowRunner:
    def __init__(self, weights_path: Path) -> None:
        self.device = _select_device()
        ckpt = torch.load(weights_path, map_location=self.device, weights_only=False)
        param_dict = ckpt.get("param_dict", {}) if isinstance(ckpt, dict) else {}
        self.seq_len = int(param_dict.get("seq_len", 8))
        self.bg_mode = str(param_dict.get("bg_mode", "concat"))
        if self.bg_mode == "subtract":
            in_dim = self.seq_len
        elif self.bg_mode == "subtract_concat":
            in_dim = self.seq_len * 4
        elif self.bg_mode == "concat":
            in_dim = (self.seq_len + 1) * 3
        else:
            in_dim = self.seq_len * 3

        self.model = TrackNet(in_dim=in_dim, out_dim=self.seq_len).to(self.device)
        sd = ckpt["model"] if isinstance(ckpt, dict) and "model" in ckpt else ckpt
        self.model.load_state_dict(sd)
        self.model.eval()
        print(
            f"[FeatherIQ] Windowed TrackNetV3 ready (device={self.device}, "
            f"seq_len={self.seq_len}, bg_mode='{self.bg_mode}')",
            flush=True,
        )

    def infer_window(
        self,
        frames_bgr: List[np.ndarray],
        median_rgb_512: np.ndarray,
        mask_512: np.ndarray,
        orig_w: int,
        orig_h: int,
        thresh_u8: int = 36,
    ) -> List[List[Tuple[float, float, float]]]:
        n = len(frames_bgr)
        if n == 0:
            return []
        w_scaler = float(orig_w) / float(TRACKNET_WIDTH)
        h_scaler = float(orig_h) / float(TRACKNET_HEIGHT)

        rgb_list = [
            cv2.resize(cv2.cvtColor(fr, cv2.COLOR_BGR2RGB), (TRACKNET_WIDTH, TRACKNET_HEIGHT), interpolation=cv2.INTER_AREA)
            for fr in frames_bgr
        ]
        median_chw = np.moveaxis(median_rgb_512, -1, 0)

        acc_hm = [np.zeros((TRACKNET_HEIGHT, TRACKNET_WIDTH), dtype=np.float32) for _ in range(n)]
        acc_wt = np.zeros(n, dtype=np.float32)

        stride = max(1, self.seq_len // 2)
        starts = list(range(0, max(1, n - self.seq_len + 1), stride))
        if n > self.seq_len and starts[-1] + self.seq_len < n:
            starts.append(n - self.seq_len)

        with torch.no_grad():
            for st in starts:
                chunk_indices: List[int] = []
                chunk_rgb: List[np.ndarray] = []
                for j in range(self.seq_len):
                    idx = min(n - 1, st + j)
                    chunk_indices.append(idx)
                    chunk_rgb.append(rgb_list[idx])

                planes: List[np.ndarray] = []
                if self.bg_mode == "concat":
                    planes.append(median_chw)
                for rgb in chunk_rgb:
                    if self.bg_mode == "subtract":
                        diff = np.clip(np.sum(np.abs(rgb.astype(np.float32) - median_rgb_512), axis=2), 0.0, 255.0)
                        planes.append(diff[np.newaxis, :, :])
                    elif self.bg_mode == "subtract_concat":
                        diff = np.clip(np.sum(np.abs(rgb.astype(np.float32) - median_rgb_512), axis=2), 0.0, 255.0)
                        chw = np.moveaxis(rgb.astype(np.float32), -1, 0)
                        planes.append(np.concatenate([chw, diff[np.newaxis, :, :]], axis=0))
                    else:
                        planes.append(np.moveaxis(rgb.astype(np.float32), -1, 0))

                arr = (np.concatenate(planes, axis=0) / 255.0).astype(np.float32)
                tensor = torch.from_numpy(arr).unsqueeze(0).to(self.device)
                preds = self.model(tensor).squeeze(0).detach().cpu().numpy()

                for j in range(self.seq_len):
                    orig_i = chunk_indices[j]
                    if st + j >= n:
                        continue
                    wt = 0.25 if (self.seq_len > 2 and (j == 0 or j == self.seq_len - 1)) else 1.0
                    acc_hm[orig_i] += preds[j] * wt
                    acc_wt[orig_i] += wt

        out_cands: List[List[Tuple[float, float, float]]] = []
        for i in range(n):
            hm = acc_hm[i] / max(1e-6, float(acc_wt[i]))
            hm_u8 = np.clip(hm * 255.0, 0.0, 255.0).astype(np.uint8)
            hm_u8[mask_512 == 0] = 0
            out_cands.append(_extract_heatmap_candidates(hm_u8, w_scaler, h_scaler, thresh_u8=thresh_u8))
        return out_cands


def _extract_heatmap_candidates(
    hm_u8: np.ndarray,
    w_scaler: float,
    h_scaler: float,
    thresh_u8: int = 36,
    max_candidates: int = 4,
) -> List[Tuple[float, float, float]]:
    if int(np.amax(hm_u8)) <= thresh_u8:
        return []
    binary = (hm_u8 > thresh_u8).astype(np.uint8) * 255
    contours, _ = cv2.findContours(binary, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if not contours:
        return []
    scored: List[Tuple[float, float, float, float]] = []
    for c in contours:
        bx, by, bw, bh = cv2.boundingRect(c)
        if bw > 28 or bh > 28:
            continue
        roi = hm_u8[by : by + bh, bx : bx + bw]
        peak = float(np.amax(roi)) / 255.0 if roi.size > 0 else 0.0
        weights = np.maximum(0.0, roi.astype(np.float32) - float(thresh_u8))
        w_sum = float(np.sum(weights))
        if w_sum > 1e-3:
            ys, xs = np.indices(roi.shape, dtype=np.float32)
            cx = (bx + float(np.sum(xs * weights)) / w_sum + 0.5) * w_scaler
            cy = (by + float(np.sum(ys * weights)) / w_sum + 0.5) * h_scaler
        else:
            cx = (bx + bw / 2.0) * w_scaler
            cy = (by + bh / 2.0) * h_scaler
        scored.append((peak * math.sqrt(max(1, bw * bh)), cx, cy, round(peak, 3)))
    scored.sort(key=lambda item: item[0], reverse=True)
    return [(cx, cy, conf) for (_, cx, cy, conf) in scored[:max_candidates]]


# ---------------------------------------------------------------------------
# Lightweight Active-Court Background-Subtracted Motion-Blob Fallback
# ---------------------------------------------------------------------------

def extract_motion_blob_candidates(
    frames_bgr: List[np.ndarray],
    median_gray: np.ndarray,
    airspace_masks: List[np.ndarray],
    player_boxes_per_frame: Optional[List[List[Tuple[float, float, float, float]]]] = None,
    max_candidates: int = 5,
    bg_thresh: int = 22,
    diff_thresh: int = 14,
    bright_thresh: int = 115,
) -> List[List[Tuple[float, float, float]]]:
    """Detect small bright moving shuttle blobs using |I - median_bg| & 3-frame temporal diff."""
    n = len(frames_bgr)
    if n == 0:
        return []
    fh, fw = frames_bgr[0].shape[:2]
    grays = [cv2.cvtColor(fr, cv2.COLOR_BGR2GRAY) for fr in frames_bgr]
    cands_all: List[List[Tuple[float, float, float]]] = []

    for i in range(n):
        g_cur = grays[i]
        g_prev = grays[i - 1] if i > 0 else g_cur
        g_next = grays[i + 1] if i + 1 < n else g_cur

        bg_diff = cv2.absdiff(g_cur, median_gray)
        d_prev = cv2.absdiff(g_cur, g_prev)
        d_next = cv2.absdiff(g_cur, g_next)
        if i == 0:
            temp_diff = d_next
        elif i == n - 1:
            temp_diff = d_prev
        else:
            temp_diff = cv2.min(d_prev, d_next)

        mask = (
            (airspace_masks[i] > 0)
            & (bg_diff >= bg_thresh)
            & (temp_diff >= diff_thresh)
            & (g_cur >= bright_thresh)
        ).astype(np.uint8) * 255

        # Exclude inner player torsos slightly shrunk horizontally so rackets aren't erased
        if player_boxes_per_frame and i < len(player_boxes_per_frame):
            for x1, y1, x2, y2 in player_boxes_per_frame[i]:
                bw = max(4.0, float(x2) - float(x1))
                bh = max(8.0, float(y2) - float(y1))
                ix0 = max(0, min(fw - 1, int(round(x1 + 0.14 * bw))))
                ix1 = max(ix0, min(fw, int(round(x2 - 0.14 * bw))))
                iy0 = max(0, min(fh - 1, int(round(y1 + 0.08 * bh))))
                iy1 = max(iy0, min(fh, int(round(y2))))
                if ix1 > ix0 and iy1 > iy0:
                    mask[iy0:iy1, ix0:ix1] = 0

        contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        scored: List[Tuple[float, float, float, float]] = []
        for c in contours:
            area = float(cv2.contourArea(c))
            if area < 3.0 or area > 450.0:
                continue
            bx, by, bw, bh = cv2.boundingRect(c)
            aspect = max(bw, bh) / max(1.0, float(min(bw, bh)))
            if aspect > 6.5:
                continue
            M = cv2.moments(c)
            if M["m00"] <= 1e-6:
                continue
            cx = float(M["m10"] / M["m00"])
            cy = float(M["m01"] / M["m00"])
            roi_val = float(np.mean(g_cur[by : by + bh, bx : bx + bw]))
            roi_mov = float(np.mean(temp_diff[by : by + bh, bx : bx + bw]))
            score = roi_val * roi_mov
            conf = max(0.25, min(0.85, (roi_mov / 80.0) * 0.6 + (roi_val / 255.0) * 0.4))
            scored.append((score, cx, cy, round(conf, 3)))
        scored.sort(key=lambda item: item[0], reverse=True)
        cands_all.append([(cx, cy, cf) for (_, cx, cy, cf) in scored[:max_candidates]])

    return cands_all


# ---------------------------------------------------------------------------
# Directional Ballistic Tracklet Linker
# ---------------------------------------------------------------------------

def _suppress_static_hotspots(
    per_frame_cands: List[List[Tuple[float, float, float]]],
    hotspot_pts: List[Tuple[float, float]],
    radius_px: float = 12.0,
) -> List[List[Tuple[float, float, float]]]:
    if not hotspot_pts:
        return per_frame_cands
    r2 = radius_px * radius_px
    cleaned: List[List[Tuple[float, float, float]]] = []
    for cands in per_frame_cands:
        keep = [
            c
            for c in cands
            if all((c[0] - hx) ** 2 + (c[1] - hy) ** 2 > r2 for hx, hy in hotspot_pts)
        ]
        cleaned.append(keep)
    return cleaned


def _select_post_hit_tracklet(
    per_frame_cands: List[List[Tuple[float, float, float]]],
    rel_times: List[float],
    release_px: Tuple[float, float],
    expected_dir_px: Tuple[float, float],
    ppm_x_ref: float,
    min_points: int = 3,
) -> List[Tuple[float, float, float, float]]:
    """
    Link a directional, smooth post-hit shuttle tracklet moving away from release_px
    along expected_dir_px. Returns [(t_rel_s, u_px, v_px, conf), ...].
    """
    n = len(per_frame_cands)
    if n < min_points:
        return []
    dir_len = math.hypot(expected_dir_px[0], expected_dir_px[1])
    ux, uy = (expected_dir_px[0] / dir_len, expected_dir_px[1] / dir_len) if dir_len > 1e-3 else (0.0, -1.0)
    max_speed_px = 152.0 * max(18.0, ppm_x_ref)  # ~550 km/h safety cap
    seed_radius_px = max(90.0, 2.3 * max(18.0, ppm_x_ref))

    best_track: List[Tuple[int, float, float, float]] = []
    best_score = -1e9

    for i0 in range(n):
        t0 = rel_times[i0]
        if t0 < -0.05 or t0 > 0.16:
            continue
        for c0 in per_frame_cands[i0]:
            d0 = math.hypot(c0[0] - release_px[0], c0[1] - release_px[1])
            if d0 > seed_radius_px:
                continue
            track = [(i0, c0[0], c0[1], c0[2])]
            cur_vx, cur_vy = 0.0, 0.0
            has_vel = False

            for j in range(i0 + 1, n):
                dt_prev = rel_times[j] - rel_times[track[-1][0]]
                if dt_prev <= 1e-4:
                    continue
                if dt_prev > 0.18:
                    break
                px, py = track[-1][1], track[-1][2]
                max_step = max_speed_px * dt_prev

                best_c = None
                best_step_cost = float("inf")
                for cand in per_frame_cands[j]:
                    dx = cand[0] - px
                    dy = cand[1] - py
                    step = math.hypot(dx, dy)
                    if step > max_step or step < 1.5:
                        continue
                    vx = dx / dt_prev
                    vy = dy / dt_prev
                    if has_vel:
                        v_err = math.hypot(vx - cur_vx, vy - cur_vy)
                        v_mag = max(120.0, math.hypot(cur_vx, cur_vy))
                        if v_err > 1.35 * v_mag + 350.0:
                            continue
                        cost = (v_err / v_mag) * 1.4 - 0.5 * cand[2]
                    else:
                        proj = (dx * ux + dy * uy) / max(1e-6, step)
                        if proj < -0.25:
                            continue
                        cost = (1.0 - proj) * 1.2 - 0.5 * cand[2]
                    if cost < best_step_cost:
                        best_step_cost = cost
                        best_c = cand

                if best_c is not None:
                    nvx = (best_c[0] - px) / dt_prev
                    nvy = (best_c[1] - py) / dt_prev
                    cur_vx = 0.65 * nvx + 0.35 * cur_vx if has_vel else nvx
                    cur_vy = 0.65 * nvy + 0.35 * cur_vy if has_vel else nvy
                    has_vel = True
                    track.append((j, best_c[0], best_c[1], best_c[2]))

            if len(track) < min_points:
                continue
            disp_x = track[-1][1] - track[0][1]
            disp_y = track[-1][2] - track[0][2]
            total_travel = math.hypot(disp_x, disp_y)
            if total_travel < max(22.0, 0.45 * max(18.0, ppm_x_ref)):
                continue
            align = (disp_x * ux + disp_y * uy) / max(1e-6, total_travel)
            if align < 0.0:
                continue
            score = (
                len(track) * 1.8
                + sum(pt[3] for pt in track)
                + align * 2.0
                - (d0 / max(1.0, seed_radius_px)) * 1.5
            )
            if score > best_score:
                best_score = score
                best_track = track

    if len(best_track) < min_points:
        return []

    # Quadratic arc residual outlier pruning when >= 5 points exist
    if len(best_track) >= 5:
        ts = np.array([rel_times[pt[0]] for pt in best_track], dtype=np.float64)
        us = np.array([pt[1] for pt in best_track], dtype=np.float64)
        vs = np.array([pt[2] for pt in best_track], dtype=np.float64)
        try:
            pu = np.polyval(np.polyfit(ts, us, 2), ts)
            pv = np.polyval(np.polyfit(ts, vs, 2), ts)
            errs = np.hypot(us - pu, vs - pv)
            keep = [best_track[k] for k in range(len(best_track)) if errs[k] <= 35.0]
            if len(keep) >= min_points:
                best_track = keep
        except Exception:
            pass

    return [
        (round(float(rel_times[i_f]), 4), round(float(u), 2), round(float(v), 2), round(float(cf), 3))
        for i_f, u, v, cf in best_track
    ]


def _estimate_median_background(
    video_path: Path,
    total_frames: int,
    max_samples: int = 30,
) -> Tuple[Optional[np.ndarray], Optional[np.ndarray]]:
    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        return None, None
    samples_bgr: List[np.ndarray] = []
    if total_frames > 0:
        indices = np.linspace(0, total_frames - 1, min(max_samples, total_frames), dtype=int)
        for idx in indices:
            cap.set(cv2.CAP_PROP_POS_FRAMES, int(idx))
            ok, fr = cap.read()
            if ok and fr is not None:
                samples_bgr.append(fr)
    else:
        while len(samples_bgr) < max_samples:
            ok, fr = cap.read()
            if not ok or fr is None:
                break
            samples_bgr.append(fr)
    cap.release()
    if not samples_bgr:
        return None, None
    med_bgr = np.median(np.stack(samples_bgr, axis=0), axis=0).astype(np.uint8)
    med_gray = cv2.cvtColor(med_bgr, cv2.COLOR_BGR2GRAY)
    return med_bgr, med_gray


def track_shuttle_post_hit_windows(
    video_path: Path,
    shots_raw: List[Dict],
    player_tracks: List[Dict[str, Dict]],
    H_inv_list: List[np.ndarray],
    fps: float,
    total_frames: int,
    orig_w: int,
    orig_h: int,
    f_px: Optional[float] = None,
    z_far_m: Optional[float] = None,
    swing_kinematics: Optional[Dict] = None,
    use_tracknet: bool = True,
    weights_path: Optional[Path] = None,
) -> List[Dict]:
    """
    Track the shuttlecock inside short post-hit windows [t_hit - 0.04s, t_hit + 0.45s]
    masked to the calibrated active-court ROI. Returns one dict per shot:
      {"obs": [(t_rel_s, u_px, v_px, conf), ...], "source": "tracknet"|"motion_blob"|"none"}
    """
    n_shots = len(shots_raw)
    empty_out = [{"obs": [], "source": "none"} for _ in range(n_shots)]
    if n_shots == 0 or total_frames <= 0 or not H_inv_list:
        return empty_out

    fps_safe = max(1.0, float(fps))
    med_bgr, med_gray = _estimate_median_background(video_path, total_frames, max_samples=30)
    if med_bgr is None or med_gray is None:
        return empty_out

    runner: Optional[_TrackNetWindowRunner] = None
    if use_tracknet:
        w_path = ensure_tracknet_weights(weights_path)
        if w_path is not None:
            try:
                runner = _TrackNetWindowRunner(w_path)
            except Exception as exc:
                print(f"[FeatherIQ] Warning: TrackNetV3 init failed ({exc}); using motion-blob fallback.", flush=True)
                runner = None

    med_rgb_512 = cv2.resize(
        cv2.cvtColor(med_bgr, cv2.COLOR_BGR2RGB),
        (TRACKNET_WIDTH, TRACKNET_HEIGHT),
        interpolation=cv2.INTER_AREA,
    ).astype(np.float32)

    static_mask = build_active_court_airspace_mask(H_inv_list[0], orig_w, orig_h, f_px=f_px, z_far_m=z_far_m)
    is_static_cam = all(np.array_equal(H_inv_list[0], H_i) for H_i in H_inv_list[:: max(1, len(H_inv_list) // 16)])

    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        return empty_out

    results: List[Dict] = []
    # Track repeated candidate bins across windows to suppress static ceiling lights
    grid_counts: Dict[Tuple[int, int], int] = {}
    total_win_frames = 0
    raw_window_data: List[Dict] = []

    try:
        for i, s in enumerate(shots_raw):
            t_hit = float(s.get("timestamp_sec", 0.0))
            t_end = t_hit + 0.45
            if i + 1 < n_shots:
                t_next = float(shots_raw[i + 1].get("timestamp_sec", t_end))
                t_end = min(t_end, max(t_hit + 0.16, t_next + 0.03))
            f_lo = max(0, int(math.floor((t_hit - 0.04) * fps_safe)))
            f_hi = min(total_frames - 1, int(math.ceil(t_end * fps_safe)))
            if f_hi - f_lo < 2:
                raw_window_data.append({"skip": True})
                continue

            frames_bgr: List[np.ndarray] = []
            rel_times: List[float] = []
            win_masks: List[np.ndarray] = []
            win_boxes: List[List[Tuple[float, float, float, float]]] = []

            cap.set(cv2.CAP_PROP_POS_FRAMES, f_lo)
            for f_i in range(f_lo, f_hi + 1):
                ok, fr = cap.read()
                if not ok or fr is None:
                    break
                frames_bgr.append(fr)
                rel_times.append((float(f_i) / fps_safe) - t_hit)
                if is_static_cam:
                    win_masks.append(static_mask)
                else:
                    H_inv_f = H_inv_list[min(f_i, len(H_inv_list) - 1)]
                    win_masks.append(
                        build_active_court_airspace_mask(H_inv_f, orig_w, orig_h, f_px=f_px, z_far_m=z_far_m)
                    )
                pdata = player_tracks[f_i] if f_i < len(player_tracks) else {}
                boxes_f: List[Tuple[float, float, float, float]] = []
                for d in pdata.values():
                    bb = d.get("bbox")
                    if isinstance(bb, (list, tuple)) and len(bb) == 4:
                        boxes_f.append((float(bb[0]), float(bb[1]), float(bb[2]), float(bb[3])))
                win_boxes.append(boxes_f)

            if len(frames_bgr) < 3:
                raw_window_data.append({"skip": True})
                continue

            # Resolve release anchor (prefer pose wrist_px near t_hit)
            hit_f = max(0, min(max(0, total_frames - 1), int(round(t_hit * fps_safe))))
            hitter = str(s.get("player_label", "P1"))
            release_px: Optional[Tuple[float, float]] = None
            if isinstance(swing_kinematics, dict):
                samples = (swing_kinematics.get("players") or {}).get(hitter) or []
                best_sm = None
                for sm in samples:
                    dt_sm = abs(float(sm.get("t_sec", -99.0)) - t_hit)
                    if dt_sm <= 0.16 and sm.get("wrist_px") is not None:
                        if best_sm is None or dt_sm < abs(float(best_sm["t_sec"]) - t_hit):
                            best_sm = sm
                if best_sm is not None:
                    wp = best_sm["wrist_px"]
                    release_px = (float(wp[0]), float(wp[1]))

            if release_px is None and player_tracks and hit_f < len(player_tracks) and hitter in player_tracks[hit_f]:
                hp = player_tracks[hit_f][hitter].get("head_px")
                fp = player_tracks[hit_f][hitter].get("foot_px")
                if hp is not None:
                    release_px = (float(hp[0]), float(hp[1]))
                elif fp is not None:
                    release_px = (float(fp[0]), float(fp[1]) - 90.0)
            if release_px is None:
                release_px = (0.5 * orig_w, 0.5 * orig_h)

            H_inv_hit = H_inv_list[min(hit_f, len(H_inv_list) - 1)]
            sx_m = float(s.get("start_x_m", 3.05))
            sy_m = float(s.get("start_y_m", 10.0))
            lx_m = float(s.get("landing_x_m", 3.05))
            ly_m = float(s.get("landing_y_m", 3.0 if sy_m >= NET_Y_M else 10.4))
            p_start = _project_ground_to_image(H_inv_hit, sx_m, sy_m) or release_px
            p_land = _project_ground_to_image(H_inv_hit, lx_m, ly_m) or (0.5 * orig_w, 0.3 * orig_h)
            exp_dir = (p_land[0] - p_start[0], p_land[1] - p_start[1])
            ppm_x_ref, _ = compute_vertical_ppm(H_inv_hit, sx_m, sy_m)

            tn_cands: Optional[List[List[Tuple[float, float, float]]]] = None
            if runner is not None:
                m_union = np.zeros_like(static_mask)
                for m_f in win_masks:
                    m_union = cv2.bitwise_or(m_union, m_f)
                mask_512 = cv2.resize(m_union, (TRACKNET_WIDTH, TRACKNET_HEIGHT), interpolation=cv2.INTER_NEAREST)
                tn_cands = runner.infer_window(frames_bgr, med_rgb_512, mask_512, orig_w, orig_h)
                total_win_frames += len(tn_cands)
                for c_list in tn_cands:
                    seen_cells: set[Tuple[int, int]] = set()
                    for cx, cy, _ in c_list:
                        cell = (int(cx // 12.0), int(cy // 12.0))
                        if cell not in seen_cells:
                            grid_counts[cell] = grid_counts.get(cell, 0) + 1
                            seen_cells.add(cell)

            raw_window_data.append(
                {
                    "skip": False,
                    "frames_bgr": frames_bgr,
                    "rel_times": rel_times,
                    "win_masks": win_masks,
                    "win_boxes": win_boxes,
                    "release_px": release_px,
                    "exp_dir": exp_dir,
                    "ppm_x_ref": ppm_x_ref,
                    "tn_cands": tn_cands,
                }
            )
    finally:
        cap.release()

    # Identify static hotspots appearing in > 35% of TrackNet window frames
    hotspot_pts: List[Tuple[float, float]] = []
    if total_win_frames >= 12:
        hs_thresh = max(8, int(round(0.35 * total_win_frames)))
        for (gx, gy), cnt in grid_counts.items():
            if cnt >= hs_thresh:
                hotspot_pts.append(((gx + 0.5) * 12.0, (gy + 0.5) * 12.0))

    tn_hits = 0
    mb_hits = 0
    for wd in raw_window_data:
        if wd.get("skip"):
            results.append({"obs": [], "source": "none"})
            continue

        obs: List[Tuple[float, float, float, float]] = []
        source = "none"
        if wd["tn_cands"] is not None:
            filtered = _suppress_static_hotspots(wd["tn_cands"], hotspot_pts, radius_px=12.0)
            obs = _select_post_hit_tracklet(
                filtered, wd["rel_times"], wd["release_px"], wd["exp_dir"], wd["ppm_x_ref"], min_points=3
            )
            if len(obs) >= 3:
                source = "tracknet"
                tn_hits += 1

        if len(obs) < 3:
            mb_cands = extract_motion_blob_candidates(
                wd["frames_bgr"],
                med_gray,
                wd["win_masks"],
                player_boxes_per_frame=wd["win_boxes"],
            )
            mb_obs = _select_post_hit_tracklet(
                mb_cands, wd["rel_times"], wd["release_px"], wd["exp_dir"], wd["ppm_x_ref"], min_points=3
            )
            if len(mb_obs) >= 3:
                obs = mb_obs
                source = "motion_blob"
                mb_hits += 1

        results.append({"obs": obs, "source": source})

    print(
        f"[FeatherIQ] Windowed shuttle tracking: {tn_hits} TrackNetV3, "
        f"{mb_hits} motion-blob, {n_shots - tn_hits - mb_hits} untracked (of {n_shots} shots)",
        flush=True,
    )
    return results


# ---------------------------------------------------------------------------
# Observation-Anchored 2D Quadratic-Drag ODE Solver
# ---------------------------------------------------------------------------

def _drag_k(speed_mps: float) -> float:
    v2 = speed_mps * speed_mps
    return BASE_DRAG_K * (1.0 - 0.15 * (v2 / (v2 + 55.0 * 55.0)))


def _integrate_trajectory_2d(
    v0_mps: float,
    theta_rad: float,
    z_start_m: float,
    t_end: float,
    x_net_m: Optional[float] = None,
    step_s: float = 0.005,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, Optional[float]]:
    """Integrate the Cohen & Clanet 2D drag ODE with RK4 and return (t_arr, s_arr, z_arr, z_at_net)."""
    t_end = max(0.01, float(t_end))
    n_steps = max(2, int(math.ceil(t_end / step_s)))
    h = t_end / float(n_steps)

    t_arr = np.empty(n_steps + 1, dtype=np.float64)
    s_arr = np.empty(n_steps + 1, dtype=np.float64)
    z_arr = np.empty(n_steps + 1, dtype=np.float64)
    t_arr[0] = 0.0
    s_arr[0] = 0.0
    z_arr[0] = float(z_start_m)

    x = 0.0
    z = float(z_start_m)
    vx = v0_mps * math.cos(theta_rad)
    vz = v0_mps * math.sin(theta_rad)
    z_at_net: Optional[float] = None

    def _deriv(vx_i: float, vz_i: float) -> Tuple[float, float]:
        sp = math.hypot(vx_i, vz_i)
        k = _drag_k(sp)
        return (-k * sp * vx_i, -GRAVITY_MPS2 - k * sp * vz_i)

    for k in range(1, n_steps + 1):
        px, pz = x, z
        ax1, az1 = _deriv(vx, vz)
        ax2, az2 = _deriv(vx + 0.5 * h * ax1, vz + 0.5 * h * az1)
        ax3, az3 = _deriv(vx + 0.5 * h * ax2, vz + 0.5 * h * az2)
        ax4, az4 = _deriv(vx + h * ax3, vz + h * az3)
        x += (h / 6.0) * (vx + 2.0 * (vx + 0.5 * h * ax1) + 2.0 * (vx + 0.5 * h * ax2) + (vx + h * ax3))
        z += (h / 6.0) * (vz + 2.0 * (vz + 0.5 * h * az1) + 2.0 * (vz + 0.5 * h * az2) + (vz + h * az3))
        vx += (h / 6.0) * (ax1 + 2.0 * ax2 + 2.0 * ax3 + ax4)
        vz += (h / 6.0) * (az1 + 2.0 * az2 + 2.0 * az3 + az4)
        t_arr[k] = k * h
        s_arr[k] = x
        z_arr[k] = z
        if x_net_m is not None and z_at_net is None and px <= x_net_m <= x:
            frac = (x_net_m - px) / max(1e-6, x - px)
            z_at_net = pz + frac * (z - pz)

    return t_arr, s_arr, z_arr, z_at_net


def _contact_height_m(shot_type: str, posture: str, is_start: bool) -> float:
    if is_start:
        if shot_type == "Serve":
            return 0.95
        if shot_type == "Smash":
            return 2.55
        if shot_type == "Net":
            return 1.20
    return POSTURE_HEIGHT_M.get(posture, 1.50)


def solve_shuttle_speed_from_observations(
    obs: List[Tuple[float, float, float, float]],
    H_inv_list: List[np.ndarray],
    fps: float,
    hit_frame: int,
    sx_m: float,
    sy_m: float,
    ex_m: float,
    ey_m: float,
    shot_type: str,
    dt_flight: Optional[float] = None,
    start_posture: str = "mid",
    end_posture: str = "mid",
    has_opp_endpoint: bool = True,
    shot_label: str = "",
) -> Tuple[Optional[float], str]:
    """
    Jointly fit (v0_mps, theta_deg, t_offset_s) on the Cohen & Clanet 2D drag ODE
    anchored to observed 2D shuttle pixels (t_rel_s, u_px, v_px, conf), optional
    opposite-side endpoint distance & posture band, BWF net clearance, and gentle
    shot-type launch-angle regularization.

    Returns (speed_kmh, "tracked_drag_ode") when pixel observations anchor a valid fit,
    otherwise (None, "unavailable") so the caller can invoke endpoint-only fallback.
    """
    if len(obs) < 3 or not H_inv_list:
        return None, "unavailable"

    priors = SHOT_PHYSICS_PRIORS.get(shot_type, SHOT_PHYSICS_PRIORS["Drive"])
    theta_min, theta_max, dt_min, dt_max = priors
    theta_nom = NOMINAL_LAUNCH_DEG.get(shot_type, 0.5 * (theta_min + theta_max))

    dx_m = float(ex_m) - float(sx_m)
    dy_m = float(ey_m) - float(sy_m)
    dist_m = math.hypot(dx_m, dy_m)
    if dist_m < 0.8:
        ux, uy = 0.0, (-1.0 if sy_m >= NET_Y_M else 1.0)
        dist_m = 4.0
    else:
        ux, uy = dx_m / dist_m, dy_m / dist_m

    use_endpoint = bool(
        has_opp_endpoint
        and dt_flight is not None
        and math.isfinite(dt_flight)
        and dist_m >= 1.4
        and (dt_min <= float(dt_flight) <= dt_max)
    )
    d_eff = max(0.8, dist_m - min(1.05, 0.22 * dist_m)) if use_endpoint else 0.0
    z_start = _contact_height_m(shot_type, start_posture, is_start=True)
    z_end = _contact_height_m(shot_type, end_posture, is_start=False)
    z_lo, z_hi = POSTURE_HEIGHT_BANDS.get(end_posture, POSTURE_HEIGHT_BANDS["mid"])

    x_net_m: Optional[float] = None
    if (sy_m <= NET_Y_M <= ey_m) or (ey_m <= NET_Y_M <= sy_m):
        if abs(dy_m) > 0.4:
            frac_net = abs(NET_Y_M - sy_m) / abs(dy_m)
            ref_d = d_eff if use_endpoint else dist_m
            x_net_m = ref_d * max(0.05, min(0.95, frac_net))

    max_obs_t = max(float(o[0]) for o in obs)
    t_sim_end = max(max_obs_t + 0.08, float(dt_flight) if use_endpoint and dt_flight is not None else 0.0)
    t_sim_end = max(0.15, min(3.2, t_sim_end))

    fps_safe = max(1.0, float(fps))
    obs_frames = [
        max(0, min(len(H_inv_list) - 1, int(round(hit_frame + float(o[0]) * fps_safe))))
        for o in obs
    ]
    w_px = 1.15
    w_end = 0.25 if len(obs) >= 5 else (0.65 if len(obs) >= 4 else 1.0)
    fit_azimuth = len(obs) >= 4
    psi_bound_deg = 22.0 if use_endpoint else 35.0
    base_psi = math.atan2(uy, ux)

    def _eval_residuals(
        v0: float,
        th_deg: float,
        t_off: float,
        psi_off_deg: float = 0.0,
        step_s: float = 0.006,
    ) -> Tuple[np.ndarray, float, Optional[float]]:
        psi_eff = base_psi + math.radians(psi_off_deg)
        ux_e, uy_e = math.cos(psi_eff), math.sin(psi_eff)
        t_arr, s_arr, z_arr, z_net = _integrate_trajectory_2d(
            v0, math.radians(th_deg), z_start, t_sim_end, x_net_m=x_net_m, step_s=step_s
        )
        res: List[float] = []
        px_errs_norm: List[float] = []

        for (t_rel, u_obs, v_obs, conf), f_i in zip(obs, obs_frames):
            t_ev = max(0.0, min(t_sim_end, float(t_rel) + float(t_off)))
            s_i = float(np.interp(t_ev, t_arr, s_arr))
            z_i = float(np.interp(t_ev, t_arr, z_arr))
            wx = sx_m + s_i * ux_e
            wy = sy_m + s_i * uy_e
            proj = project_3d_court_to_image(H_inv_list[f_i], wx, wy, z_i)
            if proj is None:
                res.extend([3.0, 3.0])
                px_errs_norm.append(4.0)
                continue
            u_p, v_p, ppm_x = proj
            scale_px = max(25.0, 0.45 * ppm_x)
            du = (u_p - u_obs) / scale_px
            dv = (v_p - v_obs) / scale_px
            wt = w_px * math.sqrt(max(0.15, float(conf)))
            res.append(wt * du)
            res.append(wt * dv)
            px_errs_norm.append(math.hypot(du, dv))

        if use_endpoint and dt_flight is not None:
            rx = float(np.interp(float(dt_flight), t_arr, s_arr))
            rz = float(np.interp(float(dt_flight), t_arr, z_arr))
            res.append(w_end * (rx - d_eff))
            if rz < z_lo:
                res.append(w_end * (rz - z_lo))
            elif rz > z_hi:
                res.append(w_end * (rz - z_hi))
            else:
                res.append(0.0)
            res.append(0.16 * (rz - z_end))

        if x_net_m is not None and z_net is not None and (not use_endpoint or min(x_net_m, d_eff - x_net_m) > 0.85):
            if z_net < 1.44:
                res.append((1.44 - z_net) * 0.9)
            else:
                res.append(0.0)

        # Gentle launch-angle & azimuth regularization
        res.append(0.015 * (th_deg - theta_nom))
        if fit_azimuth:
            res.append(0.012 * psi_off_deg)
        med_err = float(np.median(px_errs_norm)) if px_errs_norm else 9.9
        return np.array(res, dtype=np.float64), med_err, z_net

    # Coarse grid warm-start
    v_grid = np.linspace(8.0, 125.0, 11)
    th_grid = np.linspace(theta_min, theta_max, 7)
    best_cost = float("inf")
    best_init = (28.0, theta_nom)
    for v_c in v_grid:
        for th_c in th_grid:
            r_c, _, _ = _eval_residuals(float(v_c), float(th_c), 0.0, 0.0, step_s=0.015)
            cost = float(np.sum(r_c * r_c))
            if cost < best_cost:
                best_cost = cost
                best_init = (float(v_c), float(th_c))

    tag = shot_label or shot_type
    try:
        if fit_azimuth:
            sol = least_squares(
                lambda p: _eval_residuals(float(p[0]), float(p[1]), float(p[2]), float(p[3]), step_s=0.006)[0],
                x0=np.array([best_init[0], best_init[1], 0.0, 0.0], dtype=np.float64),
                bounds=(
                    np.array([4.0, theta_min, -0.045, -psi_bound_deg]),
                    np.array([145.0, theta_max, 0.045, psi_bound_deg]),
                ),
                max_nfev=60,
                ftol=1e-4,
                xtol=1e-4,
            )
            v0_opt, th_opt, t_off_opt, psi_off_opt = (float(sol.x[0]), float(sol.x[1]), float(sol.x[2]), float(sol.x[3]))
        else:
            sol = least_squares(
                lambda p: _eval_residuals(float(p[0]), float(p[1]), float(p[2]), 0.0, step_s=0.006)[0],
                x0=np.array([best_init[0], best_init[1], 0.0], dtype=np.float64),
                bounds=(
                    np.array([4.0, theta_min, -0.045]),
                    np.array([145.0, theta_max, 0.045]),
                ),
                max_nfev=45,
                ftol=1e-4,
                xtol=1e-4,
            )
            v0_opt, th_opt, t_off_opt, psi_off_opt = (float(sol.x[0]), float(sol.x[1]), float(sol.x[2]), 0.0)
    except Exception as exc:
        print(f"[FeatherIQ] Tracked ODE fallback ({tag}, n={len(obs)}): solver_error ({exc})", flush=True)
        return None, "unavailable"

    _, med_err_norm, z_net_f = _eval_residuals(v0_opt, th_opt, t_off_opt, psi_off_opt, step_s=0.005)
    speed_kmh = v0_opt * 3.6
    z_net_s = f"{z_net_f:.2f}m" if z_net_f is not None else "n/a"

    if not math.isfinite(med_err_norm) or med_err_norm > 1.45:
        print(
            f"[FeatherIQ] Tracked ODE fallback ({tag}, n={len(obs)}): med_err "
            f"(v0={speed_kmh:.1f} km/h, med_err={med_err_norm:.2f}, z_net={z_net_s})",
            flush=True,
        )
        return None, "unavailable"

    net_floor = 1.32 if shot_type in ("Smash", "Drive") else 1.38
    if (
        x_net_m is not None
        and z_net_f is not None
        and (not use_endpoint or min(x_net_m, d_eff - x_net_m) > 1.0)
        and z_net_f < net_floor
    ):
        print(
            f"[FeatherIQ] Tracked ODE fallback ({tag}, n={len(obs)}): z_net "
            f"(v0={speed_kmh:.1f} km/h, med_err={med_err_norm:.2f}, z_net={z_net_s} < {net_floor:.2f}m)",
            flush=True,
        )
        return None, "unavailable"

    if not (15.0 <= speed_kmh <= 500.0):
        print(
            f"[FeatherIQ] Tracked ODE fallback ({tag}, n={len(obs)}): speed_oob "
            f"(v0={speed_kmh:.1f} km/h, med_err={med_err_norm:.2f}, z_net={z_net_s})",
            flush=True,
        )
        return None, "unavailable"
    # Sanity ceiling for low-energy strokes when parallax is weak
    if shot_type in ("Net", "Serve") and speed_kmh > 190.0:
        print(
            f"[FeatherIQ] Tracked ODE fallback ({tag}, n={len(obs)}): type_cap "
            f"(v0={speed_kmh:.1f} km/h, med_err={med_err_norm:.2f}, z_net={z_net_s})",
            flush=True,
        )
        return None, "unavailable"
    if shot_type == "Lift" and speed_kmh > 240.0:
        print(
            f"[FeatherIQ] Tracked ODE fallback ({tag}, n={len(obs)}): type_cap "
            f"(v0={speed_kmh:.1f} km/h, med_err={med_err_norm:.2f}, z_net={z_net_s})",
            flush=True,
        )
        return None, "unavailable"

    return round(speed_kmh, 1), "tracked_drag_ode"
