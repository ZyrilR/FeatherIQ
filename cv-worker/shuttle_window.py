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

# Physically valid off-racket launch speed envelopes (km/h) per shot type
SHOT_SPEED_BOUNDS_KMH: Dict[str, Tuple[float, float]] = {
    "Serve": (25.0, 145.0),
    "Net": (18.0, 95.0),
    "Drop": (45.0, 210.0),
    "Drive": (65.0, 320.0),
    "Lift": (70.0, 250.0),
    "Clear": (95.0, 310.0),
    "Smash": (95.0, 460.0),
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
        return self.infer_rgb_512_sequence(rgb_list, median_rgb_512, mask_512, orig_w, orig_h, thresh_u8=thresh_u8)

    def infer_rgb_512_sequence(
        self,
        rgb_list: List[np.ndarray],
        median_rgb_512: np.ndarray,
        mask_512: np.ndarray,
        orig_w: int,
        orig_h: int,
        thresh_u8: int = 36,
    ) -> List[List[Tuple[float, float, float]]]:
        n = len(rgb_list)
        if n == 0:
            return []
        w_scaler = float(orig_w) / float(TRACKNET_WIDTH)
        h_scaler = float(orig_h) / float(TRACKNET_HEIGHT)
        median_chw = np.moveaxis(median_rgb_512, -1, 0)

        acc_hm = [np.zeros((TRACKNET_HEIGHT, TRACKNET_WIDTH), dtype=np.float32) for _ in range(n)]
        acc_wt = np.zeros(n, dtype=np.float32)

        stride = max(1, self.seq_len // 2)
        starts = list(range(0, max(1, n - self.seq_len + 1), stride))
        if n > self.seq_len and starts[-1] + self.seq_len < n:
            starts.append(n - self.seq_len)

        batch_sz = 8 if self.device.type == "cuda" else 1
        with torch.no_grad():
            for b_i in range(0, len(starts), batch_sz):
                batch_starts = starts[b_i : b_i + batch_sz]
                batch_arrs: List[np.ndarray] = []
                batch_meta: List[Tuple[int, List[int]]] = []
                for st in batch_starts:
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

                    batch_arrs.append((np.concatenate(planes, axis=0) / 255.0).astype(np.float32))
                    batch_meta.append((st, chunk_indices))

                tensor = torch.from_numpy(np.stack(batch_arrs, axis=0)).to(self.device)
                with torch.amp.autocast(
                    "cuda",
                    dtype=torch.float16,
                    enabled=(self.device.type == "cuda"),
                ):
                    preds_batch = self.model(tensor).float().detach().cpu().numpy()

                for b_k, (st, chunk_indices) in enumerate(batch_meta):
                    preds = preds_batch[b_k]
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

        # Exclude full padded player boxes so swinging rackets, arms, and white shoes never fake shuttle blobs
        if player_boxes_per_frame and i < len(player_boxes_per_frame):
            for x1, y1, x2, y2 in player_boxes_per_frame[i]:
                bw = max(4.0, float(x2) - float(x1))
                bh = max(8.0, float(y2) - float(y1))
                ix0 = max(0, min(fw - 1, int(round(x1 - 0.12 * bw))))
                ix1 = max(ix0, min(fw, int(round(x2 + 0.12 * bw))))
                iy0 = max(0, min(fh - 1, int(round(y1 - 0.08 * bh))))
                iy1 = max(iy0, min(fh, int(round(y2 + 0.05 * bh))))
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


def _side_of_slot(slot: str, match_format: str) -> str:
    if match_format == "singles":
        return "near" if slot == "P1" else "far"
    return "near" if slot in ("P1", "P2") else "far"


def extract_shuttle_turnaround_events(
    detections_by_frame: Dict[int, List[Tuple[float, float, float]]],
    player_tracks: Optional[List[Dict[str, Dict]]],
    H_inv_list: List[np.ndarray],
    fps: float,
    orig_w: int,
    orig_h: int,
    match_format: str = "doubles",
    min_conf: float = 0.45,
) -> Dict:
    """
    Link active-court TrackNetV3 shuttle detections across the full clip and extract:
      - `turnarounds`: velocity/direction reversal timestamps with court side & nearest player
      - `active_rally_bounds`: (first_moving_t, last_moving_t) from verified moving arcs
      - `moving_times`: sorted timestamps of verified moving shuttle detections
      - `track_points`: linked [(frame_idx, t_sec, u_px, v_px, conf), ...]
    """
    fps_safe = max(1.0, float(fps))
    empty = {
        "turnarounds": [],
        "active_rally_bounds": None,
        "moving_times": [],
        "track_points": [],
    }
    if not detections_by_frame:
        return empty

    # 1) Greedy kinematic continuity linking across sampled frames (high-conf only)
    sorted_frames = sorted(detections_by_frame.keys())
    max_speed_px_s = max(1400.0, 2.6 * float(max(orig_w, orig_h)))
    linked: List[Tuple[int, float, float, float, float]] = []  # (f, t, u, v, conf)

    for f_i in sorted_frames:
        cands = [c for c in (detections_by_frame.get(f_i) or []) if float(c[2]) >= float(min_conf)]
        if not cands:
            continue
        t_cur = float(f_i) / fps_safe
        if not linked:
            best = max(cands, key=lambda c: c[2])
            linked.append((f_i, t_cur, float(best[0]), float(best[1]), float(best[2])))
            continue

        pf, pt, pu, pv, _ = linked[-1]
        dt = t_cur - pt
        if dt <= 1e-4:
            continue
        if dt > 0.28:
            # New segment after occlusion/gap: pick highest confidence candidate
            best = max(cands, key=lambda c: c[2])
            linked.append((f_i, t_cur, float(best[0]), float(best[1]), float(best[2])))
            continue

        max_step = max(80.0, max_speed_px_s * dt)
        # Predict position from previous velocity if available
        pred_u, pred_v = pu, pv
        if len(linked) >= 2 and (pt - linked[-2][1]) <= 0.20:
            dt_p = max(1e-3, pt - linked[-2][1])
            pred_u = pu + ((pu - linked[-2][2]) / dt_p) * dt
            pred_v = pv + ((pv - linked[-2][3]) / dt_p) * dt

        best_c = None
        best_cost = float("inf")
        for cx, cy, cf in cands:
            step = math.hypot(cx - pu, cy - pv)
            if step > max_step:
                continue
            pred_err = math.hypot(cx - pred_u, cy - pred_v)
            cost = 0.65 * pred_err + 0.35 * step - 60.0 * float(cf)
            if cost < best_cost:
                best_cost = cost
                best_c = (cx, cy, cf)

        if best_c is not None:
            linked.append((f_i, t_cur, float(best_c[0]), float(best_c[1]), float(best_c[2])))
        elif dt >= 0.14:
            best = max(cands, key=lambda c: c[2])
            linked.append((f_i, t_cur, float(best[0]), float(best[1]), float(best[2])))

    if len(linked) < 3:
        return empty

    # 2) Segment into continuous flight arcs (dt <= 0.25s) and filter out stationary/stuck noise
    segments: List[List[Tuple[int, float, float, float, float]]] = []
    cur_seg = [linked[0]]
    for pt_cur in linked[1:]:
        if (pt_cur[1] - cur_seg[-1][1]) <= 0.25:
            cur_seg.append(pt_cur)
        else:
            segments.append(cur_seg)
            cur_seg = [pt_cur]
    segments.append(cur_seg)

    moving_pts: List[Tuple[int, float, float, float, float]] = []
    moving_segments: List[List[Tuple[int, float, float, float, float]]] = []
    for seg in segments:
        if len(seg) < 3:
            continue
        # Reject static blobs whose total bounding span is tiny
        us = [p[2] for p in seg]
        vs = [p[3] for p in seg]
        span = math.hypot(max(us) - min(us), max(vs) - min(vs))
        if span < 24.0:
            continue
        moving_segments.append(seg)
        moving_pts.extend(seg)

    if not moving_pts:
        return empty

    moving_times = sorted(p[1] for p in moving_pts)
    active_bounds = (round(moving_times[0], 3), round(moving_times[-1], 3))

    def _nearest_player_and_side(f_idx: int, u_px: float, v_px: float) -> Tuple[Optional[str], str, float]:
        best_lbl: Optional[str] = None
        best_norm_d = float("inf")
        if player_tracks and 0 <= f_idx < len(player_tracks):
            pdata = player_tracks[f_idx]
            for lbl, d in pdata.items():
                bb = d.get("bbox")
                if isinstance(bb, (list, tuple)) and len(bb) == 4:
                    x1, y1, x2, y2 = float(bb[0]), float(bb[1]), float(bb[2]), float(bb[3])
                    bh = max(40.0, y2 - y1)
                    cx = 0.5 * (x1 + x2)
                    # Full vertical racket-reach segment so overhead contacts are not penalized
                    cy = max(y1 - 0.35 * bh, min(y1 + 0.65 * bh, v_px))
                else:
                    hp = d.get("head_px") or d.get("foot_px")
                    if hp is None:
                        continue
                    cx, cy = float(hp[0]), float(hp[1])
                    bh = 120.0
                nd = math.hypot(u_px - cx, v_px - cy) / bh
                if nd < best_norm_d:
                    best_norm_d = nd
                    best_lbl = lbl

        if best_lbl is not None and best_norm_d <= 2.35:
            return best_lbl, _side_of_slot(best_lbl, match_format), best_norm_d

        # Geometric fallback via net floor line
        y_net_px = 0.52 * float(orig_h)
        if H_inv_list:
            H_inv_f = H_inv_list[min(max(0, f_idx), len(H_inv_list) - 1)]
            np_pt = _project_ground_to_image(H_inv_f, COURT_WIDTH_M * 0.5, NET_Y_M)
            if np_pt is not None:
                y_net_px = float(np_pt[1])
        side_geo = "far" if v_px <= (y_net_px + 20.0) else "near"
        return (best_lbl if best_norm_d <= 3.5 else None), side_geo, best_norm_d

    # 3) Detect direction reversals & launch kinks inside moving flight segments
    raw_events: List[Dict] = []
    for seg_idx, seg in enumerate(moving_segments):
        n_s = len(seg)
        # Segment start after a >= 0.25s pause with fast initial launch
        if seg_idx == 0 or (seg[0][1] - moving_segments[seg_idx - 1][-1][1]) >= 0.25:
            if n_s >= 3:
                dt0 = max(1e-3, seg[2][1] - seg[0][1])
                sp0 = math.hypot(seg[2][2] - seg[0][2], seg[2][3] - seg[0][3]) / dt0
                if sp0 >= 140.0:
                    vy_out0 = (seg[2][3] - seg[0][3]) / dt0
                    lbl0, side0, nd0 = _nearest_player_and_side(seg[0][0], seg[0][2], seg[0][3])
                    raw_events.append(
                        {
                            "t_sec": round(seg[0][1], 3),
                            "frame": int(seg[0][0]),
                            "u_px": round(seg[0][2], 1),
                            "v_px": round(seg[0][3], 1),
                            "side": side0,
                            "nearest_player": lbl0,
                            "player_norm_d": round(nd0, 3) if math.isfinite(nd0) else 9.9,
                            "angle_deg": 180.0,
                            "vy_in": 0.0,
                            "vy_out": round(vy_out0, 1),
                            "sp_in": 0.0,
                            "sp_out": round(sp0, 1),
                            "is_launch_start": True,
                            "conf": round(seg[0][4], 3),
                            "score": 1.6 + min(1.5, sp0 / 400.0),
                        }
                    )

        for k in range(1, n_s - 1):
            k_prev = max(0, k - 2)
            k_next = min(n_s - 1, k + 2)
            dt_in = seg[k][1] - seg[k_prev][1]
            dt_out = seg[k_next][1] - seg[k][1]
            if dt_in <= 1e-3 or dt_out <= 1e-3 or dt_in > 0.30 or dt_out > 0.30:
                continue
            vx_in = (seg[k][2] - seg[k_prev][2]) / dt_in
            vy_in = (seg[k][3] - seg[k_prev][3]) / dt_in
            vx_out = (seg[k_next][2] - seg[k][2]) / dt_out
            vy_out = (seg[k_next][3] - seg[k][3]) / dt_out
            sp_in = math.hypot(vx_in, vy_in)
            sp_out = math.hypot(vx_out, vy_out)
            if sp_in < 38.0 or sp_out < 50.0:
                continue

            cos_ang = max(-1.0, min(1.0, (vx_in * vx_out + vy_in * vy_out) / (sp_in * sp_out)))
            ang_deg = math.degrees(math.acos(cos_ang))
            upward_kink = (vy_in > 25.0 and vy_out < -65.0)
            sharp_reversal = (ang_deg >= 72.0)
            speed_burst = (ang_deg >= 42.0 and sp_out >= 1.9 * sp_in and sp_out >= 180.0)
            if not (sharp_reversal or upward_kink or speed_burst):
                continue

            lbl_k, side_k, norm_d_k = _nearest_player_and_side(seg[k][0], seg[k][2], seg[k][3])
            # Reject mid-air parabolic gravity apexes far from any player
            is_gravity_apex = (
                vy_in < -15.0
                and vy_out > 15.0
                and sp_out < 1.65 * sp_in
                and norm_d_k > 1.10
            )
            if is_gravity_apex:
                continue

            score_k = (ang_deg / 90.0) + (0.6 if upward_kink else 0.0) + min(1.0, sp_out / 500.0)
            raw_events.append(
                {
                    "t_sec": round(seg[k][1], 3),
                    "frame": int(seg[k][0]),
                    "u_px": round(seg[k][2], 1),
                    "v_px": round(seg[k][3], 1),
                    "side": side_k,
                    "nearest_player": lbl_k,
                    "player_norm_d": round(norm_d_k, 3) if math.isfinite(norm_d_k) else 9.9,
                    "angle_deg": round(ang_deg, 1),
                    "vy_in": round(vy_in, 1),
                    "vy_out": round(vy_out, 1),
                    "sp_in": round(sp_in, 1),
                    "sp_out": round(sp_out, 1),
                    "is_launch_start": False,
                    "conf": round(seg[k][4], 3),
                    "score": score_k,
                }
            )

    # 4) Refractory non-maximum suppression (keep sharpest reversal inside 0.26s)
    raw_events.sort(key=lambda e: e["score"], reverse=True)
    kept_events: List[Dict] = []
    for ev in raw_events:
        if any(abs(ev["t_sec"] - ke["t_sec"]) < 0.26 for ke in kept_events):
            continue
        ev_clean = {k: v for k, v in ev.items() if k != "score"}
        kept_events.append(ev_clean)
    kept_events.sort(key=lambda e: e["t_sec"])

    return {
        "turnarounds": kept_events,
        "active_rally_bounds": active_bounds,
        "moving_times": moving_times,
        "track_points": moving_pts,
    }


def track_shuttle_full_clip(
    video_path: Path,
    player_tracks: List[Dict[str, Dict]],
    H_inv_list: List[np.ndarray],
    fps: float,
    total_frames: int,
    orig_w: int,
    orig_h: int,
    match_format: str = "doubles",
    f_px: Optional[float] = None,
    z_far_m: Optional[float] = None,
    weights_path: Optional[Path] = None,
    target_fps: float = 30.0,
    force_cpu: bool = False,
) -> Optional[Dict]:
    """
    Run full-clip active-court masked TrackNetV3 (CUDA only by default, ~2-4s on T4)
    before Gemini shot classification to extract shuttle direction reversals, active
    rally start/end bounds, and cached per-frame shuttle candidates reused by the speed ODE.
    """
    if total_frames <= 0 or not H_inv_list:
        return None
    if not force_cpu and not torch.cuda.is_available():
        return None

    w_path = ensure_tracknet_weights(weights_path)
    if w_path is None:
        return None
    try:
        runner = _TrackNetWindowRunner(w_path)
    except Exception as exc:
        print(f"[FeatherIQ] Warning: Full-clip TrackNetV3 init failed ({exc}); skipping.", flush=True)
        return None

    fps_safe = max(1.0, float(fps))
    duration_sec = float(total_frames) / fps_safe
    eff_target_fps = float(target_fps) if duration_sec <= 45.0 else min(float(target_fps), 20.0)
    step = max(1, int(round(fps_safe / max(10.0, eff_target_fps))))
    med_bgr, med_gray = _estimate_median_background(video_path, total_frames, max_samples=15)
    if med_bgr is None or med_gray is None:
        return None

    med_rgb_512 = cv2.resize(
        cv2.cvtColor(med_bgr, cv2.COLOR_BGR2RGB),
        (TRACKNET_WIDTH, TRACKNET_HEIGHT),
        interpolation=cv2.INTER_AREA,
    ).astype(np.float32)

    static_mask = build_active_court_airspace_mask(H_inv_list[0], orig_w, orig_h, f_px=f_px, z_far_m=z_far_m)
    is_static_cam = all(np.array_equal(H_inv_list[0], H_i) for H_i in H_inv_list[:: max(1, len(H_inv_list) // 16)])

    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        return None

    sampled_indices: List[int] = []
    sampled_rgb_512: List[np.ndarray] = []
    m_union = static_mask.copy() if is_static_cam else np.zeros_like(static_mask)
    try:
        f_idx = 0
        while f_idx < total_frames:
            ok, fr = cap.read()
            if not ok or fr is None:
                break
            if f_idx % step == 0:
                sampled_indices.append(f_idx)
                sampled_rgb_512.append(
                    cv2.resize(
                        cv2.cvtColor(fr, cv2.COLOR_BGR2RGB),
                        (TRACKNET_WIDTH, TRACKNET_HEIGHT),
                        interpolation=cv2.INTER_AREA,
                    )
                )
                if not is_static_cam:
                    H_inv_f = H_inv_list[min(f_idx, len(H_inv_list) - 1)]
                    m_f = build_active_court_airspace_mask(H_inv_f, orig_w, orig_h, f_px=f_px, z_far_m=z_far_m)
                    m_union = cv2.bitwise_or(m_union, m_f)
            f_idx += 1
    finally:
        cap.release()

    if len(sampled_rgb_512) < 4:
        return None

    mask_512 = cv2.resize(m_union, (TRACKNET_WIDTH, TRACKNET_HEIGHT), interpolation=cv2.INTER_NEAREST)
    raw_cands = runner.infer_rgb_512_sequence(sampled_rgb_512, med_rgb_512, mask_512, orig_w, orig_h)
    del runner
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    # Global static-hotspot suppression (> 12% of sampled frames in any 12px cell)
    grid_counts: Dict[Tuple[int, int], int] = {}
    for c_list in raw_cands:
        seen_cells: set[Tuple[int, int]] = set()
        for cx, cy, _ in c_list:
            cell = (int(cx // 12.0), int(cy // 12.0))
            if cell not in seen_cells:
                grid_counts[cell] = grid_counts.get(cell, 0) + 1
                seen_cells.add(cell)

    hs_thresh = max(8, int(round(0.12 * len(raw_cands))))
    hotspot_pts = [((gx + 0.5) * 12.0, (gy + 0.5) * 12.0) for (gx, gy), cnt in grid_counts.items() if cnt >= hs_thresh]
    cleaned_cands = _suppress_static_hotspots(raw_cands, hotspot_pts, radius_px=12.0)

    per_frame_cands: Dict[int, List[Tuple[float, float, float]]] = {}
    non_empty = 0
    for f_i, c_list in zip(sampled_indices, cleaned_cands):
        per_frame_cands[f_i] = c_list
        if c_list:
            non_empty += 1

    ev_info = extract_shuttle_turnaround_events(
        detections_by_frame=per_frame_cands,
        player_tracks=player_tracks,
        H_inv_list=H_inv_list,
        fps=fps_safe,
        orig_w=orig_w,
        orig_h=orig_h,
        match_format=match_format,
    )
    det_pct = 100.0 * non_empty / max(1, len(sampled_indices))
    bounds_str = (
        f"{ev_info['active_rally_bounds'][0]:.2f}s..{ev_info['active_rally_bounds'][1]:.2f}s"
        if ev_info["active_rally_bounds"]
        else "none"
    )
    print(
        f"[FeatherIQ] Full-clip TrackNetV3: {len(sampled_indices)} frames @ ~{fps_safe / step:.1f} Hz, "
        f"det={det_pct:.1f}%, hotspots_suppressed={len(hotspot_pts)}, "
        f"turnarounds={len(ev_info['turnarounds'])}, active_span={bounds_str}",
        flush=True,
    )
    return {
        "per_frame_cands": per_frame_cands,
        "sampled_indices": sampled_indices,
        "step": step,
        "med_bgr": med_bgr,
        "med_gray": med_gray,
        "hotspot_pts": hotspot_pts,
        **ev_info,
    }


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
    precomputed_tracknet: Optional[Dict] = None,
) -> List[Dict]:
    """
    Track the shuttlecock inside short post-hit windows [t_hit - 0.03s, min(t_hit + 0.70s, t_next + 0.02s)]
    masked to the calibrated active-court ROI. Reuses full-clip TrackNetV3 detections when provided
    so TrackNetV3 never runs twice. Returns one dict per shot:
      {"obs": [(t_rel_s, u_px, v_px, conf), ...], "source": "tracknet"|"motion_blob"|"none", "wrist_px": ...}
    """
    n_shots = len(shots_raw)
    empty_out = [{"obs": [], "source": "none", "wrist_px": None} for _ in range(n_shots)]
    if n_shots == 0 or total_frames <= 0 or not H_inv_list:
        return empty_out

    fps_safe = max(1.0, float(fps))
    pre_cands_map: Optional[Dict[int, List[Tuple[float, float, float]]]] = None
    if isinstance(precomputed_tracknet, dict) and isinstance(precomputed_tracknet.get("per_frame_cands"), dict):
        pre_cands_map = precomputed_tracknet["per_frame_cands"]
        med_bgr = precomputed_tracknet.get("med_bgr")
        med_gray = precomputed_tracknet.get("med_gray")
    else:
        med_bgr, med_gray = None, None

    if med_bgr is None or med_gray is None:
        med_bgr, med_gray = _estimate_median_background(video_path, total_frames, max_samples=15)
    if med_bgr is None or med_gray is None:
        return empty_out

    runner: Optional[_TrackNetWindowRunner] = None
    if use_tracknet and pre_cands_map is None:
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
            t_end = t_hit + 0.70
            if i + 1 < n_shots:
                t_next = float(shots_raw[i + 1].get("timestamp_sec", t_end))
                t_end = min(t_end, max(t_hit + 0.16, t_next + 0.02))
            f_lo = max(0, int(math.floor((t_hit - 0.03) * fps_safe)))
            f_hi = min(total_frames - 1, int(math.ceil(t_end * fps_safe)))
            if f_hi - f_lo < 2:
                raw_window_data.append({"skip": True})
                continue

            # Resolve release anchor (prefer pose wrist_px near t_hit)
            hit_f = max(0, min(max(0, total_frames - 1), int(round(t_hit * fps_safe))))
            hitter = str(s.get("player_label", "P1"))
            wrist_px: Optional[Tuple[float, float]] = None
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
                    wrist_px = (float(wp[0]), float(wp[1]))

            release_px = wrist_px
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

            # Fast path: slice directly from precomputed full-clip TrackNetV3 detections
            if pre_cands_map is not None:
                tn_rel_times: List[float] = []
                tn_cands_slice: List[List[Tuple[float, float, float]]] = []
                for f_i in range(f_lo, f_hi + 1):
                    if f_i in pre_cands_map:
                        tn_rel_times.append((float(f_i) / fps_safe) - t_hit)
                        tn_cands_slice.append(pre_cands_map[f_i])
                if len(tn_cands_slice) >= 3:
                    pre_obs = _select_post_hit_tracklet(
                        tn_cands_slice, tn_rel_times, release_px, exp_dir, ppm_x_ref, min_points=3
                    )
                    if len(pre_obs) >= 3:
                        raw_window_data.append(
                            {
                                "skip": False,
                                "precomputed_obs": pre_obs,
                                "wrist_px": wrist_px,
                            }
                        )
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
                    "wrist_px": wrist_px,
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
            results.append({"obs": [], "source": "none", "wrist_px": None})
            continue

        if wd.get("precomputed_obs"):
            tn_hits += 1
            results.append(
                {
                    "obs": wd["precomputed_obs"],
                    "source": "tracknet",
                    "wrist_px": wd.get("wrist_px"),
                }
            )
            continue

        obs: List[Tuple[float, float, float, float]] = []
        source = "none"
        if wd.get("tn_cands") is not None:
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
                mb_cands, wd["rel_times"], wd["release_px"], wd["exp_dir"], wd["ppm_x_ref"], min_points=4
            )
            if len(mb_obs) >= 4:
                obs = mb_obs
                source = "motion_blob"
                mb_hits += 1

        results.append({"obs": obs, "source": source, "wrist_px": wd.get("wrist_px")})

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


def infer_shuttle_release_side(
    obs: List[Tuple[float, float, float, float]],
    player_tracks: Optional[List[Dict[str, Dict]]],
    hit_frame: int,
    match_format: str = "doubles",
) -> Tuple[Optional[str], Optional[str], float]:
    """
    Infer which side ("near" | "far") and closest player released the shuttle using the
    earliest post-hit shuttle observation(s) (t_rel <= 0.12s) compared against each
    player's height-normalized upper-body/racket center.
    Returns (side_or_None, best_player_or_None, confidence_0_to_1).
    """
    if not obs or not player_tracks:
        return None, None, 0.0
    early = [o for o in obs if -0.04 <= float(o[0]) <= 0.12]
    if not early:
        return None, None, 0.0
    u0 = float(early[0][1])
    v0 = float(early[0][2])

    f_idx = max(0, min(len(player_tracks) - 1, int(hit_frame)))
    pdata = player_tracks[f_idx]
    if not isinstance(pdata, dict) or not pdata:
        return None, None, 0.0

    def _slot_side(lbl: str) -> str:
        ul = lbl.upper()
        if match_format == "singles":
            return "near" if ul == "P1" else "far"
        return "near" if ul in ("P1", "P2") else "far"

    best_by_side: Dict[str, Tuple[float, str]] = {}
    for lbl, d in pdata.items():
        if not isinstance(d, dict):
            continue
        bb = d.get("bbox")
        if isinstance(bb, (list, tuple)) and len(bb) == 4:
            x1, y1, x2, y2 = float(bb[0]), float(bb[1]), float(bb[2]), float(bb[3])
            bh = max(24.0, y2 - y1)
            # Full vertical racket-reach segment so overhead hits on near players aren't penalized
            cx = 0.5 * (x1 + x2)
            cy = max(y1 - 0.35 * bh, min(y1 + 0.65 * bh, v0))
        else:
            fp = d.get("foot_px")
            hp = d.get("head_px")
            if fp is None:
                continue
            hx = float(hp[0]) if hp is not None else float(fp[0])
            hy = float(hp[1]) if hp is not None else float(fp[1]) - 90.0
            bh = max(24.0, float(fp[1]) - hy)
            cx = hx
            cy = max(hy - 0.35 * bh, min(hy + 0.65 * bh, v0))

        norm_d = math.hypot(u0 - cx, v0 - cy) / bh
        sd = _slot_side(lbl)
        if sd not in best_by_side or norm_d < best_by_side[sd][0]:
            best_by_side[sd] = (norm_d, lbl.upper())

    if "near" not in best_by_side or "far" not in best_by_side:
        return None, None, 0.0

    d_near, lbl_near = best_by_side["near"]
    d_far, lbl_far = best_by_side["far"]
    if d_near < d_far:
        best_sd, best_lbl, d_win, d_lose = "near", lbl_near, d_near, d_far
    else:
        best_sd, best_lbl, d_win, d_lose = "far", lbl_far, d_far, d_near

    # Require shuttle to start reasonably close to winning player AND clearly closer than opposite side
    if d_win > 1.35 or (d_lose - d_win) < 0.45 or (d_lose / max(0.15, d_win)) < 1.45:
        return None, None, 0.0

    conf = min(1.0, max(0.2, (d_lose - d_win) / 1.5))
    return best_sd, best_lbl, round(conf, 3)


def infer_shuttle_flight_side(
    obs: List[Tuple[float, float, float, float]],
    player_tracks: Optional[List[Dict[str, Dict]]],
    hit_frame: int,
    end_frame: Optional[int] = None,
    H_inv: Optional[np.ndarray] = None,
    match_format: str = "doubles",
    fps: float = 30.0,
) -> Tuple[Optional[str], float]:
    """
    Infer which side ("near" | "far") struck the shuttle from post-hit flight direction
    and start-to-end proximity shifts relative to tracked players.
    Returns (side_or_None, confidence_0_to_1).
    """
    if not obs or not player_tracks:
        return None, 0.0
    pts = sorted(
        [(float(o[0]), float(o[1]), float(o[2]), float(o[3])) for o in obs if float(o[0]) >= -0.04],
        key=lambda p: p[0],
    )
    if len(pts) < 3:
        return None, 0.0
    dt_span = pts[-1][0] - pts[0][0]
    if dt_span < 0.08:
        return None, 0.0

    u_s = float(np.median([p[1] for p in pts[:2]]))
    v_s = float(np.median([p[2] for p in pts[:2]]))
    u_e = float(np.median([p[1] for p in pts[-2:]]))
    v_e = float(np.median([p[2] for p in pts[-2:]]))

    n_tr = len(player_tracks)
    f_start = max(0, min(n_tr - 1, int(hit_frame)))
    if end_frame is not None:
        f_end = max(0, min(n_tr - 1, int(end_frame)))
    else:
        f_end = max(0, min(n_tr - 1, int(round(hit_frame + pts[-1][0] * max(1.0, float(fps))))))

    def _slot_side(lbl: str) -> str:
        ul = lbl.upper()
        if match_format == "singles":
            return "near" if ul == "P1" else "far"
        return "near" if ul in ("P1", "P2") else "far"

    def _side_dists_and_feet(
        f_idx: int, u_px: float, v_px: float
    ) -> Optional[Tuple[float, float, List[float], List[float]]]:
        pdata = player_tracks[f_idx]
        if not isinstance(pdata, dict) or not pdata:
            return None
        d_near = float("inf")
        d_far = float("inf")
        near_fy: List[float] = []
        far_fy: List[float] = []
        for lbl, d in pdata.items():
            if not isinstance(d, dict):
                continue
            bb = d.get("bbox")
            if isinstance(bb, (list, tuple)) and len(bb) == 4:
                x1, y1, x2, y2 = float(bb[0]), float(bb[1]), float(bb[2]), float(bb[3])
                bh = max(24.0, y2 - y1)
                cx = 0.5 * (x1 + x2)
                cy = max(y1 - 0.35 * bh, min(y1 + 0.65 * bh, v_px))
                fy = y2
            else:
                fp = d.get("foot_px")
                hp = d.get("head_px")
                if fp is None:
                    continue
                hx = float(hp[0]) if hp is not None else float(fp[0])
                hy = float(hp[1]) if hp is not None else float(fp[1]) - 90.0
                fy = float(fp[1])
                bh = max(24.0, fy - hy)
                cx = hx
                cy = max(hy - 0.35 * bh, min(hy + 0.65 * bh, v_px))
            nd = math.hypot(u_px - cx, v_px - cy) / bh
            sd = _slot_side(lbl)
            if sd == "near":
                near_fy.append(fy)
                if nd < d_near:
                    d_near = nd
            else:
                far_fy.append(fy)
                if nd < d_far:
                    d_far = nd
        if not near_fy or not far_fy:
            return None
        return d_near, d_far, near_fy, far_fy

    res_s = _side_dists_and_feet(f_start, u_s, v_s)
    res_e = _side_dists_and_feet(f_end, u_e, v_e)
    if res_s is None or res_e is None:
        return None, 0.0

    d_near_s, d_far_s, near_fy_s, far_fy_s = res_s
    d_near_e, d_far_e, _, _ = res_e

    # Adjacent-court guard: ignore arcs that stay far from all on-court players
    if min(d_near_s, d_far_s) > 1.85 and min(d_near_e, d_far_e) > 1.85:
        return None, 0.0

    y_near_foot = float(np.median(near_fy_s))
    y_far_foot = float(np.median(far_fy_s))
    court_span_y = max(60.0, y_near_foot - y_far_foot)

    y_net_px = 0.5 * (y_near_foot + y_far_foot)
    if H_inv is not None:
        net_pt = _project_ground_to_image(H_inv, COURT_WIDTH_M * 0.5, NET_Y_M)
        if net_pt is not None and math.isfinite(net_pt[1]):
            y_net_px = float(net_pt[1])

    dv = v_e - v_s
    dv_norm = dv / court_span_y
    min_dv = max(20.0, 0.14 * court_span_y)

    # Rule F1: Downward flight toward near court -> hitter was "far"
    if (
        dv >= min_dv
        and v_e >= y_far_foot + 0.10 * court_span_y
        and (d_near_e < d_near_s - 0.12 or d_far_e > d_far_s + 0.12 or v_e >= y_net_px)
        and not (d_near_s < 0.70 and d_far_s > 1.80 and v_s >= y_net_px)
    ):
        conf = min(1.0, max(0.35, 0.45 + 0.55 * min(1.0, abs(dv_norm) / 0.65)))
        if d_near_e < d_near_s - 0.15 and d_far_e > d_far_s + 0.15:
            conf = min(1.0, conf + 0.15)
        return "far", round(conf, 3)

    # Rule F2: Upward flight toward far court -> hitter was "near" (guards far-court Lift/Clear)
    if dv <= -min_dv and (
        (d_far_e < d_far_s - 0.15 and d_near_e > d_near_s + 0.10)
        or (
            v_s >= y_net_px - 0.05 * court_span_y
            and d_near_s <= d_far_s + 0.30
            and d_near_e > d_near_s + 0.20
        )
    ):
        conf = min(1.0, max(0.35, 0.45 + 0.55 * min(1.0, abs(dv_norm) / 0.65)))
        if d_far_e < d_far_s - 0.35:
            conf = min(1.0, conf + 0.15)
        return "near", round(conf, 3)

    # Rule F3: Approach/departure proximity shift for flat/steep cross-court arcs
    if dt_span >= 0.14:
        if d_far_e <= 1.15 and (d_far_s - d_far_e) >= 0.45 and (d_near_e - d_near_s) >= 0.25:
            return "near", 0.65
        if d_near_e <= 1.15 and (d_near_s - d_near_e) >= 0.45 and (d_far_e - d_far_s) >= 0.25:
            return "far", 0.65

    return None, 0.0


def solve_shuttle_kinematics_from_observations(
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
    wrist_px: Optional[Tuple[float, float]] = None,
    H_hit: Optional[np.ndarray] = None,
    log_fallback: bool = True,
) -> Dict:
    """
    Jointly fit (v0_mps, theta_deg, t_offset_s[, psi_off_deg]) on the Cohen & Clanet 2D drag ODE
    using Cauchy robust loss and a capped-error coarse grid so isolated TrackNetV3 outlier frames
    cannot corrupt the fit.
    Returns a kinematics dict containing `speed_kmh`, `provenance`, `raw_speed_kmh`,
    `theta_deg`, `z_max_m`, `z_net_m`, `med_err`, and `reject_reason`.
    """
    empty_res: Dict = {
        "speed_kmh": None,
        "provenance": "unavailable",
        "raw_speed_kmh": None,
        "theta_deg": None,
        "z_max_m": None,
        "z_net_m": None,
        "med_err": None,
        "reject_reason": "too_few_obs",
    }
    if len(obs) < 3 or not H_inv_list:
        return empty_res

    priors = SHOT_PHYSICS_PRIORS.get(shot_type, SHOT_PHYSICS_PRIORS["Drive"])
    theta_min_p, theta_max_p, dt_min, dt_max = priors
    theta_nom = NOMINAL_LAUNCH_DEG.get(shot_type, 0.5 * (theta_min_p + theta_max_p))
    # When TrackNetV3 provides >= 5 pixel observations, widen launch-angle bounds so a mislabeled
    # Gemini shot type cannot artificially clamp the true trajectory angle.
    if len(obs) >= 5:
        theta_min = min(-28.0, theta_min_p)
        theta_max = max(72.0, theta_max_p)
    else:
        theta_min, theta_max = theta_min_p, theta_max_p
    z_start = _contact_height_m(shot_type, start_posture, is_start=True)
    z_end = _contact_height_m(shot_type, end_posture, is_start=False)
    z_lo, z_hi = POSTURE_HEIGHT_BANDS.get(end_posture, POSTURE_HEIGHT_BANDS["mid"])

    # Anchor horizontal launch origin to back-projected wrist_px when available (within 1.05m of foot)
    sx_launch = float(sx_m)
    sy_launch = float(sy_m)
    if wrist_px is not None:
        H_inv_hit = H_inv_list[max(0, min(len(H_inv_list) - 1, int(hit_frame)))]
        H_proj = H_hit
        if H_proj is None:
            try:
                H_proj = np.linalg.inv(H_inv_hit)
            except Exception:
                H_proj = None
        if H_proj is not None:
            _, ppm_z_hit = compute_vertical_ppm(H_inv_hit, sx_launch, sy_launch)
            g_wrist = _project_image_to_ground(
                H_proj, float(wrist_px[0]), float(wrist_px[1]) + z_start * ppm_z_hit
            )
            if g_wrist is not None:
                wx, wy = float(g_wrist[0]), float(g_wrist[1])
                off_d = math.hypot(wx - sx_launch, wy - sy_launch)
                same_half = (sy_launch >= NET_Y_M and wy >= NET_Y_M - 0.15) or (
                    sy_launch < NET_Y_M and wy <= NET_Y_M + 0.15
                )
                if same_half and off_d <= 1.6:
                    scale_off = min(1.0, 1.05 / max(1e-6, off_d))
                    sx_launch = max(-0.5, min(COURT_WIDTH_M + 0.5, sx_launch + (wx - sx_launch) * scale_off))
                    sy_launch = max(-0.3, min(COURT_LENGTH_M + 0.8, sy_launch + (wy - sy_launch) * scale_off))

    dx_m = float(ex_m) - sx_launch
    dy_m = float(ey_m) - sy_launch
    dist_m = math.hypot(dx_m, dy_m)
    if dist_m < 0.8:
        ux, uy = 0.0, (-1.0 if sy_launch >= NET_Y_M else 1.0)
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

    x_net_m: Optional[float] = None
    if (sy_launch <= NET_Y_M <= ey_m) or (ey_m <= NET_Y_M <= sy_launch):
        if abs(dy_m) > 0.4:
            frac_net = abs(NET_Y_M - sy_launch) / abs(dy_m)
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
    w_end = 0.22 if len(obs) >= 5 else (0.60 if len(obs) >= 4 else 1.0)
    fit_azimuth = len(obs) >= 4
    psi_bound_deg = 24.0 if use_endpoint else 35.0
    base_psi = math.atan2(uy, ux)
    use_net_constraint = bool(
        x_net_m is not None
        and (not use_endpoint or min(x_net_m, d_eff - x_net_m) > 0.85)
    )
    # Fixed, optimization-invariant pixel normalization scale so least_squares cannot cheat
    # by collapsing v0 toward the camera (or blowing it up) to inflate depth-dependent ppm_x.
    H_inv_ref_hit = H_inv_list[max(0, min(len(H_inv_list) - 1, int(hit_frame)))]
    ppm_mid, _ = compute_vertical_ppm(
        H_inv_ref_hit,
        0.5 * (sx_launch + float(ex_m)),
        0.5 * (sy_launch + float(ey_m)),
    )
    scale_px_ref = max(25.0, 0.45 * float(ppm_mid))

    def _eval_residuals(
        v0: float,
        th_deg: float,
        t_off: float,
        psi_off_deg: float = 0.0,
        step_s: float = 0.006,
    ) -> Tuple[np.ndarray, float, Optional[float], float]:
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
            wx = sx_launch + s_i * ux_e
            wy = sy_launch + s_i * uy_e
            proj = project_3d_court_to_image(H_inv_list[f_i], wx, wy, z_i)
            if proj is None:
                res.extend([3.0, 3.0])
                px_errs_norm.append(4.0)
                continue
            u_p, v_p, _ = proj
            du = (u_p - u_obs) / scale_px_ref
            dv = (v_p - v_obs) / scale_px_ref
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
            res.append(0.14 * (rz - z_end))

        if use_net_constraint:
            if z_net is not None:
                res.append((1.40 - z_net) * 0.85 if z_net < 1.40 else 0.0)
            elif use_endpoint and x_net_m is not None:
                shortfall = max(0.0, float(x_net_m) - float(s_arr[-1]))
                res.append(min(4.0, shortfall * 0.55))
            else:
                res.append(0.0)

        # Gentle launch-angle, azimuth, & high-speed regularization (> 95 m/s / 342 km/h)
        th_reg = 0.008 if len(obs) >= 5 else 0.015
        res.append(th_reg * (th_deg - theta_nom))
        if fit_azimuth:
            res.append(0.012 * psi_off_deg)
        res.append(0.015 * max(0.0, v0 - 95.0))
        med_err = float(np.median(px_errs_norm)) if px_errs_norm else 9.9
        z_max = float(np.max(z_arr)) if len(z_arr) > 0 else z_start
        return np.array(res, dtype=np.float64), med_err, z_net, z_max

    # Coarse grid warm-start using capped squared error (redescending) so extreme
    # TrackNetV3 outlier frames cannot pull the initial guess to the wrong velocity branch.
    v_grid = np.linspace(8.0, 120.0, 10)
    n_th = 15 if (theta_max - theta_min) > 50.0 else 7
    th_grid = np.linspace(theta_min, theta_max, n_th)
    best_cost = float("inf")
    best_init = (28.0, max(theta_min, min(theta_max, theta_nom)))
    for v_c in v_grid:
        for th_c in th_grid:
            r_c, _, _, _ = _eval_residuals(float(v_c), float(th_c), 0.0, 0.0, step_s=0.016)
            cost = float(np.sum(np.minimum(r_c * r_c, 4.0)))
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
                    np.array([127.7, theta_max, 0.045, psi_bound_deg]),
                ),
                loss="cauchy",
                f_scale=0.5,
                x_scale="jac",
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
                    np.array([127.7, theta_max, 0.045]),
                ),
                loss="cauchy",
                f_scale=0.5,
                x_scale="jac",
                max_nfev=45,
                ftol=1e-4,
                xtol=1e-4,
            )
            v0_opt, th_opt, t_off_opt, psi_off_opt = (float(sol.x[0]), float(sol.x[1]), float(sol.x[2]), 0.0)
    except Exception as exc:
        if log_fallback:
            print(f"[FeatherIQ] Tracked ODE fallback ({tag}, n={len(obs)}): solver_error ({exc})", flush=True)
        empty_res["reject_reason"] = "solver_error"
        return empty_res

    _, med_err_norm, z_net_f, z_max_f = _eval_residuals(v0_opt, th_opt, t_off_opt, psi_off_opt, step_s=0.005)
    speed_kmh = v0_opt * 3.6
    z_net_s = f"{z_net_f:.2f}m" if z_net_f is not None else "n/a"

    base_kin = {
        "speed_kmh": None,
        "provenance": "unavailable",
        "raw_speed_kmh": round(speed_kmh, 1),
        "theta_deg": round(th_opt, 1),
        "z_max_m": round(z_max_f, 2),
        "z_net_m": round(z_net_f, 2) if z_net_f is not None else None,
        "med_err": round(med_err_norm, 3) if math.isfinite(med_err_norm) else None,
        "reject_reason": None,
    }

    if not math.isfinite(med_err_norm) or med_err_norm > 1.45:
        if log_fallback:
            print(
                f"[FeatherIQ] Tracked ODE fallback ({tag}, n={len(obs)}): med_err "
                f"(v0={speed_kmh:.1f} km/h, med_err={med_err_norm:.2f}, z_net={z_net_s})",
                flush=True,
            )
        base_kin["reject_reason"] = "med_err"
        return base_kin

    net_floor = 1.10 if shot_type in ("Smash", "Drive") else 1.18
    if (
        x_net_m is not None
        and z_net_f is not None
        and (not use_endpoint or min(x_net_m, d_eff - x_net_m) > 1.0)
        and z_net_f < net_floor
    ):
        if log_fallback:
            print(
                f"[FeatherIQ] Tracked ODE fallback ({tag}, n={len(obs)}): z_net "
                f"(v0={speed_kmh:.1f} km/h, med_err={med_err_norm:.2f}, z_net={z_net_s} < {net_floor:.2f}m)",
                flush=True,
            )
        base_kin["reject_reason"] = "z_net"
        return base_kin

    if not (15.0 <= speed_kmh <= 500.0):
        if log_fallback:
            print(
                f"[FeatherIQ] Tracked ODE fallback ({tag}, n={len(obs)}): speed_oob "
                f"(v0={speed_kmh:.1f} km/h, med_err={med_err_norm:.2f}, z_net={z_net_s})",
                flush=True,
            )
        base_kin["reject_reason"] = "speed_oob"
        return base_kin

    # Physical launch-speed envelope check per shot type
    lo_kmh, hi_kmh = SHOT_SPEED_BOUNDS_KMH.get(shot_type, (18.0, 460.0))
    if not (lo_kmh <= speed_kmh <= hi_kmh):
        if log_fallback:
            print(
                f"[FeatherIQ] Tracked ODE fallback ({tag}, n={len(obs)}): type_bounds "
                f"(v0={speed_kmh:.1f} km/h outside [{lo_kmh:.0f}..{hi_kmh:.0f}], "
                f"med_err={med_err_norm:.2f}, z_net={z_net_s})",
                flush=True,
            )
        base_kin["reject_reason"] = "type_bounds"
        return base_kin

    base_kin["speed_kmh"] = round(speed_kmh, 1)
    base_kin["provenance"] = "tracked_drag_ode"
    return base_kin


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
    wrist_px: Optional[Tuple[float, float]] = None,
    H_hit: Optional[np.ndarray] = None,
) -> Tuple[Optional[float], str]:
    """Compatibility wrapper returning (speed_kmh, provenance) from solve_shuttle_kinematics_from_observations."""
    kin = solve_shuttle_kinematics_from_observations(
        obs=obs,
        H_inv_list=H_inv_list,
        fps=fps,
        hit_frame=hit_frame,
        sx_m=sx_m,
        sy_m=sy_m,
        ex_m=ex_m,
        ey_m=ey_m,
        shot_type=shot_type,
        dt_flight=dt_flight,
        start_posture=start_posture,
        end_posture=end_posture,
        has_opp_endpoint=has_opp_endpoint,
        shot_label=shot_label,
        wrist_px=wrist_px,
        H_hit=H_hit,
        log_fallback=True,
    )
    return kin["speed_kmh"], kin["provenance"]
