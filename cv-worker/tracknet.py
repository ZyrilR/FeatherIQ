"""
FeatherIQ Shuttlecock Trackers
1. TrackNetV3ShuttleTracker: PyTorch implementation of qaz812345/TrackNetV3 (MIT)
   with batched inference, perspective court-airspace + floor masking, temporal
   static-hotspot suppression (removes LED floodlights / chairs), and multi-peak
   extraction for ballistic arc linking.
2. MotionShuttleTracker: Lightweight MOG2 + brightness fallback masked to court airspace.
"""

from __future__ import annotations

from collections import deque
import math
import os
from pathlib import Path
from typing import Callable, Deque, Dict, List, Optional, Tuple

import cv2
import numpy as np
import requests
import torch
import torch.nn as nn

TRACKNET_WIDTH = 512
TRACKNET_HEIGHT = 288
MIN_WEIGHTS_BYTES = 50 * 1024 * 1024  # 50 MB sanity check

DEFAULT_WEIGHTS_URL = (
    "https://huggingface.co/rahulanantharama/TrackNetV3-badminton/resolve/main/TrackNet_best.pt"
)
DEFAULT_WEIGHTS_PATH = Path(__file__).resolve().parent / "weights" / "TrackNet_best.pt"

MIN_BALL_WEIGHTS_BYTES = 10 * 1024 * 1024  # 10 MB sanity check
DEFAULT_BALL_WEIGHTS_URL = (
    "https://github.com/yo-WASSUP/Good-Badminton/releases/download/v0.1.0/yolo11s-ball.pt"
)
DEFAULT_BALL_WEIGHTS_PATH = Path(__file__).resolve().parent / "weights" / "yolo11s-ball.pt"


class Conv2DBlock(nn.Module):
    """Conv2D + BatchNorm + ReLU block matching TrackNetV3 checkpoints."""

    def __init__(self, in_dim: int, out_dim: int) -> None:
        super().__init__()
        self.conv = nn.Conv2d(in_dim, out_dim, kernel_size=3, padding="same", bias=False)
        self.bn = nn.BatchNorm2d(out_dim)
        self.relu = nn.ReLU()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.relu(self.bn(self.conv(x)))


class Double2DConv(nn.Module):
    """Two stacked Conv2DBlocks."""

    def __init__(self, in_dim: int, out_dim: int) -> None:
        super().__init__()
        self.conv_1 = Conv2DBlock(in_dim, out_dim)
        self.conv_2 = Conv2DBlock(out_dim, out_dim)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.conv_2(self.conv_1(x))


class Triple2DConv(nn.Module):
    """Three stacked Conv2DBlocks."""

    def __init__(self, in_dim: int, out_dim: int) -> None:
        super().__init__()
        self.conv_1 = Conv2DBlock(in_dim, out_dim)
        self.conv_2 = Conv2DBlock(out_dim, out_dim)
        self.conv_3 = Conv2DBlock(out_dim, out_dim)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.conv_3(self.conv_2(self.conv_1(x)))


class TrackNet(nn.Module):
    """U-Net style encoder-decoder heatmap network from qaz812345/TrackNetV3."""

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
        x = self.predictor(x)
        return self.sigmoid(x)


def _select_device() -> torch.device:
    if torch.cuda.is_available():
        return torch.device("cuda")
    if hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def ensure_tracknet_weights(weights_path: Optional[Path] = None) -> Optional[Path]:
    """Ensure TrackNetV3 weights exist locally; download automatically if missing."""
    env_override = os.getenv("TRACKNET_WEIGHTS_PATH")
    target = Path(env_override) if env_override else (weights_path or DEFAULT_WEIGHTS_PATH)

    if target.exists() and target.stat().st_size >= MIN_WEIGHTS_BYTES:
        return target

    url = os.getenv("TRACKNET_WEIGHTS_URL", DEFAULT_WEIGHTS_URL)
    target.parent.mkdir(parents=True, exist_ok=True)
    part_path = target.with_suffix(".pt.part")

    print(f"[FeatherIQ] Downloading TrackNetV3 weights to {target}...")
    try:
        with requests.get(url, stream=True, timeout=60) as resp:
            resp.raise_for_status()
            total = int(resp.headers.get("content-length") or 0)
            downloaded = 0
            next_pct = 10
            with open(part_path, "wb") as f:
                for chunk in resp.iter_content(chunk_size=1024 * 1024):
                    if not chunk:
                        continue
                    f.write(chunk)
                    downloaded += len(chunk)
                    if total > 0:
                        pct = int((downloaded * 100) / total)
                        if pct >= next_pct:
                            print(
                                f"[FeatherIQ] TrackNetV3 download: {pct}% "
                                f"({downloaded // (1024 * 1024)} / {total // (1024 * 1024)} MB)"
                            )
                            next_pct += 20

        if part_path.stat().st_size < MIN_WEIGHTS_BYTES:
            raise RuntimeError(
                f"Downloaded weights too small ({part_path.stat().st_size} bytes)"
            )
        part_path.replace(target)
        print("[FeatherIQ] TrackNetV3 weights ready.")
        return target
    except Exception as exc:
        print(f"[FeatherIQ] TrackNetV3 download failed ({exc}); using motion fallback.")
        part_path.unlink(missing_ok=True)
        return None


def ensure_ball_weights(weights_path: Optional[Path] = None) -> Optional[Path]:
    """Ensure yolo11s-ball.pt weights exist locally; download automatically if missing."""
    env_override = os.getenv("BALL_WEIGHTS_PATH")
    target = Path(env_override) if env_override else (weights_path or DEFAULT_BALL_WEIGHTS_PATH)

    if target.exists() and target.stat().st_size >= MIN_BALL_WEIGHTS_BYTES:
        return target

    url = os.getenv("BALL_WEIGHTS_URL", DEFAULT_BALL_WEIGHTS_URL)
    target.parent.mkdir(parents=True, exist_ok=True)
    part_path = target.with_suffix(".pt.part")

    print(f"[FeatherIQ] Downloading yolo11s-ball weights to {target}...")
    try:
        with requests.get(url, stream=True, timeout=60) as resp:
            resp.raise_for_status()
            total = int(resp.headers.get("content-length") or 0)
            downloaded = 0
            next_pct = 20
            with open(part_path, "wb") as f:
                for chunk in resp.iter_content(chunk_size=1024 * 1024):
                    if not chunk:
                        continue
                    f.write(chunk)
                    downloaded += len(chunk)
                    if total > 0:
                        pct = int((downloaded * 100) / total)
                        if pct >= next_pct:
                            print(
                                f"[FeatherIQ] yolo11s-ball download: {pct}% "
                                f"({downloaded // (1024 * 1024)} / {total // (1024 * 1024)} MB)"
                            )
                            next_pct += 20

        if part_path.stat().st_size < MIN_BALL_WEIGHTS_BYTES:
            raise RuntimeError(
                f"Downloaded ball weights too small ({part_path.stat().st_size} bytes)"
            )
        part_path.replace(target)
        print("[FeatherIQ] yolo11s-ball weights ready.")
        return target
    except Exception as exc:
        print(f"[FeatherIQ] yolo11s-ball download failed ({exc}); continuing without YOLO ball fusion.")
        part_path.unlink(missing_ok=True)
        return None


def _in_airspace(
    cx: float, cy: float, airspace_bbox: Optional[Tuple[int, int, int, int]]
) -> bool:
    if airspace_bbox is None:
        return True
    x0, y0, x1, y1 = airspace_bbox
    return x0 <= cx <= x1 and y0 <= cy <= y1


class TrackNetV3ShuttleTracker:
    """Batched TrackNetV3 shuttlecock tracker with court masking & static hotspot removal."""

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
        if isinstance(ckpt, dict) and "model" in ckpt:
            state_dict = ckpt["model"]
        elif isinstance(ckpt, dict) and "state_dict" in ckpt:
            state_dict = ckpt["state_dict"]
        else:
            state_dict = ckpt
        self.model.load_state_dict(state_dict)
        self.model.eval()
        print(
            f"[FeatherIQ] Loaded TrackNetV3 (device={self.device}, "
            f"seq_len={self.seq_len}, bg_mode='{self.bg_mode}')"
        )

    def _estimate_median_rgb(
        self, video_path: Path, max_samples: int = 100
    ) -> Tuple[np.ndarray, int, int, int]:
        cap = cv2.VideoCapture(str(video_path))
        if not cap.isOpened():
            raise RuntimeError(f"Could not open video for median estimation: {video_path}")

        total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
        orig_w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        orig_h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))

        samples: List[np.ndarray] = []
        if total_frames > 0:
            indices = np.linspace(0, total_frames - 1, min(max_samples, total_frames), dtype=int)
            for idx in indices:
                cap.set(cv2.CAP_PROP_POS_FRAMES, int(idx))
                ret, frame = cap.read()
                if not ret:
                    continue
                rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
                resized = cv2.resize(rgb, (TRACKNET_WIDTH, TRACKNET_HEIGHT), interpolation=cv2.INTER_AREA)
                samples.append(resized)
        else:
            while len(samples) < max_samples:
                ret, frame = cap.read()
                if not ret:
                    break
                rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
                resized = cv2.resize(rgb, (TRACKNET_WIDTH, TRACKNET_HEIGHT), interpolation=cv2.INTER_AREA)
                samples.append(resized)
        cap.release()

        if not samples:
            raise RuntimeError("Video contains no readable frames.")

        median_rgb = np.median(np.stack(samples, axis=0), axis=0).astype(np.float32)
        return median_rgb, orig_w, orig_h, total_frames

    def _build_chunk_array(
        self, chunk_rgb: List[np.ndarray], median_rgb: np.ndarray, median_chw: np.ndarray
    ) -> np.ndarray:
        planes: List[np.ndarray] = []
        if self.bg_mode == "concat":
            planes.append(median_chw)

        for rgb in chunk_rgb:
            if self.bg_mode == "subtract":
                diff = np.sum(np.abs(rgb.astype(np.float32) - median_rgb), axis=2)
                diff = np.clip(diff, 0.0, 255.0).astype(np.float32)
                planes.append(diff[np.newaxis, :, :])
            elif self.bg_mode == "subtract_concat":
                diff = np.sum(np.abs(rgb.astype(np.float32) - median_rgb), axis=2)
                diff = np.clip(diff, 0.0, 255.0).astype(np.float32)[np.newaxis, :, :]
                chw = np.moveaxis(rgb.astype(np.float32), -1, 0)
                planes.append(np.concatenate([chw, diff], axis=0))
            else:
                planes.append(np.moveaxis(rgb.astype(np.float32), -1, 0))

        return (np.concatenate(planes, axis=0) / 255.0).astype(np.float32)

    @staticmethod
    def _chunk_frame_weight(local_idx: int, seq_len: int) -> float:
        """Down-weight sequence boundary frames that lack bidirectional temporal context."""
        if seq_len > 2 and (local_idx == 0 or local_idx == seq_len - 1):
            return 0.25
        return 1.0

    @staticmethod
    def _extract_candidates_from_u8_heatmap(
        hm_u8: np.ndarray,
        w_scaler: float,
        h_scaler: float,
        thresh_u8: int = 41,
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
            # Intensity-weighted centroid for sub-pixel accuracy
            weights = np.maximum(0.0, roi.astype(np.float32) - float(thresh_u8))
            w_sum = float(np.sum(weights))
            if w_sum > 1e-3:
                ys, xs = np.indices(roi.shape, dtype=np.float32)
                cx = (bx + float(np.sum(xs * weights)) / w_sum + 0.5) * w_scaler
                cy = (by + float(np.sum(ys * weights)) / w_sum + 0.5) * h_scaler
            else:
                cx = (bx + bw / 2.0) * w_scaler
                cy = (by + bh / 2.0) * h_scaler
            rank = peak * math.sqrt(max(1, bw * bh))
            scored.append((rank, cx, cy, round(peak, 3)))

        scored.sort(key=lambda item: item[0], reverse=True)
        return [(cx, cy, conf) for (_, cx, cy, conf) in scored[:max_candidates]]

    @staticmethod
    def _rasterize_airspace_masks(
        airspace_polygon: Optional[np.ndarray],
        orig_w: int,
        orig_h: int,
        max_floor_y_px: Optional[int] = None,
    ) -> Optional[Tuple[np.ndarray, np.ndarray]]:
        has_poly = airspace_polygon is not None and len(airspace_polygon) >= 3
        if not has_poly and max_floor_y_px is None:
            return None

        if has_poly:
            assert airspace_polygon is not None
            scaled_poly = np.round(
                airspace_polygon.astype(np.float32)
                * np.array(
                    [TRACKNET_WIDTH / float(orig_w), TRACKNET_HEIGHT / float(orig_h)],
                    dtype=np.float32,
                )
            ).astype(np.int32)
            mask_u8 = np.zeros((TRACKNET_HEIGHT, TRACKNET_WIDTH), dtype=np.uint8)
            cv2.fillPoly(mask_u8, [scaled_poly], 255)
        else:
            mask_u8 = np.full((TRACKNET_HEIGHT, TRACKNET_WIDTH), 255, dtype=np.uint8)

        if max_floor_y_px is not None:
            y_cut = int(round(max_floor_y_px * (TRACKNET_HEIGHT / float(orig_h))))
            if 0 < y_cut < TRACKNET_HEIGHT:
                mask_u8[y_cut:, :] = 0

        mask_bool = mask_u8 > 0
        mask_f32 = mask_bool.astype(np.float32)
        return mask_bool, mask_f32

    def track_video_candidates(
        self,
        video_path: Path,
        airspace_bbox: Optional[Tuple[int, int, int, int]] = None,
        airspace_polygon: Optional[np.ndarray] = None,
        max_floor_y_px: Optional[int] = None,
        min_conf: float = 0.16,
        progress_callback: Optional[Callable[[float], None]] = None,
    ) -> List[List[Tuple[float, float, float]]]:
        """
        Return top shuttlecock candidates per frame after masking out-of-court pixels
        and subtracting persistent static hotspots (shimmering ceiling lights / chairs).
        """
        median_rgb, orig_w, orig_h, _ = self._estimate_median_rgb(video_path)
        median_chw = np.moveaxis(median_rgb, -1, 0)
        median_u8 = np.clip(median_rgb, 0.0, 255.0).astype(np.uint8)
        w_scaler = orig_w / float(TRACKNET_WIDTH)
        h_scaler = orig_h / float(TRACKNET_HEIGHT)

        masks = self._rasterize_airspace_masks(
            airspace_polygon, orig_w, orig_h, max_floor_y_px=max_floor_y_px
        )
        mask_bool: Optional[np.ndarray] = masks[0] if masks is not None else None
        mask_f32_hm: Optional[np.ndarray] = masks[1] if masks is not None else None

        cap = cv2.VideoCapture(str(video_path))
        if not cap.isOpened():
            raise RuntimeError(f"Could not open video for TrackNetV3: {video_path}")

        total_frames_est = max(1, int(cap.get(cv2.CAP_PROP_FRAME_COUNT)) or 0)
        stride = max(1, self.seq_len - 2)
        batch_chunks_max = 8 if self.device.type == "cuda" else 4
        heatmaps_u8: List[np.ndarray] = []
        tail_deque: Deque[np.ndarray] = deque(maxlen=self.seq_len)
        pending_chunks: List[Tuple[np.ndarray, int, int]] = []
        acc: Dict[int, List[object]] = {}
        frames_read = 0
        covered_until = 0
        next_finalize_f = 0

        def flush_pending(finalize_up_to: int) -> None:
            nonlocal next_finalize_f
            if pending_chunks:
                batch_np = np.stack([arr for arr, _, _ in pending_chunks], axis=0)
                tensor = torch.from_numpy(batch_np).to(self.device, dtype=torch.float32)
                with torch.no_grad():
                    preds = self.model(tensor).detach().cpu().numpy()
                for b_idx, (_, start_f, real_len) in enumerate(pending_chunks):
                    for f_i in range(real_len):
                        hm_f32 = np.clip(preds[b_idx, f_i] * 255.0, 0.0, 255.0).astype(np.float32)
                        if mask_f32_hm is not None:
                            hm_f32 *= mask_f32_hm
                        w = self._chunk_frame_weight(f_i, self.seq_len)
                        gf = start_f + f_i
                        entry = acc.get(gf)
                        if entry is None:
                            acc[gf] = [hm_f32 * w, w]
                        else:
                            entry[0] += hm_f32 * w
                            entry[1] = float(entry[1]) + w
                pending_chunks.clear()

            while next_finalize_f < finalize_up_to and next_finalize_f in acc:
                hm_sum, w_sum = acc.pop(next_finalize_f)
                hm_u8 = np.clip(
                    hm_sum / max(float(w_sum), 1e-6), 0.0, 255.0
                ).astype(np.uint8)
                heatmaps_u8.append(hm_u8)
                next_finalize_f += 1
            if progress_callback is not None and total_frames_est > 0:
                progress_callback(min(0.92, 0.92 * float(frames_read) / float(total_frames_est)))

        def enqueue_chunk(frames_rgb: List[np.ndarray], start_f: int, real_len: int) -> None:
            arr = self._build_chunk_array(frames_rgb, median_rgb, median_chw)
            pending_chunks.append((arr, start_f, real_len))
            if len(pending_chunks) >= batch_chunks_max:
                flush_pending(finalize_up_to=max(0, start_f))

        while True:
            ret, frame = cap.read()
            if not ret:
                break
            rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            resized = cv2.resize(
                rgb, (TRACKNET_WIDTH, TRACKNET_HEIGHT), interpolation=cv2.INTER_AREA
            )
            if mask_bool is not None:
                resized[~mask_bool] = median_u8[~mask_bool]
            tail_deque.append(resized)
            frames_read += 1
            if frames_read >= self.seq_len and (frames_read - self.seq_len) % stride == 0:
                start_f = frames_read - self.seq_len
                enqueue_chunk(list(tail_deque), start_f, self.seq_len)
                covered_until = frames_read

        if frames_read > covered_until:
            if frames_read >= self.seq_len:
                enqueue_chunk(
                    list(tail_deque), frames_read - self.seq_len, self.seq_len
                )
            elif frames_read > 0:
                padded = list(tail_deque)
                while len(padded) < self.seq_len:
                    padded.append(padded[-1])
                enqueue_chunk(padded, 0, frames_read)

        flush_pending(finalize_up_to=frames_read)
        cap.release()

        if not heatmaps_u8:
            return []

        # Suppress persistent static hotspots (e.g. ceiling LED lights, white chair backs)
        n_frames = len(heatmaps_u8)
        sample_step = max(1, n_frames // 80)
        sample_stack = np.stack(heatmaps_u8[::sample_step], axis=0)
        static_bg = np.percentile(sample_stack, 88, axis=0).astype(np.int16)
        static_bg = cv2.dilate(
            np.clip(static_bg, 0, 255).astype(np.uint8),
            np.ones((5, 5), np.uint8),
        ).astype(np.int16)

        thresh_u8 = max(25, int(round(min_conf * 255.0)))
        all_candidates: List[List[Tuple[float, float, float]]] = []
        for hm_u8 in heatmaps_u8:
            cleaned = np.clip(
                hm_u8.astype(np.int16) - (static_bg * 13) // 10, 0, 255
            ).astype(np.uint8)
            cands = self._extract_candidates_from_u8_heatmap(
                cleaned, w_scaler, h_scaler, thresh_u8=thresh_u8, max_candidates=4
            )
            if airspace_bbox is not None and mask_bool is None:
                cands = [c for c in cands if _in_airspace(c[0], c[1], airspace_bbox)]
            all_candidates.append(cands)

        if progress_callback is not None:
            progress_callback(1.0)
        return all_candidates

    def track_video(
        self,
        video_path: Path,
        airspace_bbox: Optional[Tuple[int, int, int, int]] = None,
        airspace_polygon: Optional[np.ndarray] = None,
        max_floor_y_px: Optional[int] = None,
    ) -> List[Optional[Tuple[float, float, float]]]:
        """Backward-compatible single best detection per frame."""
        cands_per_frame = self.track_video_candidates(
            video_path,
            airspace_bbox=airspace_bbox,
            airspace_polygon=airspace_polygon,
            max_floor_y_px=max_floor_y_px,
        )
        return [cands[0] if cands else None for cands in cands_per_frame]


class MotionShuttleTracker:
    """
    Court-masked MOG2 + bright-object contour baseline.
    Used when TrackNetV3 weights are unavailable or explicitly disabled.
    """

    def __init__(self) -> None:
        self.bg_sub = cv2.createBackgroundSubtractorMOG2(
            history=60, varThreshold=28, detectShadows=False
        )

    def detect_candidates(
        self,
        frame: np.ndarray,
        airspace_bbox: Optional[Tuple[int, int, int, int]] = None,
        airspace_polygon: Optional[np.ndarray] = None,
        max_floor_y_px: Optional[int] = None,
    ) -> List[Tuple[float, float, float]]:
        mask = self.bg_sub.apply(frame)
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        bright = cv2.inRange(gray, 185, 255)
        combined = cv2.bitwise_and(mask, bright)
        combined = cv2.morphologyEx(
            combined, cv2.MORPH_OPEN, np.ones((3, 3), np.uint8)
        )

        if airspace_polygon is not None and len(airspace_polygon) >= 3:
            poly_mask = np.zeros_like(combined)
            cv2.fillPoly(poly_mask, [airspace_polygon.astype(np.int32)], 255)
            combined = cv2.bitwise_and(combined, poly_mask)
        elif airspace_bbox is not None:
            x0, y0, x1, y1 = airspace_bbox
            roi_mask = np.zeros_like(combined)
            roi_mask[max(0, y0) : max(0, y1), max(0, x0) : max(0, x1)] = 255
            combined = cv2.bitwise_and(combined, roi_mask)

        if max_floor_y_px is not None and 0 < max_floor_y_px < combined.shape[0]:
            combined[max_floor_y_px:, :] = 0

        contours, _ = cv2.findContours(
            combined, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE
        )
        cands: List[Tuple[float, float, float, float]] = []
        for c in contours:
            area = cv2.contourArea(c)
            if 4.0 <= area <= 180.0:
                x, y, w, h = cv2.boundingRect(c)
                aspect = max(w, h) / max(1, min(w, h))
                if aspect <= 3.5:
                    cands.append((area, x + w / 2.0, y + h / 2.0, min(1.0, area / 60.0)))
        cands.sort(key=lambda item: item[0], reverse=True)
        return [(cx, cy, sc) for (_, cx, cy, sc) in cands[:4]]

    def track_video_candidates(
        self,
        video_path: Path,
        airspace_bbox: Optional[Tuple[int, int, int, int]] = None,
        airspace_polygon: Optional[np.ndarray] = None,
        max_floor_y_px: Optional[int] = None,
        progress_callback: Optional[Callable[[float], None]] = None,
    ) -> List[List[Tuple[float, float, float]]]:
        cap = cv2.VideoCapture(str(video_path))
        if not cap.isOpened():
            raise RuntimeError(f"Could not open video for MotionShuttleTracker: {video_path}")
        total_frames_est = max(1, int(cap.get(cv2.CAP_PROP_FRAME_COUNT)) or 0)
        all_cands: List[List[Tuple[float, float, float]]] = []
        while True:
            ret, frame = cap.read()
            if not ret:
                break
            all_cands.append(
                self.detect_candidates(
                    frame,
                    airspace_bbox=airspace_bbox,
                    airspace_polygon=airspace_polygon,
                    max_floor_y_px=max_floor_y_px,
                )
            )
            if progress_callback is not None and len(all_cands) % 15 == 0:
                progress_callback(min(0.99, float(len(all_cands)) / float(total_frames_est)))
        cap.release()
        if progress_callback is not None:
            progress_callback(1.0)
        return all_cands

    def track_video(
        self,
        video_path: Path,
        airspace_bbox: Optional[Tuple[int, int, int, int]] = None,
        airspace_polygon: Optional[np.ndarray] = None,
        max_floor_y_px: Optional[int] = None,
    ) -> List[Optional[Tuple[float, float, float]]]:
        cands_per_frame = self.track_video_candidates(
            video_path,
            airspace_bbox=airspace_bbox,
            airspace_polygon=airspace_polygon,
            max_floor_y_px=max_floor_y_px,
        )
        return [cands[0] if cands else None for cands in cands_per_frame]


class YoloBallDetector:
    """
    YOLO11s shuttlecock detector (Good-Badminton yolo11s-ball.pt) with court-airspace,
    area-ratio, and aspect-ratio filtering.
    """

    def __init__(self, weights_path: Path) -> None:
        from ultralytics import YOLO

        self.device = _select_device()
        self.model = YOLO(str(weights_path))
        names = getattr(self.model, "names", {})
        if isinstance(names, dict) and len(names) > 1:
            ball_ids = [
                int(cid)
                for cid, cname in names.items()
                if "ball" in str(cname).lower() or "shuttle" in str(cname).lower()
            ]
            self.target_classes: Optional[List[int]] = ball_ids if ball_ids else None
        elif isinstance(names, (list, tuple)) and len(names) > 1:
            ball_ids = [
                int(cid)
                for cid, cname in enumerate(names)
                if "ball" in str(cname).lower() or "shuttle" in str(cname).lower()
            ]
            self.target_classes = ball_ids if ball_ids else None
        else:
            self.target_classes = None

        print(
            f"[FeatherIQ] Loaded YoloBallDetector (device={self.device}, "
            f"classes={self.target_classes if self.target_classes is not None else 'all'})"
        )

    def _filter_result(
        self,
        res: object,
        frame_w: int,
        frame_h: int,
        airspace_bbox: Optional[Tuple[int, int, int, int]],
        airspace_poly_f32: Optional[np.ndarray],
        max_floor_y_px: Optional[int],
    ) -> List[Tuple[float, float, float]]:
        boxes = getattr(res, "boxes", None)
        if boxes is None or len(boxes) == 0:
            return []

        xywh = boxes.xywh.cpu().numpy()
        confs = boxes.conf.cpu().numpy()
        cls_ids = boxes.cls.cpu().numpy() if boxes.cls is not None else None
        frame_area = float(max(1, frame_w * frame_h))
        out: List[Tuple[float, float, float]] = []

        for idx in range(len(xywh)):
            if self.target_classes is not None and cls_ids is not None:
                if int(cls_ids[idx]) not in self.target_classes:
                    continue
            cx, cy, bw, bh = (
                float(xywh[idx][0]),
                float(xywh[idx][1]),
                float(xywh[idx][2]),
                float(xywh[idx][3]),
            )
            if bw <= 0.0 or bh <= 0.0:
                continue
            area_ratio = (bw * bh) / frame_area
            if area_ratio > 0.004:
                continue
            aspect_ratio = max(bw / bh, bh / bw)
            if aspect_ratio > 4.0:
                continue
            if max_floor_y_px is not None and cy > float(max_floor_y_px):
                continue
            if airspace_poly_f32 is not None:
                if cv2.pointPolygonTest(airspace_poly_f32, (cx, cy), False) < 0:
                    continue
            elif airspace_bbox is not None:
                if not _in_airspace(cx, cy, airspace_bbox):
                    continue
            out.append((cx, cy, round(float(confs[idx]), 4)))

        out.sort(key=lambda item: item[2], reverse=True)
        return out

    def track_video_candidates(
        self,
        video_path: Path,
        airspace_bbox: Optional[Tuple[int, int, int, int]] = None,
        airspace_polygon: Optional[np.ndarray] = None,
        max_floor_y_px: Optional[int] = None,
        conf: float = 0.16,
        imgsz: int = 960,
        progress_callback: Optional[Callable[[float], None]] = None,
    ) -> List[List[Tuple[float, float, float]]]:
        cap = cv2.VideoCapture(str(video_path))
        if not cap.isOpened():
            raise RuntimeError(f"Could not open video for YoloBallDetector: {video_path}")

        total_frames_est = max(1, int(cap.get(cv2.CAP_PROP_FRAME_COUNT)) or 0)
        orig_w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        orig_h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        poly_f32 = (
            airspace_polygon.astype(np.float32)
            if airspace_polygon is not None and len(airspace_polygon) >= 3
            else None
        )
        batch_size = 8 if self.device.type == "cuda" else 4
        batch_frames: List[np.ndarray] = []
        all_candidates: List[List[Tuple[float, float, float]]] = []

        def _flush_batch() -> None:
            if not batch_frames:
                return
            preds = self.model.predict(
                batch_frames,
                conf=conf,
                imgsz=imgsz,
                classes=self.target_classes,
                device=str(self.device),
                verbose=False,
            )
            for res in preds:
                all_candidates.append(
                    self._filter_result(
                        res,
                        orig_w,
                        orig_h,
                        airspace_bbox,
                        poly_f32,
                        max_floor_y_px,
                    )
                )
            batch_frames.clear()
            if progress_callback is not None:
                progress_callback(min(0.99, float(len(all_candidates)) / float(total_frames_est)))

        while True:
            ret, frame = cap.read()
            if not ret:
                break
            batch_frames.append(frame)
            if len(batch_frames) >= batch_size:
                _flush_batch()

        _flush_batch()
        cap.release()
        if progress_callback is not None:
            progress_callback(1.0)
        return all_candidates


def fuse_shuttle_candidates(
    tracknet_cands: List[List[Tuple[float, float, float]]],
    yolo_cands: List[List[Tuple[float, float, float]]],
    frame_w: int,
    max_per_frame: int = 6,
) -> List[List[Tuple[float, float, float]]]:
    """
    Fuse TrackNetV3 and YOLO11s-ball per-frame candidates into a single multi-candidate
    list per frame, boosting corroborated detections while retaining unmatched peaks.
    """
    n_frames = max(len(tracknet_cands), len(yolo_cands))
    if n_frames == 0:
        return []

    merge_tol = max(12.0, 0.014 * float(frame_w))
    fused: List[List[Tuple[float, float, float]]] = []

    for f in range(n_frames):
        t_list = list(tracknet_cands[f]) if f < len(tracknet_cands) else []
        y_list = list(yolo_cands[f]) if f < len(yolo_cands) else []

        if not t_list and not y_list:
            fused.append([])
            continue
        if not t_list:
            y_sorted = sorted(y_list, key=lambda c: c[2], reverse=True)
            fused.append(y_sorted[:max_per_frame])
            continue
        if not y_list:
            t_sorted = sorted(t_list, key=lambda c: c[2], reverse=True)
            fused.append(t_sorted[:max_per_frame])
            continue

        pairs: List[Tuple[float, int, int]] = []
        for ti, (tx, ty, _) in enumerate(t_list):
            for yi, (yx, yy, _) in enumerate(y_list):
                dist = math.hypot(tx - yx, ty - yy)
                if dist <= merge_tol:
                    pairs.append((dist, ti, yi))
        pairs.sort(key=lambda item: item[0])

        t_used = [False] * len(t_list)
        y_used = [False] * len(y_list)
        frame_out: List[Tuple[float, float, float]] = []

        for _, ti, yi in pairs:
            if t_used[ti] or y_used[yi]:
                continue
            t_used[ti] = True
            y_used[yi] = True
            tx, ty, tc = t_list[ti]
            yx, yy, yc = y_list[yi]
            w_sum = max(1e-6, tc + yc)
            mx = (tx * tc + yx * yc) / w_sum
            my = (ty * tc + yy * yc) / w_sum
            mconf = min(1.0, max(tc, yc) + 0.15)
            frame_out.append((float(mx), float(my), round(float(mconf), 4)))

        for ti, cand in enumerate(t_list):
            if not t_used[ti]:
                frame_out.append(cand)
        for yi, cand in enumerate(y_list):
            if not y_used[yi]:
                frame_out.append(cand)

        frame_out.sort(key=lambda c: c[2], reverse=True)
        fused.append(frame_out[:max_per_frame])

    return fused
