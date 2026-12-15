"""
FeatherIQ Shuttlecock Trackers
1. TrackNetV3ShuttleTracker: PyTorch implementation of qaz812345/TrackNetV3 (MIT)
   with automatic weight download and streaming chunked inference.
2. MotionShuttleTracker: Lightweight MOG2 + brightness fallback masked to court airspace.
"""

from __future__ import annotations

import os
from pathlib import Path
from typing import List, Optional, Tuple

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


def _in_airspace(
    cx: float, cy: float, airspace_bbox: Optional[Tuple[int, int, int, int]]
) -> bool:
    if airspace_bbox is None:
        return True
    x0, y0, x1, y1 = airspace_bbox
    return x0 <= cx <= x1 and y0 <= cy <= y1


class TrackNetV3ShuttleTracker:
    """Streaming TrackNetV3 shuttlecock tracker."""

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

    def _estimate_median_rgb(self, video_path: Path, max_samples: int = 120) -> Tuple[np.ndarray, int, int, int]:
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
            step = 1
            frame_i = 0
            while len(samples) < max_samples:
                ret, frame = cap.read()
                if not ret:
                    break
                if frame_i % step == 0:
                    rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
                    resized = cv2.resize(rgb, (TRACKNET_WIDTH, TRACKNET_HEIGHT), interpolation=cv2.INTER_AREA)
                    samples.append(resized)
                frame_i += 1
        cap.release()

        if not samples:
            raise RuntimeError("Video contains no readable frames.")

        median_rgb = np.median(np.stack(samples, axis=0), axis=0).astype(np.float32)
        return median_rgb, orig_w, orig_h, total_frames

    def _build_chunk_tensor(
        self, chunk_rgb: List[np.ndarray], median_rgb: np.ndarray, median_chw: np.ndarray
    ) -> torch.Tensor:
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

        stacked = np.concatenate(planes, axis=0) / 255.0
        return torch.from_numpy(stacked).unsqueeze(0).to(self.device, dtype=torch.float32)

    @staticmethod
    def _decode_heatmap(
        hm: np.ndarray, w_scaler: float, h_scaler: float
    ) -> Optional[Tuple[float, float, float]]:
        binary = (hm > 0.5).astype(np.uint8) * 255
        if np.amax(binary) == 0:
            return None
        contours, _ = cv2.findContours(binary, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        if not contours:
            return None

        best_rect = None
        best_area = -1
        for c in contours:
            bx, by, bw, bh = cv2.boundingRect(c)
            area = bw * bh
            if area > best_area:
                best_area = area
                best_rect = (bx, by, bw, bh)

        if best_rect is None:
            return None
        bx, by, bw, bh = best_rect
        cx = (bx + bw / 2.0) * w_scaler
        cy = (by + bh / 2.0) * h_scaler
        conf = float(np.amax(hm))
        return (cx, cy, conf)

    def track_video(
        self,
        video_path: Path,
        airspace_bbox: Optional[Tuple[int, int, int, int]] = None,
    ) -> List[Optional[Tuple[float, float, float]]]:
        """Run streaming non-overlapping chunk inference over the video."""
        median_rgb, orig_w, orig_h, _ = self._estimate_median_rgb(video_path)
        median_chw = np.moveaxis(median_rgb, -1, 0)
        w_scaler = orig_w / float(TRACKNET_WIDTH)
        h_scaler = orig_h / float(TRACKNET_HEIGHT)

        cap = cv2.VideoCapture(str(video_path))
        if not cap.isOpened():
            raise RuntimeError(f"Could not open video for TrackNetV3: {video_path}")

        detections: List[Optional[Tuple[float, float, float]]] = []
        chunk: List[np.ndarray] = []

        def run_chunk(frames_rgb: List[np.ndarray], real_len: int) -> None:
            padded = list(frames_rgb)
            while len(padded) < self.seq_len:
                padded.append(padded[-1])
            tensor = self._build_chunk_tensor(padded, median_rgb, median_chw)
            with torch.no_grad():
                heatmaps = self.model(tensor)[0].detach().cpu().numpy()
            for idx in range(real_len):
                det = self._decode_heatmap(heatmaps[idx], w_scaler, h_scaler)
                if det is not None and not _in_airspace(det[0], det[1], airspace_bbox):
                    det = None
                detections.append(det)

        while True:
            ret, frame = cap.read()
            if not ret:
                break
            rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            resized = cv2.resize(rgb, (TRACKNET_WIDTH, TRACKNET_HEIGHT), interpolation=cv2.INTER_AREA)
            chunk.append(resized)
            if len(chunk) == self.seq_len:
                run_chunk(chunk, self.seq_len)
                chunk.clear()

        if chunk:
            run_chunk(chunk, len(chunk))

        cap.release()
        return detections


class MotionShuttleTracker:
    """
    Court-masked MOG2 + bright-object contour baseline.
    Used when TrackNetV3 weights are unavailable or explicitly disabled.
    """

    def __init__(self) -> None:
        self.bg_sub = cv2.createBackgroundSubtractorMOG2(
            history=60, varThreshold=28, detectShadows=False
        )

    def detect(
        self,
        frame: np.ndarray,
        airspace_bbox: Optional[Tuple[int, int, int, int]] = None,
    ) -> Optional[Tuple[float, float, float]]:
        mask = self.bg_sub.apply(frame)
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        bright = cv2.inRange(gray, 190, 255)
        combined = cv2.bitwise_and(mask, bright)
        combined = cv2.morphologyEx(
            combined, cv2.MORPH_OPEN, np.ones((3, 3), np.uint8)
        )

        if airspace_bbox is not None:
            x0, y0, x1, y1 = airspace_bbox
            roi_mask = np.zeros_like(combined)
            roi_mask[max(0, y0) : max(0, y1), max(0, x0) : max(0, x1)] = 255
            combined = cv2.bitwise_and(combined, roi_mask)

        contours, _ = cv2.findContours(
            combined, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE
        )
        best: Optional[Tuple[float, float, float]] = None
        best_score = 0.0
        for c in contours:
            area = cv2.contourArea(c)
            if 4.0 <= area <= 180.0:
                x, y, w, h = cv2.boundingRect(c)
                aspect = max(w, h) / max(1, min(w, h))
                if aspect <= 3.5 and area > best_score:
                    best_score = area
                    best = (x + w / 2.0, y + h / 2.0, min(1.0, area / 60.0))
        return best

    def track_video(
        self,
        video_path: Path,
        airspace_bbox: Optional[Tuple[int, int, int, int]] = None,
    ) -> List[Optional[Tuple[float, float, float]]]:
        cap = cv2.VideoCapture(str(video_path))
        if not cap.isOpened():
            raise RuntimeError(f"Could not open video for MotionShuttleTracker: {video_path}")
        detections: List[Optional[Tuple[float, float, float]]] = []
        while True:
            ret, frame = cap.read()
            if not ret:
                break
            detections.append(self.detect(frame, airspace_bbox=airspace_bbox))
        cap.release()
        return detections
