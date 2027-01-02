"""
FeatherIQ Audio Impact DSP + Gemini Multimodal Shot AI + 2D Drag ODE Physics (v3.1)
1. Detects sharp racket-string acoustic impact peaks via adaptive local-floor bandpass RMS.
2. Renders a compact P1-P4 labeled preview clip with a live timestamp watermark.
3. Queries Gemini multimodal video+audio understanding (6-7 fps, retry backoff + fallback chain)
   with verbatim 7-shot definitions and per-peak player court zones, plus targeted Pass 2 gap
   recovery for missed alternation or long mid-rally gaps.
4. Snaps shots to acoustic peaks, applies deterministic court-zone/dt shot-type guardrails,
   and solves off-racket launch speed via a 2D quadratic-drag ODE (Cohen & Clanet 2015) with
   high-speed skirt deformation (up to 500 km/h) and strict validity gating.
"""

from __future__ import annotations

import json
import math
import os
import re
import subprocess
import tempfile
import threading
import time
import wave
from pathlib import Path
from typing import Callable, Dict, List, Optional, Tuple

import cv2
import numpy as np
from google import genai
from scipy.ndimage import median_filter
from scipy.optimize import least_squares
from scipy.signal import butter, find_peaks, sosfiltfilt

from sam_tracker import query_swing_activity
from shuttle_window import (
    NOMINAL_LAUNCH_DEG,
    SHOT_SPEED_BOUNDS_KMH,
    infer_shuttle_release_side,
    solve_shuttle_kinematics_from_observations,
    solve_shuttle_speed_from_observations,
)

COURT_WIDTH_M = 6.1
COURT_LENGTH_M = 13.4
NET_Y_M = 6.7

# Peer-reviewed feather shuttlecock aerodynamics (Cohen, Darbois-Texier, Quéré & Clanet, 2015)
GRAVITY_MPS2 = 9.81
SHUTTLE_TERMINAL_VEL_MPS = 6.75  # L_0 = U_g^2 / g ~= 4.645 m
BASE_DRAG_K = GRAVITY_MPS2 / (SHUTTLE_TERMINAL_VEL_MPS ** 2)
NET_CENTER_HEIGHT_M = 1.524

ALL_SHOT_TYPES = ("Serve", "Clear", "Lift", "Drop", "Drive", "Smash", "Net")
_SHOT_TYPE_MAP = {
    "serve": "Serve",
    "service": "Serve",
    "low serve": "Serve",
    "high serve": "Serve",
    "flick serve": "Serve",
    "clear": "Clear",
    "high clear": "Clear",
    "attacking clear": "Clear",
    "lift": "Lift",
    "lob": "Lift",
    "drop": "Drop",
    "dropshot": "Drop",
    "drop shot": "Drop",
    "drive": "Drive",
    "push": "Drive",
    "block": "Drive",
    "smash": "Smash",
    "jump smash": "Smash",
    "half smash": "Smash",
    "net": "Net",
    "net shot": "Net",
    "net kill": "Net",
    "dribble": "Net",
}

# Physical launch angle bounds (deg) & strict valid flight-time windows (sec) per shot type
SHOT_PHYSICS_PRIORS: Dict[str, Tuple[float, float, float, float]] = {
    # shot_type: (theta_min_deg, theta_max_deg, dt_min_s, dt_max_s)
    "Smash": (-28.0, 5.0, 0.14, 1.05),
    "Drive": (-8.0, 18.0, 0.16, 1.10),
    "Clear": (15.0, 72.0, 0.55, 2.65),
    "Lift": (22.0, 76.0, 0.55, 2.75),
    "Drop": (-15.0, 32.0, 0.35, 1.75),
    "Serve": (4.0, 68.0, 0.30, 2.25),
    "Net": (5.0, 65.0, 0.20, 1.45),
}

POSTURE_HEIGHT_M = {
    "overhead": 2.45,
    "mid": 1.50,
    "underhand": 0.75,
}

POSTURE_HEIGHT_BANDS: Dict[str, Tuple[float, float]] = {
    "overhead": (1.85, 2.85),
    "mid": (0.85, 1.95),
    "underhand": (0.35, 1.35),
}

PREVIEW_PLAYER_COLORS_BGR = {
    "P1": (76, 230, 200),   # Lime-yellow
    "P2": (197, 209, 79),   # Cyan-teal
    "P3": (248, 140, 124),  # Periwinkle
    "P4": (120, 113, 240),  # Coral
}

SHOTS_SCHEMA = {
    "type": "object",
    "properties": {
        "rally_start_sec": {"type": "number"},
        "rally_end_sec": {"type": "number"},
        "shots": {
            "type": "array",
            "items": {
                "type": "object",
                "properties": {
                    "shot_number": {"type": "integer"},
                    "timestamp_sec": {"type": "number"},
                    "player_label": {"type": "string"},
                    "shot_type": {"type": "string"},
                    "quality_score": {"type": "number"},
                    "is_unforced_error": {"type": "boolean"},
                    "contact_posture": {"type": "string"},
                    "notes": {"type": "string"},
                },
                "required": [
                    "shot_number",
                    "timestamp_sec",
                    "player_label",
                    "shot_type",
                    "quality_score",
                    "is_unforced_error",
                    "contact_posture",
                    "notes",
                ],
            },
        },
    },
    "required": ["rally_start_sec", "rally_end_sec", "shots"],
}

PASS2_SCHEMA = {
    "type": "object",
    "properties": {
        "missed_shots": {
            "type": "array",
            "items": {
                "type": "object",
                "properties": {
                    "window_id": {"type": "integer"},
                    "timestamp_sec": {"type": "number"},
                    "player_label": {"type": "string"},
                    "shot_type": {"type": "string"},
                    "quality_score": {"type": "number"},
                    "is_unforced_error": {"type": "boolean"},
                    "contact_posture": {"type": "string"},
                    "notes": {"type": "string"},
                },
                "required": [
                    "timestamp_sec",
                    "player_label",
                    "shot_type",
                    "quality_score",
                    "is_unforced_error",
                    "contact_posture",
                    "notes",
                ],
            },
        },
        "drop_shot_numbers": {
            "type": "array",
            "items": {"type": "integer"},
        },
        "fix_shots": {
            "type": "array",
            "items": {
                "type": "object",
                "properties": {
                    "shot_number": {"type": "integer"},
                    "window_id": {"type": "integer"},
                    "timestamp_sec": {"type": "number"},
                    "player_label": {"type": "string"},
                    "shot_type": {"type": "string"},
                    "contact_posture": {"type": "string"},
                },
                "required": [
                    "shot_number",
                    "player_label",
                    "shot_type",
                    "contact_posture",
                ],
            },
        },
    },
    "required": ["missed_shots", "drop_shot_numbers", "fix_shots"],
}


def _has_audio_stream(video_path: Path) -> bool:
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
        streams = json.loads(proc.stdout).get("streams", [])
        return any(s.get("codec_type") == "audio" for s in streams)
    except Exception:
        return False


def detect_audio_impact_peaks(video_path: Path) -> List[Dict[str, float]]:
    """
    Extract sharp racket-string acoustic impact peaks using a bandpass filter (1.8-7.8 kHz),
    an adaptive local-window rolling median noise floor, and a 160 ms percussive onset ratio
    so gym music swells are rejected while soft serves, net touches, and fast drives are kept.
    """
    if not _has_audio_stream(video_path):
        return []

    with tempfile.TemporaryDirectory(prefix="feiq_audio_") as tmpdir:
        wav_path = Path(tmpdir) / "audio.wav"
        proc = subprocess.run(
            [
                "ffmpeg",
                "-y",
                "-i",
                str(video_path),
                "-vn",
                "-ac",
                "1",
                "-ar",
                "22050",
                str(wav_path),
                "-loglevel",
                "error",
            ],
            capture_output=True,
            text=True,
        )
        if proc.returncode != 0 or not wav_path.exists():
            return []

        try:
            with wave.open(str(wav_path), "rb") as wf:
                sr = wf.getframerate()
                n_frames = wf.getnframes()
                raw = wf.readframes(n_frames)
            if sr <= 0 or not raw:
                return []
            samples = np.frombuffer(raw, dtype=np.int16).astype(np.float32) / 32768.0
            if len(samples) < sr // 10:
                return []
        except Exception:
            return []

    try:
        hi = min(7800.0, 0.45 * float(sr))
        lo = min(1800.0, hi * 0.5)
        sos = butter(4, [lo, hi], btype="bandpass", fs=float(sr), output="sos")
        filtered = sosfiltfilt(sos, samples)
    except Exception:
        filtered = samples

    win = 440  # 20 ms at 22050 Hz
    hop = 220  # 10 ms at 22050 Hz
    if len(filtered) <= win:
        return []

    sq = filtered.astype(np.float64) ** 2
    csum = np.concatenate([[0.0], np.cumsum(sq)])
    starts = np.arange(0, len(filtered) - win, hop)
    rms = np.sqrt(np.maximum(0.0, (csum[starts + win] - csum[starts]) / float(win)))
    if len(rms) == 0:
        return []

    global_med = float(np.median(rms))
    # 1.5 s local rolling median noise floor (151 hops at 10 ms)
    local_win = min(151, len(rms) if len(rms) % 2 == 1 else max(1, len(rms) - 1))
    local_med = median_filter(rms, size=local_win, mode="nearest") if local_win >= 3 else np.full_like(rms, global_med)
    silence_floor = 0.004  # ~ -48 dBFS
    local_floor = np.maximum(np.maximum(local_med, 0.55 * global_med), silence_floor)
    norm_env = rms / local_floor

    # 160 ms local mean RMS (17 hops at 10 ms) for percussive onset ratio
    onset_win = min(17, len(rms) if len(rms) % 2 == 1 else max(1, len(rms) - 1))
    if onset_win >= 3:
        pad = onset_win // 2
        rms_padded = np.pad(rms, (pad, pad), mode="edge")
        mean_160 = np.convolve(rms_padded, np.ones(onset_win, dtype=np.float64) / float(onset_win), mode="valid")
    else:
        mean_160 = np.full_like(rms, global_med)
    onset_env = rms / np.maximum(mean_160, silence_floor)

    # Adaptive local peaks (catches soft serves/net touches & rapid 200ms doubles drives)
    peaks_local_raw, _ = find_peaks(norm_env, height=2.3, prominence=1.2, distance=20)
    peaks_local = [int(p) for p in peaks_local_raw if float(onset_env[p]) >= 1.35]

    # Strong global peaks backup (filters sustained music swells)
    peaks_global_raw, _ = find_peaks(
        rms,
        height=max(2.2 * global_med, 0.008),
        prominence=max(1.1 * global_med, 0.005),
        distance=20,
    )
    peaks_global = [
        int(p)
        for p in peaks_global_raw
        if float(norm_env[p]) >= 1.9 and float(onset_env[p]) >= 1.25
    ]

    merged_idx: List[int] = []
    for p in sorted(set(peaks_local) | set(peaks_global)):
        if merged_idx and (p - merged_idx[-1]) < 20:
            # Keep the stronger peak inside the 200 ms refractory window
            if float(norm_env[p]) > float(norm_env[merged_idx[-1]]):
                merged_idx[-1] = p
        else:
            merged_idx.append(p)

    items: List[Dict[str, float]] = []
    for p in merged_idx:
        t_sec = (float(starts[p]) + 0.5 * win) / float(sr)
        strength = float(norm_env[p])
        onset = float(onset_env[p])
        tier = "strong" if strength >= 6.0 else ("medium" if strength >= 3.2 else "soft")
        items.append(
            {
                "t_sec": round(t_sec, 3),
                "strength": round(strength, 2),
                "onset": round(onset, 2),
                "tier": tier,
            }
        )

    if len(items) > 100:
        items.sort(key=lambda x: x["strength"], reverse=True)
        items = items[:100]
    items.sort(key=lambda x: x["t_sec"])
    return items


def _compute_preview_court_crop(
    orig_w: int,
    orig_h: int,
    H_inv: Optional[np.ndarray],
    player_tracks: Optional[List[Dict[str, Dict]]],
) -> Tuple[int, int, int, int]:
    """
    Compute an active-court crop rectangle (cx0, cy0, cx1, cy1) so pillarboxed or
    wide-margin videos fill the 960px Gemini preview with the actual court and players.
    Only activates if the cropped ROI is < 72% of the full frame area.
    """
    if H_inv is None or orig_w < 64 or orig_h < 64:
        return (0, 0, orig_w, orig_h)

    xs: List[float] = []
    ys: List[float] = []
    for mx in np.linspace(-1.0, COURT_WIDTH_M + 1.0, 9):
        for my in np.linspace(-1.0, COURT_LENGTH_M + 1.0, 13):
            denom = float(H_inv[2, 0] * mx + H_inv[2, 1] * my + H_inv[2, 2])
            if denom <= 0.05:
                continue
            px = float(H_inv[0, 0] * mx + H_inv[0, 1] * my + H_inv[0, 2]) / denom
            py = float(H_inv[1, 0] * mx + H_inv[1, 1] * my + H_inv[1, 2]) / denom
            if -0.1 * orig_w <= px <= 1.1 * orig_w and -0.1 * orig_h <= py <= 1.1 * orig_h:
                xs.append(max(0.0, min(float(orig_w), px)))
                ys.append(max(0.0, min(float(orig_h), py)))

    if player_tracks:
        step = max(1, len(player_tracks) // 40)
        for pdata in player_tracks[::step]:
            if not isinstance(pdata, dict):
                continue
            for d in pdata.values():
                bb = d.get("bbox")
                if isinstance(bb, (list, tuple)) and len(bb) == 4:
                    xs.extend([float(bb[0]), float(bb[2])])
                    ys.extend([float(bb[1]), float(bb[3])])

    if len(xs) < 4 or len(ys) < 4:
        return (0, 0, orig_w, orig_h)

    x_min, x_max = max(0.0, min(xs)), min(float(orig_w), max(xs))
    y_min, y_max = max(0.0, min(ys)), min(float(orig_h), max(ys))
    cw = x_max - x_min
    ch = y_max - y_min
    if cw < 0.15 * orig_w or ch < 0.15 * orig_h:
        return (0, 0, orig_w, orig_h)

    # Always keep full top headroom (cy0=0) so high clears, lifts, and jump smashes
    # are never clipped; only crop wide lateral margins / black pillarboxes.
    pad_x = max(24.0, 0.14 * cw)
    cx0 = max(0, int(round(x_min - pad_x)) // 2 * 2)
    cx1 = min(orig_w, int(round(x_max + pad_x + 1)) // 2 * 2)
    cy0 = 0
    cy1 = orig_h

    width_frac = float(cx1 - cx0) / float(max(1, orig_w))
    if width_frac >= 0.78 or (cx1 - cx0) < 160:
        return (0, 0, orig_w, orig_h)
    return (cx0, cy0, cx1, cy1)


def render_labeled_preview_video(
    video_path: Path,
    player_tracks: List[Dict[str, Dict]],
    fps: float,
    out_preview_path: Path,
    target_fps: float = 15.0,
    max_long_edge: int = 960,
    include_audio: bool = False,
    H_inv: Optional[np.ndarray] = None,
) -> None:
    """Render a compact H.264 preview clip with P1-P4 pills, timer watermark, optional court auto-crop, and optional audio."""
    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        raise RuntimeError(f"Could not open video for Gemini preview: {video_path}")

    orig_w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    orig_h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    cx0, cy0, cx1, cy1 = _compute_preview_court_crop(orig_w, orig_h, H_inv, player_tracks)
    crop_w = max(2, cx1 - cx0)
    crop_h = max(2, cy1 - cy0)
    use_crop = (cx0 > 0 or cy0 > 0 or cx1 < orig_w or cy1 < orig_h)

    scale = min(1.0, float(max_long_edge) / float(max(crop_w, crop_h)))
    pw = max(2, int(round((crop_w * scale) / 2.0)) * 2)
    ph = max(2, int(round((crop_h * scale) / 2.0)) * 2)
    sx = pw / float(max(1, crop_w))
    sy = ph / float(max(1, crop_h))
    if use_crop:
        print(
            f"[FeatherIQ] Preview auto-crop: {orig_w}x{orig_h} -> "
            f"[{cx0}:{cx1}, {cy0}:{cy1}] ({crop_w}x{crop_h}) -> {pw}x{ph}",
            flush=True,
        )

    out_fps = min(float(target_fps), max(1.0, float(fps)))
    step = max(1, int(round(float(fps) / out_fps)))
    eff_fps = float(fps) / float(step)
    with_audio = bool(include_audio) and _has_audio_stream(video_path)

    out_preview_path.parent.mkdir(parents=True, exist_ok=True)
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
        f"{pw}x{ph}",
        "-framerate",
        f"{eff_fps:.4f}",
        "-i",
        "pipe:0",
    ]
    if with_audio:
        cmd.extend(["-i", str(video_path)])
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
            "24",
            "-pix_fmt",
            "yuv420p",
        ]
    )
    if with_audio:
        cmd.extend(
            [
                "-c:a",
                "aac",
                "-b:a",
                "96k",
                "-af",
                "aresample=async=1:first_pts=0",
                "-shortest",
            ]
        )
    else:
        cmd.extend(["-an"])
    cmd.extend(["-movflags", "+faststart", str(out_preview_path)])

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

    t = threading.Thread(target=_drain, daemon=True)
    t.start()

    frame_idx = 0
    try:
        while True:
            ok, frame = cap.read()
            if not ok:
                break
            if frame_idx % step == 0:
                src_frame = frame[cy0:cy1, cx0:cx1] if use_crop else frame
                small = cv2.resize(src_frame, (pw, ph), interpolation=cv2.INTER_AREA)
                t_sec = frame_idx / max(1.0, float(fps))
                pdata = player_tracks[frame_idx] if frame_idx < len(player_tracks) else {}
                badge_scale = max(0.85, float(ph) / 640.0)
                bw_pill = int(round(30 * badge_scale))
                bh_pill = int(round(16 * badge_scale))
                stripe_w = max(2, int(round(3 * badge_scale)))
                f_pill = 0.40 * badge_scale
                for lbl in sorted(pdata.keys()):
                    hx, hy = pdata[lbl]["head_px"]
                    px = int(round((hx - cx0) * sx))
                    py = int(round((hy - cy0) * sy))
                    col = PREVIEW_PLAYER_COLORS_BGR.get(lbl, (255, 255, 255))
                    bx0 = max(2, min(pw - bw_pill - 4, px - bw_pill // 2))
                    by0 = max(2, min(ph - bh_pill - 2, py - int(round(24 * badge_scale))))
                    cv2.rectangle(small, (bx0, by0), (bx0 + bw_pill, by0 + bh_pill), (20, 20, 20), -1)
                    cv2.rectangle(small, (bx0, by0), (bx0 + stripe_w, by0 + bh_pill), col, -1)
                    cv2.putText(
                        small,
                        lbl,
                        (bx0 + stripe_w + max(3, int(round(3 * badge_scale))), by0 + int(round(12 * badge_scale))),
                        cv2.FONT_HERSHEY_SIMPLEX,
                        f_pill,
                        (255, 255, 255),
                        1,
                        cv2.LINE_AA,
                    )
                t_str = f"t = {t_sec:05.2f}s"
                f_tmr = 0.55 * badge_scale
                (tw, th), _ = cv2.getTextSize(t_str, cv2.FONT_HERSHEY_SIMPLEX, f_tmr, 1)
                tx = (pw - tw) // 2
                ty = int(round(26 * badge_scale))
                pad_tmr = int(round(6 * badge_scale))
                cv2.rectangle(small, (tx - pad_tmr - 2, ty - th - pad_tmr), (tx + tw + pad_tmr + 2, ty + pad_tmr), (15, 15, 15), -1)
                cv2.putText(
                    small,
                    t_str,
                    (tx, ty),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    f_tmr,
                    (120, 245, 240),
                    1,
                    cv2.LINE_AA,
                )
                if proc.stdin is not None:
                    try:
                        proc.stdin.write(small.tobytes())
                    except BrokenPipeError:
                        break
            frame_idx += 1
    finally:
        cap.release()
        if proc.stdin is not None:
            try:
                proc.stdin.close()
            except Exception:
                pass
        proc.wait()
        t.join(timeout=2.0)
        if proc.stderr is not None:
            try:
                proc.stderr.close()
            except Exception:
                pass

    if proc.returncode != 0 or not out_preview_path.exists() or out_preview_path.stat().st_size == 0:
        err = b"".join(stderr_chunks).decode("utf-8", errors="replace")
        raise RuntimeError(f"Preview video export failed: {err[-400:]}")


def _parse_json_response(text: str) -> Dict:
    cleaned = (text or "").strip()
    if cleaned.startswith("```"):
        cleaned = re.sub(r"^```(?:json)?\s*", "", cleaned)
        cleaned = re.sub(r"\s*```$", "", cleaned)
    return json.loads(cleaned)


def _side_of_player(label: str, match_format: str) -> str:
    if match_format == "singles":
        return "near" if label == "P1" else "far"
    return "near" if label in ("P1", "P2") else "far"


def _normalize_shot_type(raw: str) -> str:
    key = (raw or "").strip().lower()
    if key in _SHOT_TYPE_MAP:
        return _SHOT_TYPE_MAP[key]
    for st in ALL_SHOT_TYPES:
        if st.lower() == key:
            return st
    return "Drive"


def _clamp_court_xy(x: float, y: float) -> Tuple[float, float]:
    return (
        round(max(0.0, min(COURT_WIDTH_M, float(x))), 2),
        round(max(0.0, min(COURT_LENGTH_M, float(y))), 2),
    )


def _court_zone_for_y(y_m: float) -> str:
    d_net = abs(y_m - NET_Y_M)
    if d_net <= 2.3:
        return "front"
    if d_net <= 4.5:
        return "mid"
    return "rear"


def _player_court_pos_at_frame(
    player_tracks: List[Dict[str, Dict]],
    frame_idx: int,
    player_label: str,
    match_format: str,
) -> Tuple[float, float]:
    if player_tracks:
        clamped_f = max(0, min(len(player_tracks) - 1, frame_idx))
        pdata = player_tracks[clamped_f]
        if player_label in pdata:
            cm = pdata[player_label]["court_m"]
            return _clamp_court_xy(cm[0], cm[1])
    is_near = _side_of_player(player_label, match_format) == "near"
    return (3.05, 10.4 if is_near else 3.0)


def _enrich_peaks_with_zones(
    audio_peaks: List[Dict[str, float]],
    player_tracks: Optional[List[Dict[str, Dict]]],
    fps: float,
) -> List[Dict]:
    if not audio_peaks:
        return []
    enriched: List[Dict] = []
    for p in audio_peaks:
        item = dict(p)
        if player_tracks and fps > 0:
            fi = max(0, min(len(player_tracks) - 1, int(round(float(p["t_sec"]) * fps))))
            pdata = player_tracks[fi]
            if pdata:
                item["zones"] = {
                    lbl: _court_zone_for_y(float(d["court_m"][1]))
                    for lbl, d in sorted(pdata.items())
                }
        enriched.append(item)
    return enriched


def gate_and_augment_candidates_with_pose(
    audio_peaks: List[Dict[str, float]],
    swing_kinematics: Optional[Dict],
    player_tracks: Optional[List[Dict[str, Dict]]],
    fps: float,
    match_format: str = "doubles",
    min_audio_swing: float = 0.25,
    high_snr_bypass: float = 6.5,
    visual_peak_thresh: float = 1.45,
    max_visual_candidates: int = 24,
    shuttle_turnarounds: Optional[List[Dict]] = None,
) -> List[Dict]:
    """
    Gate raw audio impact peaks (when provided) using on-court player pose swing scores
    (never dropping strong/medium acoustic impacts even when far-court or occluded pose is weak),
    discover sharp visual swings/lunges, and fuse active-court TrackNetV3 shuttle
    direction reversals.
    """
    players_kin = (
        swing_kinematics.get("players")
        if isinstance(swing_kinematics, dict) and isinstance(swing_kinematics.get("players"), dict)
        else {}
    )
    if not players_kin and not shuttle_turnarounds:
        return _enrich_peaks_with_zones(audio_peaks, player_tracks, fps)

    kept: List[Dict] = []
    kept_times: List[float] = []
    rejected_cnt = 0

    for p in (audio_peaks or []):
        t_sec = float(p["t_sec"])
        strength = float(p.get("strength", 0.0))
        onset = float(p.get("onset", 0.0))
        act = query_swing_activity(swing_kinematics, t_sec, half_win_before=0.18, half_win_after=0.14)

        if act:
            scores = {lbl: round(float(d["swing_score"]), 2) for lbl, d in sorted(act.items())}
            best_slot = max(act.keys(), key=lambda lbl: float(act[lbl]["swing_score"]))
            best_score = float(act[best_slot]["swing_score"])
            best_posture = str(act[best_slot]["pose_posture"])
        else:
            scores = {}
            best_slot = None
            best_score = 0.0
            best_posture = "mid"

        keep_peak = (
            best_score >= min_audio_swing
            or strength >= high_snr_bypass
            or onset >= 2.8
            or (not act and (strength >= 3.5 or onset >= 2.0))
        )
        if not keep_peak:
            rejected_cnt += 1
            continue

        item = dict(p)
        item["source"] = "audio+pose" if best_score >= min_audio_swing else "audio"
        item["pose_confirmed"] = bool(best_score >= 0.42)
        item["pose_score"] = round(best_score, 3)
        if best_slot is not None:
            item["likely_hitter"] = best_slot
            item["pose_posture"] = best_posture
        item["swing_scores"] = scores
        kept.append(item)
        kept_times.append(t_sec)

    # Discover sharp visual swings/lunges (filter out plain walking/running)
    all_visual_events: List[Tuple[float, str, float, str]] = []
    for slot, samples in players_kin.items():
        if len(samples) < 3:
            continue
        for k in range(1, len(samples) - 1):
            cur = samples[k]
            v = float(cur.get("swing_score", 0.0))
            if v < visual_peak_thresh:
                continue
            if "wrist_speed" in cur or "lunge_impulse" in cur:
                ws = float(cur.get("wrist_speed", 0.0))
                li = float(cur.get("lunge_impulse", 0.0))
                if ws < 1.2 and li < 1.4:
                    continue
            v_prev = float(samples[k - 1].get("swing_score", 0.0))
            v_next = float(samples[k + 1].get("swing_score", 0.0))
            if v >= v_prev and v >= v_next:
                all_visual_events.append(
                    (float(cur["t_sec"]), slot, v, str(cur.get("pose_posture", "mid")))
                )

    all_visual_events.sort(key=lambda e: e[2], reverse=True)
    added_visual: List[Dict] = []
    vis_times: List[float] = []
    eff_max_visual = min(max_visual_candidates, 8) if kept else max_visual_candidates
    for t_v, slot_v, sc_v, pos_v in all_visual_events:
        if len(added_visual) >= eff_max_visual:
            break
        if any(abs(t_v - kt) <= 0.22 for kt in kept_times):
            continue
        if any(abs(t_v - vt) < 0.30 for vt in vis_times):
            continue
        act_v = query_swing_activity(swing_kinematics, t_v, half_win_before=0.14, half_win_after=0.14)
        scores_v = {lbl: round(float(d["swing_score"]), 2) for lbl, d in sorted(act_v.items())}
        added_visual.append(
            {
                "t_sec": round(t_v, 3),
                "strength": 0.0,
                "onset": 0.0,
                "tier": "visual",
                "source": "visual_swing",
                "pose_confirmed": True,
                "pose_score": round(sc_v, 3),
                "likely_hitter": slot_v,
                "pose_posture": pos_v,
                "swing_scores": scores_v,
            }
        )
        vis_times.append(t_v)

    combined = kept + added_visual

    # Fuse active-court TrackNetV3 shuttle direction reversals (critical for far-court hits)
    added_shuttle = 0
    matched_shuttle = 0
    for tr in (shuttle_turnarounds or []):
        t_tr = float(tr.get("t_sec", -1.0))
        if t_tr < 0.0:
            continue
        tr_side = str(tr.get("side") or "far")
        tr_near = tr.get("nearest_player")
        matched_cand = None
        best_dt = 0.19
        for cand in combined:
            dt_c = abs(float(cand["t_sec"]) - t_tr)
            if dt_c < best_dt:
                best_dt = dt_c
                matched_cand = cand
        if matched_cand is not None:
            matched_cand["shuttle_confirmed"] = True
            matched_cand["shuttle_side"] = tr_side
            if tr_near:
                matched_cand["shuttle_nearest"] = tr_near
            src_cur = str(matched_cand.get("source") or "")
            if "shuttle" not in src_cur:
                matched_cand["source"] = f"{src_cur}+shuttle" if src_cur else "shuttle_reversal"
            matched_shuttle += 1
        else:
            act_tr = query_swing_activity(swing_kinematics, t_tr, half_win_before=0.16, half_win_after=0.14)
            scores_tr = {lbl: round(float(d["swing_score"]), 2) for lbl, d in sorted(act_tr.items())}
            best_sc = max((float(d["swing_score"]) for d in act_tr.values()), default=0.0)
            cand_hitter = tr_near
            if not cand_hitter and act_tr:
                side_slots = [lbl for lbl in act_tr if _side_of_player(lbl, match_format) == tr_side]
                if side_slots:
                    cand_hitter = max(side_slots, key=lambda l: float(act_tr[l]["swing_score"]))
            combined.append(
                {
                    "t_sec": round(t_tr, 3),
                    "strength": 0.0,
                    "onset": 0.0,
                    "tier": "shuttle",
                    "source": "shuttle_reversal",
                    "shuttle_confirmed": True,
                    "shuttle_side": tr_side,
                    "shuttle_nearest": tr_near,
                    "pose_confirmed": bool(best_sc >= 0.42),
                    "pose_score": round(best_sc, 3),
                    "likely_hitter": cand_hitter,
                    "swing_scores": scores_tr,
                }
            )
            added_shuttle += 1

    combined.sort(key=lambda x: float(x["t_sec"]))
    combined = _enrich_peaks_with_zones(combined, player_tracks, fps)
    if not audio_peaks:
        print(
            f"[FeatherIQ] Visual candidates: {len(added_visual)} pose swing(s) "
            f"(thresh={visual_peak_thresh:.2f}, cap={max_visual_candidates}), "
            f"+{added_shuttle} shuttle reversal(s) ({matched_shuttle} fused).",
            flush=True,
        )
    else:
        print(
            f"[FeatherIQ] Pose peak gating: kept {len(kept)}/{len(audio_peaks)} audio peaks "
            f"(rejected {rejected_cnt} off-court/noise), +{len(added_visual)} quiet visual swing(s), "
            f"+{added_shuttle} shuttle reversal(s).",
            flush=True,
        )
    return combined


def _is_daily_quota_error(exc: Exception) -> bool:
    """Return True if the error indicates an exhausted daily/plan quota (do not retry same model)."""
    msg = str(exc).lower()
    if any(tok in msg for tok in ("requests per day", "per day on free tier", "daily quota", "per day")):
        return True
    if re.search(r"retry in\s+\d+\s*(?:h|hr|hours?|m|min|minutes?)\b", msg):
        return True
    if re.search(r"retry in\s+\d+h\d+m", msg):
        return True
    return False


def _is_timeout_error(exc: Exception) -> bool:
    """Return True if the request hit a client/server timeout (fail over without retrying)."""
    if isinstance(exc, TimeoutError) or "timeout" in type(exc).__name__.lower():
        return True
    msg = str(exc).lower()
    return any(tok in msg for tok in ("timed out", "timeout", "deadline_exceeded"))


def _is_transient_gemini_error(exc: Exception) -> bool:
    if _is_daily_quota_error(exc) or _is_timeout_error(exc):
        return False
    msg = str(exc).lower()
    tokens = (
        "503",
        "429",
        "500",
        "502",
        "504",
        "unavailable",
        "resource_exhausted",
        "overloaded",
        "high demand",
        "temporarily",
    )
    return any(tok in msg for tok in tokens)


def _call_gemini_with_retries(
    client: genai.Client,
    models_to_try: List[str],
    video_uri: str,
    prompt: str,
    schema: Dict,
    video_fps: float,
    label: str = "shot classifier",
    exhausted_models: Optional[set[str]] = None,
    timeout_sec: float = 65.0,
    include_audio: bool = False,
    backoffs: Tuple[float, ...] = (1.5, 3.5),
    thinking_level: Optional[str] = "low",
) -> Tuple[Dict, str]:
    last_exc: Optional[Exception] = None
    layers = ["frames", "audio"] if include_audio else ["frames"]
    for model_name in models_to_try:
        if exhausted_models is not None and model_name in exhausted_models:
            continue
        for attempt in range(len(backoffs) + 1):
            t0 = time.monotonic()
            try:
                think_tag = f", thinking={thinking_level}" if thinking_level else ""
                print(
                    f"[FeatherIQ] Querying Gemini {label} ({model_name}, "
                    f"fps={video_fps:.1f}, layers={layers}{think_tag}, attempt {attempt + 1}/{len(backoffs) + 1})...",
                    flush=True,
                )
                create_kwargs: Dict = {
                    "model": model_name,
                    "input": [
                        {
                            "type": "video",
                            "uri": video_uri,
                            "mime_type": "video/mp4",
                            "resolution": "medium",
                            "processing": {
                                "type": "static",
                                "fps": float(video_fps),
                                "content_layers": layers,
                            },
                        },
                        {"type": "text", "text": prompt},
                    ],
                    "response_format": {
                        "type": "text",
                        "mime_type": "application/json",
                        "schema": schema,
                    },
                    "timeout": float(timeout_sec),
                    "automatic_continuation": False,
                }
                if thinking_level:
                    create_kwargs["generation_config"] = {
                        "thinking_level": str(thinking_level)
                    }
                interaction = client.interactions.create(**create_kwargs)
                elapsed = time.monotonic() - t0
                parsed = _parse_json_response(interaction.output_text or "")
                print(
                    f"[FeatherIQ] Gemini {label} ({model_name}) succeeded in {elapsed:.1f}s.",
                    flush=True,
                )
                return parsed, model_name
            except Exception as exc:
                elapsed = time.monotonic() - t0
                last_exc = exc
                if _is_daily_quota_error(exc):
                    if exhausted_models is not None:
                        exhausted_models.add(model_name)
                    print(
                        f"[FeatherIQ] Quota exhausted on {model_name} after {elapsed:.1f}s ({exc}); "
                        f"skipping directly to next fallback model.",
                        flush=True,
                    )
                    break
                if _is_timeout_error(exc):
                    if exhausted_models is not None:
                        exhausted_models.add(model_name)
                    print(
                        f"[FeatherIQ] Timeout on {model_name} after {elapsed:.1f}s ({exc}); "
                        f"failing over immediately to next fallback model.",
                        flush=True,
                    )
                    break
                if _is_transient_gemini_error(exc):
                    if attempt < len(backoffs):
                        wait_s = backoffs[attempt]
                        print(
                            f"[FeatherIQ] Transient error on {model_name} after {elapsed:.1f}s ({exc}); "
                            f"retrying in {wait_s:.1f}s...",
                            flush=True,
                        )
                        time.sleep(wait_s)
                        continue
                    # Do NOT blacklist on transient 503 so Pass 2 can still try full-strength Flash
                    print(
                        f"[FeatherIQ] Transient 503/load spike persisted on {model_name} after {elapsed:.1f}s ({exc}); "
                        f"failing over for this pass (keeping eligible for Pass 2).",
                        flush=True,
                    )
                    break
                if exhausted_models is not None:
                    exhausted_models.add(model_name)
                print(
                    f"[FeatherIQ] Gemini model {model_name} failed after {elapsed:.1f}s ({exc}); "
                    f"trying fallback if available.",
                    flush=True,
                )
                break
    raise RuntimeError(f"All Gemini {label} models failed: {last_exc}")


def _find_suspicious_gap_windows(
    raw_shots: List[Dict],
    audio_peaks: List[Dict[str, float]],
    duration_sec: float,
    match_format: str,
    swing_kinematics: Optional[Dict] = None,
    shuttle_turnarounds: Optional[List[Dict]] = None,
) -> List[Dict]:
    """
    Identify missed-serve, unmatched shuttle-reversal, same-side conflict, long-gap,
    hitter-pose mismatch, and trailing dead-ball audit windows with target `focus_side`.
    """
    if not raw_shots:
        return []

    sorted_shots = sorted(raw_shots, key=lambda s: float(s.get("timestamp_sec", 0.0)))
    shot_times = [float(s.get("timestamp_sec", 0.0)) for s in sorted_shots]
    peak_times = [float(p["t_sec"]) for p in (audio_peaks or []) if "t_sec" in p]
    used_peaks: set[int] = set()
    for s in sorted_shots:
        ts = float(s.get("timestamp_sec", 0.0))
        best_p = -1
        best_dt = 0.221
        for i, pt in enumerate(peak_times):
            if i in used_peaks:
                continue
            dt = abs(pt - ts)
            if dt < best_dt:
                best_dt = dt
                best_p = i
        if best_p >= 0:
            used_peaks.add(best_p)

    unused_peaks = [
        {
            "t_sec": round(peak_times[i], 3),
            "strength": float(audio_peaks[i].get("strength", 0.0)),
            "pose_confirmed": bool(audio_peaks[i].get("pose_confirmed", False)),
            "shuttle_confirmed": bool(audio_peaks[i].get("shuttle_confirmed", False)),
            "shuttle_side": audio_peaks[i].get("shuttle_side"),
            "source": str(audio_peaks[i].get("source", "audio")),
        }
        for i in range(len(peak_times))
        if i not in used_peaks
    ]

    windows: List[Dict] = []

    # 1) ALWAYS audit pre-Shot-1 window when first_t >= 1.5s (even if Pass 1 labeled Shot #1 as Serve)
    first = sorted_shots[0]
    first_t = float(first.get("timestamp_sec", 0.0))
    first_lbl = str(first.get("player_label", "P1")).upper()
    first_side = _side_of_player(first_lbl, match_format)
    opp_of_first = "far" if first_side == "near" else "near"
    first_type = _normalize_shot_type(str(first.get("shot_type", "")))
    if (first_type != "Serve" and first_t >= 1.2) or first_t >= 1.5:
        lookback = 4.5 if first_t >= 2.5 else 2.6
        early_peaks = [p for p in unused_peaks if max(0.0, first_t - lookback) <= p["t_sec"] <= (first_t - 0.20)]
        w_start = max(0.0, early_peaks[0]["t_sec"] - 0.30) if early_peaks else max(0.0, first_t - lookback)
        windows.append(
            {
                "start_sec": round(w_start, 2),
                "end_sec": round(min(duration_sec, first_t - 0.10), 2),
                "focus_side": opp_of_first,
                "shot_num": int(first.get("shot_number", 1)),
                "reason": (
                    f"possible missed opening Serve on {opp_of_first} side before shot #1 "
                    f"({first_lbl} {first_type} at {first_t:.2f}s — verify if shot #1 was actually a serve return)"
                ),
                "unused_peaks": early_peaks,
            }
        )

    # 2) Unmatched active-court TrackNetV3 shuttle direction reversals (especially far-court returns)
    for tr in (shuttle_turnarounds or []):
        t_tr = float(tr.get("t_sec", -1.0))
        if t_tr < max(0.0, first_t - 2.4) or t_tr > duration_sec:
            continue
        if any(abs(t_tr - st) <= 0.30 for st in shot_times):
            continue
        tr_side = str(tr.get("side") or "far")
        tr_near = tr.get("nearest_player") or tr_side
        windows.append(
            {
                "start_sec": round(max(0.0, t_tr - 0.35), 2),
                "end_sec": round(min(duration_sec, t_tr + 0.35), 2),
                "focus_side": tr_side if tr_side in ("near", "far") else "all",
                "reason": (
                    f"unmatched active-court shuttle reversal on {tr_side} side near {tr_near} "
                    f"at {t_tr:.2f}s — verify missed hit"
                ),
                "unused_peaks": [{"t_sec": round(t_tr, 3), "source": "shuttle_reversal", "side": tr_side}],
            }
        )

    # 3) Same-side consecutive shots & long gaps with unused peaks
    for i in range(len(sorted_shots) - 1):
        a = sorted_shots[i]
        b = sorted_shots[i + 1]
        t_a = float(a.get("timestamp_sec", 0.0))
        t_b = float(b.get("timestamp_sec", 0.0))
        dt = t_b - t_a
        lbl_a = str(a.get("player_label", "P1")).upper()
        lbl_b = str(b.get("player_label", "P1")).upper()
        side_a = _side_of_player(lbl_a, match_format)
        side_b = _side_of_player(lbl_b, match_format)
        mid_peaks = [
            p
            for p in unused_peaks
            if (t_a + 0.18) < p["t_sec"] < (t_b - 0.18)
            and (p["strength"] >= 3.0 or p["pose_confirmed"] or p["shuttle_confirmed"])
        ]

        if side_a == side_b and dt >= 0.32:
            opp = "far" if side_a == "near" else "near"
            reason = (
                f"rapid same-side pair ({lbl_a}->{lbl_b}, {dt:.2f}s) — check for missed fast "
                f"{opp} block/net touch between or ghost hit"
                if dt < 0.90
                else (
                    f"same-side repeat ({lbl_a}->{lbl_b}), expected {opp} hit between "
                    f"or one shot is wrong/ghost"
                )
            )
            windows.append(
                {
                    "start_sec": round(max(0.0, t_a + 0.05), 2),
                    "end_sec": round(min(duration_sec, t_b - 0.05), 2),
                    "focus_side": opp,
                    "shot_a_num": int(a.get("shot_number", i + 1)),
                    "shot_b_num": int(b.get("shot_number", i + 2)),
                    "shot_a_label": lbl_a,
                    "shot_b_label": lbl_b,
                    "reason": reason,
                    "unused_peaks": mid_peaks,
                }
            )
        elif (dt >= 1.05 and mid_peaks) or dt >= 1.50:
            reason_gap = (
                f"gap of {dt:.2f}s containing {len(mid_peaks)} unused candidate peak(s)"
                if mid_peaks
                else f"long visual gap of {dt:.2f}s — verify no missed hit(s)"
            )
            peak_sides = {p.get("shuttle_side") for p in mid_peaks if p.get("shuttle_side") in ("near", "far")}
            f_side = next(iter(peak_sides)) if len(peak_sides) == 1 else "all"
            windows.append(
                {
                    "start_sec": round(max(0.0, t_a + 0.10), 2),
                    "end_sec": round(min(duration_sec, t_b - 0.10), 2),
                    "focus_side": f_side,
                    "reason": reason_gap,
                    "unused_peaks": mid_peaks,
                }
            )

    # 4) Hitter-attribution conflicts against pose swing kinematics (doubles partner check)
    if match_format == "doubles" and isinstance(swing_kinematics, dict) and swing_kinematics.get("players"):
        for s in sorted_shots:
            ts = float(s.get("timestamp_sec", 0.0))
            lbl = str(s.get("player_label", "P1")).upper()
            side = _side_of_player(lbl, match_format)
            partners = [p for p in ("P1", "P2") if side == "near" and p != lbl] + [
                p for p in ("P3", "P4") if side == "far" and p != lbl
            ]
            if not partners:
                continue
            partner = partners[0]
            act = query_swing_activity(swing_kinematics, ts, half_win_before=0.16, half_win_after=0.14)
            sc_cur = float(act.get(lbl, {}).get("swing_score", 0.0))
            sc_prt = float(act.get(partner, {}).get("swing_score", 0.0))
            if sc_prt >= 0.55 and sc_prt >= 1.8 * max(0.05, sc_cur):
                windows.append(
                    {
                        "start_sec": round(max(0.0, ts - 0.25), 2),
                        "end_sec": round(min(duration_sec, ts + 0.25), 2),
                        "focus_side": side,
                        "shot_num": int(s.get("shot_number", 0)),
                        "reason": (
                            f"hitter conflict on shot #{s.get('shot_number')}: credited {lbl} "
                            f"(swing={sc_cur:.2f}) but partner {partner} swung harder (swing={sc_prt:.2f})"
                        ),
                        "unused_peaks": [],
                    }
                )

    # 5) Suspicious trailing dead-ball shot check OR missed post-last-shot continuation
    last = sorted_shots[-1]
    last_t = float(last.get("timestamp_sec", 0.0))
    trailing_peaks = [
        p
        for p in unused_peaks
        if p["t_sec"] >= (last_t + 0.35)
        and (p["strength"] >= 3.0 or p["pose_confirmed"] or p["shuttle_confirmed"])
    ]
    if trailing_peaks:
        # Group trailing peaks into up to 3 windows (<= 4.5s each) to recover early Pass 1 truncation
        groups: List[List[Dict]] = []
        for tp in trailing_peaks:
            if not groups or (tp["t_sec"] - groups[-1][0]["t_sec"]) > 4.2:
                groups.append([tp])
            else:
                groups[-1].append(tp)
        for grp in groups[:3]:
            windows.append(
                {
                    "start_sec": round(max(last_t + 0.05, grp[0]["t_sec"] - 0.35), 2),
                    "end_sec": round(min(duration_sec, grp[-1]["t_sec"] + 0.40), 2),
                    "focus_side": "all",
                    "reason": (
                        f"rally continuation check: {len(grp)} unused impact candidate(s) after "
                        f"last logged shot #{last.get('shot_number', len(sorted_shots))} ({last_t:.2f}s) — "
                        f"verify if rally continued past occlusion/walk-by"
                    ),
                    "unused_peaks": grp,
                }
            )
    dt_prev = (last_t - float(sorted_shots[-2].get("timestamp_sec", 0.0))) if len(sorted_shots) >= 2 else 0.0
    if (not trailing_peaks) and ((duration_sec - last_t) <= 1.6 or dt_prev >= 1.6):
        windows.append(
            {
                "start_sec": round(max(0.0, last_t - 0.4), 2),
                "end_sec": round(min(duration_sec, last_t + 0.4), 2),
                "focus_side": "all",
                "shot_num": int(last.get("shot_number", len(sorted_shots))),
                "reason": "verify trailing final shot is not dead ball / post-rally movement",
                "unused_peaks": [],
            }
        )

    # Deduplicate heavily overlapping windows while preserving priority order
    dedup_windows: List[Dict] = []
    for w in windows:
        if any(
            abs(w["start_sec"] - ex["start_sec"]) <= 0.30
            and abs(w["end_sec"] - ex["end_sec"]) <= 0.30
            and w.get("focus_side") == ex.get("focus_side")
            for ex in dedup_windows
        ):
            continue
        dedup_windows.append(w)
        if len(dedup_windows) >= 6:
            break

    return dedup_windows


def _resolve_audit_timestamp(
    raw_ts: float,
    window_id: Optional[int],
    window_map: List[Dict],
) -> Optional[float]:
    """
    Validate a Pass 2 timestamp against window_map so Gemini ALWAYS maps to original
    video time (`ORIG t = XX.XXXs`). If Gemini accidentally returned the stitched reel's
    local playback timestamp, deterministically remap it back to original video time.
    """
    if not window_map:
        return raw_ts

    target_win: Optional[Dict] = None
    if window_id is not None:
        for wm in window_map:
            if int(wm["window_id"]) == int(window_id):
                target_win = wm
                break

    if target_win is not None:
        if (target_win["orig_start"] - 0.18) <= raw_ts <= (target_win["orig_end"] + 0.18):
            return max(target_win["orig_start"], min(target_win["orig_end"], raw_ts))
        if (target_win["reel_start"] - 0.12) <= raw_ts <= (target_win["reel_end"] + 0.12):
            remapped = target_win["orig_start"] + (raw_ts - target_win["reel_start"])
            remapped = max(target_win["orig_start"], min(target_win["orig_end"], remapped))
            print(
                f"[FeatherIQ] Pass 2 timestamp remap (window #{target_win['window_id']}): "
                f"reel {raw_ts:.3f}s -> orig {remapped:.3f}s",
                flush=True,
            )
            return round(remapped, 3)
        return None

    # No window_id given: prefer direct original-window match first
    for wm in window_map:
        if (wm["orig_start"] - 0.18) <= raw_ts <= (wm["orig_end"] + 0.18):
            return max(wm["orig_start"], min(wm["orig_end"], raw_ts))

    # Fallback: check if raw_ts landed inside a stitched reel window segment
    for wm in window_map:
        if (wm["reel_start"] - 0.12) <= raw_ts <= (wm["reel_end"] + 0.12):
            remapped = wm["orig_start"] + (raw_ts - wm["reel_start"])
            remapped = max(wm["orig_start"], min(wm["orig_end"], remapped))
            print(
                f"[FeatherIQ] Pass 2 timestamp remap (auto window #{wm['window_id']}): "
                f"reel {raw_ts:.3f}s -> orig {remapped:.3f}s",
                flush=True,
            )
            return round(remapped, 3)

    return None


def render_contact_audit_reel(
    video_path: Path,
    gap_windows: List[Dict],
    player_tracks: Optional[List[Dict[str, Dict]]],
    fps: float,
    out_audit_path: Path,
    duration_sec: float,
    target_fps: float = 15.0,
    max_long_edge: int = 768,
    include_audio: bool = False,
    match_format: str = "doubles",
) -> List[Dict]:
    """
    Render a single compact 15 fps stitched audit reel where each suspicious window
    is zoomed/cropped onto the active players with a high-contrast `ORIG t = XX.XXXs`
    watermark, dark window slates, P1-P4 pills, and optional synchronized window audio.
    Returns window_map mapping each window_id between original and reel timestamps.
    """
    if not gap_windows:
        return []
    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        raise RuntimeError(f"Could not open video for contact audit reel: {video_path}")

    orig_w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    orig_h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    fps_safe = max(1.0, float(fps))
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
    if total_frames <= 0:
        total_frames = max(1, int(round(duration_sec * fps_safe)))

    # Uniform output resolution for the stitched reel
    if orig_w >= orig_h:
        aw = min(orig_w, max_long_edge)
        ah = int(round(aw * (float(orig_h) / max(1.0, float(orig_w)))))
    else:
        ah = min(orig_h, max_long_edge)
        aw = int(round(ah * (float(orig_w) / max(1.0, float(orig_h)))))
    aw = max(64, (aw // 2) * 2)
    ah = max(64, (ah // 2) * 2)

    out_fps = float(min(target_fps, max(1.0, fps_safe)))
    slate_frames = max(4, int(round(0.30 * out_fps)))
    slate_dur = float(slate_frames) / out_fps

    # Build expanded windows & crop boxes first so audio splicing matches exact durations
    win_specs: List[Dict] = []
    cur_reel_t = 0.0
    for w_idx, gw in enumerate(gap_windows, start=1):
        o_start = max(0.0, float(gw["start_sec"]) - 0.15)
        o_end = min(duration_sec, max(o_start + 0.20, float(gw["end_sec"]) + 0.15))
        f_lo = max(0, min(total_frames - 1, int(round(o_start * fps_safe))))
        f_hi = max(f_lo + 1, min(total_frames - 1, int(round(o_end * fps_safe))))
        n_out = max(2, int(round(((f_hi - f_lo) / fps_safe) * out_fps)))
        seg_dur = float(n_out) / out_fps

        # Target-side zoom crop: zoom tightly onto far-court or near-court players when focus_side is set
        focus_side = str(gw.get("focus_side") or "all").lower()
        xs_min, ys_min, xs_max, ys_max = [], [], [], []
        if player_tracks:
            for f_c in range(f_lo, min(len(player_tracks), f_hi + 1), max(1, (f_hi - f_lo) // 8)):
                for lbl_p, d in player_tracks[f_c].items():
                    if focus_side in ("near", "far") and _side_of_player(lbl_p, match_format) != focus_side:
                        continue
                    bb = d.get("bbox")
                    if isinstance(bb, (list, tuple)) and len(bb) == 4:
                        xs_min.append(float(bb[0]))
                        ys_min.append(float(bb[1]))
                        xs_max.append(float(bb[2]))
                        ys_max.append(float(bb[3]))
                    elif "head_px" in d and "foot_px" in d:
                        xs_min.append(min(float(d["head_px"][0]), float(d["foot_px"][0])) - 40.0)
                        xs_max.append(max(float(d["head_px"][0]), float(d["foot_px"][0])) + 40.0)
                        ys_min.append(float(d["head_px"][1]) - 30.0)
                        ys_max.append(float(d["foot_px"][1]) + 20.0)

        if xs_min and ys_min:
            ux0, uy0, ux1, uy1 = min(xs_min), min(ys_min), max(xs_max), max(ys_max)
            # Keep upward airspace above heads visible for rackets and shuttle trajectory
            uy0 = max(0.0, uy0 - (0.14 if focus_side == "far" else 0.08) * orig_h)
            min_frac = 0.32 if focus_side in ("near", "far") else 0.45
            uw = max(min_frac * orig_w, (ux1 - ux0) * 1.40)
            uh = max(min_frac * orig_h, (uy1 - uy0) * 1.35)
            cx = 0.5 * (ux0 + ux1)
            cy = 0.5 * (uy0 + uy1)
            # Keep reel aspect ratio so nothing distorts
            target_ar = float(aw) / float(ah)
            if (uw / max(1.0, uh)) > target_ar:
                uh = uw / target_ar
            else:
                uw = uh * target_ar
            uw = min(float(orig_w), uw)
            uh = min(float(orig_h), uh)
            cx0 = int(round(max(0.0, min(orig_w - uw, cx - 0.5 * uw))))
            cy0 = int(round(max(0.0, min(orig_h - uh, cy - 0.5 * uh))))
            cx1 = min(orig_w, cx0 + int(round(uw)))
            cy1 = min(orig_h, cy0 + int(round(uh)))
        else:
            cx0, cy0, cx1, cy1 = 0, 0, orig_w, orig_h

        reel_start = cur_reel_t + slate_dur
        reel_end = reel_start + seg_dur
        win_specs.append(
            {
                "window_id": w_idx,
                "focus_side": focus_side,
                "orig_start": round(o_start, 3),
                "orig_end": round(o_end, 3),
                "reel_start": round(reel_start, 3),
                "reel_end": round(reel_end, 3),
                "f_lo": f_lo,
                "f_hi": f_hi,
                "n_out": n_out,
                "crop": (cx0, cy0, cx1, cy1),
                "seg_dur": seg_dur,
            }
        )
        cur_reel_t = reel_end

    with_audio = bool(include_audio) and _has_audio_stream(video_path)
    out_audit_path.parent.mkdir(parents=True, exist_ok=True)
    tmp_audio_path: Optional[Path] = None

    if with_audio:
        try:
            tmp_audio_path = out_audit_path.with_suffix(".audit.m4a")
            fc_parts: List[str] = []
            concat_inputs: List[str] = []
            for idx_w, ws in enumerate(win_specs):
                fc_parts.append(
                    f"anullsrc=r=22050:cl=mono:d={slate_dur:.4f}[sl{idx_w}]"
                )
                fc_parts.append(
                    f"[0:a]atrim=start={ws['orig_start']:.4f}:end={ws['orig_start'] + ws['seg_dur']:.4f},"
                    f"asetpts=PTS-STARTPTS,aresample=22050,aformat=channel_layouts=mono[au{idx_w}]"
                )
                concat_inputs.append(f"[sl{idx_w}][au{idx_w}]")
            n_segs = len(win_specs) * 2
            fc = ";".join(fc_parts) + f";{''.join(concat_inputs)}concat=n={n_segs}:v=0:a=1[aout]"
            aproc = subprocess.run(
                [
                    "ffmpeg",
                    "-y",
                    "-i",
                    str(video_path),
                    "-filter_complex",
                    fc,
                    "-map",
                    "[aout]",
                    "-c:a",
                    "aac",
                    "-b:a",
                    "96k",
                    str(tmp_audio_path),
                    "-loglevel",
                    "error",
                ],
                capture_output=True,
                text=True,
                timeout=30,
            )
            if aproc.returncode != 0 or not tmp_audio_path.exists():
                tmp_audio_path = None
                with_audio = False
        except Exception:
            tmp_audio_path = None
            with_audio = False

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
        f"{aw}x{ah}",
        "-framerate",
        f"{out_fps:.4f}",
        "-i",
        "pipe:0",
    ]
    if with_audio and tmp_audio_path is not None:
        cmd.extend(["-i", str(tmp_audio_path)])
    cmd.extend(["-map", "0:v:0"])
    if with_audio and tmp_audio_path is not None:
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
        ]
    )
    if with_audio and tmp_audio_path is not None:
        cmd.extend(["-c:a", "aac", "-b:a", "96k", "-shortest"])
    else:
        cmd.extend(["-an"])
    cmd.extend(["-movflags", "+faststart", str(out_audit_path)])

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

    t = threading.Thread(target=_drain, daemon=True)
    t.start()

    try:
        for ws in win_specs:
            # Slate card
            slate = np.full((ah, aw, 3), 18, dtype=np.uint8)
            focus_tag = str(ws.get("focus_side") or "all").upper()
            line1 = f"WINDOW #{ws['window_id']} ({focus_tag})"
            line2 = f"ORIG TIME: {ws['orig_start']:.2f}s - {ws['orig_end']:.2f}s"
            (w1, _), _ = cv2.getTextSize(line1, cv2.FONT_HERSHEY_DUPLEX, 0.9, 2)
            (w2, _), _ = cv2.getTextSize(line2, cv2.FONT_HERSHEY_DUPLEX, 0.6, 1)
            cv2.putText(slate, line1, ((aw - w1) // 2, ah // 2 - 12), cv2.FONT_HERSHEY_DUPLEX, 0.9, (120, 245, 240), 2, cv2.LINE_AA)
            cv2.putText(slate, line2, ((aw - w2) // 2, ah // 2 + 24), cv2.FONT_HERSHEY_DUPLEX, 0.6, (240, 240, 240), 1, cv2.LINE_AA)
            slate_bytes = slate.tobytes()
            if proc.stdin is not None:
                for _ in range(slate_frames):
                    try:
                        proc.stdin.write(slate_bytes)
                    except BrokenPipeError:
                        break

            cx0, cy0, cx1, cy1 = ws["crop"]
            cw = max(1, cx1 - cx0)
            ch = max(1, cy1 - cy0)
            sx = float(aw) / float(cw)
            sy = float(ah) / float(ch)
            sample_indices = np.linspace(ws["f_lo"], ws["f_hi"], ws["n_out"], dtype=int)
            for f_i in sample_indices:
                cap.set(cv2.CAP_PROP_POS_FRAMES, int(f_i))
                ok, frame = cap.read()
                if not ok or frame is None:
                    continue
                crop = frame[cy0:cy1, cx0:cx1]
                out_fr = cv2.resize(crop, (aw, ah), interpolation=cv2.INTER_AREA)

                # Player pills mapped into zoomed crop space
                pdata = player_tracks[f_i] if (player_tracks and f_i < len(player_tracks)) else {}
                for lbl in sorted(pdata.keys()):
                    hx, hy = pdata[lbl]["head_px"]
                    if not (cx0 <= hx <= cx1 and cy0 <= hy <= cy1):
                        continue
                    px = int(round((hx - cx0) * sx))
                    py = int(round((hy - cy0) * sy))
                    col = PREVIEW_PLAYER_COLORS_BGR.get(lbl, (255, 255, 255))
                    bx0 = max(2, min(aw - 36, px - 16))
                    by0 = max(2, min(ah - 20, py - 24))
                    cv2.rectangle(out_fr, (bx0, by0), (bx0 + 34, by0 + 18), (20, 20, 20), -1)
                    cv2.rectangle(out_fr, (bx0, by0), (bx0 + 3, by0 + 18), col, -1)
                    cv2.putText(out_fr, lbl, (bx0 + 6, by0 + 13), cv2.FONT_HERSHEY_SIMPLEX, 0.42, (255, 255, 255), 1, cv2.LINE_AA)

                # High-contrast top-center burned-in original timestamp watermark
                orig_t = float(f_i) / fps_safe
                t_str = f"W{ws['window_id']} | ORIG t = {orig_t:06.3f}s"
                (tw, th), _ = cv2.getTextSize(t_str, cv2.FONT_HERSHEY_DUPLEX, 0.56, 1)
                tx = (aw - tw) // 2
                ty = 26
                cv2.rectangle(out_fr, (tx - 8, ty - th - 6), (tx + tw + 8, ty + 6), (12, 12, 12), -1)
                cv2.putText(out_fr, t_str, (tx, ty), cv2.FONT_HERSHEY_DUPLEX, 0.56, (100, 250, 220), 1, cv2.LINE_AA)
                if proc.stdin is not None:
                    try:
                        proc.stdin.write(out_fr.tobytes())
                    except BrokenPipeError:
                        break
    finally:
        cap.release()
        if proc.stdin is not None:
            try:
                proc.stdin.close()
            except Exception:
                pass
        proc.wait()
        t.join(timeout=2.0)
        if proc.stderr is not None:
            try:
                proc.stderr.close()
            except Exception:
                pass
        if tmp_audio_path is not None:
            tmp_audio_path.unlink(missing_ok=True)

    if proc.returncode != 0 or not out_audit_path.exists() or out_audit_path.stat().st_size == 0:
        err = b"".join(stderr_chunks).decode("utf-8", errors="replace")
        raise RuntimeError(f"Audit reel export failed: {err[-300:]}")

    return [
        {
            "window_id": ws["window_id"],
            "orig_start": ws["orig_start"],
            "orig_end": ws["orig_end"],
            "reel_start": ws["reel_start"],
            "reel_end": ws["reel_end"],
        }
        for ws in win_specs
    ]


def _format_candidate_table(candidates: List[Dict]) -> str:
    """Render a compact, high-signal candidate impact checklist for Gemini verification."""
    if not candidates:
        return "(none — rely on visible swings and audio impacts)"
    lines: List[str] = []
    for idx, c in enumerate(candidates, start=1):
        t_sec = float(c.get("t_sec", 0.0))
        src = str(c.get("source") or "audio")
        tier = str(c.get("tier") or "")
        strength = float(c.get("strength", 0.0))
        src_desc = f"{src}" + (f"/{tier}" if tier and tier not in src else "")
        if strength > 0.0:
            src_desc += f" snr={strength:.1f}"
        hint = c.get("likely_hitter")
        posture = c.get("pose_posture")
        hint_str = f" | hint={hint}" + (f"({posture})" if posture else "") if hint else ""
        zones = c.get("zones") or {}
        z_str = " ".join(f"{k}:{v}" for k, v in sorted(zones.items())) if isinstance(zones, dict) and zones else ""
        z_part = f" | zones=[{z_str}]" if z_str else ""
        lines.append(f"  C{idx:02d}: t={t_sec:6.2f}s | {src_desc}{hint_str}{z_part}")
    return "\n".join(lines)


def _format_pass1_audit_table(
    pass1_shots: List[Dict],
    player_tracks: Optional[List[Dict[str, Dict]]],
    swing_kinematics: Optional[Dict],
    fps: float,
    match_format: str,
) -> str:
    """Format Pass 1 shots with court zones, flight time, and pose cues for lite Pass 2 refinement."""
    if not pass1_shots:
        return "(none)"
    fps_safe = max(1.0, float(fps))
    n_shots = len(pass1_shots)
    lines: List[str] = []
    for i, s in enumerate(pass1_shots):
        if not isinstance(s, dict):
            continue
        sn = int(s.get("shot_number") or (i + 1))
        ts = float(s.get("timestamp_sec", 0.0))
        pl = str(s.get("player_label") or "?").strip().upper()
        side = _side_of_player(pl, match_format) if pl != "?" else "?"
        st = str(s.get("shot_type") or "?")
        pos = str(s.get("contact_posture") or "mid")

        nxt = pass1_shots[i + 1] if (i + 1 < n_shots and isinstance(pass1_shots[i + 1], dict)) else None
        if nxt is not None:
            nxt_ts = float(nxt.get("timestamp_sec", ts))
            dt_str = f"{max(0.0, nxt_ts - ts):.2f}s"
        else:
            dt_str = "end"

        if player_tracks:
            f_i = max(0, min(len(player_tracks) - 1, int(round(ts * fps_safe))))
            _, sy = _player_court_pos_at_frame(player_tracks, f_i, pl, match_format)
            sz = _court_zone_for_y(sy)
            if nxt is not None:
                nxt_ts = float(nxt.get("timestamp_sec", ts))
                nxt_pl = str(nxt.get("player_label") or pl).strip().upper()
                f_n = max(0, min(len(player_tracks) - 1, int(round(nxt_ts * fps_safe))))
                _, ey = _player_court_pos_at_frame(player_tracks, f_n, nxt_pl, match_format)
                lz = _court_zone_for_y(ey)
                zone_str = f"{sz}->{lz}"
            else:
                zone_str = f"{sz}->end"
        else:
            zone_str = "n/a"

        act = query_swing_activity(swing_kinematics, ts, half_win_before=0.16, half_win_after=0.16)
        if pl in act:
            p_sc = float(act[pl].get("swing_score", 0.0))
            p_pos = str(act[pl].get("pose_posture") or "mid")
            pose_str = f"{p_sc:.2f}({p_pos})"
        elif act:
            best_p, best_d = max(act.items(), key=lambda kv: float(kv[1].get("swing_score", 0.0)))
            pose_str = f"0.00(best={best_p}:{float(best_d.get('swing_score', 0.0)):.2f})"
        else:
            pose_str = "none"

        lines.append(
            f"  #{sn} t={ts:6.2f}s player={pl}({side}) type={st} posture={pos} "
            f"zone={zone_str} dt={dt_str} pose={pose_str}"
        )
    return "\n".join(lines) if lines else "(none)"


def analyze_shots_with_gemini(
    preview_path: Path,
    duration_sec: float,
    match_format: str,
    players_tracked: List[str],
    audio_peaks: List[Dict[str, float]],
    player_tracks: Optional[List[Dict[str, Dict]]] = None,
    fps: float = 30.0,
    progress_callback: Optional[Callable[[int, str], None]] = None,
    source_video_path: Optional[Path] = None,
    swing_kinematics: Optional[Dict] = None,
    gated_candidates: Optional[List[Dict]] = None,
    visual_only: bool = False,
    shuttle_turnarounds: Optional[List[Dict]] = None,
) -> Dict:
    """
    Upload preview clip once to Gemini Files API, run high-FPS Pass 1 candidate-verified
    shot detection (audio+pose candidates by default, visual-only opt-out),
    then run Pass 2 on a target-side zoomed 15 fps contact-audit reel.
    """
    api_key = os.getenv("GEMINI_API_KEY", "").strip()
    if not api_key:
        print("[FeatherIQ] GEMINI_API_KEY not set; skipping Gemini video shot analysis.")
        return {"rally_start_sec": 0.0, "rally_end_sec": duration_sec, "shots": []}

    valid_players = players_tracked or (
        ["P1", "P2"] if match_format == "singles" else ["P1", "P2", "P3", "P4"]
    )
    near_side = ["P1"] if match_format == "singles" else ["P1", "P2"]
    far_side = ["P2"] if match_format == "singles" else ["P3", "P4"]

    enriched_peaks = (
        gated_candidates
        if gated_candidates is not None
        else gate_and_augment_candidates_with_pose(
            audio_peaks,
            swing_kinematics,
            player_tracks,
            fps,
            match_format,
            shuttle_turnarounds=shuttle_turnarounds,
        )
    )
    cand_table = _format_candidate_table(enriched_peaks)

    try:
        env_fps = float(os.getenv("GEMINI_VIDEO_FPS", "0") or 0.0)
    except Exception:
        env_fps = 0.0
    if env_fps > 0.0:
        video_fps = max(2.0, min(10.0, env_fps))
    else:
        video_fps = 7.0 if duration_sec <= 25.0 else (6.0 if duration_sec <= 35.0 else 5.0)

    include_audio = not bool(visual_only)
    if visual_only:
        cand_block = (
            f"**VISUAL-ONLY ANALYSIS (no audio track):** Rely strictly on visible racket swings, "
            f"player lunges, and shuttlecock trajectory on THIS court ({', '.join(valid_players)}). "
            f"Ignore players on adjacent courts.\n"
            f"- WAIT until the rally actually begins — do NOT log any shots while all players are "
            f"standing or bouncing in ready stance before the true serve.\n"
            f"- Watch BOTH near-court and far-court players closely for quiet serves, delicate "
            f"front-court `Net` shots, and compact blocks."
        )
        noise_rule = (
            "- Do NOT invent shots during calm pre-serve setup or after players stop tracking the shuttle. "
            "Every logged shot must show a real racket contact sending the shuttle across the net."
        )
    else:
        cand_block = f"""**CANDIDATE IMPACT HINTS ({len(enriched_peaks)} noisy hints across 0.00s..{duration_sec:.2f}s):**
The timestamps below are **noisy hints, NOT guaranteed hits** (busy gyms have loud adjacent-court pops, shoe squeaks, and post-rally sounds).
Check every candidate from C01 through C{len(enriched_peaks):02d} in chronological order:
{cand_table}

Verification rules:
- Check through the full clip — do NOT stop early if a spectator crosses the camera or a player is briefly occluded.
- **ONLY include a candidate** if a player on THIS court ({', '.join(valid_players)}) visually swings, lunges, or contacts the shuttle within ±0.20s while the rally is actively in play.
- **REJECT** candidates before the opening serve (standing ready stance), after dead ball (players walking/relaxing), or when no player on THIS court swings — **even if audio `snr` is high**.
- Once the rally is actively underway (between opening serve and dead ball), DO include quiet or compact touches (soft low `Serve`, delicate front-court `Net` drops, subtle far-court `Lift`s) when a player reaches/lunges toward the shuttle or an alternating return is expected — especially in singles.
- ALSO add any real quiet hit on THIS court (e.g. soft low serve or delicate front-court net touch) that had no candidate listed."""
        noise_rule = (
            "- Do NOT skip late-clip candidates just because of a brief camera obstruction — keep checking until the rally truly ends at dead ball."
        )

    hitter_hint = (
        "Use visible racket contact and body motion to credit the player who ACTUALLY swings or lunges "
        "at contact rather than their partner OR an opponent on the opposite side."
        if visual_only
        else "Use visible racket contact (cross-checked against `hint` and `zones` when present) "
        "to credit the player who ACTUALLY swings or lunges at contact rather than their partner OR an opponent on the opposite side."
    )

    prompt = f"""You are a precise badminton video analyst reviewing a {duration_sec:.1f}-second {match_format} rally clip.

The video already has:
1. Overhead player ID badges baked above each player's head: {', '.join(valid_players)}.
   - Near side of the net: {', '.join(near_side)}.
   - Far side of the net: {', '.join(far_side)}.
2. A live clock watermark at top-center (`t = XX.XXs`) matching the exact timestamp in seconds.

{cand_block}

Instructions:
- Identify EVERY real shuttlecock hit in the main rally, from the opening **Serve** (`rally_start_sec`) through the final hit (`rally_end_sec`).
- Shot #1 MUST be the true opening `Serve` — look 1-3 seconds BEFORE the first dynamic lunge/return to check if a far-court player ({'/'.join(far_side)}) served first! NEVER mislabel a dynamic serve return as `Serve`.
- **ONLY Shot #1 can be `Serve` — NEVER label Shot #2 or any later shot as `Serve`.**
- {hitter_hint}
{noise_rule}
- STOP immediately at dead ball — once the shuttle hits the floor or net, or players stop tracking the shuttle and walk out of ready stance. Do NOT include warm-up bounces or post-rally walking.
- Enforce realistic badminton alternation: consecutive shots MUST alternate between the near side ({'/'.join(near_side)}) and the far side ({'/'.join(far_side)}). If two near-court hits occur 1-2s apart, look closely for the far-court return between them instead of assigning one of the near-court hits to the far side!
- Choose `player_label` strictly matching the badge of the player who actually swings and contacts the shuttle on the side where the shuttle currently is (ONLY from {valid_players}).
- Choose `shot_type` ONLY from ["Serve", "Clear", "Lift", "Drop", "Drive", "Smash", "Net"] using these EXACT disambiguation rules:
  * `Serve`: Opening hit ONLY (Shot #1), below waist height behind the service line (gentle low serve or high/flick serve).
  * `Drop`: Soft OVERHEAD stroke from the mid/backcourt falling steeply into the opponent's forecourt (NEVER underhand).
  * `Net`: Soft/delicate UNDERHAND or front-court racket-out-in-front touch/tumble shot played close to the net (inside the front service box) dropping softly over the tape into the opponent's frontcourt. NEVER label front-court net touches as `Drive`.
  * `Lift`: UNDERHAND stroke from near the net or mid-court hit high and deep to the opponent's backcourt.
  * `Clear`: OVERHEAD stroke hit high and deep toward the opponent's baseline.
  * `Drive`: Fast, hard, flat, horizontal stroke played from mid-court height (NOT a delicate net touch inside the front service box).
  * `Smash`: Steep, high-power downward OVERHEAD stroke aimed aggressively at the floor (NEVER underhand).
- For `contact_posture`, use one of: `"overhead"`, `"mid"`, `"underhand"`.
- Rate `quality_score` from 0.0 to 10.0 and set `is_unforced_error` true only on an obvious net error or shot sent long/wide.
- Keep `notes` concise (<= 10 words per shot).

Return ONLY valid JSON matching the required schema."""

    if progress_callback is not None:
        progress_callback(56, "Uploading preview clip to Gemini AI")

    try:
        timeout_sec = max(30.0, float(os.getenv("GEMINI_TIMEOUT_SEC", "65") or 65.0))
    except Exception:
        timeout_sec = 65.0
    client = genai.Client(
        api_key=api_key,
        http_options={
            "timeout": int(round(timeout_sec * 1000)),
            "retry_options": {"attempts": 1},
        },
    )
    exhausted_models: set[str] = set()
    uploaded = None
    audit_uploaded = None
    try:
        uploaded = client.files.upload(
            file=str(preview_path),
            config={"mime_type": "video/mp4"},
        )
        deadline = time.monotonic() + 90.0
        while True:
            state = getattr(uploaded, "state", None)
            state_name = getattr(state, "name", str(state or "")).upper()
            if state_name == "ACTIVE":
                break
            if state_name == "FAILED":
                raise RuntimeError("Gemini Files API failed to process preview video.")
            if time.monotonic() > deadline:
                raise TimeoutError("Timed out waiting for Gemini video processing.")
            time.sleep(1.5)
            try:
                uploaded = client.files.get(name=uploaded.name)
            except Exception as poll_exc:
                if (
                    (_is_transient_gemini_error(poll_exc) or _is_timeout_error(poll_exc))
                    and time.monotonic() < deadline
                ):
                    print(
                        f"[FeatherIQ] Transient error polling Gemini file status ({poll_exc}); retrying...",
                        flush=True,
                    )
                    continue
                raise

        if progress_callback is not None:
            progress_callback(60, "Classifying shots with Gemini AI")

        primary_model = os.getenv("GEMINI_SHOT_MODEL", "gemini-3.5-flash-lite").strip() or "gemini-3.5-flash-lite"
        models_to_try: List[str] = [primary_model]
        for fb in ("gemini-3.5-flash-lite", "gemini-3.1-flash-lite"):
            if fb not in models_to_try:
                models_to_try.append(fb)
        thinking_level = os.getenv("GEMINI_THINKING_LEVEL", "medium").strip().lower() or "medium"

        parsed, model_used = _call_gemini_with_retries(
            client=client,
            models_to_try=models_to_try,
            video_uri=uploaded.uri,
            prompt=prompt,
            schema=SHOTS_SCHEMA,
            video_fps=video_fps,
            label="shot classifier",
            exhausted_models=exhausted_models,
            timeout_sec=timeout_sec,
            include_audio=include_audio,
            thinking_level=thinking_level,
        )
        parsed["_model_used"] = model_used

        # Pass 2: on flash-lite, run a fast ghost-drop & shot-type refinement directly on the
        # already-uploaded preview URI (no stitched reel re-encode/re-upload). On full Flash models,
        # keep the zoomed 15 fps contact-window audit reel.
        pass1_shots = parsed.get("shots") if isinstance(parsed.get("shots"), list) else []
        for idx_s, s_obj in enumerate(pass1_shots):
            if isinstance(s_obj, dict) and not s_obj.get("shot_number"):
                s_obj["shot_number"] = idx_s + 1
        gap_windows = _find_suspicious_gap_windows(
            pass1_shots,
            enriched_peaks,
            duration_sec,
            match_format,
            swing_kinematics=swing_kinematics,
            shuttle_turnarounds=shuttle_turnarounds,
        )
        is_lite_model = "lite" in str(model_used or "").lower()
        should_run_pass2 = (bool(pass1_shots) or bool(gap_windows)) if is_lite_model else bool(gap_windows)
        if should_run_pass2:
            if is_lite_model:
                if progress_callback is not None:
                    progress_callback(63, "Auditing ghost shots & refining shot types (Pass 2)")
                print(
                    f"[FeatherIQ] Pass 2 (lite preview refinement): auditing {len(pass1_shots)} shot(s) "
                    f"and {len(gap_windows)} gap window(s)...",
                    flush=True,
                )
            else:
                if progress_callback is not None:
                    progress_callback(63, "Auditing missed & conflicting shots (15 fps Pass 2)")
                print(
                    f"[FeatherIQ] Pass 2 auditing {len(gap_windows)} suspicious window(s)...",
                    flush=True,
                )

            window_map: List[Dict] = []
            pass2_uri = uploaded.uri
            pass2_fps = video_fps if is_lite_model else 7.5
            use_reel = False

            if (not is_lite_model) and source_video_path is not None and source_video_path.exists():
                try:
                    with tempfile.TemporaryDirectory(prefix="feiq_audit_") as audit_tmp:
                        audit_path = Path(audit_tmp) / "audit_windows.mp4"
                        window_map = render_contact_audit_reel(
                            video_path=source_video_path,
                            gap_windows=gap_windows,
                            player_tracks=player_tracks,
                            fps=fps,
                            out_audit_path=audit_path,
                            duration_sec=duration_sec,
                            target_fps=15.0,
                            max_long_edge=640,
                            include_audio=include_audio,
                            match_format=match_format,
                        )
                        if window_map and audit_path.exists():
                            audit_uploaded = client.files.upload(
                                file=str(audit_path),
                                config={"mime_type": "video/mp4"},
                            )
                            a_deadline = time.monotonic() + 60.0
                            while True:
                                st_a = getattr(audit_uploaded, "state", None)
                                st_name = getattr(st_a, "name", str(st_a or "")).upper()
                                if st_name == "ACTIVE":
                                    pass2_uri = audit_uploaded.uri
                                    pass2_fps = 15.0
                                    use_reel = True
                                    break
                                if st_name == "FAILED" or time.monotonic() > a_deadline:
                                    break
                                time.sleep(1.0)
                                audit_uploaded = client.files.get(name=audit_uploaded.name)
                except Exception as reel_exc:
                    print(
                        f"[FeatherIQ] Pass 2 zoomed audit reel skipped ({reel_exc}); "
                        f"falling back to 7.5 fps preview.",
                        flush=True,
                    )
                    window_map = []
                    use_reel = False

            inspect_hint = (
                "VISUAL-ONLY — look closely at racket contact frames, wrist swings, and shuttle reversals (no audio track)."
                if visual_only
                else "look closely at contact frames and listen for racket pops."
            )
            if is_lite_model:
                audit_table = _format_pass1_audit_table(
                    pass1_shots=pass1_shots,
                    player_tracks=player_tracks,
                    swing_kinematics=swing_kinematics,
                    fps=fps,
                    match_format=match_format,
                )
                gap_block = json.dumps(
                    [{**gw, "window_id": idx_w} for idx_w, gw in enumerate(gap_windows, start=1)]
                ) if gap_windows else "None"
                pass2_prompt = f"""Re-audit this {match_format} badminton preview clip ({inspect_hint}) using the top-center `t = XX.XXs` clock watermark.
Valid player IDs: {', '.join(valid_players)} (near: {', '.join(near_side)}, far: {', '.join(far_side)}).

Pass 1 shots with court zone transitions, flight times, and pose cues:
{audit_table}

Suspicious gap windows (check ONLY these windows for missed shots):
{gap_block}

Return JSON with:
1. `drop_shot_numbers`: drop ANY Pass 1 shot where NO player on THIS court ({', '.join(valid_players)}) actually swings/contacts the shuttle at that timestamp (adjacent-court audio ghost, standing pre-serve ready stance, or post-rally walking/dead ball).
2. `fix_shots`: include a shot ONLY if its Pass 1 `shot_type`, `contact_posture`, or `player_label` is CLEARLY WRONG — leave already-correct shots OUT of `fix_shots`!
   - Do NOT default everything to `Clear` or `Lift`.
   - NEVER change a `Smash` into a `Clear` unless the shuttle clearly arcs high to the opponent's back baseline (`dt >= 0.85s`). Fast overhead attacks (`dt <= 0.70s`) are `Smash` or `Drive`, NOT `Clear`.
   - Steep fast downward overhead attack = `Smash` (NOT `Lift` or `Clear`).
   - Soft overhead shot from `mid`/`rear` landing in opponent's `front` zone = `Drop` (NOT `Clear` or `Lift`).
   - Delicate front-court touch near the net (`front->front` or low lunge near net) = `Net` (NOT `Lift` or `Drive`).
   - Fast flat mid-court exchange (`dt <= 0.65s`, `mid` posture) = `Drive` (NOT `Clear` or `Lift`).
   - Only Shot #1 can be `Serve`. If you add an earlier opening `Serve` in `missed_shots` inside the pre-Shot-1 window, ALSO add a `fix_shots` entry changing the old Shot #1 from `Serve` to its true shot type (`Smash`/`Drive`/`Lift`/`Net`/`Drop`).
   - Verify Near ({'/'.join(near_side)}) vs Far ({'/'.join(far_side)}) alternation against visible racket swings and `pose` cues.
3. `missed_shots`: ONLY add clearly missed real on-court hits inside the listed gap windows (if any), using the exact `t = XX.XXs` timestamp. Leave empty if gap windows is None."""
                p2_label = f"Pass 2 lite refinement ({pass2_fps:.1f}fps preview)"
            else:
                ts_rule = (
                    "\n**CRITICAL TIMESTAMP RULE:** This video is a stitched reel of zoomed windows separated by dark title slates. "
                    "For every `timestamp_sec` you output, you MUST read and output the EXACT burned-in `ORIG t = XX.XXXs` value "
                    "shown at the top-center of that frame — NEVER output the stitched reel's local playback timestamp! "
                    "Also set `window_id` to the integer `W#` shown on the frame/slate.\n"
                    if use_reel
                    else ""
                )
                annotated_windows = [
                    {**gw, "window_id": idx_w} for idx_w, gw in enumerate(gap_windows, start=1)
                ]
                pass2_prompt = f"""Inspect ONLY these specific time windows of the {match_format} badminton clip ({inspect_hint}).
Valid player IDs: {', '.join(valid_players)} (near: {', '.join(near_side)}, far: {', '.join(far_side)}).
{ts_rule}
Suspicious windows to audit (missed hits, rapid same-side pairs/blocks, hitter-pose conflicts, or trailing dead ball):
{json.dumps(annotated_windows)}

Shot type definitions:
- `Serve`: Opening hit below waist height behind the service line.
- `Clear`: OVERHEAD stroke hit high and deep to the opponent's baseline.
- `Lift`: UNDERHAND stroke hit high and deep to the backcourt.
- `Drop`: Soft OVERHEAD stroke from the mid/backcourt falling steeply into the opponent's forecourt.
- `Drive`: Fast, hard, flat, horizontal stroke played from mid-court height (NOT a delicate net touch inside the front service box).
- `Smash`: Steep, high-power downward OVERHEAD stroke aimed aggressively at the floor.
- `Net`: Soft/delicate UNDERHAND or front-court racket-out-in-front touch/tumble shot played close to the net (inside the front service box) dropping softly over the tape into the opponent's frontcourt. NEVER label front-court net touches as `Drive`.

Return JSON with:
1. `missed_shots`: ONLY real shuttlecock hits missing inside the listed windows (with exact original `timestamp_sec` and `window_id`).
2. `drop_shot_numbers`: shot numbers from the listed windows that are ghost hits or dead-ball / post-rally movement.
3. `fix_shots`: corrections (`shot_number`, optional `window_id`, optional refined original `timestamp_sec`, `player_label`, `shot_type`, `contact_posture`) for listed shots whose hitter badge, contact timestamp, shot type, or posture was wrong."""
                p2_label = f"Pass 2 audit/repair ({'15fps zoom reel' if use_reel else '7.5fps preview'})"
            try:
                p2_parsed, p2_model = _call_gemini_with_retries(
                    client=client,
                    models_to_try=models_to_try,
                    video_uri=pass2_uri,
                    prompt=pass2_prompt,
                    schema=PASS2_SCHEMA,
                    video_fps=pass2_fps,
                    label=p2_label,
                    exhausted_models=exhausted_models,
                    timeout_sec=timeout_sec,
                    include_audio=include_audio,
                    thinking_level=thinking_level,
                )
                valid_player_set = set(valid_players)
                drop_nums = {
                    int(n)
                    for n in (p2_parsed.get("drop_shot_numbers") or [])
                    if isinstance(n, (int, float))
                }
                dropped = 0
                if drop_nums:
                    before_n = len(pass1_shots)
                    pass1_shots = [
                        s for s in pass1_shots
                        if not (isinstance(s, dict) and int(s.get("shot_number", -1)) in drop_nums)
                    ]
                    dropped = before_n - len(pass1_shots)

                fix_items = p2_parsed.get("fix_shots") if isinstance(p2_parsed.get("fix_shots"), list) else []
                fixed = 0
                sorted_p1 = sorted(
                    (s for s in pass1_shots if isinstance(s, dict) and s.get("shot_number") is not None),
                    key=lambda s: float(s.get("timestamp_sec", 0.0)),
                )
                shot_dt_map: Dict[int, Optional[float]] = {}
                for idx_dt, s_dt in enumerate(sorted_p1):
                    sn_dt = int(s_dt["shot_number"])
                    if idx_dt + 1 < len(sorted_p1):
                        shot_dt_map[sn_dt] = float(sorted_p1[idx_dt + 1].get("timestamp_sec", 0.0)) - float(s_dt.get("timestamp_sec", 0.0))
                    else:
                        shot_dt_map[sn_dt] = None
                by_num = {
                    int(s.get("shot_number", -1)): s
                    for s in pass1_shots
                    if isinstance(s, dict) and s.get("shot_number") is not None
                }
                for fx in fix_items:
                    if not isinstance(fx, dict):
                        continue
                    try:
                        sn = int(fx.get("shot_number", -1))
                    except Exception:
                        continue
                    target = by_num.get(sn)
                    if target is None:
                        continue
                    changed = False
                    new_lbl = str(fx.get("player_label") or "").strip().upper()
                    if new_lbl in valid_player_set and new_lbl != str(target.get("player_label") or "").strip().upper():
                        target["player_label"] = new_lbl
                        changed = True
                    if fx.get("shot_type"):
                        cur_type = _normalize_shot_type(str(target.get("shot_type") or ""))
                        new_type = _normalize_shot_type(str(fx["shot_type"]))
                        dt_sn = shot_dt_map.get(sn)
                        block_smash_downgrade = (
                            is_lite_model
                            and cur_type == "Smash"
                            and new_type == "Clear"
                            and dt_sn is not None
                            and dt_sn <= 0.75
                        )
                        if (not block_smash_downgrade) and new_type != cur_type:
                            target["shot_type"] = new_type
                            changed = True
                    new_pos = str(fx.get("contact_posture") or "").strip().lower()
                    cur_pos = str(target.get("contact_posture") or "").strip().lower()
                    if new_pos in ("overhead", "mid", "underhand") and new_pos != cur_pos:
                        target["contact_posture"] = new_pos
                        changed = True
                    if fx.get("timestamp_sec") is not None:
                        try:
                            raw_fx_ts = float(fx["timestamp_sec"])
                            fx_wid = int(fx["window_id"]) if fx.get("window_id") is not None else None
                            resolved_fx_ts = _resolve_audit_timestamp(raw_fx_ts, fx_wid, window_map)
                            cur_ts = float(target.get("timestamp_sec", 0.0))
                            if (
                                resolved_fx_ts is not None
                                and abs(resolved_fx_ts - cur_ts) <= 0.25
                                and abs(resolved_fx_ts - cur_ts) > 1e-3
                            ):
                                target["timestamp_sec"] = round(resolved_fx_ts, 3)
                                changed = True
                        except Exception:
                            pass
                    if changed:
                        fixed += 1

                missed = p2_parsed.get("missed_shots") if isinstance(p2_parsed.get("missed_shots"), list) else []
                added = 0
                for ms in missed:
                    if not isinstance(ms, dict):
                        continue
                    try:
                        raw_ts = float(ms.get("timestamp_sec", -1.0))
                    except Exception:
                        continue
                    ms_wid = int(ms["window_id"]) if isinstance(ms.get("window_id"), (int, float)) else None
                    if use_reel and window_map:
                        ts = _resolve_audit_timestamp(raw_ts, ms_wid, window_map)
                        if ts is None:
                            continue
                    else:
                        in_any_window = any(
                            w["start_sec"] - 0.15 <= raw_ts <= w["end_sec"] + 0.15 for w in gap_windows
                        )
                        if not in_any_window:
                            continue
                        ts = raw_ts
                    too_close = any(
                        abs(ts - float(ex.get("timestamp_sec", -99.0))) < 0.20 for ex in pass1_shots
                    )
                    if too_close:
                        continue
                    ms_copy = dict(ms)
                    ms_copy["timestamp_sec"] = round(ts, 3)
                    ms_copy["shot_number"] = len(pass1_shots) + 1
                    pass1_shots.append(ms_copy)
                    added += 1

                if added > 0 or dropped > 0 or fixed > 0:
                    pass1_shots.sort(key=lambda s: float(s.get("timestamp_sec", 0.0)))
                    for re_i, s_obj in enumerate(pass1_shots):
                        if isinstance(s_obj, dict):
                            s_obj["shot_number"] = re_i + 1
                    parsed["shots"] = pass1_shots
                parsed["_pass2_added"] = added
                parsed["_pass2_dropped"] = dropped
                parsed["_pass2_fixed"] = fixed
                print(
                    f"[FeatherIQ] Pass 2 ({p2_model}): +{added} missed, "
                    f"-{dropped} dropped, ~{fixed} fixed.",
                    flush=True,
                )
            except Exception as exc:
                print(f"[FeatherIQ] Pass 2 audit/repair skipped ({exc}).", flush=True)

        return parsed
    finally:
        for f_obj in (audit_uploaded, uploaded):
            if f_obj is not None and getattr(f_obj, "name", None):
                try:
                    client.files.delete(name=f_obj.name)
                except Exception:
                    pass


def _drag_k(speed_mps: float) -> float:
    """
    Velocity-dependent drag factor k(v) = g / U_g^2 * skirt_deformation_factor.
    Matches Cohen et al. (2015) U_g = 6.75 m/s at low/medium speed and accounts for
    ~10-13% feather skirt constriction at 250-450+ km/h smash velocities.
    """
    v2 = speed_mps * speed_mps
    return BASE_DRAG_K * (1.0 - 0.15 * (v2 / (v2 + 55.0 * 55.0)))


def _integrate_shuttle_2d(
    v0_mps: float,
    theta_rad: float,
    z_start_m: float,
    dt_flight: float,
    x_net_m: Optional[float] = None,
    step_s: float = 0.005,
) -> Tuple[float, float, Optional[float]]:
    """Integrate the 2D quadratic-drag shuttlecock ODE with RK4 up to dt_flight."""
    x = 0.0
    z = float(z_start_m)
    vx = v0_mps * math.cos(theta_rad)
    vz = v0_mps * math.sin(theta_rad)
    z_at_net: Optional[float] = None

    t = 0.0
    n_steps = max(1, int(math.ceil(dt_flight / step_s)))
    h = dt_flight / float(n_steps)

    def _deriv(vx_i: float, vz_i: float) -> Tuple[float, float]:
        sp = math.hypot(vx_i, vz_i)
        k = _drag_k(sp)
        return (-k * sp * vx_i, -GRAVITY_MPS2 - k * sp * vz_i)

    for _ in range(n_steps):
        prev_x, prev_z = x, z
        ax1, az1 = _deriv(vx, vz)
        ax2, az2 = _deriv(vx + 0.5 * h * ax1, vz + 0.5 * h * az1)
        ax3, az3 = _deriv(vx + 0.5 * h * ax2, vz + 0.5 * h * az2)
        ax4, az4 = _deriv(vx + h * ax3, vz + h * az3)

        x += (h / 6.0) * (vx + 2.0 * (vx + 0.5 * h * ax1) + 2.0 * (vx + 0.5 * h * ax2) + (vx + h * ax3))
        z += (h / 6.0) * (vz + 2.0 * (vz + 0.5 * h * az1) + 2.0 * (vz + 0.5 * h * az2) + (vz + h * az3))
        vx += (h / 6.0) * (ax1 + 2.0 * ax2 + 2.0 * ax3 + ax4)
        vz += (h / 6.0) * (az1 + 2.0 * az2 + 2.0 * az3 + az4)
        t += h

        if x_net_m is not None and z_at_net is None and prev_x <= x_net_m <= x:
            frac = (x_net_m - prev_x) / max(1e-6, x - prev_x)
            z_at_net = prev_z + frac * (z - prev_z)

    return x, z, z_at_net


def _contact_height_m(shot_type: str, posture: str, is_start: bool) -> float:
    if is_start:
        if shot_type == "Serve":
            return 0.95
        if shot_type == "Smash":
            return 2.55
        if shot_type == "Net":
            return 1.20
    return POSTURE_HEIGHT_M.get(posture, 1.50)


def solve_shuttle_launch_speed_kmh(
    dist_m: float,
    dt_flight: float,
    shot_type: str,
    start_posture: str = "mid",
    end_posture: str = "mid",
    sy_m: Optional[float] = None,
    ey_m: Optional[float] = None,
) -> Tuple[Optional[float], str]:
    """
    Solve off-racket shuttlecock launch speed (km/h) from court travel distance,
    audio-snapped flight time, and shot-type aerodynamic priors via RK4 shooting
    on the 2D quadratic-drag ODE (Cohen & Clanet 2015, high-speed skirt deformation).

    Returns (speed_kmh, provenance) where provenance is "drag_launch_est" or "unavailable".
    """
    if dist_m < 1.4 or not math.isfinite(dt_flight):
        return None, "unavailable"

    priors = SHOT_PHYSICS_PRIORS.get(shot_type, SHOT_PHYSICS_PRIORS["Drive"])
    theta_min, theta_max, dt_min, dt_max = priors
    if dt_flight < dt_min or dt_flight > dt_max:
        return None, "unavailable"

    # Account for bilateral forward player racket reach at hit and reception
    d_eff = max(0.8, dist_m - min(1.05, 0.22 * dist_m))
    z_start = _contact_height_m(shot_type, start_posture, is_start=True)
    z_end = _contact_height_m(shot_type, end_posture, is_start=False)
    z_lo, z_hi = POSTURE_HEIGHT_BANDS.get(end_posture, POSTURE_HEIGHT_BANDS["mid"])

    x_net_m: Optional[float] = None
    if sy_m is not None and ey_m is not None:
        dy_total = abs(ey_m - sy_m)
        if dy_total > 0.4 and ((sy_m <= NET_Y_M <= ey_m) or (ey_m <= NET_Y_M <= sy_m)):
            frac_net = abs(NET_Y_M - sy_m) / dy_total
            x_net_m = d_eff * max(0.05, min(0.95, frac_net))

    # Coarse 2D grid warm-start so least_squares never gets stuck in a local minimum
    v_grid = np.linspace(6.0, 128.0, 14)
    th_grid = np.linspace(theta_min, theta_max, 9)
    best_cost = float("inf")
    best_init = (28.0, 0.5 * (theta_min + theta_max))
    for v_c in v_grid:
        for th_c in th_grid:
            rx, rz, _ = _integrate_shuttle_2d(
                float(v_c), math.radians(float(th_c)), z_start, dt_flight, x_net_m=None, step_s=0.012
            )
            dz_band = max(0.0, z_lo - rz, rz - z_hi)
            cost = (rx - d_eff) ** 2 + dz_band ** 2 + 0.04 * ((rz - z_end) ** 2)
            if cost < best_cost:
                best_cost = cost
                best_init = (float(v_c), float(th_c))

    theta_nom = NOMINAL_LAUNCH_DEG.get(shot_type, 0.5 * (theta_min + theta_max))

    def _residual(params: np.ndarray) -> np.ndarray:
        v0 = float(params[0])
        th_deg = float(params[1])
        rx, rz, z_net = _integrate_shuttle_2d(
            v0, math.radians(th_deg), z_start, dt_flight, x_net_m=x_net_m, step_s=0.006
        )
        res_x = rx - d_eff
        if rz < z_lo:
            res_z_band = rz - z_lo
        elif rz > z_hi:
            res_z_band = rz - z_hi
        else:
            res_z_band = 0.0
        res_z_nom = 0.18 * (rz - z_end)
        if x_net_m is not None and z_net is not None and min(x_net_m, d_eff - x_net_m) > 0.9 and z_net < 1.46:
            net_pen = (1.46 - z_net) * 0.85
        else:
            net_pen = 0.0
        # Gentle launch-angle regularization so lifts don't drift to inflated steep angles
        th_reg = 0.015 * (th_deg - theta_nom)
        return np.array([res_x, res_z_band, res_z_nom, net_pen, th_reg], dtype=np.float64)

    try:
        sol = least_squares(
            _residual,
            x0=np.array([best_init[0], best_init[1]], dtype=np.float64),
            bounds=(np.array([4.0, theta_min]), np.array([140.0, theta_max])),
            max_nfev=35,
            ftol=1e-4,
            xtol=1e-4,
        )
    except Exception:
        return None, "unavailable"

    v0_opt = float(sol.x[0])
    th_opt = float(sol.x[1])
    rx_f, rz_f, z_net_f = _integrate_shuttle_2d(
        v0_opt, math.radians(th_opt), z_start, dt_flight, x_net_m=x_net_m, step_s=0.005
    )
    if not (math.isfinite(rx_f) and math.isfinite(rz_f)):
        return None, "unavailable"
    max_x_err = 0.55 if shot_type in ("Smash", "Drive") else 0.45
    if abs(rx_f - d_eff) > max_x_err:
        return None, "unavailable"
    if not ((z_lo - 0.35) <= rz_f <= (z_hi + 0.35)):
        return None, "unavailable"

    # Reject clearly impossible net-penetrating arcs unless hit occurred very close to the tape
    net_floor = 1.34 if shot_type in ("Smash", "Drive") else 1.38
    if (
        x_net_m is not None
        and z_net_f is not None
        and min(x_net_m, d_eff - x_net_m) > 1.0
        and z_net_f < net_floor
    ):
        return None, "unavailable"

    speed_kmh = round(v0_opt * 3.6, 1)
    lo_kmh, hi_kmh = SHOT_SPEED_BOUNDS_KMH.get(shot_type, (18.0, 460.0))
    if not (lo_kmh <= speed_kmh <= hi_kmh):
        return None, "unavailable"
    return speed_kmh, "drag_launch_est"


def _apply_pose_hitter_tiebreaker(
    deduped: List[Dict],
    match_format: str,
    swing_kinematics: Optional[Dict],
    shuttle_turnarounds: Optional[List[Dict]] = None,
) -> int:
    """
    Correct hitter misattributions using pose swing kinematics (+ optional shuttle proximity):
      1) Doubles same-side partner swap: reassign to partner when partner clearly dominates
         active racket-arm motion (no brittle sc_cur < 0.28 cliff broken by split-steps).
      2) Cross-side misattribution (e.g., near-court jump smash credited to far player):
         reassign to the near-court hitter when they have unmistakable swing dominance
         while the credited far-court player is quiet, corroborated by shuttle side or
         strong overhead/jump swing energy.
    """
    if not isinstance(swing_kinematics, dict) or not swing_kinematics.get("players"):
        return 0
    reassigned = 0
    near_slots = ("P1",) if match_format == "singles" else ("P1", "P2")

    for i, s in enumerate(deduped):
        ts = float(s["timestamp_sec"])
        lbl = str(s.get("player_label", "P1")).upper()
        side = _side_of_player(lbl, match_format)
        act = query_swing_activity(swing_kinematics, ts, half_win_before=0.14, half_win_after=0.14)
        if not act:
            continue

        # Nearest active-court shuttle turnaround (if available)
        near_tr: Optional[Dict] = None
        if shuttle_turnarounds:
            best_tr_dt = 0.24
            for tr in shuttle_turnarounds:
                dt_tr = abs(float(tr.get("t_sec", -99.0)) - ts)
                if dt_tr < best_tr_dt:
                    best_tr_dt = dt_tr
                    near_tr = tr

        def _arm_activity(slot_name: str) -> Tuple[float, float]:
            d = act.get(slot_name) or {}
            sc = float(d.get("swing_score", 0.0))
            ws = float(d.get("wrist_speed", 0.0))
            arm = (0.55 * sc + 0.45 * min(4.0, ws / 1.5)) if ws > 0.0 else sc
            return sc, arm

        # 1) Same-side doubles partner tie-breaker
        if match_format == "doubles":
            partners = [p for p in ("P1", "P2") if side == "near" and p != lbl] + [
                p for p in ("P3", "P4") if side == "far" and p != lbl
            ]
            if partners:
                partner = partners[0]
                sc_cur, arm_cur = _arm_activity(lbl)
                sc_prt, arm_prt = _arm_activity(partner)
                tr_forbids = (
                    near_tr is not None
                    and near_tr.get("nearest_player") == lbl
                    and sc_cur >= 0.45
                )
                if (
                    not tr_forbids
                    and sc_prt >= 0.70
                    and sc_prt >= 1.9 * max(0.08, sc_cur)
                    and arm_prt >= 1.65 * max(0.08, arm_cur)
                ):
                    s["player_label"] = partner
                    s["pose_confirmed"] = True
                    s["pose_score"] = round(sc_prt, 3)
                    reassigned += 1
                    continue

        # 2) Cross-side rescue: unmistakable near-court jump/overhead/lunge miscredited to far court
        if side == "far":
            sc_far, _ = _arm_activity(lbl)
            best_near = None
            best_near_sc = -1.0
            for ns in near_slots:
                if ns in act:
                    sc_n, _ = _arm_activity(ns)
                    if sc_n > best_near_sc:
                        best_near_sc = sc_n
                        best_near = ns
            if best_near is not None and best_near_sc >= 1.35 and sc_far < 0.45:
                nd = act[best_near]
                near_ws = float(nd.get("wrist_speed", 0.0))
                near_pos = str(nd.get("pose_posture", "mid"))
                tr_confirms_near = (
                    near_tr is not None
                    and (near_tr.get("side") == "near" or near_tr.get("nearest_player") == best_near)
                )
                prev_was_far = (
                    i > 0
                    and _side_of_player(str(deduped[i - 1].get("player_label", "P1")).upper(), match_format) == "far"
                )
                strong_overhead_jump = (
                    near_pos == "overhead" and best_near_sc >= 1.55 and sc_far < 0.30
                )
                if (near_ws >= 1.7 or best_near_sc >= 1.85) and (
                    tr_confirms_near or prev_was_far or strong_overhead_jump
                ):
                    s["player_label"] = best_near
                    s["pose_confirmed"] = True
                    s["pose_score"] = round(best_near_sc, 3)
                    if near_pos in ("overhead", "mid", "underhand"):
                        s["contact_posture"] = near_pos
                    reassigned += 1

    if reassigned > 0:
        print(f"[FeatherIQ] Pose tie-breaker corrected {reassigned} hitter attribution(s).", flush=True)
    return reassigned


def _prune_same_side_ghosts(
    deduped: List[Dict],
    match_format: str,
    max_dt: float = 0.72,
    hard_min_dt: float = 0.35,
) -> List[Dict]:
    """
    Drop the weaker hit when two consecutive shots fall on the same side within max_dt.
    Inside [hard_min_dt, max_dt), preserve BOTH shots when both are independently
    pose-confirmed so rapid net exchanges and defensive blocks aren't wrongly deleted.
    """
    items = list(deduped)
    changed = True
    while changed and len(items) >= 2:
        changed = False
        for i in range(len(items) - 1):
            a = items[i]
            b = items[i + 1]
            side_a = _side_of_player(a["player_label"], match_format)
            side_b = _side_of_player(b["player_label"], match_format)
            dt = float(b["timestamp_sec"]) - float(a["timestamp_sec"])
            if side_a == side_b and dt < max_dt:
                both_pose_ok = bool(a.get("pose_confirmed", False)) and bool(b.get("pose_confirmed", False))
                if dt >= hard_min_dt and both_pose_ok:
                    continue
                pa = float(a.get("peak_strength", 0.0)) + 2.5 * float(a.get("pose_score", 0.0))
                pb = float(b.get("peak_strength", 0.0)) + 2.5 * float(b.get("pose_score", 0.0))
                if abs(pa - pb) > 0.8:
                    drop_idx = i if pa < pb else (i + 1)
                else:
                    qa = float(a.get("quality_score", 0.0))
                    qb = float(b.get("quality_score", 0.0))
                    drop_idx = i if qa < qb else (i + 1)
                items.pop(drop_idx)
                changed = True
                break
    return items


def _validate_and_refine_shot_types(
    deduped: List[Dict],
    match_format: str,
) -> List[Dict]:
    """
    Apply deterministic badminton geometry/timing guardrails so obvious misclassifications
    (Lift↔Drop, Drive↔Lift, Clear↔Smash, underhand Drop/Smash/Clear, non-Serve shot #1)
    are cleanly corrected.
    Each item must already carry start_x_m, start_y_m, landing_x_m, landing_y_m, dt_next, dist_m.
    """
    n = len(deduped)
    for i, s in enumerate(deduped):
        st = s["shot_type"]
        posture = s["contact_posture"]
        sy = float(s["start_y_m"])
        ly = float(s["landing_y_m"])
        dist_m = float(s["dist_m"])
        dt = s.get("dt_next")
        start_zone = _court_zone_for_y(sy)
        land_zone = _court_zone_for_y(ly)
        side_cur = _side_of_player(s["player_label"], match_format)
        is_opp = (i + 1 < n) and (_side_of_player(deduped[i + 1]["player_label"], match_format) != side_cur)

        # 0) Strict Serve invariant: ONLY Shot #1 (i == 0) can ever be a Serve
        if i > 0 and st == "Serve":
            if posture == "overhead":
                if (dt is not None and dt >= 0.75) or land_zone == "rear":
                    st = "Clear"
                elif land_zone == "front":
                    st = "Drop"
                else:
                    st = "Smash"
            elif start_zone == "front" and (land_zone == "front" or dist_m <= 4.6):
                st = "Net"
            elif dt is not None and dt <= 0.65:
                st = "Drive"
            else:
                st = "Lift"
            s["shot_type"] = st

        # 1) Opening shot #1 rule: normalize to Serve ONLY if not an aggressive overhead/high-swing return
        if (
            i == 0
            and abs(sy - NET_Y_M) >= 1.6
            and posture != "overhead"
            and not (float(s.get("pose_score", 0.0)) >= 1.30 and dt is not None and dt <= 0.65)
            and st in ("Drop", "Lift", "Drive", "Clear", "Net")
        ):
            s["shot_type"] = "Serve"
            continue

        # 6) Underhand Drop is physically a Net shot or Lift
        #    (preserve rear-baseline -> tight-forecourt Drop where noisy far pose misreads posture)
        if st == "Drop" and posture == "underhand":
            if not (start_zone == "rear" and abs(ly - NET_Y_M) <= 2.2):
                s["shot_type"] = (
                    "Net"
                    if (start_zone == "front" and (land_zone == "front" or dist_m <= 4.8))
                    else "Lift"
                )
            continue

        # 7) Underhand Smash cannot be a downward smash
        if st == "Smash" and posture == "underhand":
            s["shot_type"] = "Drive" if (dt is not None and dt <= 0.65) else "Lift"
            continue

        # 8) Underhand Clear is a Lift
        if st == "Clear" and posture == "underhand":
            s["shot_type"] = "Lift"
            continue

        # 9) Overhead Lift from mid/rear to rear is a Clear
        if st == "Lift" and posture == "overhead" and start_zone in ("mid", "rear") and land_zone == "rear":
            s["shot_type"] = "Clear"
            continue

        # 10) Overhead Drive from mid/rear is physically a Smash, Drop, or Clear
        if st == "Drive" and posture == "overhead" and start_zone in ("mid", "rear"):
            if dt is not None and dt <= 0.72:
                s["shot_type"] = "Smash"
            elif land_zone == "front":
                s["shot_type"] = "Drop"
            else:
                s["shot_type"] = "Clear"
            continue

        # 4a) Front-court underhand Drive/Drop -> Net (works on both mid-rally AND rally-ending shots!)
        if (
            start_zone == "front"
            and posture == "underhand"
            and st in ("Drive", "Drop")
            and (land_zone == "front" or dist_m <= 4.6)
            and (dt is None or dt >= 0.38)
        ):
            s["shot_type"] = "Net"
            continue

        if not is_opp or dt is None:
            continue

        # 2) Lift vs Drop disambiguation
        if (
            st == "Drop"
            and (
                (posture == "underhand" and start_zone == "front" and land_zone == "rear")
                or (dt >= 0.85 and abs(ly - NET_Y_M) >= 4.0 and posture != "overhead")
            )
        ):
            s["shot_type"] = "Lift"
            continue

        if (
            st == "Lift"
            and posture == "overhead"
            and start_zone in ("mid", "rear")
            and land_zone == "front"
            and abs(ly - NET_Y_M) <= 2.6
        ):
            s["shot_type"] = "Drop"
            continue

        # 2b) Clear-to-front disambiguation (overhead shot landing in opponent's forecourt is a Drop)
        if (
            st == "Clear"
            and posture == "overhead"
            and start_zone in ("mid", "rear")
            and land_zone == "front"
            and abs(ly - NET_Y_M) <= 2.6
            and 0.55 < dt <= 0.90
        ):
            s["shot_type"] = "Drop"
            continue

        # 3) Drive vs Lift/Clear disambiguation (fast flat mid-court exchange cannot be a high lift/clear)
        if st in ("Lift", "Clear") and posture == "mid" and dt <= 0.62 and dist_m >= 4.0:
            s["shot_type"] = "Drive"
            continue

        # 4b) Front-to-front short exchange -> Net (includes Drive & Drop)
        if start_zone == "front" and land_zone == "front" and dist_m <= 4.6:
            if st in ("Lift", "Clear", "Smash", "Drop"):
                s["shot_type"] = "Net"
                continue
            if st == "Drive" and (
                posture == "underhand"
                or dt >= 0.42
                or (abs(sy - NET_Y_M) <= 1.95 and abs(ly - NET_Y_M) <= 1.95 and posture != "overhead")
            ):
                s["shot_type"] = "Net"
                continue

        # 5) Clear vs Smash disambiguation (a smash cannot hang in the air >= 0.95s to the back baseline)
        if st == "Smash" and dt >= 0.95 and land_zone == "rear" and abs(ly - NET_Y_M) >= 4.2:
            s["shot_type"] = "Clear"
            continue

        # 5b) Fast overhead non-rear Clear -> Smash
        if (
            st == "Clear"
            and posture == "overhead"
            and start_zone in ("mid", "rear")
            and land_zone != "rear"
            and dt <= 0.55
            and dist_m >= 4.5
        ):
            s["shot_type"] = "Smash"
            continue

    return deduped


def _prune_stationary_boundary_ghosts(
    deduped: List[Dict],
    player_tracks: Optional[List[Dict[str, Dict]]],
    swing_kinematics: Optional[Dict],
    fps: float,
    duration_sec: float,
) -> List[Dict]:
    """
    Prune hallucinated shots at the start (standing pre-serve ready stance) or end
    (post-rally walking) when pose kinematics and court displacement show no active play.
    """
    if len(deduped) < 2:
        return deduped
    players_kin = (
        swing_kinematics.get("players")
        if isinstance(swing_kinematics, dict) and isinstance(swing_kinematics.get("players"), dict)
        else {}
    )
    if not players_kin:
        return deduped

    fps_safe = max(1.0, float(fps))

    def _has_pose_near(t_sec: float, tol: float = 0.25) -> bool:
        for samples in players_kin.values():
            for sm in samples:
                if abs(float(sm.get("t_sec", -99.0)) - t_sec) <= tol:
                    return True
        return False

    def _peak_kinematics(t_sec: float) -> Tuple[float, float, float]:
        act = query_swing_activity(swing_kinematics, t_sec, half_win_before=0.16, half_win_after=0.16)
        max_sc = max((float(d.get("swing_score", 0.0)) for d in act.values()), default=0.0)
        max_ws = max((float(d.get("wrist_speed", 0.0)) for d in act.values()), default=0.0)
        max_li = max((float(d.get("lunge_impulse", 0.0)) for d in act.values()), default=0.0)
        return max_sc, max_ws, max_li

    def _max_court_disp(t_lo: float, t_hi: float) -> Optional[float]:
        if not player_tracks:
            return None
        n_tr = len(player_tracks)
        f_lo = max(0, min(n_tr - 1, int(round(t_lo * fps_safe))))
        f_hi = max(f_lo, min(n_tr - 1, int(round(t_hi * fps_safe))))
        base = player_tracks[f_lo]
        if not base:
            return None
        max_d = 0.0
        has_pair = False
        for f_i in range(f_lo + 1, f_hi + 1):
            cur = player_tracks[f_i]
            for lbl, b_data in base.items():
                if lbl in cur and "court_m" in b_data and "court_m" in cur[lbl]:
                    bx, by = b_data["court_m"]
                    cx, cy = cur[lbl]["court_m"]
                    d = math.hypot(float(cx) - float(bx), float(cy) - float(by))
                    if d > max_d:
                        max_d = d
                    has_pair = True
        return max_d if has_pair else None

    items = list(deduped)

    # Guard against synthetic unit-test fixtures whose player_tracks never move at all
    clip_has_movement = any(
        (_max_court_disp(float(s["timestamp_sec"]), min(duration_sec, float(s["timestamp_sec"]) + 0.90)) or 0.0) >= 0.45
        for s in items
    )

    # 1) Leading pre-serve stationary ghost guard (do not bypass on loud off-court audio peaks)
    if clip_has_movement:
        while len(items) >= 2:
            first = items[0]
            t0 = float(first["timestamp_sec"])
            if not _has_pose_near(t0, tol=0.25):
                break
            max_sc, _, _ = _peak_kinematics(t0)
            disp = _max_court_disp(t0, min(duration_sec, t0 + 0.90))
            if max_sc < 0.55 and disp is not None and disp < 0.45:
                print(
                    f"[FeatherIQ] Stationary pre-serve guard removed ghost shot "
                    f"({first['player_label']} {first['shot_type']} at {t0:.2f}s, "
                    f"swing={max_sc:.2f}, disp={disp:.2f}m).",
                    flush=True,
                )
                items.pop(0)
            else:
                break

    # 2) Trailing post-rally stationary ghost guard (4.5s window; do not bypass on off-court audio)
    while len(items) >= 2:
        last = items[-1]
        tl = float(last["timestamp_sec"])
        if (duration_sec - tl) > 4.50:
            break
        if not _has_pose_near(tl, tol=0.25):
            break
        max_sc, max_ws, max_li = _peak_kinematics(tl)
        if max_sc < 0.55 and max_ws < 1.1 and max_li < 1.2:
            print(
                f"[FeatherIQ] Stationary post-rally guard removed ghost shot "
                f"({last['player_label']} {last['shot_type']} at {tl:.2f}s, "
                f"swing={max_sc:.2f}, wrist={max_ws:.2f}, lunge={max_li:.2f}).",
                flush=True,
            )
            items.pop()
        else:
            break

    return items


def prepare_shot_candidates(
    gemini_result: Dict,
    player_tracks: List[Dict[str, Dict]],
    audio_peaks: List[Dict[str, float]],
    fps: float,
    total_frames: int,
    match_format: str,
    swing_kinematics: Optional[Dict] = None,
    shuttle_turnarounds: Optional[List[Dict]] = None,
    shuttle_moving_times: Optional[List[float]] = None,
) -> List[Dict]:
    """
    Validate Gemini shot events, snap timestamps to pose-gated audio/visual candidates,
    apply pose hitter tie-breaking, relaxed ghost pruning, and 9 shot-type guardrails.
    Returns enriched shot dicts ready for windowed shuttle tracking & ODE speed fitting.
    """
    duration_sec = total_frames / max(1.0, float(fps))
    valid_labels = {"P1", "P2"} if match_format == "singles" else {"P1", "P2", "P3", "P4"}
    raw_shots = gemini_result.get("shots") if isinstance(gemini_result, dict) else []
    if not isinstance(raw_shots, list):
        raw_shots = []

    peak_times = [float(p["t_sec"]) for p in (audio_peaks or []) if "t_sec" in p]
    peak_strengths = [float(p.get("strength", 0.0)) for p in (audio_peaks or []) if "t_sec" in p]
    peak_pose_ok = [bool(p.get("pose_confirmed", False)) for p in (audio_peaks or []) if "t_sec" in p]
    peak_pose_sc = [float(p.get("pose_score", 0.0)) for p in (audio_peaks or []) if "t_sec" in p]
    used_peaks: set[int] = set()

    cleaned: List[Dict] = []
    for item in raw_shots:
        if not isinstance(item, dict):
            continue
        try:
            t_sec = float(item.get("timestamp_sec", 0.0))
        except Exception:
            continue
        t_sec = max(0.0, min(duration_sec, t_sec))

        # Snap to best unused pose-gated audio/visual peak within +-0.20s
        matched_strength = 0.0
        pose_confirmed = False
        pose_score = 0.0
        if peak_times:
            best_p_idx = -1
            best_score = float("inf")
            for p_i, pt in enumerate(peak_times):
                if p_i in used_peaks:
                    continue
                dt = abs(pt - t_sec)
                if dt <= 0.20:
                    p_str = peak_strengths[p_i]
                    score = dt - 0.008 * min(p_str, 15.0) - (0.015 if peak_pose_ok[p_i] else 0.0)
                    if score < best_score:
                        best_score = score
                        best_p_idx = p_i
            if best_p_idx >= 0:
                used_peaks.add(best_p_idx)
                t_sec = max(0.0, min(duration_sec, peak_times[best_p_idx]))
                matched_strength = peak_strengths[best_p_idx]
                pose_confirmed = peak_pose_ok[best_p_idx]
                pose_score = peak_pose_sc[best_p_idx]

        lbl = str(item.get("player_label") or "").strip().upper()
        if lbl not in valid_labels:
            lbl = "P1"

        # Query pose directly if peak wasn't already pose-tagged
        if isinstance(swing_kinematics, dict) and swing_kinematics.get("players") and pose_score <= 0.0:
            act_s = query_swing_activity(swing_kinematics, t_sec, half_win_before=0.16, half_win_after=0.14)
            if act_s:
                best_sl = max(act_s.keys(), key=lambda k: float(act_s[k]["swing_score"]))
                pose_score = float(act_s[best_sl]["swing_score"])
                if pose_score >= 0.42:
                    pose_confirmed = True

        shot_type = _normalize_shot_type(str(item.get("shot_type") or "Drive"))
        try:
            q_score = max(0.0, min(10.0, float(item.get("quality_score", 6.5))))
        except Exception:
            q_score = 6.5
        is_err = bool(item.get("is_unforced_error", False))
        posture = str(item.get("contact_posture") or "mid").strip().lower()
        if posture not in ("overhead", "mid", "underhand"):
            posture = "mid"
        notes = str(item.get("notes") or "").strip()[:120]
        cleaned.append(
            {
                "timestamp_sec": t_sec,
                "player_label": lbl,
                "shot_type": shot_type,
                "quality_score": round(q_score, 1),
                "is_unforced_error": is_err,
                "contact_posture": posture,
                "notes": notes,
                "peak_strength": matched_strength,
                "pose_confirmed": pose_confirmed,
                "pose_score": round(pose_score, 3),
            }
        )

    cleaned.sort(key=lambda s: s["timestamp_sec"])

    # Drop duplicate hits closer than 0.20s
    deduped: List[Dict] = []
    for s in cleaned:
        if deduped and (s["timestamp_sec"] - deduped[-1]["timestamp_sec"]) < 0.20:
            cur_rank = float(s.get("peak_strength", 0.0)) + 2.5 * float(s.get("pose_score", 0.0))
            prev_rank = float(deduped[-1].get("peak_strength", 0.0)) + 2.5 * float(deduped[-1].get("pose_score", 0.0))
            if cur_rank > prev_rank:
                deduped[-1] = s
            continue
        deduped.append(s)

    # Pose + shuttle hitter tie-breaker (same-side partner + cross-side rescue)
    _apply_pose_hitter_tiebreaker(
        deduped, match_format, swing_kinematics, shuttle_turnarounds=shuttle_turnarounds
    )

    # Near-court pose posture fusion: override hallucinated Gemini postures when near-court wrist pose contradicts
    if isinstance(swing_kinematics, dict) and swing_kinematics.get("players"):
        for s in deduped:
            lbl = str(s.get("player_label", "P1")).upper()
            if _side_of_player(lbl, match_format) != "near":
                continue
            act_p = query_swing_activity(swing_kinematics, float(s["timestamp_sec"]), 0.14, 0.14).get(lbl)
            if not act_p or act_p.get("wrist_px") is None:
                continue
            p_sc = float(act_p.get("swing_score", 0.0))
            p_ws = float(act_p.get("wrist_speed", 0.0))
            p_pos = str(act_p.get("pose_posture", "mid"))
            cur_pos = str(s.get("contact_posture", "mid"))
            if p_sc >= 0.45 and p_pos == "underhand" and cur_pos != "underhand":
                s["contact_posture"] = "underhand"
            elif p_sc >= 0.65 and p_ws >= 1.45 and p_pos == "overhead" and cur_pos != "overhead":
                s["contact_posture"] = "overhead"

    # Relaxed same-side ghost pruning (preserves rapid pose-confirmed exchanges/blocks)
    deduped = _prune_same_side_ghosts(deduped, match_format, max_dt=0.72, hard_min_dt=0.35)

    # Stationary pre-serve & post-rally boundary ghost pruning
    deduped = _prune_stationary_boundary_ghosts(
        deduped, player_tracks, swing_kinematics, fps, duration_sec
    )

    # Deterministic dead-ball tail pruning when TrackNetV3 shows zero active shuttle flight at clip end
    if shuttle_moving_times and len(deduped) >= 2:
        while len(deduped) >= 2:
            last_s = deduped[-1]
            t_last = float(last_s["timestamp_sec"])
            if (duration_sec - t_last) > 1.55:
                break
            has_shuttle_near = any(abs(mt - t_last) <= 0.55 for mt in shuttle_moving_times)
            if (
                not has_shuttle_near
                and float(last_s.get("pose_score", 0.0)) < 0.55
                and float(last_s.get("peak_strength", 0.0)) < 3.0
            ):
                print(
                    f"[FeatherIQ] Dead-ball tail pruning removed post-rally ghost shot "
                    f"({last_s['player_label']} {last_s['shot_type']} at {t_last:.2f}s).",
                    flush=True,
                )
                deduped.pop()
            else:
                break

    n = len(deduped)
    for i, s in enumerate(deduped):
        f_i = max(0, min(max(0, total_frames - 1), int(round(s["timestamp_sec"] * fps))))
        sx, sy = _player_court_pos_at_frame(player_tracks, f_i, s["player_label"], match_format)
        s["hit_frame"] = f_i
        s["start_x_m"] = sx
        s["start_y_m"] = sy
        if i + 1 < n:
            nxt = deduped[i + 1]
            f_next = max(0, min(max(0, total_frames - 1), int(round(nxt["timestamp_sec"] * fps))))
            ex, ey = _player_court_pos_at_frame(player_tracks, f_next, nxt["player_label"], match_format)
            s["end_frame"] = f_next
            s["landing_x_m"] = ex
            s["landing_y_m"] = ey
            s["dt_next"] = float(nxt["timestamp_sec"] - s["timestamp_sec"])
            s["dist_m"] = math.hypot(ex - sx, ey - sy)
        else:
            side_i = _side_of_player(s["player_label"], match_format)
            end_f = min(max(0, total_frames - 1), f_i + int(round(0.9 * fps)))
            opp_labels = [
                lbl for lbl in valid_labels if _side_of_player(lbl, match_format) != side_i
            ]
            opp_pts = []
            if player_tracks:
                pdata = player_tracks[min(len(player_tracks) - 1, end_f)]
                opp_pts = [pdata[lbl]["court_m"] for lbl in opp_labels if lbl in pdata]
            if opp_pts:
                lx, ly = _clamp_court_xy(
                    sum(p[0] for p in opp_pts) / len(opp_pts),
                    sum(p[1] for p in opp_pts) / len(opp_pts),
                )
            else:
                lx, ly = (3.05, 3.0 if side_i == "near" else 10.4)
            s["end_frame"] = end_f
            s["landing_x_m"] = lx
            s["landing_y_m"] = ly
            s["dt_next"] = None
            s["dist_m"] = math.hypot(lx - sx, ly - sy)

    _validate_and_refine_shot_types(deduped, match_format)
    return deduped


def _align_shot_sides_viterbi(
    deduped: List[Dict],
    match_format: str,
    player_tracks: Optional[List[Dict[str, Dict]]],
    swing_kinematics: Optional[Dict],
    shuttle_windows: Optional[List[Dict]],
    model_used: Optional[str],
    total_frames: int,
    fps: float,
) -> int:
    """
    Use Viterbi DP to enforce realistic badminton Near/Far alternation while fusing:
      - Gemini side prediction (down-weighted when Pass 1 fell back to flash-lite)
      - Pose swing kinematics (strong near/far arm swings)
      - TrackNetV3 early post-hit shuttle release proximity
    """
    n = len(deduped)
    if n < 2:
        return 0

    is_lite = "lite" in str(model_used or "").lower()
    w_gem = 0.45 if is_lite else 1.45
    near_slots = ("P1",) if match_format == "singles" else ("P1", "P2")
    far_slots = ("P2",) if match_format == "singles" else ("P3", "P4")

    emissions: List[Tuple[float, float]] = []
    act_cache: List[Dict] = []
    rel_cache: List[Tuple[Optional[str], Optional[str], float]] = []

    for i, s in enumerate(deduped):
        t_i = float(s["timestamp_sec"])
        hit_f_i = int(s.get("hit_frame", max(0, min(max(0, total_frames - 1), int(round(t_i * fps))))))
        cur_side = _side_of_player(s["player_label"], match_format)

        em_near = w_gem if cur_side == "near" else 0.0
        em_far = w_gem if cur_side == "far" else 0.0

        act = (
            query_swing_activity(swing_kinematics, t_i, half_win_before=0.16, half_win_after=0.14)
            if isinstance(swing_kinematics, dict) and swing_kinematics.get("players")
            else {}
        )
        act_cache.append(act)
        if act:
            sc_near = max((float(act[sl]["swing_score"]) for sl in near_slots if sl in act), default=0.0)
            sc_far = max((float(act[sl]["swing_score"]) for sl in far_slots if sl in act), default=0.0)
            if sc_near >= 0.85 and sc_near >= 2.2 * max(0.05, sc_far):
                em_near += min(1.6, 0.8 * sc_near)
            if sc_far >= 0.65 and sc_far >= 1.8 * max(0.05, sc_near):
                em_far += min(1.6, 0.95 * sc_far)

        rel_side, rel_lbl, rel_conf = (None, None, 0.0)
        if shuttle_windows is not None and i < len(shuttle_windows):
            obs = shuttle_windows[i].get("obs") or []
            if obs:
                rel_side, rel_lbl, rel_conf = infer_shuttle_release_side(
                    obs, player_tracks, hit_f_i, match_format=match_format
                )
        rel_cache.append((rel_side, rel_lbl, rel_conf))
        if rel_side == "near":
            em_near += 1.6 * rel_conf
        elif rel_side == "far":
            em_far += 1.6 * rel_conf

        emissions.append((em_near, em_far))

    # Viterbi DP over states: 0 = "near", 1 = "far"
    dp = [[0.0, 0.0] for _ in range(n)]
    back = [[0, 0] for _ in range(n)]
    dp[0][0] = emissions[0][0]
    dp[0][1] = emissions[0][1]

    for i in range(1, n):
        dt = float(deduped[i]["timestamp_sec"]) - float(deduped[i - 1]["timestamp_sec"])
        same_pen = -2.2 if dt >= 0.35 else -0.8
        for cur in (0, 1):
            em = emissions[i][cur]
            cand_0 = dp[i - 1][0] + (same_pen if cur == 0 else 0.0) + em
            cand_1 = dp[i - 1][1] + (same_pen if cur == 1 else 0.0) + em
            if cand_0 >= cand_1:
                dp[i][cur] = cand_0
                back[i][cur] = 0
            else:
                dp[i][cur] = cand_1
                back[i][cur] = 1

    opt_states = [0] * n
    opt_states[n - 1] = 0 if dp[n - 1][0] >= dp[n - 1][1] else 1
    for i in range(n - 2, -1, -1):
        opt_states[i] = back[i + 1][opt_states[i + 1]]

    flipped = 0
    valid_labels = {"P1", "P2"} if match_format == "singles" else {"P1", "P2", "P3", "P4"}
    for i, s in enumerate(deduped):
        opt_side = "near" if opt_states[i] == 0 else "far"
        cur_side = _side_of_player(s["player_label"], match_format)
        if opt_side == cur_side:
            continue
        if match_format == "singles":
            new_lbl = "P1" if opt_side == "near" else "P2"
        else:
            side_slots = near_slots if opt_side == "near" else far_slots
            rel_side, rel_lbl, _ = rel_cache[i]
            act = act_cache[i]
            if rel_side == opt_side and rel_lbl in side_slots:
                new_lbl = rel_lbl
            elif act and any(sl in act for sl in side_slots):
                avail = [sl for sl in side_slots if sl in act]
                new_lbl = max(avail, key=lambda sl: float(act[sl]["swing_score"]))
            else:
                new_lbl = side_slots[0]
        s["player_label"] = new_lbl
        flipped += 1

    if flipped > 0:
        # Refresh court coordinates and deterministic shot-type guardrails after side reassignment
        for i, s in enumerate(deduped):
            f_i = int(s.get("hit_frame", max(0, min(max(0, total_frames - 1), int(round(s["timestamp_sec"] * fps))))))
            sx, sy = _player_court_pos_at_frame(player_tracks or [], f_i, s["player_label"], match_format)
            s["hit_frame"] = f_i
            s["start_x_m"] = sx
            s["start_y_m"] = sy
            if i + 1 < n:
                nxt = deduped[i + 1]
                f_next = int(nxt.get("hit_frame", max(0, min(max(0, total_frames - 1), int(round(nxt["timestamp_sec"] * fps))))))
                ex, ey = _player_court_pos_at_frame(player_tracks or [], f_next, nxt["player_label"], match_format)
                s["end_frame"] = f_next
                s["landing_x_m"] = ex
                s["landing_y_m"] = ey
                s["dt_next"] = float(nxt["timestamp_sec"] - s["timestamp_sec"])
                s["dist_m"] = math.hypot(ex - sx, ey - sy)
            else:
                side_i = _side_of_player(s["player_label"], match_format)
                end_f = min(max(0, total_frames - 1), f_i + int(round(0.9 * fps)))
                opp_labels = [lbl for lbl in valid_labels if _side_of_player(lbl, match_format) != side_i]
                opp_pts = []
                if player_tracks:
                    pdata = player_tracks[min(len(player_tracks) - 1, end_f)]
                    opp_pts = [pdata[lbl]["court_m"] for lbl in opp_labels if lbl in pdata]
                if opp_pts:
                    lx, ly = _clamp_court_xy(
                        sum(p[0] for p in opp_pts) / len(opp_pts),
                        sum(p[1] for p in opp_pts) / len(opp_pts),
                    )
                else:
                    lx, ly = (3.05, 3.0 if side_i == "near" else 10.4)
                s["end_frame"] = end_f
                s["landing_x_m"] = lx
                s["landing_y_m"] = ly
                s["dt_next"] = None
                s["dist_m"] = math.hypot(lx - sx, ly - sy)
        _validate_and_refine_shot_types(deduped, match_format)
        print(
            f"[FeatherIQ] Viterbi side alignment corrected {flipped} shot(s) (model={model_used}).",
            flush=True,
        )
    return flipped


def _refine_shot_type_with_kinematics(
    s: Dict,
    kin: Dict,
    shot_idx: int,
    has_opp_next: bool,
) -> Optional[str]:
    """
    Use a well-anchored TrackNetV3 2D drag ODE trajectory fit to correct clear
    shot-type misclassifications (e.g., 340 km/h Smash mislabeled as Drive).
    """
    st = str(s.get("shot_type") or "")
    if shot_idx == 0 and st == "Serve":
        return None
    med_err = kin.get("med_err")
    v0 = kin.get("raw_speed_kmh")
    th = kin.get("theta_deg")
    z_max = kin.get("z_max_m")
    if med_err is None or v0 is None or th is None:
        return None
    if med_err > 0.95 or not (18.0 <= float(v0) <= 460.0):
        return None

    v0_f = float(v0)
    th_f = float(th)
    pos = str(s.get("contact_posture") or "mid")
    sy_f = float(s.get("start_y_m", 6.7))
    ly_f = float(s.get("landing_y_m", 6.7))
    sz = _court_zone_for_y(sy_f)
    lz = _court_zone_for_y(ly_f)
    dist_f = (
        float(s["dist_m"])
        if s.get("dist_m") is not None
        else abs(ly_f - sy_f)
    )
    dt = s.get("dt_next") if has_opp_next else None

    # High-speed downward mid/rear attack -> Smash (never underhand or same-side short)
    if (
        st in ("Drive", "Drop", "Clear", "Lift")
        and sz in ("mid", "rear")
        and pos in ("overhead", "mid")
        and dist_f >= 2.2
        and v0_f >= 235.0
        and th_f <= 6.0
        and (dt is None or float(dt) <= 0.85)
    ):
        return "Smash"

    # Fast flat mid/rear drive -> Drive
    if (
        st in ("Clear", "Lift")
        and sz in ("mid", "rear")
        and 140.0 <= v0_f <= 310.0
        and -6.0 <= th_f <= 16.0
        and (dt is not None and float(dt) <= 0.65)
        and (z_max is None or float(z_max) <= 2.9)
    ):
        return "Drive"

    # High-arc deep shot -> Clear / Lift
    if (
        st in ("Drive", "Drop", "Smash")
        and z_max is not None
        and float(z_max) >= 3.4
        and th_f >= 24.0
        and (dt is None or float(dt) >= 0.75)
        and lz == "rear"
    ):
        return "Clear" if pos == "overhead" else "Lift"

    # Soft front-to-front shot -> Net
    if (
        st in ("Drive", "Lift", "Clear", "Drop")
        and sz == "front"
        and lz == "front"
        and v0_f <= 95.0
        and (z_max is None or float(z_max) <= 2.7)
    ):
        return "Net"

    # Soft overhead mid/rear to front -> Drop
    if (
        st in ("Clear", "Smash", "Lift")
        and sz in ("mid", "rear")
        and lz == "front"
        and pos == "overhead"
        and 45.0 <= v0_f <= 165.0
        and th_f <= 24.0
    ):
        return "Drop"

    return None


def build_shots_and_speeds(
    gemini_result: Dict,
    player_tracks: List[Dict[str, Dict]],
    audio_peaks: List[Dict[str, float]],
    fps: float,
    total_frames: int,
    match_format: str,
    shot_event_cls,
    swing_kinematics: Optional[Dict] = None,
    shuttle_windows: Optional[List[Dict]] = None,
    H_inv_list: Optional[List[np.ndarray]] = None,
    prepared_shots: Optional[List[Dict]] = None,
    H_list: Optional[List[np.ndarray]] = None,
    shuttle_turnarounds: Optional[List[Dict]] = None,
    shuttle_moving_times: Optional[List[float]] = None,
    allow_endpoint_fallback: bool = False,
    skip_viterbi: bool = False,
) -> Tuple[List, float, float]:
    """
    Build ShotEvent objects, align Near/Far sides via Viterbi DP (fusing Gemini, pose,
    and TrackNetV3 release proximity), refine shot types using ODE kinematics, and emit
    observation-anchored `tracked_drag_ode` speeds (`unavailable` when untracked unless
    `allow_endpoint_fallback=True`).
    """
    duration_sec = total_frames / max(1.0, float(fps))
    model_used = gemini_result.get("_model_used") if isinstance(gemini_result, dict) else None
    deduped = (
        prepared_shots
        if prepared_shots is not None
        else prepare_shot_candidates(
            gemini_result=gemini_result,
            player_tracks=player_tracks,
            audio_peaks=audio_peaks,
            fps=fps,
            total_frames=total_frames,
            match_format=match_format,
            swing_kinematics=swing_kinematics,
            shuttle_turnarounds=shuttle_turnarounds,
            shuttle_moving_times=shuttle_moving_times,
        )
    )

    if not skip_viterbi:
        _align_shot_sides_viterbi(
            deduped=deduped,
            match_format=match_format,
            player_tracks=player_tracks,
            swing_kinematics=swing_kinematics,
            shuttle_windows=shuttle_windows,
            model_used=model_used,
            total_frames=total_frames,
            fps=fps,
        )

    n = len(deduped)
    shot_events = []
    for i, s in enumerate(deduped):
        side_i = _side_of_player(s["player_label"], match_format)
        has_opp_next = False
        end_posture = "mid"
        if i + 1 < n:
            nxt = deduped[i + 1]
            has_opp_next = _side_of_player(nxt["player_label"], match_format) != side_i
            end_posture = nxt["contact_posture"]

        speed_kmh: Optional[float] = None
        speed_mph: Optional[float] = None
        speed_prov = "unavailable"

        # 1) Observation-anchored soft_l1 2D drag ODE + kinematics shot-type refinement
        if shuttle_windows is not None and H_inv_list and i < len(shuttle_windows):
            obs = shuttle_windows[i].get("obs") or []
            if len(obs) >= 3:
                hit_f_i = int(s["hit_frame"])
                H_hit_f = (
                    H_list[min(max(0, hit_f_i), len(H_list) - 1)]
                    if H_list
                    else None
                )
                kin = solve_shuttle_kinematics_from_observations(
                    obs=obs,
                    H_inv_list=H_inv_list,
                    fps=fps,
                    hit_frame=hit_f_i,
                    sx_m=float(s["start_x_m"]),
                    sy_m=float(s["start_y_m"]),
                    ex_m=float(s["landing_x_m"]),
                    ey_m=float(s["landing_y_m"]),
                    shot_type=s["shot_type"],
                    dt_flight=float(s["dt_next"]) if (has_opp_next and s["dt_next"] is not None) else None,
                    start_posture=s["contact_posture"],
                    end_posture=end_posture,
                    has_opp_endpoint=has_opp_next,
                    shot_label=f"#{i + 1} {s['shot_type']}",
                    wrist_px=shuttle_windows[i].get("wrist_px"),
                    H_hit=H_hit_f,
                    log_fallback=False,
                )
                speed_kmh = kin["speed_kmh"]
                speed_prov = kin["provenance"]

                refined_type = _refine_shot_type_with_kinematics(s, kin, i, has_opp_next)
                if refined_type is not None and refined_type != s["shot_type"]:
                    old_st = s["shot_type"]
                    s["shot_type"] = refined_type
                    print(
                        f"[FeatherIQ] Kinematics refined shot #{i + 1}: {old_st} -> {refined_type} "
                        f"(v0={kin['raw_speed_kmh']:.1f} km/h, theta={kin['theta_deg']:.1f} deg, "
                        f"med_err={kin['med_err']:.2f}).",
                        flush=True,
                    )
                    if speed_kmh is None and kin["reject_reason"] == "type_bounds" and kin["raw_speed_kmh"] is not None:
                        lo_kmh, hi_kmh = SHOT_SPEED_BOUNDS_KMH.get(refined_type, (18.0, 460.0))
                        v0_raw = float(kin["raw_speed_kmh"])
                        if lo_kmh <= v0_raw <= hi_kmh:
                            speed_kmh = round(v0_raw, 1)
                            speed_prov = "tracked_drag_ode"

                if speed_kmh is None and kin["reject_reason"] is not None:
                    z_net_s = f"{kin['z_net_m']:.2f}m" if kin["z_net_m"] is not None else "n/a"
                    v0_disp = f"{kin['raw_speed_kmh']:.1f}" if kin["raw_speed_kmh"] is not None else "n/a"
                    me_disp = f"{kin['med_err']:.2f}" if kin["med_err"] is not None else "n/a"
                    print(
                        f"[FeatherIQ] Tracked ODE unavailable (#{i + 1} {s['shot_type']}, n={len(obs)}): "
                        f"{kin['reject_reason']} (v0={v0_disp} km/h, med_err={me_disp}, z_net={z_net_s})",
                        flush=True,
                    )

        # 2) Optional endpoint-only fallback (disabled by default in Pass 3 to avoid noisy estimates)
        if allow_endpoint_fallback and speed_kmh is None and has_opp_next and s["dt_next"] is not None:
            speed_kmh, speed_prov = solve_shuttle_launch_speed_kmh(
                dist_m=float(s["dist_m"]),
                dt_flight=float(s["dt_next"]),
                shot_type=s["shot_type"],
                start_posture=s["contact_posture"],
                end_posture=end_posture,
                sy_m=float(s["start_y_m"]),
                ey_m=float(s["landing_y_m"]),
            )

        if speed_kmh is not None:
            speed_mph = round(speed_kmh * 0.621371, 1)

        shot_events.append(
            shot_event_cls(
                shot_number=i + 1,
                player_label=s["player_label"],
                shot_type=s["shot_type"],
                speed_kmh=speed_kmh,
                speed_mph=speed_mph,
                quality_score=s["quality_score"],
                landing_x_m=s["landing_x_m"],
                landing_y_m=s["landing_y_m"],
                timestamp_sec=round(s["timestamp_sec"], 3),
                is_unforced_error=s["is_unforced_error"],
                notes=s["notes"],
                hit_frame=int(s["hit_frame"]),
                end_frame=int(s["end_frame"]),
                start_x_m=float(s["start_x_m"]),
                start_y_m=float(s["start_y_m"]),
                contact_posture=s["contact_posture"],
                court_zone=_court_zone_for_y(float(s["start_y_m"])),
                speed_provenance=speed_prov,
            )
        )

    try:
        r_start = float(gemini_result.get("rally_start_sec"))
    except Exception:
        r_start = shot_events[0].timestamp_sec if shot_events else 0.0
    try:
        r_end = float(gemini_result.get("rally_end_sec"))
    except Exception:
        r_end = (shot_events[-1].timestamp_sec + 1.0) if shot_events else duration_sec

    if shot_events:
        r_start = max(0.0, min(r_start, shot_events[0].timestamp_sec))
        r_end = max(r_end, shot_events[-1].timestamp_sec + 0.5)
    r_start = round(max(0.0, min(duration_sec, r_start)), 3)
    r_end = round(max(r_start, min(duration_sec, r_end)), 3)

    return shot_events, r_start, r_end
