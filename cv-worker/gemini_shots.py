"""
FeatherIQ Audio Impact DSP + Gemini Multimodal Shot AI
1. Detects sharp racket-string acoustic impact peaks via bandpass RMS envelope.
2. Renders a compact P1-P4 labeled preview clip with a live timestamp watermark.
3. Queries Gemini multimodal video+audio understanding for structured shot events.
4. Snaps shots to acoustic peaks and computes honest AVG HORIZONTAL EST. speeds
   from court-to-court player coordinates between consecutive opposite-side hits.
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
from scipy.signal import butter, find_peaks, sosfiltfilt

COURT_WIDTH_M = 6.1
COURT_LENGTH_M = 13.4
NET_Y_M = 6.7

ALL_SHOT_TYPES = ("Serve", "Clear", "Lift", "Drop", "Drive", "Smash", "Net")
_SHOT_TYPE_MAP = {
    "serve": "Serve",
    "service": "Serve",
    "clear": "Clear",
    "high clear": "Clear",
    "lift": "Lift",
    "lob": "Lift",
    "drop": "Drop",
    "dropshot": "Drop",
    "drop shot": "Drop",
    "drive": "Drive",
    "push": "Drive",
    "smash": "Smash",
    "jump smash": "Smash",
    "net": "Net",
    "net shot": "Net",
    "net kill": "Net",
    "dribble": "Net",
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
    """Extract sharp racket-string acoustic impact peaks via bandpass RMS envelope."""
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
        hi = min(7500.0, 0.45 * float(sr))
        lo = min(1200.0, hi * 0.5)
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
    height_thr = max(3.0 * global_med, 0.02)
    prom_thr = max(1.8 * global_med, 0.012)
    peaks, _ = find_peaks(rms, height=height_thr, prominence=prom_thr, distance=26)

    items: List[Dict[str, float]] = []
    for p in peaks:
        t_sec = (float(starts[p]) + 0.5 * win) / float(sr)
        strength = float(rms[p]) / max(global_med, 1e-6)
        items.append({"t_sec": round(t_sec, 3), "strength": round(strength, 2)})

    if len(items) > 80:
        items.sort(key=lambda x: x["strength"], reverse=True)
        items = items[:80]
    items.sort(key=lambda x: x["t_sec"])
    return items


def render_labeled_preview_video(
    video_path: Path,
    player_tracks: List[Dict[str, Dict]],
    fps: float,
    out_preview_path: Path,
    target_fps: float = 15.0,
    max_long_edge: int = 640,
) -> None:
    """Render a compact H.264 preview clip with P1-P4 pills, timer watermark, and audio."""
    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        raise RuntimeError(f"Could not open video for Gemini preview: {video_path}")

    orig_w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    orig_h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    scale = min(1.0, float(max_long_edge) / float(max(orig_w, orig_h)))
    pw = max(2, int(round((orig_w * scale) / 2.0)) * 2)
    ph = max(2, int(round((orig_h * scale) / 2.0)) * 2)
    sx = pw / float(max(1, orig_w))
    sy = ph / float(max(1, orig_h))

    out_fps = min(float(target_fps), max(1.0, float(fps)))
    step = max(1, int(round(float(fps) / out_fps)))
    eff_fps = float(fps) / float(step)
    with_audio = _has_audio_stream(video_path)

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
            "26",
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
                small = cv2.resize(frame, (pw, ph), interpolation=cv2.INTER_AREA)
                t_sec = frame_idx / max(1.0, float(fps))
                # Draw compact P1-P4 overhead pills
                pdata = player_tracks[frame_idx] if frame_idx < len(player_tracks) else {}
                for lbl in sorted(pdata.keys()):
                    hx, hy = pdata[lbl]["head_px"]
                    px = int(round(hx * sx))
                    py = int(round(hy * sy))
                    col = PREVIEW_PLAYER_COLORS_BGR.get(lbl, (255, 255, 255))
                    bx0 = max(2, min(pw - 34, px - 15))
                    by0 = max(2, min(ph - 18, py - 20))
                    cv2.rectangle(small, (bx0, by0), (bx0 + 30, by0 + 16), (20, 20, 20), -1)
                    cv2.rectangle(small, (bx0, by0), (bx0 + 3, by0 + 16), col, -1)
                    cv2.putText(
                        small,
                        lbl,
                        (bx0 + 6, by0 + 12),
                        cv2.FONT_HERSHEY_SIMPLEX,
                        0.40,
                        (255, 255, 255),
                        1,
                        cv2.LINE_AA,
                    )
                # Draw top-center timestamp watermark so Gemini can anchor exact times
                t_str = f"t = {t_sec:05.2f}s"
                (tw, th), _ = cv2.getTextSize(t_str, cv2.FONT_HERSHEY_SIMPLEX, 0.55, 1)
                tx = (pw - tw) // 2
                ty = 26
                cv2.rectangle(small, (tx - 8, ty - th - 6), (tx + tw + 8, ty + 6), (15, 15, 15), -1)
                cv2.putText(
                    small,
                    t_str,
                    (tx, ty),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.55,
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


def analyze_shots_with_gemini(
    preview_path: Path,
    duration_sec: float,
    match_format: str,
    players_tracked: List[str],
    audio_peaks: List[Dict[str, float]],
    progress_callback: Optional[Callable[[int, str], None]] = None,
) -> Dict:
    """Upload preview clip to Gemini Files API and classify rally shots + timestamps."""
    api_key = os.getenv("GEMINI_API_KEY", "").strip()
    if not api_key:
        print("[FeatherIQ] GEMINI_API_KEY not set; skipping Gemini video shot analysis.")
        return {"rally_start_sec": 0.0, "rally_end_sec": duration_sec, "shots": []}

    valid_players = players_tracked or (
        ["P1", "P2"] if match_format == "singles" else ["P1", "P2", "P3", "P4"]
    )
    near_side = ["P1"] if match_format == "singles" else ["P1", "P2"]
    far_side = ["P2"] if match_format == "singles" else ["P3", "P4"]

    peaks_str = (
        json.dumps(audio_peaks)
        if audio_peaks
        else "[] (no sharp audio peaks detected; rely on visual swings and shuttle motion)"
    )

    prompt = f"""You are a precise badminton video analyst reviewing a {duration_sec:.1f}-second {match_format} rally clip.

The video already has:
1. Overhead player ID badges baked above each player's head: {', '.join(valid_players)}.
   - Near side of the net: {', '.join(near_side)}.
   - Far side of the net: {', '.join(far_side)}.
2. A live clock watermark at top-center (`t = XX.XXs`) matching the exact timestamp in seconds.

Candidate acoustic racket-impact peaks detected from the audio track (seconds + signal strength vs median noise floor):
{peaks_str}

Instructions:
- Identify EVERY real shuttlecock hit in the main rally, from the serve (`rally_start_sec`) through the final hit (`rally_end_sec`).
- Stop counting shots once the shuttle hits the floor or net (dead ball). Do NOT include warm-up bounces or picking up the shuttle.
- Use the candidate audio peaks as timing anchors to snap `timestamp_sec` to the exact racket-pop moment, but:
  * Ignore false audio peaks caused by shoe squeaks, voices, applause, or floor bounces.
  * STILL include soft net shots, gentle drops, or blocks even if their audio peak was quiet or missing.
- Ensure realistic badminton alternation: consecutive shots MUST alternate between the near side ({'/'.join(near_side)}) and the far side ({'/'.join(far_side)}).
- Choose `player_label` ONLY from {valid_players} based on who actually swings and contacts the shuttle at that timestamp.
- Choose `shot_type` ONLY from: ["Serve", "Clear", "Lift", "Drop", "Drive", "Smash", "Net"]:
  * `Serve`: The opening shot starting the rally.
  * `Clear`: High, deep arc pushed to the opponent's backcourt.
  * `Lift`: Defensive upward shot hit from below net height (usually near the front/midcourt) high to the backcourt.
  * `Drop`: Soft downward or arcing shot from mid/rear court landing gently close to the opponent's net.
  * `Drive`: Flat, fast horizontal exchange skimming near net-tape height.
  * `Smash`: Steep, aggressive, high-speed downward overhead strike.
  * `Net`: Soft touch shot exchanged right at the net.
- For `contact_posture`, use one of: `"overhead"`, `"mid"`, `"underhand"`.
- Rate `quality_score` from 0.0 to 10.0 and set `is_unforced_error` true only on an obvious net error or shot sent long/wide.
- Keep `notes` concise (<= 10 words per shot).

Return ONLY valid JSON matching the required schema."""

    if progress_callback is not None:
        progress_callback(56, "Uploading preview clip to Gemini AI")

    client = genai.Client(api_key=api_key)
    uploaded = None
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
            uploaded = client.files.get(name=uploaded.name)

        if progress_callback is not None:
            progress_callback(60, "Classifying shots with Gemini AI")

        primary_model = os.getenv("GEMINI_SHOT_MODEL", "gemini-4-hydrogen").strip() or "gemini-4-hydrogen"
        models_to_try = [primary_model]
        if primary_model != "gemini-3.5-flash-lite":
            models_to_try.append("gemini-3.5-flash-lite")

        last_exc: Optional[Exception] = None
        for model_name in models_to_try:
            try:
                print(f"[FeatherIQ] Querying Gemini shot classifier ({model_name})...")
                interaction = client.interactions.create(
                    model=model_name,
                    input=[
                        {
                            "type": "video",
                            "uri": uploaded.uri,
                            "mime_type": "video/mp4",
                            "resolution": "medium",
                            "processing": {
                                "type": "static",
                                "fps": 4.0,
                                "content_layers": ["frames", "audio"],
                            },
                        },
                        {"type": "text", "text": prompt},
                    ],
                    response_format={
                        "type": "text",
                        "mime_type": "application/json",
                        "schema": SHOTS_SCHEMA,
                    },
                )
                parsed = _parse_json_response(interaction.output_text or "")
                parsed["_model_used"] = model_name
                return parsed
            except Exception as exc:
                last_exc = exc
                print(f"[FeatherIQ] Gemini model {model_name} failed ({exc}); trying fallback if available.")

        raise RuntimeError(f"All Gemini shot classification models failed: {last_exc}")
    finally:
        if uploaded is not None and getattr(uploaded, "name", None):
            try:
                client.files.delete(name=uploaded.name)
            except Exception:
                pass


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


def build_shots_and_speeds(
    gemini_result: Dict,
    player_tracks: List[Dict[str, Dict]],
    audio_peaks: List[Dict[str, float]],
    fps: float,
    total_frames: int,
    match_format: str,
    shot_event_cls,
) -> Tuple[List, float, float]:
    """
    Validate Gemini shot events, snap timestamps to nearby acoustic peaks,
    and compute AVG HORIZONTAL EST. speeds between consecutive opposite-side contacts.
    """
    duration_sec = total_frames / max(1.0, float(fps))
    valid_labels = {"P1", "P2"} if match_format == "singles" else {"P1", "P2", "P3", "P4"}
    raw_shots = gemini_result.get("shots") if isinstance(gemini_result, dict) else []
    if not isinstance(raw_shots, list):
        raw_shots = []

    peak_times = [float(p["t_sec"]) for p in (audio_peaks or []) if "t_sec" in p]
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

        # Snap to nearest unused acoustic peak within +-0.22s
        if peak_times:
            best_p_idx = -1
            best_dt = 0.221
            for p_i, pt in enumerate(peak_times):
                if p_i in used_peaks:
                    continue
                dt = abs(pt - t_sec)
                if dt < best_dt:
                    best_dt = dt
                    best_p_idx = p_i
            if best_p_idx >= 0:
                used_peaks.add(best_p_idx)
                t_sec = max(0.0, min(duration_sec, peak_times[best_p_idx]))

        lbl = str(item.get("player_label") or "").strip().upper()
        if lbl not in valid_labels:
            lbl = "P1"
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
            }
        )

    cleaned.sort(key=lambda s: s["timestamp_sec"])

    # Drop duplicate hits closer than 0.25s
    deduped: List[Dict] = []
    for s in cleaned:
        if deduped and (s["timestamp_sec"] - deduped[-1]["timestamp_sec"]) < 0.25:
            continue
        deduped.append(s)

    shot_events = []
    n = len(deduped)
    for i, s in enumerate(deduped):
        t_i = s["timestamp_sec"]
        f_i = max(0, min(max(0, total_frames - 1), int(round(t_i * fps))))
        p_i = s["player_label"]
        side_i = _side_of_player(p_i, match_format)
        sx, sy = _player_court_pos_at_frame(player_tracks, f_i, p_i, match_format)

        speed_kmh: Optional[float] = None
        speed_mph: Optional[float] = None
        speed_prov = "unavailable"
        end_f = min(max(0, total_frames - 1), f_i + int(round(0.9 * fps)))

        if i + 1 < n:
            nxt = deduped[i + 1]
            t_next = nxt["timestamp_sec"]
            dt = t_next - t_i
            p_next = nxt["player_label"]
            side_next = _side_of_player(p_next, match_format)
            f_next = max(0, min(max(0, total_frames - 1), int(round(t_next * fps))))
            ex, ey = _player_court_pos_at_frame(player_tracks, f_next, p_next, match_format)
            lx, ly = ex, ey
            end_f = f_next
            if side_next != side_i and 0.15 <= dt <= 3.5:
                dist_m = math.hypot(ex - sx, ey - sy)
                if dist_m >= 1.2:
                    raw_kmh = (dist_m / dt) * 3.6
                    speed_kmh = round(max(8.0, min(180.0, raw_kmh)), 1)
                    speed_mph = round(speed_kmh * 0.621371, 1)
                    speed_prov = "avg_horizontal_est"
        else:
            # Final shot: landing estimated at opponent side active player centroid
            opp_labels = [
                lbl
                for lbl in valid_labels
                if _side_of_player(lbl, match_format) != side_i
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

        shot_events.append(
            shot_event_cls(
                shot_number=i + 1,
                player_label=p_i,
                shot_type=s["shot_type"],
                speed_kmh=speed_kmh,
                speed_mph=speed_mph,
                quality_score=s["quality_score"],
                landing_x_m=lx,
                landing_y_m=ly,
                timestamp_sec=round(t_i, 3),
                is_unforced_error=s["is_unforced_error"],
                notes=s["notes"],
                hit_frame=f_i,
                end_frame=end_f,
                start_x_m=sx,
                start_y_m=sy,
                contact_posture=s["contact_posture"],
                court_zone=_court_zone_for_y(sy),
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
