"""
FeatherIQ Google Colab Worker
Polls Neon PostgreSQL `analysis_jobs` for pending videos, downloads from Cloudflare R2,
runs Vision AI pipeline, generates Gemini coaching feedback, uploads annotated video to R2,
deletes the raw upload to preserve free 10 GB storage, and marks the job complete.
"""

from __future__ import annotations

import argparse
import json
import os
import re
import tempfile
import time
from pathlib import Path

import boto3
import psycopg2
from dotenv import load_dotenv
from google import genai

from gemini_shots import (
    _is_daily_quota_error,
    _is_timeout_error,
    _is_transient_gemini_error,
)
from pipeline import analyze_video

_BASE_DIR = Path(__file__).resolve().parent
for _env_path in (
    _BASE_DIR / ".env.local",
    _BASE_DIR.parent / ".env.local",
    _BASE_DIR / ".env",
    _BASE_DIR.parent / ".env",
):
    if _env_path.exists():
        load_dotenv(_env_path, override=False)
load_dotenv(override=False)

DATABASE_URL = os.environ["DATABASE_URL"]
R2_BUCKET = os.environ["R2_BUCKET_NAME"]
GEMINI_API_KEY = os.getenv("GEMINI_API_KEY", "")
_PROGRESS_SCHEMA_READY = False


def ensure_progress_columns(conn: psycopg2.extensions.connection) -> None:
    """Idempotently ensure progress_pct and progress_stage exist on matches."""
    global _PROGRESS_SCHEMA_READY
    if _PROGRESS_SCHEMA_READY:
        return
    with conn.cursor() as cur:
        cur.execute(
            "ALTER TABLE matches ADD COLUMN IF NOT EXISTS progress_pct INTEGER NOT NULL DEFAULT 0"
        )
        cur.execute(
            "ALTER TABLE matches ADD COLUMN IF NOT EXISTS progress_stage TEXT"
        )
        cur.execute(
            "ALTER TABLE matches ADD COLUMN IF NOT EXISTS player_anchors JSONB"
        )
    conn.commit()
    _PROGRESS_SCHEMA_READY = True


class ProgressReporter:
    """Throttled progress writer for matches.progress_pct and matches.progress_stage."""

    def __init__(self, match_id: str) -> None:
        self.match_id = match_id
        self._last_pct = -1
        self._last_stage = ""
        self._last_write_ts = 0.0
        self._conn: psycopg2.extensions.connection | None = None

    def _get_conn(self) -> psycopg2.extensions.connection:
        if self._conn is None or self._conn.closed:
            self._conn = psycopg2.connect(DATABASE_URL)
            self._conn.autocommit = True
        return self._conn

    def report(self, pct: int, stage: str, force: bool = False) -> None:
        clamped = max(0, min(100, int(pct)))
        now = time.monotonic()
        stage_changed = stage != self._last_stage
        pct_delta = clamped - self._last_pct
        if not force and not stage_changed:
            if pct_delta <= 0:
                return
            if pct_delta < 2 and (now - self._last_write_ts) < 1.5:
                return

        try:
            conn = self._get_conn()
            with conn.cursor() as cur:
                cur.execute(
                    "UPDATE matches SET progress_pct = %s, progress_stage = %s WHERE id = %s",
                    (clamped, stage, self.match_id),
                )
            self._last_pct = clamped
            self._last_stage = stage
            self._last_write_ts = now
        except Exception as exc:
            print(f"[FeatherIQ] Warning: progress update skipped ({exc})")
            if self._conn is not None:
                try:
                    self._conn.close()
                except Exception:
                    pass
                self._conn = None

    def close(self) -> None:
        if self._conn is not None:
            try:
                self._conn.close()
            except Exception:
                pass
            self._conn = None


class _TransferProgressCallback:
    """Boto3 transfer callback mapping byte counts to a [start_pct, end_pct] range."""

    def __init__(
        self,
        reporter: ProgressReporter,
        total_bytes: int,
        start_pct: int,
        end_pct: int,
        stage: str,
    ) -> None:
        self.reporter = reporter
        self.total_bytes = max(1, int(total_bytes))
        self.start_pct = start_pct
        self.end_pct = end_pct
        self.stage = stage
        self.seen_bytes = 0

    def __call__(self, bytes_amount: int) -> None:
        self.seen_bytes += int(bytes_amount)
        frac = min(1.0, float(self.seen_bytes) / float(self.total_bytes))
        pct = self.start_pct + int(round((self.end_pct - self.start_pct) * frac))
        self.reporter.report(pct, self.stage)

s3 = boto3.client(
    "s3",
    endpoint_url=f"https://{os.environ['R2_ACCOUNT_ID']}.r2.cloudflarestorage.com",
    aws_access_key_id=os.environ["R2_ACCESS_KEY_ID"],
    aws_secret_access_key=os.environ["R2_SECRET_ACCESS_KEY"],
    region_name="auto",
)


COACHING_SCHEMA = {
    "type": "object",
    "properties": {
        "summary": {"type": "string"},
        "strengths": {"type": "array", "items": {"type": "string"}},
        "lacking": {"type": "array", "items": {"type": "string"}},
        "drills": {"type": "array", "items": {"type": "string"}},
    },
    "required": ["summary", "strengths", "lacking", "drills"],
}


def generate_coaching_feedback(
    target_player: str, summary: dict, shots: list[dict]
) -> dict:
    """Use Google Gemini free tier to produce structured coaching feedback."""
    api_key = (os.getenv("GEMINI_API_KEY", "") or GEMINI_API_KEY).strip()
    if not api_key:
        return {
            "summary": "Gemini API key not configured. Add GEMINI_API_KEY to enable AI coaching.",
            "strengths": [],
            "lacking": [],
            "drills": [],
        }

    if not shots:
        return {
            "summary": (
                "No shuttlecock shots were detected in this clip. "
                "Try re-calibrating using a low-angle preset if the near baseline is cropped, "
                "or verify lighting and camera stability."
            ),
            "strengths": [],
            "lacking": [
                "Shuttle trajectory could not be reliably segmented into discrete hits."
            ],
            "drills": [
                "Record from a stationary rear-court angle at 60 fps+ with clear contrast against the background.",
                "Ensure all 4 calibration points align with the projected cyan court wireframe before uploading.",
            ],
        }

    is_cv_det = str(summary.get("shot_detection_mode", "")) == "cv_deterministic"
    shot_det_desc = (
        "shots are detected deterministically using SAM 2.1 player tracking, full-clip + windowed TrackNetV3 shuttle tracking, Audio DSP impact peaks, and YOLO11m-pose swing kinematics (original audio is preserved in the output video only)."
        if is_cv_det
        else "shots are detected visually using SAM 2.1 player tracking, Gemini Video, and windowed TrackNetV3 shuttle tracking (original audio is preserved in the output video only)."
    )
    player_shots = [s for s in shots if s["player_label"] == target_player]
    prompt = f"""
You are an elite badminton coach analyzing a match clip for player {target_player}.
The match summary (including shot_type_counts, players_tracked, rally_active_sec, dead_time_sec, and doubles_formation_pct) reflects ALL players on the court; tailor your strengths, weaknesses, and drills specifically to {target_player}.
When evaluating {target_player}'s shots, reference concrete shot telemetry where relevant:
- Shot placement: start_x_m/start_y_m -> landing_x_m/landing_y_m (court width 0..6.1m, far baseline 0m, net 6.7m, near baseline 13.4m)
- Contact posture & zone: contact_posture (overhead / mid / underhand) and court_zone (front / mid / rear) to identify late underhand retrievals or poor shot selection
- Shot detection: {shot_det_desc}
- Shot speed provenance: speed_kmh uses `tracked_drag_ode` (windowed TrackNetV3/motion-blob shuttle tracking anchored to the Cohen & Clanet 2D feather-shuttlecock drag ODE) when tracking succeeds, and is null when speed_provenance is "unavailable" (NOT radar-measured; do not treat null speed as a slow shot)
- Doubles spacing (if present in summary): doubles_formation_pct (front_back_pct vs side_by_side_pct vs bunched_pct) to advise on doubles rotation

Return ONLY valid JSON with keys: "summary" (string), "strengths" (list of 2-3 strings),
"lacking" (list of 2-3 specific weaknesses), and "drills" (list of 2-3 actionable drills).

All-court match summary: {json.dumps(summary)}
Player {target_player} shots: {json.dumps(player_shots[:60])}
"""
    try:
        timeout_sec = max(30.0, float(os.getenv("GEMINI_TIMEOUT_SEC", "60") or 60.0))
    except Exception:
        timeout_sec = 60.0

    primary_model = (
        os.getenv("GEMINI_COACHING_MODEL", "gemini-3.5-flash-lite").strip()
        or "gemini-3.5-flash-lite"
    )
    models_to_try: list[str] = [primary_model]
    for fb in (
        "gemini-3.5-flash-lite",
        "gemini-3.1-flash-lite",
    ):
        if fb not in models_to_try:
            models_to_try.append(fb)
    thinking_level = os.getenv("GEMINI_THINKING_LEVEL", "medium").strip().lower() or "medium"

    client = genai.Client(
        api_key=api_key,
        http_options={
            "timeout": int(round(timeout_sec * 1000)),
            "retry_options": {"attempts": 1},
        },
    )
    backoffs = (2.0, 5.0)
    last_exc: Exception | None = None
    for model_name in models_to_try:
        for attempt in range(len(backoffs) + 1):
            try:
                create_kwargs = {
                    "model": model_name,
                    "input": prompt,
                    "response_format": {
                        "type": "text",
                        "mime_type": "application/json",
                        "schema": COACHING_SCHEMA,
                    },
                    "timeout": float(timeout_sec),
                    "automatic_continuation": False,
                }
                if thinking_level:
                    create_kwargs["generation_config"] = {
                        "thinking_level": thinking_level
                    }
                interaction = client.interactions.create(**create_kwargs)
                cleaned = (interaction.output_text or "").strip()
                if cleaned.startswith("```"):
                    cleaned = re.sub(r"^```(?:json)?\s*", "", cleaned)
                    cleaned = re.sub(r"\s*```$", "", cleaned)
                return json.loads(cleaned)
            except Exception as exc:
                last_exc = exc
                if _is_daily_quota_error(exc) or _is_timeout_error(exc):
                    print(
                        f"[FeatherIQ] Gemini coaching failed on {model_name} ({exc}); "
                        f"failing over immediately.",
                        flush=True,
                    )
                    break
                if attempt < len(backoffs) and _is_transient_gemini_error(exc):
                    wait_s = backoffs[attempt]
                    print(
                        f"[FeatherIQ] Transient Gemini coaching error on {model_name} "
                        f"(attempt {attempt + 1}/{len(backoffs) + 1}: {exc}); "
                        f"retrying in {wait_s:.1f}s...",
                        flush=True,
                    )
                    time.sleep(wait_s)
                    continue
                print(
                    f"[FeatherIQ] Gemini coaching failed on {model_name} ({exc}); "
                    f"trying fallback if available.",
                    flush=True,
                )
                break

    print(f"[FeatherIQ] Gemini coaching fallback (error: {last_exc})")
    return {
        "summary": f"AI coaching unavailable for this run ({last_exc}).",
        "strengths": [],
        "lacking": [],
        "drills": [],
    }


def process_next_job() -> bool:
    """Claim one pending job atomically and process it. Returns True if a job ran."""
    conn = psycopg2.connect(DATABASE_URL)
    conn.autocommit = False
    try:
        ensure_progress_columns(conn)
        with conn.cursor() as cur:
            cur.execute(
                """
                SELECT j.id, j.match_id, m.raw_video_key, m.court_corners,
                       m.match_format, m.target_player_label,
                       COALESCE(m.calibration_preset, 'full_doubles'),
                       m.player_anchors
                FROM analysis_jobs j
                JOIN matches m ON m.id = j.match_id
                WHERE j.status = 'pending'
                ORDER BY j.created_at ASC
                LIMIT 1
                FOR UPDATE OF j SKIP LOCKED
                """
            )
            row = cur.fetchone()
            if not row:
                conn.rollback()
                return False

            (
                job_id,
                match_id,
                raw_key,
                corners,
                match_format,
                target_player,
                calibration_preset,
                player_anchors,
            ) = row
            cur.execute(
                "UPDATE analysis_jobs SET status = 'claimed', updated_at = NOW() WHERE id = %s",
                (job_id,),
            )
            cur.execute(
                "UPDATE matches SET status = 'processing', progress_pct = 2, progress_stage = %s WHERE id = %s",
                ("Downloading raw video", match_id),
            )
            conn.commit()
    except Exception:
        conn.rollback()
        raise
    finally:
        conn.close()

    reporter = ProgressReporter(str(match_id))
    with tempfile.TemporaryDirectory() as tmpdir:
        tmp = Path(tmpdir)
        raw_ext = Path(raw_key).suffix.lower()
        if not raw_ext or len(raw_ext) > 8 or not raw_ext[1:].isalnum():
            raw_ext = ".mp4"
        raw_path = tmp / f"input{raw_ext}"
        out_path = tmp / "annotated.mp4"
        annotated_key = f"annotated/{match_id}.mp4"

        try:
            print(f"[FeatherIQ] Downloading {raw_key}...")
            reporter.report(2, "Downloading raw video", force=True)
            try:
                head = s3.head_object(Bucket=R2_BUCKET, Key=raw_key)
                raw_size = int(head.get("ContentLength", 0) or 0)
            except Exception:
                raw_size = 0
            if raw_size > 0:
                s3.download_file(
                    R2_BUCKET,
                    raw_key,
                    str(raw_path),
                    Callback=_TransferProgressCallback(
                        reporter, raw_size, 2, 10, "Downloading raw video"
                    ),
                )
            else:
                s3.download_file(R2_BUCKET, raw_key, str(raw_path))

            print(f"[FeatherIQ] Running Vision AI on match {match_id}...")
            result = analyze_video(
                raw_path,
                out_path,
                corners,
                match_format=match_format,
                calibration_preset=calibration_preset,
                progress_callback=reporter.report,
                player_anchors=player_anchors,
                shot_detector=os.getenv("FEATHERIQ_SHOT_DETECTOR") or None,
            )

            api_key_now = (os.getenv("GEMINI_API_KEY", "") or GEMINI_API_KEY).strip()
            if api_key_now:
                print("[FeatherIQ] Generating Gemini coaching insights...")
                reporter.report(86, "Generating Gemini AI coaching feedback", force=True)
            else:
                print("[FeatherIQ] Skipping optional Gemini AI coaching (GEMINI_API_KEY not set).")
                reporter.report(86, "Skipping optional AI coaching (no API key)", force=True)
            coaching = generate_coaching_feedback(
                target_player, result["summary"], result["shots"]
            )

            print(f"[FeatherIQ] Uploading annotated video to {annotated_key}...")
            reporter.report(92, "Uploading annotated video", force=True)
            out_size = out_path.stat().st_size if out_path.exists() else 0
            if out_size > 0:
                s3.upload_file(
                    str(out_path),
                    R2_BUCKET,
                    annotated_key,
                    ExtraArgs={"ContentType": "video/mp4"},
                    Callback=_TransferProgressCallback(
                        reporter, out_size, 92, 98, "Uploading annotated video"
                    ),
                )
            else:
                s3.upload_file(
                    str(out_path),
                    R2_BUCKET,
                    annotated_key,
                    ExtraArgs={"ContentType": "video/mp4"},
                )

            # Auto-delete raw gigabyte upload to protect free 10 GB R2 tier
            reporter.report(98, "Saving match telemetry", force=True)
            s3.delete_object(Bucket=R2_BUCKET, Key=raw_key)

            conn = psycopg2.connect(DATABASE_URL)
            with conn:
                with conn.cursor() as cur:
                    for s in result["shots"]:
                        cur.execute(
                            """
                            INSERT INTO shots (
                                match_id, shot_number, player_label, shot_type,
                                speed_kmh, speed_mph, quality_score,
                                landing_x_m, landing_y_m, timestamp_sec, is_unforced_error
                            ) VALUES (%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s)
                            """,
                            (
                                match_id, s["shot_number"], s["player_label"], s["shot_type"],
                                s["speed_kmh"], s["speed_mph"], s["quality_score"],
                                s["landing_x_m"], s["landing_y_m"], s["timestamp_sec"],
                                s["is_unforced_error"],
                            ),
                        )
                    cur.execute(
                        """
                        UPDATE matches
                        SET status = 'completed',
                            progress_pct = 100,
                            progress_stage = 'Completed',
                            annotated_video_key = %s,
                            fps = %s,
                            speed_confidence = %s,
                            summary_stats = %s,
                            coaching_feedback = %s,
                            completed_at = NOW()
                        WHERE id = %s
                        """,
                        (
                            annotated_key,
                            result["summary"]["fps"],
                            result["summary"]["speed_confidence"],
                            json.dumps(result["summary"]),
                            json.dumps(coaching),
                            match_id,
                        ),
                    )
                    cur.execute(
                        "UPDATE analysis_jobs SET status = 'done', updated_at = NOW() WHERE id = %s",
                        (job_id,),
                    )
            conn.close()
            print(f"[FeatherIQ] Completed match {match_id}!")
        except Exception as exc:
            conn = psycopg2.connect(DATABASE_URL)
            with conn:
                with conn.cursor() as cur:
                    cur.execute(
                        "UPDATE matches SET status = 'failed', progress_stage = 'Failed', error_message = %s WHERE id = %s",
                        (str(exc), match_id),
                    )
                    cur.execute(
                        "UPDATE analysis_jobs SET status = 'failed', updated_at = NOW() WHERE id = %s",
                        (job_id,),
                    )
            conn.close()
            print(f"[FeatherIQ] Failed match {match_id}: {exc}")
        finally:
            reporter.close()

    return True


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="FeatherIQ Vision AI worker")
    parser.add_argument(
        "--once",
        action="store_true",
        help="Process at most one pending job and exit.",
    )
    args = parser.parse_args()

    if args.once:
        print("[FeatherIQ] Running single-job mode (--once)...")
        ran = process_next_job()
        if not ran:
            print("[FeatherIQ] No pending jobs found.")
    else:
        print("[FeatherIQ] Worker started. Polling Neon for pending jobs...")
        while True:
            ran = process_next_job()
            if not ran:
                time.sleep(5)
