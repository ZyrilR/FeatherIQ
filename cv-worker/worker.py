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
import tempfile
import time
from pathlib import Path

import boto3
import psycopg2
from dotenv import load_dotenv
from google import genai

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
    if not GEMINI_API_KEY:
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

    player_shots = [s for s in shots if s["player_label"] == target_player]
    prompt = f"""
You are an elite badminton coach analyzing a match clip for player {target_player}.
The match summary (including shot_type_counts, players_tracked, rally_active_sec, dead_time_sec, and doubles_formation_pct) reflects ALL players on the court; tailor your strengths, weaknesses, and drills specifically to {target_player}.
When evaluating {target_player}'s shots, reference concrete shot telemetry where relevant:
- Shot placement: start_x_m/start_y_m -> landing_x_m/landing_y_m (court width 0..6.1m, far baseline 0m, net 6.7m, near baseline 13.4m)
- Contact posture & zone: contact_posture (overhead / mid / underhand) and court_zone (front / mid / rear) to identify late underhand retrievals or poor shot selection
- Shot speed provenance: speed_kmh may be null when speed_provenance is "unavailable" (do not treat null speed as a slow shot)
- Doubles spacing (if present in summary): doubles_formation_pct (front_back_pct vs side_by_side_pct vs bunched_pct) to advise on doubles rotation

Return ONLY valid JSON with keys: "summary" (string), "strengths" (list of 2-3 strings),
"lacking" (list of 2-3 specific weaknesses), and "drills" (list of 2-3 actionable drills).

All-court match summary: {json.dumps(summary)}
Player {target_player} shots: {json.dumps(player_shots[:60])}
"""
    try:
        client = genai.Client(api_key=GEMINI_API_KEY)
        interaction = client.interactions.create(
            model="gemini-3.5-flash-lite",
            input=prompt,
            response_format={
                "type": "text",
                "mime_type": "application/json",
                "schema": COACHING_SCHEMA,
            },
        )
        text = interaction.output_text or ""
        return json.loads(text)
    except Exception as exc:
        print(f"[FeatherIQ] Gemini coaching fallback (error: {exc})")
        return {
            "summary": f"AI coaching unavailable for this run ({exc}).",
            "strengths": [],
            "lacking": [],
            "drills": [],
        }


def process_next_job() -> bool:
    """Claim one pending job atomically and process it. Returns True if a job ran."""
    conn = psycopg2.connect(DATABASE_URL)
    conn.autocommit = False
    try:
        with conn.cursor() as cur:
            cur.execute(
                """
                SELECT j.id, j.match_id, m.raw_video_key, m.court_corners,
                       m.match_format, m.target_player_label,
                       COALESCE(m.calibration_preset, 'full_doubles')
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
            ) = row
            cur.execute(
                "UPDATE analysis_jobs SET status = 'claimed', updated_at = NOW() WHERE id = %s",
                (job_id,),
            )
            cur.execute(
                "UPDATE matches SET status = 'processing' WHERE id = %s",
                (match_id,),
            )
            conn.commit()
    except Exception:
        conn.rollback()
        raise
    finally:
        conn.close()

    with tempfile.TemporaryDirectory() as tmpdir:
        tmp = Path(tmpdir)
        raw_path = tmp / "input.mp4"
        out_path = tmp / "annotated.mp4"
        annotated_key = f"annotated/{match_id}.mp4"

        try:
            print(f"[FeatherIQ] Downloading {raw_key}...")
            s3.download_file(R2_BUCKET, raw_key, str(raw_path))

            print(f"[FeatherIQ] Running Vision AI on match {match_id}...")
            result = analyze_video(
                raw_path,
                out_path,
                corners,
                match_format=match_format,
                calibration_preset=calibration_preset,
            )

            print("[FeatherIQ] Generating Gemini coaching insights...")
            coaching = generate_coaching_feedback(
                target_player, result["summary"], result["shots"]
            )

            print(f"[FeatherIQ] Uploading annotated video to {annotated_key}...")
            s3.upload_file(
                str(out_path),
                R2_BUCKET,
                annotated_key,
                ExtraArgs={"ContentType": "video/mp4"},
            )

            # Auto-delete raw gigabyte upload to protect free 10 GB R2 tier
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
                        "UPDATE matches SET status = 'failed', error_message = %s WHERE id = %s",
                        (str(exc), match_id),
                    )
                    cur.execute(
                        "UPDATE analysis_jobs SET status = 'failed', updated_at = NOW() WHERE id = %s",
                        (job_id,),
                    )
            conn.close()
            print(f"[FeatherIQ] Failed match {match_id}: {exc}")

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
