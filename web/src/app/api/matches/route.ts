import { NextResponse } from "next/server";
import { getDb } from "@/lib/db";
import { isValidCalibrationPreset } from "@/lib/courtPresets";

function isValidCourtCorners(corners: unknown): corners is [number, number][] {
  return (
    Array.isArray(corners) &&
    corners.length === 4 &&
    corners.every(
      (pt) =>
        Array.isArray(pt) &&
        pt.length === 2 &&
        typeof pt[0] === "number" &&
        typeof pt[1] === "number" &&
        Number.isFinite(pt[0]) &&
        Number.isFinite(pt[1])
    )
  );
}

export async function GET() {
  try {
    const sql = getDb();
    const rows = await sql`
      SELECT id, title, match_format, target_player_label, calibration_preset,
             status, fps, speed_confidence, summary_stats, created_at
      FROM matches
      ORDER BY created_at DESC
      LIMIT 25
    `;
    return NextResponse.json({ matches: rows });
  } catch (err) {
    const message = err instanceof Error ? err.message : "Failed to load matches";
    return NextResponse.json({ error: message }, { status: 500 });
  }
}

export async function POST(req: Request) {
  try {
    const body = await req.json();
    const {
      title,
      matchFormat,
      targetPlayerLabel,
      rawVideoKey,
      courtCorners,
      calibrationPreset = "full_doubles",
    } = body;

    if (!rawVideoKey || !isValidCourtCorners(courtCorners)) {
      return NextResponse.json(
        { error: "rawVideoKey and 4 valid [x, y] courtCorners are required." },
        { status: 400 }
      );
    }

    if (!isValidCalibrationPreset(calibrationPreset)) {
      return NextResponse.json(
        { error: "Invalid calibrationPreset." },
        { status: 400 }
      );
    }

    const sql = getDb();
    const inserted = await sql`
      INSERT INTO matches (
        title, match_format, target_player_label, raw_video_key, court_corners, calibration_preset, status
      ) VALUES (
        ${title || "Untitled Rally"},
        ${matchFormat === "singles" ? "singles" : "doubles"},
        ${targetPlayerLabel || "P1"},
        ${rawVideoKey},
        ${JSON.stringify(courtCorners)}::jsonb,
        ${calibrationPreset},
        'queued'
      )
      RETURNING id
    `;

    const matchId = inserted[0].id;
    await sql`
      INSERT INTO analysis_jobs (match_id, status)
      VALUES (${matchId}, 'pending')
    `;

    return NextResponse.json({ matchId }, { status: 201 });
  } catch (err) {
    const message = err instanceof Error ? err.message : "Failed to queue match";
    return NextResponse.json({ error: message }, { status: 500 });
  }
}
