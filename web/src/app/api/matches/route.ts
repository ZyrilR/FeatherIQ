import { NextResponse } from "next/server";
import { ensureMatchProgressSchema, getDb } from "@/lib/db";
import {
  CALIBRATION_PRESETS,
  COURT_LENGTH_M,
  COURT_WIDTH_M,
  CalibrationPresetId,
  isValidCalibrationPreset,
  validateHomography,
} from "@/lib/courtPresets";

function isValidCourtCorners(
  corners: unknown,
  calibrationPreset: CalibrationPresetId
): corners is number[][] {
  if (!Array.isArray(corners)) {
    return false;
  }

  if (calibrationPreset === "custom") {
    if (corners.length < 4 || corners.length > 22) {
      return false;
    }
    const validTuples = corners.every(
      (pt) =>
        Array.isArray(pt) &&
        pt.length === 4 &&
        pt.every((v) => typeof v === "number" && Number.isFinite(v)) &&
        pt[0] >= 0 &&
        pt[0] <= 1 &&
        pt[1] >= 0 &&
        pt[1] <= 1 &&
        pt[2] >= -0.5 &&
        pt[2] <= COURT_WIDTH_M + 0.5 &&
        pt[3] >= -0.5 &&
        pt[3] <= COURT_LENGTH_M + 0.5
    );
    if (!validTuples) return false;
    const srcPts: [number, number][] = corners.map((pt) => [pt[0], pt[1]]);
    const dstPts: [number, number][] = corners.map((pt) => [pt[2], pt[3]]);
    for (let i = 0; i < dstPts.length; i++) {
      for (let j = i + 1; j < dstPts.length; j++) {
        if (Math.hypot(dstPts[i][0] - dstPts[j][0], dstPts[i][1] - dstPts[j][1]) < 1e-4) {
          return false;
        }
      }
    }
    return validateHomography(srcPts, dstPts).valid;
  }

  if (corners.length !== 4) {
    return false;
  }
  const validStandard = corners.every(
    (pt) =>
      Array.isArray(pt) &&
      (pt.length === 2 || pt.length === 4) &&
      pt.every((v) => typeof v === "number" && Number.isFinite(v)) &&
      pt[0] >= 0 &&
      pt[0] <= 1 &&
      pt[1] >= 0 &&
      pt[1] <= 1
  );
  if (!validStandard) return false;
  const imgPts: [number, number][] = corners.map((pt) => [pt[0], pt[1]]);
  const presetDst = CALIBRATION_PRESETS[calibrationPreset].dstMeters;
  return validateHomography(imgPts, presetDst).valid;
}

export async function GET() {
  try {
    await ensureMatchProgressSchema();
    const sql = getDb();
    const rows = await sql`
      SELECT id, title, match_format, target_player_label, calibration_preset,
             status, progress_pct, progress_stage, fps, speed_confidence, summary_stats, created_at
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
      playerAnchors = null,
    } = body;

    if (!isValidCalibrationPreset(calibrationPreset)) {
      return NextResponse.json(
        { error: "Invalid calibrationPreset." },
        { status: 400 }
      );
    }

    if (!rawVideoKey || !isValidCourtCorners(courtCorners, calibrationPreset)) {
      return NextResponse.json(
        { error: "rawVideoKey and valid calibrated courtCorners are required." },
        { status: 400 }
      );
    }

    const sanitizedAnchors =
      playerAnchors &&
      typeof playerAnchors === "object" &&
      !Array.isArray(playerAnchors) &&
      typeof (playerAnchors as Record<string, unknown>).players === "object"
        ? JSON.stringify(playerAnchors)
        : null;

    await ensureMatchProgressSchema();
    const sql = getDb();
    const inserted = await sql`
      INSERT INTO matches (
        title, match_format, target_player_label, raw_video_key, court_corners, calibration_preset, player_anchors, status, progress_pct, progress_stage
      ) VALUES (
        ${title || "Untitled Rally"},
        ${matchFormat === "singles" ? "singles" : "doubles"},
        ${targetPlayerLabel || "P1"},
        ${rawVideoKey},
        ${JSON.stringify(courtCorners)}::jsonb,
        ${calibrationPreset},
        ${sanitizedAnchors}::jsonb,
        'queued',
        0,
        'Waiting in queue for Vision AI worker'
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
