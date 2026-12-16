import { NextResponse } from "next/server";
import { ensureMatchProgressSchema, getDb } from "@/lib/db";
import { createDownloadPresignedUrl, deleteObjectIfExists } from "@/lib/r2";

const UUID_REGEX = /^[0-9a-f]{8}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{12}$/i;

function isValidUuid(value: string): boolean {
  return UUID_REGEX.test(value);
}

export async function GET(
  _req: Request,
  context: { params: Promise<{ id: string }> }
) {
  try {
    const { id } = await context.params;
    if (!isValidUuid(id)) {
      return NextResponse.json({ error: "Invalid match ID" }, { status: 400 });
    }

    await ensureMatchProgressSchema();
    const sql = getDb();
    const matches = await sql`SELECT * FROM matches WHERE id = ${id} LIMIT 1`;
    if (matches.length === 0) {
      return NextResponse.json({ error: "Match not found" }, { status: 404 });
    }

    const match = matches[0];
    const shots = await sql`
      SELECT * FROM shots WHERE match_id = ${id} ORDER BY shot_number ASC
    `;

    let annotatedVideoUrl: string | null = null;
    if (match.annotated_video_key) {
      annotatedVideoUrl = await createDownloadPresignedUrl(match.annotated_video_key);
    }

    return NextResponse.json({ match, shots, annotatedVideoUrl });
  } catch (err) {
    const message = err instanceof Error ? err.message : "Failed to fetch match";
    return NextResponse.json({ error: message }, { status: 500 });
  }
}

export async function DELETE(
  _req: Request,
  context: { params: Promise<{ id: string }> }
) {
  try {
    const { id } = await context.params;
    if (!isValidUuid(id)) {
      return NextResponse.json({ error: "Invalid match ID" }, { status: 400 });
    }

    const sql = getDb();
    const matches = await sql`
      SELECT id, raw_video_key, annotated_video_key
      FROM matches
      WHERE id = ${id}
      LIMIT 1
    `;
    if (matches.length === 0) {
      return NextResponse.json({ error: "Match not found" }, { status: 404 });
    }

    const match = matches[0];
    try {
      if (match.annotated_video_key) {
        await deleteObjectIfExists(match.annotated_video_key);
      }
      if (match.raw_video_key) {
        await deleteObjectIfExists(match.raw_video_key);
      }
    } catch (r2Err) {
      const message =
        r2Err instanceof Error ? r2Err.message : "Failed to delete match videos from R2";
      return NextResponse.json({ error: message }, { status: 502 });
    }

    await sql`DELETE FROM matches WHERE id = ${id}`;
    return NextResponse.json({ deleted: true, id });
  } catch (err) {
    const message = err instanceof Error ? err.message : "Failed to delete match";
    return NextResponse.json({ error: message }, { status: 500 });
  }
}
