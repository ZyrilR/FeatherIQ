import { NextResponse } from "next/server";
import { getDb } from "@/lib/db";
import { createDownloadPresignedUrl } from "@/lib/r2";

export async function GET(
  _req: Request,
  context: { params: Promise<{ id: string }> }
) {
  try {
    const { id } = await context.params;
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
