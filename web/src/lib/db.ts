import { neon } from "@neondatabase/serverless";

export function getDb() {
  const url = process.env.DATABASE_URL;
  if (!url) {
    throw new Error("DATABASE_URL is not configured.");
  }
  return neon(url);
}

let progressSchemaPromise: Promise<void> | null = null;

export async function ensureMatchProgressSchema(): Promise<void> {
  if (!progressSchemaPromise) {
    progressSchemaPromise = (async () => {
      const sql = getDb();
      await sql`ALTER TABLE matches ADD COLUMN IF NOT EXISTS progress_pct INTEGER NOT NULL DEFAULT 0`;
      await sql`ALTER TABLE matches ADD COLUMN IF NOT EXISTS progress_stage TEXT`;
      await sql`ALTER TABLE matches ADD COLUMN IF NOT EXISTS player_anchors JSONB`;
    })().catch((err) => {
      progressSchemaPromise = null;
      throw err;
    });
  }
  try {
    await progressSchemaPromise;
  } catch {
    // Non-fatal fallback if DB is read-only or unavailable at check time
  }
}
