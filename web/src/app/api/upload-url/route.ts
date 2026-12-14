import { NextResponse } from "next/server";
import { createUploadPresignedUrl } from "@/lib/r2";

export async function POST(req: Request) {
  try {
    const { filename, contentType } = await req.json();
    const safeName = (filename || "rally.mp4").replace(/[^a-zA-Z0-9._-]/g, "_");
    const key = `raw/${Date.now()}-${safeName}`;
    const uploadUrl = await createUploadPresignedUrl(key, contentType || "video/mp4");
    return NextResponse.json({ key, uploadUrl });
  } catch (err) {
    const message = err instanceof Error ? err.message : "Failed to create upload URL";
    return NextResponse.json({ error: message }, { status: 500 });
  }
}
