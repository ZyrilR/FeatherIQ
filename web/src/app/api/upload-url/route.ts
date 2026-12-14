import { NextResponse } from "next/server";
import {
  createUploadPresignedUrl,
  getBucketUsageBytes,
  MAX_BUCKET_BYTES,
  MAX_SINGLE_UPLOAD_BYTES,
} from "@/lib/r2";

export async function POST(req: Request) {
  try {
    const { filename, contentType, fileSize } = await req.json();

    if (
      typeof fileSize !== "number" ||
      !Number.isFinite(fileSize) ||
      fileSize <= 0
    ) {
      return NextResponse.json(
        { error: "Valid fileSize (in bytes) is required." },
        { status: 400 }
      );
    }

    if (fileSize > MAX_SINGLE_UPLOAD_BYTES) {
      const maxMb = Math.round(MAX_SINGLE_UPLOAD_BYTES / (1024 * 1024));
      return NextResponse.json(
        { error: `Video exceeds the ${maxMb} MB per-upload limit.` },
        { status: 413 }
      );
    }

    const usedBytes = await getBucketUsageBytes();
    if (usedBytes + fileSize > MAX_BUCKET_BYTES) {
      const usedGb = (usedBytes / (1024 * 1024 * 1024)).toFixed(2);
      const maxGb = (MAX_BUCKET_BYTES / (1024 * 1024 * 1024)).toFixed(1);
      return NextResponse.json(
        {
          error: `Storage limit reached (${usedGb} GB / ${maxGb} GB used). Delete old videos before uploading more.`,
        },
        { status: 507 }
      );
    }

    const safeName = (filename || "rally.mp4").replace(/[^a-zA-Z0-9._-]/g, "_");
    const key = `raw/${Date.now()}-${safeName}`;
    const uploadUrl = await createUploadPresignedUrl(
      key,
      contentType || "video/mp4",
      Math.trunc(fileSize)
    );
    return NextResponse.json({
      key,
      uploadUrl,
      usedBytes,
      maxBucketBytes: MAX_BUCKET_BYTES,
    });
  } catch (err) {
    const message = err instanceof Error ? err.message : "Failed to create upload URL";
    return NextResponse.json({ error: message }, { status: 500 });
  }
}
