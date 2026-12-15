import {
  S3Client,
  PutObjectCommand,
  GetObjectCommand,
  DeleteObjectCommand,
  ListObjectsV2Command,
} from "@aws-sdk/client-s3";
import { getSignedUrl } from "@aws-sdk/s3-request-presigner";

// 9.5 GiB hard cap leaves a ~500 MiB safety buffer under Cloudflare R2's 10 GB free tier.
export const MAX_BUCKET_BYTES = Math.floor(9.5 * 1024 * 1024 * 1024);
export const MAX_SINGLE_UPLOAD_BYTES = 250 * 1024 * 1024; // 250 MiB per clip

function getR2Client() {
  const accountId = process.env.R2_ACCOUNT_ID;
  const accessKeyId = process.env.R2_ACCESS_KEY_ID;
  const secretAccessKey = process.env.R2_SECRET_ACCESS_KEY;

  if (!accountId || !accessKeyId || !secretAccessKey) {
    throw new Error("Cloudflare R2 credentials are not configured.");
  }

  return new S3Client({
    region: "auto",
    endpoint: `https://${accountId}.r2.cloudflarestorage.com`,
    credentials: { accessKeyId, secretAccessKey },
  });
}

export async function getBucketUsageBytes(): Promise<number> {
  const bucket = process.env.R2_BUCKET_NAME || "featheriq-videos";
  const client = getR2Client();
  let totalBytes = 0;
  let continuationToken: string | undefined;

  do {
    const resp = await client.send(
      new ListObjectsV2Command({
        Bucket: bucket,
        ContinuationToken: continuationToken,
      })
    );
    for (const obj of resp.Contents ?? []) {
      totalBytes += obj.Size ?? 0;
    }
    continuationToken = resp.IsTruncated ? resp.NextContinuationToken : undefined;
  } while (continuationToken);

  return totalBytes;
}

export async function createUploadPresignedUrl(
  key: string,
  contentType: string,
  contentLength?: number
) {
  const bucket = process.env.R2_BUCKET_NAME || "featheriq-videos";
  const client = getR2Client();
  const cmd = new PutObjectCommand({
    Bucket: bucket,
    Key: key,
    ContentType: contentType,
    ...(typeof contentLength === "number" ? { ContentLength: contentLength } : {}),
  });
  return getSignedUrl(client, cmd, { expiresIn: 900 });
}

export async function createDownloadPresignedUrl(key: string) {
  const bucket = process.env.R2_BUCKET_NAME || "featheriq-videos";
  const client = getR2Client();
  const cmd = new GetObjectCommand({
    Bucket: bucket,
    Key: key,
  });
  return getSignedUrl(client, cmd, { expiresIn: 3600 });
}

export async function deleteObjectIfExists(key: string): Promise<void> {
  if (!key) return;
  const bucket = process.env.R2_BUCKET_NAME || "featheriq-videos";
  const client = getR2Client();
  await client.send(
    new DeleteObjectCommand({
      Bucket: bucket,
      Key: key,
    })
  );
}
