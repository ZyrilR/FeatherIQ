export const MAX_CLIP_UPLOAD_BYTES = 250 * 1024 * 1024; // Matches server MAX_SINGLE_UPLOAD_BYTES (250 MiB)

export interface RallyClip {
  id: string;
  label: string;
  startSec: number;
  endSec: number;
}

export function formatTimestamp(seconds: number): string {
  if (!Number.isFinite(seconds) || seconds < 0) return "0:00.0";
  const mins = Math.floor(seconds / 60);
  const secs = seconds % 60;
  const wholeSecs = Math.floor(secs);
  const tenths = Math.floor((secs - wholeSecs) * 10 + 1e-6);
  const paddedSecs = String(wholeSecs).padStart(2, "0");
  return `${mins}:${paddedSecs}.${tenths}`;
}

export function formatFileSize(bytes: number): string {
  if (!Number.isFinite(bytes) || bytes <= 0) return "0 MB";
  const gb = 1024 * 1024 * 1024;
  if (bytes >= gb) {
    return `${(bytes / gb).toFixed(2)} GB`;
  }
  const mb = bytes / (1024 * 1024);
  return `${mb >= 100 ? mb.toFixed(0) : mb.toFixed(1)} MB`;
}

export interface TrimVideoSegmentOptions {
  file: File;
  startSec: number;
  endSec: number;
  outputFilename: string;
  onProgress?: (progress01: number) => void;
}

/**
 * Trim a local video file to [startSec, endSec] entirely in the browser using
 * Mediabunny (BlobSource + WebCodecs) without reading the whole source file into RAM.
 */
export async function trimVideoSegment({
  file,
  startSec,
  endSec,
  outputFilename,
  onProgress,
}: TrimVideoSegmentOptions): Promise<File> {
  if (!Number.isFinite(startSec) || !Number.isFinite(endSec) || endSec <= startSec + 0.5) {
    throw new Error("Clip end time must be at least 0.5 seconds after start time.");
  }

  const mb = await import("mediabunny");

  const input = new mb.Input({
    source: new mb.BlobSource(file),
    formats: mb.ALL_FORMATS,
  });

  try {
    const audioTracks = await input.getAudioTracks();
    const hasAudio = audioTracks.length > 0;

    const runConversion = async (discardAudio: boolean): Promise<File> => {
      const target = new mb.BufferTarget();
      const output = new mb.Output({
        format: new mb.Mp4OutputFormat({ fastStart: "in-memory" }),
        target,
      });

      const conversion = await mb.Conversion.init({
        input,
        output,
        tracks: "primary",
        trim: {
          start: startSec,
          end: endSec,
        },
        ...(discardAudio ? { audio: { discard: true } } : {}),
      });

      if (!conversion.isValid) {
        const audioIncompatible =
          !discardAudio &&
          conversion.discardedTracks.some(
            (t) =>
              t.track.type === "audio" &&
              (t.reason === "unknown_source_codec" ||
                t.reason === "undecodable_source_codec" ||
                t.reason === "no_encodable_target_codec")
          );
        if (audioIncompatible) {
          return runConversion(true);
        }

        const reasons = conversion.discardedTracks
          .map((t) => `${t.track.type}: ${t.reason}`)
          .join(", ");
        throw new Error(
          `Browser could not trim this video format with WebCodecs (${reasons || "unsupported codec"}). Ensure Chrome/Edge is up to date and the source is H.264/HEVC MP4 or MOV.`
        );
      }

      conversion.onProgress = (progress) => {
        onProgress?.(Math.max(0, Math.min(1, progress)));
      };

      await conversion.execute();

      const buffer = target.buffer;
      if (!buffer || buffer.byteLength === 0) {
        throw new Error("Trimming produced an empty video file.");
      }

      if (buffer.byteLength > MAX_CLIP_UPLOAD_BYTES) {
        throw new Error(
          `Trimmed clip (${formatFileSize(buffer.byteLength)}) exceeds the 250 MB per-upload limit. Shorten this rally segment.`
        );
      }

      return new File([buffer], outputFilename, { type: "video/mp4" });
    };

    try {
      return await runConversion(!hasAudio);
    } catch (err) {
      if (hasAudio) {
        const msg = err instanceof Error ? err.message.toLowerCase() : "";
        const looksLikeAudioCodecError =
          msg.includes("audio") || msg.includes("aac") || msg.includes("opus") || msg.includes("encode") || msg.includes("decode");
        if (looksLikeAudioCodecError) {
          return await runConversion(true);
        }
      }
      throw err;
    }
  } finally {
    input.dispose();
  }
}
