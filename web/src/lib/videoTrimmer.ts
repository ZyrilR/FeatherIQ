export const MAX_CLIP_UPLOAD_BYTES = 500 * 1024 * 1024; // Matches server MAX_SINGLE_UPLOAD_BYTES (500 MiB)
export const MAX_FULL_VIDEO_DURATION_SEC = 120; // 2 minutes max for 1-click full-video upload
export const MAX_TARGET_LONG_EDGE = 1920;
export const MAX_TARGET_SHORT_EDGE = 1080;
export const SKIP_OPTIMIZE_MAX_BITRATE_BPS = 12_000_000; // 12 Mbps
export const TARGET_AUDIO_BITRATE_BPS = 128_000;
export const SAFE_TARGET_MAX_BYTES = 220 * 1024 * 1024; // Headroom below 250 MiB cap

const CODEC_UNSUPPORTED_ERROR =
  "This browser cannot decode or convert this video codec locally (common with iPhone 10-bit HDR HEVC .MOV on Windows). Try uploading directly from iPhone Safari, trimming a shorter clip, or setting iPhone Camera → Formats → Most Compatible.";

export interface RallyClip {
  id: string;
  label: string;
  startSec: number;
  endSec: number;
}

export interface VideoProbeInfo {
  formatName: string;
  isMp4Container: boolean;
  videoCodec: string | null;
  displayWidth: number;
  displayHeight: number;
  rotation: number;
  durationSec: number;
  fps: number | null;
  averageBitrateBps: number | null;
  hasAudio: boolean;
  canDecodeVideo: boolean;
  needsOptimization: boolean;
  optimizeReasons: string[];
  targetWidth: number;
  targetHeight: number;
  targetVideoBitrateBps: number;
  estimatedOutputBytes: number | null;
}

export interface PrepareVideoClipOptions {
  file: File;
  outputFilename: string;
  trim?: { startSec: number; endSec: number };
  probe?: VideoProbeInfo | null;
  onProgress?: (progress01: number) => void;
}

export interface PrepareVideoClipResult {
  file: File;
  optimized: boolean;
  usedRawFallback: boolean;
  fallbackNote?: string;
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

export function computeTargetDimensions(
  displayWidth: number,
  displayHeight: number
): { width: number; height: number; scaled: boolean } {
  if (
    !Number.isFinite(displayWidth) ||
    !Number.isFinite(displayHeight) ||
    displayWidth <= 0 ||
    displayHeight <= 0
  ) {
    return { width: 0, height: 0, scaled: false };
  }

  const longEdge = Math.max(displayWidth, displayHeight);
  const shortEdge = Math.min(displayWidth, displayHeight);
  const scale = Math.min(1, MAX_TARGET_LONG_EDGE / longEdge, MAX_TARGET_SHORT_EDGE / shortEdge);
  const scaled = scale < 1;

  const toEven = (dim: number): number =>
    scaled
      ? Math.max(2, Math.round((dim * scale) / 2) * 2)
      : Math.max(2, Math.floor(dim / 2) * 2);

  return {
    width: toEven(displayWidth),
    height: toEven(displayHeight),
    scaled,
  };
}

export function snapToStandardFps(fps: number | null | undefined): number | undefined {
  if (fps === null || fps === undefined || !Number.isFinite(fps) || fps <= 0) {
    return undefined;
  }
  const standardRates = [23.976, 24, 25, 29.97, 30, 48, 50, 59.94, 60, 100, 119.88, 120, 240];
  for (const std of standardRates) {
    if (Math.abs(fps - std) / std <= 0.005) {
      return std;
    }
  }
  if (fps <= 36) return 30;
  if (fps <= 72) return 60;
  if (fps <= 144) return 120;
  return Math.round(fps);
}

export function computeTargetVideoBitrate(
  width: number,
  height: number,
  fps: number | null,
  clipDurationSec?: number | null,
  sourceBitrateBps?: number | null
): number {
  let base = 6_000_000;
  if (fps !== null && Number.isFinite(fps)) {
    if (fps >= 100) {
      base = 12_000_000;
    } else if (fps >= 50) {
      base = 8_500_000;
    }
  }

  const areaFactor =
    width > 0 && height > 0
      ? Math.max(0.4, Math.min(1, (width * height) / (1920 * 1080)))
      : 1;
  let target = Math.round(base * areaFactor);

  if (sourceBitrateBps && Number.isFinite(sourceBitrateBps) && sourceBitrateBps > 0) {
    const sourceCap = Math.max(2_500_000, Math.round(sourceBitrateBps * 0.9));
    target = Math.min(target, sourceCap);
  }

  if (clipDurationSec && Number.isFinite(clipDurationSec) && clipDurationSec > 0) {
    const maxForCap =
      Math.floor((SAFE_TARGET_MAX_BYTES * 8) / clipDurationSec) - TARGET_AUDIO_BITRATE_BPS;
    if (maxForCap > 0) {
      target = Math.min(target, Math.max(2_000_000, maxForCap));
    }
  }

  return Math.max(2_000_000, Math.min(14_000_000, target));
}

export function evaluateOptimizationNeed(params: {
  isMp4Container: boolean;
  formatName: string;
  videoCodec: string | null;
  displayWidth: number;
  displayHeight: number;
  targetWidth: number;
  targetHeight: number;
  scaled: boolean;
  rotation: number;
  averageBitrateBps: number | null;
  fileSize: number;
}): { needsOptimization: boolean; optimizeReasons: string[] } {
  const {
    isMp4Container,
    formatName,
    videoCodec,
    displayWidth,
    displayHeight,
    targetWidth,
    targetHeight,
    scaled,
    rotation,
    averageBitrateBps,
    fileSize,
  } = params;

  const optimizeReasons: string[] = [];

  if (!isMp4Container) {
    optimizeReasons.push(`${formatName || "Video"} → MP4`);
  }
  if (videoCodec !== "avc") {
    optimizeReasons.push(`${(videoCodec || "video").toUpperCase()} → H.264`);
  }
  if (scaled) {
    const maxSrc = Math.max(displayWidth, displayHeight);
    const minSrc = Math.min(displayWidth, displayHeight);
    const minTarget = Math.min(targetWidth, targetHeight);
    const resLabel = maxSrc >= 3500 ? "4K" : `${minSrc}p`;
    optimizeReasons.push(`${resLabel} → ${minTarget}p`);
  }
  if (rotation !== 0) {
    optimizeReasons.push("bake rotation");
  }
  if (
    (averageBitrateBps !== null && averageBitrateBps > SKIP_OPTIMIZE_MAX_BITRATE_BPS) ||
    fileSize > MAX_CLIP_UPLOAD_BYTES
  ) {
    optimizeReasons.push("compress bitrate");
  }

  return {
    needsOptimization: optimizeReasons.length > 0,
    optimizeReasons,
  };
}

/**
 * Inspect container, codec, resolution, rotation, FPS, and decode compatibility
 * from file headers using Mediabunny without loading the whole file into memory.
 */
export async function probeVideoFile(file: File): Promise<VideoProbeInfo> {
  const lowerName = file.name.toLowerCase();
  const isMovExt = lowerName.endsWith(".mov");
  const isMp4Ext = lowerName.endsWith(".mp4");

  try {
    const mb = await import("mediabunny");
    const input = new mb.Input({
      source: new mb.BlobSource(file),
      formats: mb.ALL_FORMATS,
    });

    try {
      const format = await input.getFormat();
      const formatName =
        format instanceof mb.QuickTimeInputFormat
          ? "MOV"
          : format instanceof mb.Mp4InputFormat
            ? "MP4"
            : format.name;
      const isMp4Container = format instanceof mb.Mp4InputFormat && !isMovExt;

      const [videoTrack, audioTracks] = await Promise.all([
        input.getPrimaryVideoTrack(),
        input.getAudioTracks(),
      ]);
      const hasAudio = audioTracks.length > 0;

      let durationSec = 0;
      try {
        const metaDur = await input.getDurationFromMetadata();
        if (metaDur !== null && Number.isFinite(metaDur) && metaDur > 0) {
          durationSec = metaDur;
        } else {
          const computedDur = await input.computeDuration();
          if (Number.isFinite(computedDur) && computedDur > 0) {
            durationSec = computedDur;
          }
        }
      } catch {
        durationSec = 0;
      }

      if (!videoTrack) {
        const { needsOptimization, optimizeReasons } = evaluateOptimizationNeed({
          isMp4Container,
          formatName,
          videoCodec: null,
          displayWidth: 0,
          displayHeight: 0,
          targetWidth: 0,
          targetHeight: 0,
          scaled: false,
          rotation: 0,
          averageBitrateBps: null,
          fileSize: file.size,
        });
        return {
          formatName,
          isMp4Container,
          videoCodec: null,
          displayWidth: 0,
          displayHeight: 0,
          rotation: 0,
          durationSec,
          fps: null,
          averageBitrateBps: durationSec > 0 ? Math.round((file.size * 8) / durationSec) : null,
          hasAudio,
          canDecodeVideo: false,
          needsOptimization,
          optimizeReasons,
          targetWidth: 0,
          targetHeight: 0,
          targetVideoBitrateBps: computeTargetVideoBitrate(0, 0, null, durationSec, null),
          estimatedOutputBytes: null,
        };
      }

      const [displayWidth, displayHeight, rotation, videoCodec] = await Promise.all([
        videoTrack.getDisplayWidth(),
        videoTrack.getDisplayHeight(),
        videoTrack.getRotation(),
        videoTrack.getCodec(),
      ]);

      let canDecodeVideo = false;
      if (typeof VideoDecoder !== "undefined" && typeof VideoEncoder !== "undefined") {
        try {
          canDecodeVideo = await videoTrack.canDecode();
        } catch {
          canDecodeVideo = false;
        }
      }

      let fps: number | null = null;
      try {
        const metrics = await videoTrack.computeFrameRateMetrics({ targetPacketCount: 64 });
        const rawFps = metrics.bestGuessFrameRate || metrics.averageFrameRate || null;
        if (rawFps !== null && Number.isFinite(rawFps) && rawFps > 0 && rawFps <= 480) {
          fps = rawFps;
        }
      } catch {
        fps = null;
      }

      const averageBitrateBps =
        durationSec > 0 ? Math.round((file.size * 8) / durationSec) : null;
      const { width: targetWidth, height: targetHeight, scaled } = computeTargetDimensions(
        displayWidth,
        displayHeight
      );
      const targetVideoBitrateBps = computeTargetVideoBitrate(
        targetWidth,
        targetHeight,
        fps,
        durationSec,
        averageBitrateBps
      );

      const { needsOptimization, optimizeReasons } = evaluateOptimizationNeed({
        isMp4Container,
        formatName,
        videoCodec,
        displayWidth,
        displayHeight,
        targetWidth,
        targetHeight,
        scaled,
        rotation,
        averageBitrateBps,
        fileSize: file.size,
      });

      const estimatedOutputBytes =
        durationSec > 0
          ? Math.round(
              ((targetVideoBitrateBps + (hasAudio ? TARGET_AUDIO_BITRATE_BPS : 0)) / 8) *
                durationSec
            )
          : null;

      return {
        formatName,
        isMp4Container,
        videoCodec,
        displayWidth,
        displayHeight,
        rotation,
        durationSec,
        fps,
        averageBitrateBps,
        hasAudio,
        canDecodeVideo,
        needsOptimization,
        optimizeReasons,
        targetWidth,
        targetHeight,
        targetVideoBitrateBps,
        estimatedOutputBytes,
      };
    } finally {
      input.dispose();
    }
  } catch {
    const fallbackFormatName = isMovExt ? "MOV" : isMp4Ext ? "MP4" : "Video";
    const needsOptimization = !isMp4Ext || file.size > MAX_CLIP_UPLOAD_BYTES;
    return {
      formatName: fallbackFormatName,
      isMp4Container: isMp4Ext,
      videoCodec: null,
      displayWidth: 0,
      displayHeight: 0,
      rotation: 0,
      durationSec: 0,
      fps: null,
      averageBitrateBps: null,
      hasAudio: false,
      canDecodeVideo: false,
      needsOptimization,
      optimizeReasons: needsOptimization ? ["optimize container/size"] : [],
      targetWidth: 0,
      targetHeight: 0,
      targetVideoBitrateBps: computeTargetVideoBitrate(0, 0, null, null, null),
      estimatedOutputBytes: null,
    };
  }
}

/**
 * Prepare a video clip for upload: trims (if requested) and automatically converts/compresses
 * .MOV / >1080p / non-H.264 / high-bitrate sources into a max-1080p H.264 MP4 preserving native FPS & audio.
 * Falls back to uploading the raw file if WebCodecs fails and the file is <= 500 MiB (Full Video mode).
 */
export async function prepareVideoClip({
  file,
  outputFilename,
  trim,
  probe: providedProbe,
  onProgress,
}: PrepareVideoClipOptions): Promise<PrepareVideoClipResult> {
  if (trim) {
    if (
      !Number.isFinite(trim.startSec) ||
      !Number.isFinite(trim.endSec) ||
      trim.endSec <= trim.startSec + 0.5
    ) {
      throw new Error("Clip end time must be at least 0.5 seconds after start time.");
    }
  }

  const probe = providedProbe ?? (await probeVideoFile(file));

  if (!trim && !probe.needsOptimization && file.size <= MAX_CLIP_UPLOAD_BYTES) {
    return {
      file,
      optimized: false,
      usedRawFallback: false,
    };
  }

  const rawFallbackResult = (note: string): PrepareVideoClipResult => ({
    file,
    optimized: false,
    usedRawFallback: true,
    fallbackNote: note,
  });

  const canAttemptRawFallback = !trim && file.size <= MAX_CLIP_UPLOAD_BYTES;
  const shouldTranscodeVideo = probe.needsOptimization;
  const clipDurationSec = trim ? trim.endSec - trim.startSec : probe.durationSec;
  const clipVideoBitrateBps = computeTargetVideoBitrate(
    probe.targetWidth,
    probe.targetHeight,
    probe.fps,
    clipDurationSec > 0 ? clipDurationSec : null,
    probe.averageBitrateBps
  );

  const mb = await import("mediabunny");

  if (shouldTranscodeVideo) {
    const hasWebCodecs =
      typeof VideoEncoder !== "undefined" && typeof VideoDecoder !== "undefined";
    let canEncodeAvc = false;
    if (hasWebCodecs && probe.canDecodeVideo) {
      try {
        canEncodeAvc = await mb.canEncodeVideo("avc", {
          ...(probe.targetWidth > 0 && probe.targetHeight > 0
            ? { width: probe.targetWidth, height: probe.targetHeight }
            : {}),
        });
      } catch {
        canEncodeAvc = false;
      }
    }

    if (!hasWebCodecs || !probe.canDecodeVideo || !canEncodeAvc) {
      if (canAttemptRawFallback) {
        return rawFallbackResult(
          "Browser could not convert this codec locally; uploading original file directly."
        );
      }
      throw new Error(CODEC_UNSUPPORTED_ERROR);
    }
  }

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

      const snappedFrameRate = snapToStandardFps(probe.fps);
      const videoOptions = shouldTranscodeVideo
        ? {
            codec: "avc" as const,
            ...(probe.targetWidth > 0 && probe.targetHeight > 0
              ? {
                  width: probe.targetWidth,
                  height: probe.targetHeight,
                  fit: "fill" as const,
                }
              : {}),
            ...(snappedFrameRate ? { frameRate: snappedFrameRate } : {}),
            allowTransformationMetadata: false,
            quality: new mb.Quality({
              bitrate: clipVideoBitrateBps,
              bitrateMode: "variable" as const,
            }),
            forceTranscode: true,
          }
        : undefined;

      const audioOptions =
        discardAudio || !hasAudio
          ? { discard: true }
          : shouldTranscodeVideo
            ? {
                codec: "aac" as const,
                quality: new mb.Quality({ bitrate: TARGET_AUDIO_BITRATE_BPS }),
              }
            : undefined;

      const conversion = await mb.Conversion.init({
        input,
        output,
        tracks: "primary",
        showWarnings: false,
        ...(trim
          ? {
              trim: {
                start: trim.startSec,
                end: trim.endSec,
              },
            }
          : {}),
        ...(videoOptions ? { video: videoOptions } : {}),
        ...(audioOptions ? { audio: audioOptions } : {}),
      });

      if (!conversion.isValid) {
        const audioIncompatible =
          !discardAudio &&
          hasAudio &&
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
          `Browser could not process this video format with WebCodecs (${reasons || "unsupported codec"}).`
        );
      }

      conversion.onProgress = (progress) => {
        onProgress?.(Math.max(0, Math.min(1, progress)));
      };

      await conversion.execute();

      const buffer = target.buffer;
      if (!buffer || buffer.byteLength === 0) {
        throw new Error("Video processing produced an empty file.");
      }

      if (buffer.byteLength > MAX_CLIP_UPLOAD_BYTES) {
        throw new Error(
          `Processed clip (${formatFileSize(buffer.byteLength)}) exceeds the 500 MB per-upload limit. Shorten this rally segment.`
        );
      }

      return new File([buffer], outputFilename, { type: "video/mp4" });
    };

    try {
      const processedFile = await runConversion(!hasAudio);
      return {
        file: processedFile,
        optimized: shouldTranscodeVideo,
        usedRawFallback: false,
      };
    } catch (err) {
      if (hasAudio) {
        const msg = err instanceof Error ? err.message.toLowerCase() : "";
        const looksLikeAudioCodecError =
          msg.includes("audio") ||
          msg.includes("aac") ||
          msg.includes("opus") ||
          msg.includes("pcm");
        if (looksLikeAudioCodecError) {
          try {
            const processedNoAudio = await runConversion(true);
            return {
              file: processedNoAudio,
              optimized: shouldTranscodeVideo,
              usedRawFallback: false,
            };
          } catch (retryErr) {
            if (canAttemptRawFallback) {
              return rawFallbackResult(
                "Browser could not convert this codec locally; uploading original file directly."
              );
            }
            throw retryErr;
          }
        }
      }

      if (canAttemptRawFallback) {
        return rawFallbackResult(
          "Browser could not convert this codec locally; uploading original file directly."
        );
      }
      if (err instanceof Error && err.message.includes("500 MB")) {
        throw err;
      }
      throw new Error(CODEC_UNSUPPORTED_ERROR);
    }
  } finally {
    input.dispose();
  }
}

export interface TrimVideoSegmentOptions {
  file: File;
  startSec: number;
  endSec: number;
  outputFilename: string;
  onProgress?: (progress01: number) => void;
}

/**
 * Trim (and optimize if needed) a local video file to [startSec, endSec] in the browser.
 */
export async function trimVideoSegment({
  file,
  startSec,
  endSec,
  outputFilename,
  onProgress,
}: TrimVideoSegmentOptions): Promise<File> {
  const res = await prepareVideoClip({
    file,
    outputFilename,
    trim: { startSec, endSec },
    onProgress,
  });
  return res.file;
}
