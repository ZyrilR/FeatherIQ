"use client";

import React, { useEffect, useRef, useState } from "react";
import {
  CheckCircle2,
  Flag,
  Pause,
  Play,
  Plus,
  Scissors,
  ShieldCheck,
  SkipBack,
  SkipForward,
  Trash2,
  X,
} from "lucide-react";
import {
  MAX_CLIP_UPLOAD_BYTES,
  MAX_FULL_VIDEO_DURATION_SEC,
  RallyClip,
  VideoProbeInfo,
  formatFileSize,
  formatTimestamp,
} from "@/lib/videoTrimmer";

export type EditorMode = "full" | "split";

interface VideoRallyEditorProps {
  videoFile: File;
  mode: EditorMode;
  onModeChange: (mode: EditorMode) => void;
  clips: RallyClip[];
  onClipsChange: (clips: RallyClip[]) => void;
  videoProbe?: VideoProbeInfo | null;
  probing?: boolean;
  onDurationDetected?: (durationSec: number) => void;
  disabled?: boolean;
}

const CLIP_COLORS = [
  "bg-sky-500/70 border-sky-300",
  "bg-emerald-500/70 border-emerald-300",
  "bg-amber-500/70 border-amber-300",
  "bg-violet-500/70 border-violet-300",
  "bg-rose-500/70 border-rose-300",
];

function roundTenths(sec: number): number {
  return Math.round(sec * 10) / 10;
}

export default function VideoRallyEditor({
  videoFile,
  mode,
  onModeChange,
  clips,
  onClipsChange,
  videoProbe = null,
  probing = false,
  onDurationDetected,
  disabled = false,
}: VideoRallyEditorProps) {
  const videoRef = useRef<HTMLVideoElement | null>(null);
  const [objectUrl, setObjectUrl] = useState<string | null>(null);
  const [durationSec, setDurationSec] = useState<number>(0);
  const [currentTime, setCurrentTime] = useState<number>(0);
  const [isPlaying, setIsPlaying] = useState<boolean>(false);
  const [draftStart, setDraftStart] = useState<number | null>(null);
  const [draftEnd, setDraftEnd] = useState<number | null>(null);
  const [previewClipId, setPreviewClipId] = useState<string | null>(null);

  const effectiveDurationSec = durationSec > 0 ? durationSec : (videoProbe?.durationSec ?? 0);
  const exceedsFullDuration = effectiveDurationSec > MAX_FULL_VIDEO_DURATION_SEC;
  const canUseFullVideo = !exceedsFullDuration;

  const sourceResLabel =
    videoProbe && videoProbe.displayWidth > 0 && videoProbe.displayHeight > 0
      ? Math.max(videoProbe.displayWidth, videoProbe.displayHeight) >= 3500
        ? "4K"
        : `${Math.min(videoProbe.displayWidth, videoProbe.displayHeight)}p`
      : null;

  const targetResLabel =
    videoProbe && videoProbe.targetWidth > 0 && videoProbe.targetHeight > 0
      ? `${Math.min(videoProbe.targetWidth, videoProbe.targetHeight)}p`
      : "1080p";

  const sourceSummary = videoProbe
    ? [
        sourceResLabel,
        videoProbe.fps ? `${Math.round(videoProbe.fps)}fps` : null,
        videoProbe.formatName,
        formatFileSize(videoFile.size),
      ]
        .filter(Boolean)
        .join(" · ")
    : formatFileSize(videoFile.size);

  const estimatedSizeText =
    videoProbe?.estimatedOutputBytes && videoProbe.estimatedOutputBytes > 0
      ? ` (~${formatFileSize(videoProbe.estimatedOutputBytes)})`
      : "";

  useEffect(() => {
    const url = URL.createObjectURL(videoFile);
    setObjectUrl(url);
    setDurationSec(0);
    setCurrentTime(0);
    setIsPlaying(false);
    setDraftStart(null);
    setDraftEnd(null);
    setPreviewClipId(null);

    return () => {
      URL.revokeObjectURL(url);
    };
  }, [videoFile]);

  const seekTo = (targetSec: number) => {
    const video = videoRef.current;
    if (!video) return;
    const maxT = durationSec > 0 ? durationSec : video.duration || 0;
    const clamped = Math.max(0, Math.min(maxT, targetSec));
    video.currentTime = clamped;
    setCurrentTime(clamped);
  };

  const togglePlay = () => {
    const video = videoRef.current;
    if (!video || disabled) return;
    setPreviewClipId(null);
    if (video.paused) {
      void video.play();
    } else {
      video.pause();
    }
  };

  const handleTimeUpdate = () => {
    const video = videoRef.current;
    if (!video) return;
    const t = video.currentTime;
    setCurrentTime(t);

    if (previewClipId) {
      const targetClip = clips.find((c) => c.id === previewClipId);
      if (!targetClip || t >= targetClip.endSec) {
        video.pause();
        setPreviewClipId(null);
      }
    }
  };

  const handleMarkStart = () => {
    const t = roundTenths(currentTime);
    setDraftStart(t);
    if (draftEnd !== null && draftEnd <= t + 0.5) {
      setDraftEnd(null);
    }
  };

  const handleMarkEnd = () => {
    const t = roundTenths(currentTime);
    if (draftStart === null) {
      setDraftStart(roundTenths(Math.max(0, t - 15)));
    }
    setDraftEnd(t);
  };

  const canAddDraft =
    draftStart !== null &&
    draftEnd !== null &&
    draftEnd - draftStart >= 1.0;

  const handleAddClip = () => {
    if (!canAddDraft || draftStart === null || draftEnd === null) return;
    const nextClip: RallyClip = {
      id:
        typeof crypto !== "undefined" && typeof crypto.randomUUID === "function"
          ? crypto.randomUUID()
          : `${Date.now()}-${Math.random().toString(36).slice(2, 8)}`,
      label: `Rally ${clips.length + 1}`,
      startSec: roundTenths(draftStart),
      endSec: roundTenths(draftEnd),
    };
    onClipsChange([...clips, nextClip]);
    setDraftStart(null);
    setDraftEnd(null);
  };

  const handlePreviewClip = (clip: RallyClip) => {
    const video = videoRef.current;
    if (!video || disabled) return;
    if (previewClipId === clip.id && isPlaying) {
      video.pause();
      setPreviewClipId(null);
      return;
    }
    setPreviewClipId(clip.id);
    video.currentTime = clip.startSec;
    setCurrentTime(clip.startSec);
    void video.play();
  };

  const handleUpdateClipLabel = (id: string, label: string) => {
    onClipsChange(clips.map((c) => (c.id === id ? { ...c, label } : c)));
  };

  const handleNudgeClip = (id: string, field: "startSec" | "endSec", delta: number) => {
    onClipsChange(
      clips.map((c) => {
        if (c.id !== id) return c;
        const maxT = durationSec > 0 ? durationSec : 36000;
        if (field === "startSec") {
          const nextStart = roundTenths(Math.max(0, Math.min(c.endSec - 1.0, c.startSec + delta)));
          return { ...c, startSec: nextStart };
        }
        const nextEnd = roundTenths(Math.min(maxT, Math.max(c.startSec + 1.0, c.endSec + delta)));
        return { ...c, endSec: nextEnd };
      })
    );
  };

  const handleRemoveClip = (id: string) => {
    if (previewClipId === id) {
      videoRef.current?.pause();
      setPreviewClipId(null);
    }
    onClipsChange(clips.filter((c) => c.id !== id));
  };

  const safeDuration = durationSec > 0 ? durationSec : 1;
  const playheadPct = Math.min(100, Math.max(0, (currentTime / safeDuration) * 100));

  const draftPreviewEnd =
    draftEnd !== null
      ? draftEnd
      : draftStart !== null && currentTime > draftStart
        ? currentTime
        : null;

  return (
    <div className="space-y-4 rounded-xl border border-slate-800 bg-slate-950/70 p-4">
      <div className="flex flex-wrap items-center justify-between gap-3">
        <div>
          <div className="flex flex-wrap items-center gap-2">
            <h3 className="text-sm font-semibold text-white">
              Local Rally Editor &amp; Trimmer
            </h3>
            <span className="inline-flex items-center gap-1 rounded-full border border-emerald-500/30 bg-emerald-500/10 px-2.5 py-0.5 text-[11px] font-medium text-emerald-300">
              <ShieldCheck className="h-3 w-3" />
              100% local in browser · preserves original audio · nothing uploads until Analyze
            </span>
          </div>
          <p className="mt-1 text-xs text-slate-400">
            {videoFile.name} · {formatFileSize(videoFile.size)}
            {effectiveDurationSec > 0 ? ` · ${formatTimestamp(effectiveDurationSec)} total` : ""}
          </p>
        </div>

        <div className="flex flex-wrap gap-2">
          <button
            type="button"
            disabled={disabled || !canUseFullVideo}
            onClick={() => onModeChange("full")}
            className={`inline-flex items-center gap-1.5 rounded-lg px-3 py-1.5 text-xs font-semibold transition ${
              mode === "full"
                ? "bg-sky-500 text-slate-950"
                : "border border-slate-700 bg-slate-900 text-slate-300 hover:bg-slate-800"
            } disabled:cursor-not-allowed disabled:opacity-40`}
          >
            <CheckCircle2 className="h-3.5 w-3.5" />
            Use Full Video (Skip Editing)
          </button>
          <button
            type="button"
            disabled={disabled}
            onClick={() => onModeChange("split")}
            className={`inline-flex items-center gap-1.5 rounded-lg px-3 py-1.5 text-xs font-semibold transition ${
              mode === "split"
                ? "bg-sky-500 text-slate-950"
                : "border border-slate-700 bg-slate-900 text-slate-300 hover:bg-slate-800"
            } disabled:cursor-not-allowed disabled:opacity-40`}
          >
            <Scissors className="h-3.5 w-3.5" />
            Split into Rally Clips
            {clips.length > 0 && (
              <span
                className={`rounded-full px-1.5 py-0.2 text-[10px] font-bold ${
                  mode === "split"
                    ? "bg-slate-950/20 text-slate-950"
                    : "bg-sky-500/20 text-sky-300"
                }`}
              >
                {clips.length}
              </span>
            )}
          </button>
        </div>
      </div>

      {probing && (
        <p className="rounded-lg border border-slate-800 bg-slate-900/60 px-3 py-2 text-xs text-slate-300">
          Inspecting video format &amp; resolution...
        </p>
      )}

      {!probing && videoProbe?.needsOptimization && (
        !videoProbe.canDecodeVideo ? (
          videoFile.size > MAX_CLIP_UPLOAD_BYTES ? (
            <p className="rounded-lg border border-rose-500/40 bg-rose-950/40 px-3 py-2 text-xs text-rose-200">
              {sourceSummary} exceeds 500 MB and this browser cannot decode/convert its codec locally (common with iPhone 10-bit HDR HEVC .MOV on Windows). Upload directly from iPhone Safari, trim a shorter clip, or set iPhone Camera → Formats → Most Compatible.
            </p>
          ) : (
            <p className="rounded-lg border border-amber-500/30 bg-amber-950/30 px-3 py-2 text-xs text-amber-200">
              {sourceSummary} — browser WebCodecs cannot convert this codec locally — Full Video mode will upload the original file directly and the Vision AI worker will normalize &amp; compress it to 1080p MP4 during analysis.
            </p>
          )
        ) : (
          <p className="rounded-lg border border-sky-500/30 bg-sky-950/30 px-3 py-2 text-xs text-sky-200">
            <span className="font-semibold text-sky-100">{sourceSummary}</span> → Auto-optimizing to{" "}
            <span className="font-semibold text-emerald-300">
              {mode === "full"
                ? `${targetResLabel} MP4${estimatedSizeText}`
                : `${targetResLabel} H.264 MP4 per rally`}
            </span>{" "}
            (native FPS &amp; audio preserved)
          </p>
        )
      )}

      {!probing && videoProbe && !videoProbe.needsOptimization && (
        <p className="rounded-lg border border-emerald-500/30 bg-emerald-950/25 px-3 py-2 text-xs text-emerald-200">
          Already optimized (
          {sourceResLabel ? `${sourceResLabel} ` : ""}
          {videoProbe.formatName} · {formatFileSize(videoFile.size)}) — uploads directly without re-encoding
        </p>
      )}

      {!canUseFullVideo && (
        <p className="rounded-lg border border-amber-500/30 bg-amber-950/30 px-3 py-2 text-xs text-amber-200">
          This video is {formatTimestamp(effectiveDurationSec)} (over the 2:00 full-video limit). Split it into individual 15–90s rally clips below — only the trimmed &amp; optimized rallies will be uploaded.
        </p>
      )}

      {mode === "full" ? (
        <div className="flex flex-wrap items-center justify-between gap-3 rounded-lg border border-slate-800 bg-slate-900/60 px-3.5 py-2.5 text-xs text-slate-300">
          <span>
            {videoProbe?.needsOptimization && videoProbe.canDecodeVideo
              ? `Auto-optimizing ${formatFileSize(videoFile.size)} ${videoProbe.formatName} → ${targetResLabel} H.264 MP4${estimatedSizeText} locally on Analyze (native FPS & audio preserved). Calibrate the court below and click Analyze.`
              : videoProbe?.needsOptimization &&
                  !videoProbe.canDecodeVideo &&
                  videoFile.size <= MAX_CLIP_UPLOAD_BYTES
                ? `Uploading the original ${formatFileSize(videoFile.size)} file directly — Vision AI worker will normalize & compress it to 1080p MP4 during analysis. Calibrate the court below and click Analyze.`
                : `Uploading the full ${formatFileSize(videoFile.size)} clip without trimming. Calibrate the court below and click Analyze.`}
          </span>
          <button
            type="button"
            disabled={disabled}
            onClick={() => onModeChange("split")}
            className="font-medium text-sky-400 hover:text-sky-300 disabled:opacity-40"
          >
            Split / Trim Rallies Instead →
          </button>
        </div>
      ) : (
        <div className="space-y-4">
          {/* Local Video Preview */}
          <div className="overflow-hidden rounded-xl border border-slate-800 bg-black">
            {objectUrl && (
              <video
                ref={videoRef}
                src={objectUrl}
                preload="metadata"
                playsInline
                onLoadedMetadata={(e) => {
                  const dur = e.currentTarget.duration;
                  const validDur = Number.isFinite(dur) ? dur : 0;
                  setDurationSec(validDur);
                  if (validDur > 0) {
                    onDurationDetected?.(validDur);
                  }
                }}
                onTimeUpdate={handleTimeUpdate}
                onPlay={() => setIsPlaying(true)}
                onPause={() => setIsPlaying(false)}
                onEnded={() => {
                  setIsPlaying(false);
                  setPreviewClipId(null);
                }}
                onClick={togglePlay}
                className="max-h-[380px] w-full cursor-pointer object-contain"
              />
            )}
          </div>

          {/* Transport + Scrubber + Visual Rally Timeline */}
          <div className="space-y-2.5 rounded-xl border border-slate-800 bg-slate-900/50 p-3">
            <div className="flex flex-wrap items-center justify-between gap-2">
              <div className="flex items-center gap-1.5">
                <button
                  type="button"
                  disabled={disabled}
                  onClick={togglePlay}
                  className="inline-flex items-center gap-1.5 rounded-lg bg-sky-500 px-3 py-1.5 text-xs font-semibold text-slate-950 hover:bg-sky-400 disabled:opacity-40"
                >
                  {isPlaying ? <Pause className="h-3.5 w-3.5" /> : <Play className="h-3.5 w-3.5" />}
                  {isPlaying ? "Pause" : "Play"}
                </button>
                <button
                  type="button"
                  disabled={disabled}
                  onClick={() => seekTo(currentTime - 5)}
                  className="inline-flex items-center gap-1 rounded-lg border border-slate-700 bg-slate-800 px-2 py-1.5 text-xs text-slate-200 hover:bg-slate-700 disabled:opacity-40"
                  title="Back 5 seconds"
                >
                  <SkipBack className="h-3 w-3" />
                  5s
                </button>
                <button
                  type="button"
                  disabled={disabled}
                  onClick={() => seekTo(currentTime - 1)}
                  className="rounded-lg border border-slate-700 bg-slate-800 px-2 py-1.5 text-xs text-slate-200 hover:bg-slate-700 disabled:opacity-40"
                  title="Back 1 second"
                >
                  -1s
                </button>
                <button
                  type="button"
                  disabled={disabled}
                  onClick={() => seekTo(currentTime + 1)}
                  className="rounded-lg border border-slate-700 bg-slate-800 px-2 py-1.5 text-xs text-slate-200 hover:bg-slate-700 disabled:opacity-40"
                  title="Forward 1 second"
                >
                  +1s
                </button>
                <button
                  type="button"
                  disabled={disabled}
                  onClick={() => seekTo(currentTime + 5)}
                  className="inline-flex items-center gap-1 rounded-lg border border-slate-700 bg-slate-800 px-2 py-1.5 text-xs text-slate-200 hover:bg-slate-700 disabled:opacity-40"
                  title="Forward 5 seconds"
                >
                  5s
                  <SkipForward className="h-3 w-3" />
                </button>
              </div>

              <div className="font-mono text-xs text-slate-200">
                {formatTimestamp(currentTime)}{" "}
                <span className="text-slate-500">/ {formatTimestamp(durationSec)}</span>
              </div>
            </div>

            {/* Visual Timeline Track showing saved rallies + active draft + playhead */}
            <div className="space-y-1">
              <div className="relative h-6 w-full overflow-hidden rounded-md border border-slate-800 bg-slate-950">
                {durationSec > 0 &&
                  clips.map((c, idx) => {
                    const left = (c.startSec / safeDuration) * 100;
                    const width = Math.max(0.6, ((c.endSec - c.startSec) / safeDuration) * 100);
                    const colorCls = CLIP_COLORS[idx % CLIP_COLORS.length];
                    return (
                      <button
                        key={c.id}
                        type="button"
                        onClick={() => seekTo(c.startSec)}
                        title={`${c.label}: ${formatTimestamp(c.startSec)} – ${formatTimestamp(c.endSec)}`}
                        style={{ left: `${left}%`, width: `${width}%` }}
                        className={`absolute top-1 bottom-1 rounded-sm border ${colorCls} transition hover:brightness-110`}
                      />
                    );
                  })}

                {durationSec > 0 && draftStart !== null && draftPreviewEnd !== null && draftPreviewEnd > draftStart && (
                  <div
                    style={{
                      left: `${(draftStart / safeDuration) * 100}%`,
                      width: `${((draftPreviewEnd - draftStart) / safeDuration) * 100}%`,
                    }}
                    className="pointer-events-none absolute top-0.5 bottom-0.5 rounded-sm border border-dashed border-sky-300 bg-sky-400/25"
                  />
                )}

                {durationSec > 0 && draftStart !== null && (
                  <div
                    style={{ left: `${(draftStart / safeDuration) * 100}%` }}
                    className="pointer-events-none absolute top-0 bottom-0 w-0.5 bg-sky-400"
                  />
                )}

                <div
                  style={{ left: `${playheadPct}%` }}
                  className="pointer-events-none absolute top-0 bottom-0 w-0.5 bg-white shadow-[0_0_6px_rgba(255,255,255,0.85)]"
                />
              </div>

              <input
                type="range"
                aria-label="Video timeline scrubber"
                min={0}
                max={durationSec > 0 ? durationSec : 0}
                step={0.1}
                disabled={disabled || durationSec <= 0}
                value={Math.min(currentTime, durationSec || 0)}
                onChange={(e) => {
                  setPreviewClipId(null);
                  seekTo(Number(e.target.value));
                }}
                className="h-1.5 w-full cursor-pointer accent-sky-500 disabled:opacity-40"
              />
            </div>

            {/* Marking Controls */}
            <div className="flex flex-wrap items-center justify-between gap-2 pt-1">
              <div className="flex flex-wrap items-center gap-2">
                <button
                  type="button"
                  disabled={disabled || durationSec <= 0}
                  onClick={handleMarkStart}
                  className="inline-flex items-center gap-1.5 rounded-lg border border-sky-500/40 bg-sky-500/15 px-3 py-1.5 text-xs font-semibold text-sky-300 hover:bg-sky-500/25 disabled:opacity-40"
                >
                  <Flag className="h-3.5 w-3.5" />
                  Mark Start
                </button>
                <button
                  type="button"
                  disabled={disabled || durationSec <= 0}
                  onClick={handleMarkEnd}
                  className="inline-flex items-center gap-1.5 rounded-lg border border-emerald-500/40 bg-emerald-500/15 px-3 py-1.5 text-xs font-semibold text-emerald-300 hover:bg-emerald-500/25 disabled:opacity-40"
                >
                  <Flag className="h-3.5 w-3.5" />
                  Mark End
                </button>

                {(draftStart !== null || draftEnd !== null) && (
                  <div className="flex items-center gap-2 rounded-lg border border-slate-800 bg-slate-950 px-2.5 py-1 text-xs text-slate-300">
                    <span className="font-mono">
                      {draftStart !== null ? formatTimestamp(draftStart) : "--:--"} →{" "}
                      {draftEnd !== null ? formatTimestamp(draftEnd) : "--:--"}
                    </span>
                    {draftStart !== null && draftEnd !== null && (
                      <span className="text-slate-400">
                        ({Math.max(0, draftEnd - draftStart).toFixed(1)}s)
                      </span>
                    )}
                    <button
                      type="button"
                      onClick={() => {
                        setDraftStart(null);
                        setDraftEnd(null);
                      }}
                      className="text-slate-500 hover:text-slate-200"
                      title="Clear draft markers"
                    >
                      <X className="h-3.5 w-3.5" />
                    </button>
                  </div>
                )}
              </div>

              <button
                type="button"
                disabled={disabled || !canAddDraft}
                onClick={handleAddClip}
                className="inline-flex items-center gap-1.5 rounded-lg bg-emerald-500 px-3.5 py-1.5 text-xs font-semibold text-slate-950 hover:bg-emerald-400 disabled:cursor-not-allowed disabled:opacity-40"
              >
                <Plus className="h-3.5 w-3.5" />
                Add Rally Clip
              </button>
            </div>
          </div>

          {/* Saved Rally Clips Queue */}
          <div className="space-y-2">
            <div className="flex items-center justify-between">
              <span className="text-xs font-semibold uppercase tracking-wider text-slate-400">
                Queued Rally Clips ({clips.length})
              </span>
              {canUseFullVideo && (
                <button
                  type="button"
                  disabled={disabled}
                  onClick={() => onModeChange("full")}
                  className="text-xs text-slate-400 hover:text-sky-300 disabled:opacity-40"
                >
                  Skip Editing (Use Full Video)
                </button>
              )}
            </div>

            {clips.length === 0 ? (
              <p className="rounded-lg border border-dashed border-slate-800 bg-slate-900/30 px-3.5 py-3 text-xs text-slate-400">
                Scrub or play to where a rally starts, click <strong className="text-sky-300">Mark Start</strong>, scrub to the end of the rally, click <strong className="text-emerald-300">Mark End</strong>, then click <strong className="text-emerald-400">Add Rally Clip</strong>.
              </p>
            ) : (
              <div className="space-y-2">
                {clips.map((clip, idx) => {
                  const dur = clip.endSec - clip.startSec;
                  const isSoftWarn = dur < 3 || dur > 95;
                  const isPreviewing = previewClipId === clip.id && isPlaying;
                  return (
                    <div
                      key={clip.id}
                      className="flex flex-wrap items-center justify-between gap-2 rounded-lg border border-slate-800 bg-slate-900/70 px-3 py-2"
                    >
                      <div className="flex min-w-[200px] flex-1 flex-wrap items-center gap-2.5">
                        <span className="inline-flex h-5 w-5 shrink-0 items-center justify-center rounded-full bg-slate-800 text-[11px] font-bold text-sky-300">
                          {idx + 1}
                        </span>
                        <input
                          type="text"
                          value={clip.label}
                          disabled={disabled}
                          onChange={(e) => handleUpdateClipLabel(clip.id, e.target.value)}
                          className="w-36 rounded-md border border-slate-700 bg-slate-950 px-2 py-1 text-xs font-medium text-white focus:border-sky-500 focus:outline-none disabled:opacity-50"
                        />
                        <div className="flex items-center gap-1 font-mono text-xs text-slate-300">
                          <button
                            type="button"
                            disabled={disabled}
                            onClick={() => handleNudgeClip(clip.id, "startSec", -0.5)}
                            className="rounded border border-slate-700 px-1 text-[10px] text-slate-400 hover:text-white disabled:opacity-40"
                            title="Start -0.5s"
                          >
                            -
                          </button>
                          <span>{formatTimestamp(clip.startSec)}</span>
                          <button
                            type="button"
                            disabled={disabled}
                            onClick={() => handleNudgeClip(clip.id, "startSec", 0.5)}
                            className="rounded border border-slate-700 px-1 text-[10px] text-slate-400 hover:text-white disabled:opacity-40"
                            title="Start +0.5s"
                          >
                            +
                          </button>
                          <span className="px-1 text-slate-500">→</span>
                          <button
                            type="button"
                            disabled={disabled}
                            onClick={() => handleNudgeClip(clip.id, "endSec", -0.5)}
                            className="rounded border border-slate-700 px-1 text-[10px] text-slate-400 hover:text-white disabled:opacity-40"
                            title="End -0.5s"
                          >
                            -
                          </button>
                          <span>{formatTimestamp(clip.endSec)}</span>
                          <button
                            type="button"
                            disabled={disabled}
                            onClick={() => handleNudgeClip(clip.id, "endSec", 0.5)}
                            className="rounded border border-slate-700 px-1 text-[10px] text-slate-400 hover:text-white disabled:opacity-40"
                            title="End +0.5s"
                          >
                            +
                          </button>
                        </div>

                        <span
                          className={`rounded-full px-2 py-0.5 text-[11px] font-medium ${
                            isSoftWarn
                              ? "bg-amber-500/15 text-amber-300"
                              : "bg-slate-800 text-slate-300"
                          }`}
                        >
                          {dur.toFixed(1)}s{isSoftWarn ? " (rec. 15–90s)" : ""}
                        </span>
                      </div>

                      <div className="flex items-center gap-1.5">
                        <button
                          type="button"
                          disabled={disabled}
                          onClick={() => handlePreviewClip(clip)}
                          className="inline-flex items-center gap-1 rounded-md border border-slate-700 bg-slate-800 px-2.5 py-1 text-xs font-medium text-slate-200 hover:bg-slate-700 disabled:opacity-40"
                        >
                          {isPreviewing ? (
                            <Pause className="h-3 w-3 text-sky-400" />
                          ) : (
                            <Play className="h-3 w-3 text-sky-400" />
                          )}
                          {isPreviewing ? "Stop" : "Preview"}
                        </button>
                        <button
                          type="button"
                          disabled={disabled}
                          onClick={() => handleRemoveClip(clip.id)}
                          aria-label={`Remove ${clip.label}`}
                          className="rounded-md border border-slate-800 bg-slate-950 p-1.5 text-slate-400 hover:border-rose-500/40 hover:text-rose-300 disabled:opacity-40"
                        >
                          <Trash2 className="h-3.5 w-3.5" />
                        </button>
                      </div>
                    </div>
                  );
                })}
              </div>
            )}
          </div>
        </div>
      )}
    </div>
  );
}
