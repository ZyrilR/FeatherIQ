"use client";

import React, { useCallback, useEffect, useState } from "react";
import { Upload, Video, Sparkles, ChevronRight } from "lucide-react";
import CourtCalibrator from "@/components/CourtCalibrator";
import MatchDashboard from "@/components/MatchDashboard";
import ProgressBar from "@/components/ProgressBar";
import VideoRallyEditor, { EditorMode } from "@/components/VideoRallyEditor";
import {
  CALIBRATION_PRESETS,
  COURT_INTERSECTION_MAP,
  CalibrationPresetId,
  validateHomography,
} from "@/lib/courtPresets";
import {
  MAX_CLIP_UPLOAD_BYTES,
  MAX_FULL_VIDEO_DURATION_SEC,
  RallyClip,
  VideoProbeInfo,
  prepareVideoClip,
  probeVideoFile,
} from "@/lib/videoTrimmer";
import type { SerializedPlayerAnchors } from "@/lib/playerPreviewDetect";

interface MatchSummaryItem {
  id: string;
  title: string;
  match_format: string;
  status: string;
  progress_pct?: number | null;
  progress_stage?: string | null;
  created_at: string;
}

function uploadFileWithProgress(
  uploadUrl: string,
  file: File,
  contentType: string,
  onProgress: (fraction: number) => void
): Promise<void> {
  return new Promise((resolve, reject) => {
    const xhr = new XMLHttpRequest();
    xhr.open("PUT", uploadUrl);
    xhr.setRequestHeader("Content-Type", contentType);
    xhr.upload.onprogress = (event) => {
      if (event.lengthComputable && event.total > 0) {
        onProgress(Math.min(1, event.loaded / event.total));
      }
    };
    xhr.onload = () => {
      if (xhr.status >= 200 && xhr.status < 300) {
        onProgress(1);
        resolve();
      } else {
        reject(new Error("Failed to upload video to Cloudflare R2"));
      }
    };
    xhr.onerror = () => reject(new Error("Failed to upload video to Cloudflare R2"));
    xhr.onabort = () => reject(new Error("Video upload was aborted"));
    xhr.send(file);
  });
}

export default function HomePage() {
  const [matches, setMatches] = useState<MatchSummaryItem[]>([]);
  const [selectedMatchId, setSelectedMatchId] = useState<string | null>(null);

  const [title, setTitle] = useState("");
  const [matchFormat, setMatchFormat] = useState<"singles" | "doubles">("doubles");
  const [calibrationPreset, setCalibrationPreset] = useState<CalibrationPresetId>("full_doubles");
  const [videoFile, setVideoFile] = useState<File | null>(null);
  const [videoProbe, setVideoProbe] = useState<VideoProbeInfo | null>(null);
  const [probingVideo, setProbingVideo] = useState(false);
  const [detectedDurationSec, setDetectedDurationSec] = useState(0);
  const [editorMode, setEditorMode] = useState<EditorMode>("full");
  const [rallyClips, setRallyClips] = useState<RallyClip[]>([]);
  const [corners, setCorners] = useState<[number, number][]>([]);
  const [customIntersectionIds, setCustomIntersectionIds] = useState<string[]>([]);
  const [targetPlayer, setTargetPlayer] = useState("P1");
  const [playerAnchors, setPlayerAnchors] = useState<SerializedPlayerAnchors | null>(null);
  const [submitting, setSubmitting] = useState(false);
  const [progressStatus, setProgressStatus] = useState<{
    stage: "optimizing" | "trimming" | "uploading" | "queuing";
    clipIndex: number;
    clipCount: number;
    clipLabel: string;
    pct: number;
  } | null>(null);
  const [error, setError] = useState<string | null>(null);

  const loadMatches = useCallback(async () => {
    try {
      const res = await fetch("/api/matches");
      if (res.ok) {
        const data = await res.json();
        setMatches(data.matches || []);
      }
    } catch {
      // Ignore initial load error when DB env vars are not configured yet
    }
  }, []);

  useEffect(() => {
    loadMatches();
  }, [loadMatches]);

  useEffect(() => {
    if (!videoFile) {
      setVideoProbe(null);
      setProbingVideo(false);
      setDetectedDurationSec(0);
      return;
    }

    let cancelled = false;
    setProbingVideo(true);

    void probeVideoFile(videoFile)
      .then((probe) => {
        if (cancelled) return;
        setVideoProbe(probe);
        if (probe.durationSec > 0) {
          setDetectedDurationSec(probe.durationSec);
        }
        setEditorMode(probe.durationSec > MAX_FULL_VIDEO_DURATION_SEC ? "split" : "full");
      })
      .finally(() => {
        if (!cancelled) {
          setProbingVideo(false);
        }
      });

    return () => {
      cancelled = true;
    };
  }, [videoFile]);

  useEffect(() => {
    const hasActiveJobs = matches.some(
      (m) => m.status === "queued" || m.status === "processing"
    );
    if (!hasActiveJobs) return;
    const timer = setTimeout(() => {
      void loadMatches();
    }, 3000);
    return () => clearTimeout(timer);
  }, [matches, loadMatches]);

  const activeDstMeters: [number, number][] =
    calibrationPreset === "custom"
      ? customIntersectionIds
          .map((id) => COURT_INTERSECTION_MAP[id])
          .filter((pt): pt is NonNullable<typeof pt> => Boolean(pt))
          .map((pt) => [pt.x_m, pt.y_m])
      : CALIBRATION_PRESETS[calibrationPreset].dstMeters;

  const hasValidCalibration =
    corners.length >= 4 &&
    (calibrationPreset === "custom" ? corners.length <= 22 : corners.length === 4) &&
    activeDstMeters.length === corners.length &&
    validateHomography(corners, activeDstMeters).valid;

  const serializedCourtCorners =
    calibrationPreset === "custom" && hasValidCalibration
      ? corners.map(([nx, ny], idx) => [
          nx,
          ny,
          activeDstMeters[idx][0],
          activeDstMeters[idx][1],
        ])
      : corners;

  const handleAnalyze = async (e: React.FormEvent) => {
    e.preventDefault();
    if (!videoFile || !hasValidCalibration) return;

    const effectiveDurationSec = detectedDurationSec || videoProbe?.durationSec || 0;
    if (editorMode === "full" && effectiveDurationSec > MAX_FULL_VIDEO_DURATION_SEC) {
      setError("Video exceeds the 2-minute full-video limit. Split it into individual rally clips before uploading.");
      return;
    }
    if (editorMode === "split" && rallyClips.length === 0) {
      setError("Add at least 1 rally clip or switch to Use Full Video (Skip Editing).");
      return;
    }

    setSubmitting(true);
    setError(null);

    const baseTitle = title.trim() || videoFile.name.replace(/\.[^.]+$/, "");
    const createdMatchIds: string[] = [];
    const totalCount = editorMode === "full" ? 1 : rallyClips.length;
    let activeClipLabel = "Full Video";

    const uploadAndQueue = async (
      clipFile: File,
      clipTitle: string,
      clipIndex: number,
      clipCount: number,
      clipLabel: string
    ): Promise<string> => {
      setProgressStatus({
        stage: "uploading",
        clipIndex,
        clipCount,
        clipLabel,
        pct: 0,
      });

      const urlRes = await fetch("/api/upload-url", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({
          filename: clipFile.name,
          contentType: clipFile.type || "video/mp4",
          fileSize: clipFile.size,
        }),
      });
      if (!urlRes.ok) {
        const errData = await urlRes.json().catch(() => ({}));
        throw new Error(errData.error || "Failed to get upload URL");
      }
      const { key, uploadUrl } = await urlRes.json();

      const resolvedContentType = clipFile.type || "video/mp4";
      await uploadFileWithProgress(uploadUrl, clipFile, resolvedContentType, (frac) => {
        setProgressStatus({
          stage: "uploading",
          clipIndex,
          clipCount,
          clipLabel,
          pct: Math.round(frac * 100),
        });
      });

      setProgressStatus({
        stage: "queuing",
        clipIndex,
        clipCount,
        clipLabel,
        pct: 95,
      });

      const matchRes = await fetch("/api/matches", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({
          title: clipTitle,
          matchFormat,
          targetPlayerLabel: targetPlayer,
          rawVideoKey: key,
          courtCorners: serializedCourtCorners,
          calibrationPreset,
          ...(playerAnchors ? { playerAnchors } : {}),
        }),
      });
      if (!matchRes.ok) {
        const errData = await matchRes.json().catch(() => ({}));
        throw new Error(errData.error || "Failed to queue analysis job");
      }
      const { matchId } = await matchRes.json();
      return matchId as string;
    };

    const safeBaseName = baseTitle.replace(/[^a-zA-Z0-9._-]/g, "_") || "rally";

    try {
      if (editorMode === "full") {
        const canUploadRawFallback =
          Boolean(videoProbe && !videoProbe.canDecodeVideo) &&
          videoFile.size <= MAX_CLIP_UPLOAD_BYTES;
        const shouldOptimizeFull =
          !canUploadRawFallback &&
          (Boolean(videoProbe?.needsOptimization) ||
            videoFile.size > MAX_CLIP_UPLOAD_BYTES ||
            !videoFile.name.toLowerCase().endsWith(".mp4"));

        let fileToUpload = videoFile;
        if (shouldOptimizeFull) {
          setProgressStatus({
            stage: "optimizing",
            clipIndex: 1,
            clipCount: 1,
            clipLabel: "Full Video",
            pct: 0,
          });
          const prepared = await prepareVideoClip({
            file: videoFile,
            outputFilename: `${safeBaseName}.mp4`,
            probe: videoProbe,
            onProgress: (p) =>
              setProgressStatus({
                stage: "optimizing",
                clipIndex: 1,
                clipCount: 1,
                clipLabel: "Full Video",
                pct: Math.round(p * 100),
              }),
          });
          fileToUpload = prepared.file;
        }

        const matchId = await uploadAndQueue(fileToUpload, baseTitle, 1, 1, "Full Video");
        createdMatchIds.push(matchId);
      } else {
        for (let i = 0; i < rallyClips.length; i++) {
          const clip = rallyClips[i];
          const clipLabel = clip.label.trim() || `Rally ${i + 1}`;
          activeClipLabel = clipLabel;
          const clipTitle =
            rallyClips.length === 1 ? baseTitle : `${baseTitle} — ${clipLabel}`;
          const outputFilename = `${safeBaseName}_rally_${i + 1}.mp4`;

          setProgressStatus({
            stage: "trimming",
            clipIndex: i + 1,
            clipCount: rallyClips.length,
            clipLabel,
            pct: 0,
          });

          const prepared = await prepareVideoClip({
            file: videoFile,
            outputFilename,
            trim: {
              startSec: clip.startSec,
              endSec: clip.endSec,
            },
            probe: videoProbe,
            onProgress: (p) =>
              setProgressStatus({
                stage: "trimming",
                clipIndex: i + 1,
                clipCount: rallyClips.length,
                clipLabel,
                pct: Math.round(p * 100),
              }),
          });

          const matchId = await uploadAndQueue(
            prepared.file,
            clipTitle,
            i + 1,
            rallyClips.length,
            clipLabel
          );
          createdMatchIds.push(matchId);
        }
      }

      setSelectedMatchId(createdMatchIds[0] ?? null);
      setVideoFile(null);
      setVideoProbe(null);
      setDetectedDurationSec(0);
      setEditorMode("full");
      setRallyClips([]);
      setCorners([]);
      setCustomIntersectionIds([]);
      setPlayerAnchors(null);
      setCalibrationPreset("full_doubles");
      setTitle("");
      await loadMatches();
    } catch (err) {
      const reason = err instanceof Error ? err.message : "Upload failed";
      if (createdMatchIds.length > 0) {
        await loadMatches();
        setError(
          `Queued ${createdMatchIds.length} of ${totalCount} clips before error on ${activeClipLabel}: ${reason}`
        );
      } else {
        setError(reason);
      }
    } finally {
      setSubmitting(false);
      setProgressStatus(null);
    }
  };

  const effectiveDurationSec = detectedDurationSec || videoProbe?.durationSec || 0;
  const blockedCodecTooLarge =
    editorMode === "full" &&
    Boolean(
      videoProbe &&
        !videoProbe.canDecodeVideo &&
        videoFile &&
        videoFile.size > MAX_CLIP_UPLOAD_BYTES
    );

  const canSubmit =
    Boolean(videoFile) &&
    hasValidCalibration &&
    !submitting &&
    !probingVideo &&
    !blockedCodecTooLarge &&
    (editorMode === "full"
      ? effectiveDurationSec <= MAX_FULL_VIDEO_DURATION_SEC
      : rallyClips.length > 0);

  return (
    <main className="mx-auto max-w-6xl px-4 py-8 sm:px-6">
      <header className="mb-8 flex flex-wrap items-center justify-between gap-4 border-b border-slate-800 pb-5">
        <div>
          <h1 className="text-2xl font-bold tracking-tight text-white">
            Feather<span className="text-sky-400">IQ</span>
          </h1>
          <p className="text-sm text-slate-400">
            Badminton Skill &amp; Rally Analytics · Single-Camera Vision AI + Gemini Coaching
          </p>
        </div>
        <button
          type="button"
          onClick={() => setSelectedMatchId(null)}
          className="inline-flex items-center gap-2 rounded-xl bg-sky-500 px-4 py-2 text-sm font-semibold text-slate-950 hover:bg-sky-400"
        >
          <Upload className="h-4 w-4" />
          New Rally Analysis
        </button>
      </header>

      <div className="grid gap-8 lg:grid-cols-[1fr_300px]">
        <section>
          {selectedMatchId ? (
            <MatchDashboard
              matchId={selectedMatchId}
              onDeleted={() => {
                setSelectedMatchId(null);
                void loadMatches();
              }}
              onStatusChange={() => {
                void loadMatches();
              }}
            />
          ) : (
            <form
              onSubmit={handleAnalyze}
              className="space-y-6 rounded-2xl border border-slate-800 bg-slate-900/60 p-6"
            >
              <div className="flex items-center gap-2 text-lg font-semibold text-white">
                <Sparkles className="h-5 w-5 text-sky-400" />
                Upload a Rear-Court Video (Single Rally or Full Match)
              </div>

              <div className="grid gap-4 sm:grid-cols-2">
                <div>
                  <label className="mb-1.5 block text-xs font-medium text-slate-300">
                    Match / Rally Title
                  </label>
                  <input
                    type="text"
                    value={title}
                    onChange={(e) => setTitle(e.target.value)}
                    placeholder="e.g., Tuesday Doubles Set 2"
                    className="w-full rounded-xl border border-slate-700 bg-slate-950 px-3.5 py-2.5 text-sm text-white placeholder:text-slate-500 focus:border-sky-500 focus:outline-none"
                  />
                </div>
                <div>
                  <label className="mb-1.5 block text-xs font-medium text-slate-300">
                    Format
                  </label>
                    <select
                      value={matchFormat}
                      onChange={(e) => {
                        const fmt = e.target.value as "singles" | "doubles";
                        setMatchFormat(fmt);
                        setPlayerAnchors(null);
                        if (fmt === "singles" && targetPlayer !== "P1" && targetPlayer !== "P2") {
                          setTargetPlayer("P1");
                        }
                      }}
                      className="w-full rounded-xl border border-slate-700 bg-slate-950 px-3.5 py-2.5 text-sm text-white focus:border-sky-500 focus:outline-none"
                    >
                    <option value="doubles">Doubles (4 Players)</option>
                    <option value="singles">Singles (2 Players)</option>
                  </select>
                </div>
              </div>

              <div>
                <label className="flex cursor-pointer flex-col items-center justify-center rounded-xl border border-dashed border-slate-700 bg-slate-950/60 p-6 text-center hover:border-sky-500/60">
                  <Video className="mb-2 h-8 w-8 text-sky-400" />
                  <span className="text-sm font-medium text-slate-200">
                    {videoFile
                      ? videoFile.name
                      : "Select .mov / .mp4 video (30/60/120+ fps · auto-converts 4K MOV to 1080p MP4 locally)"}
                  </span>
                  <input
                    type="file"
                    accept="video/*"
                    className="hidden"
                    onChange={(e) => {
                      const f = e.target.files?.[0] || null;
                      setVideoFile(f);
                      setVideoProbe(null);
                      setDetectedDurationSec(0);
                      setRallyClips([]);
                      setCorners([]);
                      setCustomIntersectionIds([]);
                      setPlayerAnchors(null);
                      setError(null);
                      setEditorMode("full");
                    }}
                  />
                </label>
              </div>

              {videoFile && (
                <>
                  <VideoRallyEditor
                    videoFile={videoFile}
                    mode={editorMode}
                    onModeChange={setEditorMode}
                    clips={rallyClips}
                    onClipsChange={setRallyClips}
                    videoProbe={videoProbe}
                    probing={probingVideo}
                    onDurationDetected={(dur) => {
                      setDetectedDurationSec(dur);
                      if (dur > MAX_FULL_VIDEO_DURATION_SEC) {
                        setEditorMode("split");
                      }
                    }}
                    disabled={submitting}
                  />

                  <CourtCalibrator
                    videoFile={videoFile}
                    matchFormat={matchFormat}
                    calibrationPreset={calibrationPreset}
                    onCalibrationPresetChange={setCalibrationPreset}
                    corners={corners}
                    onCornersChange={setCorners}
                    customIntersectionIds={customIntersectionIds}
                    onCustomIntersectionIdsChange={setCustomIntersectionIds}
                    targetPlayer={targetPlayer}
                    onTargetPlayerChange={setTargetPlayer}
                    onPlayerAnchorsChange={setPlayerAnchors}
                    initialSeekSec={rallyClips[0]?.startSec}
                  />
                </>
              )}

              {error && (
                <p className="rounded-lg bg-rose-950/50 px-3 py-2 text-sm text-rose-300">
                  {error}
                </p>
              )}

              {submitting ? (
                <div className="space-y-2.5 rounded-xl border border-sky-500/30 bg-sky-950/30 p-4">
                  <div
                    role="status"
                    aria-live="polite"
                    className="flex items-center justify-between gap-3 text-xs font-medium text-sky-200"
                  >
                    <span>
                      {progressStatus?.stage === "optimizing"
                        ? "Optimizing video locally (1080p MP4)"
                        : progressStatus?.stage === "trimming"
                          ? videoProbe?.needsOptimization
                            ? "Trimming & optimizing rally locally (1080p MP4)"
                            : "Trimming locally in browser"
                          : progressStatus?.stage === "uploading"
                            ? "Uploading clip to Cloudflare R2"
                            : "Queuing Vision AI analysis job"}
                      {progressStatus
                        ? ` · Clip ${progressStatus.clipIndex} of ${progressStatus.clipCount} (${progressStatus.clipLabel})`
                        : ""}
                    </span>
                    <span className="font-mono font-semibold text-sky-300">
                      {progressStatus ? `${progressStatus.pct}%` : "..."}
                    </span>
                  </div>
                  <ProgressBar
                    value={progressStatus?.pct ?? null}
                    indeterminate={!progressStatus || progressStatus.stage === "queuing"}
                    label="Video upload and queuing progress"
                    heightClassName="h-2.5"
                  />
                </div>
              ) : (
                <button
                  type="submit"
                  disabled={!canSubmit}
                  className="w-full rounded-xl bg-sky-500 py-3 text-sm font-semibold text-slate-950 transition hover:bg-sky-400 disabled:cursor-not-allowed disabled:opacity-40"
                >
                  {editorMode === "split"
                    ? rallyClips.length > 0
                      ? `${videoProbe?.needsOptimization ? "Trim, Optimize & Analyze" : "Trim & Analyze"} ${rallyClips.length} Rally ${
                          rallyClips.length === 1 ? "Clip" : "Clips"
                        } with FeatherIQ`
                      : "Add at least 1 Rally Clip above to Analyze"
                    : videoProbe?.needsOptimization && videoProbe.canDecodeVideo
                      ? "Optimize & Analyze Rally with FeatherIQ"
                      : "Analyze Rally with FeatherIQ"}
                </button>
              )}
            </form>
          )}
        </section>

        <aside className="space-y-3">
          <h2 className="text-sm font-semibold uppercase tracking-wider text-slate-400">
            Recent Matches
          </h2>
          {matches.length === 0 ? (
            <p className="rounded-xl border border-slate-800 bg-slate-900/40 p-4 text-xs text-slate-500">
              No analyzed matches yet. Upload a clip to get started.
            </p>
          ) : (
            <div className="space-y-2">
              {matches.map((m) => (
                <button
                  key={m.id}
                  type="button"
                  onClick={() => setSelectedMatchId(m.id)}
                  className={`flex w-full items-center justify-between rounded-xl border px-3.5 py-3 text-left transition ${
                    selectedMatchId === m.id
                      ? "border-sky-500 bg-sky-500/10"
                      : "border-slate-800 bg-slate-900/50 hover:border-slate-700"
                  }`}
                >
                  <div className="min-w-0 flex-1 pr-2">
                    <div className="truncate text-sm font-medium text-white">{m.title}</div>
                    <div className="flex items-center justify-between gap-2 text-xs text-slate-400">
                      <span>
                        {m.match_format} · {m.status}
                      </span>
                      {(m.status === "queued" || m.status === "processing") && (
                        <span className="font-mono text-[11px] text-sky-300">
                          {m.status === "processing" && typeof m.progress_pct === "number" && m.progress_pct > 0
                            ? `${Math.round(m.progress_pct)}%`
                            : "Queued"}
                        </span>
                      )}
                    </div>
                    {(m.status === "queued" || m.status === "processing") && (
                      <div className="mt-1.5">
                        <ProgressBar
                          value={m.progress_pct ?? 0}
                          indeterminate={
                            m.status === "queued" ||
                            typeof m.progress_pct !== "number" ||
                            m.progress_pct <= 0
                          }
                          label={`Progress for ${m.title}`}
                          heightClassName="h-1.5"
                        />
                      </div>
                    )}
                  </div>
                  <ChevronRight className="h-4 w-4 shrink-0 text-slate-500" />
                </button>
              ))}
            </div>
          )}
        </aside>
      </div>
    </main>
  );
}
