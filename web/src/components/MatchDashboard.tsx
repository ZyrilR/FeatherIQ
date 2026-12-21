"use client";

import React, { useEffect, useRef, useState } from "react";
import { Activity, Award, Check, Flame, Gauge, Loader2, Target, Trash2 } from "lucide-react";
import { CALIBRATION_PRESETS, isValidCalibrationPreset } from "@/lib/courtPresets";
import ProgressBar from "@/components/ProgressBar";

interface ShotRow {
  id: string;
  shot_number: number;
  player_label: string;
  shot_type: string;
  speed_kmh: number | string | null;
  speed_mph: number | string | null;
  quality_score: number;
  timestamp_sec: number;
  is_unforced_error: boolean;
}

interface MatchRecord {
  id: string;
  title: string;
  match_format: string;
  target_player_label: string;
  calibration_preset?: string;
  status: "queued" | "processing" | "completed" | "failed";
  progress_pct?: number | null;
  progress_stage?: string | null;
  fps?: number;
  speed_confidence?: string;
  error_message?: string;
  summary_stats?: {
    total_shots?: number;
    max_speed_kmh?: number | string | null;
    avg_quality_score?: number;
    distance_covered_ft?: Record<string, number>;
    shot_type_counts?: Record<string, number>;
    players_tracked?: string[];
    engine?: string;
    speed_method?: "tracked_drag_ode" | "drag_launch_est" | "avg_horizontal_est" | string;
    tracked_speed_shots?: number;
    camera_stabilized?: boolean;
    pose_gated_peaks_count?: number;
    shuttle_tracker?: string;
    shuttle_detection_rate?: number | null;
  };
  coaching_feedback?: {
    summary?: string;
    strengths?: string[];
    lacking?: string[];
    drills?: string[];
  };
}

interface MatchDashboardProps {
  matchId: string;
  onDeleted?: (matchId: string) => void;
  onStatusChange?: () => void;
}

const ANALYSIS_MILESTONES = [
  { label: "Queue", minPct: 0 },
  { label: "Download", minPct: 2 },
  { label: "SAM 2 & Shot AI", minPct: 12 },
  { label: "HUD Render", minPct: 64 },
  { label: "Coaching & Save", minPct: 86 },
] as const;

function formatMatchErrorMessage(raw?: string): { title: string; message: string; isTechnical: boolean } {
  const text = (raw || "").trim();
  const lower = text.toLowerCase();

  if (!text) {
    return {
      title: "Analysis Failed",
      message: "Something went wrong while analyzing this clip. Please try uploading again.",
      isTechnical: false,
    };
  }
  if (
    lower.includes("requests per day") ||
    lower.includes("daily quota") ||
    lower.includes("per day on free tier") ||
    lower.includes("resource_exhausted") ||
    lower.includes("429")
  ) {
    return {
      title: "AI Limit Reached",
      message: "The AI analysis service has temporarily reached its request limit. Please try again later.",
      isTechnical: true,
    };
  }
  if (
    lower.includes("503") ||
    lower.includes("service_unavailable") ||
    lower.includes("high demand") ||
    lower.includes("overloaded") ||
    lower.includes("unavailable") ||
    lower.includes("all gemini")
  ) {
    return {
      title: "AI Service Temporarily Busy",
      message: "We tried multiple times, but the AI analysis service is currently overloaded. Please try again in a few minutes.",
      isTechnical: true,
    };
  }
  if (lower.includes("timed out") || lower.includes("timeout") || lower.includes("deadline_exceeded")) {
    return {
      title: "Analysis Timed Out",
      message: "The AI service took too long to respond after multiple attempts. Please try again later.",
      isTechnical: true,
    };
  }
  return {
    title: "Analysis Failed",
    message: text,
    isTechnical: false,
  };
}

export default function MatchDashboard({
  matchId,
  onDeleted,
  onStatusChange,
}: MatchDashboardProps) {
  const [match, setMatch] = useState<MatchRecord | null>(null);
  const [shots, setShots] = useState<ShotRow[]>([]);
  const [videoUrl, setVideoUrl] = useState<string | null>(null);
  const lastStatusRef = useRef<string | null>(null);
  const onStatusChangeRef = useRef(onStatusChange);
  onStatusChangeRef.current = onStatusChange;

  const [confirmingDelete, setConfirmingDelete] = useState(false);
  const [deleting, setDeleting] = useState(false);
  const [deleteError, setDeleteError] = useState<string | null>(null);

  useEffect(() => {
    let timer: ReturnType<typeof setTimeout> | null = null;
    let active = true;

    lastStatusRef.current = null;
    setConfirmingDelete(false);
    setDeleteError(null);

    const load = async () => {
      const res = await fetch(`/api/matches/${matchId}`);
      if (!res.ok) return;
      const data = await res.json();
      if (!active) return;

      const nextStatus: string | undefined = data.match?.status;
      if (
        lastStatusRef.current !== null &&
        nextStatus &&
        lastStatusRef.current !== nextStatus
      ) {
        onStatusChangeRef.current?.();
      }
      if (nextStatus) {
        lastStatusRef.current = nextStatus;
      }

      setMatch(data.match);
      setShots(data.shots || []);
      setVideoUrl(data.annotatedVideoUrl || null);

      if (data.match.status === "queued" || data.match.status === "processing") {
        timer = setTimeout(load, 2000);
      }
    };

    load();
    return () => {
      active = false;
      if (timer) clearTimeout(timer);
    };
  }, [matchId]);

  const handleDelete = async () => {
    setDeleting(true);
    setDeleteError(null);
    try {
      const res = await fetch(`/api/matches/${matchId}`, { method: "DELETE" });
      if (!res.ok) {
        const errData = await res.json().catch(() => ({}));
        throw new Error(errData.error || "Failed to delete match");
      }
      onDeleted?.(matchId);
    } catch (err) {
      setDeleteError(err instanceof Error ? err.message : "Failed to delete match");
      setDeleting(false);
    }
  };

  const renderDeleteControl = () => (
    <div className="flex flex-col items-end gap-1">
      {confirmingDelete ? (
        <div className="flex items-center gap-2">
          <button
            type="button"
            disabled={deleting}
            onClick={handleDelete}
            className="inline-flex items-center gap-1.5 rounded-lg bg-rose-600 px-3 py-1.5 text-xs font-semibold text-white hover:bg-rose-500 disabled:opacity-50"
          >
            {deleting ? (
              <Loader2 className="h-3.5 w-3.5 animate-spin" />
            ) : (
              <Trash2 className="h-3.5 w-3.5" />
            )}
            {deleting ? "Deleting..." : "Confirm Delete"}
          </button>
          <button
            type="button"
            disabled={deleting}
            onClick={() => setConfirmingDelete(false)}
            className="rounded-lg border border-slate-700 bg-slate-800 px-3 py-1.5 text-xs font-medium text-slate-300 hover:bg-slate-700 disabled:opacity-50"
          >
            Cancel
          </button>
        </div>
      ) : (
        <button
          type="button"
          onClick={() => setConfirmingDelete(true)}
          className="inline-flex items-center gap-1.5 rounded-lg border border-rose-500/30 bg-rose-950/30 px-3 py-1.5 text-xs font-medium text-rose-300 hover:bg-rose-950/60"
        >
          <Trash2 className="h-3.5 w-3.5" />
          Delete Match
        </button>
      )}
      {deleteError && <p className="text-xs text-rose-400">{deleteError}</p>}
    </div>
  );

  if (!match) {
    return (
      <div className="flex items-center justify-between gap-2 rounded-2xl border border-slate-800 bg-slate-900/60 p-8 text-slate-400">
        <div className="flex items-center gap-2">
          <Loader2 className="h-5 w-5 animate-spin text-sky-400" />
          Loading match analytics...
        </div>
        {renderDeleteControl()}
      </div>
    );
  }

  const presetLabel = isValidCalibrationPreset(match.calibration_preset)
    ? CALIBRATION_PRESETS[match.calibration_preset].shortLabel
    : "Full Doubles";

  if (match.status === "queued" || match.status === "processing") {
    const progressPct =
      typeof match.progress_pct === "number" && Number.isFinite(match.progress_pct)
        ? Math.max(0, Math.min(100, Math.round(match.progress_pct)))
        : 0;
    const isIndeterminate = match.status === "queued" || progressPct <= 0;
    const stageText =
      match.progress_stage?.trim() ||
      (match.status === "queued"
        ? "Waiting in queue for Vision AI worker..."
        : "Analyzing shuttle speed, footwork & shot quality...");

    return (
      <div className="rounded-2xl border border-slate-800 bg-slate-900/60 p-8">
        <div className="mb-6 flex items-center justify-between gap-3">
          <div className="text-left">
            <h2 className="text-base font-semibold text-white">{match.title}</h2>
            <p className="text-xs text-slate-400">
              {match.match_format.toUpperCase()} · {presetLabel} · Claimed: {match.target_player_label}
            </p>
          </div>
          {renderDeleteControl()}
        </div>

        <div className="space-y-4 rounded-xl border border-sky-500/25 bg-slate-950/70 p-5">
          <div className="flex items-center justify-between gap-3">
            <div role="status" aria-live="polite" className="min-w-0">
              <p className="text-sm font-semibold text-white">
                {match.status === "queued"
                  ? "Waiting for Vision AI Worker"
                  : "Analyzing Video with FeatherIQ"}
              </p>
              <p className="mt-0.5 truncate text-xs text-sky-300">{stageText}</p>
            </div>
            <span className="shrink-0 rounded-full border border-sky-500/30 bg-sky-500/10 px-2.5 py-1 font-mono text-xs font-semibold text-sky-300">
              {isIndeterminate ? "Queued" : `${progressPct}%`}
            </span>
          </div>

          <ProgressBar
            value={progressPct}
            indeterminate={isIndeterminate}
            label={`Analysis progress for ${match.title}`}
            heightClassName="h-3"
          />

          <div className="grid grid-cols-2 gap-2 pt-1 sm:grid-cols-5">
            {ANALYSIS_MILESTONES.map((step, idx) => {
              const nextMin = ANALYSIS_MILESTONES[idx + 1]?.minPct ?? 101;
              const isDone = match.status === "processing" && progressPct >= nextMin;
              const isActive =
                (match.status === "queued" && idx === 0) ||
                (match.status === "processing" &&
                  progressPct >= step.minPct &&
                  progressPct < nextMin);
              return (
                <div
                  key={step.label}
                  className={`flex items-center gap-1.5 rounded-lg border px-2.5 py-1.5 text-[11px] font-medium transition ${
                    isDone
                      ? "border-emerald-500/30 bg-emerald-500/10 text-emerald-300"
                      : isActive
                        ? "border-sky-500/40 bg-sky-500/15 text-sky-200"
                        : "border-slate-800 bg-slate-900/50 text-slate-500"
                  }`}
                >
                  {isDone ? (
                    <Check className="h-3 w-3 shrink-0 text-emerald-400" />
                  ) : (
                    <span
                      className={`h-1.5 w-1.5 shrink-0 rounded-full ${
                        isActive ? "bg-sky-400" : "bg-slate-600"
                      }`}
                    />
                  )}
                  <span className="truncate">{step.label}</span>
                </div>
              );
            })}
          </div>

          <p className="text-xs text-slate-400">
            Make sure your local <code className="text-slate-300">worker.py</code> or Colab notebook is running. Updates automatically every 2s.
          </p>
        </div>
      </div>
    );
  }

  if (match.status === "failed") {
    const errInfo = formatMatchErrorMessage(match.error_message);
    return (
      <div className="rounded-2xl border border-rose-500/40 bg-rose-950/20 p-6 text-rose-200">
        <div className="flex flex-wrap items-start justify-between gap-3">
          <div>
            <h3 className="font-semibold">{errInfo.title} — {match.title}</h3>
            <p className="mt-1 text-sm text-rose-300">{errInfo.message}</p>
            {errInfo.isTechnical && match.error_message && (
              <details className="mt-2 text-xs text-rose-300/70">
                <summary className="cursor-pointer select-none hover:text-rose-200">
                  Technical details
                </summary>
                <p className="mt-1 break-words font-mono text-[11px]">{match.error_message}</p>
              </details>
            )}
          </div>
          {renderDeleteControl()}
        </div>
      </div>
    );
  }

  const stats = match.summary_stats || {};
  const feedback = match.coaching_feedback || {};
  const detectionPct =
    typeof stats.shuttle_detection_rate === "number"
      ? `${Math.round(stats.shuttle_detection_rate * 100)}%`
      : null;

  const shotTypesOrder = ["Serve", "Clear", "Lift", "Drop", "Drive", "Smash", "Net"];
  const shotTypeCounts: Record<string, number> = {
    Serve: 0,
    Clear: 0,
    Lift: 0,
    Drop: 0,
    Drive: 0,
    Smash: 0,
    Net: 0,
  };
  if (stats.shot_type_counts) {
    for (const [k, v] of Object.entries(stats.shot_type_counts)) {
      shotTypeCounts[k] = (shotTypeCounts[k] || 0) + (Number(v) || 0);
    }
  } else {
    for (const s of shots) {
      shotTypeCounts[s.shot_type] = (shotTypeCounts[s.shot_type] || 0) + 1;
    }
  }
  const topShotEntry = Object.entries(shotTypeCounts)
    .filter(([, count]) => count > 0)
    .sort((a, b) => b[1] - a[1])[0];

  return (
    <div className="space-y-6">
      <div className="flex flex-wrap items-start justify-between gap-3">
        <div>
          <h2 className="text-xl font-bold text-white">{match.title}</h2>
          <p className="text-xs text-slate-400">
            {match.match_format.toUpperCase()} · {presetLabel} · Claimed Player:{" "}
            {match.target_player_label} · {match.fps || 30} FPS (
            {match.speed_confidence || "estimated"} speed confidence)
            {(stats.engine || stats.shuttle_tracker) ? ` · Engine: ${stats.engine || stats.shuttle_tracker}` : ""}
            {detectionPct ? ` (${detectionPct} shuttle tracked)` : ""}
          </p>
        </div>
        {renderDeleteControl()}
      </div>

      {videoUrl && (
        <div className="overflow-hidden rounded-2xl border border-slate-800 bg-black">
          <video src={videoUrl} controls className="max-h-[480px] w-full" />
        </div>
      )}

      <div className="grid gap-4 sm:grid-cols-2 lg:grid-cols-4">
        <div className="rounded-xl border border-slate-800 bg-slate-900/70 p-4">
          <div className="flex items-center gap-2 text-xs text-slate-400">
            <Gauge className="h-4 w-4 text-sky-400" /> Peak Est. Speed
          </div>
          <div className="mt-2 text-2xl font-bold text-white">
            {(() => {
              const maxSpeedVal =
                stats.max_speed_kmh == null ? null : Number(stats.max_speed_kmh);
              return maxSpeedVal === null ||
                !Number.isFinite(maxSpeedVal) ||
                maxSpeedVal <= 0
                ? "-- km/h"
                : `~${Math.round(maxSpeedVal)} km/h`;
            })()}
          </div>
          <p className="mt-0.5 text-[11px] text-slate-400">
            {stats.speed_method === "tracked_drag_ode"
              ? "Tracked drag ODE est."
              : stats.speed_method === "drag_launch_est"
                ? "Drag-solved launch est."
                : stats.speed_method === "avg_horizontal_est"
                  ? "Avg horizontal est."
                  : match.speed_confidence === "high"
                    ? "High-FPS peak"
                    : "Off-racket estimate"}
          </p>
        </div>
        <div className="rounded-xl border border-slate-800 bg-slate-900/70 p-4">
          <div className="flex items-center gap-2 text-xs text-slate-400">
            <Award className="h-4 w-4 text-emerald-400" /> Avg Shot Quality
          </div>
          <div className="mt-2 text-2xl font-bold text-white">
            {stats.avg_quality_score ?? "--"} / 10
          </div>
        </div>
        <div className="rounded-xl border border-slate-800 bg-slate-900/70 p-4">
          <div className="flex items-center gap-2 text-xs text-slate-400">
            <Activity className="h-4 w-4 text-amber-400" /> Total Shots
          </div>
          <div className="mt-2 text-2xl font-bold text-white">{stats.total_shots ?? shots.length}</div>
        </div>
        <div className="rounded-xl border border-slate-800 bg-slate-900/70 p-4">
          <div className="flex items-center gap-2 text-xs text-slate-400">
            <Flame className="h-4 w-4 text-fuchsia-400" /> Top Shot Type (All Players)
          </div>
          <div className="mt-2 text-2xl font-bold text-white">
            {topShotEntry ? `${topShotEntry[0]} (${topShotEntry[1]})` : "--"}
          </div>
        </div>
      </div>

      {/* All-Court Shot Types Breakdown */}
      <div className="rounded-xl border border-slate-800 bg-slate-900/60 px-4 py-3">
        <div className="mb-2 flex flex-wrap items-center justify-between gap-2">
          <span className="text-xs font-semibold uppercase tracking-wider text-slate-400">
            Shot Types Used (All Players on Court)
          </span>
          {stats.players_tracked && stats.players_tracked.length > 0 && (
            <span className="text-xs text-slate-400">
              Tracked: {stats.players_tracked.join(", ")}
            </span>
          )}
        </div>
        <div className="flex flex-wrap gap-2">
          {shotTypesOrder.map((stype) => {
            const count = shotTypeCounts[stype] || 0;
            return (
              <span
                key={stype}
                className={`inline-flex items-center gap-1.5 rounded-lg border px-2.5 py-1 text-xs font-medium ${
                  count > 0
                    ? "border-sky-500/40 bg-sky-500/10 text-sky-200"
                    : "border-slate-800 bg-slate-950/50 text-slate-500"
                }`}
              >
                <span>{stype}</span>
                <span className="font-bold">{count}</span>
              </span>
            );
          })}
        </div>
      </div>

      {/* Gemini Coaching AI Panel */}
      <div className="rounded-2xl border border-sky-500/30 bg-slate-900/80 p-6 space-y-4">
        <div className="flex flex-wrap items-center justify-between gap-2">
          <div className="flex items-center gap-2 text-sky-400 font-semibold">
            <Target className="h-5 w-5" />
            Gemini AI Skill Assessment — Personalized for {match.target_player_label}
          </div>
          <span className="text-xs text-slate-400">
            All metrics &amp; video overlays above cover every player on court
          </span>
        </div>
        {feedback.summary && <p className="text-sm text-slate-200">{feedback.summary}</p>}
        <div className="grid gap-4 md:grid-cols-3">
          <div>
            <h4 className="text-xs font-semibold uppercase tracking-wider text-emerald-400">
              Strengths
            </h4>
            <ul className="mt-2 space-y-1 text-sm text-slate-300 list-disc pl-4">
              {(feedback.strengths || []).map((item, i) => (
                <li key={i}>{item}</li>
              ))}
            </ul>
          </div>
          <div>
            <h4 className="text-xs font-semibold uppercase tracking-wider text-rose-400">
              What You&apos;re Lacking
            </h4>
            <ul className="mt-2 space-y-1 text-sm text-slate-300 list-disc pl-4">
              {(feedback.lacking || []).map((item, i) => (
                <li key={i}>{item}</li>
              ))}
            </ul>
          </div>
          <div>
            <h4 className="text-xs font-semibold uppercase tracking-wider text-amber-400">
              Recommended Drills
            </h4>
            <ul className="mt-2 space-y-1 text-sm text-slate-300 list-disc pl-4">
              {(feedback.drills || []).map((item, i) => (
                <li key={i}>{item}</li>
              ))}
            </ul>
          </div>
        </div>
      </div>

      {/* Shot-by-Shot Table */}
      <div className="overflow-x-auto rounded-2xl border border-slate-800 bg-slate-900/60">
        <table className="w-full text-left text-sm">
          <thead className="border-b border-slate-800 text-xs uppercase text-slate-400">
            <tr>
              <th className="px-4 py-3">#</th>
              <th className="px-4 py-3">Player</th>
              <th className="px-4 py-3">Shot</th>
              <th className="px-4 py-3">Speed</th>
              <th className="px-4 py-3">Quality</th>
              <th className="px-4 py-3">Time</th>
            </tr>
          </thead>
          <tbody className="divide-y divide-slate-800/70 text-slate-200">
            {shots.map((s) => (
              <tr key={s.id}>
                <td className="px-4 py-2.5">{s.shot_number}</td>
                <td className="px-4 py-2.5 font-medium">{s.player_label}</td>
                <td className="px-4 py-2.5">
                  {s.shot_type}
                  {s.is_unforced_error ? (
                    <span className="ml-2 rounded bg-rose-500/20 px-1.5 py-0.5 text-[10px] font-medium text-rose-300">
                      OUT/NET
                    </span>
                  ) : null}
                </td>
                <td className="px-4 py-2.5">
                  {(() => {
                    const speedVal = s.speed_kmh == null ? null : Number(s.speed_kmh);
                    return speedVal === null || !Number.isFinite(speedVal) || speedVal <= 0
                      ? "-- km/h"
                      : `${Math.round(speedVal)} km/h`;
                  })()}
                </td>
                <td className="px-4 py-2.5">{s.quality_score} / 10</td>
                <td className="px-4 py-2.5 text-slate-400">{s.timestamp_sec}s</td>
              </tr>
            ))}
          </tbody>
        </table>
      </div>
    </div>
  );
}
