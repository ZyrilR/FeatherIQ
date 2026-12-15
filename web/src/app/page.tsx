"use client";

import React, { useEffect, useState } from "react";
import { Upload, Video, Sparkles, ChevronRight } from "lucide-react";
import CourtCalibrator from "@/components/CourtCalibrator";
import MatchDashboard from "@/components/MatchDashboard";
import { CalibrationPresetId } from "@/lib/courtPresets";

interface MatchSummaryItem {
  id: string;
  title: string;
  match_format: string;
  status: string;
  created_at: string;
}

export default function HomePage() {
  const [matches, setMatches] = useState<MatchSummaryItem[]>([]);
  const [selectedMatchId, setSelectedMatchId] = useState<string | null>(null);

  const [title, setTitle] = useState("");
  const [matchFormat, setMatchFormat] = useState<"singles" | "doubles">("doubles");
  const [calibrationPreset, setCalibrationPreset] = useState<CalibrationPresetId>("full_doubles");
  const [videoFile, setVideoFile] = useState<File | null>(null);
  const [corners, setCorners] = useState<[number, number][]>([]);
  const [targetPlayer, setTargetPlayer] = useState("P1");
  const [submitting, setSubmitting] = useState(false);
  const [error, setError] = useState<string | null>(null);

  const loadMatches = async () => {
    try {
      const res = await fetch("/api/matches");
      if (res.ok) {
        const data = await res.json();
        setMatches(data.matches || []);
      }
    } catch {
      // Ignore initial load error when DB env vars are not configured yet
    }
  };

  useEffect(() => {
    loadMatches();
  }, []);

  const handleAnalyze = async (e: React.FormEvent) => {
    e.preventDefault();
    if (!videoFile || corners.length !== 4) return;
    setSubmitting(true);
    setError(null);

    try {
      const urlRes = await fetch("/api/upload-url", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({
          filename: videoFile.name,
          contentType: videoFile.type || "video/mp4",
          fileSize: videoFile.size,
        }),
      });
      if (!urlRes.ok) {
        const errData = await urlRes.json().catch(() => ({}));
        throw new Error(errData.error || "Failed to get upload URL");
      }
      const { key, uploadUrl } = await urlRes.json();

      const putRes = await fetch(uploadUrl, {
        method: "PUT",
        headers: { "Content-Type": videoFile.type || "video/mp4" },
        body: videoFile,
      });
      if (!putRes.ok) throw new Error("Failed to upload video to Cloudflare R2");

      const matchRes = await fetch("/api/matches", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({
          title: title || videoFile.name.replace(/\.[^.]+$/, ""),
          matchFormat,
          targetPlayerLabel: targetPlayer,
          rawVideoKey: key,
          courtCorners: corners,
          calibrationPreset,
        }),
      });
      if (!matchRes.ok) throw new Error("Failed to queue analysis job");
      const { matchId } = await matchRes.json();

      setSelectedMatchId(matchId);
      setVideoFile(null);
      setCorners([]);
      setCalibrationPreset("full_doubles");
      setTitle("");
      await loadMatches();
    } catch (err) {
      setError(err instanceof Error ? err.message : "Upload failed");
    } finally {
      setSubmitting(false);
    }
  };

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
            />
          ) : (
            <form
              onSubmit={handleAnalyze}
              className="space-y-6 rounded-2xl border border-slate-800 bg-slate-900/60 p-6"
            >
              <div className="flex items-center gap-2 text-lg font-semibold text-white">
                <Sparkles className="h-5 w-5 text-sky-400" />
                Upload a Rear-Court Rally Clip (15–90s)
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
                    onChange={(e) => setMatchFormat(e.target.value as "singles" | "doubles")}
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
                    {videoFile ? videoFile.name : "Select .mp4 / .mov video (30/60/120+ fps)"}
                  </span>
                  <input
                    type="file"
                    accept="video/*"
                    className="hidden"
                    onChange={(e) => {
                      const f = e.target.files?.[0] || null;
                      setVideoFile(f);
                      setCorners([]);
                    }}
                  />
                </label>
              </div>

              {videoFile && (
                <CourtCalibrator
                  videoFile={videoFile}
                  matchFormat={matchFormat}
                  calibrationPreset={calibrationPreset}
                  onCalibrationPresetChange={setCalibrationPreset}
                  corners={corners}
                  onCornersChange={setCorners}
                  targetPlayer={targetPlayer}
                  onTargetPlayerChange={setTargetPlayer}
                />
              )}

              {error && (
                <p className="rounded-lg bg-rose-950/50 px-3 py-2 text-sm text-rose-300">
                  {error}
                </p>
              )}

              <button
                type="submit"
                disabled={!videoFile || corners.length !== 4 || submitting}
                className="w-full rounded-xl bg-sky-500 py-3 text-sm font-semibold text-slate-950 transition hover:bg-sky-400 disabled:cursor-not-allowed disabled:opacity-40"
              >
                {submitting ? "Uploading & Queuing..." : "Analyze Rally with FeatherIQ"}
              </button>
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
                  <div>
                    <div className="text-sm font-medium text-white">{m.title}</div>
                    <div className="text-xs text-slate-400">
                      {m.match_format} · {m.status}
                    </div>
                  </div>
                  <ChevronRight className="h-4 w-4 text-slate-500" />
                </button>
              ))}
            </div>
          )}
        </aside>
      </div>
    </main>
  );
}
