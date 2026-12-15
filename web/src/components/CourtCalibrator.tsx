"use client";

import React, { useEffect, useRef, useState } from "react";
import { RotateCcw, Undo2 } from "lucide-react";
import {
  CALIBRATION_PRESET_LIST,
  CALIBRATION_PRESETS,
  CalibrationPresetId,
  COURT_LENGTH_M,
  COURT_WIDTH_M,
  COURT_WIREFRAME_SEGMENTS,
  buildCourtAirspacePreviewPolygon,
  computeHomography,
  projectPoint,
} from "@/lib/courtPresets";

interface CourtCalibratorProps {
  videoFile: File;
  matchFormat: "singles" | "doubles";
  calibrationPreset: CalibrationPresetId;
  onCalibrationPresetChange: (preset: CalibrationPresetId) => void;
  corners: [number, number][];
  onCornersChange: (corners: [number, number][]) => void;
  targetPlayer: string;
  onTargetPlayerChange: (label: string) => void;
  initialSeekSec?: number;
}

const SINGLES_PLAYER_OPTIONS = [
  { id: "P1", label: "P1 (Near)" },
  { id: "P2", label: "P2 (Far)" },
];

const DOUBLES_PLAYER_OPTIONS = [
  { id: "P1", label: "P1 (Near-Left)" },
  { id: "P2", label: "P2 (Near-Right)" },
  { id: "P3", label: "P3 (Far-Left)" },
  { id: "P4", label: "P4 (Far-Right)" },
];

function MiniCourtDiagram({
  presetId,
  nextCornerIndex,
}: {
  presetId: CalibrationPresetId;
  nextCornerIndex: number;
}) {
  const preset = CALIBRATION_PRESETS[presetId];
  const pad = 1.2;
  const vbW = COURT_WIDTH_M + pad * 2;
  const vbH = COURT_LENGTH_M + pad * 2;

  return (
    <svg
      viewBox={`${-pad} ${-pad} ${vbW} ${vbH}`}
      className="h-36 w-20 shrink-0 rounded-lg border border-slate-800 bg-slate-950/90"
      aria-label="Court corner calibration target diagram"
    >
      <rect
        x={0}
        y={0}
        width={COURT_WIDTH_M}
        height={COURT_LENGTH_M}
        fill="rgba(15, 65, 110, 0.35)"
        stroke="#475569"
        strokeWidth={0.18}
      />
      {COURT_WIREFRAME_SEGMENTS.map((seg, i) => (
        <line
          key={i}
          x1={seg.x1}
          y1={seg.y1}
          x2={seg.x2}
          y2={seg.y2}
          stroke={seg.isNet ? "#f59e0b" : "#64748b"}
          strokeWidth={seg.isNet ? 0.25 : 0.14}
          strokeDasharray={seg.isNet ? "0.4 0.3" : undefined}
        />
      ))}
      {preset.dstMeters.map(([mx, my], idx) => {
        const isPlaced = idx < nextCornerIndex;
        const isNext = idx === nextCornerIndex;
        return (
          <g key={idx}>
            <circle
              cx={mx}
              cy={my}
              r={isNext ? 0.68 : 0.52}
              fill={isPlaced ? "#22c55e" : isNext ? "#38bdf8" : "#1e293b"}
              stroke="#ffffff"
              strokeWidth={0.15}
            />
            <text
              x={mx}
              y={my + 0.24}
              textAnchor="middle"
              fontSize={0.7}
              fontWeight="bold"
              fill="#ffffff"
            >
              {idx + 1}
            </text>
          </g>
        );
      })}
    </svg>
  );
}

export default function CourtCalibrator({
  videoFile,
  matchFormat,
  calibrationPreset,
  onCalibrationPresetChange,
  corners,
  onCornersChange,
  targetPlayer,
  onTargetPlayerChange,
  initialSeekSec,
}: CourtCalibratorProps) {
  const canvasRef = useRef<HTMLCanvasElement | null>(null);
  const videoRef = useRef<HTMLVideoElement | null>(null);
  const draggingIndexRef = useRef<number | null>(null);
  const initialSeekRef = useRef<number>(initialSeekSec ?? 0.2);
  initialSeekRef.current = initialSeekSec ?? 0.2;

  const [frameImage, setFrameImage] = useState<HTMLImageElement | null>(null);
  const [durationSec, setDurationSec] = useState<number>(0);
  const [seekSec, setSeekSec] = useState<number>(0.2);

  const preset = CALIBRATION_PRESETS[calibrationPreset];

  useEffect(() => {
    const url = URL.createObjectURL(videoFile);
    const video = document.createElement("video");
    videoRef.current = video;
    video.src = url;
    video.preload = "metadata";
    video.muted = true;
    video.playsInline = true;

    const captureCurrentFrame = () => {
      const offscreen = document.createElement("canvas");
      offscreen.width = video.videoWidth || 1280;
      offscreen.height = video.videoHeight || 720;
      const ctx = offscreen.getContext("2d");
      if (ctx) {
        ctx.drawImage(video, 0, 0, offscreen.width, offscreen.height);
        const img = new Image();
        img.onload = () => setFrameImage(img);
        img.src = offscreen.toDataURL("image/jpeg", 0.9);
      }
    };

    const handleLoadedMetadata = () => {
      const dur = Number.isFinite(video.duration) ? video.duration : 0;
      setDurationSec(dur);
      const initial = Math.min(Math.max(0, initialSeekRef.current), dur);
      setSeekSec(initial);
      video.currentTime = initial;
    };

    video.addEventListener("loadedmetadata", handleLoadedMetadata);
    video.addEventListener("seeked", captureCurrentFrame);

    return () => {
      video.removeEventListener("loadedmetadata", handleLoadedMetadata);
      video.removeEventListener("seeked", captureCurrentFrame);
      videoRef.current = null;
      URL.revokeObjectURL(url);
    };
  }, [videoFile]);

  const handleSeekChange = (nextTime: number) => {
    setSeekSec(nextTime);
    if (videoRef.current) {
      videoRef.current.currentTime = nextTime;
    }
  };

  useEffect(() => {
    const canvas = canvasRef.current;
    if (!canvas || !frameImage) return;
    const ctx = canvas.getContext("2d");
    if (!ctx) return;

    canvas.width = frameImage.width;
    canvas.height = frameImage.height;
    ctx.drawImage(frameImage, 0, 0);

    // Draw projected full BWF court wireframe & shaded court-focus airspace when all 4 corners are placed
    if (corners.length === 4) {
      const H = computeHomography(preset.dstMeters, corners);
      if (H) {
        const airspacePoly = buildCourtAirspacePreviewPolygon(H);
        if (airspacePoly && airspacePoly.length >= 3) {
          ctx.save();
          ctx.beginPath();
          ctx.rect(0, 0, canvas.width, canvas.height);
          airspacePoly.forEach(([nx, ny], idx) => {
            const px = nx * canvas.width;
            const py = ny * canvas.height;
            if (idx === 0) ctx.moveTo(px, py);
            else ctx.lineTo(px, py);
          });
          ctx.closePath();
          ctx.fillStyle = "rgba(2, 6, 23, 0.50)";
          ctx.fill("evenodd");

          ctx.beginPath();
          airspacePoly.forEach(([nx, ny], idx) => {
            const px = nx * canvas.width;
            const py = ny * canvas.height;
            if (idx === 0) ctx.moveTo(px, py);
            else ctx.lineTo(px, py);
          });
          ctx.closePath();
          ctx.strokeStyle = "rgba(56, 189, 248, 0.65)";
          ctx.lineWidth = Math.max(1.5, canvas.width / 640);
          ctx.setLineDash([6, 6]);
          ctx.stroke();
          ctx.restore();
        }

        ctx.save();
        for (const seg of COURT_WIREFRAME_SEGMENTS) {
          const p1 = projectPoint(H, seg.x1, seg.y1);
          const p2 = projectPoint(H, seg.x2, seg.y2);
          if (!p1 || !p2) continue;
          ctx.beginPath();
          ctx.moveTo(p1[0] * canvas.width, p1[1] * canvas.height);
          ctx.lineTo(p2[0] * canvas.width, p2[1] * canvas.height);
          ctx.strokeStyle = seg.isNet
            ? "rgba(245, 158, 11, 0.9)"
            : "rgba(56, 189, 248, 0.72)";
          ctx.lineWidth = Math.max(2, canvas.width / 480);
          if (seg.isNet) {
            ctx.setLineDash([8, 6]);
          } else {
            ctx.setLineDash([]);
          }
          ctx.stroke();
        }
        ctx.restore();
      }
    }

    // Draw selected calibration polygon & draggable handles
    if (corners.length > 0) {
      ctx.strokeStyle = "#38bdf8";
      ctx.lineWidth = Math.max(2.5, canvas.width / 380);
      ctx.beginPath();
      corners.forEach(([nx, ny], idx) => {
        const x = nx * canvas.width;
        const y = ny * canvas.height;
        if (idx === 0) ctx.moveTo(x, y);
        else ctx.lineTo(x, y);
      });
      if (corners.length === 4) {
        ctx.closePath();
        ctx.fillStyle = "rgba(56, 189, 248, 0.12)";
        ctx.fill();
      }
      ctx.stroke();

      const radius = Math.max(9, canvas.width / 100);
      corners.forEach(([nx, ny], idx) => {
        const x = nx * canvas.width;
        const y = ny * canvas.height;
        ctx.fillStyle = "#0ea5e9";
        ctx.beginPath();
        ctx.arc(x, y, radius, 0, Math.PI * 2);
        ctx.fill();
        ctx.strokeStyle = "#ffffff";
        ctx.lineWidth = Math.max(2, canvas.width / 500);
        ctx.stroke();

        ctx.fillStyle = "#ffffff";
        ctx.font = `bold ${Math.max(16, Math.round(canvas.width / 48))}px sans-serif`;
        ctx.fillText(`${idx + 1}`, x + radius + 4, y - radius + 4);
      });
    }
  }, [frameImage, corners, preset]);

  const getNormalizedCoords = (e: React.PointerEvent<HTMLCanvasElement>): [number, number] | null => {
    const canvas = canvasRef.current;
    if (!canvas) return null;
    const rect = canvas.getBoundingClientRect();
    if (rect.width === 0 || rect.height === 0) return null;
    const nx = Math.min(1, Math.max(0, (e.clientX - rect.left) / rect.width));
    const ny = Math.min(1, Math.max(0, (e.clientY - rect.top) / rect.height));
    return [Number(nx.toFixed(4)), Number(ny.toFixed(4))];
  };

  const handlePointerDown = (e: React.PointerEvent<HTMLCanvasElement>) => {
    const coords = getNormalizedCoords(e);
    const canvas = canvasRef.current;
    if (!coords || !canvas) return;

    // Check if grabbing an existing corner handle (within ~2.5% of frame width)
    const hitIdx = corners.findIndex(
      ([cx, cy]) => Math.hypot(cx - coords[0], cy - coords[1]) < 0.028
    );
    if (hitIdx !== -1) {
      draggingIndexRef.current = hitIdx;
      canvas.setPointerCapture(e.pointerId);
      return;
    }

    if (corners.length < 4) {
      onCornersChange([...corners, coords]);
    }
  };

  const handlePointerMove = (e: React.PointerEvent<HTMLCanvasElement>) => {
    const dragIdx = draggingIndexRef.current;
    if (dragIdx === null) return;
    const coords = getNormalizedCoords(e);
    if (!coords) return;
    const updated = corners.map((pt, i) => (i === dragIdx ? coords : pt));
    onCornersChange(updated);
  };

  const handlePointerUp = (e: React.PointerEvent<HTMLCanvasElement>) => {
    if (draggingIndexRef.current !== null && canvasRef.current?.hasPointerCapture(e.pointerId)) {
      canvasRef.current.releasePointerCapture(e.pointerId);
    }
    draggingIndexRef.current = null;
  };

  const playerOptions =
    matchFormat === "singles" ? SINGLES_PLAYER_OPTIONS : DOUBLES_PLAYER_OPTIONS;

  return (
    <div className="space-y-4">
      <div className="rounded-xl border border-slate-800 bg-slate-950/60 p-4">
        <div className="flex flex-col gap-4 sm:flex-row sm:items-center sm:justify-between">
          <div className="flex-1 space-y-2">
            <label className="block text-xs font-medium uppercase tracking-wider text-slate-400">
              Court Calibration Preset
            </label>
            <select
              value={calibrationPreset}
              onChange={(e) => {
                onCalibrationPresetChange(e.target.value as CalibrationPresetId);
                onCornersChange([]);
              }}
              className="w-full rounded-lg border border-slate-700 bg-slate-900 px-3 py-2 text-sm text-white focus:border-sky-500 focus:outline-none"
            >
              {CALIBRATION_PRESET_LIST.map((item) => (
                <option key={item.id} value={item.id}>
                  {item.label}
                </option>
              ))}
            </select>
            <p className="text-xs text-slate-400">{preset.description}</p>
          </div>
          <MiniCourtDiagram presetId={calibrationPreset} nextCornerIndex={corners.length} />
        </div>
      </div>

      <div className="flex flex-wrap items-center justify-between gap-2">
        <p className="text-sm text-slate-300">
          {corners.length < 4
            ? `Click point ${corners.length + 1}/4: ${preset.cornerLabels[corners.length]}`
            : "All 4 points placed — drag any handle to fine-tune the cyan court wireframe."}
        </p>
        <div className="flex items-center gap-2">
          <button
            type="button"
            disabled={corners.length === 0}
            onClick={() => onCornersChange(corners.slice(0, -1))}
            className="inline-flex items-center gap-1.5 rounded-lg border border-slate-700 bg-slate-800 px-3 py-1.5 text-xs font-medium text-slate-200 hover:bg-slate-700 disabled:opacity-40"
          >
            <Undo2 className="h-3.5 w-3.5" />
            Undo Point
          </button>
          <button
            type="button"
            onClick={() => onCornersChange([])}
            className="inline-flex items-center gap-1.5 rounded-lg border border-slate-700 bg-slate-800 px-3 py-1.5 text-xs font-medium text-slate-200 hover:bg-slate-700"
          >
            <RotateCcw className="h-3.5 w-3.5" />
            Reset
          </button>
        </div>
      </div>

      <div className="overflow-hidden rounded-xl border border-slate-800 bg-slate-950">
        {frameImage ? (
          <canvas
            ref={canvasRef}
            onPointerDown={handlePointerDown}
            onPointerMove={handlePointerMove}
            onPointerUp={handlePointerUp}
            className="h-auto w-full touch-none cursor-crosshair"
          />
        ) : (
          <div className="flex h-56 items-center justify-center text-sm text-slate-400">
            Extracting frame for court calibration...
          </div>
        )}
      </div>

      {durationSec > 0.5 && (
        <div className="flex items-center gap-3 rounded-lg border border-slate-800 bg-slate-950/50 px-3 py-2">
          <span className="text-xs font-medium text-slate-400">Calibration Frame</span>
          <input
            type="range"
            min={0}
            max={durationSec}
            step={0.1}
            value={seekSec}
            onChange={(e) => handleSeekChange(Number(e.target.value))}
            className="h-1.5 flex-1 cursor-pointer accent-sky-500"
          />
          <span className="w-12 text-right font-mono text-xs text-slate-300">
            {seekSec.toFixed(1)}s
          </span>
          {typeof initialSeekSec === "number" &&
            initialSeekSec > 0.5 &&
            Math.abs(seekSec - initialSeekSec) > 0.5 && (
              <button
                type="button"
                onClick={() => handleSeekChange(Math.min(initialSeekSec, durationSec))}
                className="shrink-0 rounded-md border border-sky-500/40 bg-sky-500/15 px-2.5 py-1 text-[11px] font-medium text-sky-300 hover:bg-sky-500/25"
              >
                Jump to Rally 1
              </button>
            )}
        </div>
      )}

      <div className="space-y-2">
        <label className="block text-sm font-medium text-slate-200">
          Which player are you?{" "}
          <span className="text-xs font-normal text-slate-400">
            (used only to personalize Gemini AI coaching)
          </span>
        </label>
        <div className="flex flex-wrap gap-2">
          {playerOptions.map((p) => (
            <button
              key={p.id}
              type="button"
              onClick={() => onTargetPlayerChange(p.id)}
              className={`rounded-lg px-4 py-2 text-sm font-semibold transition ${
                targetPlayer === p.id
                  ? "bg-sky-500 text-slate-950"
                  : "border border-slate-700 bg-slate-900 text-slate-300 hover:bg-slate-800"
              }`}
            >
              {p.label}
            </button>
          ))}
        </div>
      </div>
    </div>
  );
}
