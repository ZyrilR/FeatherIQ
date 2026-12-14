"use client";

import React, { useEffect, useRef, useState } from "react";
import { RotateCcw } from "lucide-react";

const CORNER_LABELS = [
  "Far-Left Corner",
  "Far-Right Corner",
  "Near-Right Corner",
  "Near-Left Corner",
];

interface CourtCalibratorProps {
  videoFile: File;
  matchFormat: "singles" | "doubles";
  corners: [number, number][];
  onCornersChange: (corners: [number, number][]) => void;
  targetPlayer: string;
  onTargetPlayerChange: (label: string) => void;
}

export default function CourtCalibrator({
  videoFile,
  matchFormat,
  corners,
  onCornersChange,
  targetPlayer,
  onTargetPlayerChange,
}: CourtCalibratorProps) {
  const canvasRef = useRef<HTMLCanvasElement | null>(null);
  const [frameImage, setFrameImage] = useState<HTMLImageElement | null>(null);

  useEffect(() => {
    const url = URL.createObjectURL(videoFile);
    const video = document.createElement("video");
    video.src = url;
    video.muted = true;
    video.playsInline = true;

    const handleLoadedData = () => {
      video.currentTime = Math.min(0.2, video.duration || 0);
    };

    const handleSeeked = () => {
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
      URL.revokeObjectURL(url);
    };

    video.addEventListener("loadeddata", handleLoadedData);
    video.addEventListener("seeked", handleSeeked);
    return () => {
      video.removeEventListener("loadeddata", handleLoadedData);
      video.removeEventListener("seeked", handleSeeked);
      URL.revokeObjectURL(url);
    };
  }, [videoFile]);

  useEffect(() => {
    const canvas = canvasRef.current;
    if (!canvas || !frameImage) return;
    const ctx = canvas.getContext("2d");
    if (!ctx) return;

    canvas.width = frameImage.width;
    canvas.height = frameImage.height;
    ctx.drawImage(frameImage, 0, 0);

    if (corners.length > 0) {
      ctx.strokeStyle = "#38bdf8";
      ctx.lineWidth = Math.max(3, canvas.width / 320);
      ctx.beginPath();
      corners.forEach(([nx, ny], idx) => {
        const x = nx * canvas.width;
        const y = ny * canvas.height;
        if (idx === 0) ctx.moveTo(x, y);
        else ctx.lineTo(x, y);
      });
      if (corners.length === 4) {
        ctx.closePath();
        ctx.fillStyle = "rgba(56, 189, 248, 0.14)";
        ctx.fill();
      }
      ctx.stroke();

      corners.forEach(([nx, ny], idx) => {
        const x = nx * canvas.width;
        const y = ny * canvas.height;
        ctx.fillStyle = "#0ea5e9";
        ctx.beginPath();
        ctx.arc(x, y, Math.max(8, canvas.width / 110), 0, Math.PI * 2);
        ctx.fill();
        ctx.fillStyle = "#ffffff";
        ctx.font = `bold ${Math.max(18, Math.round(canvas.width / 45))}px sans-serif`;
        ctx.fillText(`${idx + 1}`, x + 12, y - 8);
      });
    }
  }, [frameImage, corners]);

  const handleCanvasClick = (e: React.MouseEvent<HTMLCanvasElement>) => {
    if (corners.length >= 4 || !canvasRef.current) return;
    const rect = canvasRef.current.getBoundingClientRect();
    const nx = Number(((e.clientX - rect.left) / rect.width).toFixed(4));
    const ny = Number(((e.clientY - rect.top) / rect.height).toFixed(4));
    onCornersChange([...corners, [nx, ny]]);
  };

  const playerOptions = matchFormat === "singles" ? ["P1", "P2"] : ["P1", "P2", "P3", "P4"];

  return (
    <div className="space-y-4">
      <div className="flex flex-wrap items-center justify-between gap-2">
        <p className="text-sm text-slate-300">
          {corners.length < 4
            ? `Click point ${corners.length + 1}/4: ${CORNER_LABELS[corners.length]}`
            : "All 4 court corners calibrated."}
        </p>
        <button
          type="button"
          onClick={() => onCornersChange([])}
          className="inline-flex items-center gap-1.5 rounded-lg border border-slate-700 bg-slate-800 px-3 py-1.5 text-xs font-medium text-slate-200 hover:bg-slate-700"
        >
          <RotateCcw className="h-3.5 w-3.5" />
          Reset Corners
        </button>
      </div>

      <div className="overflow-hidden rounded-xl border border-slate-800 bg-slate-950">
        {frameImage ? (
          <canvas
            ref={canvasRef}
            onClick={handleCanvasClick}
            className="h-auto w-full cursor-crosshair"
          />
        ) : (
          <div className="flex h-56 items-center justify-center text-sm text-slate-400">
            Extracting first frame for court calibration...
          </div>
        )}
      </div>

      <div className="space-y-2">
        <label className="block text-sm font-medium text-slate-200">
          Which player are you?
        </label>
        <div className="flex flex-wrap gap-2">
          {playerOptions.map((p) => (
            <button
              key={p}
              type="button"
              onClick={() => onTargetPlayerChange(p)}
              className={`rounded-lg px-4 py-2 text-sm font-semibold transition ${
                targetPlayer === p
                  ? "bg-sky-500 text-slate-950"
                  : "border border-slate-700 bg-slate-900 text-slate-300 hover:bg-slate-800"
              }`}
            >
              {p}
            </button>
          ))}
        </div>
      </div>
    </div>
  );
}
