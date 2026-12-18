"use client";

import React, { useEffect, useMemo, useRef, useState } from "react";
import {
  AlertTriangle,
  CheckCircle2,
  Crosshair,
  RotateCcw,
  Sparkles,
  Undo2,
  X,
} from "lucide-react";
import {
  CALIBRATION_PRESET_LIST,
  CALIBRATION_PRESETS,
  COURT_INTERSECTIONS,
  COURT_INTERSECTION_MAP,
  CalibrationPresetId,
  COURT_LENGTH_M,
  COURT_WIDTH_M,
  COURT_WIREFRAME_SEGMENTS,
  buildCourtAirspacePreviewPolygon,
  getCourtPointsSpread,
  projectPoint,
  projectPointInFront,
  validateHomography,
} from "@/lib/courtPresets";
import { autoDetectCourtCorners, snapCornersToLines } from "@/lib/courtAutoDetect";
import {
  DetectedPlayerAnchor,
  PLAYER_BADGE_COLORS,
  PlayerSlotLabel,
  SerializedPlayerAnchors,
  detectPlayersOnCalibrationFrame,
  serializePlayerAnchors,
} from "@/lib/playerPreviewDetect";

interface CourtCalibratorProps {
  videoFile: File;
  matchFormat: "singles" | "doubles";
  calibrationPreset: CalibrationPresetId;
  onCalibrationPresetChange: (preset: CalibrationPresetId) => void;
  corners: [number, number][];
  onCornersChange: (corners: [number, number][]) => void;
  customIntersectionIds?: string[];
  onCustomIntersectionIdsChange?: (ids: string[]) => void;
  targetPlayer: string;
  onTargetPlayerChange: (label: string) => void;
  onPlayerAnchorsChange?: (anchors: SerializedPlayerAnchors | null) => void;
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
  customIntersectionIds,
  onToggleCustomIntersection,
}: {
  presetId: CalibrationPresetId;
  nextCornerIndex: number;
  customIntersectionIds: string[];
  onToggleCustomIntersection?: (id: string) => void;
}) {
  const preset = CALIBRATION_PRESETS[presetId];
  const pad = 1.2;
  const vbW = COURT_WIDTH_M + pad * 2;
  const vbH = COURT_LENGTH_M + pad * 2;
  const isCustom = presetId === "custom";

  return (
    <div className="flex shrink-0 items-center gap-3">
      <svg
        viewBox={`${-pad} ${-pad} ${vbW} ${vbH}`}
        className={
          isCustom
            ? "h-64 w-36 shrink-0 rounded-lg border border-sky-500/40 bg-slate-950/90"
            : "h-36 w-20 shrink-0 rounded-lg border border-slate-800 bg-slate-950/90"
        }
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
        {isCustom
          ? COURT_INTERSECTIONS.map((pt) => {
              const selIdx = customIntersectionIds.indexOf(pt.id);
              const isSelected = selIdx !== -1;
              const isPlaced = isSelected && selIdx < nextCornerIndex;
              const isNext = isSelected && selIdx === nextCornerIndex;
              return (
                <g
                  key={pt.id}
                  onClick={() => onToggleCustomIntersection?.(pt.id)}
                  className="cursor-pointer"
                >
                  <title>{pt.label}</title>
                  <circle cx={pt.x_m} cy={pt.y_m} r={0.75} fill="transparent" />
                  <circle
                    cx={pt.x_m}
                    cy={pt.y_m}
                    r={isNext ? 0.62 : isSelected ? 0.54 : 0.3}
                    fill={
                      isPlaced
                        ? "#22c55e"
                        : isNext
                          ? "#38bdf8"
                          : isSelected
                            ? "#0284c7"
                            : "#334155"
                    }
                    stroke={isSelected ? "#ffffff" : "#94a3b8"}
                    strokeWidth={isSelected ? 0.16 : 0.1}
                  />
                  {isSelected && (
                    <text
                      x={pt.x_m}
                      y={pt.y_m + 0.22}
                      textAnchor="middle"
                      fontSize={0.65}
                      fontWeight="bold"
                      fill="#ffffff"
                      pointerEvents="none"
                    >
                      {selIdx + 1}
                    </text>
                  )}
                </g>
              );
            })
          : preset.dstMeters.map(([mx, my], idx) => {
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

      {isCustom && (
        <div className="w-48 space-y-1.5 text-[11px]">
          <div className="flex items-center justify-between font-semibold uppercase tracking-wider text-slate-400">
            <span>Picked ({customIntersectionIds.length} · min 4)</span>
            <span className="text-[10px] font-normal text-sky-300/80">5+ LOO check</span>
          </div>
          <div className="max-h-52 space-y-1 overflow-y-auto pr-0.5">
            {Array.from(
              { length: Math.max(4, Math.min(COURT_INTERSECTIONS.length, customIntersectionIds.length + 1)) },
              (_, slotIdx) => {
                const id = customIntersectionIds[slotIdx];
                const info = id ? COURT_INTERSECTION_MAP[id] : null;
                const isPlaced = slotIdx < nextCornerIndex;
                const isNext = Boolean(info) && slotIdx === nextCornerIndex;
                return (
                  <div
                    key={slotIdx}
                    className={`flex items-center justify-between gap-1.5 rounded-md border px-2 py-1 ${
                      isPlaced
                        ? "border-emerald-500/40 bg-emerald-500/10 text-emerald-200"
                        : isNext
                          ? "border-sky-500/50 bg-sky-500/15 text-sky-200"
                          : "border-slate-800 bg-slate-900/60 text-slate-400"
                    }`}
                  >
                    <div className="flex min-w-0 items-center gap-1.5">
                      <span className="font-bold">{slotIdx + 1}.</span>
                      <span className="truncate">
                        {info ? info.shortLabel : "Click dot on court"}
                      </span>
                    </div>
                    {info && onToggleCustomIntersection && (
                      <button
                        type="button"
                        onClick={() => onToggleCustomIntersection(info.id)}
                        title={`Remove ${info.shortLabel}`}
                        className="shrink-0 text-slate-400 hover:text-rose-300"
                      >
                        <X className="h-3 w-3" />
                      </button>
                    )}
                  </div>
                );
              }
            )}
          </div>
        </div>
      )}
    </div>
  );
}

export default function CourtCalibrator({
  videoFile,
  matchFormat,
  calibrationPreset,
  onCalibrationPresetChange,
  corners,
  onCornersChange,
  customIntersectionIds = [],
  onCustomIntersectionIdsChange,
  targetPlayer,
  onTargetPlayerChange,
  onPlayerAnchorsChange,
  initialSeekSec,
}: CourtCalibratorProps) {
  const canvasRef = useRef<HTMLCanvasElement | null>(null);
  const videoRef = useRef<HTMLVideoElement | null>(null);
  const draggingIndexRef = useRef<number | null>(null);
  const draggingPlayerRef = useRef<{
    label: PlayerSlotLabel;
    startCoords: [number, number];
    moved: boolean;
  } | null>(null);
  const pillRectsRef = useRef<
    Array<{ label: PlayerSlotLabel; x0: number; y0: number; x1: number; y1: number }>
  >([]);
  const detectSeqRef = useRef<number>(0);
  const onPlayerAnchorsChangeRef = useRef(onPlayerAnchorsChange);
  onPlayerAnchorsChangeRef.current = onPlayerAnchorsChange;
  const initialSeekRef = useRef<number>(initialSeekSec ?? 0.2);
  initialSeekRef.current = initialSeekSec ?? 0.2;

  const [frameImage, setFrameImage] = useState<HTMLImageElement | null>(null);
  const [durationSec, setDurationSec] = useState<number>(0);
  const [seekSec, setSeekSec] = useState<number>(0.2);
  const [detectStatus, setDetectStatus] = useState<{
    tone: "success" | "info" | "warning";
    text: string;
  } | null>(null);
  const [detectedPlayers, setDetectedPlayers] = useState<DetectedPlayerAnchor[]>([]);
  const detectedPlayersRef = useRef<DetectedPlayerAnchor[]>([]);
  detectedPlayersRef.current = detectedPlayers;
  const [detectingPlayers, setDetectingPlayers] = useState<boolean>(false);
  const [playerDetectNote, setPlayerDetectNote] = useState<string | null>(null);
  const [redetectNonce, setRedetectNonce] = useState<number>(0);

  const preset = CALIBRATION_PRESETS[calibrationPreset];
  const isCustomMode = calibrationPreset === "custom";
  const activeDstMeters: [number, number][] = useMemo(
    () =>
      isCustomMode
        ? customIntersectionIds
            .map((id) => COURT_INTERSECTION_MAP[id])
            .filter((pt): pt is NonNullable<typeof pt> => Boolean(pt))
            .map((pt) => [pt.x_m, pt.y_m])
        : preset.dstMeters,
    [isCustomMode, customIntersectionIds, preset.dstMeters]
  );

  const validation = useMemo(() => {
    if (corners.length < 4 || corners.length !== activeDstMeters.length) {
      return null;
    }
    return validateHomography(corners, activeDstMeters);
  }, [corners, activeDstMeters]);

  const customSpread =
    isCustomMode && activeDstMeters.length >= 4
      ? getCourtPointsSpread(activeDstMeters)
      : null;
  const isCustomTightSpread =
    Boolean(customSpread) &&
    ((customSpread?.widthM ?? 0) < 1.5 || (customSpread?.depthM ?? 0) < 1.5);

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
    const ready =
      Boolean(frameImage) &&
      corners.length >= 4 &&
      corners.length === activeDstMeters.length &&
      Boolean(validation?.valid && validation.H_courtToImg && validation.H_imgToCourt);

    if (!ready || !frameImage || !validation?.H_courtToImg || !validation?.H_imgToCourt) {
      detectSeqRef.current += 1;
      setDetectedPlayers([]);
      setDetectingPlayers(false);
      setPlayerDetectNote(null);
      onPlayerAnchorsChangeRef.current?.(null);
      return;
    }

    const seq = ++detectSeqRef.current;
    const hC2I = validation.H_courtToImg;
    const hI2C = validation.H_imgToCourt;
    let cancelled = false;

    const timer = setTimeout(() => {
      if (cancelled || seq !== detectSeqRef.current) return;
      setDetectingPlayers(true);
      void detectPlayersOnCalibrationFrame({
        frameImage,
        matchFormat,
        H_courtToImg: hC2I,
        H_imgToCourt: hI2C,
      })
        .then((res) => {
          if (cancelled || seq !== detectSeqRef.current) return;
          setDetectedPlayers(res.anchors);
          setPlayerDetectNote(
            res.warning ??
              (res.detectedCount > 0
                ? `Detected ${res.detectedCount}/${res.anchors.length} players — click a P1–P4 badge above a head or drag any badge to adjust.`
                : "No players clearly visible on this frame — scrub Calibration Frame or drag P1–P4 badges onto players.")
          );
          onPlayerAnchorsChangeRef.current?.(
            res.detectedCount > 0 ? serializePlayerAnchors(seekSec, res.anchors) : null
          );
        })
        .finally(() => {
          if (!cancelled && seq === detectSeqRef.current) {
            setDetectingPlayers(false);
          }
        });
    }, 220);

    return () => {
      cancelled = true;
      clearTimeout(timer);
    };
  }, [
    frameImage,
    matchFormat,
    corners,
    activeDstMeters.length,
    validation?.valid,
    validation?.H_courtToImg,
    validation?.H_imgToCourt,
    seekSec,
    redetectNonce,
  ]);

  useEffect(() => {
    const canvas = canvasRef.current;
    if (!canvas || !frameImage) return;
    const ctx = canvas.getContext("2d");
    if (!ctx) return;

    canvas.width = frameImage.width;
    canvas.height = frameImage.height;
    ctx.drawImage(frameImage, 0, 0);

    // Draw projected full BWF court wireframe & shaded court-focus airspace when calibration is valid
    if (
      corners.length >= 4 &&
      activeDstMeters.length === corners.length &&
      validation?.valid &&
      validation.H_courtToImg
    ) {
      const H = validation.H_courtToImg;
      const airspacePoly = buildCourtAirspacePreviewPolygon(H, activeDstMeters);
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
        const p1 = projectPointInFront(H, seg.x1, seg.y1);
        const p2 = projectPointInFront(H, seg.x2, seg.y2);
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

    // Draw selected calibration polygon (only for <= 4 corners; for 5+ rely on wireframe + handles) & draggable handles
    if (corners.length > 0) {
      if (corners.length <= 4) {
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
      }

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

    // Draw minimal P1..P4 badges directly on top of player heads when calibration is valid
    const nextPillRects: Array<{
      label: PlayerSlotLabel;
      x0: number;
      y0: number;
      x1: number;
      y1: number;
    }> = [];
    if (validation?.valid && detectedPlayers.length > 0) {
      const refDim = Math.min(canvas.width, canvas.height);
      const fontSize = Math.max(13, Math.round(refDim / 48));
      const padX = Math.max(7, Math.round(fontSize * 0.45));
      const padY = Math.max(4, Math.round(fontSize * 0.28));
      ctx.font = `700 ${fontSize}px system-ui, -apple-system, sans-serif`;
      ctx.textBaseline = "middle";

      const placedBoxes: Array<{ x0: number; y0: number; x1: number; y1: number }> = [];
      for (const p of detectedPlayers) {
        const color = PLAYER_BADGE_COLORS[p.label];
        const isSelected = targetPlayer === p.label;
        const textW = ctx.measureText(p.label).width;
        const pillW = textW + padX * 2;
        const pillH = fontSize + padY * 2;

        const hx = p.headNorm[0] * canvas.width;
        const hy = p.headNorm[1] * canvas.height;
        const bx0 = Math.max(6, Math.min(canvas.width - pillW - 6, hx - pillW / 2));
        let by0 = Math.max(6, Math.min(canvas.height - pillH - 6, hy - pillH - Math.max(6, fontSize * 0.4)));

        for (const prev of placedBoxes) {
          if (
            !(
              bx0 + pillW + 4 < prev.x0 ||
              bx0 > prev.x1 + 4 ||
              by0 + pillH + 2 < prev.y0 ||
              by0 > prev.y1 + 2
            )
          ) {
            by0 = Math.max(6, prev.y0 - pillH - 4);
          }
        }
        const bx1 = bx0 + pillW;
        const by1 = by0 + pillH;
        placedBoxes.push({ x0: bx0, y0: by0, x1: bx1, y1: by1 });

        ctx.save();
        ctx.globalAlpha = p.detected ? 1 : 0.72;
        if (isSelected) {
          ctx.shadowColor = color;
          ctx.shadowBlur = 12;
        }
        ctx.fillStyle = "rgba(15, 23, 42, 0.84)";
        ctx.beginPath();
        ctx.roundRect(bx0, by0, pillW, pillH, Math.max(6, Math.round(pillH * 0.35)));
        ctx.fill();

        ctx.strokeStyle = isSelected ? "#ffffff" : color;
        ctx.lineWidth = isSelected ? Math.max(2.2, refDim / 360) : Math.max(1.4, refDim / 520);
        if (!p.detected) {
          ctx.setLineDash([4, 3]);
        }
        ctx.stroke();
        ctx.setLineDash([]);
        ctx.shadowBlur = 0;

        ctx.fillStyle = color;
        ctx.fillText(p.label, bx0 + padX, by0 + pillH / 2 + 0.5);
        ctx.restore();

        nextPillRects.push({
          label: p.label,
          x0: bx0 / canvas.width,
          y0: by0 / canvas.height,
          x1: bx1 / canvas.width,
          y1: by1 / canvas.height,
        });
      }
    }
    pillRectsRef.current = nextPillRects;
  }, [frameImage, corners, activeDstMeters, validation, detectedPlayers, targetPlayer]);

  const getNormalizedCoords = (e: React.PointerEvent<HTMLCanvasElement>): [number, number] | null => {
    const canvas = canvasRef.current;
    if (!canvas) return null;
    const rect = canvas.getBoundingClientRect();
    if (rect.width === 0 || rect.height === 0) return null;
    const nx = Math.min(1, Math.max(0, (e.clientX - rect.left) / rect.width));
    const ny = Math.min(1, Math.max(0, (e.clientY - rect.top) / rect.height));
    return [Number(nx.toFixed(4)), Number(ny.toFixed(4))];
  };

  const handleToggleCustomIntersection = (id: string) => {
    if (!onCustomIntersectionIdsChange) return;
    setDetectStatus(null);
    const idx = customIntersectionIds.indexOf(id);
    if (idx === -1) {
      if (customIntersectionIds.length < COURT_INTERSECTIONS.length) {
        onCustomIntersectionIdsChange([...customIntersectionIds, id]);
      }
      return;
    }
    const nextIds = customIntersectionIds.filter((_, i) => i !== idx);
    onCustomIntersectionIdsChange(nextIds);
    if (idx < corners.length) {
      onCornersChange(corners.filter((_, i) => i !== idx));
    }
  };

  const handleUndoPoint = () => {
    setDetectStatus(null);
    if (isCustomMode) {
      if (corners.length > 0 && corners.length >= customIntersectionIds.length) {
        onCornersChange(corners.slice(0, -1));
      } else if (customIntersectionIds.length > 0 && onCustomIntersectionIdsChange) {
        const nextIds = customIntersectionIds.slice(0, -1);
        onCustomIntersectionIdsChange(nextIds);
        if (corners.length > nextIds.length) {
          onCornersChange(corners.slice(0, nextIds.length));
        }
      }
      return;
    }
    onCornersChange(corners.slice(0, -1));
  };

  const handleResetCalibration = () => {
    setDetectStatus(null);
    onCornersChange([]);
    if (isCustomMode) {
      onCustomIntersectionIdsChange?.([]);
    }
  };

  const handleAutoDetect = () => {
    if (!frameImage) return;
    const res = autoDetectCourtCorners(frameImage);
    if (!res) {
      setDetectStatus({
        tone: "warning",
        text: "Could not auto-detect clear court lines on this frame. Try scrubbing to an unobstructed frame or place the corners manually.",
      });
      return;
    }
    onCalibrationPresetChange(res.preset);
    onCustomIntersectionIdsChange?.([]);
    onCornersChange(res.corners);
    setDetectStatus({
      tone: "success",
      text: res.message,
    });
  };

  const handleSnapToLines = () => {
    if (!frameImage || corners.length < 4 || corners.length !== activeDstMeters.length) return;
    const res = snapCornersToLines(frameImage, corners, activeDstMeters);
    if (!res) {
      setDetectStatus({
        tone: "warning",
        text: "Could not refine corners on this frame. Existing corners were kept unchanged.",
      });
      return;
    }
    if (res.improved) {
      onCornersChange(res.corners);
      setDetectStatus({
        tone: "success",
        text: `Snapped ${corners.length} points closer to court lines (${Math.round(res.scoreBefore * 100)}% → ${Math.round(res.scoreAfter * 100)}% match).`,
      });
    } else {
      setDetectStatus({
        tone: "info",
        text: `Corners are already well aligned (${Math.round(res.scoreAfter * 100)}% line match).`,
      });
    }
  };

  const handlePointerDown = (e: React.PointerEvent<HTMLCanvasElement>) => {
    const coords = getNormalizedCoords(e);
    const canvas = canvasRef.current;
    if (!coords || !canvas) return;

    // Check if grabbing an existing corner handle (within ~2.8% of frame width)
    const hitIdx = corners.findIndex(
      ([cx, cy]) => Math.hypot(cx - coords[0], cy - coords[1]) < 0.028
    );
    if (hitIdx !== -1) {
      draggingIndexRef.current = hitIdx;
      canvas.setPointerCapture(e.pointerId);
      return;
    }

    // Check if clicking or dragging a P1..P4 head badge
    if (validation?.valid && pillRectsRef.current.length > 0) {
      const hitPill = pillRectsRef.current.find(
        (p) =>
          coords[0] >= p.x0 - 0.015 &&
          coords[0] <= p.x1 + 0.015 &&
          coords[1] >= p.y0 - 0.015 &&
          coords[1] <= p.y1 + 0.015
      );
      if (hitPill) {
        onTargetPlayerChange(hitPill.label);
        draggingPlayerRef.current = {
          label: hitPill.label,
          startCoords: coords,
          moved: false,
        };
        canvas.setPointerCapture(e.pointerId);
        return;
      }
    }

    const maxPlaceable = isCustomMode ? activeDstMeters.length : 4;
    if (corners.length < maxPlaceable) {
      setDetectStatus(null);
      onCornersChange([...corners, coords]);
    }
  };

  const handlePointerMove = (e: React.PointerEvent<HTMLCanvasElement>) => {
    const dragIdx = draggingIndexRef.current;
    if (dragIdx !== null) {
      const coords = getNormalizedCoords(e);
      if (!coords) return;
      const updated = corners.map((pt, i) => (i === dragIdx ? coords : pt));
      onCornersChange(updated);
      return;
    }

    const dragPlayer = draggingPlayerRef.current;
    if (dragPlayer) {
      const coords = getNormalizedCoords(e);
      if (!coords) return;
      if (
        !dragPlayer.moved &&
        Math.hypot(coords[0] - dragPlayer.startCoords[0], coords[1] - dragPlayer.startCoords[1]) < 0.008
      ) {
        return;
      }
      dragPlayer.moved = true;
      setDetectedPlayers((prev) => {
        const next: DetectedPlayerAnchor[] = prev.map((item): DetectedPlayerAnchor => {
          if (item.label !== dragPlayer.label) return item;
          const bhNorm = Math.max(0.04, item.footNorm[1] - item.headNorm[1]);
          const nextFootX = coords[0];
          const nextFootY = Math.min(1, coords[1] + bhNorm);
          const mapped = validation?.H_imgToCourt
            ? projectPoint(validation.H_imgToCourt, nextFootX, nextFootY)
            : null;
          const nextCourtM: [number, number] = mapped
            ? [
                Number(Math.max(0.05, Math.min(COURT_WIDTH_M - 0.05, mapped[0])).toFixed(2)),
                Number(Math.max(0.05, Math.min(COURT_LENGTH_M - 0.05, mapped[1])).toFixed(2)),
              ]
            : item.courtM;
          return {
            ...item,
            headNorm: coords,
            footNorm: [Number(nextFootX.toFixed(4)), Number(nextFootY.toFixed(4))],
            courtM: nextCourtM,
            detected: true,
          };
        });
        detectedPlayersRef.current = next;
        return next;
      });
    }
  };

  const handlePointerUp = (e: React.PointerEvent<HTMLCanvasElement>) => {
    if (
      (draggingIndexRef.current !== null || draggingPlayerRef.current !== null) &&
      canvasRef.current?.hasPointerCapture(e.pointerId)
    ) {
      canvasRef.current.releasePointerCapture(e.pointerId);
    }
    if (draggingPlayerRef.current?.moved && detectedPlayersRef.current.length > 0) {
      onPlayerAnchorsChangeRef.current?.(serializePlayerAnchors(seekSec, detectedPlayersRef.current));
    }
    draggingIndexRef.current = null;
    draggingPlayerRef.current = null;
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
                setDetectStatus(null);
                onCalibrationPresetChange(e.target.value as CalibrationPresetId);
                onCornersChange([]);
                onCustomIntersectionIdsChange?.([]);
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
            {!isCustomMode && (
              <button
                type="button"
                onClick={() => {
                  setDetectStatus(null);
                  onCalibrationPresetChange("custom");
                  onCornersChange([]);
                  onCustomIntersectionIdsChange?.([]);
                }}
                className="text-xs font-medium text-sky-400 hover:text-sky-300"
              >
                Corners cut off? Switch to Custom (4+ Points) →
              </button>
            )}
          </div>
          <MiniCourtDiagram
            presetId={calibrationPreset}
            nextCornerIndex={corners.length}
            customIntersectionIds={customIntersectionIds}
            onToggleCustomIntersection={handleToggleCustomIntersection}
          />
        </div>
      </div>

      <div className="flex flex-wrap items-center justify-between gap-2">
        <p className="text-sm text-slate-300">
          {isCustomMode
            ? corners.length === activeDstMeters.length && activeDstMeters.length < 4
              ? `Step 1: Click intersection ${activeDstMeters.length + 1} (min 4) on the court diagram above.`
              : corners.length < activeDstMeters.length
                ? `Step 2: Click point ${corners.length + 1} of ${activeDstMeters.length} on the video: ${
                    COURT_INTERSECTION_MAP[customIntersectionIds[corners.length]]?.label ??
                    `Point ${corners.length + 1}`
                  }`
                : validation && !validation.valid
                  ? "Calibration failed validation — adjust handles or undo/replace points."
                  : `${corners.length} points placed — drag handles to align cyan lines, or click another dot on the diagram to add more.`
            : corners.length < 4
              ? `Click point ${corners.length + 1}/4: ${preset.cornerLabels[corners.length]}`
              : validation && !validation.valid
                ? "Calibration failed validation — adjust handles or reset points."
                : "All 4 points placed — drag any handle to fine-tune the cyan court wireframe."}
        </p>
        <div className="flex flex-wrap items-center gap-2">
          <button
            type="button"
            disabled={!frameImage}
            onClick={handleAutoDetect}
            className="inline-flex items-center gap-1.5 rounded-lg border border-sky-500/40 bg-sky-500/15 px-3 py-1.5 text-xs font-semibold text-sky-300 hover:bg-sky-500/25 disabled:opacity-40"
          >
            <Sparkles className="h-3.5 w-3.5" />
            Auto-Detect Corners
          </button>
          <button
            type="button"
            disabled={!frameImage || corners.length < 4 || corners.length !== activeDstMeters.length}
            onClick={handleSnapToLines}
            className="inline-flex items-center gap-1.5 rounded-lg border border-emerald-500/40 bg-emerald-500/15 px-3 py-1.5 text-xs font-semibold text-emerald-300 hover:bg-emerald-500/25 disabled:opacity-40"
          >
            <Crosshair className="h-3.5 w-3.5" />
            Snap to Lines
          </button>
          <button
            type="button"
            disabled={corners.length === 0 && (!isCustomMode || customIntersectionIds.length === 0)}
            onClick={handleUndoPoint}
            className="inline-flex items-center gap-1.5 rounded-lg border border-slate-700 bg-slate-800 px-3 py-1.5 text-xs font-medium text-slate-200 hover:bg-slate-700 disabled:opacity-40"
          >
            <Undo2 className="h-3.5 w-3.5" />
            Undo Point
          </button>
          <button
            type="button"
            onClick={handleResetCalibration}
            className="inline-flex items-center gap-1.5 rounded-lg border border-slate-700 bg-slate-800 px-3 py-1.5 text-xs font-medium text-slate-200 hover:bg-slate-700"
          >
            <RotateCcw className="h-3.5 w-3.5" />
            Reset
          </button>
        </div>
      </div>

      {detectStatus && (
        <p
          className={`rounded-lg border px-3 py-2 text-xs ${
            detectStatus.tone === "success"
              ? "border-emerald-500/40 bg-emerald-950/30 text-emerald-200"
              : detectStatus.tone === "warning"
                ? "border-amber-500/40 bg-amber-950/30 text-amber-200"
                : "border-sky-500/40 bg-sky-950/30 text-sky-200"
          }`}
        >
          {detectStatus.text}
        </p>
      )}

      {validation && (
        <div
          className={`flex flex-wrap items-center justify-between gap-2 rounded-lg border px-3 py-2 text-xs ${
            validation.valid
              ? "border-emerald-500/35 bg-emerald-950/25 text-emerald-200"
              : "border-rose-500/40 bg-rose-950/30 text-rose-200"
          }`}
        >
          <div className="flex items-center gap-2">
            {validation.valid ? (
              <CheckCircle2 className="h-4 w-4 shrink-0 text-emerald-400" />
            ) : (
              <AlertTriangle className="h-4 w-4 shrink-0 text-rose-400" />
            )}
            <span>
              {validation.valid
                ? `Homography Valid (${corners.length} pts · det(H) > 0 · cond ${Math.round(validation.condNumber).toLocaleString()})`
                : validation.error || "Invalid homography calibration."}
            </span>
          </div>
          {validation.leaveOneOutErrorM !== null && Number.isFinite(validation.leaveOneOutErrorM) && (
            <span className="rounded-md bg-slate-900/70 px-2 py-0.5 font-mono text-[11px] text-sky-200">
              LOO RMS Error: {validation.leaveOneOutErrorM.toFixed(2)} m
            </span>
          )}
        </div>
      )}

      {validation?.valid && validation.warnings.length > 0 && (
        <div className="space-y-1 rounded-lg border border-amber-500/35 bg-amber-950/25 px-3 py-2 text-xs text-amber-200">
          {validation.warnings.map((w, i) => (
            <p key={i}>{w}</p>
          ))}
        </div>
      )}

      {validation?.valid && isCustomTightSpread && (
        <p className="rounded-lg border border-amber-500/30 bg-amber-950/20 px-3 py-1.5 text-xs text-amber-200/90">
          Tip: Spreading your intersections wider across the court improves speed &amp; wireframe extrapolation accuracy.
        </p>
      )}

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
        <div className="flex flex-wrap items-center justify-between gap-2">
          <label className="block text-sm font-medium text-slate-200">
            Which player are you?{" "}
            <span className="text-xs font-normal text-slate-400">
              (click a P1–P4 badge above a player&apos;s head or select below · used for AI coaching)
            </span>
          </label>
          {validation?.valid && (
            <button
              type="button"
              disabled={detectingPlayers}
              onClick={() => setRedetectNonce((n) => n + 1)}
              className="rounded-md border border-slate-700 bg-slate-900 px-2.5 py-1 text-[11px] font-medium text-slate-300 hover:bg-slate-800 disabled:opacity-50"
            >
              {detectingPlayers ? "Detecting players..." : "Re-detect Players"}
            </button>
          )}
        </div>
        {playerDetectNote && (
          <p className="text-xs text-sky-300/90">{playerDetectNote}</p>
        )}
        <div className="flex flex-wrap gap-2">
          {playerOptions.map((p) => {
            const badgeColor = PLAYER_BADGE_COLORS[p.id as PlayerSlotLabel] ?? "#38bdf8";
            const isSelected = targetPlayer === p.id;
            return (
              <button
                key={p.id}
                type="button"
                onClick={() => onTargetPlayerChange(p.id)}
                className={`inline-flex items-center gap-2 rounded-lg px-4 py-2 text-sm font-semibold transition ${
                  isSelected
                    ? "bg-sky-500 text-slate-950 ring-2 ring-white/80"
                    : "border border-slate-700 bg-slate-900 text-slate-300 hover:bg-slate-800"
                }`}
              >
                <span
                  className="inline-block h-2.5 w-2.5 rounded-full"
                  style={{ backgroundColor: badgeColor }}
                />
                {p.label}
              </button>
            );
          })}
        </div>
      </div>
    </div>
  );
}
