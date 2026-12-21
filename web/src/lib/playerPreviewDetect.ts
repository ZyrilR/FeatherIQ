import {
  COURT_LENGTH_M,
  COURT_WIDTH_M,
  NET_Y_M,
  projectPoint,
  projectPointInFront,
} from "@/lib/courtPresets";

export type PlayerSlotLabel = "P1" | "P2" | "P3" | "P4";

export const PLAYER_BADGE_COLORS: Record<PlayerSlotLabel, string> = {
  P1: "#50f078", // Neon mint-green
  P2: "#37cdf8", // Electric cyan-blue
  P3: "#ff9b46", // Warm coral-orange
  P4: "#dc73eb", // Violet-magenta
};

export interface DetectedPlayerAnchor {
  label: PlayerSlotLabel;
  headNorm: [number, number];
  footNorm: [number, number];
  courtM: [number, number];
  boxNorm: [number, number, number, number];
  torsoLab: [number, number, number] | null;
  detected: boolean;
}

export interface SerializedPlayerAnchorEntry {
  footNorm: [number, number];
  headNorm?: [number, number];
  boxNorm?: [number, number, number, number];
  courtM: [number, number];
  torsoLab: [number, number, number] | null;
  detected?: boolean;
}

export interface SerializedPlayerAnchors {
  seekSec: number;
  players: Record<string, SerializedPlayerAnchorEntry>;
}

export interface PlayerPreviewDetectionResult {
  anchors: DetectedPlayerAnchor[];
  detectedCount: number;
  usedModel: boolean;
  warning?: string;
}

const MEDIAPIPE_WASM_BASE =
  "https://cdn.jsdelivr.net/npm/@mediapipe/tasks-vision@1.4.0/wasm";
const OBJECT_DETECTOR_MODEL_URL =
  "https://storage.googleapis.com/mediapipe-models/object_detector/efficientdet_lite0/float16/1/efficientdet_lite0.tflite";

interface ObjectDetectorLike {
  detect: (image: HTMLCanvasElement) => {
    detections: Array<{
      boundingBox?: {
        originX: number;
        originY: number;
        width: number;
        height: number;
      };
      categories?: Array<{ score?: number; categoryName?: string }>;
    }>;
  };
}

const BENIGN_TFLITE_INFO_RE = /^INFO:\s+.*(?:TensorFlow Lite|XNNPACK|delegate)/i;

function isBenignTfliteInfoLog(args: unknown[]): boolean {
  return typeof args[0] === "string" && BENIGN_TFLITE_INFO_RE.test(args[0]);
}

function withFilteredTfliteConsoleError<T>(fn: () => T): T {
  const originalError = console.error;
  const filteredError: typeof console.error = (...args: unknown[]) => {
    if (isBenignTfliteInfoLog(args)) {
      return;
    }
    originalError.apply(console, args);
  };
  console.error = filteredError;
  try {
    return fn();
  } finally {
    if (console.error === filteredError) {
      console.error = originalError;
    }
  }
}

async function withFilteredTfliteConsoleErrorAsync<T>(
  fn: () => Promise<T>
): Promise<T> {
  const originalError = console.error;
  const filteredError: typeof console.error = (...args: unknown[]) => {
    if (isBenignTfliteInfoLog(args)) {
      return;
    }
    originalError.apply(console, args);
  };
  console.error = filteredError;
  try {
    return await fn();
  } finally {
    if (console.error === filteredError) {
      console.error = originalError;
    }
  }
}

let detectorPromise: Promise<ObjectDetectorLike> | null = null;

async function getPersonObjectDetector(): Promise<ObjectDetectorLike> {
  if (!detectorPromise) {
    detectorPromise = (async () => {
      const vision = await import("@mediapipe/tasks-vision");
      const fileset = await vision.FilesetResolver.forVisionTasks(MEDIAPIPE_WASM_BASE);
      // Emscripten binds `var err = console.error.bind(console)` during initialization,
      // so wrap createFromOptions so TFLite's benign `INFO:` logs never trigger Next.js's
      // dev error overlay while restoring the global console.error right after init.
      const detector = await withFilteredTfliteConsoleErrorAsync(async () =>
        vision.ObjectDetector.createFromOptions(fileset, {
          baseOptions: {
            modelAssetPath: OBJECT_DETECTOR_MODEL_URL,
          },
          runningMode: "IMAGE",
          scoreThreshold: 0.14,
          maxResults: 16,
          categoryAllowlist: ["person"],
        })
      );
      return detector as unknown as ObjectDetectorLike;
    })().catch((err) => {
      detectorPromise = null;
      throw err;
    });
  }
  return detectorPromise;
}

function clamp01(v: number): number {
  return Math.max(0, Math.min(1, v));
}

function calibratePinholeNormalized(
  H_courtToImg: readonly number[],
  frameW: number,
  frameH: number
): { fPx: number; zFarM: number } {
  const depthPairs: [number, number][] = [
    [0.0, 6.7],
    [0.0, 4.72],
    [4.72, 8.68],
    [0.0, 8.68],
  ];
  const fEsts: number[] = [];
  const zEsts: number[] = [];

  for (const [ya, yb] of depthPairs) {
    const al = projectPointInFront(H_courtToImg, 0, ya);
    const ar = projectPointInFront(H_courtToImg, COURT_WIDTH_M, ya);
    const bl = projectPointInFront(H_courtToImg, 0, yb);
    const br = projectPointInFront(H_courtToImg, COURT_WIDTH_M, yb);
    if (!al || !ar || !bl || !br) continue;

    const wa = Math.hypot((ar[0] - al[0]) * frameW, (ar[1] - al[1]) * frameH);
    const wb = Math.hypot((br[0] - bl[0]) * frameW, (br[1] - bl[1]) * frameH);
    if (wa <= 32 || wb <= wa * 1.04) continue;

    const invDiff = 1 / wa - 1 / wb;
    if (invDiff <= 1e-8) continue;

    const fEst = Math.max(
      0.45 * frameW,
      Math.min(2.2 * frameW, (yb - ya) / (COURT_WIDTH_M * invDiff))
    );
    const zA = (fEst * COURT_WIDTH_M) / wa;
    const zFarEst = Math.max(13.8, Math.min(30.0, zA + ya));
    fEsts.push(fEst);
    zEsts.push(zFarEst);
  }

  if (fEsts.length > 0) {
    const sortedF = [...fEsts].sort((a, b) => a - b);
    const sortedZ = [...zEsts].sort((a, b) => a - b);
    const mid = Math.floor(sortedF.length / 2);
    return { fPx: sortedF[mid], zFarM: sortedZ[mid] };
  }
  return { fPx: 0.85 * frameW, zFarM: 18.0 };
}

function pinholePpmAtY(fPx: number, zFarM: number, yM: number): number {
  const yClamped = Math.max(0, Math.min(COURT_LENGTH_M, yM));
  const zM = Math.max(3.4, zFarM - yClamped);
  return Math.max(12, fPx / zM);
}

function srgbToLab(r8: number, g8: number, b8: number): [number, number, number] {
  const toLin = (c: number) => {
    const s = c / 255;
    return s <= 0.04045 ? s / 12.92 : Math.pow((s + 0.055) / 1.055, 2.4);
  };
  const r = toLin(r8);
  const g = toLin(g8);
  const b = toLin(b8);

  const x = (0.4124564 * r + 0.3575761 * g + 0.1804375 * b) / 0.95047;
  const y = 0.2126729 * r + 0.7151522 * g + 0.072175 * b;
  const z = (0.0193339 * r + 0.119192 * g + 0.9503041 * b) / 1.08883;

  const f = (t: number) => (t > 0.008856 ? Math.cbrt(t) : 7.787 * t + 16 / 116);
  const fx = f(x);
  const fy = f(y);
  const fz = f(z);

  return [116 * fy - 16, 500 * (fx - fy), 200 * (fy - fz)];
}

function isGreenCourtPixel(r8: number, g8: number, b8: number): boolean {
  const r = r8 / 255;
  const g = g8 / 255;
  const b = b8 / 255;
  const max = Math.max(r, g, b);
  const min = Math.min(r, g, b);
  const d = max - min;
  if (max < 0.1 || d < 1e-4) return false;
  const sat = d / max;
  if (sat < 0.12) return false;
  let hue = 0;
  if (max === r) hue = 60 * (((g - b) / d) % 6);
  else if (max === g) hue = 60 * ((b - r) / d + 2);
  else hue = 60 * ((r - g) / d + 4);
  if (hue < 0) hue += 360;
  return hue >= 72 && hue <= 184;
}

export function sampleTorsoLab(
  ctx: CanvasRenderingContext2D,
  imgW: number,
  imgH: number,
  boxNorm: [number, number, number, number]
): [number, number, number] | null {
  const [nx1, ny1, nx2, ny2] = boxNorm;
  const bw = Math.max(1, (nx2 - nx1) * imgW);
  const bh = Math.max(1, (ny2 - ny1) * imgH);
  const rx0 = Math.max(0, Math.min(imgW - 1, Math.round(nx1 * imgW + 0.26 * bw)));
  const ry0 = Math.max(0, Math.min(imgH - 1, Math.round(ny1 * imgH + 0.20 * bh)));
  const rx1 = Math.max(rx0, Math.min(imgW, Math.round(nx2 * imgW - 0.26 * bw)));
  const ry1 = Math.max(ry0, Math.min(imgH, Math.round(ny1 * imgH + 0.48 * bh)));
  const rw = rx1 - rx0;
  const rh = ry1 - ry0;
  if (rw < 4 || rh < 4) return null;

  const data = ctx.getImageData(rx0, ry0, rw, rh).data;
  const allLs: number[] = [];
  const allAs: number[] = [];
  const allBs: number[] = [];
  const keptLs: number[] = [];
  const keptAs: number[] = [];
  const keptBs: number[] = [];

  for (let idx = 0; idx < data.length; idx += 4) {
    const r = data[idx];
    const g = data[idx + 1];
    const b = data[idx + 2];
    const [lVal, aVal, bVal] = srgbToLab(r, g, b);
    allLs.push(lVal);
    allAs.push(aVal);
    allBs.push(bVal);
    if (!isGreenCourtPixel(r, g, b)) {
      keptLs.push(lVal);
      keptAs.push(aVal);
      keptBs.push(bVal);
    }
  }

  const useKept = keptLs.length >= Math.max(6, Math.floor(allLs.length * 0.25));
  const ls = (useKept ? keptLs : allLs).sort((a, b) => a - b);
  const as = (useKept ? keptAs : allAs).sort((a, b) => a - b);
  const bs = (useKept ? keptBs : allBs).sort((a, b) => a - b);
  if (ls.length === 0) return null;
  const mid = Math.floor(ls.length / 2);
  return [
    Number(ls[mid].toFixed(2)),
    Number(as[mid].toFixed(2)),
    Number(bs[mid].toFixed(2)),
  ];
}

interface RawPersonDet {
  boxNorm: [number, number, number, number];
  footNorm: [number, number];
  headNorm: [number, number];
  courtM: [number, number];
  conf: number;
  bhPx: number;
  torsoLab: [number, number, number] | null;
}

function isOccludedByNear(
  fbox: [number, number, number, number],
  nearBoxes: [number, number, number, number][]
): boolean {
  const [fx1, fy1, fx2, fy2] = fbox;
  const fArea = Math.max(1e-7, (fx2 - fx1) * (fy2 - fy1));
  for (const [nbx1, nby1, nbx2, nby2] of nearBoxes) {
    const padX = 0.04 * (nbx2 - nbx1);
    const padY = 0.04 * (nby2 - nby1);
    const px1 = nbx1 - padX;
    const py1 = nby1 - padY;
    const px2 = nbx2 + padX;
    const py2 = nby2 + padY;

    const ix1 = Math.max(fx1, px1);
    const iy1 = Math.max(fy1, py1);
    const ix2 = Math.min(fx2, px2);
    const iy2 = Math.min(fy2, py2);
    if (ix2 <= ix1 || iy2 <= iy1) continue;

    const inter = (ix2 - ix1) * (iy2 - iy1);
    const nArea = Math.max(1e-7, (px2 - px1) * (py2 - py1));
    const iou = inter / Math.max(1e-7, fArea + nArea - inter);
    const contain = inter / fArea;
    if (iou >= 0.15 || contain >= 0.28) return true;
  }
  return false;
}

function areDetectionsDistinct(a: RawPersonDet, b: RawPersonDet): boolean {
  const minSep = 0.35 * Math.min(a.boxNorm[3] - a.boxNorm[1], b.boxNorm[3] - b.boxNorm[1]);
  const sep = Math.hypot(a.footNorm[0] - b.footNorm[0], a.footNorm[1] - b.footNorm[1]);
  if (sep < minSep) return false;
  const [ax1, ay1, ax2, ay2] = a.boxNorm;
  const [bx1, by1, bx2, by2] = b.boxNorm;
  const ix1 = Math.max(ax1, bx1);
  const iy1 = Math.max(ay1, by1);
  const ix2 = Math.min(ax2, bx2);
  const iy2 = Math.min(ay2, by2);
  if (ix2 > ix1 && iy2 > iy1) {
    const inter = (ix2 - ix1) * (iy2 - iy1);
    const aArea = Math.max(1e-7, (ax2 - ax1) * (ay2 - ay1));
    const bArea = Math.max(1e-7, (bx2 - bx1) * (by2 - by1));
    if (inter / Math.max(1e-7, aArea + bArea - inter) >= 0.65) {
      return false;
    }
  }
  return true;
}

function buildFallbackSlot(
  label: PlayerSlotLabel,
  matchFormat: "singles" | "doubles",
  H_courtToImg: readonly number[],
  fPx: number,
  zFarM: number,
  frameH: number
): DetectedPlayerAnchor {
  const defaults: Record<PlayerSlotLabel, [number, number]> = {
    P1: matchFormat === "singles" ? [3.05, 10.4] : [1.6, 10.4],
    P2: matchFormat === "singles" ? [3.05, 3.0] : [4.5, 10.4],
    P3: [1.6, 3.0],
    P4: [4.5, 3.0],
  };
  const [mx, my] = defaults[label];
  const imgPt = projectPointInFront(H_courtToImg, mx, my);
  const footX = clamp01(imgPt ? imgPt[0] : mx / COURT_WIDTH_M);
  const footY = clamp01(imgPt ? imgPt[1] : my / COURT_LENGTH_M);
  const expBhNorm = (1.65 * pinholePpmAtY(fPx, zFarM, my)) / Math.max(1, frameH);
  const headY = clamp01(footY - expBhNorm);
  return {
    label,
    headNorm: [Number(footX.toFixed(4)), Number(headY.toFixed(4))],
    footNorm: [Number(footX.toFixed(4)), Number(footY.toFixed(4))],
    courtM: [mx, my],
    boxNorm: [
      clamp01(footX - 0.04),
      headY,
      clamp01(footX + 0.04),
      footY,
    ],
    torsoLab: null,
    detected: false,
  };
}

export function serializePlayerAnchors(
  seekSec: number,
  anchors: DetectedPlayerAnchor[]
): SerializedPlayerAnchors {
  const players: Record<string, SerializedPlayerAnchorEntry> = {};
  for (const a of anchors) {
    players[a.label] = {
      footNorm: a.footNorm,
      headNorm: a.headNorm,
      boxNorm: a.boxNorm,
      courtM: a.courtM,
      torsoLab: a.torsoLab,
      detected: a.detected,
    };
  }
  return {
    seekSec: Number(seekSec.toFixed(3)),
    players,
  };
}

export async function detectPlayersOnCalibrationFrame(params: {
  frameImage: HTMLImageElement;
  matchFormat: "singles" | "doubles";
  H_courtToImg: readonly number[];
  H_imgToCourt: readonly number[];
}): Promise<PlayerPreviewDetectionResult> {
  const { frameImage, matchFormat, H_courtToImg, H_imgToCourt } = params;
  const slots: PlayerSlotLabel[] =
    matchFormat === "singles" ? ["P1", "P2"] : ["P1", "P2", "P3", "P4"];

  const srcW = frameImage.naturalWidth || frameImage.width || 1280;
  const srcH = frameImage.naturalHeight || frameImage.height || 720;

  // Downscale to <= 960px on longest edge for fast canvas + MediaPipe inference
  const scale = Math.min(1, 960 / Math.max(srcW, srcH));
  const w = Math.max(64, Math.round(srcW * scale));
  const h = Math.max(64, Math.round(srcH * scale));

  const fullCanvas = document.createElement("canvas");
  fullCanvas.width = w;
  fullCanvas.height = h;
  const fullCtx = fullCanvas.getContext("2d", { willReadFrequently: true });
  if (!fullCtx) {
    return {
      anchors: [],
      detectedCount: 0,
      usedModel: false,
      warning: "Canvas 2D context unavailable.",
    };
  }
  fullCtx.drawImage(frameImage, 0, 0, w, h);

  const { fPx, zFarM } = calibratePinholeNormalized(H_courtToImg, w, h);
  const hAtFar = 1.65 * pinholePpmAtY(fPx, zFarM, 0.0);
  const hAtNet = 1.65 * pinholePpmAtY(fPx, zFarM, NET_Y_M);

  const farL = projectPointInFront(H_courtToImg, 0, 0) ?? [0.35, 0.55];
  const farR = projectPointInFront(H_courtToImg, COURT_WIDTH_M, 0) ?? [0.65, 0.55];
  const netL = projectPointInFront(H_courtToImg, 0, NET_Y_M) ?? [0.25, 0.68];
  const netR = projectPointInFront(H_courtToImg, COURT_WIDTH_M, NET_Y_M) ?? [0.75, 0.68];
  const farFloorNy = 0.5 * (farL[1] + farR[1]);
  const netFloorNy = 0.5 * (netL[1] + netR[1]);

  let detector: ObjectDetectorLike;
  try {
    detector = await getPersonObjectDetector();
  } catch {
    return {
      anchors: slots.map((lbl) =>
        buildFallbackSlot(lbl, matchFormat, H_courtToImg, fPx, zFarM, h)
      ),
      detectedCount: 0,
      usedModel: false,
      warning:
        "Auto-player detector unavailable offline. You can drag the P1–P4 badges onto the players or select your slot below.",
    };
  }

  const nearDets: RawPersonDet[] = [];
  const nearFgBoxes: [number, number, number, number][] = [];
  const farDets: RawPersonDet[] = [];

  try {
    // 1) Near-court foreground detections (crop tightly around court band so portrait ceiling doesn't dilute detector)
    const nearY0 = Math.max(0, Math.floor(farFloorNy * h - Math.max(2.6 * hAtNet, 0.22 * h)));
    const nearCanvas = document.createElement("canvas");
    nearCanvas.width = w;
    nearCanvas.height = Math.max(64, h - nearY0);
    const nearCtx = nearCanvas.getContext("2d");
    nearCtx?.drawImage(fullCanvas, 0, nearY0, w, h - nearY0, 0, 0, w, nearCanvas.height);

    const nearResult = withFilteredTfliteConsoleError(() => detector.detect(nearCanvas));
    const minNearBh = Math.max(26, 0.66 * hAtNet);
    const minJumpBh = Math.max(36, 0.88 * hAtNet);
    const nearTopMargin = Math.max(0.015, (0.16 * hAtNet) / h);

    for (const det of nearResult.detections) {
      const bb = det.boundingBox;
      if (!bb) continue;
      const score = det.categories?.[0]?.score ?? 0.4;
      const nx1 = clamp01(bb.originX / w);
      const ny1 = clamp01((bb.originY + nearY0) / h);
      const nx2 = clamp01((bb.originX + bb.width) / w);
      const ny2 = clamp01((bb.originY + bb.height + nearY0) / h);
      const bhPx = (ny2 - ny1) * h;
      if (bhPx < minNearBh) continue;

      const footX = 0.5 * (nx1 + nx2);
      const footY = ny2;
      if (footY >= netFloorNy - (0.52 * bhPx) / h) {
        nearFgBoxes.push([nx1, ny1, nx2, ny2]);
      }

      const mappedRaw = projectPoint(H_imgToCourt, footX, footY);
      const isGroundedNear =
        footY >= netFloorNy - nearTopMargin &&
        mappedRaw !== null &&
        mappedRaw[1] >= NET_Y_M - 0.35;
      const isJumpingNear = bhPx >= minJumpBh && footY >= netFloorNy - (0.48 * bhPx) / h;
      if (!isGroundedNear && !isJumpingNear) continue;

      const effFootY = footY < netFloorNy ? Math.min(1, footY + (0.25 * bhPx) / h) : footY;
      const mapped = projectPoint(H_imgToCourt, footX, effFootY);
      if (!mapped) continue;
      const cyM = Math.max(NET_Y_M + 0.25, Math.min(COURT_LENGTH_M - 0.05, mapped[1]));
      const slL = projectPointInFront(H_courtToImg, 0, cyM);
      const slR = projectPointInFront(H_courtToImg, COURT_WIDTH_M, cyM);
      const cxM =
        slL && slR && (slR[0] - slL[0]) * w > 40
          ? (COURT_WIDTH_M * (footX - slL[0])) / (slR[0] - slL[0])
          : mapped[0];
      if (cxM < -1.2 || cxM > COURT_WIDTH_M + 1.2) continue;

      nearDets.push({
        boxNorm: [nx1, ny1, nx2, ny2],
        footNorm: [Number(footX.toFixed(4)), Number(effFootY.toFixed(4))],
        headNorm: [Number(footX.toFixed(4)), Number(ny1.toFixed(4))],
        courtM: [
          Number(Math.max(0.05, Math.min(COURT_WIDTH_M - 0.05, cxM)).toFixed(2)),
          Number(cyM.toFixed(2)),
        ],
        conf: score,
        bhPx,
        torsoLab: sampleTorsoLab(fullCtx, w, h, [nx1, ny1, nx2, ny2]),
      });
    }

    // 2) Far-court zoomed detection (opponents behind the net)
    const midW = Math.max(0.08, netR[0] - netL[0]);
    const fx0 = Math.max(0, Math.floor((Math.min(farL[0], netL[0]) - 0.05 * midW) * w));
    const fx1 = Math.min(w, Math.ceil((Math.max(farR[0], netR[0]) + 0.05 * midW) * w));
    const fy0 = Math.max(0, Math.floor(farFloorNy * h - Math.max(1.65 * hAtNet, 0.1 * h)));
    const fy1 = Math.min(h, Math.ceil(netFloorNy * h + Math.max(0.28 * hAtNet, 0.02 * h)));

    const cropW = fx1 - fx0;
    const cropH = fy1 - fy0;
    if (cropW >= 48 && cropH >= 48) {
      const zoom = cropW < 640 ? 2 : 1;
      const farCanvas = document.createElement("canvas");
      farCanvas.width = cropW * zoom;
      farCanvas.height = cropH * zoom;
      const farCtx = farCanvas.getContext("2d");
      farCtx?.drawImage(fullCanvas, fx0, fy0, cropW, cropH, 0, 0, farCanvas.width, farCanvas.height);

      const farResult = withFilteredTfliteConsoleError(() => detector.detect(farCanvas));
      const farTopTol = Math.max(10 / h, (0.22 * hAtFar) / h);
      const farBotTol = Math.max(14 / h, (0.25 * hAtNet) / h);

      for (const det of farResult.detections) {
        const bb = det.boundingBox;
        if (!bb) continue;
        const score = det.categories?.[0]?.score ?? 0.35;
        const nx1 = clamp01((bb.originX / zoom + fx0) / w);
        const ny1 = clamp01((bb.originY / zoom + fy0) / h);
        const nx2 = clamp01(((bb.originX + bb.width) / zoom + fx0) / w);
        const ny2 = clamp01(((bb.originY + bb.height) / zoom + fy0) / h);
        const bhPx = (ny2 - ny1) * h;

        const footX = 0.5 * (nx1 + nx2);
        const footY = ny2;
        if (footY < farFloorNy - farTopTol || footY > netFloorNy + farBotTol) continue;

        const mapped = projectPoint(H_imgToCourt, footX, footY);
        if (!mapped) continue;
        const [mx, my] = mapped;
        if (mx < -0.45 || mx > COURT_WIDTH_M + 0.45 || my < -0.45 || my > NET_Y_M + 0.35) {
          continue;
        }

        const cyClamped = Math.max(0, Math.min(NET_Y_M, my));
        const expBh = 1.65 * pinholePpmAtY(fPx, zFarM, cyClamped);
        const minBh = Math.max(16, 0.40 * expBh);
        const maxBh = Math.max(minBh + 20, 1.55 * expBh);
        if (bhPx < minBh || bhPx > maxBh) continue;
        if (isOccludedByNear([nx1, ny1, nx2, ny2], nearFgBoxes)) continue;

        const cyM = Math.max(0.2, Math.min(NET_Y_M - 0.2, my));
        const slL = projectPointInFront(H_courtToImg, 0, cyM);
        const slR = projectPointInFront(H_courtToImg, COURT_WIDTH_M, cyM);
        const rawCx =
          slL && slR && (slR[0] - slL[0]) * w > 35
            ? (COURT_WIDTH_M * (footX - slL[0])) / (slR[0] - slL[0])
            : mx;
        const cxM = Math.max(0.15, Math.min(COURT_WIDTH_M - 0.15, rawCx));

        farDets.push({
          boxNorm: [nx1, ny1, nx2, ny2],
          footNorm: [Number(footX.toFixed(4)), Number(footY.toFixed(4))],
          headNorm: [Number(footX.toFixed(4)), Number(ny1.toFixed(4))],
          courtM: [Number(cxM.toFixed(2)), Number(cyM.toFixed(2))],
          conf: score,
          bhPx,
          torsoLab: sampleTorsoLab(fullCtx, w, h, [nx1, ny1, nx2, ny2]),
        });
      }
    }
  } catch {
    return {
      anchors: slots.map((lbl) =>
        buildFallbackSlot(lbl, matchFormat, H_courtToImg, fPx, zFarM, h)
      ),
      detectedCount: 0,
      usedModel: false,
      warning:
        "Auto-player detection failed on this frame. You can drag the P1–P4 badges onto the players or select your slot below.",
    };
  }

  const pickDistinct = (cands: RawPersonDet[], count: number): RawPersonDet[] => {
    const sorted = [...cands].sort((a, b) => {
      const aIn = a.courtM[0] >= 0 && a.courtM[0] <= COURT_WIDTH_M ? 0 : 1;
      const bIn = b.courtM[0] >= 0 && b.courtM[0] <= COURT_WIDTH_M ? 0 : 1;
      if (aIn !== bIn) return aIn - bIn;
      return b.conf - a.conf;
    });
    const picked: RawPersonDet[] = [];
    for (const cand of sorted) {
      if (picked.every((p) => areDetectionsDistinct(p, cand))) {
        picked.push(cand);
        if (picked.length === count) break;
      }
    }
    return picked.sort((a, b) => a.footNorm[0] - b.footNorm[0]);
  };

  const anchors: DetectedPlayerAnchor[] = [];
  if (matchFormat === "singles") {
    const nearPicked = pickDistinct(nearDets, 1);
    const farPicked = pickDistinct(farDets, 1);
    const assign = (lbl: PlayerSlotLabel, det?: RawPersonDet) =>
      det
        ? {
            label: lbl,
            headNorm: det.headNorm,
            footNorm: det.footNorm,
            courtM: det.courtM,
            boxNorm: det.boxNorm,
            torsoLab: det.torsoLab,
            detected: true,
          }
        : buildFallbackSlot(lbl, matchFormat, H_courtToImg, fPx, zFarM, h);
    anchors.push(assign("P1", nearPicked[0]), assign("P2", farPicked[0]));
  } else {
    const nearPicked = pickDistinct(nearDets, 2);
    const farPicked = pickDistinct(farDets, 2);
    const assignPair = (
      pairLabels: [PlayerSlotLabel, PlayerSlotLabel],
      picked: RawPersonDet[]
    ) => {
      if (picked.length >= 2) {
        return pairLabels.map((lbl, idx) => ({
          label: lbl,
          headNorm: picked[idx].headNorm,
          footNorm: picked[idx].footNorm,
          courtM: picked[idx].courtM,
          boxNorm: picked[idx].boxNorm,
          torsoLab: picked[idx].torsoLab,
          detected: true,
        }));
      }
      if (picked.length === 1) {
        const d = picked[0];
        const useRight = d.courtM[0] > COURT_WIDTH_M * 0.5;
        const detLbl = useRight ? pairLabels[1] : pairLabels[0];
        const fbLbl = useRight ? pairLabels[0] : pairLabels[1];
        const out = [
          {
            label: detLbl,
            headNorm: d.headNorm,
            footNorm: d.footNorm,
            courtM: d.courtM,
            boxNorm: d.boxNorm,
            torsoLab: d.torsoLab,
            detected: true,
          },
          buildFallbackSlot(fbLbl, matchFormat, H_courtToImg, fPx, zFarM, h),
        ];
        return out.sort((a, b) => a.label.localeCompare(b.label));
      }
      return pairLabels.map((lbl) =>
        buildFallbackSlot(lbl, matchFormat, H_courtToImg, fPx, zFarM, h)
      );
    };
    anchors.push(
      ...assignPair(["P1", "P2"], nearPicked),
      ...assignPair(["P3", "P4"], farPicked)
    );
  }

  const detectedCount = anchors.filter((a) => a.detected).length;
  return {
    anchors,
    detectedCount,
    usedModel: true,
  };
}
