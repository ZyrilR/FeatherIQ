export const COURT_WIDTH_M = 6.1;
export const COURT_LENGTH_M = 13.4;
export const SINGLES_INSET_M = 0.46;
export const NET_Y_M = 6.7;
export const FAR_SHORT_SERVICE_Y_M = 4.72;
export const NEAR_SHORT_SERVICE_Y_M = 8.68;
export const FAR_DOUBLES_LONG_SERVICE_Y_M = 0.76;
export const NEAR_DOUBLES_LONG_SERVICE_Y_M = 12.64;

export type CalibrationPresetId =
  | "full_doubles"
  | "full_singles"
  | "cropped_near_doubles"
  | "inner_service_box";

export interface CalibrationPreset {
  id: CalibrationPresetId;
  label: string;
  shortLabel: string;
  description: string;
  cornerLabels: [string, string, string, string];
  dstMeters: [
    [number, number],
    [number, number],
    [number, number],
    [number, number],
  ];
}

export const CALIBRATION_PRESETS: Record<CalibrationPresetId, CalibrationPreset> = {
  full_doubles: {
    id: "full_doubles",
    label: "Full Doubles Court (Outer Corners)",
    shortLabel: "Full Doubles",
    description: "Use when all 4 outer doubles court corners are visible in the frame.",
    cornerLabels: [
      "Far-Left Outer Corner",
      "Far-Right Outer Corner",
      "Near-Right Outer Corner",
      "Near-Left Outer Corner",
    ],
    dstMeters: [
      [0.0, 0.0],
      [COURT_WIDTH_M, 0.0],
      [COURT_WIDTH_M, COURT_LENGTH_M],
      [0.0, COURT_LENGTH_M],
    ],
  },
  full_singles: {
    id: "full_singles",
    label: "Full Singles Court (Singles Sidelines)",
    shortLabel: "Full Singles",
    description: "Use when outer doubles alleys are cropped or hard to see, using singles sidelines.",
    cornerLabels: [
      "Far-Left Singles Corner",
      "Far-Right Singles Corner",
      "Near-Right Singles Corner",
      "Near-Left Singles Corner",
    ],
    dstMeters: [
      [SINGLES_INSET_M, 0.0],
      [COURT_WIDTH_M - SINGLES_INSET_M, 0.0],
      [COURT_WIDTH_M - SINGLES_INSET_M, COURT_LENGTH_M],
      [SINGLES_INSET_M, COURT_LENGTH_M],
    ],
  },
  cropped_near_doubles: {
    id: "cropped_near_doubles",
    label: "Low-Angle / Near Baseline Cut Off (Doubles)",
    shortLabel: "Cropped Near (Doubles)",
    description:
      "Use when the near baseline is cut off at the bottom. Click the far baseline and near short-service line.",
    cornerLabels: [
      "Far-Left Outer Corner",
      "Far-Right Outer Corner",
      "Near Short-Service × Right Doubles Line",
      "Near Short-Service × Left Doubles Line",
    ],
    dstMeters: [
      [0.0, 0.0],
      [COURT_WIDTH_M, 0.0],
      [COURT_WIDTH_M, NEAR_SHORT_SERVICE_Y_M],
      [0.0, NEAR_SHORT_SERVICE_Y_M],
    ],
  },
  inner_service_box: {
    id: "inner_service_box",
    label: "Tight Low-Angle / Inner Lines (Singles)",
    shortLabel: "Inner Service Box",
    description:
      "Use for tight low-angle clips where both near baseline and doubles alleys are cropped.",
    cornerLabels: [
      "Far-Left Singles Corner",
      "Far-Right Singles Corner",
      "Near Short-Service × Right Singles Line",
      "Near Short-Service × Left Singles Line",
    ],
    dstMeters: [
      [SINGLES_INSET_M, 0.0],
      [COURT_WIDTH_M - SINGLES_INSET_M, 0.0],
      [COURT_WIDTH_M - SINGLES_INSET_M, NEAR_SHORT_SERVICE_Y_M],
      [SINGLES_INSET_M, NEAR_SHORT_SERVICE_Y_M],
    ],
  },
};

export const CALIBRATION_PRESET_LIST: CalibrationPreset[] = [
  CALIBRATION_PRESETS.full_doubles,
  CALIBRATION_PRESETS.full_singles,
  CALIBRATION_PRESETS.cropped_near_doubles,
  CALIBRATION_PRESETS.inner_service_box,
];

export function isValidCalibrationPreset(value: unknown): value is CalibrationPresetId {
  return typeof value === "string" && value in CALIBRATION_PRESETS;
}

export interface CourtLineSegment {
  x1: number;
  y1: number;
  x2: number;
  y2: number;
  isNet?: boolean;
}

const CENTER_X_M = COURT_WIDTH_M / 2;
const RIGHT_SINGLES_X_M = COURT_WIDTH_M - SINGLES_INSET_M;

export const COURT_WIREFRAME_SEGMENTS: CourtLineSegment[] = [
  // Outer doubles boundary
  { x1: 0, y1: 0, x2: COURT_WIDTH_M, y2: 0 },
  { x1: COURT_WIDTH_M, y1: 0, x2: COURT_WIDTH_M, y2: COURT_LENGTH_M },
  { x1: COURT_WIDTH_M, y1: COURT_LENGTH_M, x2: 0, y2: COURT_LENGTH_M },
  { x1: 0, y1: COURT_LENGTH_M, x2: 0, y2: 0 },
  // Singles sidelines
  { x1: SINGLES_INSET_M, y1: 0, x2: SINGLES_INSET_M, y2: COURT_LENGTH_M },
  { x1: RIGHT_SINGLES_X_M, y1: 0, x2: RIGHT_SINGLES_X_M, y2: COURT_LENGTH_M },
  // Doubles long service lines
  { x1: 0, y1: FAR_DOUBLES_LONG_SERVICE_Y_M, x2: COURT_WIDTH_M, y2: FAR_DOUBLES_LONG_SERVICE_Y_M },
  { x1: 0, y1: NEAR_DOUBLES_LONG_SERVICE_Y_M, x2: COURT_WIDTH_M, y2: NEAR_DOUBLES_LONG_SERVICE_Y_M },
  // Short service lines
  { x1: 0, y1: FAR_SHORT_SERVICE_Y_M, x2: COURT_WIDTH_M, y2: FAR_SHORT_SERVICE_Y_M },
  { x1: 0, y1: NEAR_SHORT_SERVICE_Y_M, x2: COURT_WIDTH_M, y2: NEAR_SHORT_SERVICE_Y_M },
  // Center lines (baseline to short service line on each side)
  { x1: CENTER_X_M, y1: 0, x2: CENTER_X_M, y2: FAR_SHORT_SERVICE_Y_M },
  { x1: CENTER_X_M, y1: NEAR_SHORT_SERVICE_Y_M, x2: CENTER_X_M, y2: COURT_LENGTH_M },
  // Net line
  { x1: 0, y1: NET_Y_M, x2: COURT_WIDTH_M, y2: NET_Y_M, isNet: true },
];

/**
 * Solve 4-point planar homography mapping srcPts -> dstPts using 8x8 Gaussian elimination
 * with partial pivoting. Returns row-major 3x3 matrix [h0..h8] with h8 = 1, or null if singular.
 */
export function computeHomography(
  srcPts: readonly [number, number][],
  dstPts: readonly [number, number][]
): number[] | null {
  if (srcPts.length !== 4 || dstPts.length !== 4) return null;

  const A: number[][] = [];
  const b: number[] = [];

  for (let i = 0; i < 4; i++) {
    const [x, y] = srcPts[i];
    const [u, v] = dstPts[i];
    if (
      !Number.isFinite(x) ||
      !Number.isFinite(y) ||
      !Number.isFinite(u) ||
      !Number.isFinite(v)
    ) {
      return null;
    }
    A.push([x, y, 1, 0, 0, 0, -x * u, -y * u]);
    b.push(u);
    A.push([0, 0, 0, x, y, 1, -x * v, -y * v]);
    b.push(v);
  }

  const n = 8;
  for (let col = 0; col < n; col++) {
    let pivotRow = col;
    let maxVal = Math.abs(A[col][col]);
    for (let r = col + 1; r < n; r++) {
      const val = Math.abs(A[r][col]);
      if (val > maxVal) {
        maxVal = val;
        pivotRow = r;
      }
    }
    if (maxVal < 1e-10) {
      return null;
    }
    if (pivotRow !== col) {
      [A[col], A[pivotRow]] = [A[pivotRow], A[col]];
      [b[col], b[pivotRow]] = [b[pivotRow], b[col]];
    }

    const pivot = A[col][col];
    for (let r = col + 1; r < n; r++) {
      const factor = A[r][col] / pivot;
      if (factor === 0) continue;
      for (let c = col; c < n; c++) {
        A[r][c] -= factor * A[col][c];
      }
      b[r] -= factor * b[col];
    }
  }

  const h = new Array<number>(9).fill(0);
  h[8] = 1;
  for (let r = n - 1; r >= 0; r--) {
    let sum = b[r];
    for (let c = r + 1; c < n; c++) {
      sum -= A[r][c] * h[c];
    }
    h[r] = sum / A[r][r];
  }

  return h.every(Number.isFinite) ? h : null;
}

export function projectPoint(
  H: readonly number[],
  x: number,
  y: number
): [number, number] | null {
  if (H.length !== 9) return null;
  const denom = H[6] * x + H[7] * y + H[8];
  if (Math.abs(denom) < 1e-8) return null;
  const px = (H[0] * x + H[1] * y + H[2]) / denom;
  const py = (H[3] * x + H[4] * y + H[5]) / denom;
  if (!Number.isFinite(px) || !Number.isFinite(py)) return null;
  return [px, py];
}

function projectPointInFront(
  H: readonly number[],
  x: number,
  y: number,
  sign: number
): [number, number] | null {
  if (H.length !== 9) return null;
  const denom = (H[6] * x + H[7] * y + H[8]) * sign;
  if (denom <= 1e-5) return null;
  const px = ((H[0] * x + H[1] * y + H[2]) * sign) / denom;
  const py = ((H[3] * x + H[4] * y + H[5]) * sign) / denom;
  if (!Number.isFinite(px) || !Number.isFinite(py)) return null;
  return [px, py];
}

function clamp01(v: number): number {
  return Math.max(0, Math.min(1, v));
}

/**
 * Mirror cv-worker/pipeline.py's perspective court-airspace polygon in normalized 0..1
 * coordinates so users can verify adjacent courts are masked out before uploading.
 */
export function buildCourtAirspacePreviewPolygon(
  H: readonly number[]
): [number, number][] | null {
  if (H.length !== 9) return null;
  // (3.05, 4.34) lies inside the calibrated region for all 4 BWF presets
  const centerDenom = H[6] * 3.05 + H[7] * 4.34 + H[8];
  if (Math.abs(centerDenom) < 1e-8) return null;
  const sign = centerDenom < 0 ? -1 : 1;

  const farL = projectPointInFront(H, -0.45, -0.5, sign);
  const farR = projectPointInFront(H, COURT_WIDTH_M + 0.45, -0.5, sign);
  const netL = projectPointInFront(H, -0.45, NET_Y_M, sign);
  const netR = projectPointInFront(H, COURT_WIDTH_M + 0.45, NET_Y_M, sign);
  const nearL = projectPointInFront(H, -0.45, COURT_LENGTH_M + 0.4, sign);
  const nearR = projectPointInFront(H, COURT_WIDTH_M + 0.45, COURT_LENGTH_M + 0.4, sign);

  if (!farL || !farR || !netL || !netR) return null;

  const midW = Math.max(0.05, netR[0] - netL[0]);
  const ceilLX = clamp01(Math.min(netL[0], farL[0]) - 0.12 * midW);
  const ceilRX = clamp01(Math.max(netR[0], farR[0]) + 0.12 * midW);

  const netLX = clamp01(netL[0]);
  const netLY = clamp01(netL[1]);
  const netRX = clamp01(netR[0]);
  const netRY = clamp01(netR[1]);

  const nearLX = nearL ? clamp01(nearL[0]) : 0;
  const nearLY = nearL ? clamp01(nearL[1] + 0.05) : 1;
  const nearRX = nearR ? clamp01(nearR[0]) : 1;
  const nearRY = nearR ? clamp01(nearR[1] + 0.05) : 1;

  return [
    [ceilLX, 0],
    [ceilRX, 0],
    [netRX, netRY],
    [nearRX, nearRY],
    [nearLX, nearLY],
    [netLX, netLY],
  ];
}
