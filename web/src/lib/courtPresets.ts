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
  | "inner_service_box"
  | "custom";

export interface CourtIntersection {
  id: string;
  label: string;
  shortLabel: string;
  x_m: number;
  y_m: number;
}

export const COURT_INTERSECTIONS: CourtIntersection[] = [
  // Far baseline (y = 0.0)
  { id: "far_fl", label: "Far-Left Doubles Corner", shortLabel: "Far-L Doubles", x_m: 0.0, y_m: 0.0 },
  { id: "far_sl", label: "Far-Left Singles Corner", shortLabel: "Far-L Singles", x_m: SINGLES_INSET_M, y_m: 0.0 },
  { id: "far_c", label: "Far Baseline Center T", shortLabel: "Far Center", x_m: COURT_WIDTH_M / 2, y_m: 0.0 },
  { id: "far_sr", label: "Far-Right Singles Corner", shortLabel: "Far-R Singles", x_m: COURT_WIDTH_M - SINGLES_INSET_M, y_m: 0.0 },
  { id: "far_fr", label: "Far-Right Doubles Corner", shortLabel: "Far-R Doubles", x_m: COURT_WIDTH_M, y_m: 0.0 },
  // Far short service line (y = 4.72)
  { id: "fss_fl", label: "Far Short-Service × Left Doubles", shortLabel: "Far Svc-L Dbl", x_m: 0.0, y_m: FAR_SHORT_SERVICE_Y_M },
  { id: "fss_sl", label: "Far Short-Service × Left Singles", shortLabel: "Far Svc-L Sgl", x_m: SINGLES_INSET_M, y_m: FAR_SHORT_SERVICE_Y_M },
  { id: "fss_c", label: "Far Short-Service Center T", shortLabel: "Far Svc-Center", x_m: COURT_WIDTH_M / 2, y_m: FAR_SHORT_SERVICE_Y_M },
  { id: "fss_sr", label: "Far Short-Service × Right Singles", shortLabel: "Far Svc-R Sgl", x_m: COURT_WIDTH_M - SINGLES_INSET_M, y_m: FAR_SHORT_SERVICE_Y_M },
  { id: "fss_fr", label: "Far Short-Service × Right Doubles", shortLabel: "Far Svc-R Dbl", x_m: COURT_WIDTH_M, y_m: FAR_SHORT_SERVICE_Y_M },
  // Net posts (y = 6.70)
  { id: "net_l", label: "Left Net Post Base", shortLabel: "Left Net Post", x_m: 0.0, y_m: NET_Y_M },
  { id: "net_r", label: "Right Net Post Base", shortLabel: "Right Net Post", x_m: COURT_WIDTH_M, y_m: NET_Y_M },
  // Near short service line (y = 8.68)
  { id: "nss_fl", label: "Near Short-Service × Left Doubles", shortLabel: "Near Svc-L Dbl", x_m: 0.0, y_m: NEAR_SHORT_SERVICE_Y_M },
  { id: "nss_sl", label: "Near Short-Service × Left Singles", shortLabel: "Near Svc-L Sgl", x_m: SINGLES_INSET_M, y_m: NEAR_SHORT_SERVICE_Y_M },
  { id: "nss_c", label: "Near Short-Service Center T", shortLabel: "Near Svc-Center", x_m: COURT_WIDTH_M / 2, y_m: NEAR_SHORT_SERVICE_Y_M },
  { id: "nss_sr", label: "Near Short-Service × Right Singles", shortLabel: "Near Svc-R Sgl", x_m: COURT_WIDTH_M - SINGLES_INSET_M, y_m: NEAR_SHORT_SERVICE_Y_M },
  { id: "nss_fr", label: "Near Short-Service × Right Doubles", shortLabel: "Near Svc-R Dbl", x_m: COURT_WIDTH_M, y_m: NEAR_SHORT_SERVICE_Y_M },
  // Near baseline (y = 13.4)
  { id: "near_fl", label: "Near-Left Doubles Corner", shortLabel: "Near-L Doubles", x_m: 0.0, y_m: COURT_LENGTH_M },
  { id: "near_sl", label: "Near-Left Singles Corner", shortLabel: "Near-L Singles", x_m: SINGLES_INSET_M, y_m: COURT_LENGTH_M },
  { id: "near_c", label: "Near Baseline Center T", shortLabel: "Near Center", x_m: COURT_WIDTH_M / 2, y_m: COURT_LENGTH_M },
  { id: "near_sr", label: "Near-Right Singles Corner", shortLabel: "Near-R Singles", x_m: COURT_WIDTH_M - SINGLES_INSET_M, y_m: COURT_LENGTH_M },
  { id: "near_fr", label: "Near-Right Doubles Corner", shortLabel: "Near-R Doubles", x_m: COURT_WIDTH_M, y_m: COURT_LENGTH_M },
];

export const COURT_INTERSECTION_MAP: Record<string, CourtIntersection> = Object.fromEntries(
  COURT_INTERSECTIONS.map((pt) => [pt.id, pt])
);

export interface CalibrationPreset {
  id: CalibrationPresetId;
  label: string;
  shortLabel: string;
  description: string;
  isCustom?: boolean;
  cornerLabels: [string, string, string, string];
  dstMeters: [number, number][];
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
  custom: {
    id: "custom",
    label: "Custom (Pick Any 4 Visible Intersections)",
    shortLabel: "Custom 4 Points",
    description:
      "Best for cropped or angled clips where standard corners are hidden. Pick any 4 visible court line intersections on the diagram, then click them on the video.",
    isCustom: true,
    cornerLabels: [
      "Selected Intersection 1",
      "Selected Intersection 2",
      "Selected Intersection 3",
      "Selected Intersection 4",
    ],
    dstMeters: [],
  },
};

export const CALIBRATION_PRESET_LIST: CalibrationPreset[] = [
  CALIBRATION_PRESETS.full_doubles,
  CALIBRATION_PRESETS.full_singles,
  CALIBRATION_PRESETS.cropped_near_doubles,
  CALIBRATION_PRESETS.inner_service_box,
  CALIBRATION_PRESETS.custom,
];

export function isValidCalibrationPreset(value: unknown): value is CalibrationPresetId {
  return typeof value === "string" && value in CALIBRATION_PRESETS;
}

export function areCourtPointsNonCollinear(pts: readonly [number, number][]): boolean {
  if (pts.length !== 4) return false;
  for (let i = 0; i < 4; i++) {
    for (let j = i + 1; j < 4; j++) {
      for (let k = j + 1; k < 4; k++) {
        const [x1, y1] = pts[i];
        const [x2, y2] = pts[j];
        const [x3, y3] = pts[k];
        const area = 0.5 * Math.abs(x1 * (y2 - y3) + x2 * (y3 - y1) + x3 * (y1 - y2));
        if (area < 0.45) return false;
      }
    }
  }
  return true;
}

export function getCourtPointsSpread(
  pts: readonly [number, number][]
): { widthM: number; depthM: number } {
  if (pts.length === 0) return { widthM: 0, depthM: 0 };
  const xs = pts.map((p) => p[0]);
  const ys = pts.map((p) => p[1]);
  return {
    widthM: Math.max(...xs) - Math.min(...xs),
    depthM: Math.max(...ys) - Math.min(...ys),
  };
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

function clipNearSidelineRay(
  H: readonly number[],
  sign: number,
  xMeter: number,
  netPt: [number, number],
  farPt: [number, number],
  nearPt: [number, number] | null,
  side: "left" | "right"
): [number, number][] {
  if (
    nearPt &&
    nearPt[0] >= 0 &&
    nearPt[0] <= 1 &&
    nearPt[1] >= 0 &&
    nearPt[1] <= 1
  ) {
    return [[nearPt[0], clamp01(nearPt[1] + 0.04)]];
  }

  let dx = 0;
  let dy = 0;
  if (nearPt && nearPt[1] > netPt[1] + 0.002) {
    dx = nearPt[0] - netPt[0];
    dy = nearPt[1] - netPt[1];
  } else {
    let found = false;
    for (const probeY of [12.0, 10.5, NEAR_SHORT_SERVICE_Y_M]) {
      const probe = projectPointInFront(H, xMeter, probeY, sign);
      if (probe && probe[1] > netPt[1] + 0.002) {
        dx = probe[0] - netPt[0];
        dy = probe[1] - netPt[1];
        found = true;
        break;
      }
    }
    if (!found) {
      dx = netPt[0] - farPt[0];
      dy = netPt[1] - farPt[1];
    }
  }

  if (dy <= 1e-5) {
    return [[side === "left" ? 0 : 1, 1]];
  }

  let bestT = Infinity;
  let exitX = clamp01(netPt[0]);
  let exitY = 1;

  const tBottom = (1 - netPt[1]) / dy;
  if (tBottom > 0) {
    const xb = netPt[0] + tBottom * dx;
    if (xb >= -1e-4 && xb <= 1 + 1e-4 && tBottom < bestT) {
      bestT = tBottom;
      exitX = clamp01(xb);
      exitY = 1;
    }
  }

  if (dx < -1e-5) {
    const tLeft = (0 - netPt[0]) / dx;
    if (tLeft > 0) {
      const yl = netPt[1] + tLeft * dy;
      if (yl >= -1e-4 && yl <= 1 + 1e-4 && tLeft < bestT) {
        bestT = tLeft;
        exitX = 0;
        exitY = clamp01(yl);
      }
    }
  } else if (dx > 1e-5) {
    const tRight = (1 - netPt[0]) / dx;
    if (tRight > 0) {
      const yr = netPt[1] + tRight * dy;
      if (yr >= -1e-4 && yr <= 1 + 1e-4 && tRight < bestT) {
        bestT = tRight;
        exitX = 1;
        exitY = clamp01(yr);
      }
    }
  }

  if (!Number.isFinite(bestT)) {
    return [[side === "left" ? 0 : 1, 1]];
  }

  if (side === "left" && exitX <= 0.001 && exitY < 0.999) {
    return [
      [0, exitY],
      [0, 1],
    ];
  }
  if (side === "right" && exitX >= 0.999 && exitY < 0.999) {
    return [
      [1, exitY],
      [1, 1],
    ];
  }
  return [[exitX, exitY]];
}

/**
 * Mirror cv-worker/pipeline.py's perspective court-airspace polygon in normalized 0..1
 * coordinates so users can verify adjacent courts are masked out before uploading.
 */
export function buildCourtAirspacePreviewPolygon(
  H: readonly number[],
  refMeters?: readonly [number, number][]
): [number, number][] | null {
  if (H.length !== 9) return null;
  let refX = 3.05;
  let refY = 4.34;
  if (refMeters && refMeters.length > 0) {
    refX = refMeters.reduce((sum, p) => sum + p[0], 0) / refMeters.length;
    refY = refMeters.reduce((sum, p) => sum + p[1], 0) / refMeters.length;
  }
  const centerDenom = H[6] * refX + H[7] * refY + H[8];
  if (Math.abs(centerDenom) < 1e-8) return null;
  const sign = centerDenom < 0 ? -1 : 1;

  const leftM = -0.55;
  const rightM = COURT_WIDTH_M + 0.55;

  const farL = projectPointInFront(H, leftM, -0.5, sign);
  const farR = projectPointInFront(H, rightM, -0.5, sign);
  const netL = projectPointInFront(H, leftM, NET_Y_M, sign);
  const netR = projectPointInFront(H, rightM, NET_Y_M, sign);
  const nearL = projectPointInFront(H, leftM, COURT_LENGTH_M + 0.4, sign);
  const nearR = projectPointInFront(H, rightM, COURT_LENGTH_M + 0.4, sign);
  const midNearL = projectPointInFront(H, leftM, 10.2, sign);
  const midNearR = projectPointInFront(H, rightM, 10.2, sign);

  if (!farL || !farR || !netL || !netR) return null;

  const leftFloorPts = clipNearSidelineRay(H, sign, leftM, netL, farL, nearL, "left");
  const rightFloorPts = clipNearSidelineRay(H, sign, rightM, netR, farR, nearR, "right");

  const midW = Math.max(0.05, netR[0] - netL[0]);
  const refNearLX = midNearL ? clamp01(midNearL[0]) : leftFloorPts[0][0];
  const refNearRX = midNearR ? clamp01(midNearR[0]) : rightFloorPts[0][0];

  const ceilLX = clamp01(Math.min(netL[0], refNearLX) - 0.08 * midW);
  const ceilRX = clamp01(Math.max(netR[0], refNearRX) + 0.08 * midW);

  const netLX = clamp01(netL[0] - 0.06 * midW);
  const netLY = clamp01(netL[1]);
  const netRX = clamp01(netR[0] + 0.06 * midW);
  const netRY = clamp01(netR[1]);

  return [
    [ceilLX, 0],
    [ceilRX, 0],
    [netRX, netRY],
    ...rightFloorPts,
    ...[...leftFloorPts].reverse(),
    [netLX, netLY],
  ];
}
