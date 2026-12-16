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
    label: "Custom (Pick 4+ Visible Intersections)",
    shortLabel: "Custom (4+ Pts)",
    description:
      "Best for cropped or angled clips where standard corners are hidden. Pick 4 or more visible court line intersections (5+ enables accuracy cross-checking), then click them on the video.",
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

interface Normalization2D {
  T: number[]; // 3x3 row-major
  TInv: number[]; // 3x3 row-major
  pts: [number, number][];
}

function normalizePoints2D(pts: readonly [number, number][]): Normalization2D | null {
  const n = pts.length;
  if (n === 0) return null;
  let mx = 0;
  let my = 0;
  for (let i = 0; i < n; i++) {
    const [x, y] = pts[i];
    if (!Number.isFinite(x) || !Number.isFinite(y)) return null;
    mx += x;
    my += y;
  }
  mx /= n;
  my /= n;

  let meanDist = 0;
  for (let i = 0; i < n; i++) {
    meanDist += Math.hypot(pts[i][0] - mx, pts[i][1] - my);
  }
  meanDist /= n;
  if (!Number.isFinite(meanDist) || meanDist < 1e-8) {
    return null;
  }

  const s = Math.SQRT2 / meanDist;
  const normPts: [number, number][] = pts.map(([x, y]) => [s * (x - mx), s * (y - my)]);
  const T = [s, 0, -s * mx, 0, s, -s * my, 0, 0, 1];
  const invS = 1 / s;
  const TInv = [invS, 0, mx, 0, invS, my, 0, 0, 1];
  return { T, TInv, pts: normPts };
}

export function matMul3x3(A: readonly number[], B: readonly number[]): number[] {
  return [
    A[0] * B[0] + A[1] * B[3] + A[2] * B[6],
    A[0] * B[1] + A[1] * B[4] + A[2] * B[7],
    A[0] * B[2] + A[1] * B[5] + A[2] * B[8],
    A[3] * B[0] + A[4] * B[3] + A[5] * B[6],
    A[3] * B[1] + A[4] * B[4] + A[5] * B[7],
    A[3] * B[2] + A[4] * B[5] + A[5] * B[8],
    A[6] * B[0] + A[7] * B[3] + A[8] * B[6],
    A[6] * B[1] + A[7] * B[4] + A[8] * B[7],
    A[6] * B[2] + A[7] * B[5] + A[8] * B[8],
  ];
}

export function det3x3(H: readonly number[]): number {
  if (H.length !== 9) return 0;
  return (
    H[0] * (H[4] * H[8] - H[5] * H[7]) -
    H[1] * (H[3] * H[8] - H[5] * H[6]) +
    H[2] * (H[3] * H[7] - H[4] * H[6])
  );
}

export function invert3x3(H: readonly number[]): number[] | null {
  if (H.length !== 9) return null;
  const d = det3x3(H);
  if (!Number.isFinite(d) || Math.abs(d) < 1e-14) return null;
  const invD = 1 / d;
  const inv = [
    (H[4] * H[8] - H[5] * H[7]) * invD,
    (H[2] * H[7] - H[1] * H[8]) * invD,
    (H[1] * H[5] - H[2] * H[4]) * invD,
    (H[5] * H[6] - H[3] * H[8]) * invD,
    (H[0] * H[8] - H[2] * H[6]) * invD,
    (H[2] * H[3] - H[0] * H[5]) * invD,
    (H[3] * H[7] - H[4] * H[6]) * invD,
    (H[1] * H[6] - H[0] * H[7]) * invD,
    (H[0] * H[4] - H[1] * H[3]) * invD,
  ];
  return inv.every(Number.isFinite) ? inv : null;
}

/**
 * Symmetric Jacobi eigensolver for small n x n matrices (e.g. 9x9 AtA or 3x3 HtH).
 * Returns eigenvalues and corresponding column eigenvectors sorted ascending by eigenvalue.
 */
function jacobiSymmetricEigen(
  M: number[][],
  maxSweeps = 100
): { eigenvalues: number[]; eigenvectors: number[][] } {
  const n = M.length;
  const A = M.map((row) => [...row]);
  const V: number[][] = Array.from({ length: n }, (_, i) =>
    Array.from({ length: n }, (__, j) => (i === j ? 1 : 0))
  );

  for (let sweep = 0; sweep < maxSweeps; sweep++) {
    let maxOff = 0;
    for (let p = 0; p < n - 1; p++) {
      for (let q = p + 1; q < n; q++) {
        const val = Math.abs(A[p][q]);
        if (val > maxOff) maxOff = val;
      }
    }
    if (maxOff <= 1e-15) break;

    for (let p = 0; p < n - 1; p++) {
      for (let q = p + 1; q < n; q++) {
        const apq = A[p][q];
        if (Math.abs(apq) <= 1e-16) continue;

        const tau = (A[q][q] - A[p][p]) / (2 * apq);
        const t =
          tau >= 0
            ? 1 / (tau + Math.sqrt(1 + tau * tau))
            : -1 / (-tau + Math.sqrt(1 + tau * tau));
        const c = 1 / Math.sqrt(1 + t * t);
        const s = t * c;

        const app = A[p][p];
        const aqq = A[q][q];
        A[p][p] = app - t * apq;
        A[q][q] = aqq + t * apq;
        A[p][q] = 0;
        A[q][p] = 0;

        for (let r = 0; r < n; r++) {
          if (r === p || r === q) continue;
          const arp = A[r][p];
          const arq = A[r][q];
          A[r][p] = c * arp - s * arq;
          A[p][r] = A[r][p];
          A[r][q] = s * arp + c * arq;
          A[q][r] = A[r][q];
        }

        for (let r = 0; r < n; r++) {
          const vrp = V[r][p];
          const vrq = V[r][q];
          V[r][p] = c * vrp - s * vrq;
          V[r][q] = s * vrp + c * vrq;
        }
      }
    }
  }

  const order = Array.from({ length: n }, (_, i) => i).sort((a, b) => A[a][a] - A[b][b]);
  return {
    eigenvalues: order.map((idx) => A[idx][idx]),
    eigenvectors: order.map((idx) => V.map((row) => row[idx])),
  };
}

function conditionNumber3x3(H: readonly number[]): number {
  const fNorm = Math.hypot(...H);
  if (!Number.isFinite(fNorm) || fNorm < 1e-15) return Infinity;
  const Hn = H.map((v) => v / fNorm);

  // G = Hn^T * Hn (3x3 symmetric)
  const G: number[][] = [
    [0, 0, 0],
    [0, 0, 0],
    [0, 0, 0],
  ];
  for (let i = 0; i < 3; i++) {
    for (let j = 0; j < 3; j++) {
      G[i][j] =
        Hn[0 * 3 + i] * Hn[0 * 3 + j] +
        Hn[1 * 3 + i] * Hn[1 * 3 + j] +
        Hn[2 * 3 + i] * Hn[2 * 3 + j];
    }
  }
  const { eigenvalues } = jacobiSymmetricEigen(G, 40);
  const minEig = eigenvalues[0];
  const maxEig = eigenvalues[2];
  if (minEig <= 1e-16 || maxEig <= 0) return Infinity;
  return Math.sqrt(maxEig / minEig);
}

/**
 * Solve planar homography mapping srcPts -> dstPts for any N >= 4 points using
 * Hartley-normalized Direct Linear Transform (DLT) + Jacobi eigensolver on A^T A.
 * Returns row-major 3x3 matrix [h0..h8], or null if degenerate/singular.
 */
export function computeHomography(
  srcPts: readonly [number, number][],
  dstPts: readonly [number, number][]
): number[] | null {
  const n = srcPts.length;
  if (n < 4 || dstPts.length !== n) return null;

  const normSrc = normalizePoints2D(srcPts);
  const normDst = normalizePoints2D(dstPts);
  if (!normSrc || !normDst) return null;

  // Accumulate symmetric 9x9 matrix M = A^T A directly without allocating 2N x 9 array
  const M: number[][] = Array.from({ length: 9 }, () => new Array<number>(9).fill(0));
  const row1 = new Array<number>(9);
  const row2 = new Array<number>(9);

  for (let i = 0; i < n; i++) {
    const [x, y] = normSrc.pts[i];
    const [u, v] = normDst.pts[i];

    row1[0] = -x;
    row1[1] = -y;
    row1[2] = -1;
    row1[3] = 0;
    row1[4] = 0;
    row1[5] = 0;
    row1[6] = u * x;
    row1[7] = u * y;
    row1[8] = u;

    row2[0] = 0;
    row2[1] = 0;
    row2[2] = 0;
    row2[3] = -x;
    row2[4] = -y;
    row2[5] = -1;
    row2[6] = v * x;
    row2[7] = v * y;
    row2[8] = v;

    for (let r = 0; r < 9; r++) {
      const r1 = row1[r];
      const r2 = row2[r];
      for (let c = r; c < 9; c++) {
        M[r][c] += r1 * row1[c] + r2 * row2[c];
      }
    }
  }
  for (let r = 0; r < 9; r++) {
    for (let c = 0; c < r; c++) {
      M[r][c] = M[c][r];
    }
  }

  const { eigenvalues, eigenvectors } = jacobiSymmetricEigen(M, 100);
  const maxEig = Math.max(1e-12, Math.abs(eigenvalues[8]));
  if (eigenvalues[1] <= 1e-10 * maxEig) {
    return null;
  }

  const hNorm = eigenvectors[0];
  const H = matMul3x3(normDst.TInv, matMul3x3(hNorm, normSrc.T));
  if (!H.every(Number.isFinite)) return null;

  if (Math.abs(H[8]) > 1e-10) {
    const scale = 1 / H[8];
    for (let i = 0; i < 9; i++) H[i] *= scale;
  } else {
    const fNorm = Math.hypot(...H);
    if (!Number.isFinite(fNorm) || fNorm < 1e-12) return null;
    for (let i = 0; i < 9; i++) H[i] /= fNorm;
  }

  if (Math.abs(det3x3(H)) < 1e-12) return null;
  return H;
}

function triangleArea(
  a: readonly [number, number],
  b: readonly [number, number],
  c: readonly [number, number]
): number {
  return 0.5 * Math.abs(a[0] * (b[1] - c[1]) + b[0] * (c[1] - a[1]) + c[0] * (a[1] - b[1]));
}

function hasNonCollinearQuadSubset(
  imgNormPts: readonly [number, number][],
  courtNormPts: readonly [number, number][]
): boolean {
  const n = imgNormPts.length;
  if (n < 4) return false;
  const minArea = 1e-4;
  for (let i = 0; i < n - 3; i++) {
    for (let j = i + 1; j < n - 2; j++) {
      for (let k = j + 1; k < n - 1; k++) {
        if (
          triangleArea(imgNormPts[i], imgNormPts[j], imgNormPts[k]) <= minArea ||
          triangleArea(courtNormPts[i], courtNormPts[j], courtNormPts[k]) <= minArea
        ) {
          continue;
        }
        for (let l = k + 1; l < n; l++) {
          const okImg =
            triangleArea(imgNormPts[i], imgNormPts[j], imgNormPts[l]) > minArea &&
            triangleArea(imgNormPts[i], imgNormPts[k], imgNormPts[l]) > minArea &&
            triangleArea(imgNormPts[j], imgNormPts[k], imgNormPts[l]) > minArea;
          if (!okImg) continue;
          const okCourt =
            triangleArea(courtNormPts[i], courtNormPts[j], courtNormPts[l]) > minArea &&
            triangleArea(courtNormPts[i], courtNormPts[k], courtNormPts[l]) > minArea &&
            triangleArea(courtNormPts[j], courtNormPts[k], courtNormPts[l]) > minArea;
          if (okCourt) return true;
        }
      }
    }
  }
  return false;
}

function orientHomographySign(
  H: readonly number[],
  pts: readonly [number, number][]
): { H: number[]; denoms: number[]; medianDenom: number } | null {
  const rawDenoms = pts.map(([x, y]) => H[6] * x + H[7] * y + H[8]);
  const sorted = [...rawDenoms].sort((a, b) => a - b);
  const mid = Math.floor(sorted.length / 2);
  const med =
    sorted.length % 2 === 1 ? sorted[mid] : 0.5 * (sorted[mid - 1] + sorted[mid]);
  if (!Number.isFinite(med) || Math.abs(med) < 1e-8) return null;

  const sign = med < 0 ? -1 : 1;
  const oriented = H.map((v) => v * sign);
  const denoms = rawDenoms.map((d) => d * sign);
  return { H: oriented, denoms, medianDenom: med * sign };
}

export interface HomographyValidationResult {
  valid: boolean;
  H_imgToCourt: number[] | null;
  H_courtToImg: number[] | null;
  condNumber: number;
  detH: number;
  leaveOneOutErrorM: number | null;
  warnings: string[];
  error: string | null;
}

/**
 * Validate imageNorm -> courtMeters calibration across N >= 4 correspondences:
 * 1) Duplicate landmark & general-position check
 * 2) Sign-oriented horizon check (median & all denom_i > 0)
 * 3) Orientation/chirality check (det(H_imgToCourt) > 0 after sign orientation)
 * 4) Normalized condition number <= 1e6 (warn > 5e4)
 * 5) Leave-One-Out (LOO) RMS metric error <= 1.5 m for N >= 5 (warn > 0.35 m)
 */
export function validateHomography(
  imagePts: readonly [number, number][],
  courtMeters: readonly [number, number][]
): HomographyValidationResult {
  const fail = (
    error: string,
    partial?: Partial<HomographyValidationResult>
  ): HomographyValidationResult => ({
    valid: false,
    H_imgToCourt: null,
    H_courtToImg: null,
    condNumber: Infinity,
    detH: 0,
    leaveOneOutErrorM: null,
    warnings: [],
    error,
    ...partial,
  });

  const n = imagePts.length;
  if (n < 4 || courtMeters.length !== n) {
    return fail(`Need at least 4 matching points (got ${n} image / ${courtMeters.length} court).`);
  }

  for (let i = 0; i < n; i++) {
    const [ix, iy] = imagePts[i];
    const [mx, my] = courtMeters[i];
    if (!Number.isFinite(ix) || !Number.isFinite(iy) || !Number.isFinite(mx) || !Number.isFinite(my)) {
      return fail("Calibration points contain non-finite coordinates.");
    }
    for (let j = i + 1; j < n; j++) {
      if (Math.hypot(mx - courtMeters[j][0], my - courtMeters[j][1]) < 1e-4) {
        return fail("Duplicate court intersections selected. Each calibration point must be unique.");
      }
      if (Math.hypot(ix - imagePts[j][0], iy - imagePts[j][1]) < 1e-4) {
        return fail("Two clicked video points overlap. Place each point on a distinct spot.");
      }
    }
  }

  if (n === 4 && !areCourtPointsNonCollinear(courtMeters)) {
    return fail(
      "Selected court intersections are too collinear (3 or more share one line). Choose points forming a wide quadrilateral."
    );
  }

  const normImg = normalizePoints2D(imagePts);
  const normCourt = normalizePoints2D(courtMeters);
  if (!normImg || !normCourt) {
    return fail("Calibration points are too clustered together.");
  }

  if (!hasNonCollinearQuadSubset(normImg.pts, normCourt.pts)) {
    return fail(
      "Calibration points do not span a non-collinear quadrilateral in both the video and court diagram."
    );
  }

  const Hraw = computeHomography(imagePts, courtMeters);
  if (!Hraw) {
    return fail("Could not solve a stable court homography from these points.");
  }

  const oriented = orientHomographySign(Hraw, imagePts);
  if (!oriented) {
    return fail("Homography places calibration points on the camera horizon.");
  }
  const H_imgToCourt = oriented.H;

  if (oriented.denoms.some((d) => d <= 1e-6)) {
    return fail(
      "One or more calibration points lie behind the camera horizon. Check your point order.",
      { H_imgToCourt }
    );
  }

  const detH = det3x3(H_imgToCourt);
  if (!Number.isFinite(detH) || detH <= 1e-12) {
    return fail(
      "Calibration points appear crossed or reflected (det(H) <= 0). Ensure click order matches the numbered court diagram.",
      { H_imgToCourt, detH }
    );
  }

  const H_norm = matMul3x3(normCourt.T, matMul3x3(H_imgToCourt, normImg.TInv));
  const condNumber = conditionNumber3x3(H_norm);
  if (!Number.isFinite(condNumber) || condNumber > 1e6) {
    return fail(
      `Homography is numerically ill-conditioned (cond=${Number.isFinite(condNumber) ? Math.round(condNumber).toLocaleString() : "∞"} > 1,000,000). Spread points wider across the court.`,
      { H_imgToCourt, detH, condNumber }
    );
  }

  const warnings: string[] = [];
  if (condNumber > 5e4) {
    warnings.push(
      `High condition number (${Math.round(condNumber).toLocaleString()}) — spreading calibration points wider improves speed accuracy.`
    );
  }

  let leaveOneOutErrorM: number | null = null;
  if (n >= 5) {
    let sumSq = 0;
    let evalCount = 0;
    let looValid = true;
    for (let i = 0; i < n; i++) {
      const subImg = imagePts.filter((_, idx) => idx !== i);
      const subCourt = courtMeters.filter((_, idx) => idx !== i);
      const normSubImg = normalizePoints2D(subImg);
      const normSubCourt = normalizePoints2D(subCourt);
      if (
        !normSubImg ||
        !normSubCourt ||
        !hasNonCollinearQuadSubset(normSubImg.pts, normSubCourt.pts)
      ) {
        // Point i is structurally required because removing it leaves no non-collinear quad
        continue;
      }
      evalCount++;
      const HsubRaw = computeHomography(subImg, subCourt);
      if (!HsubRaw) {
        looValid = false;
        break;
      }
      const subOriented = orientHomographySign(HsubRaw, subImg);
      if (
        !subOriented ||
        subOriented.denoms.some((d) => d <= 1e-6) ||
        det3x3(subOriented.H) <= 1e-12
      ) {
        looValid = false;
        break;
      }
      const [ix, iy] = imagePts[i];
      const denomI =
        subOriented.H[6] * ix + subOriented.H[7] * iy + subOriented.H[8];
      if (!Number.isFinite(denomI) || denomI <= 1e-6) {
        looValid = false;
        break;
      }
      const predX =
        (subOriented.H[0] * ix + subOriented.H[1] * iy + subOriented.H[2]) / denomI;
      const predY =
        (subOriented.H[3] * ix + subOriented.H[4] * iy + subOriented.H[5]) / denomI;
      const errM = Math.hypot(predX - courtMeters[i][0], predY - courtMeters[i][1]);
      if (!Number.isFinite(errM)) {
        looValid = false;
        break;
      }
      sumSq += errM * errM;
    }

    if (!looValid || evalCount === 0) {
      return fail(
        "Leave-one-out cross-check failed: at least one point is inconsistent or leaves the remaining points degenerate.",
        { H_imgToCourt, detH, condNumber, leaveOneOutErrorM: Infinity, warnings }
      );
    }

    leaveOneOutErrorM = Math.sqrt(sumSq / evalCount);
    if (!Number.isFinite(leaveOneOutErrorM) || leaveOneOutErrorM > 1.5) {
      return fail(
        `Leave-one-out court error is too high (${leaveOneOutErrorM.toFixed(2)} m > 1.50 m). Check that every clicked point matches its numbered intersection.`,
        { H_imgToCourt, detH, condNumber, leaveOneOutErrorM, warnings }
      );
    }
    if (leaveOneOutErrorM > 0.35) {
      warnings.push(
        `Moderate leave-one-out fit error (${leaveOneOutErrorM.toFixed(2)} m). Drag handles slightly closer to line centers.`
      );
    }
  }

  const H_courtToImgRaw = invert3x3(H_imgToCourt);
  if (!H_courtToImgRaw) {
    return fail("Homography matrix could not be inverted for wireframe preview.", {
      H_imgToCourt,
      detH,
      condNumber,
      leaveOneOutErrorM,
      warnings,
    });
  }

  const meanMx = courtMeters.reduce((s, p) => s + p[0], 0) / n;
  const meanMy = courtMeters.reduce((s, p) => s + p[1], 0) / n;
  const centerDenom =
    H_courtToImgRaw[6] * meanMx + H_courtToImgRaw[7] * meanMy + H_courtToImgRaw[8];
  const invSign = centerDenom < 0 ? -1 : 1;
  const H_courtToImg = H_courtToImgRaw.map((v) => v * invSign);

  return {
    valid: true,
    H_imgToCourt,
    H_courtToImg,
    condNumber,
    detH,
    leaveOneOutErrorM,
    warnings,
    error: null,
  };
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

export function projectPointInFront(
  H: readonly number[],
  x: number,
  y: number,
  sign = 1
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
