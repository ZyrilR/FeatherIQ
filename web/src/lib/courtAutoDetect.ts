import {
  CALIBRATION_PRESETS,
  COURT_WIREFRAME_SEGMENTS,
  COURT_WIDTH_M,
  FAR_DOUBLES_LONG_SERVICE_Y_M,
  FAR_SHORT_SERVICE_Y_M,
  NEAR_DOUBLES_LONG_SERVICE_Y_M,
  NEAR_SHORT_SERVICE_Y_M,
  NET_Y_M,
  COURT_LENGTH_M,
  computeHomography,
  projectPoint,
  validateHomography,
} from "@/lib/courtPresets";

export interface AutoDetectCourtResult {
  corners: [number, number][];
  preset: "full_doubles" | "cropped_near_doubles";
  score: number;
  message: string;
}

export interface SnapCornersResult {
  corners: [number, number][];
  scoreBefore: number;
  scoreAfter: number;
  improved: boolean;
}

interface Line2D {
  // Unit normal (nx, ny) and offset c such that nx * x + ny * y + c = 0
  nx: number;
  ny: number;
  c: number;
  strength: number;
}

interface FrameAnalysisBuffers {
  w: number;
  h: number;
  lineMask: Uint8Array;
  distMap: Float32Array;
  roiMask: Uint8Array;
}

const HORIZONTAL_BWF_YS = [
  0,
  FAR_DOUBLES_LONG_SERVICE_Y_M,
  FAR_SHORT_SERVICE_Y_M,
  NET_Y_M,
  NEAR_SHORT_SERVICE_Y_M,
  NEAR_DOUBLES_LONG_SERVICE_Y_M,
  COURT_LENGTH_M,
];

function extractDownscaledImageData(
  image: HTMLImageElement | HTMLCanvasElement,
  maxWidth = 960
): { w: number; h: number; data: Uint8ClampedArray } | null {
  const srcW =
    image instanceof HTMLImageElement ? image.naturalWidth || image.width : image.width;
  const srcH =
    image instanceof HTMLImageElement ? image.naturalHeight || image.height : image.height;
  if (srcW <= 0 || srcH <= 0) return null;

  const scale = srcW > maxWidth ? maxWidth / srcW : 1;
  const w = Math.max(64, Math.round(srcW * scale));
  const h = Math.max(64, Math.round(srcH * scale));

  const offscreen = document.createElement("canvas");
  offscreen.width = w;
  offscreen.height = h;
  const ctx = offscreen.getContext("2d", { willReadFrequently: true });
  if (!ctx) return null;

  ctx.drawImage(image, 0, 0, w, h);
  const imgData = ctx.getImageData(0, 0, w, h);
  return { w, h, data: imgData.data };
}

function rgbToHsv(r: number, g: number, b: number): [number, number, number] {
  const rn = r / 255;
  const gn = g / 255;
  const bn = b / 255;
  const max = Math.max(rn, gn, bn);
  const min = Math.min(rn, gn, bn);
  const d = max - min;
  const v = max;
  const s = max === 0 ? 0 : d / max;

  let h = 0;
  if (d > 1e-6) {
    if (max === rn) {
      h = ((gn - bn) / d) % 6;
    } else if (max === gn) {
      h = (bn - rn) / d + 2;
    } else {
      h = (rn - gn) / d + 4;
    }
    h *= 60;
    if (h < 0) h += 360;
  }
  return [h, s, v];
}

function largestConnectedComponent(mask: Uint8Array, w: number, h: number): {
  component: Uint8Array;
  area: number;
} {
  const n = w * h;
  const visited = new Uint8Array(n);
  const queue = new Int32Array(n);
  const compPixels = new Int32Array(n);
  let bestArea = 0;
  let bestCount = 0;
  const bestMask = new Uint8Array(n);

  for (let start = 0; start < n; start++) {
    if (mask[start] === 0 || visited[start] === 1) continue;
    let qHead = 0;
    let qTail = 0;
    queue[qTail++] = start;
    visited[start] = 1;
    let count = 0;

    while (qHead < qTail) {
      const idx = queue[qHead++];
      compPixels[count++] = idx;
      const x = idx % w;
      const y = (idx - x) / w;

      if (x > 0) {
        const nb = idx - 1;
        if (mask[nb] && !visited[nb]) {
          visited[nb] = 1;
          queue[qTail++] = nb;
        }
      }
      if (x + 1 < w) {
        const nb = idx + 1;
        if (mask[nb] && !visited[nb]) {
          visited[nb] = 1;
          queue[qTail++] = nb;
        }
      }
      if (y > 0) {
        const nb = idx - w;
        if (mask[nb] && !visited[nb]) {
          visited[nb] = 1;
          queue[qTail++] = nb;
        }
      }
      if (y + 1 < h) {
        const nb = idx + w;
        if (mask[nb] && !visited[nb]) {
          visited[nb] = 1;
          queue[qTail++] = nb;
        }
      }
    }

    if (count > bestArea) {
      bestArea = count;
      bestCount = count;
      bestMask.fill(0);
      for (let i = 0; i < bestCount; i++) {
        bestMask[compPixels[i]] = 1;
      }
    }
  }

  return { component: bestMask, area: bestArea };
}

function dilateMaskSeparable(mask: Uint8Array, w: number, h: number, radius: number): Uint8Array {
  const temp = new Uint8Array(w * h);
  const out = new Uint8Array(w * h);

  // Horizontal pass using running count
  for (let y = 0; y < h; y++) {
    const row = y * w;
    let count = 0;
    for (let x = 0; x <= Math.min(w - 1, radius); x++) {
      count += mask[row + x];
    }
    for (let x = 0; x < w; x++) {
      if (count > 0) temp[row + x] = 1;
      const remX = x - radius;
      if (remX >= 0) count -= mask[row + remX];
      const addX = x + radius + 1;
      if (addX < w) count += mask[row + addX];
    }
  }

  // Vertical pass
  for (let x = 0; x < w; x++) {
    let count = 0;
    for (let y = 0; y <= Math.min(h - 1, radius); y++) {
      count += temp[y * w + x];
    }
    for (let y = 0; y < h; y++) {
      if (count > 0) out[y * w + x] = 1;
      const remY = y - radius;
      if (remY >= 0) count -= temp[remY * w + x];
      const addY = y + radius + 1;
      if (addY < h) count += temp[addY * w + x];
    }
  }

  return out;
}

function computeLocalMeanV(vArr: Float32Array, w: number, h: number, radius: number): Float32Array {
  const horiz = new Float32Array(w * h);
  const out = new Float32Array(w * h);

  for (let y = 0; y < h; y++) {
    const row = y * w;
    let sum = 0;
    let cnt = 0;
    for (let x = 0; x <= Math.min(w - 1, radius); x++) {
      sum += vArr[row + x];
      cnt++;
    }
    for (let x = 0; x < w; x++) {
      horiz[row + x] = sum / cnt;
      const remX = x - radius;
      if (remX >= 0) {
        sum -= vArr[row + remX];
        cnt--;
      }
      const addX = x + radius + 1;
      if (addX < w) {
        sum += vArr[row + addX];
        cnt++;
      }
    }
  }

  for (let x = 0; x < w; x++) {
    let sum = 0;
    let cnt = 0;
    for (let y = 0; y <= Math.min(h - 1, radius); y++) {
      sum += horiz[y * w + x];
      cnt++;
    }
    for (let y = 0; y < h; y++) {
      out[y * w + x] = sum / cnt;
      const remY = y - radius;
      if (remY >= 0) {
        sum -= horiz[remY * w + x];
        cnt--;
      }
      const addY = y + radius + 1;
      if (addY < h) {
        sum += horiz[addY * w + x];
        cnt++;
      }
    }
  }

  return out;
}

function computeChamferDistanceTransform(mask: Uint8Array, w: number, h: number): Float32Array {
  const INF = 1e7;
  const dist = new Float32Array(w * h);
  for (let i = 0; i < w * h; i++) {
    dist[i] = mask[i] ? 0 : INF;
  }

  // 3-4 Chamfer forward pass
  for (let y = 0; y < h; y++) {
    const row = y * w;
    for (let x = 0; x < w; x++) {
      const idx = row + x;
      let d = dist[idx];
      if (d === 0) continue;
      if (x > 0) d = Math.min(d, dist[idx - 1] + 3);
      if (y > 0) {
        d = Math.min(d, dist[idx - w] + 3);
        if (x > 0) d = Math.min(d, dist[idx - w - 1] + 4);
        if (x + 1 < w) d = Math.min(d, dist[idx - w + 1] + 4);
      }
      dist[idx] = d;
    }
  }

  // Backward pass & normalize to pixel units
  for (let y = h - 1; y >= 0; y--) {
    const row = y * w;
    for (let x = w - 1; x >= 0; x--) {
      const idx = row + x;
      let d = dist[idx];
      if (x + 1 < w) d = Math.min(d, dist[idx + 1] + 3);
      if (y + 1 < h) {
        d = Math.min(d, dist[idx + w] + 3);
        if (x + 1 < w) d = Math.min(d, dist[idx + w + 1] + 4);
        if (x > 0) d = Math.min(d, dist[idx + w - 1] + 4);
      }
      dist[idx] = d;
    }
  }

  for (let i = 0; i < w * h; i++) {
    dist[i] /= 3;
  }
  return dist;
}

function buildLineAndDistanceBuffers(
  w: number,
  h: number,
  data: Uint8ClampedArray,
  requireGreenCourt: boolean,
  customRoiBounds?: { x0: number; y0: number; x1: number; y1: number }
): FrameAnalysisBuffers | null {
  const n = w * h;
  const hArr = new Float32Array(n);
  const sArr = new Float32Array(n);
  const vArr = new Float32Array(n);
  const luma = new Float32Array(n);
  const greenMask = new Uint8Array(n);

  for (let i = 0, p = 0; i < n; i++, p += 4) {
    const r = data[p];
    const g = data[p + 1];
    const b = data[p + 2];
    const [hv, sv, vv] = rgbToHsv(r, g, b);
    hArr[i] = hv;
    sArr[i] = sv;
    vArr[i] = vv;
    luma[i] = 0.299 * r + 0.587 * g + 0.114 * b;
    if (hv >= 70 && hv <= 190 && sv >= 0.12 && vv >= 0.18) {
      greenMask[i] = 1;
    }
  }

  let roiMask: Uint8Array;
  if (requireGreenCourt) {
    // Bridge thin white/yellow court lines that otherwise slice a clean court into small boxes
    const bridgeR = Math.max(5, Math.round(w * 0.009));
    const bridgedGreen = dilateMaskSeparable(greenMask, w, h, bridgeR);
    const { component } = largestConnectedComponent(bridgedGreen, w, h);
    let greenAreaInComp = 0;
    for (let i = 0; i < n; i++) {
      if (component[i] && greenMask[i]) greenAreaInComp++;
    }
    if (greenAreaInComp < 0.08 * n) {
      return null;
    }
    const dilateR = Math.max(6, Math.round(w * 0.018));
    roiMask = dilateMaskSeparable(component, w, h, dilateR);
  } else {
    roiMask = new Uint8Array(n);
    const x0 = Math.max(0, Math.floor(customRoiBounds?.x0 ?? 0));
    const y0 = Math.max(0, Math.floor(customRoiBounds?.y0 ?? 0));
    const x1 = Math.min(w - 1, Math.ceil(customRoiBounds?.x1 ?? w - 1));
    const y1 = Math.min(h - 1, Math.ceil(customRoiBounds?.y1 ?? h - 1));
    for (let y = y0; y <= y1; y++) {
      roiMask.fill(1, y * w + x0, y * w + x1 + 1);
    }
  }

  const localMeanV = computeLocalMeanV(vArr, w, h, Math.max(4, Math.round(w * 0.008)));
  const lineMask = new Uint8Array(n);

  for (let y = 1; y < h - 1; y++) {
    const row = y * w;
    for (let x = 1; x < w - 1; x++) {
      const idx = row + x;
      if (!roiMask[idx]) continue;

      const gx =
        -luma[idx - w - 1] +
        luma[idx - w + 1] -
        2 * luma[idx - 1] +
        2 * luma[idx + 1] -
        luma[idx + w - 1] +
        luma[idx + w + 1];
      const gy =
        -luma[idx - w - 1] -
        2 * luma[idx - w] -
        luma[idx - w + 1] +
        luma[idx + w - 1] +
        2 * luma[idx + w] +
        luma[idx + w + 1];
      const edgeMag = Math.abs(gx) + Math.abs(gy);

      const hv = hArr[idx];
      const sv = sArr[idx];
      const vv = vArr[idx];
      // Exclude saturated green court floor pixels from the line mask
      const isSaturatedGreen = hv >= 72 && hv <= 188 && sv >= 0.22;
      if (isSaturatedGreen) continue;

      const isWhite = vv >= 0.54 && sv <= 0.38;
      const isYellow = hv >= 34 && hv <= 70 && sv >= 0.22 && vv >= 0.48;
      const localContrast = vv - localMeanV[idx];

      if (
        ((isWhite || isYellow) && (localContrast >= 0.055 || edgeMag >= 55)) ||
        (edgeMag >= 115 && vv >= 0.45)
      ) {
        lineMask[idx] = 1;
      }
    }
  }

  const distMap = computeChamferDistanceTransform(lineMask, w, h);
  return { w, h, lineMask, distMap, roiMask };
}

function detectLinesHough(
  lineMask: Uint8Array,
  w: number,
  h: number,
  thetaDegs: number[],
  maxLines: number,
  minVotes: number
): Line2D[] {
  const cx = w * 0.5;
  const cy = h * 0.5;
  const maxRho = Math.ceil(Math.hypot(w, h) * 0.5) + 4;
  const rhoStep = 2;
  const numRhos = Math.ceil((2 * maxRho) / rhoStep) + 1;
  const numThetas = thetaDegs.length;

  const cosT = new Float64Array(numThetas);
  const sinT = new Float64Array(numThetas);
  for (let t = 0; t < numThetas; t++) {
    const rad = (thetaDegs[t] * Math.PI) / 180;
    cosT[t] = Math.cos(rad);
    sinT[t] = Math.sin(rad);
  }

  const acc = new Int32Array(numThetas * numRhos);
  const edgeXs: number[] = [];
  const edgeYs: number[] = [];

  for (let y = 1; y < h - 1; y++) {
    const row = y * w;
    for (let x = 1; x < w - 1; x++) {
      if (!lineMask[row + x]) continue;
      edgeXs.push(x);
      edgeYs.push(y);
      const dx = x - cx;
      const dy = y - cy;
      for (let t = 0; t < numThetas; t++) {
        const rho = dx * cosT[t] + dy * sinT[t];
        const rIdx = Math.round((rho + maxRho) / rhoStep);
        if (rIdx >= 0 && rIdx < numRhos) {
          acc[t * numRhos + rIdx]++;
        }
      }
    }
  }

  if (edgeXs.length === 0) return [];

  // Collect candidate peaks with local 2D NMS
  const peaks: { t: number; r: number; votes: number }[] = [];
  for (let t = 0; t < numThetas; t++) {
    for (let r = 1; r < numRhos - 1; r++) {
      const votes = acc[t * numRhos + r];
      if (votes < minVotes) continue;
      let isPeak = true;
      for (let dt = -2; dt <= 2 && isPeak; dt++) {
        const tt = t + dt;
        if (tt < 0 || tt >= numThetas) continue;
        for (let dr = -4; dr <= 4; dr++) {
          if (dt === 0 && dr === 0) continue;
          const rr = r + dr;
          if (rr < 0 || rr >= numRhos) continue;
          if (acc[tt * numRhos + rr] > votes) {
            isPeak = false;
            break;
          }
        }
      }
      if (isPeak) {
        peaks.push({ t, r, votes });
      }
    }
  }

  peaks.sort((a, b) => b.votes - a.votes);

  const lines: Line2D[] = [];
  const dedupRhoPx = Math.max(5, Math.round(Math.min(w, h) * 0.008));

  for (const pk of peaks) {
    const nx0 = cosT[pk.t];
    const ny0 = sinT[pk.t];
    const rho0 = pk.r * rhoStep - maxRho;
    const c0 = -(nx0 * cx + ny0 * cy + rho0);

    // Refine line using Total Least Squares (PCA) on all line pixels within 3.5px
    let sumX = 0;
    let sumY = 0;
    let cnt = 0;
    const inliersX: number[] = [];
    const inliersY: number[] = [];

    for (let k = 0; k < edgeXs.length; k++) {
      const px = edgeXs[k];
      const py = edgeYs[k];
      const dist = Math.abs(nx0 * px + ny0 * py + c0);
      if (dist <= 3.5) {
        sumX += px;
        sumY += py;
        inliersX.push(px);
        inliersY.push(py);
        cnt++;
      }
    }

    if (cnt < minVotes) continue;

    const meanX = sumX / cnt;
    const meanY = sumY / cnt;
    let sxx = 0;
    let sxy = 0;
    let syy = 0;
    for (let k = 0; k < cnt; k++) {
      const dx = inliersX[k] - meanX;
      const dy = inliersY[k] - meanY;
      sxx += dx * dx;
      sxy += dx * dy;
      syy += dy * dy;
    }

    // Eigenvector of smaller eigenvalue of 2x2 covariance gives refined normal (nx, ny)
    const diff = sxx - syy;
    const disc = Math.sqrt(diff * diff + 4 * sxy * sxy);
    const minEig = 0.5 * (sxx + syy - disc);
    let nx = sxy;
    let ny = minEig - sxx;
    if (Math.hypot(nx, ny) < 1e-8) {
      nx = minEig - syy;
      ny = sxy;
    }
    const nLen = Math.hypot(nx, ny);
    if (nLen < 1e-8) {
      nx = nx0;
      ny = ny0;
    } else {
      nx /= nLen;
      ny /= nLen;
      // Guard against PCA drifting off the Hough angle band
      if (Math.abs(nx * nx0 + ny * ny0) < Math.cos((12 * Math.PI) / 180)) {
        nx = nx0;
        ny = ny0;
      }
    }
    // Canonical sign for deduplication
    if (nx < 0 || (Math.abs(nx) < 1e-6 && ny < 0)) {
      nx = -nx;
      ny = -ny;
    }
    const c = -(nx * meanX + ny * meanY);

    // Deduplicate against already accepted lines
    let isDup = false;
    for (const existing of lines) {
      const dot = Math.abs(nx * existing.nx + ny * existing.ny);
      const angleDiffDeg = (Math.acos(Math.min(1, dot)) * 180) / Math.PI;
      if (angleDiffDeg < 4.5) {
        const dCenter = Math.abs(
          Math.abs(nx * cx + ny * cy + c) -
            Math.abs(existing.nx * cx + existing.ny * cy + existing.c)
        );
        const signedDiff = Math.abs(
          (nx * cx + ny * cy + c) -
            (nx * existing.nx + ny * existing.ny >= 0 ? 1 : -1) *
              (existing.nx * cx + existing.ny * cy + existing.c)
        );
        if (Math.min(dCenter, signedDiff) < dedupRhoPx) {
          isDup = true;
          break;
        }
      }
    }

    if (!isDup) {
      lines.push({ nx, ny, c, strength: cnt });
      if (lines.length >= maxLines) break;
    }
  }

  return lines;
}

function intersectLines(l1: Line2D, l2: Line2D): [number, number] | null {
  const det = l1.nx * l2.ny - l1.ny * l2.nx;
  if (Math.abs(det) < 1e-5) return null;
  const x = (l1.ny * l2.c - l2.ny * l1.c) / det;
  const y = (l2.nx * l1.c - l1.nx * l2.c) / det;
  if (!Number.isFinite(x) || !Number.isFinite(y)) return null;
  return [x, y];
}

function isConvexClockwiseQuad(quad: readonly [number, number][]): boolean {
  if (quad.length !== 4) return false;
  let pos = 0;
  let neg = 0;
  for (let i = 0; i < 4; i++) {
    const a = quad[i];
    const b = quad[(i + 1) % 4];
    const c = quad[(i + 2) % 4];
    const cross = (b[0] - a[0]) * (c[1] - b[1]) - (b[1] - a[1]) * (c[0] - b[0]);
    if (cross > 1e-6) pos++;
    else if (cross < -1e-6) neg++;
    else return false;
  }
  return pos === 4 || neg === 4;
}

function quadArea(quad: readonly [number, number][]): number {
  let area = 0;
  for (let i = 0; i < 4; i++) {
    const [x1, y1] = quad[i];
    const [x2, y2] = quad[(i + 1) % 4];
    area += x1 * y2 - x2 * y1;
  }
  return 0.5 * Math.abs(area);
}

/**
 * Evaluate how well a courtMeters -> imageNorm homography aligns all 13 BWF court
 * segments + horizontal line spacing against the frame's Chamfer line distance map.
 */
function scoreHomographyAlignment(
  H_courtToImg: readonly number[],
  distMap: Float32Array,
  w: number,
  h: number
): number {
  const sigma = Math.max(4.0, 0.007 * w);
  const invTwoSigmaSq = 1 / (2 * sigma * sigma);
  const hitTolPx = Math.max(5.0, 0.01 * w);
  const samplesPerSeg = 14;

  let weightedAlign = 0;
  let weightedHits = 0;
  let visibleWeightSum = 0;
  let visibleCount = 0;

  for (const seg of COURT_WIREFRAME_SEGMENTS) {
    const segWeight = seg.isNet ? 0.35 : 1.0;
    for (let s = 0; s < samplesPerSeg; s++) {
      const t = s / (samplesPerSeg - 1);
      const mx = seg.x1 + t * (seg.x2 - seg.x1);
      const my = seg.y1 + t * (seg.y2 - seg.y1);
      const proj = projectPoint(H_courtToImg, mx, my);
      if (!proj) continue;
      const px = proj[0] * w;
      const py = proj[1] * h;
      if (px < 1 || px >= w - 1 || py < 1 || py >= h - 1) continue;

      const d = distMap[Math.round(py) * w + Math.round(px)];
      const align = Math.exp(-(d * d) * invTwoSigmaSq);
      weightedAlign += segWeight * align;
      if (d <= hitTolPx) {
        weightedHits += segWeight;
      }
      visibleWeightSum += segWeight;
      visibleCount++;
    }
  }

  if (visibleCount < 50 || visibleWeightSum <= 1e-6) return 0;

  const meanAlign = weightedAlign / visibleWeightSum;
  const coverage = weightedHits / visibleWeightSum;

  // Horizontal line pattern match across BWF court lines
  let visibleHoriz = 0;
  let matchedHoriz = 0;
  for (const hy of HORIZONTAL_BWF_YS) {
    let segSum = 0;
    let segVis = 0;
    for (let s = 0; s < 10; s++) {
      const mx = (s / 9) * COURT_WIDTH_M;
      const proj = projectPoint(H_courtToImg, mx, hy);
      if (!proj) continue;
      const px = proj[0] * w;
      const py = proj[1] * h;
      if (px < 1 || px >= w - 1 || py < 1 || py >= h - 1) continue;
      const d = distMap[Math.round(py) * w + Math.round(px)];
      segSum += Math.exp(-(d * d) * invTwoSigmaSq);
      segVis++;
    }
    if (segVis >= 4) {
      visibleHoriz++;
      if (segSum / segVis >= 0.35) matchedHoriz++;
    }
  }

  const horizScore = visibleHoriz > 0 ? matchedHoriz / visibleHoriz : 0;
  const visibleFraction = Math.min(1, visibleCount / (COURT_WIREFRAME_SEGMENTS.length * samplesPerSeg));
  return 0.50 * meanAlign + 0.22 * coverage + 0.18 * horizScore + 0.10 * visibleFraction;
}

/**
 * Pure pixel-buffer entry point for BWF line-alignment court detection.
 * Used both by `autoDetectCourtCorners` (after Canvas 2D downscale) and unit probes.
 */
export function autoDetectCourtCornersFromRgba(
  w: number,
  h: number,
  data: Uint8ClampedArray
): AutoDetectCourtResult | null {
  if (w <= 0 || h <= 0 || data.length < w * h * 4) return null;

  const buffers = buildLineAndDistanceBuffers(w, h, data, true);
  if (!buffers) return null;

  // Horizontal lines: line angle |alpha| <= 16 deg -> normal theta in [74..106]
  const horizThetas: number[] = [];
  for (let a = 74; a <= 106; a++) horizThetas.push(a);

  // Side lines: line angle 45..135 deg -> normal theta in [-45..45]
  const sideThetas: number[] = [];
  for (let a = -45; a <= 45; a++) sideThetas.push(a);

  const minHorizVotes = Math.max(24, Math.round(w * 0.04));
  const minSideVotes = Math.max(24, Math.round(h * 0.05));

  const horizLines = detectLinesHough(buffers.lineMask, w, h, horizThetas, 10, minHorizVotes);
  const sideLines = detectLinesHough(buffers.lineMask, w, h, sideThetas, 12, minSideVotes);

  if (horizLines.length < 2 || sideLines.length < 2) {
    return null;
  }

  // Sort horizontal lines top -> bottom at frame center x = w / 2 (preserving denominator sign)
  const yAtCenter = (l: Line2D) => {
    const denom = Math.abs(l.ny) > 1e-5 ? l.ny : l.ny >= 0 ? 1e-5 : -1e-5;
    return -(l.nx * (w * 0.5) + l.c) / denom;
  };
  const xAtMid = (l: Line2D) => {
    const denom = Math.abs(l.nx) > 1e-5 ? l.nx : l.nx >= 0 ? 1e-5 : -1e-5;
    return -(l.ny * (h * 0.55) + l.c) / denom;
  };

  const sortedHoriz = [...horizLines]
    .filter((l) => {
      const yc = yAtCenter(l);
      return Number.isFinite(yc) && yc >= -0.1 * h && yc <= 1.1 * h;
    })
    .sort((a, b) => yAtCenter(a) - yAtCenter(b));
  const sortedSides = [...sideLines]
    .filter((l) => {
      const xm = xAtMid(l);
      return Number.isFinite(xm) && xm >= -0.1 * w && xm <= 1.1 * w;
    })
    .sort((a, b) => xAtMid(a) - xAtMid(b));

  if (sortedHoriz.length < 2 || sortedSides.length < 2) {
    return null;
  }

  const candidatePresets: ("full_doubles" | "cropped_near_doubles")[] = [
    "full_doubles",
    "cropped_near_doubles",
  ];

  let bestRank = 0;
  let bestScore = 0;
  let bestQuad: [number, number][] | null = null;
  let bestPreset: "full_doubles" | "cropped_near_doubles" = "full_doubles";

  for (let hi = 0; hi < sortedHoriz.length - 1; hi++) {
    const topLine = sortedHoriz[hi];
    for (let hj = hi + 1; hj < sortedHoriz.length; hj++) {
      const botLine = sortedHoriz[hj];
      if (yAtCenter(botLine) - yAtCenter(topLine) < 0.14 * h) continue;

      for (let si = 0; si < sortedSides.length - 1; si++) {
        const leftLine = sortedSides[si];
        for (let sj = si + 1; sj < sortedSides.length; sj++) {
          const rightLine = sortedSides[sj];
          if (xAtMid(rightLine) - xAtMid(leftLine) < 0.16 * w) continue;

          const tlPx = intersectLines(topLine, leftLine);
          const trPx = intersectLines(topLine, rightLine);
          const brPx = intersectLines(botLine, rightLine);
          const blPx = intersectLines(botLine, leftLine);
          if (!tlPx || !trPx || !brPx || !blPx) continue;

          const quad: [number, number][] = [
            [Number((tlPx[0] / w).toFixed(4)), Number((tlPx[1] / h).toFixed(4))],
            [Number((trPx[0] / w).toFixed(4)), Number((trPx[1] / h).toFixed(4))],
            [Number((brPx[0] / w).toFixed(4)), Number((brPx[1] / h).toFixed(4))],
            [Number((blPx[0] / w).toFixed(4)), Number((blPx[1] / h).toFixed(4))],
          ];

          const inBounds = quad.every(
            ([nx, ny]) => nx >= 0 && nx <= 1 && ny >= 0 && ny <= 1
          );
          if (!inBounds) continue;
          if (!isConvexClockwiseQuad(quad)) continue;
          if (quadArea(quad) < 0.1) continue;

          const topW = Math.hypot(quad[1][0] - quad[0][0], quad[1][1] - quad[0][1]);
          const botW = Math.hypot(quad[2][0] - quad[3][0], quad[2][1] - quad[3][1]);
          if (topW < 0.12 || botW < 0.22) continue;
          const widthRatio = topW / botW;
          if (widthRatio < 0.36 || widthRatio > 0.94) continue;

          // Reject collapsed triangle-like quads with near-zero side edge height
          const leftH = Math.hypot(quad[3][0] - quad[0][0], quad[3][1] - quad[0][1]);
          const rightH = Math.hypot(quad[2][0] - quad[1][0], quad[2][1] - quad[1][1]);
          if (leftH < 0.08 || rightH < 0.08) continue;
          if (Math.min(leftH, rightH) / Math.max(leftH, rightH) < 0.4) continue;

          for (const presetId of candidatePresets) {
            const dstMeters = CALIBRATION_PRESETS[presetId].dstMeters;
            const H = computeHomography(dstMeters, quad);
            if (!H) continue;
            const score = scoreHomographyAlignment(H, buffers.distMap, w, h);
            // Prefer full_doubles over a sub-box cropped_near_doubles match when both align well
            const rank = score + (presetId === "full_doubles" ? 0.03 : 0);
            if (rank <= bestRank) continue;

            if (validateHomography(quad, dstMeters).valid) {
              bestRank = rank;
              bestScore = score;
              bestQuad = quad;
              bestPreset = presetId;
            }
          }
        }
      }
    }
  }

  if (!bestQuad || bestScore < 0.32) {
    return null;
  }

  const pct = Math.round(Math.min(99, bestScore * 100));
  const presetLabel = CALIBRATION_PRESETS[bestPreset].shortLabel;
  return {
    corners: bestQuad,
    preset: bestPreset,
    score: bestScore,
    message: `Auto-detected ${presetLabel} court (${pct}% line match). Drag any handle if fine-tuning is needed.`,
  };
}

/**
 * Pure TypeScript / Canvas 2D port of Good-Badminton's BWF line-alignment court detector.
 * Reads directly from a clean HTMLImageElement / HTMLCanvasElement (never from an overlay canvas).
 */
export function autoDetectCourtCorners(
  image: HTMLImageElement | HTMLCanvasElement
): AutoDetectCourtResult | null {
  const downscaled = extractDownscaledImageData(image, 960);
  if (!downscaled) return null;
  return autoDetectCourtCornersFromRgba(downscaled.w, downscaled.h, downscaled.data);
}

/**
 * Local coordinate-descent refinement within +-2.5% around the current calibration
 * corners, maximizing the BWF line-alignment score across all 13 court segments.
 */
export function snapCornersToLines(
  image: HTMLImageElement | HTMLCanvasElement,
  corners: readonly [number, number][],
  dstMeters: readonly [number, number][]
): SnapCornersResult | null {
  if (corners.length < 4 || corners.length !== dstMeters.length) return null;

  const downscaled = extractDownscaledImageData(image, 960);
  if (!downscaled) return null;
  const { w, h, data } = downscaled;

  const xs = corners.map((c) => c[0] * w);
  const ys = corners.map((c) => c[1] * h);
  const padX = Math.max(24, w * 0.08);
  const padY = Math.max(24, h * 0.08);
  const buffers = buildLineAndDistanceBuffers(w, h, data, false, {
    x0: Math.min(...xs) - padX,
    y0: Math.min(...ys) - padY,
    x1: Math.max(...xs) + padX,
    y1: Math.max(...ys) + padY,
  });
  if (!buffers) return null;

  const H0 = computeHomography(dstMeters, corners);
  if (!H0) return null;
  const scoreBefore = scoreHomographyAlignment(H0, buffers.distMap, w, h);

  const orig = corners.map(([nx, ny]) => [nx, ny] as [number, number]);
  const current = corners.map(([nx, ny]) => [nx, ny] as [number, number]);
  let currentScore = scoreBefore;
  const maxRadius = 0.025;
  const steps = [0.012, 0.006, 0.0025, 0.001];
  const dirs = [
    [-1, 0],
    [1, 0],
    [0, -1],
    [0, 1],
    [-1, -1],
    [1, -1],
    [-1, 1],
    [1, 1],
  ];

  for (const step of steps) {
    for (let pass = 0; pass < 2; pass++) {
      let changed = false;
      for (let i = 0; i < current.length; i++) {
        const [bx, by] = current[i];
        const [ox, oy] = orig[i];
        let bestX = bx;
        let bestY = by;

        for (const [dx, dy] of dirs) {
          const cx = Math.min(1, Math.max(0, bx + dx * step));
          const cy = Math.min(1, Math.max(0, by + dy * step));
          if (Math.abs(cx - ox) > maxRadius || Math.abs(cy - oy) > maxRadius) continue;

          const cand = current.map((pt, idx) =>
            idx === i ? ([Number(cx.toFixed(4)), Number(cy.toFixed(4))] as [number, number]) : pt
          );
          const Hcand = computeHomography(dstMeters, cand);
          if (!Hcand) continue;
          const sc = scoreHomographyAlignment(Hcand, buffers.distMap, w, h);
          if (sc > currentScore + 1e-4 && validateHomography(cand, dstMeters).valid) {
            currentScore = sc;
            bestX = cand[i][0];
            bestY = cand[i][1];
            changed = true;
          }
        }
        current[i] = [bestX, bestY];
      }
      if (!changed) break;
    }
  }

  return {
    corners: current,
    scoreBefore,
    scoreAfter: currentScore,
    improved: currentScore > scoreBefore + 1e-3,
  };
}
