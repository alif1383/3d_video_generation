import type { AlignmentOffset, PixelBuffer, Rect } from '../core/types.js';
import { assertValidPixelBuffer } from './gridDetect.js';

export interface FrameAlignmentOptions {
  /** Maximum horizontal/vertical translation search radius in pixels (default: 16). */
  maxShiftPx?: number;
}

interface FeaturePlane {
  width: number;
  height: number;
  luma: Float32Array;
  gx: Float32Array;
  gy: Float32Array;
}

const DEFAULT_MAX_SHIFT_PX = 16;
const MIN_ROI_DIM = 8;
const COARSE_TRIGGER_OPS = 8_000_000;
const COARSE_TARGET_MAX_DIM = 144;
const EPS_ENERGY = 1e-6;

function clamp(v: number, min: number, max: number): number {
  return v < min ? min : v > max ? max : v;
}

function normalizeZero(v: number): number {
  return v === 0 ? 0 : v;
}

/**
 * Sample a single RGBA pixel with bilinear interpolation and edge-clamped coordinates.
 */
function sampleBilinearClamped(
  src: Uint8ClampedArray,
  srcW: number,
  srcH: number,
  sx: number,
  sy: number,
  dst: Uint8ClampedArray,
  dstIdx: number,
): void {
  const cx = clamp(sx, 0, srcW - 1);
  const cy = clamp(sy, 0, srcH - 1);

  const x0 = Math.floor(cx);
  const y0 = Math.floor(cy);
  const x1 = x0 + 1 < srcW ? x0 + 1 : x0;
  const y1 = y0 + 1 < srcH ? y0 + 1 : y0;

  const fx = cx - x0;
  const fy = cy - y0;
  const w00 = (1 - fx) * (1 - fy);
  const w10 = fx * (1 - fy);
  const w01 = (1 - fx) * fy;
  const w11 = fx * fy;

  const i00 = (y0 * srcW + x0) * 4;
  const i10 = (y0 * srcW + x1) * 4;
  const i01 = (y1 * srcW + x0) * 4;
  const i11 = (y1 * srcW + x1) * 4;

  dst[dstIdx] = Math.round(
    src[i00] * w00 + src[i10] * w10 + src[i01] * w01 + src[i11] * w11,
  );
  dst[dstIdx + 1] = Math.round(
    src[i00 + 1] * w00 + src[i10 + 1] * w10 + src[i01 + 1] * w01 + src[i11 + 1] * w11,
  );
  dst[dstIdx + 2] = Math.round(
    src[i00 + 2] * w00 + src[i10 + 2] * w10 + src[i01 + 2] * w01 + src[i11 + 2] * w11,
  );
  dst[dstIdx + 3] = Math.round(
    src[i00 + 3] * w00 + src[i10 + 3] * w10 + src[i01 + 3] * w01 + src[i11 + 3] * w11,
  );
}

/**
 * Crop `rect` from `source` and resize to `(targetWidth, targetHeight)` via bilinear interpolation
 * with edge clamping. When source rect coordinates are exact integers matching target size and inside
 * bounds, performs an exact zero-blur pixel copy.
 */
export function cropAndResizeCell(
  source: PixelBuffer,
  rect: Rect,
  targetWidth?: number,
  targetHeight?: number,
): PixelBuffer {
  assertValidPixelBuffer(source, 'source');
  if (!Number.isFinite(rect.width) || rect.width <= 0 || !Number.isFinite(rect.height) || rect.height <= 0) {
    throw new RangeError(`rect must have positive width and height, received ${rect.width}x${rect.height}`);
  }

  const outW = targetWidth !== undefined ? Math.round(targetWidth) : Math.max(1, Math.round(rect.width));
  const outH = targetHeight !== undefined ? Math.round(targetHeight) : Math.max(1, Math.round(rect.height));
  if (!Number.isInteger(outW) || outW <= 0 || !Number.isInteger(outH) || outH <= 0) {
    throw new RangeError(`target dimensions must be positive integers, received ${outW}x${outH}`);
  }

  const out = new Uint8ClampedArray(outW * outH * 4);

  // Fast bit-exact integer copy path
  if (
    Number.isInteger(rect.x) &&
    Number.isInteger(rect.y) &&
    Number.isInteger(rect.width) &&
    Number.isInteger(rect.height) &&
    outW === rect.width &&
    outH === rect.height &&
    rect.x >= 0 &&
    rect.y >= 0 &&
    rect.x + rect.width <= source.width &&
    rect.y + rect.height <= source.height
  ) {
    const rowBytes = outW * 4;
    for (let y = 0; y < outH; y++) {
      const srcOff = ((rect.y + y) * source.width + rect.x) * 4;
      const dstOff = y * rowBytes;
      out.set(source.data.subarray(srcOff, srcOff + rowBytes), dstOff);
    }
    return { width: outW, height: outH, data: out };
  }

  const scaleX = rect.width / outW;
  const scaleY = rect.height / outH;

  for (let y = 0; y < outH; y++) {
    const sy = outH === 1 ? rect.y + (rect.height - 1) * 0.5 : rect.y + (y + 0.5) * scaleY - 0.5;
    for (let x = 0; x < outW; x++) {
      const sx = outW === 1 ? rect.x + (rect.width - 1) * 0.5 : rect.x + (x + 0.5) * scaleX - 0.5;
      sampleBilinearClamped(source.data, source.width, source.height, sx, sy, out, (y * outW + x) * 4);
    }
  }

  return { width: outW, height: outH, data: out };
}

/**
 * Translate a `PixelBuffer` by `(dx, dy)` pixels using bilinear interpolation with edge clamping.
 * Content originally at `(x, y)` moves to `(x + dx, y + dy)`.
 * Zero-shift returns an exact copy with no interpolation blur.
 */
export function translateBuffer(source: PixelBuffer, dx: number, dy: number): PixelBuffer {
  assertValidPixelBuffer(source, 'source');
  if (!Number.isFinite(dx) || !Number.isFinite(dy)) {
    throw new RangeError(`dx and dy must be finite numbers, received (${String(dx)}, ${String(dy)})`);
  }

  const { width, height, data } = source;
  if (Math.abs(dx) < 1e-9 && Math.abs(dy) < 1e-9) {
    return { width, height, data: new Uint8ClampedArray(data) };
  }

  const out = new Uint8ClampedArray(width * height * 4);

  // Integer shift fast path (exact edge-clamped copy, zero bilinear softening)
  if (Math.abs(dx - Math.round(dx)) < 1e-9 && Math.abs(dy - Math.round(dy)) < 1e-9) {
    const ix = Math.round(dx);
    const iy = Math.round(dy);
    for (let y = 0; y < height; y++) {
      const sy = clamp(y - iy, 0, height - 1);
      const srcRowOff = sy * width * 4;
      const dstRowOff = y * width * 4;
      for (let x = 0; x < width; x++) {
        const sx = clamp(x - ix, 0, width - 1);
        const sIdx = srcRowOff + sx * 4;
        const dIdx = dstRowOff + x * 4;
        out[dIdx] = data[sIdx];
        out[dIdx + 1] = data[sIdx + 1];
        out[dIdx + 2] = data[sIdx + 2];
        out[dIdx + 3] = data[sIdx + 3];
      }
    }
    return { width, height, data: out };
  }

  for (let y = 0; y < height; y++) {
    const sy = y - dy;
    for (let x = 0; x < width; x++) {
      const sx = x - dx;
      sampleBilinearClamped(data, width, height, sx, sy, out, (y * width + x) * 4);
    }
  }

  return { width, height, data: out };
}

function buildFeaturePlane(buffer: PixelBuffer): FeaturePlane {
  const { width, height, data } = buffer;
  const n = width * height;
  const luma = new Float32Array(n);
  for (let i = 0; i < n; i++) {
    const o = i * 4;
    luma[i] = 0.299 * data[o] + 0.587 * data[o + 1] + 0.114 * data[o + 2];
  }

  const gx = new Float32Array(n);
  const gy = new Float32Array(n);

  for (let y = 1; y < height - 1; y++) {
    const rowPrev = (y - 1) * width;
    const rowCurr = y * width;
    const rowNext = (y + 1) * width;
    for (let x = 1; x < width - 1; x++) {
      const tl = luma[rowPrev + x - 1];
      const tc = luma[rowPrev + x];
      const tr = luma[rowPrev + x + 1];
      const ml = luma[rowCurr + x - 1];
      const mr = luma[rowCurr + x + 1];
      const bl = luma[rowNext + x - 1];
      const bc = luma[rowNext + x];
      const br = luma[rowNext + x + 1];

      gx[rowCurr + x] = (-tl + tr - 2 * ml + 2 * mr - bl + br) * 0.25;
      gy[rowCurr + x] = (-tl - 2 * tc - tr + bl + 2 * bc + br) * 0.25;
    }
  }

  return { width, height, luma, gx, gy };
}

interface RefRoiStats {
  x0: number;
  y0: number;
  x1: number;
  y1: number;
  count: number;
  meanLuma: number;
  varLumaSum: number;
  gradEnergySum: number;
}

function precomputeRefRoiStats(ref: FeaturePlane, padX: number, padY: number): RefRoiStats {
  const x0 = padX;
  const y0 = padY;
  const x1 = ref.width - padX;
  const y1 = ref.height - padY;
  const count = Math.max(0, x1 - x0) * Math.max(0, y1 - y0);

  let sumL = 0;
  let gradEnergySum = 0;
  for (let y = y0; y < y1; y++) {
    const row = y * ref.width;
    for (let x = x0; x < x1; x++) {
      const i = row + x;
      sumL += ref.luma[i];
      const gx = ref.gx[i];
      const gy = ref.gy[i];
      gradEnergySum += gx * gx + gy * gy;
    }
  }

  const meanLuma = count > 0 ? sumL / count : 0;
  let varLumaSum = 0;
  for (let y = y0; y < y1; y++) {
    const row = y * ref.width;
    for (let x = x0; x < x1; x++) {
      const dl = ref.luma[row + x] - meanLuma;
      varLumaSum += dl * dl;
    }
  }

  return { x0, y0, x1, y1, count, meanLuma, varLumaSum, gradEnergySum };
}

/**
 * Evaluate combined 2D gradient + zero-mean luma Normalized Cross-Correlation at integer shift (dx, dy),
 * where translating `target` by `(dx, dy)` samples `target(x - dx, y - dy)` to match `ref(x, y)`.
 */
function evaluateShiftNcc(
  ref: FeaturePlane,
  tgt: FeaturePlane,
  roi: RefRoiStats,
  dx: number,
  dy: number,
): number {
  const { x0, y0, x1, y1, count, meanLuma: refMeanL, varLumaSum: refVarL, gradEnergySum: refGradE } = roi;
  if (count <= 0) {
    return 0;
  }

  const refHasLuma = refVarL > EPS_ENERGY;
  const refHasGrad = refGradE > EPS_ENERGY;
  if (!refHasLuma && !refHasGrad) {
    return 1;
  }

  const w = ref.width;

  // Pass 1 for target ROI mean luma and simultaneous gradient dot product / energy
  let tgtSumL = 0;
  let gradDot = 0;
  let tgtGradE = 0;

  for (let y = y0; y < y1; y++) {
    const rRow = y * w;
    const tRow = (y - dy) * w;
    for (let x = x0; x < x1; x++) {
      const ri = rRow + x;
      const ti = tRow + (x - dx);
      tgtSumL += tgt.luma[ti];
      const tgx = tgt.gx[ti];
      const tgy = tgt.gy[ti];
      gradDot += ref.gx[ri] * tgx + ref.gy[ri] * tgy;
      tgtGradE += tgx * tgx + tgy * tgy;
    }
  }

  const tgtMeanL = tgtSumL / count;

  let lumaDot = 0;
  let tgtVarL = 0;
  for (let y = y0; y < y1; y++) {
    const rRow = y * w;
    const tRow = (y - dy) * w;
    for (let x = x0; x < x1; x++) {
      const ri = rRow + x;
      const ti = tRow + (x - dx);
      const rl = ref.luma[ri] - refMeanL;
      const tl = tgt.luma[ti] - tgtMeanL;
      lumaDot += rl * tl;
      tgtVarL += tl * tl;
    }
  }

  const gradActive = refHasGrad && tgtGradE > EPS_ENERGY;
  const lumaActive = refHasLuma && tgtVarL > EPS_ENERGY;

  if (!gradActive && !lumaActive) {
    return 0;
  }

  const nccGrad = gradActive ? clamp(gradDot / Math.sqrt(refGradE * tgtGradE), -1, 1) : 0;
  const nccLuma = lumaActive ? clamp(lumaDot / Math.sqrt(refVarL * tgtVarL), -1, 1) : 0;

  if (gradActive && lumaActive) {
    return 0.65 * nccGrad + 0.35 * nccLuma;
  }
  return gradActive ? nccGrad : nccLuma;
}

function parabolicSubpixelOffset1D(sMinus: number, sCenter: number, sPlus: number): number {
  const denom = sMinus - 2 * sCenter + sPlus;
  if (denom >= -1e-9) {
    return 0;
  }
  const delta = (0.5 * (sMinus - sPlus)) / denom;
  return clamp(delta, -0.5, 0.5);
}

/**
 * Fit a coupled 2D quadratic surface `f(u,v) = c0 + a*u + b*v + c*u^2 + d*u*v + e*v^2`
 * over the 3x3 NCC neighborhood around `(bestDx, bestDy)` via exact orthogonal least squares,
 * recovering sub-pixel peaks accurately even on strongly diagonal image edges.
 */
function parabolicSubpixelOffset2D(
  scores: Float64Array,
  spanX: number,
  col: number,
  row: number,
): [number, number] | null {
  const sMM = scores[(row - 1) * spanX + (col - 1)];
  const s0M = scores[(row - 1) * spanX + col];
  const sPM = scores[(row - 1) * spanX + (col + 1)];
  const sM0 = scores[row * spanX + (col - 1)];
  const s00 = scores[row * spanX + col];
  const sP0 = scores[row * spanX + (col + 1)];
  const sMP = scores[(row + 1) * spanX + (col - 1)];
  const s0P = scores[(row + 1) * spanX + col];
  const sPP = scores[(row + 1) * spanX + (col + 1)];

  const a = (sPM + sP0 + sPP - (sMM + sM0 + sMP)) / 6;
  const b = (sMP + s0P + sPP - (sMM + s0M + sPM)) / 6;
  const c = (sMM + sM0 + sMP + (sPM + sP0 + sPP) - 2 * (s0M + s00 + s0P)) / 6;
  const e = (sMM + s0M + sPM + (sMP + s0P + sPP) - 2 * (sM0 + s00 + sP0)) / 6;
  const d = (sPP - sPM - sMP + sMM) / 4;

  // Require strictly negative-definite 2D Hessian for a true concave maximum
  const det = 4 * c * e - d * d;
  if (c >= -1e-9 || e >= -1e-9 || det <= 1e-12) {
    return null;
  }

  const subDx = (-2 * e * a + d * b) / det;
  const subDy = (d * a - 2 * c * b) / det;

  // Reject ill-conditioned ridge solves whose stationary point falls outside the 3x3 stencil
  if (!Number.isFinite(subDx) || !Number.isFinite(subDy) || Math.abs(subDx) > 1.25 || Math.abs(subDy) > 1.25) {
    return null;
  }

  return [clamp(subDx, -1.0, 1.0), clamp(subDy, -1.0, 1.0)];
}

function searchWindowAndRefine(
  ref: FeaturePlane,
  tgt: FeaturePlane,
  roi: RefRoiStats,
  minDx: number,
  maxDx: number,
  minDy: number,
  maxDy: number,
): AlignmentOffset {
  const spanX = maxDx - minDx + 1;
  const spanY = maxDy - minDy + 1;
  const scores = new Float64Array(spanX * spanY);

  let bestScore = -Infinity;
  let bestDx = 0;
  let bestDy = 0;

  for (let dy = minDy; dy <= maxDy; dy++) {
    const rowOff = (dy - minDy) * spanX;
    for (let dx = minDx; dx <= maxDx; dx++) {
      const score = evaluateShiftNcc(ref, tgt, roi, dx, dy);
      scores[rowOff + (dx - minDx)] = score;
      if (
        score > bestScore + 1e-12 ||
        (Math.abs(score - bestScore) <= 1e-12 &&
          dx * dx + dy * dy < bestDx * bestDx + bestDy * bestDy)
      ) {
        bestScore = score;
        bestDx = dx;
        bestDy = dy;
      }
    }
  }

  // Exact integer correlation ceiling (e.g. identical frames or exact integer shift):
  // skip sub-pixel perturbation so ROI boundary asymmetry cannot introduce micro-drift.
  if (bestScore >= 1 - 1e-6) {
    return {
      dx: normalizeZero(bestDx),
      dy: normalizeZero(bestDy),
      score: clamp(bestScore, -1, 1),
    };
  }

  let subDx = 0;
  let subDy = 0;
  const hasInteriorX = bestDx > minDx && bestDx < maxDx;
  const hasInteriorY = bestDy > minDy && bestDy < maxDy;

  let refined2D: [number, number] | null = null;
  if (hasInteriorX && hasInteriorY) {
    refined2D = parabolicSubpixelOffset2D(scores, spanX, bestDx - minDx, bestDy - minDy);
  }

  if (refined2D !== null) {
    subDx = refined2D[0];
    subDy = refined2D[1];
  } else {
    if (hasInteriorX) {
      const rowOff = (bestDy - minDy) * spanX;
      const sMinus = scores[rowOff + (bestDx - 1 - minDx)];
      const sCenter = scores[rowOff + (bestDx - minDx)];
      const sPlus = scores[rowOff + (bestDx + 1 - minDx)];
      subDx = parabolicSubpixelOffset1D(sMinus, sCenter, sPlus);
    }

    if (hasInteriorY) {
      const colOff = bestDx - minDx;
      const sMinus = scores[(bestDy - 1 - minDy) * spanX + colOff];
      const sCenter = scores[(bestDy - minDy) * spanX + colOff];
      const sPlus = scores[(bestDy + 1 - minDy) * spanX + colOff];
      subDy = parabolicSubpixelOffset1D(sMinus, sCenter, sPlus);
    }
  }

  return {
    dx: normalizeZero(clamp(bestDx + subDx, minDx, maxDx)),
    dy: normalizeZero(clamp(bestDy + subDy, minDy, maxDy)),
    score: clamp(bestScore, -1, 1),
  };
}

function downsampleAreaBox(src: PixelBuffer, outW: number, outH: number): PixelBuffer {
  const out = new Uint8ClampedArray(outW * outH * 4);
  const scaleX = src.width / outW;
  const scaleY = src.height / outH;

  for (let y = 0; y < outH; y++) {
    const sy0 = Math.floor(y * scaleY);
    const sy1 = Math.max(sy0 + 1, Math.min(src.height, Math.ceil((y + 1) * scaleY)));
    for (let x = 0; x < outW; x++) {
      const sx0 = Math.floor(x * scaleX);
      const sx1 = Math.max(sx0 + 1, Math.min(src.width, Math.ceil((x + 1) * scaleX)));

      let r = 0;
      let g = 0;
      let b = 0;
      let a = 0;
      let n = 0;
      for (let sy = sy0; sy < sy1; sy++) {
        const row = sy * src.width * 4;
        for (let sx = sx0; sx < sx1; sx++) {
          const i = row + sx * 4;
          r += src.data[i];
          g += src.data[i + 1];
          b += src.data[i + 2];
          a += src.data[i + 3];
          n++;
        }
      }
      const d = (y * outW + x) * 4;
      out[d] = Math.round(r / n);
      out[d + 1] = Math.round(g / n);
      out[d + 2] = Math.round(b / n);
      out[d + 3] = Math.round(a / n);
    }
  }

  return { width: outW, height: outH, data: out };
}

/**
 * Compute the 2D sub-pixel translation `(dx, dy)` that aligns `target` onto `reference`
 * using 2D Sobel gradient + zero-mean luma Normalized Cross-Correlation with parabolic
 * sub-pixel peak refinement.
 *
 * Applying `translateBuffer(target, offset.dx, offset.dy)` aligns `target` to `reference`.
 */
export function computeFrameAlignment(
  reference: PixelBuffer,
  target: PixelBuffer,
  options?: FrameAlignmentOptions,
): AlignmentOffset {
  assertValidPixelBuffer(reference, 'reference');
  assertValidPixelBuffer(target, 'target');

  const requestedMaxShift = options?.maxShiftPx ?? DEFAULT_MAX_SHIFT_PX;
  if (!Number.isFinite(requestedMaxShift) || requestedMaxShift < 0) {
    throw new RangeError(`maxShiftPx must be a non-negative finite number, received ${String(requestedMaxShift)}`);
  }

  // Normalize target dimensions to reference if they differ
  const alignedTarget =
    target.width === reference.width && target.height === reference.height
      ? target
      : cropAndResizeCell(
          target,
          { x: 0, y: 0, width: target.width, height: target.height },
          reference.width,
          reference.height,
        );

  const w = reference.width;
  const h = reference.height;

  // Compute safe search radius leaving at least MIN_ROI_DIM + 2px Sobel border
  const maxSafeX = Math.max(0, Math.floor((w - MIN_ROI_DIM - 2) / 2));
  const maxSafeY = Math.max(0, Math.floor((h - MIN_ROI_DIM - 2) / 2));
  const maxShiftX = Math.min(Math.floor(requestedMaxShift), maxSafeX);
  const maxShiftY = Math.min(Math.floor(requestedMaxShift), maxSafeY);

  if (maxShiftX <= 0 && maxShiftY <= 0) {
    return { dx: 0, dy: 0, score: 1 };
  }

  const refPlane = buildFeaturePlane(reference);
  const tgtPlane = buildFeaturePlane(alignedTarget);
  const padX = maxShiftX + 1;
  const padY = maxShiftY + 1;
  const roi = precomputeRefRoiStats(refPlane, padX, padY);

  // Flat reference frame guard: return exact zero-shift identity
  if (roi.varLumaSum <= EPS_ENERGY && roi.gradEnergySum <= EPS_ENERGY) {
    return { dx: 0, dy: 0, score: 1 };
  }

  const fullOps = (2 * maxShiftX + 1) * (2 * maxShiftY + 1) * roi.count;

  if (fullOps <= COARSE_TRIGGER_OPS || Math.max(w, h) <= COARSE_TARGET_MAX_DIM) {
    return searchWindowAndRefine(refPlane, tgtPlane, roi, -maxShiftX, maxShiftX, -maxShiftY, maxShiftY);
  }

  // Coarse-to-fine pyramid: search coarsely on downsampled image, then refine at full 1:1 resolution
  const scale = Math.max(w, h) / COARSE_TARGET_MAX_DIM;
  const coarseW = Math.max(24, Math.round(w / scale));
  const coarseH = Math.max(24, Math.round(h / scale));
  const scaleX = w / coarseW;
  const scaleY = h / coarseH;

  const coarseRef = buildFeaturePlane(downsampleAreaBox(reference, coarseW, coarseH));
  const coarseTgt = buildFeaturePlane(downsampleAreaBox(alignedTarget, coarseW, coarseH));

  const coarseMaxX = Math.min(
    Math.ceil(maxShiftX / scaleX),
    Math.max(0, Math.floor((coarseW - MIN_ROI_DIM - 2) / 2)),
  );
  const coarseMaxY = Math.min(
    Math.ceil(maxShiftY / scaleY),
    Math.max(0, Math.floor((coarseH - MIN_ROI_DIM - 2) / 2)),
  );
  const coarseRoi = precomputeRefRoiStats(coarseRef, coarseMaxX + 1, coarseMaxY + 1);
  const coarseOffset = searchWindowAndRefine(
    coarseRef,
    coarseTgt,
    coarseRoi,
    -coarseMaxX,
    coarseMaxX,
    -coarseMaxY,
    coarseMaxY,
  );

  const estDx = Math.round(coarseOffset.dx * scaleX);
  const estDy = Math.round(coarseOffset.dy * scaleY);
  const fineRadiusX = Math.max(3, Math.ceil(scaleX) + 2);
  const fineRadiusY = Math.max(3, Math.ceil(scaleY) + 2);

  const minDx = Math.max(-maxShiftX, estDx - fineRadiusX);
  const maxDx = Math.min(maxShiftX, estDx + fineRadiusX);
  const minDy = Math.max(-maxShiftY, estDy - fineRadiusY);
  const maxDy = Math.min(maxShiftY, estDy + fineRadiusY);

  return searchWindowAndRefine(refPlane, tgtPlane, roi, minDx, maxDx, minDy, maxDy);
}
