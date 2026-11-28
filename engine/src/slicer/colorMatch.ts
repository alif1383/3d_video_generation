import type { ColorStats, PixelBuffer } from '../core/types.js';
import { assertValidPixelBuffer } from './gridDetect.js';

export interface MatchSequenceColorsOptions {
  /** Index of the reference frame whose palette/exposure all other frames match (default: 0). */
  referenceFrameIndex?: number;
  /** Blend strength in [0, 1] (default: 0.75). */
  strength?: number;
}

export interface MatchSequenceColorsResult {
  frames: PixelBuffer[];
  referenceStats: ColorStats;
  frameStats: ColorStats[];
}

const ZERO_VARIANCE_EPS = 1e-3;
const MAX_CHANNEL_GAIN = 10.0;

function clampUnit(value: number, label: string): number {
  if (!Number.isFinite(value)) {
    throw new RangeError(`${label} must be a finite number in [0, 1], received ${String(value)}`);
  }
  return value < 0 ? 0 : value > 1 ? 1 : value;
}

function clampByte(value: number): number {
  if (value <= 0) return 0;
  if (value >= 255) return 255;
  return Math.round(value);
}

/**
 * Compute per-channel RGB mean and population standard deviation using a numerically stable
 * two-pass algorithm.
 */
export function computeColorStats(buffer: PixelBuffer): ColorStats {
  assertValidPixelBuffer(buffer, 'buffer');

  const { width, height, data } = buffer;
  const pixelCount = width * height;
  if (pixelCount === 0) {
    return { meanR: 0, meanG: 0, meanB: 0, stdR: 0, stdG: 0, stdB: 0 };
  }

  let sumR = 0;
  let sumG = 0;
  let sumB = 0;
  for (let i = 0; i < data.length; i += 4) {
    sumR += data[i];
    sumG += data[i + 1];
    sumB += data[i + 2];
  }

  const meanR = sumR / pixelCount;
  const meanG = sumG / pixelCount;
  const meanB = sumB / pixelCount;

  let varR = 0;
  let varG = 0;
  let varB = 0;
  for (let i = 0; i < data.length; i += 4) {
    const dr = data[i] - meanR;
    const dg = data[i + 1] - meanG;
    const db = data[i + 2] - meanB;
    varR += dr * dr;
    varG += dg * dg;
    varB += db * db;
  }

  return {
    meanR,
    meanG,
    meanB,
    stdR: Math.sqrt(varR / pixelCount),
    stdG: Math.sqrt(varG / pixelCount),
    stdB: Math.sqrt(varB / pixelCount),
  };
}

function computeSafeChannelGain(srcStd: number, refStd: number): number {
  if (srcStd < ZERO_VARIANCE_EPS) {
    // Source channel is flat (zero variance): avoid division by zero; shift mean only.
    return 0;
  }
  const rawGain = refStd / srcStd;
  if (!Number.isFinite(rawGain) || rawGain < 0) {
    return 1;
  }
  return Math.min(rawGain, MAX_CHANNEL_GAIN);
}

/**
 * Normalize a single RGBA frame's per-channel RGB exposure and contrast toward `referenceStats`
 * with blend factor `strength` in `[0, 1]`. Safe against zero-variance flat source or reference frames.
 * Alpha channel is preserved untouched.
 */
export function matchFrameColor(
  frame: PixelBuffer,
  referenceStats: ColorStats,
  strength = 1,
  sourceStats?: ColorStats,
): PixelBuffer {
  assertValidPixelBuffer(frame, 'frame');
  const alpha = clampUnit(strength, 'strength');

  if (alpha === 0) {
    return {
      width: frame.width,
      height: frame.height,
      data: new Uint8ClampedArray(frame.data),
    };
  }

  const src = sourceStats ?? computeColorStats(frame);
  const gainR = computeSafeChannelGain(src.stdR, referenceStats.stdR);
  const gainG = computeSafeChannelGain(src.stdG, referenceStats.stdG);
  const gainB = computeSafeChannelGain(src.stdB, referenceStats.stdB);

  const srcData = frame.data;
  const out = new Uint8ClampedArray(srcData.length);
  const invAlpha = 1 - alpha;

  for (let i = 0; i < srcData.length; i += 4) {
    const r = srcData[i];
    const g = srcData[i + 1];
    const b = srcData[i + 2];

    const matchedR = (r - src.meanR) * gainR + referenceStats.meanR;
    const matchedG = (g - src.meanG) * gainG + referenceStats.meanG;
    const matchedB = (b - src.meanB) * gainB + referenceStats.meanB;

    out[i] = clampByte(r * invAlpha + matchedR * alpha);
    out[i + 1] = clampByte(g * invAlpha + matchedG * alpha);
    out[i + 2] = clampByte(b * invAlpha + matchedB * alpha);
    out[i + 3] = srcData[i + 3];
  }

  return {
    width: frame.width,
    height: frame.height,
    data: out,
  };
}

/**
 * Normalize exposure and color distribution across an ordered frame sequence relative to
 * `frames[referenceFrameIndex]` (which is preserved verbatim).
 */
export function matchSequenceColors(
  frames: readonly PixelBuffer[],
  options?: MatchSequenceColorsOptions,
): MatchSequenceColorsResult {
  if (frames.length === 0) {
    return {
      frames: [],
      referenceStats: { meanR: 0, meanG: 0, meanB: 0, stdR: 0, stdG: 0, stdB: 0 },
      frameStats: [],
    };
  }

  const refIdx = options?.referenceFrameIndex ?? 0;
  if (!Number.isInteger(refIdx) || refIdx < 0 || refIdx >= frames.length) {
    throw new RangeError(
      `referenceFrameIndex must be an integer in [0, ${frames.length - 1}], received ${String(refIdx)}`,
    );
  }

  const strength = clampUnit(options?.strength ?? 0.75, 'strength');
  const referenceStats = computeColorStats(frames[refIdx]);

  const matchedFrames: PixelBuffer[] = new Array<PixelBuffer>(frames.length);
  const frameStats: ColorStats[] = new Array<ColorStats>(frames.length);

  for (let i = 0; i < frames.length; i++) {
    if (i === refIdx || strength === 0) {
      assertValidPixelBuffer(frames[i], `frames[${i}]`);
      matchedFrames[i] = {
        width: frames[i].width,
        height: frames[i].height,
        data: new Uint8ClampedArray(frames[i].data),
      };
      frameStats[i] = i === refIdx ? referenceStats : computeColorStats(matchedFrames[i]);
    } else {
      const matched = matchFrameColor(frames[i], referenceStats, strength);
      matchedFrames[i] = matched;
      frameStats[i] = computeColorStats(matched);
    }
  }

  return {
    frames: matchedFrames,
    referenceStats,
    frameStats,
  };
}
