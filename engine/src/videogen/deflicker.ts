import { createHash } from 'node:crypto';
import { existsSync } from 'node:fs';
import { readdir, readFile, writeFile } from 'node:fs/promises';
import path from 'node:path';
import sharp from 'sharp';
import type { KeyframesManifest } from '../core/types.js';

export interface RgbChannelStats {
  meanR: number;
  meanG: number;
  meanB: number;
  stdR: number;
  stdG: number;
  stdB: number;
  meanLuma: number;
  stdLuma: number;
}

export interface RawRgbFrame {
  width: number;
  height: number;
  data: Uint8Array;
}

export interface DeflickerOptions {
  /** Blend strength in [0, 1] (default: `1.0`). */
  strength?: number;
  /**
   * Number of leading frames anchored to the steady interior baseline to eliminate
   * Wan 2.2 causal-VAE / 4-step LightX2V `t=0` startup contrast/exposure pops
   * (default: `10`, automatically capped to `Math.floor(frameCount / 3)`).
   */
  warmupFrames?: number;
  /**
   * Half-window radius (in frames) for the rolling median filter (default: `10`,
   * giving a 21-frame window wide enough to reject 8-frame temporal VAE tile dips).
   */
  medianRadius?: number;
  /** Half-window radius for triangular smoothing after the rolling median (default: `3`). */
  smoothRadius?: number;
  /** Maximum per-channel contrast gain delta from 1.0 (default: `0.35` -> gain in `[0.65, 1.35]`). */
  maxGainDelta?: number;
  /** Maximum per-channel brightness shift in 8-bit units (default: `24`). */
  maxOffset?: number;
  /** Minimum frame count required before applying temporal deflicker (default: `6`). */
  minFrames?: number;
}

export interface DeflickerMetrics {
  frameCount: number;
  applied: boolean;
  maxLumaJumpBefore: number;
  maxLumaJumpAfter: number;
  maxStdJumpBefore: number;
  maxStdJumpAfter: number;
  startupLumaDriftBefore: number;
  startupLumaDriftAfter: number;
  startupStdDriftBefore: number;
  startupStdDriftAfter: number;
}

export interface DeflickerDirectoryResult extends DeflickerMetrics {
  framesDir: string;
  updatedKeyframesManifest: boolean;
}

const DEFAULT_STRENGTH = 1.0;
const DEFAULT_WARMUP_FRAMES = 10;
const DEFAULT_MEDIAN_RADIUS = 10;
const DEFAULT_SMOOTH_RADIUS = 3;
const DEFAULT_MAX_GAIN_DELTA = 0.35;
const DEFAULT_MAX_OFFSET = 24;
const DEFAULT_MIN_FRAMES = 6;

function clamp(v: number, lo: number, hi: number): number {
  return v < lo ? lo : v > hi ? hi : v;
}

function medianOf(values: readonly number[]): number {
  if (values.length === 0) {
    return 0;
  }
  const sorted = [...values].sort((a, b) => a - b);
  const mid = Math.floor(sorted.length / 2);
  return sorted.length % 2 === 1 ? sorted[mid] : 0.5 * (sorted[mid - 1] + sorted[mid]);
}

function rollingMedianSeries(values: readonly number[], radius: number): number[] {
  const n = values.length;
  if (n === 0 || radius <= 0) {
    return [...values];
  }
  const out = new Array<number>(n);
  for (let i = 0; i < n; i++) {
    const start = Math.max(0, i - radius);
    const end = Math.min(n - 1, i + radius);
    const win: number[] = [];
    for (let j = start; j <= end; j++) {
      win.push(values[j]);
    }
    out[i] = medianOf(win);
  }
  return out;
}

function triangularSmoothSeries(values: readonly number[], radius: number): number[] {
  const n = values.length;
  if (n === 0 || radius <= 0) {
    return [...values];
  }
  const out = new Array<number>(n);
  for (let i = 0; i < n; i++) {
    let weightedSum = 0;
    let weightTotal = 0;
    const start = Math.max(0, i - radius);
    const end = Math.min(n - 1, i + radius);
    for (let j = start; j <= end; j++) {
      const w = radius + 1 - Math.abs(j - i);
      weightedSum += values[j] * w;
      weightTotal += w;
    }
    out[i] = weightTotal > 0 ? weightedSum / weightTotal : values[i];
  }
  return out;
}

function buildStableSeries(
  values: readonly number[],
  warmupFrames: number,
  medianRadius: number,
  smoothRadius: number,
): number[] {
  const n = values.length;
  if (n === 0) {
    return [];
  }

  const effectiveWarmup = Math.min(Math.max(0, warmupFrames), Math.floor(n / 3));
  // Anchor leading startup frames to the steady interior window right after warmup
  // so the Wan 2.2 causal-VAE / LightX2V t=0 dark/high-contrast pop doesn't pull the median.
  const work = [...values];
  if (effectiveWarmup > 0 && n > effectiveWarmup + 2) {
    const refStart = effectiveWarmup;
    const refEnd = Math.min(n, effectiveWarmup + 12);
    const steadyRef = medianOf(values.slice(refStart, refEnd));
    for (let i = 0; i < effectiveWarmup; i++) {
      work[i] = steadyRef;
    }
  }

  const med = rollingMedianSeries(work, medianRadius);
  return triangularSmoothSeries(med, smoothRadius);
}

/**
 * Compute per-channel RGB and Rec.709 luminance mean/std statistics for a packed 24-bit RGB buffer.
 */
export function computeRgbChannelStats(rgbData: Uint8Array): RgbChannelStats {
  const pixelCount = Math.floor(rgbData.length / 3);
  if (pixelCount <= 0) {
    return {
      meanR: 0,
      meanG: 0,
      meanB: 0,
      stdR: 0,
      stdG: 0,
      stdB: 0,
      meanLuma: 0,
      stdLuma: 0,
    };
  }

  let sumR = 0;
  let sumG = 0;
  let sumB = 0;
  let sumL = 0;
  let sumR2 = 0;
  let sumG2 = 0;
  let sumB2 = 0;
  let sumL2 = 0;

  for (let i = 0; i < pixelCount * 3; i += 3) {
    const r = rgbData[i];
    const g = rgbData[i + 1];
    const b = rgbData[i + 2];
    const l = 0.2126 * r + 0.7152 * g + 0.0722 * b;
    sumR += r;
    sumG += g;
    sumB += b;
    sumL += l;
    sumR2 += r * r;
    sumG2 += g * g;
    sumB2 += b * b;
    sumL2 += l * l;
  }

  const meanR = sumR / pixelCount;
  const meanG = sumG / pixelCount;
  const meanB = sumB / pixelCount;
  const meanLuma = sumL / pixelCount;

  const stdR = Math.sqrt(Math.max(0, sumR2 / pixelCount - meanR * meanR));
  const stdG = Math.sqrt(Math.max(0, sumG2 / pixelCount - meanG * meanG));
  const stdB = Math.sqrt(Math.max(0, sumB2 / pixelCount - meanB * meanB));
  const stdLuma = Math.sqrt(Math.max(0, sumL2 / pixelCount - meanLuma * meanLuma));

  return {
    meanR,
    meanG,
    meanB,
    stdR,
    stdG,
    stdB,
    meanLuma,
    stdLuma,
  };
}

/**
 * Compute a smooth, outlier-resistant target RGB exposure & contrast curve across a sequence of frames.
 */
export function computeTemporalTargetCurve(
  stats: readonly RgbChannelStats[],
  options: DeflickerOptions = {},
): RgbChannelStats[] {
  const n = stats.length;
  if (n === 0) {
    return [];
  }
  const warmupFrames = options.warmupFrames ?? DEFAULT_WARMUP_FRAMES;
  const medianRadius = options.medianRadius ?? DEFAULT_MEDIAN_RADIUS;
  const smoothRadius = options.smoothRadius ?? DEFAULT_SMOOTH_RADIUS;

  const meanR = buildStableSeries(
    stats.map((s) => s.meanR),
    warmupFrames,
    medianRadius,
    smoothRadius,
  );
  const meanG = buildStableSeries(
    stats.map((s) => s.meanG),
    warmupFrames,
    medianRadius,
    smoothRadius,
  );
  const meanB = buildStableSeries(
    stats.map((s) => s.meanB),
    warmupFrames,
    medianRadius,
    smoothRadius,
  );
  const stdR = buildStableSeries(
    stats.map((s) => s.stdR),
    warmupFrames,
    medianRadius,
    smoothRadius,
  );
  const stdG = buildStableSeries(
    stats.map((s) => s.stdG),
    warmupFrames,
    medianRadius,
    smoothRadius,
  );
  const stdB = buildStableSeries(
    stats.map((s) => s.stdB),
    warmupFrames,
    medianRadius,
    smoothRadius,
  );

  const out: RgbChannelStats[] = new Array(n);
  for (let i = 0; i < n; i++) {
    out[i] = {
      meanR: meanR[i],
      meanG: meanG[i],
      meanB: meanB[i],
      stdR: stdR[i],
      stdG: stdG[i],
      stdB: stdB[i],
      meanLuma: 0.2126 * meanR[i] + 0.7152 * meanG[i] + 0.0722 * meanB[i],
      stdLuma: 0.2126 * stdR[i] + 0.7152 * stdG[i] + 0.0722 * stdB[i],
    };
  }
  return out;
}

/**
 * Apply bounded per-channel affine mean+std exposure/contrast stabilization to a packed 24-bit RGB frame.
 */
export function applyExposureCorrectionRgb(
  rgbData: Uint8Array,
  source: RgbChannelStats,
  target: RgbChannelStats,
  options: DeflickerOptions = {},
): Uint8Array {
  const strength = clamp(options.strength ?? DEFAULT_STRENGTH, 0, 1);
  if (strength <= 0) {
    return new Uint8Array(rgbData);
  }

  const maxGainDelta = Math.max(0, options.maxGainDelta ?? DEFAULT_MAX_GAIN_DELTA);
  const maxOffset = Math.max(0, options.maxOffset ?? DEFAULT_MAX_OFFSET);

  const computeChannelParams = (srcMean: number, srcStd: number, dstMean: number, dstStd: number) => {
    const rawGain = srcStd >= 2.0 ? dstStd / srcStd : 1.0;
    const boundedGain = clamp(rawGain, Math.max(0.1, 1 - maxGainDelta), 1 + maxGainDelta);
    const gain = 1 + (boundedGain - 1) * strength;
    const boundedMeanDelta = clamp(dstMean - srcMean, -maxOffset, maxOffset) * strength;
    const dstCenter = srcMean + boundedMeanDelta;
    return { gain, srcMean, dstCenter };
  };

  const pR = computeChannelParams(source.meanR, source.stdR, target.meanR, target.stdR);
  const pG = computeChannelParams(source.meanG, source.stdG, target.meanG, target.stdG);
  const pB = computeChannelParams(source.meanB, source.stdB, target.meanB, target.stdB);

  // Build 256-entry LUT per channel for ultra-fast exact execution
  const lutR = new Uint8Array(256);
  const lutG = new Uint8Array(256);
  const lutB = new Uint8Array(256);
  for (let v = 0; v < 256; v++) {
    lutR[v] = Math.round(clamp(pR.dstCenter + pR.gain * (v - pR.srcMean), 0, 255));
    lutG[v] = Math.round(clamp(pG.dstCenter + pG.gain * (v - pG.srcMean), 0, 255));
    lutB[v] = Math.round(clamp(pB.dstCenter + pB.gain * (v - pB.srcMean), 0, 255));
  }

  const out = new Uint8Array(rgbData.length);
  const len = Math.floor(rgbData.length / 3) * 3;
  for (let i = 0; i < len; i += 3) {
    out[i] = lutR[rgbData[i]];
    out[i + 1] = lutG[rgbData[i + 1]];
    out[i + 2] = lutB[rgbData[i + 2]];
  }
  return out;
}

function summarizeFlickerMetrics(
  before: readonly RgbChannelStats[],
  after: readonly RgbChannelStats[],
  applied: boolean,
  warmupFrames: number,
): DeflickerMetrics {
  const n = before.length;
  let maxLumaJumpBefore = 0;
  let maxLumaJumpAfter = 0;
  let maxStdJumpBefore = 0;
  let maxStdJumpAfter = 0;

  for (let i = 1; i < n; i++) {
    maxLumaJumpBefore = Math.max(maxLumaJumpBefore, Math.abs(before[i].meanLuma - before[i - 1].meanLuma));
    maxLumaJumpAfter = Math.max(maxLumaJumpAfter, Math.abs(after[i].meanLuma - after[i - 1].meanLuma));
    maxStdJumpBefore = Math.max(maxStdJumpBefore, Math.abs(before[i].stdLuma - before[i - 1].stdLuma));
    maxStdJumpAfter = Math.max(maxStdJumpAfter, Math.abs(after[i].stdLuma - after[i - 1].stdLuma));
  }

  const refIdx = Math.min(n - 1, Math.max(0, Math.min(warmupFrames, Math.floor(n / 3))));
  const startupLumaDriftBefore = n > 0 ? Math.abs(before[0].meanLuma - before[refIdx].meanLuma) : 0;
  const startupLumaDriftAfter = n > 0 ? Math.abs(after[0].meanLuma - after[refIdx].meanLuma) : 0;
  const startupStdDriftBefore = n > 0 ? Math.abs(before[0].stdLuma - before[refIdx].stdLuma) : 0;
  const startupStdDriftAfter = n > 0 ? Math.abs(after[0].stdLuma - after[refIdx].stdLuma) : 0;

  const round2 = (v: number) => Number(v.toFixed(2));
  return {
    frameCount: n,
    applied,
    maxLumaJumpBefore: round2(maxLumaJumpBefore),
    maxLumaJumpAfter: round2(maxLumaJumpAfter),
    maxStdJumpBefore: round2(maxStdJumpBefore),
    maxStdJumpAfter: round2(maxStdJumpAfter),
    startupLumaDriftBefore: round2(startupLumaDriftBefore),
    startupLumaDriftAfter: round2(startupLumaDriftAfter),
    startupStdDriftBefore: round2(startupStdDriftBefore),
    startupStdDriftAfter: round2(startupStdDriftAfter),
  };
}

/**
 * Pure in-memory temporal exposure & contrast deflicker over raw packed 24-bit RGB frames.
 */
export function deflickerFramesInMemory(
  frames: readonly RawRgbFrame[],
  options: DeflickerOptions = {},
): { frames: RawRgbFrame[]; metrics: DeflickerMetrics } {
  const minFrames = options.minFrames ?? DEFAULT_MIN_FRAMES;
  const warmupFrames = options.warmupFrames ?? DEFAULT_WARMUP_FRAMES;
  const beforeStats = frames.map((f) => computeRgbChannelStats(f.data));

  if (frames.length < minFrames || (options.strength ?? DEFAULT_STRENGTH) <= 0) {
    return {
      frames: frames.map((f) => ({ width: f.width, height: f.height, data: new Uint8Array(f.data) })),
      metrics: summarizeFlickerMetrics(beforeStats, beforeStats, false, warmupFrames),
    };
  }

  const targetCurve = computeTemporalTargetCurve(beforeStats, options);
  const outFrames: RawRgbFrame[] = new Array(frames.length);
  const afterStats: RgbChannelStats[] = new Array(frames.length);

  for (let i = 0; i < frames.length; i++) {
    const corrected = applyExposureCorrectionRgb(
      frames[i].data,
      beforeStats[i],
      targetCurve[i],
      options,
    );
    outFrames[i] = {
      width: frames[i].width,
      height: frames[i].height,
      data: corrected,
    };
    afterStats[i] = computeRgbChannelStats(corrected);
  }

  return {
    frames: outFrames,
    metrics: summarizeFlickerMetrics(beforeStats, afterStats, true, warmupFrames),
  };
}

/**
 * Run temporal exposure & contrast deflicker in-place over a directory of sequential PNG frames
 * (e.g. `projects/<id>/.videogen/<shotId>/frames/`), guaranteeing lossless 24-bit RGB PNG
 * (`colorType === 2`) output and refreshing SHA-256 + `colorStats` in `keyframes.json` when present.
 */
export async function deflickerFrameDirectory(
  framesDir: string,
  options: DeflickerOptions = {},
): Promise<DeflickerDirectoryResult> {
  const resolvedDir = path.resolve(framesDir);
  const entries = (await readdir(resolvedDir))
    .filter((f) => f.toLowerCase().endsWith('.png'))
    .sort((a, b) => a.localeCompare(b, undefined, { numeric: true }));

  const minFrames = options.minFrames ?? DEFAULT_MIN_FRAMES;
  if (entries.length < minFrames || (options.strength ?? DEFAULT_STRENGTH) <= 0) {
    return {
      framesDir: resolvedDir,
      frameCount: entries.length,
      applied: false,
      maxLumaJumpBefore: 0,
      maxLumaJumpAfter: 0,
      maxStdJumpBefore: 0,
      maxStdJumpAfter: 0,
      startupLumaDriftBefore: 0,
      startupLumaDriftAfter: 0,
      startupStdDriftBefore: 0,
      startupStdDriftAfter: 0,
      updatedKeyframesManifest: false,
    };
  }

  const rawFrames: RawRgbFrame[] = [];
  for (const filename of entries) {
    const filePath = path.join(resolvedDir, filename);
    const { data, info } = await sharp(filePath)
      .removeAlpha()
      .toColourspace('srgb')
      .raw()
      .toBuffer({ resolveWithObject: true });
    rawFrames.push({
      width: info.width,
      height: info.height,
      data: new Uint8Array(data.buffer, data.byteOffset, data.byteLength),
    });
  }

  const { frames: stabilized, metrics } = deflickerFramesInMemory(rawFrames, options);

  const shaByFilename = new Map<string, string>();
  const statsByFilename = new Map<string, RgbChannelStats>();

  for (let i = 0; i < entries.length; i++) {
    const filename = entries[i];
    const frame = stabilized[i];
    const pngBytes = await sharp(Buffer.from(frame.data.buffer, frame.data.byteOffset, frame.data.byteLength), {
      raw: {
        width: frame.width,
        height: frame.height,
        channels: 3,
      },
    })
      .toColourspace('srgb')
      .png({ compressionLevel: 6, palette: false })
      .toBuffer();

    const destPath = path.join(resolvedDir, filename);
    await writeFile(destPath, pngBytes);
    shaByFilename.set(filename, createHash('sha256').update(pngBytes).digest('hex'));
    statsByFilename.set(filename, computeRgbChannelStats(frame.data));
  }

  let updatedKeyframesManifest = false;
  const manifestPath = path.join(resolvedDir, 'keyframes.json');
  if (existsSync(manifestPath)) {
    try {
      const parsed = JSON.parse(await readFile(manifestPath, 'utf8')) as KeyframesManifest;
      if (Array.isArray(parsed.keyframes)) {
        for (const kf of parsed.keyframes) {
          const sha = shaByFilename.get(kf.filename);
          const st = statsByFilename.get(kf.filename);
          if (sha) {
            kf.sha256 = sha;
          }
          if (st) {
            kf.colorStats = {
              meanR: Number(st.meanR.toFixed(2)),
              meanG: Number(st.meanG.toFixed(2)),
              meanB: Number(st.meanB.toFixed(2)),
              stdR: Number(st.stdR.toFixed(2)),
              stdG: Number(st.stdG.toFixed(2)),
              stdB: Number(st.stdB.toFixed(2)),
            };
          }
        }
        await writeFile(manifestPath, `${JSON.stringify(parsed, null, 2)}\n`, 'utf8');
        updatedKeyframesManifest = true;
      }
    } catch {
      // Leave non-standard or unreadable manifests untouched.
    }
  }

  return {
    framesDir: resolvedDir,
    ...metrics,
    updatedKeyframesManifest,
  };
}
