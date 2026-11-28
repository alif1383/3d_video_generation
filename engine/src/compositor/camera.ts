import type {
  CameraConfig,
  CameraEasing,
  Canvas2DContext,
  SpeedRampPoint,
} from '../core/types.js';

export type CameraEasingLike =
  | CameraEasing
  | 'ease-in'
  | 'ease-out'
  | 'ease-in-out'
  | 'cubic-out'
  | 'expo-out';

export interface CameraTransform {
  /** Effective scale/zoom multiplier (> 0; 1 = identity). */
  zoom: number;
  /** Total horizontal translation in pixels (basePanX + shakeX). */
  panX: number;
  /** Total vertical translation in pixels (basePanY + shakeY). */
  panY: number;
  /** Base horizontal pan translation in pixels before handheld shake. */
  basePanX: number;
  /** Base vertical pan translation in pixels before handheld shake. */
  basePanY: number;
  /** Deterministic horizontal handheld shake offset in pixels. */
  shakeX: number;
  /** Deterministic vertical handheld shake offset in pixels. */
  shakeY: number;
  /** Total camera rotation in degrees (baseRotationDeg + shakeRollDeg). */
  rotationDeg: number;
  /** Base camera tilt/roll in degrees before handheld shake roll. */
  baseRotationDeg: number;
  /** Subtle handheld shake rotational roll in degrees. */
  shakeRollDeg: number;
  /** Total camera rotation in radians. */
  rotationRad: number;
  /** Eased normalized progress in [0, 1]. */
  easedProgress: number;
}

const REFERENCE_SHAKE_HEIGHT = 1080;
const DEG_TO_RAD = Math.PI / 180;
const EXPO_NORM = 1 - Math.pow(2, -10);

/** Clamp a finite number to [0, 1]; non-finite values map to 0. */
export function clamp01(value: number): number {
  if (!Number.isFinite(value)) {
    return 0;
  }
  if (value <= 0) {
    return 0;
  }
  if (value >= 1) {
    return 1;
  }
  return value;
}

function lerp(start: number, end: number, t: number): number {
  return start + (end - start) * t;
}

function normalizeEasingName(easing?: CameraEasingLike): CameraEasing {
  switch (easing) {
    case 'easeIn':
    case 'ease-in':
      return 'easeIn';
    case 'easeOut':
    case 'ease-out':
      return 'easeOut';
    case 'easeInOut':
    case 'ease-in-out':
      return 'easeInOut';
    case 'cubicOut':
    case 'cubic-out':
      return 'cubicOut';
    case 'expoOut':
    case 'expo-out':
      return 'expoOut';
    case 'linear':
    default:
      return 'linear';
  }
}

/**
 * Evaluate a camera easing curve at normalized progress `u` in [0, 1].
 * Guaranteed monotonic on [0, 1] with exact endpoints f(0) === 0 and f(1) === 1.
 */
export function evaluateEasing(u: number, easing?: CameraEasingLike): number {
  const t = clamp01(u);
  if (t === 0 || t === 1) {
    return t;
  }

  switch (normalizeEasingName(easing)) {
    case 'linear':
      return t;
    case 'easeIn':
      return t * t;
    case 'easeOut': {
      const inv = 1 - t;
      return 1 - inv * inv;
    }
    case 'easeInOut':
      return t < 0.5 ? 2 * t * t : 1 - Math.pow(-2 * t + 2, 2) / 2;
    case 'cubicOut': {
      const inv = 1 - t;
      return 1 - inv * inv * inv;
    }
    case 'expoOut':
      return (1 - Math.pow(2, -10 * t)) / EXPO_NORM;
  }
}

/**
 * Deterministic hash mapping `(seed, channel)` to a repeatable phase in `[0, 2*PI)`.
 * Uses pure 32-bit integer mixing (Murmur3 finalizer) so results are identical across platforms.
 */
function deterministicPhase(seed: number, channel: number): number {
  const safeSeed = Number.isFinite(seed) ? Math.trunc(seed * 1000) : 0;
  let h = (safeSeed ^ Math.imul(channel + 1, 0x9e3779b1)) >>> 0;
  h = Math.imul(h ^ (h >>> 16), 0x85ebca6b) >>> 0;
  h = Math.imul(h ^ (h >>> 13), 0xc2b2ae35) >>> 0;
  h = (h ^ (h >>> 16)) >>> 0;
  return (h / 0x100000000) * Math.PI * 2;
}

/**
 * Evaluate a smooth, deterministic multi-harmonic oscillator bounded strictly in `[-1, 1]`.
 * Irrational frequency ratios prevent short-period repetition during long shots.
 */
function evalMultiHarmonic(timeSec: number, freqHz: number, seed: number, channelOffset: number): number {
  const omega = 2 * Math.PI * freqHz * timeSec;
  const p0 = deterministicPhase(seed, channelOffset);
  const p1 = deterministicPhase(seed, channelOffset + 1);
  const p2 = deterministicPhase(seed, channelOffset + 2);

  const s0 = Math.sin(omega * 1.0 + p0);
  const s1 = Math.sin(omega * 1.73205080757 + p1);
  const s2 = Math.sin(omega * 2.61803398875 + p2);

  // Weights sum strictly to 1.0 so output stays within [-1, 1].
  return 0.55 * s0 + 0.30 * s1 + 0.15 * s2;
}

interface NormalizedRampNode {
  t: number;
  speed: number;
}

function normalizeSpeedRamp(points: readonly SpeedRampPoint[]): NormalizedRampNode[] {
  const valid: Array<{ t: number; speed: number; order: number }> = [];
  for (let i = 0; i < points.length; i++) {
    const pt = points[i];
    if (!pt || !Number.isFinite(pt.t) || !Number.isFinite(pt.speed) || pt.speed <= 0) {
      continue;
    }
    valid.push({
      t: clamp01(pt.t),
      speed: pt.speed,
      order: i,
    });
  }

  if (valid.length === 0) {
    return [];
  }

  // Stable sort by t ascending so step discontinuities at equal t preserve declared order.
  valid.sort((a, b) => (a.t !== b.t ? a.t - b.t : a.order - b.order));

  const nodes: NormalizedRampNode[] = valid.map(({ t, speed }) => ({ t, speed }));
  if (nodes[0].t > 0) {
    nodes.unshift({ t: 0, speed: nodes[0].speed });
  }
  if (nodes[nodes.length - 1].t < 1) {
    nodes.push({ t: 1, speed: nodes[nodes.length - 1].speed });
  }
  return nodes;
}

/**
 * Remap normalized shot progress `u` in [0, 1] through a piecewise-linear speed ramp
 * by integrating speed(t) over [0, u] and normalizing by the total integral over [0, 1].
 *
 * Properties:
 * - Clamps out-of-range inputs (`u <= 0` -> `0`, `u >= 1` -> `1`, non-finite -> `0`).
 * - Strictly monotonically increasing for all positive speed curves.
 * - Preserves exact endpoints `remap(points, 0) === 0` and `remap(points, 1) === 1`.
 * - Returns identity `clamp01(u)` when `points` is empty/undefined or constant speed.
 */
export function remapSpeedRampProgress(
  points: readonly SpeedRampPoint[] | undefined,
  u: number,
): number {
  const clampedU = clamp01(u);
  if (!points || points.length === 0) {
    return clampedU;
  }
  if (clampedU === 0 || clampedU === 1) {
    return clampedU;
  }

  const nodes = normalizeSpeedRamp(points);
  if (nodes.length < 2) {
    return clampedU;
  }

  let totalArea = 0;
  let partialArea = 0;

  for (let i = 0; i < nodes.length - 1; i++) {
    const a = nodes[i];
    const b = nodes[i + 1];
    const dt = b.t - a.t;
    if (dt <= 0) {
      continue;
    }

    const segArea = 0.5 * (a.speed + b.speed) * dt;
    totalArea += segArea;

    if (clampedU >= b.t) {
      partialArea += segArea;
    } else if (clampedU > a.t) {
      const dx = clampedU - a.t;
      const frac = dx / dt;
      const speedAtU = a.speed + (b.speed - a.speed) * frac;
      partialArea += 0.5 * (a.speed + speedAtU) * dx;
    }
  }

  if (!Number.isFinite(totalArea) || totalArea <= 0) {
    return clampedU;
  }

  return clamp01(partialArea / totalArea);
}

/**
 * Evaluate virtual 60 FPS camera transform at normalized shot progress `progress` in [0, 1]
 * and wall-clock timeline `timeSec`.
 */
export function evaluateCameraTransform(
  camera: CameraConfig | undefined,
  progress: number,
  timeSec: number,
  width: number,
  height: number,
): CameraTransform {
  const safeWidth = Number.isFinite(width) && width > 0 ? width : 0;
  const safeHeight = Number.isFinite(height) && height > 0 ? height : 0;
  const safeTime = Number.isFinite(timeSec) ? timeSec : 0;
  const easedProgress = evaluateEasing(progress, camera?.easing);

  if (!camera) {
    return {
      zoom: 1,
      panX: 0,
      panY: 0,
      basePanX: 0,
      basePanY: 0,
      shakeX: 0,
      shakeY: 0,
      rotationDeg: 0,
      baseRotationDeg: 0,
      shakeRollDeg: 0,
      rotationRad: 0,
      easedProgress,
    };
  }

  const zoomStart =
    camera.zoomStart !== undefined && Number.isFinite(camera.zoomStart) && camera.zoomStart > 0
      ? camera.zoomStart
      : 1;
  const zoomEnd =
    camera.zoomEnd !== undefined && Number.isFinite(camera.zoomEnd) && camera.zoomEnd > 0
      ? camera.zoomEnd
      : zoomStart;
  const zoom = Math.max(0.01, lerp(zoomStart, zoomEnd, easedProgress));

  const panXStart = Number.isFinite(camera.panXStart) ? (camera.panXStart as number) : 0;
  const panXEnd = Number.isFinite(camera.panXEnd) ? (camera.panXEnd as number) : panXStart;
  const panYStart = Number.isFinite(camera.panYStart) ? (camera.panYStart as number) : 0;
  const panYEnd = Number.isFinite(camera.panYEnd) ? (camera.panYEnd as number) : panYStart;

  const basePanX = lerp(panXStart, panXEnd, easedProgress) * safeWidth;
  const basePanY = lerp(panYStart, panYEnd, easedProgress) * safeHeight;

  const tiltStart = Number.isFinite(camera.tiltStartDeg) ? (camera.tiltStartDeg as number) : 0;
  const tiltEnd = Number.isFinite(camera.tiltEndDeg) ? (camera.tiltEndDeg as number) : tiltStart;
  const baseRotationDeg = lerp(tiltStart, tiltEnd, easedProgress);

  let shakeX = 0;
  let shakeY = 0;
  let shakeRollDeg = 0;

  const shakePx =
    camera.shakePx !== undefined && Number.isFinite(camera.shakePx) && camera.shakePx > 0
      ? camera.shakePx
      : 0;

  if (shakePx > 0 && safeHeight > 0) {
    const freqHz =
      camera.shakeFreqHz !== undefined &&
      Number.isFinite(camera.shakeFreqHz) &&
      camera.shakeFreqHz > 0
        ? camera.shakeFreqHz
        : 2.8;
    const seed = camera.shakeSeed ?? 0;
    const scaledAmp = shakePx * (safeHeight / REFERENCE_SHAKE_HEIGHT);

    shakeX = evalMultiHarmonic(safeTime, freqHz, seed, 11) * scaledAmp;
    shakeY = evalMultiHarmonic(safeTime, freqHz * 1.13, seed, 37) * scaledAmp;
    // Subtle handheld rotational roll proportional to unscaled pixel shake intensity.
    shakeRollDeg = evalMultiHarmonic(safeTime, freqHz * 0.67, seed, 73) * Math.min(1.5, shakePx * 0.03);
  }

  const panX = basePanX + shakeX;
  const panY = basePanY + shakeY;
  const rotationDeg = baseRotationDeg + shakeRollDeg;
  const rotationRad = rotationDeg * DEG_TO_RAD;

  return {
    zoom,
    panX,
    panY,
    basePanX,
    basePanY,
    shakeX,
    shakeY,
    rotationDeg,
    baseRotationDeg,
    shakeRollDeg,
    rotationRad,
    easedProgress,
  };
}

/**
 * Apply a computed `CameraTransform` centered on `(width / 2, height / 2)` onto a Canvas2D context.
 * Caller is responsible for wrapping in `ctx.save()` / `ctx.restore()`.
 */
export function applyCameraTransform(
  ctx: Canvas2DContext,
  width: number,
  height: number,
  transform: CameraTransform,
): void {
  const cx = width * 0.5;
  const cy = height * 0.5;
  ctx.translate(cx + transform.panX, cy + transform.panY);
  if (transform.rotationRad !== 0) {
    ctx.rotate(transform.rotationRad);
  }
  if (transform.zoom !== 1) {
    ctx.scale(transform.zoom, transform.zoom);
  }
  ctx.translate(-cx, -cy);
}
