import { describe, expect, it } from 'vitest';
import {
  applyCameraTransform,
  clamp01,
  evaluateCameraTransform,
  evaluateEasing,
  remapSpeedRampProgress,
  type CameraEasingLike,
} from '../../src/compositor/camera.js';
import type { CameraConfig, SpeedRampPoint } from '../../src/core/types.js';
import { createMockCanvasContext } from './mockCanvas.js';

describe('camera: clamp01 & evaluateEasing', () => {
  it('clamps out-of-range and non-finite inputs safely', () => {
    expect(clamp01(-10)).toBe(0);
    expect(clamp01(0)).toBe(0);
    expect(clamp01(0.42)).toBe(0.42);
    expect(clamp01(1)).toBe(1);
    expect(clamp01(5.5)).toBe(1);
    expect(clamp01(Number.NaN)).toBe(0);
    expect(clamp01(Number.POSITIVE_INFINITY)).toBe(0);
    expect(clamp01(Number.NEGATIVE_INFINITY)).toBe(0);
  });

  const allEasings: CameraEasingLike[] = [
    'linear',
    'easeIn',
    'easeOut',
    'easeInOut',
    'cubicOut',
    'expoOut',
    'ease-in',
    'ease-out',
    'ease-in-out',
    'cubic-out',
    'expo-out',
  ];

  it.each(allEasings)('easing "%s" is strictly monotonic on [0, 1] with exact endpoints', (easing) => {
    expect(evaluateEasing(0, easing)).toBe(0);
    expect(evaluateEasing(1, easing)).toBe(1);
    expect(evaluateEasing(-0.5, easing)).toBe(0);
    expect(evaluateEasing(1.5, easing)).toBe(1);

    let prev = -1;
    for (let i = 0; i <= 100; i++) {
      const u = i / 100;
      const val = evaluateEasing(u, easing);
      expect(val).toBeGreaterThanOrEqual(0);
      expect(val).toBeLessThanOrEqual(1);
      expect(val).toBeGreaterThan(prev);
      prev = val;
    }
  });

  it('produces distinct curve shapes and matches camelCase with kebab-case aliases', () => {
    expect(evaluateEasing(0.5, 'linear')).toBeCloseTo(0.5, 10);
    expect(evaluateEasing(0.5, 'easeIn')).toBeCloseTo(0.25, 10);
    expect(evaluateEasing(0.5, 'ease-in')).toBeCloseTo(0.25, 10);
    expect(evaluateEasing(0.5, 'easeOut')).toBeCloseTo(0.75, 10);
    expect(evaluateEasing(0.5, 'ease-out')).toBeCloseTo(0.75, 10);
    expect(evaluateEasing(0.5, 'easeInOut')).toBeCloseTo(0.5, 10);
    expect(evaluateEasing(0.25, 'easeInOut')).toBeLessThan(0.25);
    expect(evaluateEasing(0.75, 'easeInOut')).toBeGreaterThan(0.75);
    expect(evaluateEasing(0.25, 'ease-in-out')).toBeCloseTo(evaluateEasing(0.25, 'easeInOut'), 10);
    expect(evaluateEasing(0.5, 'cubicOut')).toBeCloseTo(0.875, 10);
    expect(evaluateEasing(0.5, 'expoOut')).toBeGreaterThan(0.95);
  });
});

describe('camera: remapSpeedRampProgress', () => {
  it('returns clamped identity when points are undefined or empty', () => {
    expect(remapSpeedRampProgress(undefined, 0)).toBe(0);
    expect(remapSpeedRampProgress(undefined, 0.35)).toBeCloseTo(0.35, 10);
    expect(remapSpeedRampProgress(undefined, 1)).toBe(1);
    expect(remapSpeedRampProgress([], -0.2)).toBe(0);
    expect(remapSpeedRampProgress([], 1.4)).toBe(1);
    expect(remapSpeedRampProgress([], Number.NaN)).toBe(0);
  });

  it('returns identity for constant speed curves of any positive speed', () => {
    const constant: SpeedRampPoint[] = [
      { t: 0, speed: 2.5 },
      { t: 0.5, speed: 2.5 },
      { t: 1, speed: 2.5 },
    ];
    for (const u of [0, 0.1, 0.25, 0.5, 0.75, 0.9, 1]) {
      expect(remapSpeedRampProgress(constant, u)).toBeCloseTo(u, 10);
    }
    // Single-point ramp pads [0..1] at constant speed -> identity
    expect(remapSpeedRampProgress([{ t: 0.4, speed: 0.6 }], 0.65)).toBeCloseTo(0.65, 10);
  });

  it('matches exact analytical trapezoidal integral for linear and step speed ramps', () => {
    // Linear ramp from 0.5 to 1.5 -> total area = 1.0; at u=0.5 area = 0.5*(0.5+1.0)*0.5 = 0.375
    const linearRamp: SpeedRampPoint[] = [
      { t: 0, speed: 0.5 },
      { t: 1, speed: 1.5 },
    ];
    expect(remapSpeedRampProgress(linearRamp, 0)).toBe(0);
    expect(remapSpeedRampProgress(linearRamp, 0.5)).toBeCloseTo(0.375, 10);
    expect(remapSpeedRampProgress(linearRamp, 1)).toBe(1);

    // Step discontinuity at t=0.5: slow-mo 0.5x first half (area 0.25), fast 2.0x second half (area 1.0)
    // Total area = 1.25 -> at u=0.5, remapped = 0.25 / 1.25 = 0.2
    const stepRamp: SpeedRampPoint[] = [
      { t: 0, speed: 0.5 },
      { t: 0.5, speed: 0.5 },
      { t: 0.5, speed: 2.0 },
      { t: 1, speed: 2.0 },
    ];
    expect(remapSpeedRampProgress(stepRamp, 0.5)).toBeCloseTo(0.2, 10);
    expect(remapSpeedRampProgress(stepRamp, 0.75)).toBeCloseTo((0.25 + 0.5) / 1.25, 10);
  });

  it('guarantees strict monotonicity and exact [0, 1] boundary clamping across complex ramps', () => {
    const complexRamp: SpeedRampPoint[] = [
      { t: 0.1, speed: 0.3 },
      { t: 0.35, speed: 2.2 },
      { t: 0.65, speed: 0.25 },
      { t: 0.9, speed: 1.8 },
    ];

    expect(remapSpeedRampProgress(complexRamp, -5)).toBe(0);
    expect(remapSpeedRampProgress(complexRamp, 0)).toBe(0);
    expect(remapSpeedRampProgress(complexRamp, 1)).toBe(1);
    expect(remapSpeedRampProgress(complexRamp, 3)).toBe(1);

    let prev = -1;
    for (let i = 0; i <= 200; i++) {
      const u = i / 200;
      const mapped = remapSpeedRampProgress(complexRamp, u);
      expect(mapped).toBeGreaterThanOrEqual(0);
      expect(mapped).toBeLessThanOrEqual(1);
      expect(mapped).toBeGreaterThan(prev);
      prev = mapped;
    }
  });

  it('ignores malformed/non-positive speed points gracefully without NaN', () => {
    const badRamp: SpeedRampPoint[] = [
      { t: 0, speed: 0 },
      { t: 0.5, speed: -2 },
      { t: 1, speed: Number.NaN },
    ];
    expect(remapSpeedRampProgress(badRamp, 0.4)).toBeCloseTo(0.4, 10);
  });
});

describe('camera: evaluateCameraTransform & applyCameraTransform', () => {
  it('returns identity transform when camera config is undefined', () => {
    const t = evaluateCameraTransform(undefined, 0.5, 1.2, 1920, 1080);
    expect(t.zoom).toBe(1);
    expect(t.panX).toBe(0);
    expect(t.panY).toBe(0);
    expect(t.shakeX).toBe(0);
    expect(t.shakeY).toBe(0);
    expect(t.rotationDeg).toBe(0);
    expect(t.rotationRad).toBe(0);
    expect(t.easedProgress).toBe(0.5);
  });

  it('evaluates zoom, panX/panY (as viewport fractions), and rotationDeg with easing', () => {
    const config: CameraConfig = {
      zoomStart: 1.0,
      zoomEnd: 1.4,
      panXStart: -0.05,
      panXEnd: 0.05,
      panYStart: 0.02,
      panYEnd: -0.02,
      tiltStartDeg: -4,
      tiltEndDeg: 4,
      easing: 'easeIn',
    };

    // At u = 0.5, easeIn(0.5) = 0.25
    const mid = evaluateCameraTransform(config, 0.5, 2.0, 1280, 720);
    expect(mid.easedProgress).toBeCloseTo(0.25, 10);
    expect(mid.zoom).toBeCloseTo(1.1, 10);
    expect(mid.panX).toBeCloseTo(-0.025 * 1280, 10);
    expect(mid.panY).toBeCloseTo(0.01 * 720, 10);
    expect(mid.rotationDeg).toBeCloseTo(-2, 10);
    expect(mid.rotationRad).toBeCloseTo((-2 * Math.PI) / 180, 10);

    const end = evaluateCameraTransform(config, 1, 2.0, 1280, 720);
    expect(end.zoom).toBeCloseTo(1.4, 10);
    expect(end.panX).toBeCloseTo(0.05 * 1280, 10);
    expect(end.rotationDeg).toBeCloseTo(4, 10);
  });

  it('produces deterministic, bounded, resolution-scaled multi-harmonic handheld shake', () => {
    const cfgA: CameraConfig = {
      shakePx: 12,
      shakeFreqHz: 3.0,
      shakeSeed: 42,
    };
    const cfgB: CameraConfig = {
      shakePx: 12,
      shakeFreqHz: 3.0,
      shakeSeed: 99,
    };

    const sample1080A = evaluateCameraTransform(cfgA, 0.5, 1.37, 1920, 1080);
    const sample1080ARepeat = evaluateCameraTransform(cfgA, 0.5, 1.37, 1920, 1080);
    const sample1080B = evaluateCameraTransform(cfgB, 0.5, 1.37, 1920, 1080);
    const sample720A = evaluateCameraTransform(cfgA, 0.5, 1.37, 1280, 720);

    // Deterministic repeatability
    expect(sample1080A).toEqual(sample1080ARepeat);

    // Different seeds diverge
    expect(sample1080A.shakeX).not.toBeCloseTo(sample1080B.shakeX, 4);

    // Exact 1080p reference height scaling (720 / 1080 = 2/3)
    expect(sample720A.shakeX).toBeCloseTo(sample1080A.shakeX * (720 / 1080), 8);
    expect(sample720A.shakeY).toBeCloseTo(sample1080A.shakeY * (720 / 1080), 8);

    // Strictly bounded within [-shakePx, +shakePx] at 1080p across time
    let nonZeroCount = 0;
    for (let i = 0; i < 120; i++) {
      const s = evaluateCameraTransform(cfgA, 0.5, i / 60, 1920, 1080);
      expect(Math.abs(s.shakeX)).toBeLessThanOrEqual(12 + 1e-9);
      expect(Math.abs(s.shakeY)).toBeLessThanOrEqual(12 + 1e-9);
      if (Math.abs(s.shakeX) > 0.1 || Math.abs(s.shakeY) > 0.1) {
        nonZeroCount++;
      }
    }
    expect(nonZeroCount).toBeGreaterThan(100);
  });

  it('applies camera transform cleanly onto a Canvas2D context', () => {
    const { ctx, calls } = createMockCanvasContext();
    const transform = evaluateCameraTransform(
      { zoomStart: 1.2, panXStart: 0.1, panYStart: -0.05, tiltStartDeg: 5 },
      0,
      0,
      1000,
      500,
    );
    applyCameraTransform(ctx, 1000, 500, transform);

    const methods = calls.map((c) => c.method);
    expect(methods).toEqual(['translate', 'rotate', 'scale', 'translate']);
    expect(calls[0].args).toEqual([600, 225]);
    expect(calls[2].args).toEqual([1.2, 1.2]);
    expect(calls[3].args).toEqual([-500, -250]);
  });
});
