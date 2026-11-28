import { describe, expect, it } from 'vitest';
import type { ColorStats, PixelBuffer } from '../../src/core/types.js';
import {
  computeColorStats,
  matchFrameColor,
  matchSequenceColors,
} from '../../src/slicer/colorMatch.js';

function makeTwoToneBuffer(
  width: number,
  height: number,
  colorA: [number, number, number, number],
  colorB: [number, number, number, number],
): PixelBuffer {
  const data = new Uint8ClampedArray(width * height * 4);
  const total = width * height;
  for (let i = 0; i < total; i++) {
    const c = i < total / 2 ? colorA : colorB;
    const o = i * 4;
    data[o] = c[0];
    data[o + 1] = c[1];
    data[o + 2] = c[2];
    data[o + 3] = c[3];
  }
  return { width, height, data };
}

function makeRichFrame(
  width: number,
  height: number,
  biasR: number,
  biasG: number,
  biasB: number,
  scaleR: number,
  scaleG: number,
  scaleB: number,
): PixelBuffer {
  const data = new Uint8ClampedArray(width * height * 4);
  for (let y = 0; y < height; y++) {
    for (let x = 0; x < width; x++) {
      const p = Math.sin(x * 0.25) * Math.cos(y * 0.22);
      const q = Math.sin((x + y) * 0.18);
      const o = (y * width + x) * 4;
      data[o] = Math.max(0, Math.min(255, Math.round(biasR + p * scaleR)));
      data[o + 1] = Math.max(0, Math.min(255, Math.round(biasG + q * scaleG)));
      data[o + 2] = Math.max(0, Math.min(255, Math.round(biasB + (p - q) * 0.5 * scaleB)));
      // Varied non-trivial alpha to confirm alpha preservation
      data[o + 3] = 100 + ((x * 7 + y * 13) % 155);
    }
  }
  return { width, height, data };
}

function makeFlatFrame(width: number, height: number, r: number, g: number, b: number, a = 255): PixelBuffer {
  const data = new Uint8ClampedArray(width * height * 4);
  for (let i = 0; i < data.length; i += 4) {
    data[i] = r;
    data[i + 1] = g;
    data[i + 2] = b;
    data[i + 3] = a;
  }
  return { width, height, data };
}

describe('colorMatch (computeColorStats, matchFrameColor, matchSequenceColors)', () => {
  it('computes exact per-channel RGB mean and population standard deviation', () => {
    // Half pixels (60, 100, 140), half pixels (100, 180, 180)
    // Means: (80, 140, 160), Stds: (20, 40, 20)
    const buf = makeTwoToneBuffer(16, 16, [60, 100, 140, 255], [100, 180, 180, 128]);
    const stats = computeColorStats(buf);

    expect(stats.meanR).toBeCloseTo(80, 6);
    expect(stats.meanG).toBeCloseTo(140, 6);
    expect(stats.meanB).toBeCloseTo(160, 6);
    expect(stats.stdR).toBeCloseTo(20, 6);
    expect(stats.stdG).toBeCloseTo(40, 6);
    expect(stats.stdB).toBeCloseTo(20, 6);
  });

  it('returns exact non-mutating identity when strength = 0', () => {
    const src = makeRichFrame(32, 32, 80, 95, 110, 20, 25, 30);
    const refStats: ColorStats = {
      meanR: 160,
      meanG: 150,
      meanB: 140,
      stdR: 45,
      stdG: 40,
      stdB: 35,
    };

    const result = matchFrameColor(src, refStats, 0);
    expect(result.data).toEqual(src.data);
    expect(result.data).not.toBe(src.data);
  });

  it('matches brightness and contrast drift closely at strength = 1 while preserving alpha', () => {
    const ref = makeRichFrame(64, 64, 145, 130, 115, 42, 36, 32);
    const drifted = makeRichFrame(64, 64, 85, 100, 145, 18, 22, 16);

    const refStats = computeColorStats(ref);
    const matched = matchFrameColor(drifted, refStats, 1);
    const matchedStats = computeColorStats(matched);

    expect(Math.abs(matchedStats.meanR - refStats.meanR)).toBeLessThan(1.0);
    expect(Math.abs(matchedStats.meanG - refStats.meanG)).toBeLessThan(1.0);
    expect(Math.abs(matchedStats.meanB - refStats.meanB)).toBeLessThan(1.0);
    expect(Math.abs(matchedStats.stdR - refStats.stdR)).toBeLessThan(1.0);
    expect(Math.abs(matchedStats.stdG - refStats.stdG)).toBeLessThan(1.0);
    expect(Math.abs(matchedStats.stdB - refStats.stdB)).toBeLessThan(1.0);

    // Verify alpha channel is 100% preserved
    for (let i = 3; i < drifted.data.length; i += 4) {
      expect(matched.data[i]).toBe(drifted.data[i]);
    }
  });

  it('blends smoothly at intermediate strength = 0.5', () => {
    const src = makeRichFrame(48, 48, 80, 90, 100, 20, 20, 20);
    const ref = makeRichFrame(48, 48, 160, 150, 140, 40, 40, 40);
    const srcStats = computeColorStats(src);
    const refStats = computeColorStats(ref);

    const half = matchFrameColor(src, refStats, 0.5);
    const halfStats = computeColorStats(half);

    expect(halfStats.meanR).toBeCloseTo((srcStats.meanR + refStats.meanR) / 2, 0);
    expect(halfStats.meanG).toBeCloseTo((srcStats.meanG + refStats.meanG) / 2, 0);
    expect(halfStats.meanB).toBeCloseTo((srcStats.meanB + refStats.meanB) / 2, 0);
    expect(halfStats.stdR).toBeGreaterThan(srcStats.stdR);
    expect(halfStats.stdR).toBeLessThan(refStats.stdR);
  });

  it('guards against zero-variance flat source and flat reference frames without NaN or overflow', () => {
    const flatSrc = makeFlatFrame(32, 32, 60, 80, 100, 222);
    const texturedRef = makeRichFrame(32, 32, 150, 140, 130, 35, 30, 25);
    const refStats = computeColorStats(texturedRef);

    // Flat source -> textured reference
    const fromFlat = matchFrameColor(flatSrc, refStats, 1);
    const fromFlatStats = computeColorStats(fromFlat);
    expect(Number.isFinite(fromFlatStats.meanR)).toBe(true);
    expect(Math.abs(fromFlatStats.meanR - refStats.meanR)).toBeLessThan(1.0);
    expect(Math.abs(fromFlatStats.meanG - refStats.meanG)).toBeLessThan(1.0);
    expect(Math.abs(fromFlatStats.meanB - refStats.meanB)).toBeLessThan(1.0);
    expect(fromFlatStats.stdR).toBe(0);
    expect(fromFlat.data[3]).toBe(222);

    // Textured source -> flat reference
    const flatRefStats = computeColorStats(flatSrc);
    const toFlat = matchFrameColor(texturedRef, flatRefStats, 1);
    const toFlatStats = computeColorStats(toFlat);
    expect(Math.abs(toFlatStats.meanR - 60)).toBeLessThan(1.0);
    expect(Math.abs(toFlatStats.meanG - 80)).toBeLessThan(1.0);
    expect(Math.abs(toFlatStats.meanB - 100)).toBeLessThan(1.0);
    expect(toFlatStats.stdR).toBeLessThan(1.0);

    // Flat source -> flat reference at strength 0.5
    const flatToFlat = matchFrameColor(makeFlatFrame(16, 16, 100, 100, 100), flatRefStats, 0.5);
    expect(flatToFlat.data[0]).toBe(80); // midpoint of 100 and 60
    expect(flatToFlat.data[1]).toBe(90); // midpoint of 100 and 80
    expect(flatToFlat.data[2]).toBe(100); // midpoint of 100 and 100
  });

  it('normalizes an entire sequence against referenceFrameIndex while preserving reference verbatim', () => {
    const f0 = makeRichFrame(40, 40, 80, 85, 90, 18, 20, 22);
    const f1 = makeRichFrame(40, 40, 140, 135, 125, 36, 32, 28);
    const f2 = makeRichFrame(40, 40, 190, 175, 160, 24, 20, 18);

    const res = matchSequenceColors([f0, f1, f2], { referenceFrameIndex: 1, strength: 1 });
    expect(res.frames).toHaveLength(3);
    expect(res.frameStats).toHaveLength(3);

    // Reference frame (index 1) must be byte-exact
    expect(res.frames[1].data).toEqual(f1.data);
    expect(res.frames[1].data).not.toBe(f1.data);

    // Other frames now closely match reference exposure & contrast
    for (const i of [0, 2]) {
      expect(Math.abs(res.frameStats[i].meanR - res.referenceStats.meanR)).toBeLessThan(1.5);
      expect(Math.abs(res.frameStats[i].meanG - res.referenceStats.meanG)).toBeLessThan(1.5);
      expect(Math.abs(res.frameStats[i].stdR - res.referenceStats.stdR)).toBeLessThan(1.5);
    }

    // Empty sequence handled safely
    const empty = matchSequenceColors([]);
    expect(empty.frames).toEqual([]);
    expect(empty.frameStats).toEqual([]);
  });

  it('validates invalid strength and referenceFrameIndex', () => {
    const f0 = makeFlatFrame(16, 16, 50, 50, 50);
    const stats = computeColorStats(f0);
    expect(() => matchFrameColor(f0, stats, Number.NaN)).toThrow(RangeError);
    expect(() => matchSequenceColors([f0], { referenceFrameIndex: 2 })).toThrow(RangeError);
    expect(() => matchSequenceColors([f0], { referenceFrameIndex: -1 })).toThrow(RangeError);
  });
});
