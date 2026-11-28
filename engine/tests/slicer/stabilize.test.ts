import { describe, expect, it } from 'vitest';
import type { PixelBuffer } from '../../src/core/types.js';
import {
  computeFrameAlignment,
  cropAndResizeCell,
  translateBuffer,
} from '../../src/slicer/stabilize.js';

/**
 * Evaluate a continuous 2D synthetic scene with multi-scale smooth waves + crisp Gaussian blobs
 * and diagonal landmarks so exact sub-pixel shifted ground-truth frames can be sampled analytically.
 */
function sampleContinuousScene(x: number, y: number, brightnessScale = 1, brightnessBias = 0): [number, number, number] {
  const w1 = Math.sin(x * 0.14) * Math.cos(y * 0.11) * 45;
  const w2 = Math.sin((x * 0.21 + y * 0.17) + 0.7) * 30;
  const w3 = Math.cos((x * 0.07 - y * 0.09)) * 25;

  // Sharp asymmetric Gaussian landmarks so alignment has an unambiguous global peak
  const blob1 = 90 * Math.exp(-((x - 42) ** 2 + (y - 36) ** 2) / 42);
  const blob2 = -70 * Math.exp(-((x - 84) ** 2 + (y - 68) ** 2) / 55);
  const blob3 = 75 * Math.exp(-((x - 62) ** 2 + (y - 82) ** 2) / 36);

  const baseR = 115 + w1 + blob1 + blob2 * 0.4;
  const baseG = 118 + w2 + blob3 + w3 * 0.5;
  const baseB = 122 + w3 - blob1 * 0.3 + blob2;

  const r = Math.max(0, Math.min(255, Math.round(baseR * brightnessScale + brightnessBias)));
  const g = Math.max(0, Math.min(255, Math.round(baseG * brightnessScale + brightnessBias)));
  const b = Math.max(0, Math.min(255, Math.round(baseB * brightnessScale + brightnessBias)));
  return [r, g, b];
}

function renderScene(
  width: number,
  height: number,
  contentShiftX = 0,
  contentShiftY = 0,
  brightnessScale = 1,
  brightnessBias = 0,
): PixelBuffer {
  const data = new Uint8ClampedArray(width * height * 4);
  for (let y = 0; y < height; y++) {
    for (let x = 0; x < width; x++) {
      // Shifting content by (+contentShiftX, +contentShiftY) samples scene at (x - shiftX, y - shiftY)
      const [r, g, b] = sampleContinuousScene(
        x - contentShiftX,
        y - contentShiftY,
        brightnessScale,
        brightnessBias,
      );
      const idx = (y * width + x) * 4;
      data[idx] = r;
      data[idx + 1] = g;
      data[idx + 2] = b;
      data[idx + 3] = 255;
    }
  }
  return { width, height, data };
}

function computeInteriorRmse(a: PixelBuffer, b: PixelBuffer, margin: number): number {
  let sumSq = 0;
  let count = 0;
  for (let y = margin; y < a.height - margin; y++) {
    for (let x = margin; x < a.width - margin; x++) {
      const idx = (y * a.width + x) * 4;
      for (let c = 0; c < 3; c++) {
        const diff = a.data[idx + c] - b.data[idx + c];
        sumSq += diff * diff;
        count++;
      }
    }
  }
  return Math.sqrt(sumSq / Math.max(1, count));
}

describe('stabilize (NCC alignment, translateBuffer, cropAndResizeCell)', () => {
  it('returns exact zero-shift identity for identical frames', () => {
    const ref = renderScene(128, 128, 0, 0);
    const copy: PixelBuffer = { width: 128, height: 128, data: new Uint8ClampedArray(ref.data) };

    const offset = computeFrameAlignment(ref, copy, { maxShiftPx: 12 });
    expect(offset.dx).toBe(0);
    expect(offset.dy).toBe(0);
    expect(offset.score).toBeCloseTo(1, 5);

    const translated = translateBuffer(copy, 0, 0);
    expect(translated.data).toEqual(ref.data);
    expect(translated.data).not.toBe(copy.data);
  });

  it('recovers integer pixel shifts accurately and aligns frame back to reference', () => {
    const ref = renderScene(128, 128, 0, 0);
    const cases: Array<[number, number]> = [
      [5, -3],
      [-7, 4],
      [9, 6],
      [-4, -8],
    ];

    for (const [shiftX, shiftY] of cases) {
      const shifted = renderScene(128, 128, shiftX, shiftY);
      const offset = computeFrameAlignment(ref, shifted, { maxShiftPx: 12 });

      // Alignment translation must invert the content shift: dx ≈ -shiftX, dy ≈ -shiftY
      expect(Math.abs(offset.dx - -shiftX)).toBeLessThan(0.25);
      expect(Math.abs(offset.dy - -shiftY)).toBeLessThan(0.25);
      expect(offset.score).toBeGreaterThan(0.95);

      const beforeRmse = computeInteriorRmse(ref, shifted, 14);
      const aligned = translateBuffer(shifted, offset.dx, offset.dy);
      const afterRmse = computeInteriorRmse(ref, aligned, 14);
      expect(afterRmse).toBeLessThan(2.5);
      expect(afterRmse).toBeLessThan(beforeRmse * 0.15);
    }
  });

  it('recovers sub-pixel shifts within < 0.5px via parabolic refinement', () => {
    const ref = renderScene(128, 128, 0, 0);
    const subpixelCases: Array<[number, number]> = [
      [3.4, -2.7],
      [-4.25, 1.65],
      [0.35, -0.4],
      [-2.6, -5.3],
    ];

    for (const [shiftX, shiftY] of subpixelCases) {
      const shifted = renderScene(128, 128, shiftX, shiftY);
      const offset = computeFrameAlignment(ref, shifted, { maxShiftPx: 12 });

      expect(Math.abs(offset.dx - -shiftX)).toBeLessThan(0.5);
      expect(Math.abs(offset.dy - -shiftY)).toBeLessThan(0.5);
      expect(offset.score).toBeGreaterThan(0.95);
    }
  });

  it('remains accurate under brightness and contrast drift', () => {
    const ref = renderScene(128, 128, 0, 0, 1.0, 0);
    const driftedAndShifted = renderScene(128, 128, 4.3, -3.2, 0.72, 28);

    const offset = computeFrameAlignment(ref, driftedAndShifted, { maxShiftPx: 12 });
    expect(Math.abs(offset.dx - -4.3)).toBeLessThan(0.5);
    expect(Math.abs(offset.dy - 3.2)).toBeLessThan(0.5);
    expect(offset.score).toBeGreaterThan(0.9);
  });

  it('uses coarse-to-fine pyramid accurately on larger frames', () => {
    const ref = renderScene(320, 220, 0, 0);
    const shifted = renderScene(320, 220, 11.3, -7.6);

    const offset = computeFrameAlignment(ref, shifted, { maxShiftPx: 16 });
    expect(Math.abs(offset.dx - -11.3)).toBeLessThan(0.5);
    expect(Math.abs(offset.dy - 7.6)).toBeLessThan(0.5);
    expect(offset.score).toBeGreaterThan(0.95);
  });

  it('clamps boundary pixels safely during translateBuffer without wrap or NaN', () => {
    const width = 16;
    const height = 12;
    const data = new Uint8ClampedArray(width * height * 4);
    for (let y = 0; y < height; y++) {
      for (let x = 0; x < width; x++) {
        const i = (y * width + x) * 4;
        data[i] = x * 15 + 10;
        data[i + 1] = y * 20 + 5;
        data[i + 2] = 180;
        data[i + 3] = 255;
      }
    }
    const src: PixelBuffer = { width, height, data };

    // Positive shift: left/top exposed border must clamp to column 0 / row 0
    const shiftedPos = translateBuffer(src, 4, 3);
    expect(shiftedPos.data[0]).toBe(10); // x=0 clamped
    expect(shiftedPos.data[1]).toBe(5); // y=0 clamped
    expect(shiftedPos.data[3]).toBe(255);
    // Pixel (4, 3) should match original (0, 0)
    const dstIdx = (3 * width + 4) * 4;
    expect(shiftedPos.data[dstIdx]).toBe(10);
    expect(shiftedPos.data[dstIdx + 1]).toBe(5);

    // Negative sub-pixel shift: bottom-right exposed border clamps to (width-1, height-1)
    const shiftedNeg = translateBuffer(src, -3.5, -2.5);
    const brIdx = ((height - 1) * width + (width - 1)) * 4;
    expect(shiftedNeg.data[brIdx]).toBe((width - 1) * 15 + 10);
    expect(shiftedNeg.data[brIdx + 1]).toBe((height - 1) * 20 + 5);
    expect(shiftedNeg.data[brIdx + 3]).toBe(255);
  });

  it('crops bit-exactly on integer rects and resizes smoothly with bilinear interpolation', () => {
    const src = renderScene(64, 48, 0, 0);

    const exactCrop = cropAndResizeCell(src, { x: 10, y: 8, width: 24, height: 16 });
    expect(exactCrop.width).toBe(24);
    expect(exactCrop.height).toBe(16);
    for (let y = 0; y < 16; y++) {
      for (let x = 0; x < 24; x++) {
        const sIdx = ((y + 8) * 64 + (x + 10)) * 4;
        const dIdx = (y * 24 + x) * 4;
        expect(exactCrop.data[dIdx]).toBe(src.data[sIdx]);
        expect(exactCrop.data[dIdx + 1]).toBe(src.data[sIdx + 1]);
        expect(exactCrop.data[dIdx + 2]).toBe(src.data[sIdx + 2]);
        expect(exactCrop.data[dIdx + 3]).toBe(src.data[sIdx + 3]);
      }
    }

    const resized = cropAndResizeCell(src, { x: 0, y: 0, width: 64, height: 48 }, 32, 24);
    expect(resized.width).toBe(32);
    expect(resized.height).toBe(24);
    expect(resized.data.length).toBe(32 * 24 * 4);
  });

  it('handles flat uniform frames safely with zero shift', () => {
    const flat1: PixelBuffer = {
      width: 64,
      height: 64,
      data: new Uint8ClampedArray(64 * 64 * 4).fill(120),
    };
    const flat2: PixelBuffer = {
      width: 64,
      height: 64,
      data: new Uint8ClampedArray(64 * 64 * 4).fill(140),
    };
    const offset = computeFrameAlignment(flat1, flat2, { maxShiftPx: 8 });
    expect(offset).toEqual({ dx: 0, dy: 0, score: 1 });
  });

  it('rejects invalid parameters', () => {
    const buf = renderScene(32, 32, 0, 0);
    expect(() => translateBuffer(buf, Number.NaN, 0)).toThrow(RangeError);
    expect(() => computeFrameAlignment(buf, buf, { maxShiftPx: -2 })).toThrow(RangeError);
    expect(() => cropAndResizeCell(buf, { x: 0, y: 0, width: 0, height: 10 })).toThrow(RangeError);
  });
});
