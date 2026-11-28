import { describe, expect, it } from 'vitest';
import {
  applyFilmicGradeToCanvas,
  applyFilmicToneMap,
  applyPracticalHalation,
  applyVfxOverlay,
  buildFilmicToneMapLut,
  mergeVfxConfigs,
} from '../../src/compositor/index.js';
import type { PixelBuffer } from '../../src/core/types.js';
import { createMockCanvasContext } from './mockCanvas.js';

function makeSolidBuffer(
  width: number,
  height: number,
  rgba: [number, number, number, number],
): PixelBuffer {
  const data = new Uint8ClampedArray(width * height * 4);
  for (let i = 0; i < width * height; i++) {
    data[i * 4] = rgba[0];
    data[i * 4 + 1] = rgba[1];
    data[i * 4 + 2] = rgba[2];
    data[i * 4 + 3] = rgba[3];
  }
  return { width, height, data };
}

describe('filmicVfx: buildFilmicToneMapLut', () => {
  it('returns an exact 256-entry identity LUT when strength <= 0 or NaN', () => {
    for (const s of [0, -0.5, Number.NaN, Number.NEGATIVE_INFINITY]) {
      const lut = buildFilmicToneMapLut(s);
      expect(lut).toBeInstanceOf(Uint8Array);
      expect(lut.length).toBe(256);
      for (let i = 0; i < 256; i++) {
        expect(lut[i]).toBe(i);
      }
    }
  });

  it('anchors 0 -> 0 and 255 -> 255 and remains strictly monotonic across all strengths', () => {
    for (const s of [0.15, 0.45, 0.75, 1.0, 2.5]) {
      const lut = buildFilmicToneMapLut(s);
      expect(lut.length).toBe(256);
      expect(lut[0]).toBe(0);
      expect(lut[255]).toBe(255);
      for (let i = 0; i < 255; i++) {
        expect(lut[i]).toBeLessThanOrEqual(lut[i + 1]);
      }
    }
  });

  it('clamps strength > 1 identically to strength === 1', () => {
    const atOne = buildFilmicToneMapLut(1.0);
    const aboveOne = buildFilmicToneMapLut(3.0);
    expect(Array.from(aboveOne)).toEqual(Array.from(atOne));
  });

  it('exhibits filmic S-curve behavior: deepens dark shadows and smoothly rolls off highlight slope', () => {
    const lut = buildFilmicToneMapLut(1.0);

    // Shadows deepen gently (toe below identity)
    expect(lut[32]).toBeLessThan(32);
    expect(lut[52]).toBeLessThan(52);
    // Mid-gray stays anchored near neutral pivot
    expect(Math.abs(lut[122] - 122)).toBeLessThanOrEqual(2);
    // Mid-highs have clean filmic lift while top highlights roll off smoothly (smaller delta near 255 than midtones)
    const midSlope = lut[140] - lut[120];
    const highlightSlope = lut[255] - lut[235];
    expect(highlightSlope).toBeLessThan(midSlope);
    expect(highlightSlope).toBeLessThan(20);
  });
});

describe('filmicVfx: applyFilmicToneMap', () => {
  it('returns an exact non-mutating copy at strength 0', () => {
    const src: PixelBuffer = {
      width: 2,
      height: 2,
      data: new Uint8ClampedArray([
        15, 45, 90, 255, 128, 180, 240, 200,
        0, 255, 64, 128, 220, 100, 30, 77,
      ]),
    };

    const out = applyFilmicToneMap(src, 0);
    expect(out.data).not.toBe(src.data);
    expect(Array.from(out.data)).toEqual(Array.from(src.data));
  });

  it('transforms RGB via the filmic LUT without mutating input and preserves alpha verbatim', () => {
    const src: PixelBuffer = {
      width: 2,
      height: 1,
      data: new Uint8ClampedArray([40, 128, 210, 173, 0, 255, 60, 42]),
    };
    const originalCopy = Array.from(src.data);

    const out = applyFilmicToneMap(src, 0.7);
    const lut = buildFilmicToneMapLut(0.7);

    // Input buffer strictly untouched
    expect(Array.from(src.data)).toEqual(originalCopy);
    // Output matches LUT exactly on RGB
    expect(out.data[0]).toBe(lut[40]);
    expect(out.data[1]).toBe(lut[128]);
    expect(out.data[2]).toBe(lut[210]);
    expect(out.data[3]).toBe(173);
    expect(out.data[4]).toBe(0);
    expect(out.data[5]).toBe(255);
    expect(out.data[6]).toBe(lut[60]);
    expect(out.data[7]).toBe(42);
  });

  it('handles degenerate 0x0 and short buffers safely', () => {
    const empty = applyFilmicToneMap({ width: 0, height: 0, data: new Uint8ClampedArray(0) }, 0.5);
    expect(empty.width).toBe(0);
    expect(empty.height).toBe(0);
    expect(empty.data.length).toBe(0);
  });
});

describe('filmicVfx: applyPracticalHalation', () => {
  it('returns an exact non-mutating copy when strength <= 0 or NaN', () => {
    const src = makeSolidBuffer(6, 6, [255, 255, 255, 215]);
    for (const s of [0, -0.3, Number.NaN]) {
      const out = applyPracticalHalation(src, s);
      expect(out.data).not.toBe(src.data);
      expect(Array.from(out.data)).toEqual(Array.from(src.data));
    }
  });

  it('has strictly zero effect on dark and midtone buffers below the 0.82 luma threshold', () => {
    // Midtone warm indoor scene (~0.55 luma, well below 0.82)
    const midtone = makeSolidBuffer(16, 16, [160, 130, 110, 255]);
    const outMid = applyPracticalHalation(midtone, 1.0);
    expect(Array.from(outMid.data)).toEqual(Array.from(midtone.data));

    // Dark night buffer (~0.10 luma)
    const dark = makeSolidBuffer(16, 16, [20, 28, 35, 190]);
    const outDark = applyPracticalHalation(dark, 1.0);
    expect(Array.from(outDark.data)).toEqual(Array.from(dark.data));
  });

  it('creates a warm red-orange-amber halo (R > G > B) strictly around bright highlights while leaving distant dark pixels untouched', () => {
    const w = 16;
    const h = 16;
    const buf = makeSolidBuffer(w, h, [16, 16, 16, 200]);

    // Place a 2x2 practical lamp highlight at the center (x=7..8, y=7..8)
    for (let y = 7; y <= 8; y++) {
      for (let x = 7; x <= 8; x++) {
        const idx = (y * w + x) * 4;
        buf.data[idx] = 255;
        buf.data[idx + 1] = 255;
        buf.data[idx + 2] = 255;
        buf.data[idx + 3] = 240;
      }
    }

    const originalSnapshot = Array.from(buf.data);
    const out = applyPracticalHalation(buf, 0.85);

    // Original buffer not mutated
    expect(Array.from(buf.data)).toEqual(originalSnapshot);

    // Adjacent pixel (x=6, y=7) receives warm red-orange-amber halo (R > G > B > base 16)
    const adjIdx = (7 * w + 6) * 4;
    const adjR = out.data[adjIdx];
    const adjG = out.data[adjIdx + 1];
    const adjB = out.data[adjIdx + 2];
    expect(adjR).toBeGreaterThan(16);
    expect(adjR).toBeGreaterThan(adjG);
    expect(adjG).toBeGreaterThan(adjB);
    // Warm amber bias means no magenta wash: B increase is much smaller than R increase
    expect(adjR - 16).toBeGreaterThan((adjB - 16) * 3);
    // Alpha preserved strictly on both neighbor and highlight pixels
    expect(out.data[adjIdx + 3]).toBe(200);
    expect(out.data[(7 * w + 7) * 4 + 3]).toBe(240);

    // Distant corner (0, 0) outside halo radius remains strictly untouched
    expect(out.data[0]).toBe(16);
    expect(out.data[1]).toBe(16);
    expect(out.data[2]).toBe(16);
    expect(out.data[3]).toBe(200);
  });

  it('respects a custom luma threshold parameter', () => {
    const buf = makeSolidBuffer(12, 12, [10, 10, 10, 255]);
    // Pixel with luma ~0.70 (180/255): untouched at default 0.82, triggers halation at threshold 0.6
    const centerIdx = (6 * 12 + 6) * 4;
    buf.data[centerIdx] = 180;
    buf.data[centerIdx + 1] = 180;
    buf.data[centerIdx + 2] = 180;

    const atDefault = applyPracticalHalation(buf, 0.9);
    expect(Array.from(atDefault.data)).toEqual(Array.from(buf.data));

    const atLowerThresh = applyPracticalHalation(buf, 0.9, 0.6);
    const neighborIdx = (6 * 12 + 5) * 4;
    expect(atLowerThresh.data[neighborIdx]).toBeGreaterThan(10);
  });

  it('handles 0x0 and 1x1 buffers safely', () => {
    const empty = applyPracticalHalation({ width: 0, height: 0, data: new Uint8ClampedArray(0) }, 0.8);
    expect(empty.data.length).toBe(0);

    const single = applyPracticalHalation(
      { width: 1, height: 1, data: new Uint8ClampedArray([255, 255, 255, 180]) },
      0.5,
    );
    expect(single.data[3]).toBe(180);
    expect(single.data[0]).toBe(255);
  });
});

describe('filmicVfx: applyFilmicGradeToCanvas, mergeVfxConfigs & applyVfxOverlay', () => {
  it('applies both filmicToneMap and halation in a single getImageData -> putImageData round-trip', () => {
    const buf = makeSolidBuffer(12, 12, [40, 40, 40, 255]);
    const center = (6 * 12 + 6) * 4;
    buf.data[center] = 255;
    buf.data[center + 1] = 255;
    buf.data[center + 2] = 255;

    const mock = createMockCanvasContext({ pixelBuffer: buf });
    const applied = applyFilmicGradeToCanvas(mock.ctx, 12, 12, 0.5, 0.6);

    expect(applied).toBe(true);
    expect(mock.calls.filter((c) => c.method === 'getImageData')).toHaveLength(1);
    expect(mock.calls.filter((c) => c.method === 'putImageData')).toHaveLength(1);

    const out = mock.getBuffer()!;
    // Distant dark pixel (0,0) deepened by filmic S-curve
    expect(out.data[0]).toBeLessThan(40);
    // Neighbor of highlight has warm R > B tint from halation
    const adj = (6 * 12 + 5) * 4;
    expect(out.data[adj]).toBeGreaterThan(out.data[adj + 2]);
  });

  it('supports explicit sub-viewport backing-store region and skips gracefully on zero/empty/tainted/minimal canvases', () => {
    const regionMock = createMockCanvasContext();
    const ok = applyFilmicGradeToCanvas(regionMock.ctx, 640, 360, 0.45, 0.22, {
      x: 640,
      y: 360,
      width: 640,
      height: 360,
    });
    expect(ok).toBe(true);
    expect(regionMock.calls.find((c) => c.method === 'getImageData')?.args).toEqual([
      640, 360, 640, 360,
    ]);
    expect(regionMock.calls.find((c) => c.method === 'putImageData')?.args).toEqual([
      640, 360, 640, 360,
    ]);

    const zeroMock = createMockCanvasContext();
    expect(applyFilmicGradeToCanvas(zeroMock.ctx, 100, 100, 0, 0)).toBe(false);
    expect(zeroMock.calls).toHaveLength(0);

    const emptyRegionMock = createMockCanvasContext();
    expect(
      applyFilmicGradeToCanvas(emptyRegionMock.ctx, 100, 100, 0.5, 0.2, {
        x: 0,
        y: 0,
        width: 0,
        height: 100,
      }),
    ).toBe(false);

    const tainted = createMockCanvasContext({ throwOnGetImageData: true });
    expect(applyFilmicGradeToCanvas(tainted.ctx, 16, 16, 0.45, 0.22)).toBe(false);

    const minimal = createMockCanvasContext({ omitImageDataMethods: true });
    expect(applyFilmicGradeToCanvas(minimal.ctx, 16, 16, 0.45, 0.22)).toBe(false);
  });

  it('mergeVfxConfigs merges filmicToneMap and halation while honoring explicit 0 overrides', () => {
    const merged = mergeVfxConfigs(
      { filmicToneMap: 0.45, halation: 0.22, casSharpen: 0.15, vignette: 0.2 },
      { filmicToneMap: 0, halation: 0.1 },
      { halation: 0 },
    );
    expect(merged.filmicToneMap).toBe(0);
    expect(merged.halation).toBe(0);
    expect(merged.casSharpen).toBe(0.15);
    expect(merged.vignette).toBe(0.2);
  });

  it('wires filmicToneMap and halation cleanly through applyVfxOverlay without breaking zero-cost no-op when disabled', () => {
    const buf = makeSolidBuffer(8, 8, [50, 50, 50, 255]);
    const activeMock = createMockCanvasContext({ pixelBuffer: buf });
    applyVfxOverlay(activeMock.ctx, 8, 8, { filmicToneMap: 0.5, halation: 0.2 }, 0.5);
    expect(activeMock.calls.filter((c) => c.method === 'getImageData')).toHaveLength(1);
    expect(activeMock.getBuffer()!.data[0]).toBeLessThan(50);
    expect(activeMock.saveDepth()).toBe(0);

    // When both are 0 / omitted, applyVfxOverlay never invokes getImageData
    const idleMock = createMockCanvasContext({ pixelBuffer: buf });
    applyVfxOverlay(idleMock.ctx, 8, 8, { vignette: 0.2, filmicToneMap: 0, halation: 0 }, 0.5);
    expect(idleMock.calls.filter((c) => c.method === 'getImageData')).toHaveLength(0);
    expect(idleMock.saveDepth()).toBe(0);
  });
});
