import { describe, expect, it } from 'vitest';
import {
  applyCasSharpen,
  applyCasToCanvas,
  applyVfxOverlay,
  computeLetterboxGeometry,
  mergeVfxConfigs,
  type ExtendedVfxConfig,
} from '../../src/compositor/vfx.js';
import type { PixelBuffer } from '../../src/core/types.js';
import { createMockCanvasContext } from './mockCanvas.js';

function makeSolidBuffer(width: number, height: number, rgba: [number, number, number, number]): PixelBuffer {
  const data = new Uint8ClampedArray(width * height * 4);
  for (let i = 0; i < width * height; i++) {
    data[i * 4] = rgba[0];
    data[i * 4 + 1] = rgba[1];
    data[i * 4 + 2] = rgba[2];
    data[i * 4 + 3] = rgba[3];
  }
  return { width, height, data };
}

describe('vfx: applyCasSharpen', () => {
  it('returns an exact non-mutating copy when strength is 0, negative, or NaN', () => {
    const src: PixelBuffer = {
      width: 3,
      height: 3,
      data: new Uint8ClampedArray([
        20, 40, 60, 255, 80, 100, 120, 200, 140, 160, 180, 128,
        50, 70, 90, 255, 190, 130, 110, 255, 60, 80, 100, 255,
        10, 20, 30, 255, 90, 110, 130, 255, 220, 210, 200, 255,
      ]),
    };

    for (const s of [0, -0.5, Number.NaN, Number.NEGATIVE_INFINITY]) {
      const result = applyCasSharpen(src, s);
      expect(result.width).toBe(3);
      expect(result.height).toBe(3);
      expect(result.data).not.toBe(src.data);
      expect(Array.from(result.data)).toEqual(Array.from(src.data));
    }
  });

  it('leaves uniform flat regions strictly unchanged and preserves alpha verbatim', () => {
    const flat = makeSolidBuffer(5, 5, [123, 87, 201, 177]);
    const sharpened = applyCasSharpen(flat, 1.0);
    expect(Array.from(sharpened.data)).toEqual(Array.from(flat.data));
  });

  it('enhances mid-contrast detail while clamping safely to [0..255] with zero NaN', () => {
    // 5x5 image with moderate-contrast center peak (160 surrounded by 100)
    const width = 5;
    const height = 5;
    const data = new Uint8ClampedArray(width * height * 4);
    for (let y = 0; y < height; y++) {
      for (let x = 0; x < width; x++) {
        const idx = (y * width + x) * 4;
        const isCenter = x === 2 && y === 2;
        const v = isCenter ? 160 : 100;
        data[idx] = v;
        data[idx + 1] = v;
        data[idx + 2] = v;
        data[idx + 3] = isCenter ? 210 : 255;
      }
    }

    const src: PixelBuffer = { width, height, data };
    const sharpened = applyCasSharpen(src, 0.8);
    const centerIdx = (2 * width + 2) * 4;

    // Moderate-contrast center peak should get sharper (brighter than 160)
    expect(sharpened.data[centerIdx]).toBeGreaterThan(160);
    // Alpha preserved strictly
    expect(sharpened.data[centerIdx + 3]).toBe(210);
    // Source not mutated
    expect(src.data[centerIdx]).toBe(160);

    // All bytes strictly finite integers in [0, 255]
    for (let i = 0; i < sharpened.data.length; i++) {
      const b = sharpened.data[i];
      expect(Number.isFinite(b)).toBe(true);
      expect(Number.isInteger(b)).toBe(true);
      expect(b).toBeGreaterThanOrEqual(0);
      expect(b).toBeLessThanOrEqual(255);
    }
  });

  it('adapts down on extreme 0/255 edges to prevent ringing and handles >1 strength safely', () => {
    // Pure checkerboard of 0 and 255
    const width = 4;
    const height = 4;
    const data = new Uint8ClampedArray(width * height * 4);
    for (let y = 0; y < height; y++) {
      for (let x = 0; x < width; x++) {
        const idx = (y * width + x) * 4;
        const v = (x + y) % 2 === 0 ? 255 : 0;
        data[idx] = v;
        data[idx + 1] = v;
        data[idx + 2] = v;
        data[idx + 3] = 255;
      }
    }

    const out = applyCasSharpen({ width, height, data }, 5.0);
    // Extreme 0/255 checkerboard has mn=0, mx=1 -> amp=0 -> zero ringing/overshoot
    expect(Array.from(out.data)).toEqual(Array.from(data));
  });

  it('handles degenerate 0x0 and 1x1 pixel buffers safely', () => {
    const empty = applyCasSharpen({ width: 0, height: 0, data: new Uint8ClampedArray(0) }, 1);
    expect(empty.width).toBe(0);
    expect(empty.height).toBe(0);
    expect(empty.data.length).toBe(0);

    const single = applyCasSharpen({ width: 1, height: 1, data: new Uint8ClampedArray([10, 20, 30, 255]) }, 0.7);
    expect(Array.from(single.data)).toEqual([10, 20, 30, 255]);
  });

  it('applyCasToCanvas sharpens pixel buffer on capable context and skips safely otherwise', () => {
    const buf = makeSolidBuffer(4, 4, [100, 100, 100, 255]);
    buf.data[(1 * 4 + 1) * 4] = 170;

    const mock = createMockCanvasContext({ pixelBuffer: buf });
    const applied = applyCasToCanvas(mock.ctx, 4, 4, 0.75);
    expect(applied).toBe(true);
    expect(mock.getBuffer()!.data[(1 * 4 + 1) * 4]).toBeGreaterThan(170);

    const skippedZero = applyCasToCanvas(mock.ctx, 4, 4, 0);
    expect(skippedZero).toBe(false);

    const tainted = createMockCanvasContext({ throwOnGetImageData: true });
    expect(applyCasToCanvas(tainted.ctx, 4, 4, 0.5)).toBe(false);

    const minimal = createMockCanvasContext({ omitImageDataMethods: true });
    expect(applyCasToCanvas(minimal.ctx, 4, 4, 0.5)).toBe(false);
  });

  it('applyCasToCanvas respects explicit backing-store region for getImageData/putImageData', () => {
    const regionMock = createMockCanvasContext();
    const ok = applyCasToCanvas(regionMock.ctx, 639, 359, 0.8, {
      x: 641,
      y: 361,
      width: 639,
      height: 359,
    });
    expect(ok).toBe(true);

    const getCall = regionMock.calls.find((c) => c.method === 'getImageData');
    const putCall = regionMock.calls.find((c) => c.method === 'putImageData');
    expect(getCall?.args).toEqual([641, 361, 639, 359]);
    expect(putCall?.args).toEqual([639, 359, 641, 361]);

    // Empty region skips without invoking getImageData
    const emptyMock = createMockCanvasContext();
    expect(applyCasToCanvas(emptyMock.ctx, 639, 359, 0.8, { x: 100, y: 100, width: 0, height: 359 })).toBe(
      false,
    );
    expect(emptyMock.calls.filter((c) => c.method === 'getImageData')).toHaveLength(0);
  });
});

describe('vfx: computeLetterboxGeometry & mergeVfxConfigs', () => {
  it('computes symmetric letterbox bars and clamps ratio to [0, 0.45]', () => {
    const standard = computeLetterboxGeometry(1920, 1080, 0.1);
    expect(standard.barHeight).toBe(108);
    expect(standard.top).toEqual({ x: 0, y: 0, width: 1920, height: 108 });
    expect(standard.bottom).toEqual({ x: 0, y: 972, width: 1920, height: 108 });
    expect(standard.contentRect).toEqual({ x: 0, y: 108, width: 1920, height: 864 });

    const capped = computeLetterboxGeometry(1280, 720, 0.9);
    expect(capped.barHeight).toBe(Math.round(720 * 0.45));
    expect(capped.contentRect.height).toBeGreaterThan(0);

    const none = computeLetterboxGeometry(1280, 720, 0);
    expect(none.barHeight).toBe(0);
    expect(none.contentRect).toEqual({ x: 0, y: 0, width: 1280, height: 720 });

    const invalid = computeLetterboxGeometry(1280, 720, Number.NaN);
    expect(invalid.barHeight).toBe(0);
  });

  it('merges layered VFX configs while honoring explicit zero overrides', () => {
    const merged = mergeVfxConfigs(
      { bloom: 0.4, vignette: 0.3, grain: 0.2, casSharpen: 0.5, letterboxRatio: 0.1 },
      { bloom: 0, casSharpen: 0.25 },
      { speedLines: 0.6 },
    );
    expect(merged.bloom).toBe(0);
    expect(merged.vignette).toBe(0.3);
    expect(merged.grain).toBe(0.2);
    expect(merged.casSharpen).toBe(0.25);
    expect(merged.letterboxRatio).toBe(0.1);
    expect(merged.speedLines).toBe(0.6);
  });
});

describe('vfx: applyVfxOverlay mock Canvas2D safety', () => {
  it('executes every VFX pass cleanly with balanced save/restore calls', () => {
    const { ctx, calls, saveDepth } = createMockCanvasContext();
    const fullVfx: ExtendedVfxConfig = {
      bloom: 0.45,
      chromaticAberrationPx: 3,
      sirenLightLeak: 0.7,
      sirenFreqHz: 2.5,
      speedLines: 0.5,
      scanlines: 0.35,
      grain: 0.2,
      vignette: 0.4,
      letterboxRatio: 0.08,
    };

    const letterbox = applyVfxOverlay(ctx, 1280, 720, fullVfx, 1.25);
    expect(saveDepth()).toBe(0);
    expect(letterbox.barHeight).toBe(Math.round(720 * 0.08));

    const methods = new Set(calls.map((c) => c.method));
    expect(methods.has('createRadialGradient')).toBe(true);
    expect(methods.has('createLinearGradient')).toBe(true);
    expect(methods.has('fillRect')).toBe(true);
    expect(methods.has('stroke')).toBe(true);

    // Letterbox bars drawn at top and bottom in pure black
    const blackBars = calls.filter(
      (c) =>
        c.method === 'fillRect' &&
        c.args[2] === 1280 &&
        c.args[3] === letterbox.barHeight &&
        c.args[4] === '#000000',
    );
    expect(blackBars.length).toBe(2);
  });

  it('is a safe no-op for undefined VFX or degenerate dimensions', () => {
    const mock1 = createMockCanvasContext();
    applyVfxOverlay(mock1.ctx, 1280, 720, undefined, 0);
    expect(mock1.calls.length).toBe(0);

    const mock2 = createMockCanvasContext();
    applyVfxOverlay(mock2.ctx, 0, 720, { bloom: 0.8, grain: 0.5, vignette: 0.5 }, 1);
    expect(mock2.calls.length).toBe(0);
  });
});
