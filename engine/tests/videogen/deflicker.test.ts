import { mkdtemp, readFile, rm, writeFile } from 'node:fs/promises';
import os from 'node:os';
import path from 'node:path';
import sharp from 'sharp';
import { afterEach, describe, expect, it } from 'vitest';
import {
  applyExposureCorrectionRgb,
  computeRgbChannelStats,
  computeTemporalTargetCurve,
  deflickerFrameDirectory,
  deflickerFramesInMemory,
  type RawRgbFrame,
} from '../../src/videogen/index.js';

const tempDirs: string[] = [];

afterEach(async () => {
  while (tempDirs.length > 0) {
    const dir = tempDirs.pop();
    if (dir) {
      await rm(dir, { recursive: true, force: true });
    }
  }
});

function makeSyntheticRgbFrame(
  width: number,
  height: number,
  meanR: number,
  meanG: number,
  meanB: number,
  contrastAmp: number,
): RawRgbFrame {
  const data = new Uint8Array(width * height * 3);
  for (let y = 0; y < height; y++) {
    for (let x = 0; x < width; x++) {
      // Zero-mean checkerboard + gradient pattern so std scales cleanly with contrastAmp
      const wave = ((x + y) % 2 === 0 ? 1 : -1) * contrastAmp;
      const idx = (y * width + x) * 3;
      data[idx] = Math.max(0, Math.min(255, Math.round(meanR + wave)));
      data[idx + 1] = Math.max(0, Math.min(255, Math.round(meanG + wave)));
      data[idx + 2] = Math.max(0, Math.min(255, Math.round(meanB + wave)));
    }
  }
  return { width, height, data };
}

describe('Temporal Exposure & Contrast Deflicker (src/videogen/deflicker.ts)', () => {
  it('computes exact RGB and Rec.709 luminance mean/std statistics', () => {
    const frame = makeSyntheticRgbFrame(16, 16, 100, 120, 80, 20);
    const stats = computeRgbChannelStats(frame.data);
    expect(stats.meanR).toBeCloseTo(100, 1);
    expect(stats.meanG).toBeCloseTo(120, 1);
    expect(stats.meanB).toBeCloseTo(80, 1);
    expect(stats.stdR).toBeCloseTo(20, 1);
    expect(stats.stdG).toBeCloseTo(20, 1);
    expect(stats.stdB).toBeCloseTo(20, 1);
    expect(stats.meanLuma).toBeCloseTo(0.2126 * 100 + 0.7152 * 120 + 0.0722 * 80, 1);
  });

  it('removes both the t=0 LightX2V startup dark/high-contrast pop AND an 8-frame mid-shot VAE tile dip', () => {
    const frames: RawRgbFrame[] = [];
    for (let i = 0; i < 81; i++) {
      let lumaOffset = 0;
      let contrastAmp = 44;
      // Reproduce exact measured Wan 2.2 S2V artifacts:
      // 1) Startup frames 0..7 darker & higher contrast
      if (i < 8) {
        const frac = (8 - i) / 8;
        lumaOffset = -8 * frac;
        contrastAmp = 44 + 14 * frac;
      }
      // 2) Mid-shot VAEDecodeTiled temporal seam at frames 56..63
      if (i >= 56 && i <= 63) {
        lumaOffset = -4.5;
        contrastAmp = 49;
      }
      frames.push(
        makeSyntheticRgbFrame(
          16,
          16,
          76 + lumaOffset,
          68 + lumaOffset,
          60 + lumaOffset,
          contrastAmp,
        ),
      );
    }

    const { frames: fixed, metrics } = deflickerFramesInMemory(frames);
    expect(metrics.applied).toBe(true);
    expect(metrics.frameCount).toBe(81);
    expect(metrics.startupLumaDriftBefore).toBeGreaterThan(6);
    expect(metrics.startupLumaDriftAfter).toBeLessThan(1.5);
    expect(metrics.startupStdDriftBefore).toBeGreaterThan(10);
    expect(metrics.startupStdDriftAfter).toBeLessThan(2.5);
    expect(metrics.maxLumaJumpBefore).toBeGreaterThan(3);
    expect(metrics.maxLumaJumpAfter).toBeLessThan(1.0);

    // Check mid-shot frame 60 matches steady interior frame 30 closely
    const st30 = computeRgbChannelStats(fixed[30].data);
    const st60 = computeRgbChannelStats(fixed[60].data);
    expect(Math.abs(st60.meanLuma - st30.meanLuma)).toBeLessThan(1.5);
    expect(Math.abs(st60.stdLuma - st30.stdLuma)).toBeLessThan(2.0);
  });

  it('preserves genuine gradual lighting transitions across a shot', () => {
    // Slow linear brightness fade from 60 -> 140 over 60 frames (no flicker)
    const frames: RawRgbFrame[] = [];
    for (let i = 0; i < 60; i++) {
      const level = 60 + (80 * i) / 59;
      frames.push(makeSyntheticRgbFrame(12, 12, level, level, level, 25));
    }

    const { frames: stabilized } = deflickerFramesInMemory(frames, { warmupFrames: 0 });
    const startLuma = computeRgbChannelStats(stabilized[0].data).meanLuma;
    const midLuma = computeRgbChannelStats(stabilized[30].data).meanLuma;
    const endLuma = computeRgbChannelStats(stabilized[59].data).meanLuma;

    expect(midLuma).toBeGreaterThan(startLuma + 25);
    expect(endLuma).toBeGreaterThan(midLuma + 25);
  });

  it('is a clean no-op when clip is shorter than minFrames or strength is 0', () => {
    const shortFrames = Array.from({ length: 4 }, (_, i) =>
      makeSyntheticRgbFrame(8, 8, 80 + i * 10, 80 + i * 10, 80 + i * 10, 20),
    );
    const resShort = deflickerFramesInMemory(shortFrames);
    expect(resShort.metrics.applied).toBe(false);
    expect(Array.from(resShort.frames[0].data)).toEqual(Array.from(shortFrames[0].data));

    const longFrames = Array.from({ length: 12 }, (_, i) =>
      makeSyntheticRgbFrame(8, 8, 80 + (i === 0 ? -15 : 0), 80, 80, 20),
    );
    const resZero = deflickerFramesInMemory(longFrames, { strength: 0 });
    expect(resZero.metrics.applied).toBe(false);
    expect(Array.from(resZero.frames[0].data)).toEqual(Array.from(longFrames[0].data));
  });

  it('bounds contrast gain and brightness offset cleanly in applyExposureCorrectionRgb', () => {
    const src = makeSyntheticRgbFrame(12, 12, 50, 50, 50, 10);
    const srcStats = computeRgbChannelStats(src.data);
    const extremeTarget = {
      meanR: 220,
      meanG: 220,
      meanB: 220,
      stdR: 90,
      stdG: 90,
      stdB: 90,
      meanLuma: 220,
      stdLuma: 90,
    };

    const corrected = applyExposureCorrectionRgb(src.data, srcStats, extremeTarget, {
      maxOffset: 20,
      maxGainDelta: 0.25,
    });
    const outStats = computeRgbChannelStats(corrected);
    expect(Math.abs(outStats.meanLuma - 70)).toBeLessThanOrEqual(1.0);
    expect(outStats.stdLuma).toBeLessThanOrEqual(13.5);
  });

  it('computeTemporalTargetCurve handles empty arrays safely', () => {
    expect(computeTemporalTargetCurve([])).toEqual([]);
  });

  it('deflickerFrameDirectory writes lossless 24-bit RGB PNGs (colorType=2) and refreshes keyframes.json SHA-256', async () => {
    const dir = await mkdtemp(path.join(os.tmpdir(), 'framegen-deflicker-'));
    tempDirs.push(dir);

    const keyframes = [];
    for (let i = 0; i < 16; i++) {
      const filename = `${String(i + 1).padStart(4, '0')}.png`;
      const darkOffset = i < 3 ? -12 : 0;
      const frame = makeSyntheticRgbFrame(16, 16, 90 + darkOffset, 85 + darkOffset, 80 + darkOffset, i < 3 ? 35 : 22);
      const pngBytes = await sharp(Buffer.from(frame.data), {
        raw: { width: 16, height: 16, channels: 3 },
      })
        .png({ palette: false })
        .toBuffer();
      await writeFile(path.join(dir, filename), pngBytes);
      keyframes.push({
        index: i,
        filename,
        sha256: 'stale-sha',
        sourceCell: { x: 0, y: 0, width: 16, height: 16 },
        alignment: { dx: 0, dy: 0, score: 1 },
        colorStats: { meanR: 0, meanG: 0, meanB: 0, stdR: 0, stdG: 0, stdB: 0 },
      });
    }

    await writeFile(
      path.join(dir, 'keyframes.json'),
      JSON.stringify({ version: 1, shotId: 'test-shot', keyframes }, null, 2),
      'utf8',
    );

    const result = await deflickerFrameDirectory(dir);
    expect(result.applied).toBe(true);
    expect(result.frameCount).toBe(16);
    expect(result.updatedKeyframesManifest).toBe(true);
    expect(result.startupLumaDriftBefore).toBeGreaterThan(8);
    expect(result.startupLumaDriftAfter).toBeLessThan(2);

    // Every written PNG must have PNG IHDR colorType === 2 (24-bit RGB, RIFE-safe)
    const f1Bytes = await readFile(path.join(dir, '0001.png'));
    expect(f1Bytes[25]).toBe(2);

    const updatedManifest = JSON.parse(await readFile(path.join(dir, 'keyframes.json'), 'utf8'));
    expect(updatedManifest.keyframes[0].sha256).not.toBe('stale-sha');
    expect(updatedManifest.keyframes[0].sha256).toHaveLength(64);
    expect(updatedManifest.keyframes[0].colorStats.meanR).toBeGreaterThan(85);
  });
});
