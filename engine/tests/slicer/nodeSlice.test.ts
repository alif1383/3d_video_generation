import { createHash } from 'node:crypto';
import { mkdtemp, readFile, rm, writeFile } from 'node:fs/promises';
import os from 'node:os';
import path from 'node:path';
import sharp from 'sharp';
import { afterEach, describe, expect, it } from 'vitest';
import type { KeyframesManifest, PixelBuffer } from '../../src/core/types.js';
import {
  decodeImageToPixelBuffer,
  encodePixelBufferToPng,
  formatKeyframeFilename,
  sliceContactSheetFile,
} from '../../src/slicer/nodeSlice.js';
import { sliceContactSheet } from '../../src/slicer/pipeline.js';

const PNG_SIGNATURE = Buffer.from([0x89, 0x50, 0x4e, 0x47, 0x0d, 0x0a, 0x1a, 0x0a]);

function assertLosslessRgbPngHeader(bytes: Buffer): void {
  expect(bytes.length).toBeGreaterThanOrEqual(26);
  expect(bytes.subarray(0, 8).equals(PNG_SIGNATURE)).toBe(true);
  expect(bytes.subarray(12, 16).toString('ascii')).toBe('IHDR');
  expect(bytes[24]).toBe(8); // 8-bit per channel
  expect(bytes[25]).toBe(2); // PNG colorType = 2 (24-bit RGB, no alpha)
}

const tempDirs: string[] = [];

async function makeTempDir(prefix = 'framegen-slicer-'): Promise<string> {
  const dir = await mkdtemp(path.join(os.tmpdir(), prefix));
  tempDirs.push(dir);
  return dir;
}

afterEach(async () => {
  while (tempDirs.length > 0) {
    const dir = tempDirs.pop();
    if (dir) {
      await rm(dir, { recursive: true, force: true });
    }
  }
});

interface PanelSpec {
  shiftX?: number;
  shiftY?: number;
  brightnessBias?: number;
  tint?: [number, number, number];
}

function buildBorderedContactSheet(opts: {
  cols: number;
  rows: number;
  cellWidth: number;
  cellHeight: number;
  marginX: number;
  marginY: number;
  gutterX: number;
  gutterY: number;
  borderColor: [number, number, number];
  panels?: PanelSpec[];
}): PixelBuffer {
  const { cols, rows, cellWidth, cellHeight, marginX, marginY, gutterX, gutterY, borderColor } = opts;
  const width = 2 * marginX + cols * cellWidth + Math.max(0, cols - 1) * gutterX;
  const height = 2 * marginY + rows * cellHeight + Math.max(0, rows - 1) * gutterY;
  const data = new Uint8ClampedArray(width * height * 4);

  for (let i = 0; i < data.length; i += 4) {
    data[i] = borderColor[0];
    data[i + 1] = borderColor[1];
    data[i + 2] = borderColor[2];
    data[i + 3] = 255;
  }

  for (let row = 0; row < rows; row++) {
    const y0 = marginY + row * (cellHeight + gutterY);
    for (let col = 0; col < cols; col++) {
      const x0 = marginX + col * (cellWidth + gutterX);
      const cellIdx = row * cols + col;
      const pSpec = opts.panels?.[cellIdx] ?? {};
      const sx = pSpec.shiftX ?? 0;
      const sy = pSpec.shiftY ?? 0;
      const bias = pSpec.brightnessBias ?? 0;
      const [tr, tg, tb] = pSpec.tint ?? [110, 120, 130];

      for (let ly = 0; ly < cellHeight; ly++) {
        for (let lx = 0; lx < cellWidth; lx++) {
          const u = lx - sx;
          const v = ly - sy;
          const w1 = Math.sin(u * 0.16) * Math.cos(v * 0.14) * 42;
          const w2 = Math.cos((u * 0.19 - v * 0.12)) * 30;
          const blob =
            75 * Math.exp(-((u - cellWidth * 0.42) ** 2 + (v - cellHeight * 0.38) ** 2) / 55);

          const r = Math.max(10, Math.min(245, Math.round(tr + w1 + blob + bias)));
          const g = Math.max(10, Math.min(245, Math.round(tg + w2 + blob * 0.5 + bias)));
          const b = Math.max(10, Math.min(245, Math.round(tb - w1 * 0.5 + w2 + bias)));

          const idx = ((y0 + ly) * width + (x0 + lx)) * 4;
          data[idx] = r;
          data[idx + 1] = g;
          data[idx + 2] = b;
          data[idx + 3] = 255;
        }
      }
    }
  }

  return { width, height, data };
}

async function writeRawSheetImage(
  sheet: PixelBuffer,
  outPath: string,
  format: 'png' | 'jpeg' | 'webp',
): Promise<void> {
  const raw = Buffer.from(sheet.data.buffer, sheet.data.byteOffset, sheet.data.byteLength);
  let pipeline = sharp(raw, {
    raw: { width: sheet.width, height: sheet.height, channels: 4 },
  });
  if (format === 'png') {
    pipeline = pipeline.png({ compressionLevel: 6, palette: false });
  } else if (format === 'jpeg') {
    pipeline = pipeline.flatten({ background: { r: 255, g: 255, b: 255 } }).jpeg({ quality: 90 });
  } else {
    pipeline = pipeline.webp({ quality: 92 });
  }
  const outBytes = await pipeline.toBuffer();
  await writeFile(outPath, outBytes);
}

describe('nodeSlice (sharp round-trip) & sliceContactSheet pipeline', () => {
  it('formats 1-based zero-padded sequential PNG filenames', () => {
    expect(formatKeyframeFilename(0)).toBe('0001.png');
    expect(formatKeyframeFilename(8)).toBe('0009.png');
    expect(formatKeyframeFilename(15)).toBe('0016.png');
    expect(() => formatKeyframeFilename(-1)).toThrow(RangeError);
  });

  it('round-trips a bordered 3x3 PNG contact sheet via sharp into lossless sequential PNGs and keyframes.json', async () => {
    const dir = await makeTempDir();
    const inputPath = path.join(dir, 'vice-3x3.png');
    const outputDir = path.join(dir, 'keyframes');

    const panels: PanelSpec[] = [
      { shiftX: 0, shiftY: 0, brightnessBias: 0 },
      { shiftX: 3, shiftY: -2, brightnessBias: -25 },
      { shiftX: -4, shiftY: 2, brightnessBias: 20 },
      { shiftX: 2.5, shiftY: 1.5, brightnessBias: -15 },
      { shiftX: -2, shiftY: -3, brightnessBias: 18 },
      { shiftX: 4, shiftY: 0, brightnessBias: -20 },
      { shiftX: -3, shiftY: 3, brightnessBias: 12 },
      { shiftX: 1, shiftY: -2.5, brightnessBias: -10 },
      { shiftX: -1.5, shiftY: 1, brightnessBias: 15 },
    ];

    const sheet = buildBorderedContactSheet({
      cols: 3,
      rows: 3,
      cellWidth: 96,
      cellHeight: 72,
      marginX: 14,
      marginY: 10,
      gutterX: 8,
      gutterY: 6,
      borderColor: [0, 0, 0],
      panels,
    });
    await writeRawSheetImage(sheet, inputPath, 'png');

    const result = await sliceContactSheetFile({
      inputPath,
      outputDir,
      shotId: 'bridge_chase_sheet',
      sourcePathLabel: 'assets/vice-3x3.png',
      sliceOptions: {
        cols: 3,
        rows: 3,
        stabilize: true,
        stabilizeMaxShiftPx: 10,
        colorMatch: true,
        colorMatchStrength: 1.0,
      },
    });

    expect(result.keyframePaths).toHaveLength(9);
    expect(result.manifest.version).toBe(1);
    expect(result.manifest.shotId).toBe('bridge_chase_sheet');
    expect(result.manifest.sourcePath).toBe('assets/vice-3x3.png');
    expect(result.manifest.frameCount).toBe(9);
    expect(result.manifest.frameWidth).toBe(96);
    expect(result.manifest.frameHeight).toBe(72);
    expect(result.manifest.layout.detectedDividers).toBe(true);
    expect(result.manifest.layout.gutterX).toBe(8);
    expect(result.manifest.layout.gutterY).toBe(6);

    // Verify keyframes.json on disk parses cleanly and matches returned manifest
    const diskManifest = JSON.parse(await readFile(result.manifestPath, 'utf8')) as KeyframesManifest;
    expect(diskManifest).toEqual(result.manifest);

    // Verify every sequential PNG file, exact SHA-256, native dimensions, and bit-exact lossless pixel match
    for (let i = 0; i < 9; i++) {
      const entry = diskManifest.keyframes[i];
      expect(entry.index).toBe(i);
      expect(entry.filename).toBe(formatKeyframeFilename(i));

      const filePath = path.join(outputDir, entry.filename);
      const bytes = await readFile(filePath);
      const expectedSha = createHash('sha256').update(bytes).digest('hex');
      expect(entry.sha256).toBe(expectedSha);

      const meta = await sharp(bytes).metadata();
      expect(meta.format).toBe('png');
      expect(meta.width).toBe(96);
      expect(meta.height).toBe(72);
      expect(meta.channels).toBe(3);
      expect(meta.hasAlpha).toBe(false);
      assertLosslessRgbPngHeader(bytes);

      // Re-decoded pixels must match in-memory sliced buffer bit-for-bit (lossless PNG)
      const decoded = await decodeImageToPixelBuffer(filePath);
      expect(decoded.data).toEqual(result.sliced.frames[i].data);

      // Verify stabilization recovered the injected panel shifts within < 0.5px
      expect(Math.abs(entry.alignment.dx - -(panels[i].shiftX ?? 0))).toBeLessThan(0.5);
      expect(Math.abs(entry.alignment.dy - -(panels[i].shiftY ?? 0))).toBeLessThan(0.5);

      // Verify color matching tightly normalized exposure drift back to reference frame
      expect(
        Math.abs(entry.colorStats.meanR - result.sliced.referenceColorStats.meanR),
      ).toBeLessThan(3.0);
    }
  });

  it('round-trips a lossy 4x3 JPEG contact sheet with white margins/gutters, col-major order, and frameCount=10', async () => {
    const dir = await makeTempDir();
    const inputPath = path.join(dir, 'sheet-4x3.jpg');
    const outputDir = path.join(dir, 'out-jpg');

    // Distinct per-cell base RGB tint so we verify col-major order from decoded pixel content
    const panels: PanelSpec[] = [];
    for (let idx = 0; idx < 12; idx++) {
      const r = 60 + ((idx * 15) % 150);
      const g = 180 - ((idx * 12) % 120);
      const b = 80 + ((idx * 23) % 130);
      panels.push({ tint: [r, g, b] });
    }

    const sheet = buildBorderedContactSheet({
      cols: 4,
      rows: 3,
      cellWidth: 80,
      cellHeight: 60,
      marginX: 12,
      marginY: 12,
      gutterX: 10,
      gutterY: 8,
      borderColor: [255, 255, 255],
      panels,
    });
    await writeRawSheetImage(sheet, inputPath, 'jpeg');

    const result = await sliceContactSheetFile({
      inputPath,
      outputDir,
      sliceOptions: {
        cols: 4,
        rows: 3,
        readingOrder: 'col-major',
        frameCount: 10,
        stabilize: false,
        colorMatch: false,
        cropPaddingRatio: 0.05,
      },
    });

    expect(result.manifest.frameCount).toBe(10);
    expect(result.keyframePaths).toHaveLength(10);
    for (const kfPath of result.keyframePaths) {
      assertLosslessRgbPngHeader(await readFile(kfPath));
    }
    expect(result.manifest.layout.detectedDividers).toBe(true);
    expect(result.manifest.layout.readingOrder).toBe('col-major');

    // Verify 5% inward crop applied after cell extraction (80 -> 72, 60 -> 54)
    expect(result.manifest.frameWidth).toBe(result.manifest.layout.cellWidth - 2 * Math.floor(result.manifest.layout.cellWidth * 0.05));
    expect(result.manifest.frameHeight).toBe(result.manifest.layout.cellHeight - 2 * Math.floor(result.manifest.layout.cellHeight * 0.05));

    // In col-major order on a 4x3 grid:
    // frame 0 = (col=0, row=0) -> row-major index 0 (r≈60, g≈180)
    // frame 1 = (col=0, row=1) -> row-major index 4 (r≈120, g≈132)
    // frame 3 = (col=1, row=0) -> row-major index 1 (r≈75, g≈168)
    const f0 = await decodeImageToPixelBuffer(result.keyframePaths[0]);
    const f1 = await decodeImageToPixelBuffer(result.keyframePaths[1]);
    const f3 = await decodeImageToPixelBuffer(result.keyframePaths[3]);

    // Check that no pure white border pixels leaked into top-left corners of sliced frames
    expect(f0.data[0]).toBeLessThan(235);
    expect(f1.data[0]).toBeLessThan(235);
    expect(f3.data[0]).toBeLessThan(235);

    // Confirm col-major frame 1 came from row 1 col 0 (higher red, lower green than frame 0 and frame 3)
    const meanChannel = (buf: PixelBuffer, ch: number) => {
      let s = 0;
      for (let i = ch; i < buf.data.length; i += 4) s += buf.data[i];
      return s / (buf.width * buf.height);
    };
    expect(meanChannel(f1, 0)).toBeGreaterThan(meanChannel(f0, 0) + 30);
    expect(meanChannel(f1, 1)).toBeLessThan(meanChannel(f0, 1) - 25);
    expect(meanChannel(f3, 0)).toBeLessThan(meanChannel(f1, 0) - 20);
  });

  it('round-trips a 2x2 WebP contact sheet with colored dividers', async () => {
    const dir = await makeTempDir();
    const inputPath = path.join(dir, 'sheet-2x2.webp');
    const outputDir = path.join(dir, 'out-webp');

    const sheet = buildBorderedContactSheet({
      cols: 2,
      rows: 2,
      cellWidth: 72,
      cellHeight: 56,
      marginX: 8,
      marginY: 8,
      gutterX: 8,
      gutterY: 8,
      borderColor: [30, 190, 210],
    });
    await writeRawSheetImage(sheet, inputPath, 'webp');

    const result = await sliceContactSheetFile({
      inputPath,
      outputDir,
      sliceOptions: {
        cols: 2,
        rows: 2,
        stabilize: true,
        colorMatch: true,
      },
    });

    expect(result.manifest.frameCount).toBe(4);
    expect(result.manifest.layout.detectedDividers).toBe(true);
    expect(result.manifest.frameWidth).toBeGreaterThanOrEqual(70);
    expect(result.manifest.frameWidth).toBeLessThanOrEqual(74);
    expect(result.manifest.frameHeight).toBeGreaterThanOrEqual(54);
    expect(result.manifest.frameHeight).toBeLessThanOrEqual(58);
    for (const kfPath of result.keyframePaths) {
      assertLosslessRgbPngHeader(await readFile(kfPath));
    }
  });

  it('encodePixelBufferToPng writes lossless 24-bit RGB PNGs (IHDR colorType=2) with bit-exact RGB round-trip', async () => {
    const dir = await makeTempDir('framegen-rgb-png-');
    const width = 24;
    const height = 16;

    // 1. Rich multi-color RGBA buffer
    const colorData = new Uint8ClampedArray(width * height * 4);
    for (let y = 0; y < height; y++) {
      for (let x = 0; x < width; x++) {
        const idx = (y * width + x) * 4;
        colorData[idx] = (x * 11 + y * 5) % 256;
        colorData[idx + 1] = (y * 17 + 40) % 256;
        colorData[idx + 2] = (255 - x * 9 + y * 3) % 256;
        colorData[idx + 3] = 255;
      }
    }
    const colorOutPath = path.join(dir, 'color.png');
    const colorBytes = await encodePixelBufferToPng({ width, height, data: colorData }, colorOutPath);
    const colorDiskBytes = await readFile(colorOutPath);
    expect(colorDiskBytes.equals(colorBytes)).toBe(true);
    assertLosslessRgbPngHeader(colorBytes);

    const colorMeta = await sharp(colorBytes).metadata();
    expect(colorMeta.format).toBe('png');
    expect(colorMeta.channels).toBe(3);
    expect(colorMeta.hasAlpha).toBe(false);

    const colorDecoded = await decodeImageToPixelBuffer(colorOutPath);
    expect(colorDecoded.width).toBe(width);
    expect(colorDecoded.height).toBe(height);
    expect(colorDecoded.data).toEqual(colorData);

    // 2. Neutral uniform-gray RGBA buffer (must still emit colorType=2 RGB, never colorType=0 or 6)
    const grayData = new Uint8ClampedArray(width * height * 4);
    for (let i = 0; i < grayData.length; i += 4) {
      grayData[i] = 128;
      grayData[i + 1] = 128;
      grayData[i + 2] = 128;
      grayData[i + 3] = 255;
    }
    const grayOutPath = path.join(dir, 'gray.png');
    const grayBytes = await encodePixelBufferToPng({ width, height, data: grayData }, grayOutPath);
    assertLosslessRgbPngHeader(grayBytes);
    const grayDecoded = await decodeImageToPixelBuffer(grayOutPath);
    expect(grayDecoded.data).toEqual(grayData);
  });

  it('validates sliceContactSheet pipeline options cleanly', () => {
    const sheet = buildBorderedContactSheet({
      cols: 2,
      rows: 2,
      cellWidth: 48,
      cellHeight: 48,
      marginX: 0,
      marginY: 0,
      gutterX: 0,
      gutterY: 0,
      borderColor: [0, 0, 0],
    });

    expect(() =>
      sliceContactSheet(sheet, { cols: 2, rows: 2, referenceFrameIndex: 9 }),
    ).toThrow(RangeError);
    expect(() =>
      sliceContactSheet(sheet, { cols: 2, rows: 2, cropPaddingRatio: 0.6 }),
    ).toThrow(RangeError);
  });
});
