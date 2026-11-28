import { describe, expect, it } from 'vitest';
import type { PixelBuffer } from '../../src/core/types.js';
import { detectContactSheetGrid } from '../../src/slicer/gridDetect.js';

interface SyntheticSheetSpec {
  cols: number;
  rows: number;
  cellWidth: number;
  cellHeight: number;
  marginLeft?: number;
  marginRight?: number;
  marginTop?: number;
  marginBottom?: number;
  gutterX?: number;
  gutterY?: number;
  borderColor?: [number, number, number];
}

/**
 * Generate a rich textured synthetic contact sheet where every cell `(col, row)` has
 * high-variance photographic-like 2D structure plus a distinct color signature so
 * auto-detection and cell ordering can be verified cleanly.
 */
function buildSyntheticSheet(spec: SyntheticSheetSpec): PixelBuffer {
  const mL = spec.marginLeft ?? 0;
  const mR = spec.marginRight ?? 0;
  const mT = spec.marginTop ?? 0;
  const mB = spec.marginBottom ?? 0;
  const gX = spec.gutterX ?? 0;
  const gY = spec.gutterY ?? 0;
  const [br, bg, bb] = spec.borderColor ?? [0, 0, 0];

  const width = mL + mR + spec.cols * spec.cellWidth + Math.max(0, spec.cols - 1) * gX;
  const height = mT + mB + spec.rows * spec.cellHeight + Math.max(0, spec.rows - 1) * gY;
  const data = new Uint8ClampedArray(width * height * 4);

  // Fill background with border/gutter color
  for (let i = 0; i < data.length; i += 4) {
    data[i] = br;
    data[i + 1] = bg;
    data[i + 2] = bb;
    data[i + 3] = 255;
  }

  // Paint distinct textured content into every cell
  for (let row = 0; row < spec.rows; row++) {
    const cy0 = mT + row * (spec.cellHeight + gY);
    for (let col = 0; col < spec.cols; col++) {
      const cx0 = mL + col * (spec.cellWidth + gX);
      const cellIdx = row * spec.cols + col;
      const baseR = 45 + ((cellIdx * 53) % 150);
      const baseG = 45 + ((cellIdx * 97 + 40) % 150);
      const baseB = 45 + ((cellIdx * 131 + 80) % 150);

      for (let ly = 0; ly < spec.cellHeight; ly++) {
        for (let lx = 0; lx < spec.cellWidth; lx++) {
          const wave1 = Math.sin((lx + cellIdx * 7) * 0.23) * Math.cos((ly + cellIdx * 5) * 0.19);
          const wave2 = Math.sin((lx - ly) * 0.31 + cellIdx);
          const checker = ((Math.floor(lx / 8) + Math.floor(ly / 8)) & 1) === 0 ? 18 : -18;

          const r = Math.max(5, Math.min(250, Math.round(baseR + wave1 * 48 + checker)));
          const g = Math.max(5, Math.min(250, Math.round(baseG + wave2 * 48 - checker)));
          const b = Math.max(5, Math.min(250, Math.round(baseB + (wave1 - wave2) * 32)));

          const idx = ((cy0 + ly) * width + (cx0 + lx)) * 4;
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

function buildFlatSheet(width: number, height: number, rgb: [number, number, number], noiseAmp = 0): PixelBuffer {
  const data = new Uint8ClampedArray(width * height * 4);
  for (let i = 0; i < width * height; i++) {
    const n = noiseAmp > 0 ? (((i * 1103515245 + 12345) >>> 16) % (noiseAmp * 2 + 1)) - noiseAmp : 0;
    const o = i * 4;
    data[o] = Math.max(0, Math.min(255, rgb[0] + n));
    data[o + 1] = Math.max(0, Math.min(255, rgb[1] + n));
    data[o + 2] = Math.max(0, Math.min(255, rgb[2] + n));
    data[o + 3] = 255;
  }
  return { width, height, data };
}

describe('detectContactSheetGrid', () => {
  it('detects 3x3 grid with black outer margins and black inter-cell gutters', () => {
    const sheet = buildSyntheticSheet({
      cols: 3,
      rows: 3,
      cellWidth: 96,
      cellHeight: 64,
      marginLeft: 14,
      marginRight: 14,
      marginTop: 10,
      marginBottom: 10,
      gutterX: 8,
      gutterY: 6,
      borderColor: [0, 0, 0],
    });

    const layout = detectContactSheetGrid(sheet, { cols: 3, rows: 3 });
    expect(layout.detectedDividers).toBe(true);
    expect(layout.marginLeft).toBe(14);
    expect(layout.marginRight).toBe(14);
    expect(layout.marginTop).toBe(10);
    expect(layout.marginBottom).toBe(10);
    expect(layout.gutterX).toBe(8);
    expect(layout.gutterY).toBe(6);
    expect(layout.cellWidth).toBe(96);
    expect(layout.cellHeight).toBe(64);
    expect(layout.cells).toHaveLength(9);

    // Check first, middle, and last cells in row-major order
    expect(layout.cells[0]).toEqual({ x: 14, y: 10, width: 96, height: 64 });
    expect(layout.cells[4]).toEqual({ x: 14 + 96 + 8, y: 10 + 64 + 6, width: 96, height: 64 });
    expect(layout.cells[8]).toEqual({ x: 14 + 2 * (96 + 8), y: 10 + 2 * (64 + 6), width: 96, height: 64 });
  });

  it('detects 4x3 grid with white outer margins and white gutters', () => {
    const sheet = buildSyntheticSheet({
      cols: 4,
      rows: 3,
      cellWidth: 80,
      cellHeight: 60,
      marginLeft: 12,
      marginRight: 18,
      marginTop: 8,
      marginBottom: 16,
      gutterX: 10,
      gutterY: 8,
      borderColor: [255, 255, 255],
    });

    const layout = detectContactSheetGrid(sheet, { cols: 4, rows: 3 });
    expect(layout.detectedDividers).toBe(true);
    expect(layout.marginLeft).toBe(12);
    expect(layout.marginRight).toBe(18);
    expect(layout.marginTop).toBe(8);
    expect(layout.marginBottom).toBe(16);
    expect(layout.gutterX).toBe(10);
    expect(layout.gutterY).toBe(8);
    expect(layout.cellWidth).toBe(80);
    expect(layout.cellHeight).toBe(60);
    expect(layout.cells).toHaveLength(12);
    expect(layout.cells[3]).toEqual({ x: 12 + 3 * (80 + 10), y: 8, width: 80, height: 60 });
  });

  it('detects 4x4 grid with colored (neon magenta) gutters and no outer margins', () => {
    const sheet = buildSyntheticSheet({
      cols: 4,
      rows: 4,
      cellWidth: 64,
      cellHeight: 48,
      gutterX: 6,
      gutterY: 4,
      borderColor: [220, 20, 185],
    });

    const layout = detectContactSheetGrid(sheet, { cols: 4, rows: 4 });
    expect(layout.detectedDividers).toBe(true);
    expect(layout.marginLeft).toBe(0);
    expect(layout.marginRight).toBe(0);
    expect(layout.marginTop).toBe(0);
    expect(layout.marginBottom).toBe(0);
    expect(layout.gutterX).toBe(6);
    expect(layout.gutterY).toBe(4);
    expect(layout.cellWidth).toBe(64);
    expect(layout.cellHeight).toBe(48);
    expect(layout.cells).toHaveLength(16);
  });

  it('detects 2x2 grid with slate-gray dividers and asymmetric outer margins', () => {
    const sheet = buildSyntheticSheet({
      cols: 2,
      rows: 2,
      cellWidth: 100,
      cellHeight: 80,
      marginLeft: 20,
      marginRight: 6,
      marginTop: 15,
      marginBottom: 9,
      gutterX: 12,
      gutterY: 10,
      borderColor: [64, 72, 80],
    });

    const layout = detectContactSheetGrid(sheet, { cols: 2, rows: 2 });
    expect(layout.detectedDividers).toBe(true);
    expect(layout.marginLeft).toBe(20);
    expect(layout.marginRight).toBe(6);
    expect(layout.marginTop).toBe(15);
    expect(layout.marginBottom).toBe(9);
    expect(layout.gutterX).toBe(12);
    expect(layout.gutterY).toBe(10);
    expect(layout.cells).toEqual([
      { x: 20, y: 15, width: 100, height: 80 },
      { x: 20 + 100 + 12, y: 15, width: 100, height: 80 },
      { x: 20, y: 15 + 80 + 10, width: 100, height: 80 },
      { x: 20 + 100 + 12, y: 15 + 80 + 10, width: 100, height: 80 },
    ]);
  });

  it('handles borderless grids cleanly without false divider detection', () => {
    const sheet = buildSyntheticSheet({
      cols: 3,
      rows: 3,
      cellWidth: 80,
      cellHeight: 60,
    });

    const layout = detectContactSheetGrid(sheet, { cols: 3, rows: 3 });
    expect(layout.detectedDividers).toBe(false);
    expect(layout.marginLeft).toBe(0);
    expect(layout.marginRight).toBe(0);
    expect(layout.marginTop).toBe(0);
    expect(layout.marginBottom).toBe(0);
    expect(layout.gutterX).toBe(0);
    expect(layout.gutterY).toBe(0);
    expect(layout.cellWidth).toBe(80);
    expect(layout.cellHeight).toBe(60);
    expect(layout.cells).toHaveLength(9);
    expect(layout.cells[0]).toEqual({ x: 0, y: 0, width: 80, height: 60 });
    expect(layout.cells[8]).toEqual({ x: 160, y: 120, width: 80, height: 60 });
  });

  it('supports row-major vs col-major reading order, frameCount, and explicit cellIndices', () => {
    const sheet = buildSyntheticSheet({
      cols: 3,
      rows: 2,
      cellWidth: 60,
      cellHeight: 50,
      gutterX: 6,
      gutterY: 4,
      borderColor: [10, 10, 10],
    });

    const rowMajor = detectContactSheetGrid(sheet, {
      cols: 3,
      rows: 2,
      readingOrder: 'row-major',
      frameCount: 4,
    });
    expect(rowMajor.readingOrder).toBe('row-major');
    expect(rowMajor.cells).toHaveLength(4);
    expect(rowMajor.cells[0]).toEqual({ x: 0, y: 0, width: 60, height: 50 });
    expect(rowMajor.cells[1]).toEqual({ x: 66, y: 0, width: 60, height: 50 });
    expect(rowMajor.cells[2]).toEqual({ x: 132, y: 0, width: 60, height: 50 });
    expect(rowMajor.cells[3]).toEqual({ x: 0, y: 54, width: 60, height: 50 });

    const colMajor = detectContactSheetGrid(sheet, {
      cols: 3,
      rows: 2,
      readingOrder: 'col-major',
      frameCount: 4,
    });
    expect(colMajor.readingOrder).toBe('col-major');
    expect(colMajor.cells).toHaveLength(4);
    expect(colMajor.cells[0]).toEqual({ x: 0, y: 0, width: 60, height: 50 });
    expect(colMajor.cells[1]).toEqual({ x: 0, y: 54, width: 60, height: 50 });
    expect(colMajor.cells[2]).toEqual({ x: 66, y: 0, width: 60, height: 50 });
    expect(colMajor.cells[3]).toEqual({ x: 66, y: 54, width: 60, height: 50 });

    const customSubset = detectContactSheetGrid(sheet, {
      cols: 3,
      rows: 2,
      readingOrder: 'row-major',
      cellIndices: [5, 1, 3],
    });
    expect(customSubset.cells).toEqual([
      { x: 132, y: 54, width: 60, height: 50 },
      { x: 66, y: 0, width: 60, height: 50 },
      { x: 0, y: 54, width: 60, height: 50 },
    ]);
  });

  it('honors manual margin, gutter, insetPx, and disableAutoDetect overrides', () => {
    const sheet = buildSyntheticSheet({
      cols: 3,
      rows: 2,
      cellWidth: 80,
      cellHeight: 60,
      marginLeft: 10,
      marginRight: 10,
      marginTop: 10,
      marginBottom: 10,
      gutterX: 8,
      gutterY: 8,
      borderColor: [0, 0, 0],
    });

    // Uniform shorthand marginPx + gutterPx + insetPx with auto-detect disabled
    const manual = detectContactSheetGrid(sheet, {
      cols: 3,
      rows: 2,
      marginPx: 10,
      gutterPx: 8,
      insetPx: 4,
      disableAutoDetect: true,
    });
    expect(manual.detectedDividers).toBe(false);
    expect(manual.marginLeft).toBe(10);
    expect(manual.marginTop).toBe(10);
    expect(manual.gutterX).toBe(8);
    expect(manual.gutterY).toBe(8);
    expect(manual.cellWidth).toBe(72);
    expect(manual.cellHeight).toBe(52);
    expect(manual.cells[0]).toEqual({ x: 14, y: 14, width: 72, height: 52 });

    // Per-axis override takes precedence over shorthand
    const perEdge = detectContactSheetGrid(sheet, {
      cols: 3,
      rows: 2,
      marginPx: 10,
      marginLeft: 16,
      gutterPx: 8,
      gutterX: 4,
      disableAutoDetect: true,
    });
    expect(perEdge.marginLeft).toBe(16);
    expect(perEdge.marginRight).toBe(10);
    expect(perEdge.gutterX).toBe(4);
    expect(perEdge.gutterY).toBe(8);
  });

  it('guards against flat or near-flat images without falsely cropping content', () => {
    const solidBlack = buildFlatSheet(300, 240, [0, 0, 0]);
    const solidWhite = buildFlatSheet(300, 240, [255, 255, 255]);
    const subtleGray = buildFlatSheet(300, 240, [128, 128, 128], 2);

    for (const flat of [solidBlack, solidWhite, subtleGray]) {
      const layout = detectContactSheetGrid(flat, { cols: 3, rows: 3 });
      expect(layout.detectedDividers).toBe(false);
      expect(layout.marginLeft).toBe(0);
      expect(layout.marginRight).toBe(0);
      expect(layout.marginTop).toBe(0);
      expect(layout.marginBottom).toBe(0);
      expect(layout.gutterX).toBe(0);
      expect(layout.gutterY).toBe(0);
      expect(layout.cellWidth).toBe(100);
      expect(layout.cellHeight).toBe(80);
      expect(layout.cells).toHaveLength(9);
    }
  });

  it('supports 1xN and Nx1 strip layouts cleanly', () => {
    const strip = buildSyntheticSheet({
      cols: 4,
      rows: 1,
      cellWidth: 64,
      cellHeight: 64,
      gutterX: 8,
      borderColor: [0, 0, 0],
    });
    const layout = detectContactSheetGrid(strip, { cols: 4, rows: 1 });
    expect(layout.detectedDividers).toBe(true);
    expect(layout.gutterX).toBe(8);
    expect(layout.gutterY).toBe(0);
    expect(layout.cells).toHaveLength(4);
    expect(layout.cells[3]).toEqual({ x: 3 * (64 + 8), y: 0, width: 64, height: 64 });
  });

  it('rejects invalid options and oversized margins', () => {
    const sheet = buildSyntheticSheet({ cols: 2, rows: 2, cellWidth: 40, cellHeight: 40 });
    expect(() => detectContactSheetGrid(sheet, { cols: 0, rows: 2 })).toThrow(RangeError);
    expect(() => detectContactSheetGrid(sheet, { cols: 2, rows: -1 })).toThrow(RangeError);
    expect(() => detectContactSheetGrid(sheet, { cols: 2, rows: 2, frameCount: 5 })).toThrow(RangeError);
    expect(() => detectContactSheetGrid(sheet, { cols: 2, rows: 2, cellIndices: [4] })).toThrow(RangeError);
    expect(() =>
      detectContactSheetGrid(sheet, { cols: 2, rows: 2, marginLeft: 50, marginRight: 50, disableAutoDetect: true }),
    ).toThrow(RangeError);
    expect(() =>
      detectContactSheetGrid(
        { width: 10, height: 10, data: new Uint8ClampedArray(10) },
        { cols: 2, rows: 2 },
      ),
    ).toThrow(RangeError);
  });
});
