import { createHash } from 'node:crypto';
import { mkdir, readFile, writeFile } from 'node:fs/promises';
import path from 'node:path';
import sharp from 'sharp';
import type {
  KeyframeFileEntry,
  KeyframesManifest,
  PixelBuffer,
  SlicedContactSheet,
} from '../core/types.js';
import { assertValidPixelBuffer } from './gridDetect.js';
import { sliceContactSheet, type SlicePipelineOptions } from './pipeline.js';

export interface NodeSliceOptions {
  /** Path to the source contact sheet image (JPG, PNG, WebP, etc.). */
  inputPath: string;
  /** Output directory where `0001.png` .. `000K.png` and `keyframes.json` are written. */
  outputDir: string;
  /** Slicing, grid detection, stabilization, and color matching options. */
  sliceOptions: SlicePipelineOptions;
  /** Shot identifier written into `keyframes.json` (defaults to input filename stem). */
  shotId?: string;
  /** Optional relative/display source path written into `keyframes.json` (defaults to `inputPath`). */
  sourcePathLabel?: string;
  /** Lossless PNG compression level 0..9 (default: 6). */
  pngCompressionLevel?: number;
}

export interface NodeSliceResult {
  manifest: KeyframesManifest;
  manifestPath: string;
  keyframePaths: string[];
  sliced: SlicedContactSheet;
}

/**
 * Format a 0-based frame index as a 1-based zero-padded PNG filename (e.g. `0 -> '0001.png'`).
 */
export function formatKeyframeFilename(zeroBasedIndex: number, padWidth = 4): string {
  if (!Number.isInteger(zeroBasedIndex) || zeroBasedIndex < 0) {
    throw new RangeError(`zeroBasedIndex must be a non-negative integer, received ${String(zeroBasedIndex)}`);
  }
  return `${String(zeroBasedIndex + 1).padStart(padWidth, '0')}.png`;
}

/**
 * Decode an image file (JPG, PNG, WebP, etc.) via `sharp` into a tightly packed raw RGBA `PixelBuffer`.
 * Reads file bytes into memory first to avoid libvips file-descriptor caching/locks on Windows.
 */
export async function decodeImageToPixelBuffer(inputPath: string): Promise<PixelBuffer> {
  const inputBytes = await readFile(inputPath);
  const { data, info } = await sharp(inputBytes)
    .rotate()
    .ensureAlpha()
    .raw()
    .toBuffer({ resolveWithObject: true });

  if (info.channels !== 4) {
    throw new Error(`Expected 4 RGBA channels after ensureAlpha(), received ${info.channels}`);
  }

  const pixels = new Uint8ClampedArray(info.width * info.height * 4);
  pixels.set(data);
  return {
    width: info.width,
    height: info.height,
    data: pixels,
  };
}

/**
 * Encode a raw RGBA `PixelBuffer` to a lossless 24-bit RGB PNG (`colorType = 2`) file on disk
 * and return the encoded bytes.
 *
 * Strips the alpha channel via `.removeAlpha()` because Windows `rife-ncnn-vulkan` builds
 * (both `nihui` and `TNTwise`) expect 3-channel RGB PNGs and corrupt 32-bit RGBA (`colorType = 6`)
 * inputs due to a 4:3 byte-stride mismatch.
 */
export async function encodePixelBufferToPng(
  buffer: PixelBuffer,
  outputPath: string,
  compressionLevel = 6,
): Promise<Buffer> {
  assertValidPixelBuffer(buffer, 'buffer');
  const rawBuffer = Buffer.from(buffer.data.buffer, buffer.data.byteOffset, buffer.data.byteLength);
  const pngBytes = await sharp(rawBuffer, {
    raw: {
      width: buffer.width,
      height: buffer.height,
      channels: 4,
    },
  })
    .removeAlpha()
    .png({
      compressionLevel,
      adaptiveFiltering: true,
      palette: false,
    })
    .toBuffer();

  await writeFile(outputPath, pngBytes);
  return pngBytes;
}

/**
 * Node CLI slicer: decodes a contact sheet via `sharp`, runs `sliceContactSheet` at full
 * native cell resolution, writes lossless 24-bit RGB sequential PNGs (`0001.png`..`000K.png`),
 * and emits `keyframes.json` (`KeyframesManifest`) with exact per-file SHA-256 hashes.
 */
export async function sliceContactSheetFile(options: NodeSliceOptions): Promise<NodeSliceResult> {
  const { inputPath, outputDir, sliceOptions, pngCompressionLevel = 6 } = options;

  const sheet = await decodeImageToPixelBuffer(inputPath);
  const sliced = sliceContactSheet(sheet, sliceOptions);

  await mkdir(outputDir, { recursive: true });

  const keyframePaths: string[] = [];
  const keyframes: KeyframeFileEntry[] = [];

  for (let i = 0; i < sliced.frames.length; i++) {
    const filename = formatKeyframeFilename(i);
    const outPath = path.join(outputDir, filename);
    const pngBytes = await encodePixelBufferToPng(sliced.frames[i], outPath, pngCompressionLevel);
    const sha256 = createHash('sha256').update(pngBytes).digest('hex');

    keyframePaths.push(outPath);
    keyframes.push({
      index: i,
      filename,
      sha256,
      sourceCell: sliced.layout.cells[i],
      alignment: sliced.alignments[i],
      colorStats: sliced.frameColorStats[i],
    });
  }

  const manifest: KeyframesManifest = {
    version: 1,
    shotId: options.shotId ?? path.parse(inputPath).name,
    sourcePath: options.sourcePathLabel ?? inputPath,
    createdAt: new Date().toISOString(),
    frameWidth: sliced.frameWidth,
    frameHeight: sliced.frameHeight,
    frameCount: sliced.frames.length,
    layout: sliced.layout,
    keyframes,
  };

  const manifestPath = path.join(outputDir, 'keyframes.json');
  await writeFile(manifestPath, `${JSON.stringify(manifest, null, 2)}\n`, 'utf8');

  return {
    manifest,
    manifestPath,
    keyframePaths,
    sliced,
  };
}
