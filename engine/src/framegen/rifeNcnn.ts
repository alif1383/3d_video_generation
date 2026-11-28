import { createHash } from 'node:crypto';
import { existsSync } from 'node:fs';
import { copyFile, mkdir, mkdtemp, open, readFile, rm, writeFile } from 'node:fs/promises';
import os from 'node:os';
import path from 'node:path';
import sharp from 'sharp';
import {
  computeEffectiveFrameGenFps,
  computeKeyframeSlotIndices,
  computePairTimesteps,
  computeTotalInterpolatedFrames,
} from '../core/schema.js';
import type {
  FrameGenBackend,
  FrameGenRunOptions,
  FrameGenShotManifest,
  FrameGenTelemetry,
  FrameGenVariantEntry,
  UpscaleConfig,
} from '../core/types.js';
import { getFrameGenBackend, registerFrameGenBackend } from './backend.js';
import {
  defaultExecRunner,
  discoverRifeInstallations,
  listAvailableRifeModels,
  parseNcnnGpuList,
  probeVulkanGpu,
  resolveRifeTool,
  type ExecRunner,
  type ToolResolveOptions,
  type VulkanGpuProbeResult,
} from './toolManager.js';
import {
  executeWithUpscaleStage,
  normalizeUpscaleConfig,
  readImageDimensions,
} from './upscaler.js';

/* -------------------------------------------------------------------------- */
/* Helpers & Error Types                                                      */
/* -------------------------------------------------------------------------- */

/**
 * Thrown when any verbatim keyframe slot fails exact SHA-256 bit-for-bit verification.
 */
export class KeyframeIntegrityError extends Error {
  readonly keyframeIndex: number;
  readonly slotIndex: number;
  readonly filename: string;
  readonly expectedSha256: string;
  readonly actualSha256: string;

  constructor(params: {
    keyframeIndex: number;
    slotIndex: number;
    filename: string;
    expectedSha256: string;
    actualSha256: string;
  }) {
    super(
      `Keyframe integrity check failed for keyframe #${params.keyframeIndex} at slot ${params.slotIndex} ("${params.filename}"): ` +
        `expected SHA-256 ${params.expectedSha256}, got ${params.actualSha256}`,
    );
    this.name = 'KeyframeIntegrityError';
    this.keyframeIndex = params.keyframeIndex;
    this.slotIndex = params.slotIndex;
    this.filename = params.filename;
    this.expectedSha256 = params.expectedSha256;
    this.actualSha256 = params.actualSha256;
  }
}

const PNG_SIGNATURE = Buffer.from([0x89, 0x50, 0x4e, 0x47, 0x0d, 0x0a, 0x1a, 0x0a]);
const PNG_COLOR_TYPE_RGB = 2;

/**
 * Inspect a file's PNG IHDR header and return its color type byte (offset 25):
 * - `0` = grayscale
 * - `2` = 24-bit RGB (required by Windows `rife-ncnn-vulkan` builds)
 * - `3` = indexed palette
 * - `4` = grayscale + alpha
 * - `6` = 32-bit RGBA
 *
 * Returns `null` when the file is not a valid PNG (e.g. JPEG/WebP or synthetic test stub).
 */
export async function readPngColorType(filePath: string): Promise<number | null> {
  try {
    const handle = await open(filePath, 'r');
    try {
      const header = Buffer.alloc(26);
      const { bytesRead } = await handle.read(header, 0, 26, 0);
      if (
        bytesRead >= 26 &&
        header.subarray(0, 8).equals(PNG_SIGNATURE) &&
        header.subarray(12, 16).toString('ascii') === 'IHDR'
      ) {
        return header[25];
      }
      return null;
    } finally {
      await handle.close();
    }
  } catch {
    return null;
  }
}

interface NormalizedRifeInputs {
  paths: string[];
  tempDir?: string;
}

/**
 * Defensively normalize any non-RGB PNG keyframes (e.g. `colorType = 6` RGBA or `colorType = 4`
 * gray+alpha) into temporary lossless 24-bit RGB PNGs (`colorType = 2`) for `rife-ncnn-vulkan`.
 *
 * Fast path: already-RGB PNGs (`colorType === 2`) and non-PNG files (`colorType === null`) are
 * returned unchanged without invoking `sharp` or creating a temp directory.
 */
async function ensureRgbPngInputsForRife(
  keyframePaths: readonly string[],
  padDigits: number,
  signal?: AbortSignal,
  tempParentDir?: string,
): Promise<NormalizedRifeInputs> {
  let tempDir: string | undefined;
  const normalizedPaths: string[] = [];

  try {
    for (let i = 0; i < keyframePaths.length; i++) {
      if (signal?.aborted) {
        throw new Error('Frame generation aborted while normalizing keyframes for RIFE');
      }

      const kfPath = keyframePaths[i];
      const colorType = await readPngColorType(kfPath);
      if (colorType !== null && colorType !== PNG_COLOR_TYPE_RGB) {
        if (!tempDir) {
          const baseParent = tempParentDir ?? os.tmpdir();
          await mkdir(baseParent, { recursive: true });
          tempDir = await mkdtemp(path.join(baseParent, '.framegen-rife-rgb-'));
        }
        const srcBytes = await readFile(kfPath);
        const rgbBytes = await sharp(srcBytes)
          .removeAlpha()
          .toColourspace('srgb')
          .png({ compressionLevel: 6, palette: false })
          .toBuffer();
        const normPath = path.join(tempDir, formatFrameFilename(i, padDigits));
        await writeFile(normPath, rgbBytes);
        normalizedPaths.push(normPath);
      } else {
        normalizedPaths.push(kfPath);
      }
    }

    return { paths: normalizedPaths, tempDir };
  } catch (err) {
    if (tempDir) {
      await rm(tempDir, { recursive: true, force: true }).catch(() => {});
    }
    throw err;
  }
}

/**
 * Compute lowercase hex SHA-256 digest of a file on disk.
 */
export async function sha256File(filePath: string): Promise<string> {
  const bytes = await readFile(filePath);
  return createHash('sha256').update(bytes).digest('hex');
}

/**
 * Format a 0-based frame slot index into 1-based zero-padded PNG naming (`0001.png`..`000N.png`).
 */
export function formatFrameFilename(slotIndex: number, padDigits = 4): string {
  if (!Number.isInteger(slotIndex) || slotIndex < 0) {
    throw new RangeError(`slotIndex must be a non-negative integer, received ${String(slotIndex)}`);
  }
  return `${String(slotIndex + 1).padStart(padDigits, '0')}.png`;
}

/**
 * Build a stable variant identifier matching core contracts, e.g.:
 * `'rife-v4.26_m3'` or `'rife-v4.26_m3_up2x-pre'`.
 */
export function buildVariantId(
  model: string,
  inbetweens: number,
  upscale?: UpscaleConfig,
): string {
  const safeModel = model.trim().replace(/[^a-zA-Z0-9._-]+/g, '-');
  const base = `${safeModel}_m${inbetweens}`;
  if (upscale?.enabled) {
    const stage = upscale.stage ?? 'pre';
    return `${base}_up${upscale.scale}x-${stage}`;
  }
  return base;
}

/**
 * Format a timestep strictly inside (0, 1) cleanly for `-s <timestep>`.
 */
export function formatRifeTimestep(timestep: number): string {
  if (!Number.isFinite(timestep) || timestep <= 0 || timestep >= 1) {
    throw new RangeError(`RIFE timestep must be strictly in (0, 1), received ${String(timestep)}`);
  }
  return Number(timestep.toFixed(6)).toString();
}

export interface RifePairArgsParams {
  frame0: string;
  frame1: string;
  output: string;
  timestep: number;
  modelDir: string;
  gpuId?: number;
  uhd?: boolean;
  ttaSpatial?: boolean;
  ttaTemporal?: boolean;
  threads?: string;
  verbose?: boolean;
}

/**
 * Build exact CLI arguments for pairwise `rife-ncnn-vulkan` interpolation:
 * `-0 <in0> -1 <in1> -o <out> -s <timestep> -m <model-dir> -g <gpu-id> [-u] [-x] [-z] [-j <l:p:s>] [-v]`
 */
export function buildRifePairArgs(params: RifePairArgsParams): string[] {
  const gpuId = params.gpuId ?? 0;
  if (!Number.isInteger(gpuId) || gpuId < -1) {
    throw new RangeError(`gpuId must be an integer >= -1, received ${String(gpuId)}`);
  }

  const args: string[] = [
    '-0',
    params.frame0,
    '-1',
    params.frame1,
    '-o',
    params.output,
    '-s',
    formatRifeTimestep(params.timestep),
    '-m',
    params.modelDir,
    '-g',
    String(gpuId),
  ];

  if (params.uhd) {
    args.push('-u');
  }
  if (params.ttaSpatial) {
    args.push('-x');
  }
  if (params.ttaTemporal) {
    args.push('-z');
  }
  if (params.threads && params.threads.trim().length > 0) {
    args.push('-j', params.threads.trim());
  }
  if (params.verbose) {
    args.push('-v');
  }

  return args;
}

export type RifeExecutionMode = 'directory' | 'pair';

export interface RifeDirArgsParams {
  inputDir: string;
  outputDir: string;
  totalFrames: number;
  modelDir: string;
  gpuId?: number;
  padDigits?: number;
  uhd?: boolean;
  ttaSpatial?: boolean;
  ttaTemporal?: boolean;
  threads?: string;
  verbose?: boolean;
}

/**
 * Build exact CLI arguments for single-process directory-batch `rife-ncnn-vulkan` interpolation:
 * `-i <inDir> -o <outDir> -n <totalFrames> -m <model-dir> -g <gpu-id> -f %04d.png [-u] [-x] [-z] [-j <l:p:s>] [-v]`
 *
 * Initialises Vulkan and loads the RIFE NCNN model weights once per shot (~10–15x faster than
 * per-frame process spawns). Callers still overwrite every integer keyframe slot verbatim
 * afterwards so SHA-256 bit-for-bit keyframe parity is preserved.
 */
export function buildRifeDirArgs(params: RifeDirArgsParams): string[] {
  const gpuId = params.gpuId ?? 0;
  if (!Number.isInteger(gpuId) || gpuId < -1) {
    throw new RangeError(`gpuId must be an integer >= -1, received ${String(gpuId)}`);
  }
  if (!Number.isInteger(params.totalFrames) || params.totalFrames < 2) {
    throw new RangeError(
      `totalFrames must be an integer >= 2, received ${String(params.totalFrames)}`,
    );
  }
  const padDigits = params.padDigits ?? 4;
  if (!Number.isInteger(padDigits) || padDigits < 1 || padDigits > 12) {
    throw new RangeError(`padDigits must be an integer in [1, 12], received ${String(padDigits)}`);
  }

  const args: string[] = [
    '-i',
    params.inputDir,
    '-o',
    params.outputDir,
    '-n',
    String(params.totalFrames),
    '-m',
    params.modelDir,
    '-g',
    String(gpuId),
    '-f',
    `%0${padDigits}d.png`,
  ];

  if (params.uhd) {
    args.push('-u');
  }
  if (params.ttaSpatial) {
    args.push('-x');
  }
  if (params.ttaTemporal) {
    args.push('-z');
  }
  if (params.threads && params.threads.trim().length > 0) {
    args.push('-j', params.threads.trim());
  }
  if (params.verbose) {
    args.push('-v');
  }

  return args;
}

/**
 * Verify every verbatim integer keyframe slot in `outputDir` matches its source keyframe SHA-256 bit-for-bit.
 * Throws `KeyframeIntegrityError` on any missing or tampered slot.
 */
export async function verifyKeyframeSlotsIntegrity(
  expectedHashes: readonly string[],
  keyframeSlots: readonly number[],
  outputDir: string,
  frameFiles: readonly string[],
): Promise<string[]> {
  if (expectedHashes.length !== keyframeSlots.length) {
    throw new Error(
      `Keyframe hash count (${expectedHashes.length}) does not match keyframe slot count (${keyframeSlots.length})`,
    );
  }

  const verified: string[] = [];
  for (let i = 0; i < keyframeSlots.length; i++) {
    const slot = keyframeSlots[i];
    const filename = frameFiles[slot];
    const targetPath = path.join(outputDir, filename);

    if (!existsSync(targetPath)) {
      throw new KeyframeIntegrityError({
        keyframeIndex: i,
        slotIndex: slot,
        filename,
        expectedSha256: expectedHashes[i],
        actualSha256: '<missing>',
      });
    }

    const actual = await sha256File(targetPath);
    if (actual !== expectedHashes[i]) {
      throw new KeyframeIntegrityError({
        keyframeIndex: i,
        slotIndex: slot,
        filename,
        expectedSha256: expectedHashes[i],
        actualSha256: actual,
      });
    }
    verified.push(actual);
  }
  return verified;
}

/* -------------------------------------------------------------------------- */
/* RIFE ncnn Vulkan Backend                                                   */
/* -------------------------------------------------------------------------- */

export interface RifeNcnnBackendOptions extends ToolResolveOptions {
  /** Injectable command runner so tests verify CLI args, timing, and error paths without spawning real binaries. */
  execRunner?: ExecRunner;
  /** Injectable monotonic clock in milliseconds (defaults to `performance.now`). */
  now?: () => number;
  /** Optional explicit GPU name override (skips probing when provided). */
  gpuName?: string;
  /** Prefer `'nihui'` or `'tntwise'` when resolving models supported by both (e.g. `rife-v4.6`). */
  preferredEngine?: 'nihui' | 'tntwise';
  /** Optional thread count override (`-j <load:proc:save>`). */
  threads?: string;
  /** Enable verbose stderr output (`-v`). */
  verbose?: boolean;
  /** Frame filename zero-padding width (default: 4 -> `0001.png`). */
  padDigits?: number;
  /**
   * Execution strategy for `rife-ncnn-vulkan`:
   * - `'directory'` (default in production): single-process directory batch (`-i`/`-o`/`-n`) with
   *   verbatim keyframe overwrite afterwards (~10–15x faster, one Vulkan init per shot).
   * - `'pair'`: pairwise `-0`/`-1`/`-s` invocation per synthesized frame.
   */
  executionMode?: RifeExecutionMode;
}

export interface RifeNcnnRunOptions extends FrameGenRunOptions {
  /** Optional shotId metadata persisted in `frames.json`. */
  shotId?: string;
  /** Optional sourcePath metadata persisted in `frames.json`. */
  sourcePath?: string;
  /** Optional keyframesDir label persisted in `frames.json`. */
  keyframesDir?: string;
  /** Whether to write `frames.json` (`FrameGenShotManifest`) inside `outputDir` (default: true). */
  writeManifest?: boolean;
}

function toPosixPath(value: string): string {
  return value.replace(/\\/g, '/');
}

export class RifeNcnnBackend implements FrameGenBackend {
  readonly id = 'rife-ncnn-vulkan' as const;
  readonly name = 'RIFE ncnn Vulkan';
  private readonly options: RifeNcnnBackendOptions;
  private cachedGpuProbe?: VulkanGpuProbeResult;

  constructor(options: RifeNcnnBackendOptions = {}) {
    this.options = options;
  }

  private async resolveCachedGpuName(
    gpuId: number,
    execRunner: ExecRunner,
  ): Promise<string | undefined> {
    if (this.options.gpuName) {
      return this.options.gpuName;
    }
    if (!this.cachedGpuProbe) {
      this.cachedGpuProbe = await probeVulkanGpu({
        toolsDir: this.options.toolsDir,
        env: this.options.env,
        platform: this.options.platform,
        execRunner,
      });
    }
    return (
      this.cachedGpuProbe.devices.find((d) => d.index === gpuId)?.name ??
      this.cachedGpuProbe.primaryGpu?.name
    );
  }

  async isAvailable(
    model?: string,
  ): Promise<{ available: boolean; reason?: string; gpuName?: string }> {
    const execRunner = this.options.execRunner ?? defaultExecRunner;
    const gpuName = await this.resolveCachedGpuName(0, execRunner);

    if (model && model.trim().length > 0) {
      try {
        resolveRifeTool(model, {
          toolsDir: this.options.toolsDir,
          env: this.options.env,
          platform: this.options.platform,
          preferredEngine: this.options.preferredEngine,
        });
        return { available: true, gpuName };
      } catch (err) {
        return {
          available: false,
          reason: err instanceof Error ? err.message : String(err),
          gpuName,
        };
      }
    }

    const installations = discoverRifeInstallations(this.options);
    const hasUsable = installations.some((inst) => Object.keys(inst.models).length > 0);
    if (!hasUsable) {
      return {
        available: false,
        reason: 'No rife-ncnn-vulkan installation with valid models (flownet.param + flownet.bin) was found.',
        gpuName,
      };
    }

    return { available: true, gpuName };
  }

  async listModels(): Promise<string[]> {
    return listAvailableRifeModels(this.options);
  }

  async run(options: RifeNcnnRunOptions): Promise<FrameGenVariantEntry> {
    const { config, sourceFps } = options;
    if (!Array.isArray(options.keyframePaths) || options.keyframePaths.length === 0) {
      throw new Error('RifeNcnnBackend.run requires at least one keyframe path');
    }
    if (!Number.isFinite(sourceFps) || sourceFps <= 0) {
      throw new RangeError(`sourceFps must be a positive finite number, received ${String(sourceFps)}`);
    }
    if (!Number.isInteger(config.inbetweens) || config.inbetweens < 0) {
      throw new RangeError(
        `config.inbetweens must be a non-negative integer, received ${String(config.inbetweens)}`,
      );
    }
    if (options.signal?.aborted) {
      throw new Error('Frame generation aborted before start');
    }

    const keyframePaths = options.keyframePaths.map((p) => path.resolve(p));
    const outputDir = path.resolve(options.outputDir);
    const now = this.options.now ?? (() => performance.now());
    const execRunner = this.options.execRunner ?? defaultExecRunner;
    const padDigits = this.options.padDigits ?? 4;
    const gpuId = config.gpuId ?? 0;
    const keyframeCount = keyframePaths.length;
    const inbetweens = config.inbetweens;
    const totalFrames = computeTotalInterpolatedFrames(keyframeCount, inbetweens);
    const synthesizedFrames = totalFrames - keyframeCount;
    const effectiveFps = computeEffectiveFrameGenFps(sourceFps, inbetweens);
    const keyframeSlots = computeKeyframeSlotIndices(keyframeCount, inbetweens);
    const pairTimesteps = computePairTimesteps(inbetweens);
    const normalizedUpscale = normalizeUpscaleConfig(config.upscale);
    const variantId =
      options.variantId?.trim() || buildVariantId(config.model, inbetweens, normalizedUpscale);

    const frameFiles: string[] = Array.from({ length: totalFrames }, (_, idx) =>
      formatFrameFilename(idx, padDigits),
    );

    const origDims = await readImageDimensions(keyframePaths[0]);

    // Probe & cache GPU name BEFORE starting the wall-clock timer so probe overhead never inflates totalWallTimeMs.
    let detectedGpuName: string | undefined = this.options.gpuName;
    if (!detectedGpuName && (synthesizedFrames > 0 || normalizedUpscale !== undefined)) {
      detectedGpuName = await this.resolveCachedGpuName(gpuId, execRunner);
    }

    const wallStart = now();
    let inferenceTimeMs = 0;

    const stageResult = await executeWithUpscaleStage(
      {
        keyframePaths,
        outputDir,
        upscale: normalizedUpscale,
        toolsDir: this.options.toolsDir,
        env: this.options.env,
        platform: this.options.platform,
        execRunner,
        now,
        onProgress: options.onProgress
          ? (p, msg) => {
              const scaled = normalizedUpscale?.stage === 'pre' ? p * 0.25 : 0.75 + p * 0.25;
              options.onProgress?.(scaled, msg);
            }
          : undefined,
        signal: options.signal,
      },
      async (rifeInputKeyframes, targetDir) => {
        await mkdir(targetDir, { recursive: true });

        // Compute expected SHA-256 digests of the RIFE input keyframes before writing.
        const expectedHashes: string[] = [];
        for (const kfPath of rifeInputKeyframes) {
          expectedHashes.push(await sha256File(kfPath));
        }

        // Copy every original keyframe i verbatim into exact integer slot i * (M + 1).
        for (let i = 0; i < rifeInputKeyframes.length; i++) {
          if (options.signal?.aborted) {
            throw new Error('Frame generation aborted while copying keyframes');
          }
          const slot = keyframeSlots[i];
          const destPath = path.join(targetDir, frameFiles[slot]);
          await copyFile(rifeInputKeyframes[i], destPath);
        }

        // Synthesize intermediate frames when M >= 1 and K >= 2.
        if (inbetweens >= 1 && rifeInputKeyframes.length >= 2) {
          const resolvedTool = resolveRifeTool(config.model, {
            toolsDir: this.options.toolsDir,
            env: this.options.env,
            platform: this.options.platform,
            preferredEngine: this.options.preferredEngine,
          });

          // Default to fast single-process directory batch in production (real execRunner),
          // while keeping pairwise mode default when a custom mock execRunner is injected without
          // explicitly opting into `'directory'`.
          const executionMode: RifeExecutionMode =
            this.options.executionMode ?? (this.options.execRunner ? 'pair' : 'directory');

          // Defensively normalize any non-RGB PNG inputs (e.g. RGBA colorType=6) to temporary
          // 24-bit RGB PNGs (inside targetDir so zero files touch C: drive) while keeping
          // verbatim originals on integer slots.
          const normalizedInputs = await ensureRgbPngInputsForRife(
            rifeInputKeyframes,
            padDigits,
            options.signal,
            targetDir,
          );

          try {
            if (executionMode === 'directory') {
              if (options.signal?.aborted) {
                throw new Error('Frame generation aborted before RIFE directory batch');
              }

              const batchInDir = await mkdtemp(path.join(targetDir, '.rife-in-'));
              try {
                for (let i = 0; i < normalizedInputs.paths.length; i++) {
                  if (options.signal?.aborted) {
                    throw new Error('Frame generation aborted while preparing RIFE batch inputs');
                  }
                  const stagedPath = path.join(batchInDir, formatFrameFilename(i, padDigits));
                  await copyFile(normalizedInputs.paths[i], stagedPath);
                }

                const args = buildRifeDirArgs({
                  inputDir: batchInDir,
                  outputDir: targetDir,
                  totalFrames,
                  modelDir: resolvedTool.modelDir,
                  gpuId,
                  padDigits,
                  uhd: config.uhd,
                  ttaSpatial: config.ttaSpatial,
                  ttaTemporal: config.ttaTemporal,
                  threads: this.options.threads,
                  verbose: this.options.verbose,
                });

                const batchStart = now();
                const res = await execRunner(resolvedTool.binaryPath, args, {
                  cwd: path.dirname(resolvedTool.binaryPath),
                  env: this.options.env,
                  signal: options.signal,
                });
                const batchElapsed = Math.max(0, now() - batchStart);

                if (res.exitCode !== 0) {
                  const detail = (res.stderr || res.stdout).trim();
                  throw new Error(
                    `rife-ncnn-vulkan directory batch failed (${keyframeCount} -> ${totalFrames} frames, ${config.model}) ` +
                      `with exit code ${res.exitCode}${detail ? `: ${detail}` : ''}`,
                  );
                }

                for (let idx = 0; idx < frameFiles.length; idx++) {
                  const expectedOut = path.join(targetDir, frameFiles[idx]);
                  if (!existsSync(expectedOut)) {
                    throw new Error(
                      `rife-ncnn-vulkan exited 0 but did not produce expected frame "${expectedOut}"`,
                    );
                  }
                }

                // Restore every original integer keyframe slot verbatim bit-for-bit after RIFE
                // finishes so SHA-256 keyframe integrity is 100% preserved for all M >= 1.
                for (let i = 0; i < rifeInputKeyframes.length; i++) {
                  const slot = keyframeSlots[i];
                  const destPath = path.join(targetDir, frameFiles[slot]);
                  await copyFile(rifeInputKeyframes[i], destPath);
                }

                inferenceTimeMs += batchElapsed;

                if (!detectedGpuName) {
                  const parsedGpus = parseNcnnGpuList(`${res.stdout}\n${res.stderr}`);
                  if (parsedGpus.length > 0) {
                    detectedGpuName =
                      parsedGpus.find((g) => g.index === gpuId)?.name ?? parsedGpus[0].name;
                  }
                }

                if (options.onProgress) {
                  const progress =
                    normalizedUpscale?.stage === 'pre'
                      ? 1
                      : normalizedUpscale?.stage === 'post'
                        ? 0.75
                        : 1;
                  options.onProgress(
                    progress,
                    `Synthesized ${synthesizedFrames}/${synthesizedFrames} in directory batch (${config.model}, ${batchElapsed.toFixed(0)}ms total)`,
                  );
                }
              } finally {
                await rm(batchInDir, { recursive: true, force: true }).catch(() => {});
              }
            } else {
              let completedSynth = 0;
              for (let i = 0; i < normalizedInputs.paths.length - 1; i++) {
                const frame0 = normalizedInputs.paths[i];
                const frame1 = normalizedInputs.paths[i + 1];
                const baseSlot = keyframeSlots[i];

                for (let k = 0; k < pairTimesteps.length; k++) {
                  if (options.signal?.aborted) {
                    throw new Error('Frame generation aborted during RIFE interpolation');
                  }

                  const timestep = pairTimesteps[k];
                  const targetSlot = baseSlot + k + 1;
                  const targetFile = frameFiles[targetSlot];
                  const outPath = path.join(targetDir, targetFile);

                  const args = buildRifePairArgs({
                    frame0,
                    frame1,
                    output: outPath,
                    timestep,
                    modelDir: resolvedTool.modelDir,
                    gpuId,
                    uhd: config.uhd,
                    ttaSpatial: config.ttaSpatial,
                    ttaTemporal: config.ttaTemporal,
                    threads: this.options.threads,
                    verbose: this.options.verbose,
                  });

                  const stepStart = now();
                  const res = await execRunner(resolvedTool.binaryPath, args, {
                    cwd: path.dirname(resolvedTool.binaryPath),
                    env: this.options.env,
                    signal: options.signal,
                  });
                  const stepElapsed = Math.max(0, now() - stepStart);

                  if (res.exitCode !== 0) {
                    const detail = (res.stderr || res.stdout).trim();
                    throw new Error(
                      `rife-ncnn-vulkan failed on pair (${i}->${i + 1}) timestep=${formatRifeTimestep(timestep)} ` +
                        `("${targetFile}") with exit code ${res.exitCode}${detail ? `: ${detail}` : ''}`,
                    );
                  }

                  if (!existsSync(outPath)) {
                    throw new Error(
                      `rife-ncnn-vulkan exited 0 but did not produce expected frame "${outPath}"`,
                    );
                  }

                  inferenceTimeMs += stepElapsed;

                  if (!detectedGpuName) {
                    const parsedGpus = parseNcnnGpuList(`${res.stdout}\n${res.stderr}`);
                    if (parsedGpus.length > 0) {
                      detectedGpuName =
                        parsedGpus.find((g) => g.index === gpuId)?.name ?? parsedGpus[0].name;
                    }
                  }

                  completedSynth += 1;
                  if (options.onProgress) {
                    const rawFraction = completedSynth / synthesizedFrames;
                    const progress =
                      normalizedUpscale?.stage === 'pre'
                        ? 0.25 + rawFraction * 0.75
                        : normalizedUpscale?.stage === 'post'
                          ? rawFraction * 0.75
                          : rawFraction;
                    options.onProgress(
                      progress,
                      `Synthesized ${completedSynth}/${synthesizedFrames} (${config.model}, s=${formatRifeTimestep(timestep)})`,
                    );
                  }
                }
              }
            }
          } finally {
            if (normalizedInputs.tempDir) {
              await rm(normalizedInputs.tempDir, { recursive: true, force: true });
            }
          }
        } else {
          options.onProgress?.(1, `Copied ${keyframeCount} raw keyframes verbatim (M=0)`);
        }

        // SHA-256 verify EVERY integer keyframe slot after synthesis completes.
        const verifiedHashes = await verifyKeyframeSlotsIntegrity(
          expectedHashes,
          keyframeSlots,
          targetDir,
          frameFiles,
        );

        return {
          framePaths: frameFiles.map((file) => path.join(targetDir, file)),
          verifiedHashes,
        };
      },
    );

    const totalWallTimeMs = Math.max(0, now() - wallStart);
    const outDims = await readImageDimensions(stageResult.finalFramePaths[0]);

    // For post-upscale, compute SHA-256 digests of final upscaled keyframe slots in outputDir.
    const finalKeyframeSha256 =
      stageResult.stage === 'post'
        ? await Promise.all(
            keyframeSlots.map((slot) => sha256File(path.join(outputDir, frameFiles[slot]))),
          )
        : stageResult.interpolation.verifiedHashes;

    const gpuName =
      detectedGpuName ?? (synthesizedFrames === 0 && !normalizedUpscale ? 'CPU / Raw Bypass' : 'Unknown Vulkan GPU');

    const telemetry: FrameGenTelemetry = {
      backend: this.id,
      model: config.model,
      gpuName,
      gpuId,
      keyframeCount,
      inbetweens,
      totalFrames,
      synthesizedFrames,
      inputWidth: origDims.width,
      inputHeight: origDims.height,
      outputWidth: outDims.width,
      outputHeight: outDims.height,
      totalWallTimeMs,
      inferenceTimeMs,
      msPerSynthesizedFrame: synthesizedFrames > 0 ? inferenceTimeMs / synthesizedFrames : 0,
      effectiveFpsThroughput:
        totalWallTimeMs > 0 ? totalFrames / (totalWallTimeMs / 1000) : 0,
      ...(stageResult.upscale !== undefined
        ? { upscaleTimeMs: stageResult.upscale.upscaleTimeMs }
        : {}),
      keyframeIntegrityVerified: true,
      generatedAt: new Date().toISOString(),
    };

    const variant: FrameGenVariantEntry = {
      variantId,
      backend: this.id,
      model: config.model,
      inbetweens,
      sourceFps,
      effectiveFps,
      keyframeCount,
      totalFrames,
      width: outDims.width,
      height: outDims.height,
      ...(normalizedUpscale ? { upscale: normalizedUpscale } : {}),
      framesDir: toPosixPath(options.framesDirLabel ?? outputDir),
      frameFiles,
      keyframeSlots,
      keyframeSha256: finalKeyframeSha256,
      telemetry,
    };

    if (options.writeManifest !== false) {
      const keyframesDir = toPosixPath(options.keyframesDir ?? path.dirname(keyframePaths[0]));
      const shotManifest: FrameGenShotManifest = {
        version: 1,
        shotId: options.shotId ?? (path.basename(path.dirname(outputDir)) || variantId),
        sourcePath: toPosixPath(options.sourcePath ?? keyframesDir),
        sourceFps,
        keyframeCount,
        keyframesDir,
        defaultVariantId: variantId,
        variants: [variant],
      };
      await writeFile(
        path.join(outputDir, 'frames.json'),
        `${JSON.stringify(shotManifest, null, 2)}\n`,
        'utf8',
      );
    }

    return variant;
  }
}

/* -------------------------------------------------------------------------- */
/* Raw Passthrough Backend (`M = 0`)                                          */
/* -------------------------------------------------------------------------- */

export class RawPassthroughBackend implements FrameGenBackend {
  readonly id = 'raw' as const;
  readonly name = 'Raw Keyframe Passthrough';
  private readonly inner: RifeNcnnBackend;

  constructor(options: RifeNcnnBackendOptions = {}) {
    this.inner = new RifeNcnnBackend({ ...options, gpuName: options.gpuName ?? 'CPU / Raw Bypass' });
  }

  async isAvailable(): Promise<{ available: boolean; reason?: string; gpuName?: string }> {
    return { available: true, gpuName: 'CPU / Raw Bypass' };
  }

  async listModels(): Promise<string[]> {
    return ['raw'];
  }

  async run(options: RifeNcnnRunOptions): Promise<FrameGenVariantEntry> {
    const resolvedOutputDir = path.resolve(options.outputDir);
    const resolvedKeyframes = options.keyframePaths.map((p) => path.resolve(p));
    const variant = await this.inner.run({
      ...options,
      keyframePaths: resolvedKeyframes,
      outputDir: resolvedOutputDir,
      writeManifest: false,
      config: {
        ...options.config,
        backend: 'raw',
        model: options.config.model || 'raw',
        inbetweens: 0,
      },
    });
    const patched: FrameGenVariantEntry = {
      ...variant,
      backend: 'raw',
      telemetry: {
        ...variant.telemetry,
        backend: 'raw',
      },
    };
    if (options.writeManifest !== false) {
      const keyframesDir = toPosixPath(options.keyframesDir ?? path.dirname(resolvedKeyframes[0]));
      const shotManifest: FrameGenShotManifest = {
        version: 1,
        shotId: options.shotId ?? (path.basename(path.dirname(resolvedOutputDir)) || patched.variantId),
        sourcePath: toPosixPath(options.sourcePath ?? keyframesDir),
        sourceFps: options.sourceFps,
        keyframeCount: resolvedKeyframes.length,
        keyframesDir,
        defaultVariantId: patched.variantId,
        variants: [patched],
      };
      await writeFile(
        path.join(resolvedOutputDir, 'frames.json'),
        `${JSON.stringify(shotManifest, null, 2)}\n`,
        'utf8',
      );
    }
    return patched;
  }
}

// Auto-register default built-in backends if not already registered.
if (!getFrameGenBackend('rife-ncnn-vulkan')) {
  registerFrameGenBackend(new RifeNcnnBackend());
}
if (!getFrameGenBackend('raw')) {
  registerFrameGenBackend(new RawPassthroughBackend());
}
