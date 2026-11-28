import { existsSync } from 'node:fs';
import { mkdir, open, rm } from 'node:fs/promises';
import path from 'node:path';
import sharp from 'sharp';
import type { UpscaleConfig, UpscaleScale, UpscaleStage } from '../core/types.js';
import {
  defaultExecRunner,
  getDefaultRealEsrganModel,
  resolveRealEsrganTool,
  validateRealEsrganModelScale,
  type ExecRunner,
  type ToolResolveOptions,
} from './toolManager.js';

const PNG_SIGNATURE = Buffer.from([0x89, 0x50, 0x4e, 0x47, 0x0d, 0x0a, 0x1a, 0x0a]);

export interface ImageDimensions {
  width: number;
  height: number;
}

/**
 * Read pixel dimensions from a PNG (via fast IHDR header parse) or fallback to sharp for JPEG/WebP.
 * Returns `{ width: 0, height: 0 }` only when bytes are not a recognized image (e.g. synthetic test stubs).
 */
export async function readImageDimensions(filePath: string): Promise<ImageDimensions> {
  try {
    const handle = await open(filePath, 'r');
    try {
      const header = Buffer.alloc(24);
      const { bytesRead } = await handle.read(header, 0, 24, 0);
      if (
        bytesRead >= 24 &&
        header.subarray(0, 8).equals(PNG_SIGNATURE) &&
        header.subarray(12, 16).toString('ascii') === 'IHDR'
      ) {
        return {
          width: header.readUInt32BE(16),
          height: header.readUInt32BE(20),
        };
      }
    } finally {
      await handle.close();
    }
  } catch {
    return { width: 0, height: 0 };
  }

  try {
    const meta = await sharp(filePath).metadata();
    return {
      width: meta.width ?? 0,
      height: meta.height ?? 0,
    };
  } catch {
    return { width: 0, height: 0 };
  }
}

export interface RealEsrganArgsParams {
  inputPath: string;
  outputPath: string;
  scale: UpscaleScale;
  modelsDir: string;
  model: string;
  gpuId?: number;
  tileSize?: number;
  tta?: boolean;
  format?: 'png' | 'jpg' | 'webp';
  threads?: string;
  verbose?: boolean;
}

/**
 * Normalize and validate an optional `UpscaleConfig`, defaulting `stage` to `'pre'`
 * and `model` to the scale-appropriate bundled Real-ESRGAN model.
 */
export function normalizeUpscaleConfig(
  config?: Partial<UpscaleConfig> & { enabled?: boolean; scale?: number },
): UpscaleConfig | undefined {
  if (!config || !config.enabled) {
    return undefined;
  }

  const scale = config.scale ?? 2;
  if (scale !== 2 && scale !== 4) {
    throw new RangeError(`Unsupported upscale scale "${String(scale)}". Must be 2 or 4.`);
  }

  const stage: UpscaleStage = config.stage ?? 'pre';
  if (stage !== 'pre' && stage !== 'post') {
    throw new RangeError(`Unsupported upscale stage "${String(stage)}". Must be 'pre' or 'post'.`);
  }

  const model = config.model?.trim() || getDefaultRealEsrganModel(scale);
  validateRealEsrganModelScale(model, scale);

  if (config.tileSize !== undefined && (!Number.isInteger(config.tileSize) || config.tileSize < 0)) {
    throw new RangeError(`upscale.tileSize must be a non-negative integer, received ${String(config.tileSize)}`);
  }

  if (config.gpuId !== undefined && (!Number.isInteger(config.gpuId) || config.gpuId < -1)) {
    throw new RangeError(`upscale.gpuId must be an integer >= -1, received ${String(config.gpuId)}`);
  }

  return {
    enabled: true,
    scale,
    stage,
    model,
    tileSize: config.tileSize,
    gpuId: config.gpuId,
    tta: config.tta,
  };
}

/**
 * Build exact CLI arguments for `realesrgan-ncnn-vulkan.exe` after validating model/scale compatibility.
 *
 * Verified CLI syntax:
 * `-i <in> -o <out> -s <2|4> -m <models-dir> -n <model-name> -g <gpu-id> -f <png|jpg|webp> [-t <tile>] [-x] [-j <l:p:s>] [-v]`
 */
export function buildRealEsrganArgs(params: RealEsrganArgsParams): string[] {
  validateRealEsrganModelScale(params.model, params.scale);

  const gpuId = params.gpuId ?? 0;
  if (!Number.isInteger(gpuId) || gpuId < -1) {
    throw new RangeError(`gpuId must be an integer >= -1, received ${String(gpuId)}`);
  }

  const args: string[] = [
    '-i',
    params.inputPath,
    '-o',
    params.outputPath,
    '-s',
    String(params.scale),
    '-m',
    params.modelsDir,
    '-n',
    params.model,
    '-g',
    String(gpuId),
    '-f',
    params.format ?? 'png',
  ];

  if (params.tileSize !== undefined) {
    if (!Number.isInteger(params.tileSize) || params.tileSize < 0) {
      throw new RangeError(`tileSize must be a non-negative integer, received ${String(params.tileSize)}`);
    }
    args.push('-t', String(params.tileSize));
  }

  if (params.tta) {
    args.push('-x');
  }

  if (params.threads && params.threads.trim().length > 0) {
    args.push('-j', params.threads.trim());
  }

  if (params.verbose) {
    args.push('-v');
  }

  return args;
}

export interface UpscaleSequenceOptions extends ToolResolveOptions {
  /** Ordered absolute paths to frames to upscale. */
  inputPaths: string[];
  /** Directory where upscaled frames will be written (preserving input basenames). */
  outputDir: string;
  /** Upscale configuration (`scale: 2 | 4`, `stage: 'pre' | 'post'`, optional `model`, etc.). */
  config: UpscaleConfig;
  /** Optional threads flag (`-j <l:p:s>`). */
  threads?: string;
  /** Enable verbose stderr logs (`-v`). */
  verbose?: boolean;
  /** Injectable command runner for deterministic unit tests. */
  execRunner?: ExecRunner;
  /** Injectable monotonic clock (ms) for deterministic timing telemetry tests. */
  now?: () => number;
  /** Optional progress callback receiving [0, 1] and status message. */
  onProgress?: (progress: number, message: string) => void;
  /** Optional cancellation signal. */
  signal?: AbortSignal;
}

export interface UpscaleSequenceResult {
  enabled: boolean;
  stage: UpscaleStage;
  scale: UpscaleScale;
  model: string;
  outputPaths: string[];
  outputFiles: string[];
  frameCount: number;
  inputWidth: number;
  inputHeight: number;
  outputWidth: number;
  outputHeight: number;
  upscaleTimeMs: number;
  msPerFrame: number;
}

/**
 * Upscale an ordered sequence of frame images using `realesrgan-ncnn-vulkan`.
 */
export async function upscaleFrameSequence(
  options: UpscaleSequenceOptions,
): Promise<UpscaleSequenceResult> {
  if (options.inputPaths.length === 0) {
    throw new Error('upscaleFrameSequence requires at least one input frame path');
  }

  const resolvedInputPaths = options.inputPaths.map((p) => path.resolve(p));
  const resolvedOutputDir = path.resolve(options.outputDir);
  const normalized = normalizeUpscaleConfig(options.config);
  const inputDims = await readImageDimensions(resolvedInputPaths[0]);

  if (!normalized) {
    return {
      enabled: false,
      stage: options.config.stage ?? 'pre',
      scale: options.config.scale,
      model: options.config.model ?? getDefaultRealEsrganModel(options.config.scale),
      outputPaths: [...resolvedInputPaths],
      outputFiles: resolvedInputPaths.map((p) => path.basename(p)),
      frameCount: resolvedInputPaths.length,
      inputWidth: inputDims.width,
      inputHeight: inputDims.height,
      outputWidth: inputDims.width,
      outputHeight: inputDims.height,
      upscaleTimeMs: 0,
      msPerFrame: 0,
    };
  }

  const resolvedTool = resolveRealEsrganTool(normalized.scale, normalized.model, options);
  const execRunner = options.execRunner ?? defaultExecRunner;
  const now = options.now ?? (() => performance.now());

  await mkdir(resolvedOutputDir, { recursive: true });

  const outputPaths: string[] = [];
  const outputFiles: string[] = [];
  const totalStart = now();

  for (let i = 0; i < resolvedInputPaths.length; i++) {
    if (options.signal?.aborted) {
      throw new Error('Upscaling aborted by signal');
    }

    const inputPath = resolvedInputPaths[i];
    const fileName = path.basename(inputPath);
    const outputPath = path.join(resolvedOutputDir, fileName);

    const args = buildRealEsrganArgs({
      inputPath,
      outputPath,
      scale: resolvedTool.scale,
      modelsDir: resolvedTool.modelsDir,
      model: resolvedTool.modelName,
      gpuId: normalized.gpuId ?? 0,
      tileSize: normalized.tileSize,
      tta: normalized.tta,
      format: 'png',
      threads: options.threads,
      verbose: options.verbose,
    });

    const result = await execRunner(resolvedTool.binaryPath, args, {
      cwd: path.dirname(resolvedTool.binaryPath),
      env: options.env,
      signal: options.signal,
    });

    if (result.exitCode !== 0) {
      const detail = (result.stderr || result.stdout).trim();
      throw new Error(
        `realesrgan-ncnn-vulkan failed on frame ${i + 1}/${resolvedInputPaths.length} ("${fileName}") ` +
          `with exit code ${result.exitCode}${detail ? `: ${detail}` : ''}`,
      );
    }

    if (!existsSync(outputPath)) {
      throw new Error(
        `realesrgan-ncnn-vulkan exited 0 but did not produce expected output file "${outputPath}"`,
      );
    }

    outputPaths.push(outputPath);
    outputFiles.push(fileName);
    options.onProgress?.(
      (i + 1) / resolvedInputPaths.length,
      `Upscaled ${i + 1}/${resolvedInputPaths.length} (${resolvedTool.modelName} ${resolvedTool.scale}x)`,
    );
  }

  const upscaleTimeMs = Math.max(0, now() - totalStart);
  const outputDims = await readImageDimensions(outputPaths[0]);

  return {
    enabled: true,
    stage: normalized.stage,
    scale: resolvedTool.scale,
    model: resolvedTool.modelName,
    outputPaths,
    outputFiles,
    frameCount: outputPaths.length,
    inputWidth: inputDims.width,
    inputHeight: inputDims.height,
    outputWidth: outputDims.width,
    outputHeight: outputDims.height,
    upscaleTimeMs,
    msPerFrame: outputPaths.length > 0 ? upscaleTimeMs / outputPaths.length : 0,
  };
}

export interface UpscaleStageExecutionOptions extends ToolResolveOptions {
  keyframePaths: string[];
  outputDir: string;
  upscale?: UpscaleConfig;
  execRunner?: ExecRunner;
  now?: () => number;
  onProgress?: (progress: number, message: string) => void;
  signal?: AbortSignal;
}

export interface UpscaleStageInterpolationOutput {
  framePaths: string[];
}

export interface UpscaleStageExecutionResult<T extends UpscaleStageInterpolationOutput> {
  interpolation: T;
  upscale?: UpscaleSequenceResult;
  finalFramePaths: string[];
  stage: UpscaleStage | 'none';
}

/**
 * Orchestrate opt-in `pre` vs `post` upscaling around an interpolation step:
 * - `'pre'` (default): upscales the K keyframes first into a staging directory, then interpolates into `outputDir`.
 * - `'post'`: interpolates the K keyframes into a staging directory first, then upscales all N frames into `outputDir`.
 */
export async function executeWithUpscaleStage<T extends UpscaleStageInterpolationOutput>(
  options: UpscaleStageExecutionOptions,
  interpolate: (inputKeyframePaths: string[], targetDir: string) => Promise<T>,
): Promise<UpscaleStageExecutionResult<T>> {
  const resolvedKeyframePaths = options.keyframePaths.map((p) => path.resolve(p));
  const resolvedOutputDir = path.resolve(options.outputDir);
  const normalized = normalizeUpscaleConfig(options.upscale);

  if (!normalized) {
    const interpolation = await interpolate(resolvedKeyframePaths, resolvedOutputDir);
    return {
      interpolation,
      finalFramePaths: interpolation.framePaths,
      stage: 'none',
    };
  }

  const stagingDir = path.join(resolvedOutputDir, `.upscale-${normalized.stage}-staging`);
  await mkdir(resolvedOutputDir, { recursive: true });

  try {
    if (normalized.stage === 'pre') {
      const upscale = await upscaleFrameSequence({
        inputPaths: resolvedKeyframePaths,
        outputDir: stagingDir,
        config: normalized,
        toolsDir: options.toolsDir,
        env: options.env,
        platform: options.platform,
        execRunner: options.execRunner,
        now: options.now,
        onProgress: options.onProgress,
        signal: options.signal,
      });

      const interpolation = await interpolate(upscale.outputPaths, resolvedOutputDir);
      return {
        interpolation,
        upscale,
        finalFramePaths: interpolation.framePaths,
        stage: 'pre',
      };
    }

    // stage === 'post'
    const interpolation = await interpolate(resolvedKeyframePaths, stagingDir);
    const upscale = await upscaleFrameSequence({
      inputPaths: interpolation.framePaths,
      outputDir: resolvedOutputDir,
      config: normalized,
      toolsDir: options.toolsDir,
      env: options.env,
      platform: options.platform,
      execRunner: options.execRunner,
      now: options.now,
      onProgress: options.onProgress,
      signal: options.signal,
    });

    return {
      interpolation,
      upscale,
      finalFramePaths: upscale.outputPaths,
      stage: 'post',
    };
  } finally {
    if (existsSync(stagingDir)) {
      await rm(stagingDir, { recursive: true, force: true });
    }
  }
}
