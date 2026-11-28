import { existsSync } from 'node:fs';
import { mkdir, readFile, writeFile } from 'node:fs/promises';
import path from 'node:path';
import type {
  FrameGenBackend,
  FrameGenBackendId,
  FrameGenConfig,
  FrameGenShotManifest,
  FrameGenVariantEntry,
  ProjectFrameGenIndex,
  UpscaleConfig,
} from '../core/types.js';
import { requireFrameGenBackend } from './backend.js';
import {
  buildVariantId,
  RifeNcnnBackend,
  type RifeNcnnRunOptions,
} from './rifeNcnn.js';
import type { ExecRunner, ToolResolveOptions } from './toolManager.js';
import { normalizeUpscaleConfig } from './upscaler.js';

function toPosixPath(value: string): string {
  return value.replace(/\\/g, '/');
}

function toProjectRelativePath(projectDir: string, targetPath: string): string {
  const rel = path.relative(projectDir, targetPath);
  if (!rel || rel.startsWith('..') || path.isAbsolute(rel)) {
    return toPosixPath(targetPath);
  }
  return toPosixPath(rel);
}

function isPlaceholderGpuName(name?: string): boolean {
  if (!name) return true;
  const trimmed = name.trim();
  return (
    trimmed.length === 0 ||
    trimmed === 'CPU / Raw Bypass' ||
    trimmed === 'Unknown Vulkan GPU'
  );
}

/* -------------------------------------------------------------------------- */
/* Index Persistence & Merging                                                */
/* -------------------------------------------------------------------------- */

/**
 * Read an existing `projects/<id>/.framegen/index.json` if present.
 */
export async function readProjectFrameGenIndex(
  indexPath: string,
): Promise<ProjectFrameGenIndex | undefined> {
  if (!existsSync(indexPath)) {
    return undefined;
  }
  const raw = await readFile(indexPath, 'utf8');
  const parsed = JSON.parse(raw) as Partial<ProjectFrameGenIndex>;
  if (
    !parsed ||
    parsed.version !== 1 ||
    typeof parsed.projectId !== 'string' ||
    typeof parsed.shots !== 'object' ||
    parsed.shots === null
  ) {
    throw new Error(`Invalid ProjectFrameGenIndex file at "${indexPath}"`);
  }
  return parsed as ProjectFrameGenIndex;
}

export interface MergeProjectIndexParams {
  projectId: string;
  shotManifest: FrameGenShotManifest;
  gpuName?: string;
  updatedAt?: string;
}

/**
 * Merge a shot's newly generated variants into an existing `ProjectFrameGenIndex`,
 * preserving all other shots and preserving any non-overlapping variants on the same shot.
 */
export function mergeProjectFrameGenIndex(
  existing: ProjectFrameGenIndex | undefined,
  params: MergeProjectIndexParams,
): ProjectFrameGenIndex {
  const updatedAt = params.updatedAt ?? new Date().toISOString();
  const shots: Record<string, FrameGenShotManifest> = existing ? { ...existing.shots } : {};
  const existingShot = shots[params.shotManifest.shotId];

  if (existingShot) {
    const mergedVariants: FrameGenVariantEntry[] = [...existingShot.variants];
    const indexById = new Map<string, number>();
    for (let i = 0; i < mergedVariants.length; i++) {
      indexById.set(mergedVariants[i].variantId, i);
    }

    for (const incoming of params.shotManifest.variants) {
      const existingIdx = indexById.get(incoming.variantId);
      if (existingIdx !== undefined) {
        mergedVariants[existingIdx] = incoming;
      } else {
        indexById.set(incoming.variantId, mergedVariants.length);
        mergedVariants.push(incoming);
      }
    }

    shots[params.shotManifest.shotId] = {
      version: 1,
      shotId: params.shotManifest.shotId,
      sourcePath: params.shotManifest.sourcePath,
      sourceFps: params.shotManifest.sourceFps,
      keyframeCount: params.shotManifest.keyframeCount,
      keyframesDir: params.shotManifest.keyframesDir,
      defaultVariantId:
        params.shotManifest.defaultVariantId ?? existingShot.defaultVariantId,
      variants: mergedVariants,
    };
  } else {
    shots[params.shotManifest.shotId] = {
      ...params.shotManifest,
      variants: [...params.shotManifest.variants],
    };
  }

  let resolvedGpuName = existing?.gpuName;
  if (params.gpuName && !isPlaceholderGpuName(params.gpuName)) {
    resolvedGpuName = params.gpuName;
  } else if (!resolvedGpuName && params.gpuName) {
    resolvedGpuName = params.gpuName;
  }

  return {
    version: 1,
    projectId: params.projectId,
    updatedAt,
    ...(resolvedGpuName ? { gpuName: resolvedGpuName } : {}),
    shots,
  };
}

/* -------------------------------------------------------------------------- */
/* Markdown Benchmark Report Generator                                        */
/* -------------------------------------------------------------------------- */

export interface FormatBenchmarkOptions {
  title?: string;
}

function formatMs(ms: number): string {
  return ms.toFixed(1);
}

function formatUpscaleLabel(upscale?: UpscaleConfig): string {
  if (!upscale?.enabled) {
    return 'off';
  }
  const modelPart = upscale.model ? ` (${upscale.model})` : '';
  return `${upscale.scale}x ${upscale.stage}${modelPart}`;
}

/**
 * Format a `ProjectFrameGenIndex` into a clean GitHub-Flavored Markdown benchmark report.
 */
export function formatBenchmarkMarkdown(
  index: ProjectFrameGenIndex,
  options: FormatBenchmarkOptions = {},
): string {
  const title = options.title ?? `Frame-Gen Benchmark Report — ${index.projectId}`;
  const shotList = Object.values(index.shots);
  const totalVariants = shotList.reduce((acc, shot) => acc + shot.variants.length, 0);

  const lines: string[] = [
    `# ${title}`,
    '',
    `- **Project:** \`${index.projectId}\``,
    `- **GPU:** ${index.gpuName ?? 'Unknown'}`,
    `- **Updated:** \`${index.updatedAt}\``,
    `- **Shots:** ${shotList.length} | **Variants:** ${totalVariants}`,
    '',
  ];

  if (shotList.length === 0) {
    lines.push('_No frame-generation variants recorded yet._', '');
    return lines.join('\n');
  }

  for (const shot of shotList) {
    lines.push(`## Shot: \`${shot.shotId}\``);
    lines.push('');
    lines.push(
      `Source: \`${shot.sourcePath}\` | Keyframes ($K$): **${shot.keyframeCount}** | Source FPS: **${shot.sourceFps}**`,
    );
    lines.push('');
    lines.push(
      '| Variant | Model | M | Upscale | Frames | Resolution | Eff. FPS | Wall (ms) | Inference (ms) | ms / Synth | Throughput (FPS) | Upscale (ms) | SHA-256 |',
    );
    lines.push(
      '| :--- | :--- | ---: | :--- | ---: | :---: | ---: | ---: | ---: | ---: | ---: | ---: | :---: |',
    );

    let fastestSynth: FrameGenVariantEntry | undefined;
    let verifiedCount = 0;

    for (const variant of shot.variants) {
      const t = variant.telemetry;
      if (t.keyframeIntegrityVerified) {
        verifiedCount += 1;
      }
      if (
        t.synthesizedFrames > 0 &&
        (!fastestSynth || t.msPerSynthesizedFrame < fastestSynth.telemetry.msPerSynthesizedFrame)
      ) {
        fastestSynth = variant;
      }

      const resolution =
        variant.width > 0 && variant.height > 0 ? `${variant.width}x${variant.height}` : '—';
      const msPerSynth =
        t.synthesizedFrames > 0 ? formatMs(t.msPerSynthesizedFrame) : '—';
      const upscaleMs =
        t.upscaleTimeMs !== undefined ? formatMs(t.upscaleTimeMs) : '—';
      const shaStatus = t.keyframeIntegrityVerified ? 'PASS' : 'FAIL';

      lines.push(
        `| \`${variant.variantId}\` | \`${variant.model}\` | ${variant.inbetweens} | ${formatUpscaleLabel(variant.upscale)} | ${variant.totalFrames} | ${resolution} | ${variant.effectiveFps} | ${formatMs(t.totalWallTimeMs)} | ${formatMs(t.inferenceTimeMs)} | ${msPerSynth} | ${t.effectiveFpsThroughput.toFixed(1)} | ${upscaleMs} | ${shaStatus} |`,
      );
    }

    lines.push('');
    const summaryParts: string[] = [
      `Keyframe SHA-256 verification: **${verifiedCount}/${shot.variants.length} PASS**`,
    ];
    if (fastestSynth) {
      summaryParts.push(
        `Fastest synthesis: \`${fastestSynth.variantId}\` (**${formatMs(fastestSynth.telemetry.msPerSynthesizedFrame)} ms/frame**)`,
      );
    }
    lines.push(`> ${summaryParts.join(' · ')}`);
    lines.push('');
  }

  return lines.join('\n');
}

/* -------------------------------------------------------------------------- */
/* Sweep Orchestrator                                                         */
/* -------------------------------------------------------------------------- */

export interface FrameGenSweepOptions extends ToolResolveOptions {
  /** Absolute path to the project directory (e.g. `projects/vice-sunset-chase`). */
  projectDir: string;
  /** Project identifier written to `.framegen/index.json`. */
  projectId: string;
  /** Shot identifier within the project (e.g. `bridge_chase_sheet`). */
  shotId: string;
  /** Relative or logical source asset path (e.g. `assets/bridge-chase-3x3.jpg`). */
  sourcePath: string;
  /** Native keyframe playback rate (e.g. 5 FPS for benchmark). */
  sourceFps: number;
  /** Ordered absolute paths to pre-cleaned keyframes (`0001.png`..`000K.png`). */
  keyframePaths: string[];
  /** Optional relative keyframes directory label. */
  keyframesDir?: string;
  /** RIFE model names to sweep (e.g. `['rife-v4.6', 'rife-v4.26']`). */
  models: string[];
  /** In-between counts M to sweep (e.g. `[0, 1, 2, 3, 5]`). */
  inbetweensList: number[];
  /** Pluggable backend id (defaults to `'rife-ncnn-vulkan'`). */
  backendId?: FrameGenBackendId;
  /** Explicit backend instance override (useful for custom backends or unit tests). */
  backend?: FrameGenBackend;
  /** Vulkan GPU device index (default: 0). */
  gpuId?: number;
  /** Optional RIFE flags. */
  uhd?: boolean;
  ttaSpatial?: boolean;
  ttaTemporal?: boolean;
  /** Optional single upscale configuration applied across the sweep. */
  upscale?: UpscaleConfig;
  /** Optional matrix of upscale configurations (e.g. `[undefined, { enabled: true, scale: 2, stage: 'pre' }]`). */
  upscaleVariants?: Array<UpscaleConfig | undefined>;
  /** Explicit defaultVariantId override for the shot manifest. */
  defaultVariantId?: string;
  /** Whether to write the Markdown benchmark report file (default: true). */
  writeReport?: boolean;
  /** Custom output path for the Markdown benchmark report (defaults to `<projectDir>/.framegen/benchmark.md`). */
  reportPath?: string;
  /** Optional progress callback receiving [0, 1] and status message. */
  onProgress?: (progress: number, message: string) => void;
  /** Optional cancellation signal. */
  signal?: AbortSignal;
  /** Optional injected process runner / clock / GPU override forwarded to default RIFE backend. */
  execRunner?: ExecRunner;
  now?: () => number;
  gpuName?: string;
  preferredEngine?: 'nihui' | 'tntwise';
}

export interface FrameGenSweepResult {
  index: ProjectFrameGenIndex;
  shotManifest: FrameGenShotManifest;
  variants: FrameGenVariantEntry[];
  indexPath: string;
  reportPath?: string;
  reportMarkdown: string;
}

/**
 * Execute a multi-model x multi-M (x optional pre/post upscale) frame-generation sweep over
 * pre-cleaned keyframes, writing/merging `<projectDir>/.framegen/index.json` and a Markdown report.
 */
export async function runFrameGenSweep(
  options: FrameGenSweepOptions,
): Promise<FrameGenSweepResult> {
  if (!Array.isArray(options.keyframePaths) || options.keyframePaths.length === 0) {
    throw new Error('runFrameGenSweep requires at least one pre-cleaned keyframe path');
  }
  if (!Array.isArray(options.models) || options.models.length === 0) {
    throw new Error('runFrameGenSweep requires at least one model in `models`');
  }
  if (!Array.isArray(options.inbetweensList) || options.inbetweensList.length === 0) {
    throw new Error('runFrameGenSweep requires at least one M value in `inbetweensList`');
  }
  if (!Number.isFinite(options.sourceFps) || options.sourceFps <= 0) {
    throw new RangeError(`sourceFps must be a positive finite number, received ${String(options.sourceFps)}`);
  }

  for (const m of options.inbetweensList) {
    if (!Number.isInteger(m) || m < 0) {
      throw new RangeError(`inbetweensList must contain non-negative integers, received ${String(m)}`);
    }
  }

  const backendId = options.backend?.id ?? options.backendId ?? 'rife-ncnn-vulkan';
  let backend: FrameGenBackend;
  if (options.backend) {
    backend = options.backend;
  } else if (
    backendId === 'rife-ncnn-vulkan' &&
    (options.toolsDir !== undefined ||
      options.env !== undefined ||
      options.platform !== undefined ||
      options.execRunner !== undefined ||
      options.now !== undefined ||
      options.gpuName !== undefined ||
      options.preferredEngine !== undefined)
  ) {
    backend = new RifeNcnnBackend({
      toolsDir: options.toolsDir,
      env: options.env,
      platform: options.platform,
      execRunner: options.execRunner,
      now: options.now,
      gpuName: options.gpuName,
      preferredEngine: options.preferredEngine,
    });
  } else {
    backend = requireFrameGenBackend(backendId);
  }

  const upscaleMatrix: Array<UpscaleConfig | undefined> =
    options.upscaleVariants && options.upscaleVariants.length > 0
      ? options.upscaleVariants
      : [options.upscale];

  const normalizedUpscaleMatrix = upscaleMatrix.map((u) => normalizeUpscaleConfig(u));

  const resolvedProjectDir = path.resolve(options.projectDir);
  const resolvedKeyframePaths = options.keyframePaths.map((p) => path.resolve(p));

  const framegenRoot = path.join(resolvedProjectDir, '.framegen');
  const shotRoot = path.join(framegenRoot, options.shotId);
  await mkdir(shotRoot, { recursive: true });

  const keyframesDirLabel =
    options.keyframesDir ??
    toProjectRelativePath(resolvedProjectDir, path.dirname(resolvedKeyframePaths[0]));

  interface SweepTask {
    model: string;
    inbetweens: number;
    upscale?: UpscaleConfig;
    variantId: string;
  }

  const tasks: SweepTask[] = [];
  const seenVariantIds = new Set<string>();

  for (const model of options.models) {
    const trimmedModel = model.trim();
    if (!trimmedModel) {
      throw new Error('Sweep model names must be non-empty strings');
    }
    for (const inbetweens of options.inbetweensList) {
      for (const upscale of normalizedUpscaleMatrix) {
        const variantId = buildVariantId(trimmedModel, inbetweens, upscale);
        if (seenVariantIds.has(variantId)) {
          continue;
        }
        seenVariantIds.add(variantId);
        tasks.push({ model: trimmedModel, inbetweens, upscale, variantId });
      }
    }
  }

  const variants: FrameGenVariantEntry[] = [];
  let resolvedGpuName: string | undefined = options.gpuName;

  for (let i = 0; i < tasks.length; i++) {
    if (options.signal?.aborted) {
      throw new Error('Frame-generation sweep aborted by signal');
    }

    const task = tasks[i];
    const variantDir = path.join(shotRoot, task.variantId);
    const framesDirLabel = toProjectRelativePath(resolvedProjectDir, variantDir);

    const config: FrameGenConfig = {
      enabled: task.inbetweens > 0 || Boolean(task.upscale?.enabled),
      backend: backend.id,
      model: task.model,
      inbetweens: task.inbetweens,
      gpuId: options.gpuId ?? 0,
      ...(options.uhd !== undefined ? { uhd: options.uhd } : {}),
      ...(options.ttaSpatial !== undefined ? { ttaSpatial: options.ttaSpatial } : {}),
      ...(options.ttaTemporal !== undefined ? { ttaTemporal: options.ttaTemporal } : {}),
      ...(task.upscale ? { upscale: task.upscale } : {}),
    };

    const runOptions: RifeNcnnRunOptions = {
      keyframePaths: resolvedKeyframePaths,
      outputDir: variantDir,
      config,
      sourceFps: options.sourceFps,
      variantId: task.variantId,
      framesDirLabel,
      shotId: options.shotId,
      sourcePath: options.sourcePath,
      keyframesDir: keyframesDirLabel,
      signal: options.signal,
      onProgress: options.onProgress
        ? (innerProgress, message) => {
            const overall = (i + innerProgress) / tasks.length;
            options.onProgress?.(overall, `[${i + 1}/${tasks.length} ${task.variantId}] ${message}`);
          }
        : undefined,
    };

    const variant = await backend.run(runOptions);
    variants.push(variant);

    if (
      variant.telemetry.gpuName &&
      !isPlaceholderGpuName(variant.telemetry.gpuName)
    ) {
      resolvedGpuName = variant.telemetry.gpuName;
    } else if (!resolvedGpuName && variant.telemetry.gpuName) {
      resolvedGpuName = variant.telemetry.gpuName;
    }
  }

  const defaultVariantId =
    options.defaultVariantId ??
    variants.find((v) => v.inbetweens > 0)?.variantId ??
    variants[0]?.variantId;

  const shotManifest: FrameGenShotManifest = {
    version: 1,
    shotId: options.shotId,
    sourcePath: toPosixPath(options.sourcePath),
    sourceFps: options.sourceFps,
    keyframeCount: options.keyframePaths.length,
    keyframesDir: toPosixPath(keyframesDirLabel),
    defaultVariantId,
    variants,
  };

  const indexPath = path.join(framegenRoot, 'index.json');
  const existingIndex = await readProjectFrameGenIndex(indexPath);
  const mergedIndex = mergeProjectFrameGenIndex(existingIndex, {
    projectId: options.projectId,
    shotManifest,
    gpuName: resolvedGpuName,
  });

  await writeFile(indexPath, `${JSON.stringify(mergedIndex, null, 2)}\n`, 'utf8');

  const reportMarkdown = formatBenchmarkMarkdown(mergedIndex);
  let reportPath: string | undefined;
  if (options.writeReport !== false) {
    reportPath = options.reportPath ?? path.join(framegenRoot, 'benchmark.md');
    await mkdir(path.dirname(reportPath), { recursive: true });
    await writeFile(reportPath, reportMarkdown, 'utf8');
  }

  return {
    index: mergedIndex,
    shotManifest: mergedIndex.shots[options.shotId],
    variants,
    indexPath,
    reportPath,
    reportMarkdown,
  };
}
