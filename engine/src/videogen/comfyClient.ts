import { spawn } from 'node:child_process';
import { createHash, randomInt, randomUUID } from 'node:crypto';
import { existsSync } from 'node:fs';
import { mkdir, readdir, readFile, rm, writeFile } from 'node:fs/promises';
import path from 'node:path';
import sharp from 'sharp';
import { WAN_DEFAULT_FPS } from '../core/schema.js';
import type {
  ColorStats,
  KeyframeFileEntry,
  KeyframesManifest,
  VideoGenBackend,
  VideoGenBackendId,
  VideoGenRunOptions,
  VideoGenRunResult,
  VideoGenTelemetry,
} from '../core/types.js';
import {
  buildRuntimeEnv,
  inspectInstalledWan22Models,
  probeRocmRuntime,
  resolveVideoGenRuntimePaths,
  type ExecRunner,
} from './runtimeManager.js';
import { deflickerFrameDirectory, type DeflickerOptions } from './deflicker.js';
import {
  buildWan22I2vWorkflow,
  buildWan22S2vWorkflow,
  buildWan22T2vWorkflow,
  buildWan22Ti2v5bWorkflow,
  isWan22Ti2v5bModel,
  type ComfyWorkflowGraph,
} from './workflows.js';

/* -------------------------------------------------------------------------- */
/* Constants & Public Types                                                   */
/* -------------------------------------------------------------------------- */

export const DEFAULT_COMFYUI_URL = 'http://127.0.0.1:8188';
export const DEFAULT_WAN22_MODEL_LABEL = 'wan2.2-14b-fp8';

export interface ComfyDeviceStats {
  name: string;
  type?: string;
  index?: number;
  vram_total?: number;
  vram_free?: number;
  torch_vram_total?: number;
  torch_vram_free?: number;
}

export interface ComfySystemStats {
  system?: Record<string, unknown>;
  devices?: ComfyDeviceStats[];
}

export interface ComfyServerSpawnParams {
  pythonPath: string;
  args: readonly string[];
  cwd: string;
  env: NodeJS.ProcessEnv;
}

export interface SpawnedComfyServerProcess {
  stop: () => Promise<void>;
  /** Optional promise resolving with exit info if the spawned process exits prematurely. */
  exited?: Promise<{ code: number | null; stderr: string }>;
}

export type ComfyServerSpawner = (
  params: ComfyServerSpawnParams,
) => Promise<SpawnedComfyServerProcess> | SpawnedComfyServerProcess;

export interface EnsureComfyServerOptions {
  baseUrl?: string;
  repoRoot?: string;
  runtimeDir?: string;
  /** Pass `--lowvram` to ComfyUI for 6-11 GB VRAM GPUs. */
  lowVram?: boolean;
  readyTimeoutMs?: number;
  pollIntervalMs?: number;
  signal?: AbortSignal;
  fetchFn?: typeof fetch;
  spawnServer?: ComfyServerSpawner;
  onProgress?: (info: { phase: string; percent: number; message: string }) => void;
}

export interface ComfyServerHandle {
  baseUrl: string;
  spawned: boolean;
  stats: ComfySystemStats;
  stop: () => Promise<void>;
}

export interface ComfyUploadImageResult {
  name: string;
  subfolder: string;
  type: string;
  /** Annotated image reference string ready for ComfyUI `LoadImage.inputs.image`. */
  comfyImageRef: string;
}

export interface ComfySubmitPromptResult {
  promptId: string;
  number?: number;
  nodeErrors: Record<string, unknown>;
}

export interface ComfyOutputImageRef {
  filename: string;
  subfolder: string;
  type: string;
}

export interface ComfyHistoryStatus {
  status_str?: string;
  completed?: boolean;
  messages?: unknown[];
}

export interface ComfyHistoryEntry {
  prompt?: unknown;
  outputs?: Record<string, { images?: ComfyOutputImageRef[] }>;
  status?: ComfyHistoryStatus;
}

export interface WaitForComfyPromptOptions {
  saveNodeId?: string;
  timeoutMs?: number;
  pollIntervalMs?: number;
  signal?: AbortSignal;
  fetchFn?: typeof fetch;
  onProgress?: (info: { phase: string; percent: number; message: string }) => void;
}

export interface WaitForComfyPromptResult {
  promptId: string;
  entry: ComfyHistoryEntry;
  images: ComfyOutputImageRef[];
}

export interface ComfyUiWan22BackendOptions {
  repoRoot?: string;
  runtimeDir?: string;
  comfyUrl?: string;
  /** Enable low-VRAM mode (`--lowvram`, CPU UMT5-XXL, tighter tiled VAE) for 6-11 GB GPUs. */
  lowVram?: boolean;
  fetchFn?: typeof fetch;
  spawnServer?: ComfyServerSpawner;
  execRunner?: ExecRunner;
  pollIntervalMs?: number;
  readyTimeoutMs?: number;
  promptTimeoutMs?: number;
  /** Automatically stop a ComfyUI process if this run spawned it (default: true). */
  autoStopSpawnedServer?: boolean;
  /**
   * Run post-generation temporal exposure/contrast deflicker over generated PNG frames
   * (eliminates 4-step LightX2V `t=0` startup pops and any residual exposure pumping while
   * preserving lossless 24-bit RGB PNG `colorType === 2` and refreshing `keyframes.json`).
   * Defaults to `true` for clips with >= 6 frames.
   */
  deflicker?: boolean | DeflickerOptions;
}

/**
 * Thrown when ComfyUI reports a workflow validation or runtime execution error.
 */
export class ComfyExecutionError extends Error {
  readonly promptId?: string;
  readonly nodeId?: string;
  readonly nodeType?: string;
  readonly details?: unknown;

  constructor(
    message: string,
    meta?: { promptId?: string; nodeId?: string; nodeType?: string; details?: unknown },
  ) {
    super(message);
    this.name = 'ComfyExecutionError';
    this.promptId = meta?.promptId;
    this.nodeId = meta?.nodeId;
    this.nodeType = meta?.nodeType;
    this.details = meta?.details;
  }
}

/* -------------------------------------------------------------------------- */
/* Internal Helpers                                                           */
/* -------------------------------------------------------------------------- */

export function normalizeComfyBaseUrl(url: string): string {
  const trimmed = url.trim();
  if (trimmed.length === 0) {
    return DEFAULT_COMFYUI_URL;
  }
  return trimmed.replace(/\/+$/, '');
}

function throwIfAborted(signal?: AbortSignal, context = 'ComfyUI operation'): void {
  if (signal?.aborted) {
    throw new Error(`${context} aborted`);
  }
}

async function delayWithSignal(ms: number, signal?: AbortSignal): Promise<void> {
  if (ms <= 0) {
    throwIfAborted(signal);
    return;
  }
  await new Promise<void>((resolve, reject) => {
    if (signal?.aborted) {
      reject(new Error('ComfyUI operation aborted'));
      return;
    }
    const onAbort = () => {
      clearTimeout(timer);
      reject(new Error('ComfyUI operation aborted'));
    };
    const timer = setTimeout(() => {
      signal?.removeEventListener('abort', onAbort);
      resolve();
    }, ms);
    signal?.addEventListener('abort', onAbort, { once: true });
  });
}

function inferMimeType(filePath: string): string {
  const ext = path.extname(filePath).toLowerCase();
  if (ext === '.png') return 'image/png';
  if (ext === '.jpg' || ext === '.jpeg') return 'image/jpeg';
  if (ext === '.webp') return 'image/webp';
  if (ext === '.bmp') return 'image/bmp';
  if (ext === '.wav') return 'audio/wav';
  if (ext === '.mp3') return 'audio/mpeg';
  if (ext === '.flac') return 'audio/flac';
  if (ext === '.ogg') return 'audio/ogg';
  if (ext === '.m4a') return 'audio/mp4';
  return 'application/octet-stream';
}

function extractPrimaryGpuTelemetry(stats?: ComfySystemStats): {
  gpuName: string;
  vramTotalMb?: number;
  vramUsedMb?: number;
} {
  const device = stats?.devices?.[0];
  if (!device) {
    return { gpuName: 'Unknown GPU' };
  }
  const gpuName =
    typeof device.name === 'string' && device.name.trim().length > 0
      ? device.name.trim()
      : 'Unknown GPU';
  const vramTotalMb =
    typeof device.vram_total === 'number' && Number.isFinite(device.vram_total) && device.vram_total > 0
      ? Math.round(device.vram_total / (1024 * 1024))
      : undefined;

  let vramUsedMb: number | undefined;
  if (
    typeof device.vram_total === 'number' &&
    typeof device.vram_free === 'number' &&
    Number.isFinite(device.vram_total) &&
    Number.isFinite(device.vram_free) &&
    device.vram_total > 0
  ) {
    vramUsedMb = Math.max(0, Math.round((device.vram_total - device.vram_free) / (1024 * 1024)));
  } else if (
    typeof device.torch_vram_total === 'number' &&
    Number.isFinite(device.torch_vram_total) &&
    device.torch_vram_total > 0
  ) {
    vramUsedMb = Math.round(device.torch_vram_total / (1024 * 1024));
  }

  return { gpuName, vramTotalMb, vramUsedMb };
}

function computeRgbColorStats(rgbData: Buffer, pixelCount: number): ColorStats {
  if (pixelCount <= 0) {
    return { meanR: 0, meanG: 0, meanB: 0, stdR: 0, stdG: 0, stdB: 0 };
  }
  let sumR = 0;
  let sumG = 0;
  let sumB = 0;
  for (let i = 0; i < pixelCount * 3; i += 3) {
    sumR += rgbData[i];
    sumG += rgbData[i + 1];
    sumB += rgbData[i + 2];
  }
  const meanR = sumR / pixelCount;
  const meanG = sumG / pixelCount;
  const meanB = sumB / pixelCount;

  let varR = 0;
  let varG = 0;
  let varB = 0;
  for (let i = 0; i < pixelCount * 3; i += 3) {
    const dr = rgbData[i] - meanR;
    const dg = rgbData[i + 1] - meanG;
    const db = rgbData[i + 2] - meanB;
    varR += dr * dr;
    varG += dg * dg;
    varB += db * db;
  }

  return {
    meanR: Number(meanR.toFixed(3)),
    meanG: Number(meanG.toFixed(3)),
    meanB: Number(meanB.toFixed(3)),
    stdR: Number(Math.sqrt(varR / pixelCount).toFixed(3)),
    stdG: Number(Math.sqrt(varG / pixelCount).toFixed(3)),
    stdB: Number(Math.sqrt(varB / pixelCount).toFixed(3)),
  };
}

function formatFrameFilename(zeroBasedIndex: number, padWidth = 4): string {
  return `${String(zeroBasedIndex + 1).padStart(padWidth, '0')}.png`;
}

function parseExecutionErrorMessage(
  promptId: string,
  status?: ComfyHistoryStatus,
): ComfyExecutionError {
  const messages = Array.isArray(status?.messages) ? status.messages : [];
  for (const item of messages) {
    if (Array.isArray(item) && item.length >= 2 && item[0] === 'execution_error') {
      const payload = item[1] as Record<string, unknown> | undefined;
      const nodeId = typeof payload?.node_id === 'string' ? payload.node_id : undefined;
      const nodeType = typeof payload?.node_type === 'string' ? payload.node_type : undefined;
      const excType = typeof payload?.exception_type === 'string' ? payload.exception_type : '';
      const excMsg =
        typeof payload?.exception_message === 'string'
          ? payload.exception_message.trim()
          : JSON.stringify(payload ?? {});
      const location = nodeType
        ? ` in node ${nodeId ?? '?'} (${nodeType})`
        : nodeId
          ? ` in node ${nodeId}`
          : '';
      const prefix = excType ? `${excType}: ` : '';
      return new ComfyExecutionError(
        `ComfyUI execution failed for prompt ${promptId}${location}: ${prefix}${excMsg}`,
        { promptId, nodeId, nodeType, details: payload },
      );
    }
  }
  return new ComfyExecutionError(
    `ComfyUI execution failed for prompt ${promptId} (status=${status?.status_str ?? 'error'})`,
    { promptId, details: status },
  );
}

function extractOutputImages(
  entry: ComfyHistoryEntry,
  preferredSaveNodeId?: string,
): ComfyOutputImageRef[] {
  const outputs = entry.outputs;
  if (!outputs || typeof outputs !== 'object') {
    return [];
  }

  const normalizeImages = (raw: unknown): ComfyOutputImageRef[] => {
    if (!Array.isArray(raw)) return [];
    const results: ComfyOutputImageRef[] = [];
    for (const item of raw) {
      if (item && typeof item === 'object' && typeof (item as { filename?: unknown }).filename === 'string') {
        const rec = item as { filename: string; subfolder?: unknown; type?: unknown };
        results.push({
          filename: rec.filename,
          subfolder: typeof rec.subfolder === 'string' ? rec.subfolder : '',
          type: typeof rec.type === 'string' && rec.type.length > 0 ? rec.type : 'output',
        });
      }
    }
    return results;
  };

  if (preferredSaveNodeId && outputs[preferredSaveNodeId]?.images) {
    const preferred = normalizeImages(outputs[preferredSaveNodeId].images);
    if (preferred.length > 0) {
      return preferred;
    }
  }

  const collected: ComfyOutputImageRef[] = [];
  for (const nodeId of Object.keys(outputs)) {
    const nodeOut = outputs[nodeId];
    if (nodeOut && Array.isArray(nodeOut.images)) {
      collected.push(...normalizeImages(nodeOut.images));
    }
  }
  return collected;
}

function defaultSpawnComfyServer(params: ComfyServerSpawnParams): SpawnedComfyServerProcess {
  const child = spawn(params.pythonPath, [...params.args], {
    cwd: params.cwd,
    env: params.env,
    windowsHide: true,
    stdio: ['ignore', 'pipe', 'pipe'],
  });

  const stderrChunks: Buffer[] = [];
  child.stderr?.on('data', (chunk: Buffer) => {
    if (stderrChunks.length < 64) {
      stderrChunks.push(chunk);
    }
  });

  const exited = new Promise<{ code: number | null; stderr: string }>((resolve) => {
    child.once('close', (code) => {
      resolve({ code, stderr: Buffer.concat(stderrChunks).toString('utf8') });
    });
    child.once('error', (err) => {
      resolve({ code: -1, stderr: err.message });
    });
  });

  const stop = async (): Promise<void> => {
    if (child.exitCode !== null || child.killed) {
      return;
    }
    child.kill();
    await Promise.race([
      exited,
      new Promise<void>((resolve) => setTimeout(resolve, 3_000)),
    ]);
  };

  return { stop, exited };
}

/* -------------------------------------------------------------------------- */
/* ComfyUI HTTP API Operations                                                */
/* -------------------------------------------------------------------------- */

/**
 * Perform a single `GET /system_stats` probe against a ComfyUI server.
 * Returns parsed `ComfySystemStats` when healthy, or `undefined` if unreachable.
 */
export async function probeComfySystemStats(
  baseUrl: string,
  options?: { fetchFn?: typeof fetch; signal?: AbortSignal; timeoutMs?: number },
): Promise<ComfySystemStats | undefined> {
  const fetchFn = options?.fetchFn ?? fetch;
  const normalized = normalizeComfyBaseUrl(baseUrl);

  const controller = new AbortController();
  const timeoutMs = options?.timeoutMs ?? 2_500;
  const timer = setTimeout(() => controller.abort(), timeoutMs);
  const onParentAbort = () => controller.abort();
  options?.signal?.addEventListener('abort', onParentAbort, { once: true });

  try {
    const response = await fetchFn(`${normalized}/system_stats`, {
      method: 'GET',
      signal: controller.signal,
    });
    if (!response.ok) {
      return undefined;
    }
    const json = (await response.json()) as ComfySystemStats;
    if (!json || typeof json !== 'object') {
      return undefined;
    }
    return json;
  } catch {
    return undefined;
  } finally {
    clearTimeout(timer);
    options?.signal?.removeEventListener('abort', onParentAbort);
  }
}

/**
 * Wait until ComfyUI responds cleanly to `GET /system_stats`.
 */
export async function waitForComfyReady(
  baseUrl: string,
  timeoutMs = 120_000,
  signal?: AbortSignal,
  options?: {
    fetchFn?: typeof fetch;
    pollIntervalMs?: number;
    getEarlyExitError?: () => Error | undefined;
  },
): Promise<ComfySystemStats> {
  const normalized = normalizeComfyBaseUrl(baseUrl);
  const pollIntervalMs = Math.max(5, options?.pollIntervalMs ?? 500);
  const deadline = Date.now() + Math.max(1, timeoutMs);

  while (true) {
    throwIfAborted(signal, 'waitForComfyReady');
    const earlyErr = options?.getEarlyExitError?.();
    if (earlyErr) {
      throw earlyErr;
    }

    const stats = await probeComfySystemStats(normalized, {
      fetchFn: options?.fetchFn,
      signal,
      timeoutMs: Math.min(2_500, Math.max(250, deadline - Date.now())),
    });
    if (stats) {
      return stats;
    }

    if (Date.now() >= deadline) {
      throw new Error(
        `Timed out waiting for ComfyUI server at ${normalized}/system_stats after ${timeoutMs}ms`,
      );
    }

    await delayWithSignal(Math.min(pollIntervalMs, Math.max(5, deadline - Date.now())), signal);
  }
}

/**
 * Ensure a ComfyUI server is listening at `baseUrl`:
 * - If `GET /system_stats` already succeeds, reuses that server (`spawned: false`).
 * - Otherwise spawns headless ComfyUI (`<venvPython> main.py --listen <host> --port <port> --cache-none --disable-auto-launch`)
 *   with `buildRuntimeEnv(runtimeDir)` (all caches on `<runtimeDir>/cache`, `GPU_RESOURCE_CACHE_SIZE='0'`)
 *   and returns a handle whose `stop()` terminates only the process we spawned.
 */
export async function ensureComfyServerRunning(
  options: EnsureComfyServerOptions = {},
): Promise<ComfyServerHandle> {
  const baseUrl = normalizeComfyBaseUrl(
    options.baseUrl ?? process.env.COMFYUI_URL ?? DEFAULT_COMFYUI_URL,
  );
  throwIfAborted(options.signal, 'ensureComfyServerRunning');

  const existing = await probeComfySystemStats(baseUrl, {
    fetchFn: options.fetchFn,
    signal: options.signal,
    timeoutMs: 2_000,
  });
  if (existing) {
    return {
      baseUrl,
      spawned: false,
      stats: existing,
      stop: async () => {},
    };
  }

  const parsedUrl = new URL(baseUrl);
  const host = parsedUrl.hostname || '127.0.0.1';
  const port = parsedUrl.port
    ? Number(parsedUrl.port)
    : parsedUrl.protocol === 'https:'
      ? 443
      : 8188;

  const repoRoot = options.repoRoot ?? process.cwd();
  const paths = resolveVideoGenRuntimePaths(repoRoot, options.runtimeDir);
  const mainPyPath = path.join(paths.comfyDir, 'main.py');

  if (!options.spawnServer) {
    if (!existsSync(paths.venvPython)) {
      throw new Error(
        `ComfyUI server is not running at ${baseUrl} and runtime Python was not found at "${paths.venvPython}". Run "pnpm studio videogen setup" first.`,
      );
    }
    if (!existsSync(mainPyPath)) {
      throw new Error(
        `ComfyUI server is not running at ${baseUrl} and ComfyUI main.py was not found at "${mainPyPath}". Run "pnpm studio videogen setup" first.`,
      );
    }
  }

  const env = buildRuntimeEnv(paths.runtimeDir);
  const lowVram = options.lowVram === true || process.env.FRAMEGEN_LOW_VRAM === '1';
  const args = [
    mainPyPath,
    '--listen',
    host,
    '--port',
    String(port),
    '--cache-none',
    '--disable-auto-launch',
    ...(lowVram ? ['--lowvram'] : []),
  ];

  options.onProgress?.({
    phase: 'boot',
    percent: 5,
    message: `Starting headless ComfyUI on ${host}:${port} (--cache-none${lowVram ? ' --lowvram' : ''})...`,
  });

  const spawner = options.spawnServer ?? defaultSpawnComfyServer;
  const proc = await spawner({
    pythonPath: paths.venvPython,
    args,
    cwd: paths.comfyDir,
    env,
  });

  let earlyExitError: Error | undefined;
  proc.exited?.then(({ code, stderr }) => {
    const tail = stderr.trim().slice(-500);
    earlyExitError = new Error(
      `Spawned ComfyUI server exited prematurely (code=${String(code)})${tail ? `: ${tail}` : ''}`,
    );
  });

  try {
    const stats = await waitForComfyReady(
      baseUrl,
      options.readyTimeoutMs ?? 120_000,
      options.signal,
      {
        fetchFn: options.fetchFn,
        pollIntervalMs: options.pollIntervalMs ?? 500,
        getEarlyExitError: () => earlyExitError,
      },
    );
    return {
      baseUrl,
      spawned: true,
      stats,
      stop: proc.stop,
    };
  } catch (err) {
    await proc.stop().catch(() => {});
    throw err;
  }
}

/**
 * Upload a local starting hero still image to ComfyUI (`POST /upload/image`) for I2V workflows.
 */
export async function uploadComfyImage(
  baseUrl: string,
  imagePath: string,
  options?: {
    fetchFn?: typeof fetch;
    signal?: AbortSignal;
    subfolder?: string;
    overwrite?: boolean;
  },
): Promise<ComfyUploadImageResult> {
  throwIfAborted(options?.signal, 'uploadComfyImage');
  const normalized = normalizeComfyBaseUrl(baseUrl);
  const fetchFn = options?.fetchFn ?? fetch;

  const bytes = await readFile(imagePath);
  const filename = path.basename(imagePath);
  const form = new FormData();
  form.append('image', new Blob([bytes], { type: inferMimeType(imagePath) }), filename);
  form.append('type', 'input');
  form.append('overwrite', options?.overwrite === false ? 'false' : 'true');
  if (options?.subfolder) {
    form.append('subfolder', options.subfolder);
  }

  const response = await fetchFn(`${normalized}/upload/image`, {
    method: 'POST',
    body: form,
    signal: options?.signal,
  });

  if (!response.ok) {
    const bodyText = await response.text().catch(() => '');
    throw new Error(
      `ComfyUI /upload/image failed (HTTP ${response.status}) for "${imagePath}": ${bodyText || response.statusText}`,
    );
  }

  const payload = (await response.json()) as {
    name?: unknown;
    subfolder?: unknown;
    type?: unknown;
  };
  if (typeof payload.name !== 'string' || payload.name.trim().length === 0) {
    throw new Error(`ComfyUI /upload/image returned invalid payload: ${JSON.stringify(payload)}`);
  }

  const name = payload.name;
  const subfolder = typeof payload.subfolder === 'string' ? payload.subfolder : '';
  const type = typeof payload.type === 'string' ? payload.type : 'input';
  const comfyImageRef = subfolder ? `${subfolder}/${name}` : name;

  return { name, subfolder, type, comfyImageRef };
}

export interface UploadAudioToComfyOptions {
  fetchFn?: typeof fetch;
  signal?: AbortSignal;
  subfolder?: string;
  overwrite?: boolean;
}

/**
 * Upload a local audio file (`.wav`, `.mp3`, `.flac`, etc.) to ComfyUI (`POST /upload/image`)
 * with `type=input` and `overwrite=true`, returning the uploaded filename ready for `LoadAudio`.
 */
export async function uploadAudioToComfy(
  baseUrl: string,
  audioPath: string,
  options?: UploadAudioToComfyOptions,
): Promise<string> {
  throwIfAborted(options?.signal, 'uploadAudioToComfy');
  const normalized = normalizeComfyBaseUrl(baseUrl);
  const fetchFn = options?.fetchFn ?? fetch;

  const bytes = await readFile(audioPath);
  const filename = path.basename(audioPath);
  const form = new FormData();
  form.append('image', new Blob([bytes], { type: inferMimeType(audioPath) }), filename);
  form.append('type', 'input');
  form.append('overwrite', options?.overwrite === false ? 'false' : 'true');
  if (options?.subfolder) {
    form.append('subfolder', options.subfolder);
  }

  const response = await fetchFn(`${normalized}/upload/image`, {
    method: 'POST',
    body: form,
    signal: options?.signal,
  });

  if (!response.ok) {
    const bodyText = await response.text().catch(() => '');
    throw new Error(
      `ComfyUI /upload/image (audio) failed (HTTP ${response.status}) for "${audioPath}": ${bodyText || response.statusText}`,
    );
  }

  const payload = (await response.json()) as {
    name?: unknown;
    subfolder?: unknown;
    type?: unknown;
  };
  if (typeof payload.name !== 'string' || payload.name.trim().length === 0) {
    throw new Error(
      `ComfyUI /upload/image (audio) returned invalid payload: ${JSON.stringify(payload)}`,
    );
  }

  const name = payload.name;
  const subfolder = typeof payload.subfolder === 'string' ? payload.subfolder : '';
  return subfolder ? `${subfolder}/${name}` : name;
}

/**
 * Submit a ComfyUI API prompt workflow (`POST /prompt`) and return its `prompt_id`.
 */
export async function submitComfyWorkflow(
  baseUrl: string,
  workflow: ComfyWorkflowGraph,
  clientId?: string,
  options?: { fetchFn?: typeof fetch; signal?: AbortSignal },
): Promise<ComfySubmitPromptResult> {
  throwIfAborted(options?.signal, 'submitComfyWorkflow');
  const normalized = normalizeComfyBaseUrl(baseUrl);
  const fetchFn = options?.fetchFn ?? fetch;

  const response = await fetchFn(`${normalized}/prompt`, {
    method: 'POST',
    headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify({
      prompt: workflow,
      client_id: clientId ?? randomUUID(),
    }),
    signal: options?.signal,
  });

  const rawText = await response.text();
  let parsed: Record<string, unknown> = {};
  if (rawText.trim().length > 0) {
    try {
      parsed = JSON.parse(rawText) as Record<string, unknown>;
    } catch {
      if (!response.ok) {
        throw new ComfyExecutionError(
          `ComfyUI /prompt rejected workflow (HTTP ${response.status}): ${rawText}`,
        );
      }
      throw new ComfyExecutionError(`ComfyUI /prompt returned non-JSON response: ${rawText}`);
    }
  }

  const nodeErrors =
    parsed.node_errors && typeof parsed.node_errors === 'object' && !Array.isArray(parsed.node_errors)
      ? (parsed.node_errors as Record<string, unknown>)
      : {};
  const hasNodeErrors = Object.keys(nodeErrors).length > 0;

  if (!response.ok || parsed.error || hasNodeErrors) {
    const errObj = parsed.error as { message?: string; details?: string } | string | undefined;
    const errMsg =
      typeof errObj === 'string'
        ? errObj
        : errObj && typeof errObj === 'object'
          ? [errObj.message, errObj.details].filter(Boolean).join(' — ')
          : response.statusText;
    const nodeSummary = hasNodeErrors ? ` | node_errors=${JSON.stringify(nodeErrors)}` : '';
    throw new ComfyExecutionError(
      `ComfyUI /prompt failed (HTTP ${response.status}): ${errMsg || 'validation error'}${nodeSummary}`,
      { details: parsed },
    );
  }

  if (typeof parsed.prompt_id !== 'string' || parsed.prompt_id.trim().length === 0) {
    throw new ComfyExecutionError(
      `ComfyUI /prompt response missing prompt_id: ${JSON.stringify(parsed)}`,
      { details: parsed },
    );
  }

  return {
    promptId: parsed.prompt_id,
    number: typeof parsed.number === 'number' ? parsed.number : undefined,
    nodeErrors,
  };
}

/**
 * Poll ComfyUI `GET /history/{prompt_id}` and `GET /queue` until execution completes or fails.
 */
export async function waitForComfyPrompt(
  baseUrl: string,
  promptId: string,
  options: WaitForComfyPromptOptions = {},
): Promise<WaitForComfyPromptResult> {
  const normalized = normalizeComfyBaseUrl(baseUrl);
  const fetchFn = options.fetchFn ?? fetch;
  const pollIntervalMs = Math.max(5, options.pollIntervalMs ?? 1_000);
  const timeoutMs = options.timeoutMs ?? 30 * 60 * 1_000;
  const deadline = Date.now() + Math.max(1, timeoutMs);

  let lastQueueState = '';

  while (true) {
    throwIfAborted(options.signal, `waitForComfyPrompt(${promptId})`);

    const historyRes = await fetchFn(
      `${normalized}/history/${encodeURIComponent(promptId)}`,
      {
        method: 'GET',
        signal: options.signal,
      },
    );
    if (!historyRes.ok) {
      const body = await historyRes.text().catch(() => '');
      throw new ComfyExecutionError(
        `ComfyUI /history/${promptId} failed (HTTP ${historyRes.status}): ${body || historyRes.statusText}`,
        { promptId },
      );
    }

    const historyMap = (await historyRes.json()) as Record<string, ComfyHistoryEntry | undefined>;
    const entry = historyMap[promptId];

    if (entry) {
      if (entry.status?.status_str === 'error') {
        throw parseExecutionErrorMessage(promptId, entry.status);
      }

      const images = extractOutputImages(entry, options.saveNodeId);
      const isComplete =
        entry.status?.completed === true ||
        entry.status?.status_str === 'success' ||
        (entry.status === undefined && images.length > 0);

      if (isComplete) {
        if (images.length === 0) {
          throw new ComfyExecutionError(
            `ComfyUI prompt ${promptId} completed but emitted 0 output images`,
            { promptId, details: entry },
          );
        }
        options.onProgress?.({
          phase: 'generating',
          percent: 80,
          message: `ComfyUI generation completed (${images.length} frames emitted).`,
        });
        return { promptId, entry, images };
      }
    }

    // Best-effort queue inspection for progress reporting
    try {
      const queueRes = await fetchFn(`${normalized}/queue`, {
        method: 'GET',
        signal: options.signal,
      });
      if (queueRes.ok) {
        const queueData = (await queueRes.json()) as {
          queue_running?: unknown[][];
          queue_pending?: unknown[][];
        };
        const isRunning = Array.isArray(queueData.queue_running)
          ? queueData.queue_running.some((item) => Array.isArray(item) && item[1] === promptId)
          : false;
        const pendingIdx = Array.isArray(queueData.queue_pending)
          ? queueData.queue_pending.findIndex((item) => Array.isArray(item) && item[1] === promptId)
          : -1;

        if (isRunning && lastQueueState !== 'running') {
          lastQueueState = 'running';
          options.onProgress?.({
            phase: 'generating',
            percent: 35,
            message: `ComfyUI executing prompt ${promptId} on GPU...`,
          });
        } else if (pendingIdx >= 0 && lastQueueState !== `pending:${pendingIdx}`) {
          lastQueueState = `pending:${pendingIdx}`;
          options.onProgress?.({
            phase: 'queued',
            percent: 15,
            message: `Prompt ${promptId} queued at position ${pendingIdx + 1}...`,
          });
        }
      }
    } catch {
      // Queue endpoint is informational; never fail polling on transient /queue errors.
    }

    if (Date.now() >= deadline) {
      throw new ComfyExecutionError(
        `Timed out waiting for ComfyUI prompt ${promptId} after ${timeoutMs}ms`,
        { promptId },
      );
    }

    await delayWithSignal(Math.min(pollIntervalMs, Math.max(5, deadline - Date.now())), options.signal);
  }
}

/**
 * Download a single emitted image from ComfyUI `GET /view`.
 */
export async function downloadComfyOutputImage(
  baseUrl: string,
  ref: ComfyOutputImageRef,
  options?: { fetchFn?: typeof fetch; signal?: AbortSignal },
): Promise<Buffer> {
  throwIfAborted(options?.signal, `downloadComfyOutputImage(${ref.filename})`);
  const normalized = normalizeComfyBaseUrl(baseUrl);
  const fetchFn = options?.fetchFn ?? fetch;

  const query = new URLSearchParams({
    filename: ref.filename,
    subfolder: ref.subfolder ?? '',
    type: ref.type || 'output',
  });
  const response = await fetchFn(`${normalized}/view?${query.toString()}`, {
    method: 'GET',
    signal: options?.signal,
  });

  if (!response.ok) {
    const body = await response.text().catch(() => '');
    throw new Error(
      `ComfyUI /view failed (HTTP ${response.status}) for "${ref.filename}": ${body || response.statusText}`,
    );
  }

  return Buffer.from(await response.arrayBuffer());
}

/**
 * Normalize an arbitrary image buffer (including 32-bit RGBA PNGs from ComfyUI) into a
 * lossless 24-bit RGB PNG (`colorType = 2`) ready for `rife-ncnn-vulkan`, while computing
 * exact pixel dimensions and RGB `ColorStats`.
 */
export async function normalizeFrameToRgb24Png(
  inputBuffer: Buffer,
): Promise<{ pngBytes: Buffer; width: number; height: number; colorStats: ColorStats }> {
  const rgbPipeline = sharp(inputBuffer).removeAlpha().toColourspace('srgb');
  const [pngBytes, rawResult] = await Promise.all([
    rgbPipeline.clone().png({ compressionLevel: 6, palette: false }).toBuffer(),
    rgbPipeline.clone().raw().toBuffer({ resolveWithObject: true }),
  ]);

  const width = rawResult.info.width;
  const height = rawResult.info.height;
  const colorStats = computeRgbColorStats(rawResult.data, width * height);

  return { pngBytes, width, height, colorStats };
}

/* -------------------------------------------------------------------------- */
/* ComfyUiWan22Backend Implementation                                         */
/* -------------------------------------------------------------------------- */

export class ComfyUiWan22Backend implements VideoGenBackend {
  readonly id: VideoGenBackendId = 'comfyui-wan22';
  readonly label = 'ComfyUI Wan 2.2 14B FP8 (ROCm Local)';

  private readonly options: ComfyUiWan22BackendOptions;
  private sharedServer?: ComfyServerHandle;

  constructor(options: ComfyUiWan22BackendOptions = {}) {
    this.options = options;
  }

  /**
   * Keep a single headless ComfyUI process warm across a sequential multi-shot batch so
   * Wan 2.2 14B weights do not reload between shots (~15–20 s saved per additional shot).
   * Always stops any ComfyUI server it spawned in `finally`.
   */
  async withSharedServer<T>(
    fn: () => Promise<T>,
    sessionOptions: {
      runtimeDir?: string;
      comfyUrl?: string;
      lowVram?: boolean;
      signal?: AbortSignal;
      onProgress?: (info: { phase: string; percent: number; message: string }) => void;
    } = {},
  ): Promise<T> {
    if (this.sharedServer) {
      return await fn();
    }

    const comfyUrl = normalizeComfyBaseUrl(
      sessionOptions.comfyUrl ??
        this.options.comfyUrl ??
        process.env.COMFYUI_URL ??
        DEFAULT_COMFYUI_URL,
    );
    const runtimeDir = sessionOptions.runtimeDir ?? this.options.runtimeDir;
    const lowVram = sessionOptions.lowVram ?? this.options.lowVram;
    const pollIntervalMs = this.options.pollIntervalMs ?? 1_000;
    const autoStopSpawned = this.options.autoStopSpawnedServer !== false;

    const server = await ensureComfyServerRunning({
      baseUrl: comfyUrl,
      repoRoot: this.options.repoRoot ?? process.cwd(),
      runtimeDir,
      lowVram,
      readyTimeoutMs: this.options.readyTimeoutMs,
      pollIntervalMs,
      signal: sessionOptions.signal,
      fetchFn: this.options.fetchFn,
      spawnServer: this.options.spawnServer,
      onProgress: sessionOptions.onProgress,
    });

    this.sharedServer = server;
    try {
      return await fn();
    } finally {
      this.sharedServer = undefined;
      if (server.spawned && autoStopSpawned) {
        await server.stop().catch(() => {});
      }
    }
  }

  async isAvailable(runtimeDir?: string): Promise<boolean> {
    const baseUrl = normalizeComfyBaseUrl(
      this.options.comfyUrl ?? process.env.COMFYUI_URL ?? DEFAULT_COMFYUI_URL,
    );

    const liveStats = await probeComfySystemStats(baseUrl, {
      fetchFn: this.options.fetchFn,
      timeoutMs: 1_500,
    });
    if (liveStats) {
      return true;
    }

    const repoRoot = this.options.repoRoot ?? process.cwd();
    const paths = resolveVideoGenRuntimePaths(
      repoRoot,
      runtimeDir ?? this.options.runtimeDir,
    );
    if (!existsSync(path.join(paths.comfyDir, 'main.py'))) {
      return false;
    }

    const models = inspectInstalledWan22Models(paths.runtimeDir);
    if (models.readyModes.length === 0 && models.baseReadyModes.length === 0 && !models.ti2v5bReady) {
      return false;
    }

    const rocm = await probeRocmRuntime(paths.runtimeDir, this.options.execRunner);
    return rocm.available;
  }

  async generate(runOptions: VideoGenRunOptions): Promise<VideoGenRunResult> {
    const startMs = performance.now();
    throwIfAborted(runOptions.signal, 'ComfyUiWan22Backend.generate');

    const { config, projectDir, shotId } = runOptions;
    const outputDir = path.resolve(runOptions.outputDir);
    const useTi2v5b = config.mode !== 's2v' && isWan22Ti2v5bModel(config.model);
    const lowVram =
      runOptions.lowVram ?? this.options.lowVram ?? process.env.FRAMEGEN_LOW_VRAM === '1';
    const seed =
      config.seed !== undefined && Number.isFinite(config.seed)
        ? Math.floor(Math.abs(config.seed))
        : randomInt(1, 0x7fffffff);

    // Validate workflow configuration early before booting or contacting ComfyUI.
    let resolvedInputImagePath: string | undefined;
    let resolvedEndImagePath: string | undefined;
    let resolvedInputAudioPath: string | undefined;
    if (config.mode === 'i2v' || config.mode === 's2v') {
      const rawImage = config.inputImage?.trim();
      if (!rawImage) {
        throw new Error(
          `VideoGen shot "${shotId}" uses mode="${config.mode}" but config.inputImage is missing or empty`,
        );
      }
      resolvedInputImagePath = path.isAbsolute(rawImage)
        ? rawImage
        : path.resolve(projectDir, rawImage);
      if (!existsSync(resolvedInputImagePath)) {
        throw new Error(
          `VideoGen ${config.mode.toUpperCase()} input image not found for shot "${shotId}": "${resolvedInputImagePath}"`,
        );
      }
    }

    if (config.mode === 'i2v' && !useTi2v5b && config.endImage?.trim()) {
      const rawEndImage = config.endImage.trim();
      resolvedEndImagePath = path.isAbsolute(rawEndImage)
        ? rawEndImage
        : path.resolve(projectDir, rawEndImage);
      if (!existsSync(resolvedEndImagePath)) {
        throw new Error(
          `VideoGen I2V end image (FLF2V) not found for shot "${shotId}": "${resolvedEndImagePath}"`,
        );
      }
    }

    if (config.mode === 's2v') {
      const rawAudio = config.inputAudio?.trim();
      if (!rawAudio) {
        throw new Error(
          `VideoGen shot "${shotId}" uses mode="s2v" but config.inputAudio is missing or empty`,
        );
      }
      resolvedInputAudioPath = path.isAbsolute(rawAudio)
        ? rawAudio
        : path.resolve(projectDir, rawAudio);
      if (!existsSync(resolvedInputAudioPath)) {
        throw new Error(
          `VideoGen S2V input audio not found for shot "${shotId}": "${resolvedInputAudioPath}"`,
        );
      }
      // Pre-validate dimensions, prompt, steps, etc.
      buildWan22S2vWorkflow({
        config: { ...config, seed },
        uploadedImageName: path.basename(resolvedInputImagePath!),
        uploadedAudioName: path.basename(resolvedInputAudioPath),
        lowVram,
      });
    } else if (useTi2v5b) {
      buildWan22Ti2v5bWorkflow({
        config: { ...config, seed },
        ...(resolvedInputImagePath ? { uploadedImageName: path.basename(resolvedInputImagePath) } : {}),
        lowVram,
      });
    } else if (config.mode === 'i2v') {
      // Pre-validate dimensions, prompt, steps, etc.
      buildWan22I2vWorkflow({
        config: { ...config, seed },
        uploadedImageName: path.basename(resolvedInputImagePath!),
        ...(resolvedEndImagePath
          ? { uploadedEndImageName: path.basename(resolvedEndImagePath) }
          : {}),
        lowVram,
      });
    } else {
      buildWan22T2vWorkflow({
        config: { ...config, seed },
        lowVram,
      });
    }

    const comfyUrl = normalizeComfyBaseUrl(
      runOptions.comfyUrl ??
        this.options.comfyUrl ??
        process.env.COMFYUI_URL ??
        DEFAULT_COMFYUI_URL,
    );
    const runtimeDir = runOptions.runtimeDir ?? this.options.runtimeDir;
    const pollIntervalMs = this.options.pollIntervalMs ?? 1_000;
    const autoStopSpawned = this.options.autoStopSpawnedServer !== false;

    const reusingSharedSession =
      this.sharedServer !== undefined && this.sharedServer.baseUrl === comfyUrl;
    const server = reusingSharedSession
      ? this.sharedServer!
      : await ensureComfyServerRunning({
          baseUrl: comfyUrl,
          repoRoot: this.options.repoRoot ?? process.cwd(),
          runtimeDir,
          lowVram,
          readyTimeoutMs: this.options.readyTimeoutMs,
          pollIntervalMs,
          signal: runOptions.signal,
          fetchFn: this.options.fetchFn,
          spawnServer: this.options.spawnServer,
          onProgress: runOptions.onProgress,
        });

    try {
      const initialGpu = extractPrimaryGpuTelemetry(server.stats);
      let uploadedImageRef: string | undefined;
      let uploadedEndImageRef: string | undefined;
      let uploadedAudioRef: string | undefined;

      if ((config.mode === 'i2v' || config.mode === 's2v') && resolvedInputImagePath) {
        runOptions.onProgress?.({
          phase: 'upload',
          percent: 10,
          message: `Uploading ${config.mode.toUpperCase()} hero still "${path.basename(resolvedInputImagePath)}" to ComfyUI...`,
        });
        const uploaded = await uploadComfyImage(server.baseUrl, resolvedInputImagePath, {
          fetchFn: this.options.fetchFn,
          signal: runOptions.signal,
        });
        uploadedImageRef = uploaded.comfyImageRef;
      }

      if (config.mode === 'i2v' && resolvedEndImagePath) {
        runOptions.onProgress?.({
          phase: 'upload',
          percent: 11,
          message: `Uploading FLF2V end anchor still "${path.basename(resolvedEndImagePath)}" to ComfyUI...`,
        });
        const uploadedEnd = await uploadComfyImage(server.baseUrl, resolvedEndImagePath, {
          fetchFn: this.options.fetchFn,
          signal: runOptions.signal,
        });
        uploadedEndImageRef = uploadedEnd.comfyImageRef;
      }

      if (config.mode === 's2v' && resolvedInputAudioPath) {
        runOptions.onProgress?.({
          phase: 'upload',
          percent: 11,
          message: `Uploading S2V driving audio "${path.basename(resolvedInputAudioPath)}" to ComfyUI...`,
        });
        uploadedAudioRef = await uploadAudioToComfy(server.baseUrl, resolvedInputAudioPath, {
          fetchFn: this.options.fetchFn,
          signal: runOptions.signal,
        });
      }

      const safeShotSlug = shotId.replace(/[^a-zA-Z0-9_-]+/g, '_');
      const filenamePrefix = `framegen_${safeShotSlug}_${seed}`;
      const built =
        config.mode === 's2v'
          ? buildWan22S2vWorkflow({
              config: { ...config, seed },
              uploadedImageName: uploadedImageRef,
              uploadedAudioName: uploadedAudioRef,
              filenamePrefix,
              lowVram,
            })
          : useTi2v5b
            ? buildWan22Ti2v5bWorkflow({
                config: { ...config, seed },
                ...(uploadedImageRef ? { uploadedImageName: uploadedImageRef } : {}),
                filenamePrefix,
                lowVram,
              })
            : config.mode === 'i2v'
              ? buildWan22I2vWorkflow({
                  config: { ...config, seed },
                  uploadedImageName: uploadedImageRef,
                  ...(uploadedEndImageRef ? { uploadedEndImageName: uploadedEndImageRef } : {}),
                  filenamePrefix,
                  lowVram,
                })
              : buildWan22T2vWorkflow({
                  config: { ...config, seed },
                  filenamePrefix,
                  lowVram,
                });

      runOptions.onProgress?.({
        phase: 'submit',
        percent: 12,
        message: `Submitting Wan 2.2 ${useTi2v5b ? `TI2V-5B (${config.mode.toUpperCase()})` : config.mode.toUpperCase()} (${built.width}x${built.height}, ${built.frames} frames, ${built.steps} steps${lowVram ? ', lowVram' : ''})...`,
      });

      const submitted = await submitComfyWorkflow(server.baseUrl, built.workflow, undefined, {
        fetchFn: this.options.fetchFn,
        signal: runOptions.signal,
      });

      const completed = await waitForComfyPrompt(server.baseUrl, submitted.promptId, {
        saveNodeId: built.saveNodeId,
        timeoutMs: this.options.promptTimeoutMs,
        pollIntervalMs,
        signal: runOptions.signal,
        fetchFn: this.options.fetchFn,
        onProgress: runOptions.onProgress,
      });

      const postStats = await probeComfySystemStats(server.baseUrl, {
        fetchFn: this.options.fetchFn,
        signal: runOptions.signal,
        timeoutMs: 2_000,
      });
      const postGpu = extractPrimaryGpuTelemetry(postStats);

      await mkdir(outputDir, { recursive: true });

      // Clean any stale higher-numbered PNGs from prior longer runs so deflicker & frame lists
      // only ever see the freshly generated frames (0001..00NN.png).
      const existingOutEntries = await readdir(outputDir).catch(() => [] as string[]);
      for (const entry of existingOutEntries) {
        if (/^\d{4}\.png$/i.test(entry)) {
          const frameNum = Number.parseInt(entry.slice(0, 4), 10);
          if (frameNum > completed.images.length) {
            await rm(path.join(outputDir, entry), { force: true }).catch(() => {});
          }
        }
      }

      const framePaths: string[] = [];
      const keyframes: KeyframeFileEntry[] = [];
      let actualWidth = built.width;
      let actualHeight = built.height;

      for (let i = 0; i < completed.images.length; i++) {
        throwIfAborted(runOptions.signal, 'ComfyUiWan22Backend frame download');
        const imgRef = completed.images[i];
        const rawBytes = await downloadComfyOutputImage(server.baseUrl, imgRef, {
          fetchFn: this.options.fetchFn,
          signal: runOptions.signal,
        });

        const { pngBytes, width, height, colorStats } = await normalizeFrameToRgb24Png(rawBytes);
        if (i === 0) {
          actualWidth = width;
          actualHeight = height;
        }

        const filename = formatFrameFilename(i, 4);
        const destPath = path.join(outputDir, filename);
        await writeFile(destPath, pngBytes);

        const sha256 = createHash('sha256').update(pngBytes).digest('hex');
        framePaths.push(destPath);
        keyframes.push({
          index: i,
          filename,
          sha256,
          sourceCell: { x: 0, y: 0, width, height },
          alignment: { dx: 0, dy: 0, score: 1 },
          colorStats,
        });

        const pct = 80 + Math.round(((i + 1) / completed.images.length) * 18);
        runOptions.onProgress?.({
          phase: 'download',
          percent: Math.min(98, pct),
          message: `Normalized frame ${i + 1}/${completed.images.length} (${filename}, 24-bit RGB PNG)`,
        });
      }

      const modelLabel = config.model?.trim() || DEFAULT_WAN22_MODEL_LABEL;
      const sourcePath =
        (config.mode === 'i2v' || config.mode === 's2v') && config.inputImage
          ? config.inputImage
          : `videogen://${this.id}/${config.mode}/${modelLabel}`;

      const manifest: KeyframesManifest = {
        version: 1,
        shotId,
        sourcePath,
        createdAt: new Date().toISOString(),
        frameWidth: actualWidth,
        frameHeight: actualHeight,
        frameCount: framePaths.length,
        layout: {
          cols: framePaths.length,
          rows: 1,
          readingOrder: 'row-major',
          imageWidth: actualWidth,
          imageHeight: actualHeight,
          marginLeft: 0,
          marginRight: 0,
          marginTop: 0,
          marginBottom: 0,
          gutterX: 0,
          gutterY: 0,
          cellWidth: actualWidth,
          cellHeight: actualHeight,
          cells: keyframes.map((kf) => kf.sourceCell),
          detectedDividers: false,
        },
        keyframes,
      };

      const keyframesManifestPath = path.join(outputDir, 'keyframes.json');
      await writeFile(keyframesManifestPath, `${JSON.stringify(manifest, null, 2)}\n`, 'utf8');

      if (this.options.deflicker !== false && framePaths.length >= 6) {
        const deflickerOpts =
          typeof this.options.deflicker === 'object' ? this.options.deflicker : undefined;
        const df = await deflickerFrameDirectory(outputDir, deflickerOpts);
        if (df.applied) {
          runOptions.onProgress?.({
            phase: 'deflicker',
            percent: 99,
            message: `Deflickered ${df.frameCount} frames (max luma jump ${df.maxLumaJumpBefore} -> ${df.maxLumaJumpAfter}, startup drift ${df.startupLumaDriftBefore} -> ${df.startupLumaDriftAfter})`,
          });
        }
      }

      const totalWallTimeMs = Number(Math.max(1, performance.now() - startMs).toFixed(2));
      const msPerGeneratedFrame =
        framePaths.length > 0 ? Number((totalWallTimeMs / framePaths.length).toFixed(2)) : 0;

      const peakVramCandidates = [initialGpu.vramUsedMb, postGpu.vramUsedMb].filter(
        (v): v is number => typeof v === 'number' && Number.isFinite(v),
      );
      const peakVramMb =
        peakVramCandidates.length > 0 ? Math.max(...peakVramCandidates) : undefined;

      const gpuName =
        postGpu.gpuName !== 'Unknown GPU' ? postGpu.gpuName : initialGpu.gpuName;

      const telemetry: VideoGenTelemetry = {
        backend: this.id,
        mode: config.mode,
        model: modelLabel,
        gpuName,
        width: actualWidth,
        height: actualHeight,
        frames: framePaths.length,
        fps: config.fps ?? WAN_DEFAULT_FPS,
        steps: built.steps,
        seed: built.seed,
        totalWallTimeMs,
        msPerGeneratedFrame,
        ...(peakVramMb !== undefined ? { peakVramMb } : {}),
        framesDir: outputDir,
      };

      const telemetryPath = path.join(outputDir, 'videogen.json');
      await writeFile(telemetryPath, `${JSON.stringify(telemetry, null, 2)}\n`, 'utf8');

      runOptions.onProgress?.({
        phase: 'done',
        percent: 100,
        message: `Generated ${framePaths.length} 24-bit RGB frames in ${(totalWallTimeMs / 1000).toFixed(2)}s`,
      });

      return {
        framesDir: outputDir,
        framePaths,
        keyframesManifestPath,
        telemetryPath,
        telemetry,
      };
    } finally {
      if (!reusingSharedSession && server.spawned && autoStopSpawned) {
        await server.stop().catch(() => {});
      }
    }
  }
}
