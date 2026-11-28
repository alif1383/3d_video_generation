import type { ExecRunner } from '../framegen/toolManager.js';
import type { GpuVendorPreference } from '../videogen/hardwareDetect.js';

/* -------------------------------------------------------------------------- */
/* Pluggable Audio-Driven Lip-Sync Contracts                                  */
/* -------------------------------------------------------------------------- */

export type BuiltInLipSyncBackendName = 'latentsync' | 'musetalk' | 'wan22-s2v';
export type LipSyncBackendName = BuiltInLipSyncBackendName | (string & {});

export const DEFAULT_LIPSYNC_BACKEND: BuiltInLipSyncBackendName = 'latentsync';

export interface LipSyncRequest {
  shotId: string;
  inputFramesDir: string;
  audioPath: string;
  outputFramesDir: string;
  fps: number;
  audioOffsetSec?: number;
  audioDurationSec?: number;
  backend?: LipSyncBackendName;
  inferenceSteps?: number;
  guidanceScale?: number;
  padPx?: number;
  repoRoot?: string;
  runtimeDir?: string;
  gpuVendor?: GpuVendorPreference;
  execRunner?: ExecRunner;
  /** Optional cancellation signal for long-running local GPU inference. */
  signal?: AbortSignal;
  /** Optional environment overrides (used for tests & custom runtime dirs). */
  env?: NodeJS.ProcessEnv;
  /** Optional platform override for deterministic cross-platform testing. */
  platform?: NodeJS.Platform;
  /** Optional ComfyUI server URL for `wan22-s2v` backend (default: `http://127.0.0.1:8188`). */
  comfyUrl?: string;
  /** Optional DI fetch implementation for `wan22-s2v` ComfyUI HTTP calls. */
  fetchFn?: typeof fetch;
  /** Optional hero image path for audio-driven `wan22-s2v` generation. */
  heroImagePath?: string;
  /** Optional text prompt for `wan22-s2v`. */
  prompt?: string;
  /** Optional negative prompt for `wan22-s2v`. */
  negativePrompt?: string;
  /** Optional target width for `wan22-s2v` (must be divisible by 16). */
  width?: number;
  /** Optional target height for `wan22-s2v` (must be divisible by 16). */
  height?: number;
  /** Optional frame count for `wan22-s2v` (snapped to Wan 2.2 `4k + 1`). */
  frames?: number;
  /** Optional deterministic RNG seed. */
  seed?: number;
}

export interface LipSyncResult {
  shotId: string;
  backend: string;
  inputFramesDir: string;
  outputFramesDir: string;
  audioPath: string;
  frameCount: number;
  width: number;
  height: number;
  durationMs: number;
  allRgb24: boolean;
  metadataPath: string;
}

export interface LipSyncProbeOptions {
  repoRoot?: string;
  runtimeDir?: string;
  gpuVendor?: GpuVendorPreference;
  env?: NodeJS.ProcessEnv;
  platform?: NodeJS.Platform;
}

export interface LipSyncBackendProbe {
  backend: LipSyncBackendName;
  installed: boolean;
  repoDir: string;
  weightsReady: boolean;
  pythonPath: string;
  notes: readonly string[];
}

export interface LipSyncBackend {
  readonly id: LipSyncBackendName;
  readonly displayName: string;
  probe(options?: LipSyncProbeOptions): Promise<LipSyncBackendProbe>;
  run(request: LipSyncRequest): Promise<LipSyncResult>;
}

/* -------------------------------------------------------------------------- */
/* Pluggable Lip-Sync Backend Registry                                        */
/* -------------------------------------------------------------------------- */

const backendRegistry = new Map<string, LipSyncBackend>();

/**
 * Register a pluggable `LipSyncBackend` implementation under its `id`.
 * Re-registering an existing `id` replaces the previous implementation.
 */
export function registerLipSyncBackend(backend: LipSyncBackend): void {
  if (!backend || typeof backend.id !== 'string' || backend.id.trim().length === 0) {
    throw new Error('LipSyncBackend must have a non-empty string id');
  }
  backendRegistry.set(backend.id, backend);
}

/**
 * Remove a registered `LipSyncBackend` by id.
 * Returns `true` if an entry existed and was removed.
 */
export function unregisterLipSyncBackend(id: LipSyncBackendName): boolean {
  return backendRegistry.delete(id);
}

/**
 * Look up a registered `LipSyncBackend` by id (defaults to `'latentsync'`).
 */
export function getLipSyncBackend(
  id: LipSyncBackendName = DEFAULT_LIPSYNC_BACKEND,
): LipSyncBackend | undefined {
  return backendRegistry.get(id);
}

/**
 * Resolve a registered `LipSyncBackend` by id, throwing a descriptive error if missing.
 */
export function requireLipSyncBackend(
  id: LipSyncBackendName = DEFAULT_LIPSYNC_BACKEND,
): LipSyncBackend {
  const backend = backendRegistry.get(id);
  if (!backend) {
    const registered = listLipSyncBackends()
      .map((entry) => entry.id)
      .sort()
      .join(', ');
    throw new Error(
      `LipSync backend "${id}" is not registered.${registered ? ` Available backends: ${registered}.` : ' No backends are registered.'}`,
    );
  }
  return backend;
}

/**
 * List all currently registered `LipSyncBackend` instances in registration order.
 */
export function listLipSyncBackends(): LipSyncBackend[] {
  return Array.from(backendRegistry.values());
}
