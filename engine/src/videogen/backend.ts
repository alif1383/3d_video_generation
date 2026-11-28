import type { VideoGenBackend, VideoGenBackendId } from '../core/types.js';
import { ComfyUiWan22Backend } from './comfyClient.js';

export const DEFAULT_VIDEOGEN_BACKEND_ID: VideoGenBackendId = 'comfyui-wan22';

const backendRegistry = new Map<string, VideoGenBackend>();

function registerBuiltinBackends(): void {
  const comfyBackend = new ComfyUiWan22Backend();
  backendRegistry.set(comfyBackend.id, comfyBackend);
}

// Auto-register the built-in ComfyUI Wan 2.2 local ROCm backend on module load.
registerBuiltinBackends();

/**
 * Register a pluggable `VideoGenBackend` implementation under its `id`.
 * Re-registering an existing `id` replaces the previous implementation.
 */
export function registerVideoGenBackend(backend: VideoGenBackend): void {
  if (!backend || typeof backend.id !== 'string' || backend.id.trim().length === 0) {
    throw new Error('VideoGenBackend must have a non-empty string id');
  }
  backendRegistry.set(backend.id, backend);
}

/**
 * Remove a registered `VideoGenBackend` by id.
 * Returns true if an entry existed and was removed.
 */
export function unregisterVideoGenBackend(id: VideoGenBackendId): boolean {
  return backendRegistry.delete(id);
}

/**
 * Look up a registered `VideoGenBackend` by id (defaults to `'comfyui-wan22'`).
 */
export function getVideoGenBackend(
  id: VideoGenBackendId = DEFAULT_VIDEOGEN_BACKEND_ID,
): VideoGenBackend | undefined {
  return backendRegistry.get(id);
}

/**
 * Resolve a registered `VideoGenBackend` by id, throwing a descriptive error if missing.
 */
export function requireVideoGenBackend(
  id: VideoGenBackendId = DEFAULT_VIDEOGEN_BACKEND_ID,
): VideoGenBackend {
  const backend = backendRegistry.get(id);
  if (!backend) {
    const registered = listVideoGenBackends()
      .map((entry) => entry.id)
      .sort()
      .join(', ');
    throw new Error(
      `VideoGen backend "${id}" is not registered.${registered ? ` Available backends: ${registered}.` : ' No backends are registered.'}`,
    );
  }
  return backend;
}

/**
 * List all currently registered `VideoGenBackend` instances in registration order.
 */
export function listVideoGenBackends(): VideoGenBackend[] {
  return Array.from(backendRegistry.values());
}

/**
 * Reset the `VideoGenBackend` registry.
 * By default (`includeBuiltins = true`), clears custom backends and restores the auto-registered
 * built-in `comfyui-wan22` backend; pass `false` to leave the registry completely empty.
 */
export function resetVideoGenBackends(includeBuiltins = true): void {
  backendRegistry.clear();
  if (includeBuiltins) {
    registerBuiltinBackends();
  }
}
