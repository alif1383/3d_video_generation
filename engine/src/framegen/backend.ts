import type { FrameGenBackend, FrameGenBackendId } from '../core/types.js';

const backendRegistry = new Map<string, FrameGenBackend>();

/**
 * Register a pluggable FrameGenBackend implementation under its `id`.
 * Re-registering an existing `id` replaces the previous implementation.
 */
export function registerFrameGenBackend(backend: FrameGenBackend): void {
  if (!backend || typeof backend.id !== 'string' || backend.id.trim().length === 0) {
    throw new Error('FrameGenBackend must have a non-empty string id');
  }
  backendRegistry.set(backend.id, backend);
}

/**
 * Remove a registered FrameGenBackend by id.
 * Returns true if an entry existed and was removed.
 */
export function unregisterFrameGenBackend(id: FrameGenBackendId): boolean {
  return backendRegistry.delete(id);
}

/**
 * Look up a registered FrameGenBackend by id.
 */
export function getFrameGenBackend(id: FrameGenBackendId): FrameGenBackend | undefined {
  return backendRegistry.get(id);
}

/**
 * Resolve a registered FrameGenBackend by id, throwing a descriptive error if missing.
 */
export function requireFrameGenBackend(id: FrameGenBackendId): FrameGenBackend {
  const backend = backendRegistry.get(id);
  if (!backend) {
    const registered = listFrameGenBackends()
      .map((entry) => entry.id)
      .sort()
      .join(', ');
    throw new Error(
      `FrameGen backend "${id}" is not registered.${registered ? ` Available backends: ${registered}.` : ' No backends are registered.'}`,
    );
  }
  return backend;
}

/**
 * List all currently registered FrameGenBackends in registration order.
 */
export function listFrameGenBackends(): FrameGenBackend[] {
  return Array.from(backendRegistry.values());
}
