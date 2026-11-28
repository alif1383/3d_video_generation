import type { ThemeId, ThemePlugin } from '../core/types.js';
import { animeActionTheme } from './animeAction.js';
import { cinemaCleanTheme } from './cinemaClean.js';
import { cyberpunkHudTheme } from './cyberpunkHud.js';
import { gtaPhotorealTheme } from './gtaPhotoreal.js';
import { gtaViceTheme } from './gtaVice.js';

export const DEFAULT_THEME_ID: ThemeId = 'gta-vice';

export const BUILTIN_THEMES: readonly ThemePlugin[] = [
  gtaViceTheme,
  gtaPhotorealTheme,
  cinemaCleanTheme,
  animeActionTheme,
  cyberpunkHudTheme,
];

export interface ResolveThemeOptions {
  /**
   * When true, throws an Error if an explicit `id` is not found in the registry
   * instead of falling back gracefully to `gta-vice`.
   */
  strict?: boolean;
}

const themeRegistry = new Map<string, ThemePlugin>();

function normalizeThemeId(id: string): string {
  return id.trim();
}

/**
 * Register a visual theme plugin (or replace an existing plugin with the same id).
 */
export function registerTheme(plugin: ThemePlugin): ThemePlugin {
  if (!plugin || typeof plugin.id !== 'string') {
    throw new Error('ThemePlugin must provide a string id.');
  }
  const normalizedId = normalizeThemeId(plugin.id);
  if (normalizedId.length === 0) {
    throw new Error('ThemePlugin id must be a non-empty string.');
  }
  if (typeof plugin.renderTitleCard !== 'function' || typeof plugin.renderHud !== 'function') {
    throw new Error(`ThemePlugin "${normalizedId}" must implement renderTitleCard and renderHud.`);
  }
  themeRegistry.set(normalizedId, plugin);
  return plugin;
}

/**
 * Remove a registered theme by id. Returns true if an entry was removed.
 */
export function unregisterTheme(id: ThemeId): boolean {
  return themeRegistry.delete(normalizeThemeId(id));
}

/**
 * Look up a registered theme by id without fallback.
 */
export function getTheme(id: ThemeId): ThemePlugin | undefined {
  if (typeof id !== 'string') {
    return undefined;
  }
  const normalizedId = normalizeThemeId(id);
  if (normalizedId.length === 0) {
    return undefined;
  }
  return themeRegistry.get(normalizedId);
}

/**
 * Check whether a theme id is currently registered.
 */
export function hasTheme(id: ThemeId): boolean {
  return getTheme(id) !== undefined;
}

/**
 * Resolve a ThemePlugin by id.
 *
 * - If `id` is omitted (`undefined`), returns the default `'gta-vice'` theme.
 * - If `id` is registered, returns that theme.
 * - If `id` is unknown (or blank when provided):
 *   - When `strict` is true (`resolveTheme(id, true)` or `resolveTheme(id, { strict: true })`),
 *     throws an Error naming the unknown theme and available theme IDs.
 *   - Otherwise falls back gracefully to `'gta-vice'`.
 */
export function resolveTheme(
  id?: ThemeId,
  options?: ResolveThemeOptions | boolean,
): ThemePlugin {
  const strict = typeof options === 'boolean' ? options : options?.strict === true;

  if (id !== undefined) {
    const normalizedId = normalizeThemeId(id);
    if (normalizedId.length > 0) {
      const found = themeRegistry.get(normalizedId);
      if (found) {
        return found;
      }
      if (strict) {
        const available = Array.from(themeRegistry.keys()).join(', ');
        throw new Error(
          `Unknown theme "${id}". Available themes: ${available || '(none registered)'}.`,
        );
      }
    } else if (strict) {
      const available = Array.from(themeRegistry.keys()).join(', ');
      throw new Error(
        `Theme id cannot be empty in strict mode. Available themes: ${available || '(none registered)'}.`,
      );
    }
  }

  const fallback = themeRegistry.get(DEFAULT_THEME_ID) ?? themeRegistry.values().next().value;
  if (!fallback) {
    throw new Error('No themes are registered in the theme registry.');
  }
  return fallback;
}

/**
 * Return a fresh snapshot array of all registered themes in registration order.
 */
export function listThemes(): ThemePlugin[] {
  return Array.from(themeRegistry.values());
}

/**
 * Reset the registry to the 5 built-in themes (useful for isolated tests).
 */
export function resetThemesToBuiltin(): void {
  themeRegistry.clear();
  for (const theme of BUILTIN_THEMES) {
    registerTheme(theme);
  }
}

// Auto-register all 5 built-in themes on module load
resetThemesToBuiltin();
