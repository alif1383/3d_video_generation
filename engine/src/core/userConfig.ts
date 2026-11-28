import { existsSync, readFileSync } from 'node:fs';
import { mkdir, writeFile } from 'node:fs/promises';
import os from 'node:os';
import path from 'node:path';

export interface StudioUserConfig {
  version: 1;
  /** Persistent shared ComfyUI + Python venv + Wan 2.2 models directory (e.g. a high-capacity drive). */
  runtimeDir?: string;
  /** Local voice_cloner checkout directory (typically `<runtimeDir>/voice_cloner` or `<workspace>/.runtime/voice_cloner`). */
  voiceClonerDir?: string;
  /** Optional override for portable Vulkan RIFE / Real-ESRGAN binaries directory. */
  toolsDir?: string;
  /** Optional GitHub repository URL for `studio voice-clone setup`. */
  voiceClonerRepoUrl?: string;
  updatedAt?: string;
}

export interface StudioUserConfigOptions {
  /** Explicit config.json path override (highest precedence). */
  configPath?: string;
  /** Environment variables override (defaults to `process.env`). */
  env?: NodeJS.ProcessEnv;
  /** Target platform override (defaults to `process.platform`). */
  platform?: NodeJS.Platform;
  /** Optional home directory override for tests. */
  homeDir?: string;
}

/**
 * Resolve the OS-standard persistent configuration file path for Frame-Gen Studio:
 * - Explicit `options.configPath`
 * - `env.FRAMEGEN_CONFIG_PATH`
 * - Windows (`win32`): `%LOCALAPPDATA%\frame-gen-studio\config.json`
 * - macOS (`darwin`): `~/Library/Application Support/frame-gen-studio/config.json`
 * - Linux/POSIX: `$XDG_CONFIG_HOME/frame-gen-studio/config.json` or `~/.config/frame-gen-studio/config.json`
 */
export function resolveStudioConfigPath(options: StudioUserConfigOptions = {}): string {
  const env = options.env ?? process.env;
  const platform = options.platform ?? process.platform;
  const pathMod = platform === 'win32' ? path.win32 : path.posix;

  const explicit = options.configPath?.trim();
  if (explicit) {
    return pathMod.resolve(explicit);
  }

  const fromEnv = env.FRAMEGEN_CONFIG_PATH?.trim();
  if (fromEnv) {
    return pathMod.resolve(fromEnv);
  }

  const homeDir =
    options.homeDir?.trim() ||
    (platform === 'win32'
      ? env.USERPROFILE?.trim() || os.homedir()
      : env.HOME?.trim() || os.homedir().replace(/\\/g, '/'));

  if (platform === 'win32') {
    const localAppData = env.LOCALAPPDATA?.trim() || pathMod.join(homeDir, 'AppData', 'Local');
    return pathMod.join(localAppData, 'frame-gen-studio', 'config.json');
  }

  if (platform === 'darwin') {
    return pathMod.join(
      homeDir,
      'Library',
      'Application Support',
      'frame-gen-studio',
      'config.json',
    );
  }

  const xdgConfig = env.XDG_CONFIG_HOME?.trim() || pathMod.join(homeDir, '.config');
  return pathMod.join(xdgConfig, 'frame-gen-studio', 'config.json');
}

function sanitizeOptionalPath(value: unknown): string | undefined {
  if (typeof value !== 'string') return undefined;
  const trimmed = value.trim();
  return trimmed.length > 0 ? trimmed : undefined;
}

/**
 * Synchronously read the persistent Frame-Gen Studio user config.
 * Returns a clean default `{ version: 1 }` if missing or malformed so callers never crash.
 */
export function readStudioUserConfig(options: StudioUserConfigOptions = {}): StudioUserConfig {
  const configPath = resolveStudioConfigPath(options);
  try {
    if (!existsSync(configPath)) {
      return { version: 1 };
    }
    const raw = readFileSync(configPath, 'utf8');
    const parsed = JSON.parse(raw) as Record<string, unknown>;
    if (!parsed || typeof parsed !== 'object') {
      return { version: 1 };
    }
    return {
      version: 1,
      runtimeDir: sanitizeOptionalPath(parsed.runtimeDir),
      voiceClonerDir: sanitizeOptionalPath(parsed.voiceClonerDir),
      toolsDir: sanitizeOptionalPath(parsed.toolsDir),
      voiceClonerRepoUrl: sanitizeOptionalPath(parsed.voiceClonerRepoUrl),
      updatedAt: sanitizeOptionalPath(parsed.updatedAt),
    };
  } catch {
    return { version: 1 };
  }
}

/**
 * Merge a partial update into the persistent Frame-Gen Studio user config and write UTF-8 JSON (no BOM).
 * Passing `undefined` leaves a field unchanged; passing `''` or `null` clears that field.
 */
export async function writeStudioUserConfig(
  patch: {
    runtimeDir?: string | null;
    voiceClonerDir?: string | null;
    toolsDir?: string | null;
    voiceClonerRepoUrl?: string | null;
  },
  options: StudioUserConfigOptions = {},
): Promise<{ configPath: string; config: StudioUserConfig }> {
  const configPath = resolveStudioConfigPath(options);
  const existing = readStudioUserConfig(options);
  const next: StudioUserConfig = {
    version: 1,
    runtimeDir: existing.runtimeDir,
    voiceClonerDir: existing.voiceClonerDir,
    toolsDir: existing.toolsDir,
    voiceClonerRepoUrl: existing.voiceClonerRepoUrl,
    updatedAt: new Date().toISOString(),
  };

  const applyField = (
    key: 'runtimeDir' | 'voiceClonerDir' | 'toolsDir' | 'voiceClonerRepoUrl',
    val: string | null | undefined,
  ) => {
    if (val === undefined) return;
    if (val === null || val.trim().length === 0) {
      delete next[key];
    } else {
      next[key] = val.trim();
    }
  };

  applyField('runtimeDir', patch.runtimeDir);
  applyField('voiceClonerDir', patch.voiceClonerDir);
  applyField('toolsDir', patch.toolsDir);
  applyField('voiceClonerRepoUrl', patch.voiceClonerRepoUrl);

  await mkdir(path.dirname(configPath), { recursive: true });
  await writeFile(configPath, `${JSON.stringify(next, null, 2)}\n`, 'utf8');
  return { configPath, config: next };
}
