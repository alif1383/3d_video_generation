import { spawn } from 'node:child_process';
import { existsSync, readdirSync, statSync } from 'node:fs';
import { chmod, mkdir, rm, writeFile } from 'node:fs/promises';
import os from 'node:os';
import path from 'node:path';
import type { UpscaleScale } from '../core/types.js';
import { readStudioUserConfig } from '../core/userConfig.js';

/* -------------------------------------------------------------------------- */
/* Injectable Process Runner                                                  */
/* -------------------------------------------------------------------------- */

export interface ExecCommandOptions {
  cwd?: string;
  env?: NodeJS.ProcessEnv;
  signal?: AbortSignal;
  timeoutMs?: number;
}

export interface ExecCommandResult {
  exitCode: number;
  stdout: string;
  stderr: string;
  durationMs: number;
}

export type ExecRunner = (
  command: string,
  args: readonly string[],
  options?: ExecCommandOptions,
) => Promise<ExecCommandResult>;

/**
 * Default child_process.spawn runner with stdout/stderr capture, timeout, and AbortSignal support.
 */
export const defaultExecRunner: ExecRunner = async (command, args, options = {}) => {
  const start = performance.now();

  return await new Promise<ExecCommandResult>((resolve, reject) => {
    if (options.signal?.aborted) {
      reject(new Error(`Command aborted before start: ${command}`));
      return;
    }

    const child = spawn(command, [...args], {
      cwd: options.cwd,
      env: options.env ?? process.env,
      windowsHide: true,
      stdio: ['ignore', 'pipe', 'pipe'],
    });

    const stdoutChunks: Buffer[] = [];
    const stderrChunks: Buffer[] = [];
    let settled = false;
    let timeoutHandle: ReturnType<typeof setTimeout> | undefined;

    const cleanup = () => {
      if (timeoutHandle !== undefined) {
        clearTimeout(timeoutHandle);
        timeoutHandle = undefined;
      }
      if (options.signal) {
        options.signal.removeEventListener('abort', onAbort);
      }
    };

    const onAbort = () => {
      if (settled) return;
      settled = true;
      cleanup();
      child.kill();
      reject(new Error(`Command aborted: ${command}`));
    };

    if (options.signal) {
      options.signal.addEventListener('abort', onAbort, { once: true });
    }

    if (options.timeoutMs !== undefined && options.timeoutMs > 0) {
      timeoutHandle = setTimeout(() => {
        if (settled) return;
        settled = true;
        cleanup();
        child.kill();
        reject(new Error(`Command timed out after ${options.timeoutMs}ms: ${command}`));
      }, options.timeoutMs);
    }

    child.stdout?.on('data', (chunk: Buffer) => stdoutChunks.push(chunk));
    child.stderr?.on('data', (chunk: Buffer) => stderrChunks.push(chunk));

    child.on('error', (err) => {
      if (settled) return;
      settled = true;
      cleanup();
      reject(err);
    });

    child.on('close', (code) => {
      if (settled) return;
      settled = true;
      cleanup();
      resolve({
        exitCode: code ?? -1,
        stdout: Buffer.concat(stdoutChunks).toString('utf8'),
        stderr: Buffer.concat(stderrChunks).toString('utf8'),
        durationMs: Math.max(0, performance.now() - start),
      });
    });
  });
};

/* -------------------------------------------------------------------------- */
/* Tool Discovery Types & Constants                                           */
/* -------------------------------------------------------------------------- */

export type RifeEngineId = 'nihui' | 'tntwise' | 'custom';

export interface ToolResolveOptions {
  /** Override the portable tools directory (highest precedence over env). */
  toolsDir?: string;
  /** Override environment variables (defaults to process.env). */
  env?: NodeJS.ProcessEnv;
  /** Target platform override (defaults to process.platform). */
  platform?: NodeJS.Platform;
}

export interface RifeInstallation {
  engine: RifeEngineId;
  binaryPath: string;
  rootDir: string;
  /** Map from model directory name (e.g. 'rife-v4.26') to absolute model directory path. */
  models: Record<string, string>;
  source: 'env' | 'tools-dir';
}

export interface ResolvedRifeTool {
  engine: RifeEngineId;
  binaryPath: string;
  modelName: string;
  modelDir: string;
}

export interface RealEsrganModelInfo {
  name: string;
  supportedScales: readonly number[];
}

export interface RealEsrganInstallation {
  binaryPath: string;
  rootDir: string;
  modelsDir: string;
  models: Record<string, RealEsrganModelInfo>;
  source: 'env' | 'tools-dir';
}

export interface ResolvedRealEsrganTool {
  binaryPath: string;
  modelsDir: string;
  modelName: string;
  scale: UpscaleScale;
  supportedScales: readonly number[];
}

export interface VulkanGpuDevice {
  index: number;
  name: string;
  deviceType?: string;
  vendorId?: string;
  deviceId?: string;
  apiVersion?: string;
  driverVersion?: string;
  driverInfo?: string;
  subgroupSize?: number;
  fp16Supported?: boolean;
}

export interface VulkanGpuProbeResult {
  available: boolean;
  vulkanInstanceVersion?: string;
  devices: VulkanGpuDevice[];
  primaryGpu?: VulkanGpuDevice;
  reason?: string;
}

export interface SetupToolsOptions extends ToolResolveOptions {
  engine: 'nihui' | 'tntwise' | 'all';
  withUpscaler?: boolean;
  force?: boolean;
  fetchFn?: typeof fetch;
  execRunner?: ExecRunner;
  extractZip?: (zipPath: string, destDir: string) => Promise<void>;
  onProgress?: (message: string) => void;
}

export interface SetupToolComponentResult {
  component: 'nihui' | 'tntwise' | 'realesrgan';
  skipped: boolean;
  installDir: string;
  binaryPath: string;
  models: string[];
  releaseTag?: string;
  assetName?: string;
}

export interface SetupToolsResult {
  toolsDir: string;
  components: SetupToolComponentResult[];
  gpu: VulkanGpuProbeResult;
}

export type SupportedToolPlatform = 'win32' | 'darwin' | 'linux';
export type ToolComponentId = 'nihui' | 'tntwise' | 'realesrgan';

export interface PlatformToolDownloadItem {
  component: ToolComponentId;
  subdir: string;
  binaryName: string;
  archiveName: string;
  directUrl: string;
  apiUrl: string;
  releasesListUrl: string;
  assetPattern: RegExp;
  /** Optional fallback component when an upstream release lacks a native build for this OS. */
  fallbackComponent?: 'nihui';
  notes?: string;
}

export interface PlatformToolDownloadSpec {
  platform: SupportedToolPlatform;
  archiveExtractor: 'powershell' | 'unzip';
  needsChmod: boolean;
  rifeBinaryName: string;
  realesrganBinaryName: string;
  nihui: PlatformToolDownloadItem;
  tntwise: PlatformToolDownloadItem;
  realesrgan: PlatformToolDownloadItem;
}

/**
 * Normalize a Node.js platform string into one of the 3 supported Vulkan tool platforms
 * (`win32`, `darwin` for Apple Silicon/Intel MoltenVK, or `linux`).
 */
export function normalizeToolPlatform(platform?: NodeJS.Platform): SupportedToolPlatform {
  const target = platform ?? process.platform;
  if (target === 'win32' || target === 'darwin' || target === 'linux') {
    return target;
  }
  throw new Error(
    `Unsupported platform "${String(target)}". Frame-Gen Studio Vulkan tools support win32, darwin (macOS/MoltenVK), and linux.`,
  );
}

/**
 * Return platform-matched official release URLs, archive patterns, and executable names
 * for `nihui/rife-ncnn-vulkan`, `TNTwise/rife-ncnn-vulkan`, and `xinntao/Real-ESRGAN`.
 */
export function getPlatformToolDownloads(platform?: NodeJS.Platform): PlatformToolDownloadSpec {
  const normalized = normalizeToolPlatform(platform);

  if (normalized === 'win32') {
    return {
      platform: 'win32',
      archiveExtractor: 'powershell',
      needsChmod: false,
      rifeBinaryName: 'rife-ncnn-vulkan.exe',
      realesrganBinaryName: 'realesrgan-ncnn-vulkan.exe',
      nihui: {
        component: 'nihui',
        subdir: 'nihui-rife',
        binaryName: 'rife-ncnn-vulkan.exe',
        archiveName: 'rife-ncnn-vulkan-20221029-windows.zip',
        directUrl:
          'https://github.com/nihui/rife-ncnn-vulkan/releases/download/20221029/rife-ncnn-vulkan-20221029-windows.zip',
        apiUrl: 'https://api.github.com/repos/nihui/rife-ncnn-vulkan/releases/latest',
        releasesListUrl: 'https://api.github.com/repos/nihui/rife-ncnn-vulkan/releases?per_page=20',
        assetPattern: /windows\.zip$/i,
      },
      tntwise: {
        component: 'tntwise',
        subdir: 'tntwise-rife',
        binaryName: 'rife-ncnn-vulkan.exe',
        archiveName: 'rife-ncnn-vulkan-20250112-windows.zip',
        directUrl:
          'https://github.com/TNTwise/rife-ncnn-vulkan/releases/download/20250112/rife-ncnn-vulkan-20250112-windows.zip',
        apiUrl: 'https://api.github.com/repos/TNTwise/rife-ncnn-vulkan/releases/latest',
        releasesListUrl:
          'https://api.github.com/repos/TNTwise/rife-ncnn-vulkan/releases?per_page=20',
        assetPattern: /windows\.zip$/i,
      },
      realesrgan: {
        component: 'realesrgan',
        subdir: 'realesrgan',
        binaryName: 'realesrgan-ncnn-vulkan.exe',
        archiveName: 'realesrgan-ncnn-vulkan-20220424-windows.zip',
        directUrl:
          'https://github.com/xinntao/Real-ESRGAN/releases/download/v0.2.5.0/realesrgan-ncnn-vulkan-20220424-windows.zip',
        // xinntao/Real-ESRGAN v0.3.0+ ships Python weights only; portable Vulkan binary lives in v0.2.5.0.
        apiUrl: 'https://api.github.com/repos/xinntao/Real-ESRGAN/releases/tags/v0.2.5.0',
        releasesListUrl: 'https://api.github.com/repos/xinntao/Real-ESRGAN/releases?per_page=20',
        assetPattern: /realesrgan-ncnn-vulkan.*windows\.zip$/i,
      },
    };
  }

  if (normalized === 'darwin') {
    return {
      platform: 'darwin',
      archiveExtractor: 'unzip',
      needsChmod: true,
      rifeBinaryName: 'rife-ncnn-vulkan',
      realesrganBinaryName: 'realesrgan-ncnn-vulkan',
      nihui: {
        component: 'nihui',
        subdir: 'nihui-rife',
        binaryName: 'rife-ncnn-vulkan',
        archiveName: 'rife-ncnn-vulkan-20221029-macos.zip',
        directUrl:
          'https://github.com/nihui/rife-ncnn-vulkan/releases/download/20221029/rife-ncnn-vulkan-20221029-macos.zip',
        apiUrl: 'https://api.github.com/repos/nihui/rife-ncnn-vulkan/releases/latest',
        releasesListUrl: 'https://api.github.com/repos/nihui/rife-ncnn-vulkan/releases?per_page=20',
        assetPattern: /macos\.zip$/i,
        notes: 'Runs on Apple Silicon and Intel Macs via MoltenVK.',
      },
      tntwise: {
        component: 'tntwise',
        subdir: 'tntwise-rife',
        binaryName: 'rife-ncnn-vulkan',
        archiveName: 'rife-ncnn-vulkan-20250112-macos.zip',
        directUrl:
          'https://github.com/TNTwise/rife-ncnn-vulkan/releases/download/20250112/rife-ncnn-vulkan-20250112-macos.zip',
        apiUrl: 'https://api.github.com/repos/TNTwise/rife-ncnn-vulkan/releases/latest',
        releasesListUrl:
          'https://api.github.com/repos/TNTwise/rife-ncnn-vulkan/releases?per_page=20',
        assetPattern: /(macos|darwin)\.zip$/i,
        fallbackComponent: 'nihui',
        notes:
          'Runs on Apple Silicon and Intel Macs via MoltenVK; falls back to nihui macOS release if TNTwise macOS zip is unavailable.',
      },
      realesrgan: {
        component: 'realesrgan',
        subdir: 'realesrgan',
        binaryName: 'realesrgan-ncnn-vulkan',
        archiveName: 'realesrgan-ncnn-vulkan-20220424-macos.zip',
        directUrl:
          'https://github.com/xinntao/Real-ESRGAN/releases/download/v0.2.5.0/realesrgan-ncnn-vulkan-20220424-macos.zip',
        apiUrl: 'https://api.github.com/repos/xinntao/Real-ESRGAN/releases/tags/v0.2.5.0',
        releasesListUrl: 'https://api.github.com/repos/xinntao/Real-ESRGAN/releases?per_page=20',
        assetPattern: /realesrgan-ncnn-vulkan.*macos\.zip$/i,
        notes: 'Runs on Apple Silicon and Intel Macs via MoltenVK.',
      },
    };
  }

  return {
    platform: 'linux',
    archiveExtractor: 'unzip',
    needsChmod: true,
    rifeBinaryName: 'rife-ncnn-vulkan',
    realesrganBinaryName: 'realesrgan-ncnn-vulkan',
    nihui: {
      component: 'nihui',
      subdir: 'nihui-rife',
      binaryName: 'rife-ncnn-vulkan',
      archiveName: 'rife-ncnn-vulkan-20221029-ubuntu.zip',
      directUrl:
        'https://github.com/nihui/rife-ncnn-vulkan/releases/download/20221029/rife-ncnn-vulkan-20221029-ubuntu.zip',
      apiUrl: 'https://api.github.com/repos/nihui/rife-ncnn-vulkan/releases/latest',
      releasesListUrl: 'https://api.github.com/repos/nihui/rife-ncnn-vulkan/releases?per_page=20',
      assetPattern: /(ubuntu|linux)\.zip$/i,
    },
    tntwise: {
      component: 'tntwise',
      subdir: 'tntwise-rife',
      binaryName: 'rife-ncnn-vulkan',
      archiveName: 'rife-ncnn-vulkan-20250112-ubuntu.zip',
      directUrl:
        'https://github.com/TNTwise/rife-ncnn-vulkan/releases/download/20250112/rife-ncnn-vulkan-20250112-ubuntu.zip',
      apiUrl: 'https://api.github.com/repos/TNTwise/rife-ncnn-vulkan/releases/latest',
      releasesListUrl: 'https://api.github.com/repos/TNTwise/rife-ncnn-vulkan/releases?per_page=20',
      assetPattern: /(ubuntu|linux)\.zip$/i,
    },
    realesrgan: {
      component: 'realesrgan',
      subdir: 'realesrgan',
      binaryName: 'realesrgan-ncnn-vulkan',
      archiveName: 'realesrgan-ncnn-vulkan-20220424-ubuntu.zip',
      directUrl:
        'https://github.com/xinntao/Real-ESRGAN/releases/download/v0.2.5.0/realesrgan-ncnn-vulkan-20220424-ubuntu.zip',
      apiUrl: 'https://api.github.com/repos/xinntao/Real-ESRGAN/releases/tags/v0.2.5.0',
      releasesListUrl: 'https://api.github.com/repos/xinntao/Real-ESRGAN/releases?per_page=20',
      assetPattern: /realesrgan-ncnn-vulkan.*(ubuntu|linux)\.zip$/i,
    },
  };
}

/** Known built-in Real-ESRGAN scale capabilities for validation even prior to disk lookup. */
export const KNOWN_REALESRGAN_MODEL_SCALES: Readonly<Record<string, readonly number[]>> = {
  'realesr-animevideov3': [2, 3, 4],
  'realesrgan-x4plus': [4],
  'realesrgan-x4plus-anime': [4],
  'realesrnet-x4plus': [4],
};

/* -------------------------------------------------------------------------- */
/* Directory & Binary Discovery Helpers                                       */
/* -------------------------------------------------------------------------- */

function getEnv(options?: ToolResolveOptions): NodeJS.ProcessEnv {
  return options?.env ?? process.env;
}

function getPlatform(options?: ToolResolveOptions): NodeJS.Platform {
  return options?.platform ?? process.platform;
}

/**
 * Resolve the portable Frame-Gen Studio tools directory.
 * Priority: explicit `options.toolsDir` -> `FRAMEGEN_TOOLS_DIR` -> OS default:
 * - `win32`: `%LOCALAPPDATA%\frame-gen-studio\tools`
 * - `darwin`: `~/Library/Application Support/frame-gen-studio/tools`
 * - `linux`: `$XDG_DATA_HOME/frame-gen-studio/tools` or `~/.local/share/frame-gen-studio/tools`
 */
export function resolveToolsDir(options?: ToolResolveOptions): string {
  if (options?.toolsDir && options.toolsDir.trim().length > 0) {
    return path.resolve(options.toolsDir.trim());
  }
  const env = getEnv(options);
  if (env.FRAMEGEN_TOOLS_DIR && env.FRAMEGEN_TOOLS_DIR.trim().length > 0) {
    return path.resolve(env.FRAMEGEN_TOOLS_DIR.trim());
  }
  const platform = getPlatform(options);
  const allowUserConfig =
    options?.env === undefined || Boolean(options.env.FRAMEGEN_CONFIG_PATH?.trim());
  if (allowUserConfig) {
    const fromCfg = readStudioUserConfig({ env, platform }).toolsDir;
    if (fromCfg) {
      return path.resolve(fromCfg);
    }
  }
  if (platform === 'win32') {
    const localAppData =
      env.LOCALAPPDATA && env.LOCALAPPDATA.trim().length > 0
        ? env.LOCALAPPDATA.trim()
        : path.join(os.homedir(), 'AppData', 'Local');
    return path.join(localAppData, 'frame-gen-studio', 'tools');
  }
  const homeDir = env.HOME && env.HOME.trim().length > 0 ? env.HOME.trim() : os.homedir();
  if (platform === 'darwin') {
    return path.join(homeDir, 'Library', 'Application Support', 'frame-gen-studio', 'tools');
  }
  const xdgDataHome =
    env.XDG_DATA_HOME && env.XDG_DATA_HOME.trim().length > 0
      ? env.XDG_DATA_HOME.trim()
      : path.join(homeDir, '.local', 'share');
  return path.join(xdgDataHome, 'frame-gen-studio', 'tools');
}

function isFile(filePath: string): boolean {
  try {
    return statSync(filePath).isFile();
  } catch {
    return false;
  }
}

function isDirectory(dirPath: string): boolean {
  try {
    return statSync(dirPath).isDirectory();
  } catch {
    return false;
  }
}

/**
 * Recursively find all files matching `predicate` under `rootDir` up to `maxDepth`.
 */
function findFilesRecursive(
  rootDir: string,
  predicate: (entryName: string, fullPath: string) => boolean,
  maxDepth = 8,
): string[] {
  const results: string[] = [];
  if (!isDirectory(rootDir)) {
    return results;
  }

  const walk = (dir: string, depth: number): void => {
    if (depth > maxDepth) return;
    let entries;
    try {
      entries = readdirSync(dir, { withFileTypes: true });
    } catch {
      return;
    }
    entries.sort((a, b) => a.name.localeCompare(b.name));
    for (const entry of entries) {
      const fullPath = path.join(dir, entry.name);
      if (entry.isDirectory()) {
        if (entry.name === 'node_modules' || entry.name === '.git') {
          continue;
        }
        walk(fullPath, depth + 1);
      } else if (entry.isFile() && predicate(entry.name, fullPath)) {
        results.push(fullPath);
      }
    }
  };

  walk(rootDir, 0);
  return results;
}

/**
 * Check whether a directory is a valid RIFE ncnn model directory containing both
 * `flownet.param` and `flownet.bin`.
 */
export function isValidRifeModelDir(dirPath: string): boolean {
  return (
    isDirectory(dirPath) &&
    isFile(path.join(dirPath, 'flownet.param')) &&
    isFile(path.join(dirPath, 'flownet.bin'))
  );
}

/**
 * Discover all valid RIFE model subdirectories relative to a RIFE executable's folder.
 * Handles both direct sibling model directories and nested model folders (up to depth 3).
 */
export function discoverRifeModelsNearBinary(binaryPath: string): Record<string, string> {
  const rootDir = path.dirname(path.resolve(binaryPath));
  const models: Record<string, string> = {};
  if (!isDirectory(rootDir)) {
    return models;
  }

  const walk = (dir: string, depth: number): void => {
    if (depth > 3) return;
    let entries;
    try {
      entries = readdirSync(dir, { withFileTypes: true });
    } catch {
      return;
    }
    entries.sort((a, b) => a.name.localeCompare(b.name));
    for (const entry of entries) {
      if (!entry.isDirectory()) continue;
      const fullPath = path.join(dir, entry.name);
      if (isValidRifeModelDir(fullPath)) {
        if (!models[entry.name]) {
          models[entry.name] = fullPath;
        }
      } else {
        walk(fullPath, depth + 1);
      }
    }
  };

  walk(rootDir, 0);
  return models;
}

/**
 * Returns true if the requested RIFE model requires the TNTwise `rife-ncnn-vulkan` build
 * (e.g. `rife-v4.25`, `rife-v4.25-lite`, `rife-v4.25-heavy`, `rife-v4.26`, `rife-v4.26-large`,
 * or any v4.7+ model relying on the `MemoryData` ncnn operator absent in upstream nihui `20221029`).
 */
export function isTntwiseRequiredModel(modelName: string): boolean {
  const trimmed = modelName.trim();
  const match = /^rife-v(\d+)\.(\d+)(?:[-_].*)?$/i.exec(trimmed);
  if (!match) {
    return false;
  }
  const major = Number(match[1]);
  const minor = Number(match[2]);
  return major > 4 || (major === 4 && minor > 6);
}

function classifyRifeEngine(binaryPath: string, models: Record<string, string>): RifeEngineId {
  const normalized = binaryPath.replace(/\\/g, '/').toLowerCase();
  if (normalized.includes('nihui') || normalized.includes('20221029')) {
    return 'nihui';
  }
  if (
    normalized.includes('tntwise') ||
    normalized.includes('refs/heads') ||
    normalized.includes('master-windows') ||
    normalized.includes('master-ubuntu') ||
    normalized.includes('master-macos') ||
    normalized.includes('master-linux')
  ) {
    return 'tntwise';
  }
  if (Object.keys(models).some((name) => isTntwiseRequiredModel(name))) {
    return 'tntwise';
  }
  return 'custom';
}

function matchesBinaryName(entryName: string, baseName: string, platform: NodeJS.Platform): boolean {
  const lower = entryName.toLowerCase();
  const baseLower = baseName.toLowerCase();
  if (platform === 'win32') {
    return lower === `${baseLower}.exe`;
  }
  return lower === baseLower;
}

/**
 * Recursively discover all `rife-ncnn-vulkan` installations (including TNTwise's 3-level
 * `rife-ncnn-vulkan-refs/heads/master-windows/` archive nesting) and their valid model folders.
 */
export function discoverRifeInstallations(options?: ToolResolveOptions): RifeInstallation[] {
  const env = getEnv(options);
  const platform = getPlatform(options);
  const installations: RifeInstallation[] = [];

  if (env.RIFE_NCNN_BIN && env.RIFE_NCNN_BIN.trim().length > 0) {
    const binPath = path.resolve(env.RIFE_NCNN_BIN.trim());
    if (isFile(binPath)) {
      const models = discoverRifeModelsNearBinary(binPath);
      installations.push({
        engine: classifyRifeEngine(binPath, models),
        binaryPath: binPath,
        rootDir: path.dirname(binPath),
        models,
        source: 'env',
      });
    }
    return installations;
  }

  const toolsDir = resolveToolsDir(options);
  const foundBinaries = findFilesRecursive(
    toolsDir,
    (name) => matchesBinaryName(name, 'rife-ncnn-vulkan', platform),
    8,
  );

  for (const binaryPath of foundBinaries) {
    const models = discoverRifeModelsNearBinary(binaryPath);
    installations.push({
      engine: classifyRifeEngine(binaryPath, models),
      binaryPath,
      rootDir: path.dirname(binaryPath),
      models,
      source: 'tools-dir',
    });
  }

  return installations;
}

/**
 * Enumerate all distinct RIFE model names available across installed RIFE binaries.
 */
export function listAvailableRifeModels(options?: ToolResolveOptions): string[] {
  const installations = discoverRifeInstallations(options);
  const available = new Set<string>();
  for (const inst of installations) {
    for (const modelName of Object.keys(inst.models)) {
      if (isTntwiseRequiredModel(modelName) && inst.engine === 'nihui') {
        continue;
      }
      available.add(modelName);
    }
  }
  return Array.from(available).sort();
}

/**
 * Resolve the appropriate RIFE binary and model directory for the requested `model`.
 *
 * Routing rules:
 * - `rife-v4.25*`, `rife-v4.26*` (and any v4.7+ model) route strictly to the TNTwise binary.
 * - `rife-v4.6` (and legacy v4.6 or earlier models) prefer nihui if installed, seamlessly falling
 *   back to TNTwise (or a custom/env override binary).
 * - Honors `RIFE_NCNN_BIN` and `FRAMEGEN_TOOLS_DIR` environment overrides with actionable errors.
 */
export function resolveRifeTool(
  model: string,
  options?: ToolResolveOptions & { preferredEngine?: 'nihui' | 'tntwise' },
): ResolvedRifeTool {
  const modelName = model.trim();
  if (modelName.length === 0) {
    throw new Error('RIFE model name must be a non-empty string');
  }

  const env = getEnv(options);
  const toolsDir = resolveToolsDir(options);
  const requiresTntwise = isTntwiseRequiredModel(modelName);

  // Explicit RIFE_NCNN_BIN override path
  if (env.RIFE_NCNN_BIN && env.RIFE_NCNN_BIN.trim().length > 0) {
    const binPath = path.resolve(env.RIFE_NCNN_BIN.trim());
    if (!isFile(binPath)) {
      throw new Error(
        `RIFE_NCNN_BIN points to a missing binary: "${binPath}". Verify the path or unset RIFE_NCNN_BIN.`,
      );
    }
    const models = discoverRifeModelsNearBinary(binPath);
    const engine = classifyRifeEngine(binPath, models);
    if (requiresTntwise && engine === 'nihui') {
      throw new Error(
        `Model "${modelName}" requires the TNTwise rife-ncnn-vulkan binary (MemoryData operator), ` +
          `but RIFE_NCNN_BIN points to a nihui build ("${binPath}").`,
      );
    }
    const directModelDir = isValidRifeModelDir(modelName) ? path.resolve(modelName) : undefined;
    const modelDir = models[modelName] ?? directModelDir;
    if (!modelDir) {
      const available = Object.keys(models).sort();
      throw new Error(
        `RIFE model "${modelName}" not found next to RIFE_NCNN_BIN ("${binPath}"). ` +
          `Available models: ${available.length > 0 ? available.join(', ') : '(none)'}.`,
      );
    }
    return {
      engine,
      binaryPath: binPath,
      modelName: path.basename(modelDir),
      modelDir,
    };
  }

  const installations = discoverRifeInstallations(options);
  if (installations.length === 0) {
    throw new Error(
      `No rife-ncnn-vulkan binary found in "${toolsDir}". ` +
        `Run "pnpm studio framegen setup --engine ${requiresTntwise ? 'tntwise' : 'all'}" or set RIFE_NCNN_BIN.`,
    );
  }

  if (requiresTntwise) {
    const tntInstall = installations.find(
      (inst) => inst.engine === 'tntwise' && Boolean(inst.models[modelName]),
    );
    if (tntInstall) {
      return {
        engine: tntInstall.engine,
        binaryPath: tntInstall.binaryPath,
        modelName,
        modelDir: tntInstall.models[modelName],
      };
    }

    const hasTntwiseBinary = installations.some((inst) => inst.engine === 'tntwise');
    const availableModels = listAvailableRifeModels(options);
    if (!hasTntwiseBinary) {
      throw new Error(
        `Model "${modelName}" requires the TNTwise rife-ncnn-vulkan build, which is not installed in "${toolsDir}". ` +
          `Install it via "pnpm studio framegen setup --engine tntwise". ` +
          `Currently available models: ${availableModels.length > 0 ? availableModels.join(', ') : '(none)'}.`,
      );
    }
    throw new Error(
      `Model "${modelName}" (requires TNTwise) was not found among valid model directories (flownet.param + flownet.bin) in "${toolsDir}". ` +
        `Available models: ${availableModels.length > 0 ? availableModels.join(', ') : '(none)'}.`,
    );
  }

  // Non-TNTwise-exclusive models (e.g. rife-v4.6, rife-v4, rife-anime)
  const preferenceOrder: RifeEngineId[] =
    options?.preferredEngine === 'tntwise'
      ? ['tntwise', 'nihui', 'custom']
      : ['nihui', 'tntwise', 'custom'];

  for (const engine of preferenceOrder) {
    const match = installations.find(
      (inst) => inst.engine === engine && Boolean(inst.models[modelName]),
    );
    if (match) {
      return {
        engine: match.engine,
        binaryPath: match.binaryPath,
        modelName,
        modelDir: match.models[modelName],
      };
    }
  }

  const availableModels = listAvailableRifeModels(options);
  throw new Error(
    `RIFE model "${modelName}" not found in "${toolsDir}". ` +
      `Available models: ${availableModels.length > 0 ? availableModels.join(', ') : '(none)'}. ` +
      `Run "pnpm studio framegen setup --engine all" to download bundled models.`,
  );
}

/* -------------------------------------------------------------------------- */
/* Real-ESRGAN Discovery & Model/Scale Validation                             */
/* -------------------------------------------------------------------------- */

/**
 * Scan a Real-ESRGAN `models/` directory and infer supported scales from `.param`/`.bin` pairs.
 * - `realesr-animevideov3-x2.param` + `.bin` -> `realesr-animevideov3` supports scale 2 (similarly x3, x4).
 * - `realesrgan-x4plus.param` + `.bin` -> `realesrgan-x4plus` supports scale 4 only.
 */
export function discoverRealEsrganModels(modelsDir: string): Record<string, RealEsrganModelInfo> {
  const scaleSets = new Map<string, Set<number>>();
  if (!isDirectory(modelsDir)) {
    return {};
  }

  let entries;
  try {
    entries = readdirSync(modelsDir, { withFileTypes: true });
  } catch {
    return {};
  }

  for (const entry of entries) {
    if (!entry.isFile() || !entry.name.toLowerCase().endsWith('.param')) {
      continue;
    }
    const stem = entry.name.slice(0, -'.param'.length);
    const binPath = path.join(modelsDir, `${stem}.bin`);
    if (!isFile(binPath)) {
      continue;
    }

    const multiScaleMatch = /^(.+)-x([234])$/i.exec(stem);
    if (multiScaleMatch) {
      const baseName = multiScaleMatch[1];
      const scale = Number(multiScaleMatch[2]);
      const set = scaleSets.get(baseName) ?? new Set<number>();
      set.add(scale);
      scaleSets.set(baseName, set);
      continue;
    }

    const set = scaleSets.get(stem) ?? new Set<number>();
    const known = KNOWN_REALESRGAN_MODEL_SCALES[stem.toLowerCase()];
    if (known) {
      for (const s of known) set.add(s);
    } else if (/x2/i.test(stem)) {
      set.add(2);
    } else if (/x3/i.test(stem)) {
      set.add(3);
    } else {
      set.add(4);
    }
    scaleSets.set(stem, set);
  }

  const models: Record<string, RealEsrganModelInfo> = {};
  for (const [name, scales] of Array.from(scaleSets.entries()).sort(([a], [b]) =>
    a.localeCompare(b),
  )) {
    models[name] = {
      name,
      supportedScales: Array.from(scales).sort((a, b) => a - b),
    };
  }
  return models;
}

/**
 * Return the default bundled Real-ESRGAN model for a given scale (`2` -> `realesr-animevideov3`,
 * `4` -> `realesrgan-x4plus`).
 */
export function getDefaultRealEsrganModel(scale: UpscaleScale): string {
  if (scale === 2) {
    return 'realesr-animevideov3';
  }
  if (scale === 4) {
    return 'realesrgan-x4plus';
  }
  throw new RangeError(`Unsupported upscale scale "${String(scale)}". Must be 2 or 4.`);
}

/**
 * Validate that a Real-ESRGAN model name is compatible with the requested upscale scale (`2 | 4`).
 * Rejects x4-only models (such as `realesrgan-x4plus` and `realesrgan-x4plus-anime`) when `scale === 2`.
 */
export function validateRealEsrganModelScale(
  model: string,
  scale: number,
  discoveredModels?: Record<string, RealEsrganModelInfo>,
): void {
  if (scale !== 2 && scale !== 4) {
    throw new RangeError(`Unsupported Real-ESRGAN scale "${String(scale)}". Supported scales are 2 or 4.`);
  }
  const modelName = model.trim();
  if (modelName.length === 0) {
    throw new Error('Real-ESRGAN model name must be a non-empty string');
  }

  if (discoveredModels && Object.keys(discoveredModels).length > 0) {
    const info = discoveredModels[modelName];
    if (!info) {
      const available = Object.keys(discoveredModels).sort().join(', ');
      throw new Error(
        `Real-ESRGAN model "${modelName}" is not installed. Available models: ${available}.`,
      );
    }
    if (!info.supportedScales.includes(scale)) {
      const compatible = Object.values(discoveredModels)
        .filter((entry) => entry.supportedScales.includes(scale))
        .map((entry) => entry.name)
        .sort();
      throw new Error(
        `Real-ESRGAN model "${modelName}" supports scale(s) [${info.supportedScales.join(', ')}] and is incompatible with scale=${scale}.` +
          (compatible.length > 0 ? ` Compatible ${scale}x models: ${compatible.join(', ')}.` : ''),
      );
    }
    return;
  }

  const lower = modelName.toLowerCase();
  const knownScales = KNOWN_REALESRGAN_MODEL_SCALES[lower];
  if (knownScales) {
    if (!knownScales.includes(scale)) {
      throw new Error(
        `Real-ESRGAN model "${modelName}" only supports ${knownScales.join('/')}x upscaling and cannot be used with scale=${scale}. ` +
          (scale === 2 ? 'Use "realesr-animevideov3" for 2x upscaling.' : ''),
      );
    }
    return;
  }

  if (scale === 2 && /x4/i.test(modelName)) {
    throw new Error(
      `Real-ESRGAN model "${modelName}" is a 4x-only model and cannot be used with scale=2. Use "realesr-animevideov3" for 2x upscaling.`,
    );
  }
}

function findRealEsrganModelsDir(binaryPath: string): string {
  const rootDir = path.dirname(path.resolve(binaryPath));
  const siblingModels = path.join(rootDir, 'models');
  if (isDirectory(siblingModels)) {
    return siblingModels;
  }
  const paramFiles = findFilesRecursive(rootDir, (name) => name.toLowerCase().endsWith('.param'), 4);
  if (paramFiles.length > 0) {
    return path.dirname(paramFiles[0]);
  }
  return siblingModels;
}

/**
 * Discover installed `realesrgan-ncnn-vulkan` binary and bundled models.
 */
export function discoverRealEsrganInstallation(
  options?: ToolResolveOptions,
): RealEsrganInstallation | undefined {
  const env = getEnv(options);
  const platform = getPlatform(options);

  if (env.REALESRGAN_BIN && env.REALESRGAN_BIN.trim().length > 0) {
    const binaryPath = path.resolve(env.REALESRGAN_BIN.trim());
    if (!isFile(binaryPath)) {
      return undefined;
    }
    const modelsDir = findRealEsrganModelsDir(binaryPath);
    return {
      binaryPath,
      rootDir: path.dirname(binaryPath),
      modelsDir,
      models: discoverRealEsrganModels(modelsDir),
      source: 'env',
    };
  }

  const toolsDir = resolveToolsDir(options);
  const binaries = findFilesRecursive(
    toolsDir,
    (name) => matchesBinaryName(name, 'realesrgan-ncnn-vulkan', platform),
    8,
  );
  if (binaries.length === 0) {
    return undefined;
  }

  const binaryPath = binaries[0];
  const modelsDir = findRealEsrganModelsDir(binaryPath);
  return {
    binaryPath,
    rootDir: path.dirname(binaryPath),
    modelsDir,
    models: discoverRealEsrganModels(modelsDir),
    source: 'tools-dir',
  };
}

/**
 * Resolve `realesrgan-ncnn-vulkan`, select default model if omitted, and validate model/scale compatibility.
 */
export function resolveRealEsrganTool(
  scale: UpscaleScale,
  model?: string,
  options?: ToolResolveOptions,
): ResolvedRealEsrganTool {
  if (scale !== 2 && scale !== 4) {
    throw new RangeError(`Unsupported Real-ESRGAN scale "${String(scale)}". Must be 2 or 4.`);
  }

  const env = getEnv(options);
  const toolsDir = resolveToolsDir(options);

  if (env.REALESRGAN_BIN && env.REALESRGAN_BIN.trim().length > 0) {
    const binPath = path.resolve(env.REALESRGAN_BIN.trim());
    if (!isFile(binPath)) {
      throw new Error(
        `REALESRGAN_BIN points to a missing binary: "${binPath}". Verify the path or unset REALESRGAN_BIN.`,
      );
    }
  }

  const installation = discoverRealEsrganInstallation(options);
  if (!installation) {
    throw new Error(
      `No realesrgan-ncnn-vulkan binary found in "${toolsDir}". ` +
        `Run "pnpm studio framegen setup --engine all --with-upscaler" or set REALESRGAN_BIN.`,
    );
  }

  if (Object.keys(installation.models).length === 0) {
    throw new Error(
      `Found realesrgan-ncnn-vulkan at "${installation.binaryPath}", but no valid model pairs (.param + .bin) ` +
        `were discovered in "${installation.modelsDir}". Reinstall via "pnpm studio framegen setup --engine all --with-upscaler --force".`,
    );
  }

  let selectedModel = model?.trim();
  if (!selectedModel) {
    const preferred = getDefaultRealEsrganModel(scale);
    if (installation.models[preferred]?.supportedScales.includes(scale)) {
      selectedModel = preferred;
    } else {
      const fallback = Object.values(installation.models).find((entry) =>
        entry.supportedScales.includes(scale),
      );
      selectedModel = fallback?.name ?? preferred;
    }
  }

  validateRealEsrganModelScale(selectedModel, scale, installation.models);
  const modelInfo = installation.models[selectedModel];

  return {
    binaryPath: installation.binaryPath,
    modelsDir: installation.modelsDir,
    modelName: selectedModel,
    scale,
    supportedScales: modelInfo ? modelInfo.supportedScales : [scale],
  };
}

/* -------------------------------------------------------------------------- */
/* Vulkan GPU Detection & Output Parsing                                      */
/* -------------------------------------------------------------------------- */

/**
 * Parse `vulkaninfo --summary` stdout into structured GPU device records (e.g. AMD Radeon RX 9070 XT).
 */
export function parseVulkanInfoSummary(output: string): VulkanGpuProbeResult {
  const lines = output.split(/\r?\n/);
  let vulkanInstanceVersion: string | undefined;
  const devices: VulkanGpuDevice[] = [];
  let current: VulkanGpuDevice | undefined;

  for (const rawLine of lines) {
    const line = rawLine.trim();
    const instanceMatch = /^Vulkan Instance Version:\s*(.+)$/i.exec(line);
    if (instanceMatch) {
      vulkanInstanceVersion = instanceMatch[1].trim();
      continue;
    }

    const gpuHeaderMatch = /^GPU(\d+)\s*:?$/i.exec(line);
    if (gpuHeaderMatch) {
      current = { index: Number(gpuHeaderMatch[1]), name: '' };
      devices.push(current);
      continue;
    }

    if (!current) continue;

    const kvMatch = /^([A-Za-z0-9_]+)\s*=\s*(.+)$/.exec(line);
    if (!kvMatch) continue;
    const key = kvMatch[1];
    const value = kvMatch[2].trim();

    switch (key) {
      case 'deviceName':
        current.name = value;
        break;
      case 'deviceType':
        current.deviceType = value;
        break;
      case 'vendorID':
        current.vendorId = value;
        break;
      case 'deviceID':
        current.deviceId = value;
        break;
      case 'apiVersion':
        current.apiVersion = value;
        break;
      case 'driverVersion':
        current.driverVersion = value;
        break;
      case 'driverInfo':
        current.driverInfo = value;
        break;
      default:
        break;
    }
  }

  const validDevices = devices.filter((d) => d.name.length > 0);
  return {
    available: validDevices.length > 0,
    vulkanInstanceVersion,
    devices: validDevices,
    primaryGpu: validDevices[0],
    reason: validDevices.length === 0 ? 'No Vulkan GPU devices reported by vulkaninfo' : undefined,
  };
}

/**
 * Parse ncnn GPU probe output lines, e.g.:
 * `[0 AMD Radeon RX 9070 XT] queueC=1[8] queueG=0[8] queueT=2[1] fp16-p/s/a=1/1/1 int8-p/s/a=1/1/1 subgroup=64`
 */
export function parseNcnnGpuList(output: string): VulkanGpuDevice[] {
  const devices: VulkanGpuDevice[] = [];
  const lineRegex = /\[(\d+)\s+([^\]]+)\]([^\r\n]*)/g;
  let match: RegExpExecArray | null;

  while ((match = lineRegex.exec(output)) !== null) {
    const index = Number(match[1]);
    const name = match[2].trim();
    const rest = match[3] ?? '';
    if (!name) continue;

    const subgroupMatch = /subgroup=(\d+)/i.exec(rest);
    const fp16Match = /fp16-[^=]+=(\d+\/\d+\/\d+)/i.exec(rest);

    const existing = devices.find((d) => d.index === index);
    if (existing) {
      if (subgroupMatch) existing.subgroupSize = Number(subgroupMatch[1]);
      if (fp16Match) existing.fp16Supported = fp16Match[1].includes('1');
      continue;
    }

    devices.push({
      index,
      name,
      subgroupSize: subgroupMatch ? Number(subgroupMatch[1]) : undefined,
      fp16Supported: fp16Match ? fp16Match[1].includes('1') : undefined,
    });
  }

  return devices.sort((a, b) => a.index - b.index);
}

export interface ProbeVulkanGpuOptions extends ToolResolveOptions {
  execRunner?: ExecRunner;
}

/**
 * Probe local Vulkan GPU devices via `vulkaninfo --summary` and/or TNTwise `rife-ncnn-vulkan -l`.
 */
export async function probeVulkanGpu(
  options?: ProbeVulkanGpuOptions,
): Promise<VulkanGpuProbeResult> {
  const execRunner = options?.execRunner ?? defaultExecRunner;
  const env = getEnv(options);

  let vulkanResult: VulkanGpuProbeResult | undefined;
  try {
    const res = await execRunner('vulkaninfo', ['--summary'], { env, timeoutMs: 10_000 });
    const combined = `${res.stdout}\n${res.stderr}`;
    const parsed = parseVulkanInfoSummary(combined);
    if (parsed.available) {
      vulkanResult = parsed;
    }
  } catch {
    // Fall through to ncnn -l probe
  }

  let ncnnDevices: VulkanGpuDevice[] = [];
  const installations = discoverRifeInstallations(options);
  const tntInstall = installations.find((inst) => inst.engine === 'tntwise');
  if (tntInstall) {
    try {
      const res = await execRunner(tntInstall.binaryPath, ['-l'], { env, timeoutMs: 10_000 });
      ncnnDevices = parseNcnnGpuList(`${res.stdout}\n${res.stderr}`);
    } catch {
      // Ignore ncnn probe failure
    }
  }

  if (vulkanResult && vulkanResult.devices.length > 0) {
    // Merge ncnn subgroup/fp16 details into vulkaninfo entries by index
    for (const ncnn of ncnnDevices) {
      const target = vulkanResult.devices.find((d) => d.index === ncnn.index);
      if (target) {
        if (ncnn.subgroupSize !== undefined) target.subgroupSize = ncnn.subgroupSize;
        if (ncnn.fp16Supported !== undefined) target.fp16Supported = ncnn.fp16Supported;
      }
    }
    return vulkanResult;
  }

  if (ncnnDevices.length > 0) {
    return {
      available: true,
      devices: ncnnDevices,
      primaryGpu: ncnnDevices[0],
    };
  }

  return {
    available: false,
    devices: [],
    reason: 'Unable to detect Vulkan GPU via vulkaninfo or rife-ncnn-vulkan -l',
  };
}

/* -------------------------------------------------------------------------- */
/* GitHub Releases Portable Installer                                         */
/* -------------------------------------------------------------------------- */

interface GitHubReleaseAsset {
  name: string;
  browser_download_url: string;
}

interface GitHubReleaseResponse {
  tag_name?: string;
  assets?: GitHubReleaseAsset[];
}

async function defaultExtractZip(
  zipPath: string,
  destDir: string,
  execRunner: ExecRunner,
  platform: NodeJS.Platform,
): Promise<void> {
  await mkdir(destDir, { recursive: true });
  if (platform === 'win32') {
    const res = await execRunner('powershell', [
      '-NoProfile',
      '-NonInteractive',
      '-Command',
      `Expand-Archive -LiteralPath '${zipPath.replace(/'/g, "''")}' -DestinationPath '${destDir.replace(/'/g, "''")}' -Force`,
    ]);
    if (res.exitCode !== 0) {
      throw new Error(`Failed to extract archive "${zipPath}": ${res.stderr || res.stdout}`);
    }
    return;
  }

  const res = await execRunner('unzip', ['-o', zipPath, '-d', destDir]);
  if (res.exitCode !== 0) {
    throw new Error(`Failed to extract archive "${zipPath}": ${res.stderr || res.stdout}`);
  }
}

async function queryGitHubReleaseAsset(
  spec: PlatformToolDownloadItem,
  fetchFn: typeof fetch,
  githubHeaders: Record<string, string>,
): Promise<{ release: GitHubReleaseResponse; asset: GitHubReleaseAsset } | undefined> {
  const metaResponse = await fetchFn(spec.apiUrl, { headers: githubHeaders });
  if (metaResponse.ok) {
    const primary = (await metaResponse.json()) as GitHubReleaseResponse;
    const primaryAssets = Array.isArray(primary.assets) ? primary.assets : [];
    const primaryMatch = primaryAssets.find((entry) => spec.assetPattern.test(entry.name));
    if (primaryMatch) {
      return { release: primary, asset: primaryMatch };
    }
  } else if (metaResponse.status !== 404) {
    throw new Error(
      `Failed to query GitHub release for ${spec.component} (${spec.apiUrl}): HTTP ${metaResponse.status}`,
    );
  }

  // Fallback to scanning recent releases if primary endpoint lacked a matching platform zip asset
  const listResponse = await fetchFn(spec.releasesListUrl, { headers: githubHeaders });
  if (!listResponse.ok) {
    throw new Error(
      `Failed to query GitHub releases list for ${spec.component} (${spec.releasesListUrl}): HTTP ${listResponse.status}`,
    );
  }
  const releasesList = (await listResponse.json()) as GitHubReleaseResponse[];
  if (Array.isArray(releasesList)) {
    for (const candidate of releasesList) {
      const candidateAssets = Array.isArray(candidate.assets) ? candidate.assets : [];
      const match = candidateAssets.find((entry) => spec.assetPattern.test(entry.name));
      if (match) {
        return { release: candidate, asset: match };
      }
    }
  }
  return undefined;
}

async function ensureExtractedBinaryPermissions(
  installDir: string,
  component: ToolComponentId,
  platform: SupportedToolPlatform,
): Promise<void> {
  if (platform === 'win32') {
    return;
  }
  const baseName = component === 'realesrgan' ? 'realesrgan-ncnn-vulkan' : 'rife-ncnn-vulkan';
  const binaries = findFilesRecursive(
    installDir,
    (name) => matchesBinaryName(name, baseName, platform),
    8,
  );
  for (const binPath of binaries) {
    await chmod(binPath, 0o755);
  }
}

async function downloadAndExtractRelease(
  component: ToolComponentId,
  toolsDir: string,
  options: SetupToolsOptions,
): Promise<{ releaseTag: string; assetName: string; installDir: string }> {
  const platform = normalizeToolPlatform(getPlatform(options));
  const platformDownloads = getPlatformToolDownloads(platform);
  const spec = platformDownloads[component];
  const fetchFn = options.fetchFn ?? fetch;
  const execRunner = options.execRunner ?? defaultExecRunner;
  const installDir = path.join(toolsDir, spec.subdir);

  options.onProgress?.(`Querying GitHub release metadata for ${component} (${platform})...`);
  const githubHeaders = {
    Accept: 'application/vnd.github+json',
    'User-Agent': 'frame-gen-studio',
  };

  let resolved = await queryGitHubReleaseAsset(spec, fetchFn, githubHeaders);

  if (!resolved && spec.fallbackComponent) {
    const fallbackSpec = platformDownloads[spec.fallbackComponent];
    options.onProgress?.(
      `No ${platform} zip asset found for ${component}; falling back to ${fallbackSpec.component} (${platform})...`,
    );
    resolved = await queryGitHubReleaseAsset(fallbackSpec, fetchFn, githubHeaders);
  }

  if (!resolved) {
    throw new Error(
      `No matching ${platform} zip asset found for ${component} in GitHub releases.`,
    );
  }

  const { release, asset } = resolved;

  await mkdir(toolsDir, { recursive: true });
  const tempZip = path.join(toolsDir, `.download-${component}-${Date.now()}.zip`);

  try {
    options.onProgress?.(`Downloading ${component} (${asset.name})...`);
    const downloadResp = await fetchFn(asset.browser_download_url, {
      headers: { 'User-Agent': 'frame-gen-studio' },
    });
    if (!downloadResp.ok) {
      throw new Error(
        `Failed to download ${component} asset "${asset.name}": HTTP ${downloadResp.status}`,
      );
    }
    const bytes = Buffer.from(await downloadResp.arrayBuffer());
    await writeFile(tempZip, bytes);

    if (options.force && existsSync(installDir)) {
      await rm(installDir, { recursive: true, force: true });
    }
    await mkdir(installDir, { recursive: true });

    options.onProgress?.(`Extracting ${component} into ${installDir}...`);
    if (options.extractZip) {
      await options.extractZip(tempZip, installDir);
    } else {
      await defaultExtractZip(tempZip, installDir, execRunner, platform);
    }

    if (platformDownloads.needsChmod) {
      await ensureExtractedBinaryPermissions(installDir, component, platform);
    }
  } finally {
    if (existsSync(tempZip)) {
      await rm(tempZip, { force: true });
    }
  }

  return {
    releaseTag: release.tag_name ?? 'latest',
    assetName: asset.name,
    installDir,
  };
}

/**
 * Download and install portable Vulkan RIFE (`nihui`, `tntwise`, or `all`) and optional
 * Real-ESRGAN binaries into the platform tools directory (or `toolsDir`).
 */
export async function setupTools(options: SetupToolsOptions): Promise<SetupToolsResult> {
  const platform = normalizeToolPlatform(getPlatform(options));
  const platformDownloads = getPlatformToolDownloads(platform);
  const toolsDir = resolveToolsDir(options);
  await mkdir(toolsDir, { recursive: true });

  const requestedEngines: Array<'nihui' | 'tntwise'> =
    options.engine === 'all' ? ['nihui', 'tntwise'] : [options.engine];
  const components: SetupToolComponentResult[] = [];

  for (const engine of requestedEngines) {
    const installDir = path.join(toolsDir, platformDownloads[engine].subdir);
    const existing = discoverRifeInstallations({
      toolsDir: installDir,
      env: {},
      platform,
    }).find((inst) => Object.keys(inst.models).length > 0);

    if (existing && !options.force) {
      components.push({
        component: engine,
        skipped: true,
        installDir,
        binaryPath: existing.binaryPath,
        models: Object.keys(existing.models).sort(),
      });
      continue;
    }

    const dl = await downloadAndExtractRelease(engine, toolsDir, options);
    const installed = discoverRifeInstallations({
      toolsDir: installDir,
      env: {},
      platform,
    }).find((inst) => Object.keys(inst.models).length > 0);

    if (!installed) {
      throw new Error(
        `Extracted ${engine} archive into "${installDir}" but could not locate ${platformDownloads.rifeBinaryName} binary with valid models (flownet.param + flownet.bin).`,
      );
    }

    components.push({
      component: engine,
      skipped: false,
      installDir,
      binaryPath: installed.binaryPath,
      models: Object.keys(installed.models).sort(),
      releaseTag: dl.releaseTag,
      assetName: dl.assetName,
    });
  }

  if (options.withUpscaler) {
    const installDir = path.join(toolsDir, platformDownloads.realesrgan.subdir);
    const existing = discoverRealEsrganInstallation({
      toolsDir: installDir,
      env: {},
      platform,
    });

    if (existing && Object.keys(existing.models).length > 0 && !options.force) {
      components.push({
        component: 'realesrgan',
        skipped: true,
        installDir,
        binaryPath: existing.binaryPath,
        models: Object.keys(existing.models).sort(),
      });
    } else {
      const dl = await downloadAndExtractRelease('realesrgan', toolsDir, options);
      const installed = discoverRealEsrganInstallation({
        toolsDir: installDir,
        env: {},
        platform,
      });
      if (!installed) {
        throw new Error(
          `Extracted realesrgan archive into "${installDir}" but could not locate ${platformDownloads.realesrganBinaryName} binary.`,
        );
      }
      components.push({
        component: 'realesrgan',
        skipped: false,
        installDir,
        binaryPath: installed.binaryPath,
        models: Object.keys(installed.models).sort(),
        releaseTag: dl.releaseTag,
        assetName: dl.assetName,
      });
    }
  }

  const gpu = await probeVulkanGpu({
    toolsDir,
    env: options.env,
    platform,
    execRunner: options.execRunner,
  });

  return {
    toolsDir,
    components,
    gpu,
  };
}
