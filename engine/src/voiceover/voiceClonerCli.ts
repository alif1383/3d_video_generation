import { randomBytes } from 'node:crypto';
import * as fs from 'node:fs';
import { cp, mkdir, rm } from 'node:fs/promises';
import * as os from 'node:os';
import * as path from 'node:path';
import { computeProjectDurationSec, computeShotTimeline } from '../core/schema.js';
import type {
  AudioTrack,
  ExternalAudioTrack,
  ProjectManifest,
  SubtitleCue,
  VoiceoverLineSpec,
} from '../core/types.js';
import { readStudioUserConfig, writeStudioUserConfig } from '../core/userConfig.js';
import { defaultExecRunner, type ExecRunner } from '../framegen/toolManager.js';
import {
  buildRuntimeEnv,
  createCurlDownloadRunner,
  resolveVideoGenRuntimePaths,
  type DownloadRunner,
} from '../videogen/runtimeManager.js';
import {
  validateVoiceoverTiming,
  type VoiceoverTimingIssue,
  type VoiceoverTimingItem,
} from './geminiTts.js';
import { parseWavMetadata } from './wavUtils.js';

/* -------------------------------------------------------------------------- */
/* Constants & Types                                                          */
/* -------------------------------------------------------------------------- */

export const DEFAULT_VOICE_CLONER_REPO_URL = 'https://github.com/alif1383/voice_cloner.git';

export type VoiceClonerVariant = 'turbo' | 'original';

export type VoiceClonerDevice = 'auto' | 'cuda' | 'rocm' | 'mps' | 'cpu';

export type VoiceClonerBinSource =
  | 'option'
  | 'env:VOICE_CLONER_BIN'
  | 'env:VOICE_CLONER_ROOT'
  | 'workspace-runtime'
  | 'workspace'
  | 'config'
  | 'path'
  | 'default';

const VALID_VARIANTS = new Set<string>(['turbo', 'original']);
const VALID_DEVICES = new Set<string>(['auto', 'cuda', 'rocm', 'mps', 'cpu']);

export interface ResolveVoiceClonerBinOptions {
  /** Explicit binary path override (highest priority). */
  binPath?: string;
  /** Optional Frame-Gen workspace/engine root to check `<repoRoot>/.runtime/voice_cloner` and `<repoRoot>/voice_cloner`. */
  repoRoot?: string;
  /** Optional explicit runtime directory override to check `<runtimeDir>/voice_cloner`. */
  runtimeDir?: string;
  /** Environment variables override (defaults to `process.env`). */
  env?: NodeJS.ProcessEnv;
  /** Target platform override (defaults to `process.platform`). */
  platform?: NodeJS.Platform;
  /** Optional home directory override for POSIX/Windows default resolution. */
  homeDir?: string;
  /** Explicit user config.json override. */
  configPath?: string;
  /** Set false to disable reading persistent StudioUserConfig in isolated tests. */
  useUserConfig?: boolean;
  /** Optional injectable file-existence predicate for unit tests. */
  existsSync?: (filePath: string) => boolean;
}

export interface SetupVoiceClonerOptions {
  /** Frame-Gen workspace root (defaults to `process.cwd()`). */
  repoRoot?: string;
  /** Explicit install directory for voice_cloner (defaults to `<runtimeDir>/voice_cloner` inside Frame-Gen). */
  installDir?: string;
  /** Explicit runtime directory override (defaults to `resolveVideoGenRuntimePaths`). */
  runtimeDir?: string;
  /** GitHub repository URL to clone (e.g. `https://github.com/<owner>/voice_cloner.git`). Falls back to `VOICE_CLONER_REPO_URL` env or user config. */
  repoUrl?: string;
  /** Git branch used for zero-git GitHub zipball fallback (default: `'main'`). */
  branch?: string;
  /** Optional local directory to copy into `<installDir>` instead of cloning from GitHub. */
  fromLocal?: string;
  /** Re-run environment setup even if `.venv` already exists. */
  force?: boolean;
  /** Skip creating the Python `.venv` (only clone/copy source). */
  skipVenv?: boolean;
  /** Save installed `voiceClonerDir` into persistent Frame-Gen Studio user config (default: `true`). */
  saveConfig?: boolean;
  /** Explicit user config path override. */
  configPath?: string;
  env?: NodeJS.ProcessEnv;
  platform?: NodeJS.Platform;
  execRunner?: ExecRunner;
  downloadRunner?: DownloadRunner;
  onProgress?: (message: string) => void;
  signal?: AbortSignal;
}

export interface SetupVoiceClonerResult {
  installDir: string;
  binaryPath: string;
  sourceMethod: 'existing' | 'git-clone' | 'github-zip' | 'local-copy';
  repoUrl?: string;
  venvSetupRan: boolean;
  doctor?: VoiceClonerDoctorResult;
  configPath?: string;
  warnings: string[];
}

export interface ResolvedVoiceClonerBin {
  binaryPath: string;
  exists: boolean;
  source: VoiceClonerBinSource;
}

export interface VoiceClonerLineJob {
  lineId: string;
  speaker: string;
  voiceRef: string;
  text: string;
  outPath: string;
}

export interface VoiceClonerCloneOptions {
  jobs: readonly VoiceClonerLineJob[];
  variant?: VoiceClonerVariant;
  device?: VoiceClonerDevice;
  temperature?: number;
  exaggeration?: number;
  cfgWeight?: number;
  seed?: number;
  offline?: boolean;
  binPath?: string;
  repoRoot?: string;
  runtimeDir?: string;
  env?: NodeJS.ProcessEnv;
  platform?: NodeJS.Platform;
  execRunner?: ExecRunner;
  timeoutMs?: number;
  signal?: AbortSignal;
}

export interface VoiceClonerDoctorOptions {
  device?: VoiceClonerDevice;
  binPath?: string;
  repoRoot?: string;
  runtimeDir?: string;
  env?: NodeJS.ProcessEnv;
  platform?: NodeJS.Platform;
  homeDir?: string;
  execRunner?: ExecRunner;
  timeoutMs?: number;
  signal?: AbortSignal;
}

export interface ParsedVoiceClonerDoctorOutput {
  ok: boolean;
  deviceSummary?: string;
}

export interface VoiceClonerDoctorResult {
  ok: boolean;
  binaryPath: string;
  deviceSummary?: string;
  exitCode: number;
  stdout: string;
  stderr: string;
  durationMs: number;
}

export interface ClonedVoiceLineResult {
  lineId: string;
  speaker: string;
  voiceRef: string;
  outputPath: string;
  durationSec: number;
  sampleRate: number;
  channels: number;
  bytes: number;
}

export interface CloneVoicesResult {
  binaryPath: string;
  variant: VoiceClonerVariant;
  outputs: ClonedVoiceLineResult[];
  commandDurationMs: number;
  warnings: string[];
}

export interface CloneProjectVoiceoversOptions {
  projectDir: string;
  manifest: ProjectManifest;
  speakerRefs: Record<string, string>;
  variant?: VoiceClonerVariant;
  device?: VoiceClonerDevice;
  temperature?: number;
  exaggeration?: number;
  cfgWeight?: number;
  seed?: number;
  offline?: boolean;
  outputSubdir?: string;
  filenameSuffix?: string;
  writeManifest?: boolean;
  fitShotsToAudio?: boolean;
  leadInSec?: number;
  trailOutSec?: number;
  binPath?: string;
  repoRoot?: string;
  runtimeDir?: string;
  env?: NodeJS.ProcessEnv;
  platform?: NodeJS.Platform;
  execRunner?: ExecRunner;
  timeoutMs?: number;
}

export interface CloneProjectVoiceoversResult {
  binaryPath: string;
  variant: VoiceClonerVariant;
  manifest: ProjectManifest;
  outputs: ClonedVoiceLineResult[];
  tracks: ExternalAudioTrack[];
  subtitles: SubtitleCue[];
  timingIssues: VoiceoverTimingIssue[];
  hasTimingIssues: boolean;
  commandDurationMs: number;
  warnings: string[];
  manifestWritten: boolean;
  manifestPath?: string;
}

/* -------------------------------------------------------------------------- */
/* Internal Helpers                                                           */
/* -------------------------------------------------------------------------- */

const ANSI_ESCAPE_REGEX =
  // eslint-disable-next-line no-control-regex
  /\u001B(?:\[[0-?]*[ -/]*[@-~]|[@-Z\\-_])/g;

function stripAnsi(text: string): string {
  return text.replace(ANSI_ESCAPE_REGEX, '');
}

function defaultIsFile(filePath: string): boolean {
  try {
    return fs.statSync(filePath).isFile();
  } catch {
    return false;
  }
}

function round2(value: number): number {
  return Math.round(value * 100) / 100;
}

function toPosixRelativePath(relPath: string): string {
  return relPath.replace(/\\/g, '/').replace(/^\/+/, '');
}

function resolveProjectSubpath(projectDir: string, relativePath: string): {
  absPath: string;
  relativeSrc: string;
} {
  const normalizedRel = toPosixRelativePath(relativePath);
  const absProjectDir = path.resolve(projectDir);
  const absPath = path.resolve(absProjectDir, normalizedRel);
  const relCheck = path.relative(absProjectDir, absPath);
  if (relCheck.startsWith('..') || path.isAbsolute(relCheck)) {
    throw new Error(
      `Voiceover output path "${relativePath}" escapes project directory "${absProjectDir}".`,
    );
  }
  return {
    absPath,
    relativeSrc: toPosixRelativePath(relCheck),
  };
}

function writeUtf8Atomically(filePath: string, content: string): void {
  const dir = path.dirname(filePath);
  fs.mkdirSync(dir, { recursive: true });
  const tempPath = path.join(
    dir,
    `.${path.basename(filePath)}.tmp-${process.pid}-${randomBytes(4).toString('hex')}`,
  );
  try {
    fs.writeFileSync(tempPath, content, 'utf8');
    fs.renameSync(tempPath, filePath);
  } catch (err) {
    try {
      if (fs.existsSync(tempPath)) {
        fs.unlinkSync(tempPath);
      }
    } catch {
      // Ignore cleanup errors for temp file.
    }
    throw err;
  }
}

function validateDevice(device: VoiceClonerDevice): VoiceClonerDevice {
  if (!VALID_DEVICES.has(device)) {
    throw new Error(
      `Invalid voice-cloner device "${String(device)}". Expected one of: auto, cuda, rocm, mps, cpu.`,
    );
  }
  return device;
}

function validateVariant(variant: VoiceClonerVariant): VoiceClonerVariant {
  if (!VALID_VARIANTS.has(variant)) {
    throw new Error(
      `Invalid voice-cloner variant "${String(variant)}". Expected "turbo" or "original".`,
    );
  }
  return variant;
}

function extractWarningLines(stdout: string, stderr: string): string[] {
  const combined = `${stripAnsi(stdout)}\n${stripAnsi(stderr)}`;
  const seen = new Set<string>();
  const warnings: string[] = [];

  for (const rawLine of combined.split(/\r?\n/)) {
    const trimmed = rawLine.trim();
    if (!trimmed) {
      continue;
    }
    const match = /\bWarning:\s*(.+)$/i.exec(trimmed);
    if (match) {
      const normalized = `Warning: ${match[1].trim()}`;
      if (!seen.has(normalized)) {
        seen.add(normalized);
        warnings.push(normalized);
      }
    }
  }

  return warnings;
}

/* -------------------------------------------------------------------------- */
/* Binary Resolution & Pure Argument Builders                                 */
/* -------------------------------------------------------------------------- */

function buildVenvBinaryPath(rootDir: string, platform: NodeJS.Platform): string {
  const isWin = platform === 'win32';
  const pathMod = isWin ? path.win32 : path.posix;
  return isWin
    ? pathMod.join(rootDir, '.venv', 'Scripts', 'voice-cloner.exe')
    : pathMod.join(rootDir, '.venv', 'bin', 'voice-cloner');
}

function findInSystemPath(
  platform: NodeJS.Platform,
  env: NodeJS.ProcessEnv,
  checkExists: (filePath: string) => boolean,
): string | undefined {
  const isWin = platform === 'win32';
  const pathMod = isWin ? path.win32 : path.posix;
  const rawPath = env.PATH ?? env.Path ?? '';
  if (!rawPath) return undefined;
  const sep = isWin ? ';' : ':';
  const exeName = isWin ? 'voice-cloner.exe' : 'voice-cloner';
  for (const dir of rawPath.split(sep)) {
    const trimmed = dir.trim();
    if (!trimmed) continue;
    const candidate = pathMod.join(trimmed, exeName);
    if (checkExists(candidate)) {
      return candidate;
    }
  }
  return undefined;
}

/**
 * Compute the default dynamic installation directory for `voice_cloner` inside Frame-Gen Studio's
 * runtime directory (`<runtimeDir>/voice_cloner`), or `<homeDir>/voice_cloner` when no workspace
 * root is provided. Zero hardcoded drive letters.
 */
export function resolveDefaultVoiceClonerDir(
  options: Pick<
    ResolveVoiceClonerBinOptions,
    'repoRoot' | 'runtimeDir' | 'env' | 'platform' | 'homeDir' | 'configPath' | 'useUserConfig'
  > = {},
): string {
  const platform = options.platform ?? process.platform;
  const env = options.env ?? process.env;
  const isWin = platform === 'win32';
  const pathMod = isWin ? path.win32 : path.posix;

  if (options.runtimeDir?.trim()) {
    return pathMod.join(options.runtimeDir.trim(), 'voice_cloner');
  }
  if (options.repoRoot?.trim()) {
    const rt = resolveVideoGenRuntimePaths(options.repoRoot.trim(), undefined, {
      env,
      platform,
      configPath: options.configPath,
      useUserConfig: options.useUserConfig,
    });
    return pathMod.join(rt.runtimeDir, 'voice_cloner');
  }
  const homeDir =
    options.homeDir?.trim() ||
    (isWin
      ? env.USERPROFILE?.trim() || os.homedir()
      : env.HOME?.trim() || os.homedir().replace(/\\/g, '/'));
  return pathMod.join(homeDir, 'voice_cloner');
}

/**
 * Resolve the local `voice-cloner` CLI executable path dynamically with zero hardcoded drive letters.
 *
 * Precedence:
 * 1. Explicit `options.binPath`
 * 2. `env.VOICE_CLONER_BIN`
 * 3. `env.VOICE_CLONER_ROOT` -> `<root>/.venv/.../voice-cloner`
 * 4. Inside Frame-Gen workspace / runtime: `<runtimeDir>/voice_cloner` & `<repoRoot>/voice_cloner` (if present)
 * 5. Saved Frame-Gen Studio user config (`voiceClonerDir` or `<runtimeDir>/voice_cloner`, if present)
 * 6. System `PATH` (`voice-cloner` / `voice-cloner.exe`)
 * 7. Dynamic default (`<runtimeDir>/voice_cloner` when `repoRoot`/`runtimeDir` provided, else `<homeDir>/voice_cloner`)
 */
export function resolveVoiceClonerBin(
  options: ResolveVoiceClonerBinOptions = {},
): ResolvedVoiceClonerBin {
  const platform = options.platform ?? process.platform;
  const env = options.env ?? process.env;
  const checkExists = options.existsSync ?? defaultIsFile;
  const isWin = platform === 'win32';
  const pathMod = isWin ? path.win32 : path.posix;

  const explicitBin = options.binPath?.trim();
  if (explicitBin) {
    return {
      binaryPath: explicitBin,
      exists: checkExists(explicitBin),
      source: 'option',
    };
  }

  const envBin = env.VOICE_CLONER_BIN?.trim();
  if (envBin) {
    return {
      binaryPath: envBin,
      exists: checkExists(envBin),
      source: 'env:VOICE_CLONER_BIN',
    };
  }

  const envRoot = env.VOICE_CLONER_ROOT?.trim();
  if (envRoot) {
    const binaryPath = buildVenvBinaryPath(envRoot, platform);
    return {
      binaryPath,
      exists: checkExists(binaryPath),
      source: 'env:VOICE_CLONER_ROOT',
    };
  }

  // 4. Check inside Frame-Gen workspace / runtime directory first (co-located install)
  const runtimeDirCandidate = options.runtimeDir?.trim()
    ? options.runtimeDir.trim()
    : options.repoRoot?.trim()
      ? pathMod.join(options.repoRoot.trim(), '.runtime')
      : undefined;

  if (runtimeDirCandidate) {
    const inRuntime = buildVenvBinaryPath(pathMod.join(runtimeDirCandidate, 'voice_cloner'), platform);
    if (checkExists(inRuntime)) {
      return {
        binaryPath: inRuntime,
        exists: true,
        source: 'workspace-runtime',
      };
    }
  }

  if (options.repoRoot?.trim()) {
    const inWorkspace = buildVenvBinaryPath(pathMod.join(options.repoRoot.trim(), 'voice_cloner'), platform);
    if (checkExists(inWorkspace)) {
      return {
        binaryPath: inWorkspace,
        exists: true,
        source: 'workspace',
      };
    }
  }

  // 5. Check persistent StudioUserConfig (when not explicitly isolated in tests)
  const allowUserConfig =
    options.useUserConfig !== false &&
    (options.configPath !== undefined ||
      options.env === undefined ||
      Boolean(options.env.FRAMEGEN_CONFIG_PATH?.trim()));
  if (allowUserConfig) {
    const userCfg = readStudioUserConfig({
      configPath: options.configPath,
      env,
      platform,
      homeDir: options.homeDir,
    });
    const cfgCandidates = [
      userCfg.voiceClonerDir,
      userCfg.runtimeDir ? pathMod.join(userCfg.runtimeDir, 'voice_cloner') : undefined,
    ];
    for (const root of cfgCandidates) {
      if (!root) continue;
      const bin = buildVenvBinaryPath(root, platform);
      if (checkExists(bin)) {
        return {
          binaryPath: bin,
          exists: true,
          source: 'config',
        };
      }
    }
  }

  // 6. Check system PATH
  const onPath = findInSystemPath(platform, env, checkExists);
  if (onPath) {
    return {
      binaryPath: onPath,
      exists: true,
      source: 'path',
    };
  }

  // 7. Dynamic default path (never hardcoded to any drive letter)
  const defaultDir = resolveDefaultVoiceClonerDir({
    repoRoot: options.repoRoot,
    runtimeDir: options.runtimeDir,
    env,
    platform,
    homeDir: options.homeDir,
    configPath: options.configPath,
    useUserConfig: false,
  });
  const binaryPath = buildVenvBinaryPath(defaultDir, platform);
  return {
    binaryPath,
    exists: checkExists(binaryPath),
    source: 'default',
  };
}

/**
 * Build CLI arguments for `voice-cloner doctor`.
 */
export function buildVoiceClonerDoctorArgs(device?: VoiceClonerDevice): string[] {
  if (device === undefined) {
    return ['doctor'];
  }
  return ['doctor', '--device', validateDevice(device)];
}

/**
 * Build exact single-load multi-character CLI arguments for `voice-cloner clone`.
 *
 * Matches the `voice-cloner` CLI contract:
 * - Repeated `-v <voiceRef>`
 * - Repeated `-t <text>`
 * - Repeated `-o <outPath>`
 * - `--variant <turbo|original>`
 * - Optional `--device`, `--temperature`, `--seed`, `--offline`
 * - `--exaggeration` & `--cfg-weight` are emitted ONLY when `variant === 'original'`
 *   (Chatterbox Turbo ignores them).
 */
export function buildVoiceClonerCloneArgs(
  options: Pick<
    VoiceClonerCloneOptions,
    'jobs' | 'variant' | 'device' | 'temperature' | 'exaggeration' | 'cfgWeight' | 'seed' | 'offline'
  >,
): string[] {
  if (!Array.isArray(options.jobs) || options.jobs.length === 0) {
    throw new Error('voice-cloner clone requires at least one line job.');
  }

  const variant = validateVariant(options.variant ?? 'turbo');

  for (let i = 0; i < options.jobs.length; i++) {
    const job = options.jobs[i];
    if (!job.voiceRef || job.voiceRef.trim().length === 0) {
      throw new Error(`VoiceClonerLineJob[${i}] ("${job.lineId}") must have a non-empty voiceRef.`);
    }
    if (!job.text || job.text.trim().length === 0) {
      throw new Error(`VoiceClonerLineJob[${i}] ("${job.lineId}") must have non-empty text.`);
    }
    if (!job.outPath || job.outPath.trim().length === 0) {
      throw new Error(`VoiceClonerLineJob[${i}] ("${job.lineId}") must have a non-empty outPath.`);
    }
  }

  if (options.device !== undefined) {
    validateDevice(options.device);
  }
  if (options.temperature !== undefined && !Number.isFinite(options.temperature)) {
    throw new RangeError(
      `temperature must be a finite number, received ${String(options.temperature)}`,
    );
  }
  if (options.seed !== undefined && (!Number.isFinite(options.seed) || !Number.isInteger(options.seed))) {
    throw new RangeError(`seed must be a finite integer, received ${String(options.seed)}`);
  }
  if (options.exaggeration !== undefined && !Number.isFinite(options.exaggeration)) {
    throw new RangeError(
      `exaggeration must be a finite number, received ${String(options.exaggeration)}`,
    );
  }
  if (options.cfgWeight !== undefined && !Number.isFinite(options.cfgWeight)) {
    throw new RangeError(
      `cfgWeight must be a finite number, received ${String(options.cfgWeight)}`,
    );
  }

  const args: string[] = ['clone'];

  for (const job of options.jobs) {
    args.push('-v', job.voiceRef.trim());
  }
  for (const job of options.jobs) {
    args.push('-t', job.text.trim());
  }
  for (const job of options.jobs) {
    args.push('-o', job.outPath.trim());
  }

  args.push('--variant', variant);

  if (options.device !== undefined) {
    args.push('--device', options.device);
  }
  if (options.temperature !== undefined) {
    args.push('--temperature', String(options.temperature));
  }
  if (options.seed !== undefined) {
    args.push('--seed', String(options.seed));
  }

  if (variant === 'original') {
    if (options.exaggeration !== undefined) {
      args.push('--exaggeration', String(options.exaggeration));
    }
    if (options.cfgWeight !== undefined) {
      args.push('--cfg-weight', String(options.cfgWeight));
    }
  }

  if (options.offline) {
    args.push('--offline');
  }

  return args;
}

/**
 * Parse `voice-cloner doctor` stdout and exit code to extract the active compute
 * device summary and overall health boolean.
 */
export function parseVoiceClonerDoctorOutput(
  stdout: string,
  exitCode: number,
): ParsedVoiceClonerDoctorOutput {
  const clean = stripAnsi(stdout);
  const lines = clean.split(/\r?\n/);

  let deviceSummary: string | undefined;
  let collectingDeviceContinuation = false;
  let hasFailRow = false;

  for (const rawLine of lines) {
    const trimmed = rawLine.trim();
    if (!trimmed) {
      collectingDeviceContinuation = false;
      continue;
    }

    // Rich Unicode box-drawing row (`│ Check │ Status │ Details │`) or ASCII pipe row (`| ... |`)
    const tableChar = trimmed.startsWith('│') ? '│' : trimmed.startsWith('|') ? '|' : null;
    if (tableChar) {
      const cells = trimmed
        .split(tableChar)
        .slice(1, -1)
        .map((c) => c.trim());

      if (cells.length >= 3) {
        const [checkCol, statusCol, detailCol] = cells;
        if (/^FAIL$/i.test(statusCol)) {
          hasFailRow = true;
        }
        if (/^Compute Device$/i.test(checkCol)) {
          deviceSummary = detailCol;
          collectingDeviceContinuation = true;
          continue;
        }
        if (collectingDeviceContinuation && checkCol === '' && statusCol === '' && detailCol) {
          deviceSummary = deviceSummary ? `${deviceSummary} ${detailCol}` : detailCol;
          continue;
        }
        collectingDeviceContinuation = false;
      } else {
        collectingDeviceContinuation = false;
      }
      continue;
    }

    // Border lines end continuation capture
    if (/^[┌├└─┼┬┴┐┤┘+\-=]+$/.test(trimmed)) {
      collectingDeviceContinuation = false;
      continue;
    }

    // Fallback plain-text format: `Compute Device: rocm (AMD Radeon RX 9070 XT)`
    const plainMatch = /^Compute Device\s*[:\-]\s*(.+)$/i.exec(trimmed);
    if (plainMatch && plainMatch[1].trim().length > 0) {
      deviceSummary = plainMatch[1].trim();
      collectingDeviceContinuation = false;
      continue;
    }

    if (/\bFAIL\b/.test(trimmed) && !/\bPASS\b/.test(trimmed)) {
      hasFailRow = true;
    }
    collectingDeviceContinuation = false;
  }

  const ok = exitCode === 0 && !hasFailRow;
  return deviceSummary ? { ok, deviceSummary } : { ok };
}

/* -------------------------------------------------------------------------- */
/* CLI Execution Runners                                                      */
/* -------------------------------------------------------------------------- */

/**
 * Run `voice-cloner doctor` via the injectable `ExecRunner` and return parsed diagnostics.
 */
export async function runVoiceClonerDoctor(
  options: VoiceClonerDoctorOptions = {},
): Promise<VoiceClonerDoctorResult> {
  const resolved = resolveVoiceClonerBin({
    binPath: options.binPath,
    repoRoot: options.repoRoot,
    runtimeDir: options.runtimeDir,
    env: options.env,
    platform: options.platform,
    homeDir: options.homeDir,
  });

  const args = buildVoiceClonerDoctorArgs(options.device);

  if (!options.execRunner && !resolved.exists) {
    return {
      ok: false,
      binaryPath: resolved.binaryPath,
      exitCode: -1,
      stdout: '',
      stderr:
        `voice-cloner executable not found at "${resolved.binaryPath}". ` +
        `Run \`studio voice-clone setup\` (clones ${DEFAULT_VOICE_CLONER_REPO_URL} into Frame-Gen runtime) or set VOICE_CLONER_BIN / VOICE_CLONER_ROOT.`,
      durationMs: 0,
    };
  }

  const runner = options.execRunner ?? defaultExecRunner;
  const result = await runner(resolved.binaryPath, args, {
    env: options.env,
    timeoutMs: options.timeoutMs,
    signal: options.signal,
  });

  const parsed = parseVoiceClonerDoctorOutput(result.stdout, result.exitCode);

  return {
    ok: parsed.ok,
    binaryPath: resolved.binaryPath,
    ...(parsed.deviceSummary ? { deviceSummary: parsed.deviceSummary } : {}),
    exitCode: result.exitCode,
    stdout: result.stdout,
    stderr: result.stderr,
    durationMs: result.durationMs,
  };
}

/**
 * Convert a GitHub repository URL into a zipball URL for zero-`git` fallback installation.
 */
export function buildGitHubArchiveZipUrl(repoUrl: string, branch = 'main'): string {
  const cleaned = repoUrl.trim().replace(/\/+$/, '').replace(/\.git$/i, '');
  if (/\/archive\/refs\/heads\/[^/]+\.zip$/i.test(cleaned)) {
    return cleaned;
  }
  return `${cleaned}/archive/refs/heads/${encodeURIComponent(branch)}.zip`;
}

/**
 * Clone (or copy) and install `voice_cloner` directly inside Frame-Gen Studio's runtime directory
 * (`<runtimeDir>/voice_cloner`) so local Chatterbox voice cloning works out of the box without
 * any hardcoded external drive path.
 *
 * - Uses `git clone --depth 1` if `git` is installed, or falls back to downloading the GitHub
 *   zip archive when `git` is absent.
 * - Pins caches strictly inside `<runtimeDir>/cache` (protecting Windows `C:` drive).
 * - Runs `scripts/setup_env.py` (when present) or creates a Python 3.12 `uv` venv and installs
 *   the package editable.
 * - Saves `voiceClonerDir` to persistent `StudioUserConfig` so all workspaces discover it automatically.
 */
export async function setupVoiceCloner(
  options: SetupVoiceClonerOptions = {},
): Promise<SetupVoiceClonerResult> {
  const repoRoot = options.repoRoot ?? process.cwd();
  const platform = options.platform ?? process.platform;
  const execRunner = options.execRunner ?? defaultExecRunner;
  const downloadRunner = options.downloadRunner ?? createCurlDownloadRunner(execRunner, platform);

  const rtPaths = resolveVideoGenRuntimePaths(repoRoot, options.runtimeDir, {
    env: options.env,
    platform,
    configPath: options.configPath,
  });
  const installDir = options.installDir?.trim()
    ? path.resolve(repoRoot, options.installDir.trim())
    : path.join(rtPaths.runtimeDir, 'voice_cloner');
  const binaryPath = buildVenvBinaryPath(installDir, platform);
  const env = buildRuntimeEnv(rtPaths.runtimeDir, options.env);
  const warnings: string[] = [];

  await mkdir(rtPaths.runtimeDir, { recursive: true });
  await mkdir(rtPaths.tmpDir, { recursive: true });

  const userCfg = readStudioUserConfig({
    configPath: options.configPath,
    env: options.env,
    platform,
  });
  const resolvedRepoUrl =
    options.repoUrl?.trim() ||
    options.env?.VOICE_CLONER_REPO_URL?.trim() ||
    process.env.VOICE_CLONER_REPO_URL?.trim() ||
    userCfg.voiceClonerRepoUrl ||
    DEFAULT_VOICE_CLONER_REPO_URL;

  let sourceMethod: SetupVoiceClonerResult['sourceMethod'] = 'existing';
  const hasCheckout =
    fs.existsSync(path.join(installDir, 'pyproject.toml')) ||
    fs.existsSync(path.join(installDir, 'scripts', 'setup_env.py'));

  if (!hasCheckout || options.force) {
    if (options.fromLocal?.trim()) {
      const localSrc = path.resolve(repoRoot, options.fromLocal.trim());
      if (!fs.existsSync(localSrc)) {
        throw new Error(`voice-clone setup: --from-local path does not exist: "${localSrc}"`);
      }
      options.onProgress?.(`Copying local voice_cloner from ${localSrc} into ${installDir}...`);
      await mkdir(installDir, { recursive: true });
      await cp(localSrc, installDir, {
        recursive: true,
        force: true,
        filter: (src) => {
          const base = path.basename(src);
          return base !== '.venv' && base !== '.git' && base !== '__pycache__' && base !== 'outputs';
        },
      });
      sourceMethod = 'local-copy';
    } else if (!hasCheckout) {
      if (!resolvedRepoUrl) {
        throw new Error(
          'voice-clone setup requires a GitHub URL via `--repo <https://github.com/OWNER/voice_cloner.git>` ' +
            '(or set `VOICE_CLONER_REPO_URL`), or pass `--from-local <path-to-existing-voice_cloner>`.',
        );
      }
      options.onProgress?.(`Cloning voice_cloner from ${resolvedRepoUrl} into ${installDir}...`);
      let gitMissing = false;
      let cloneRes: { exitCode: number; stdout: string; stderr: string } | undefined;
      try {
        cloneRes = await execRunner(
          'git',
          ['clone', '--depth', '1', resolvedRepoUrl, installDir],
          { cwd: rtPaths.runtimeDir, env, signal: options.signal },
        );
        if (
          cloneRes.exitCode !== 0 &&
          /enoent|not recognized|command not found|not found/i.test(
            `${cloneRes.stderr}\n${cloneRes.stdout}`,
          )
        ) {
          gitMissing = true;
        }
      } catch (err) {
        const msg = err instanceof Error ? err.message : String(err);
        if (/enoent|spawn git/i.test(msg)) {
          gitMissing = true;
        } else {
          throw err;
        }
      }

      if (gitMissing) {
        const zipUrl = buildGitHubArchiveZipUrl(resolvedRepoUrl, options.branch ?? 'main');
        const zipPath = path.join(rtPaths.tmpDir, 'voice_cloner.zip');
        const stageDir = path.join(rtPaths.tmpDir, `vc-extract-${Date.now()}`);
        options.onProgress?.(`Native git not found — downloading ${zipUrl}...`);
        await downloadRunner({
          url: zipUrl,
          destPath: zipPath,
          env,
          signal: options.signal,
          onProgress: options.onProgress,
        });
        await mkdir(stageDir, { recursive: true });
        try {
          const ex =
            platform === 'win32'
              ? await execRunner(
                  'powershell',
                  [
                    '-NoProfile',
                    '-NonInteractive',
                    '-Command',
                    `Expand-Archive -LiteralPath '${zipPath.replace(/'/g, "''")}' -DestinationPath '${stageDir.replace(/'/g, "''")}' -Force`,
                  ],
                  { cwd: rtPaths.tmpDir, env, signal: options.signal },
                )
              : await execRunner('unzip', ['-qo', zipPath, '-d', stageDir], {
                  cwd: rtPaths.tmpDir,
                  env,
                  signal: options.signal,
                });
          if (ex.exitCode !== 0) {
            throw new Error(`Failed to extract voice_cloner zip: ${ex.stderr || ex.stdout}`);
          }
          const entries = fs.readdirSync(stageDir, { withFileTypes: true });
          const inner =
            entries.length === 1 && entries[0].isDirectory()
              ? path.join(stageDir, entries[0].name)
              : stageDir;
          await mkdir(path.dirname(installDir), { recursive: true });
          await cp(inner, installDir, { recursive: true, force: true });
        } finally {
          await rm(stageDir, { recursive: true, force: true }).catch(() => undefined);
          await rm(zipPath, { force: true }).catch(() => undefined);
        }
        warnings.push('Installed voice_cloner via GitHub zip archive fallback (native git not installed).');
        sourceMethod = 'github-zip';
      } else if (cloneRes && cloneRes.exitCode !== 0) {
        throw new Error(
          `Failed to clone voice_cloner (exit ${cloneRes.exitCode}): ${cloneRes.stderr.trim() || cloneRes.stdout.trim()}`,
        );
      } else {
        sourceMethod = 'git-clone';
      }
    }
  }

  let venvSetupRan = false;
  if (!options.skipVenv && (!fs.existsSync(binaryPath) || options.force)) {
    const setupScript = path.join(installDir, 'scripts', 'setup_env.py');
    if (fs.existsSync(setupScript)) {
      options.onProgress?.(`Running voice_cloner environment setup (${setupScript})...`);
      const res = await execRunner('uv', ['run', '--python', '3.12', setupScript], {
        cwd: installDir,
        env,
        signal: options.signal,
      });
      if (res.exitCode !== 0) {
        throw new Error(
          `voice_cloner setup_env.py failed (exit ${res.exitCode}): ${res.stderr.trim() || res.stdout.trim()}`,
        );
      }
    } else {
      options.onProgress?.(`Creating Python 3.12 venv and installing voice_cloner in ${installDir}...`);
      const venvDir = path.join(installDir, '.venv');
      const venvRes = await execRunner('uv', ['venv', '--seed', '--python', '3.12', venvDir], {
        cwd: installDir,
        env,
        signal: options.signal,
      });
      if (venvRes.exitCode !== 0) {
        throw new Error(
          `Failed to create voice_cloner venv (exit ${venvRes.exitCode}): ${venvRes.stderr.trim() || venvRes.stdout.trim()}`,
        );
      }
      const venvPy =
        platform === 'win32'
          ? path.join(venvDir, 'Scripts', 'python.exe')
          : path.join(venvDir, 'bin', 'python');
      const pipRes = await execRunner('uv', ['pip', 'install', '--python', venvPy, '-e', installDir], {
        cwd: installDir,
        env,
        signal: options.signal,
      });
      if (pipRes.exitCode !== 0) {
        throw new Error(
          `Failed to install voice_cloner package (exit ${pipRes.exitCode}): ${pipRes.stderr.trim() || pipRes.stdout.trim()}`,
        );
      }
    }
    venvSetupRan = true;
  }

  let configPath: string | undefined;
  if (options.saveConfig !== false) {
    const saved = await writeStudioUserConfig(
      {
        voiceClonerDir: installDir,
        ...(resolvedRepoUrl ? { voiceClonerRepoUrl: resolvedRepoUrl } : {}),
      },
      { configPath: options.configPath, env: options.env, platform },
    );
    configPath = saved.configPath;
  }

  let doctor: VoiceClonerDoctorResult | undefined;
  if (!options.skipVenv && (fs.existsSync(binaryPath) || options.execRunner)) {
    doctor = await runVoiceClonerDoctor({
      binPath: binaryPath,
      env,
      platform,
      execRunner,
      signal: options.signal,
    });
  }

  return {
    installDir,
    binaryPath,
    sourceMethod,
    ...(resolvedRepoUrl ? { repoUrl: resolvedRepoUrl } : {}),
    venvSetupRan,
    ...(doctor ? { doctor } : {}),
    ...(configPath ? { configPath } : {}),
    warnings,
  };
}

/**
 * Execute a single-load multi-character `voice-cloner clone` invocation, collect warnings,
 * and measure exact WAV metadata (`durationSec`, `sampleRate`, `channels`, `bytes`) for
 * every generated output file.
 */
export async function cloneVoicesWithCli(
  options: VoiceClonerCloneOptions,
): Promise<CloneVoicesResult> {
  const variant = validateVariant(options.variant ?? 'turbo');
  const args = buildVoiceClonerCloneArgs({
    jobs: options.jobs,
    variant,
    device: options.device,
    temperature: options.temperature,
    exaggeration: options.exaggeration,
    cfgWeight: options.cfgWeight,
    seed: options.seed,
    offline: options.offline,
  });

  const resolved = resolveVoiceClonerBin({
    binPath: options.binPath,
    repoRoot: options.repoRoot,
    runtimeDir: options.runtimeDir,
    env: options.env,
    platform: options.platform,
  });

  if (!options.execRunner && !resolved.exists) {
    throw new Error(
      `voice-cloner executable not found at "${resolved.binaryPath}". ` +
        `Run \`studio voice-clone setup\` (clones ${DEFAULT_VOICE_CLONER_REPO_URL} into Frame-Gen runtime) or set VOICE_CLONER_BIN / VOICE_CLONER_ROOT.`,
    );
  }

  for (const job of options.jobs) {
    const parentDir = path.dirname(path.resolve(job.outPath));
    fs.mkdirSync(parentDir, { recursive: true });
  }

  const runner = options.execRunner ?? defaultExecRunner;
  const execResult = await runner(resolved.binaryPath, args, {
    env: options.env,
    timeoutMs: options.timeoutMs,
    signal: options.signal,
  });

  if (execResult.exitCode !== 0) {
    const detail = (execResult.stderr || execResult.stdout).trim();
    throw new Error(
      `voice-cloner clone failed with exit code ${execResult.exitCode}${detail ? `: ${detail}` : ''}`,
    );
  }

  const warnings = extractWarningLines(execResult.stdout, execResult.stderr);
  const outputs: ClonedVoiceLineResult[] = [];

  for (const job of options.jobs) {
    if (!fs.existsSync(job.outPath)) {
      throw new Error(
        `voice-cloner clone completed (exit 0) but expected output WAV for line "${job.lineId}" was not found at "${job.outPath}".`,
      );
    }
    const wavBytes = fs.readFileSync(job.outPath);
    const meta = parseWavMetadata(wavBytes);
    outputs.push({
      lineId: job.lineId,
      speaker: job.speaker,
      voiceRef: job.voiceRef,
      outputPath: job.outPath,
      durationSec: meta.durationSec,
      sampleRate: meta.sampleRate,
      channels: meta.channels,
      bytes: wavBytes.byteLength,
    });
  }

  return {
    binaryPath: resolved.binaryPath,
    variant,
    outputs,
    commandDurationMs: execResult.durationMs,
    warnings,
  };
}

/* -------------------------------------------------------------------------- */
/* Project-Level Voice Cloning & Manifest Wiring                              */
/* -------------------------------------------------------------------------- */

function resolveVoiceRefInput(projectDir: string, rawRef: string): string {
  const trimmed = rawRef.trim();
  if (!trimmed) {
    return trimmed;
  }
  if (path.isAbsolute(trimmed)) {
    return trimmed;
  }
  const projectCandidate = path.resolve(projectDir, trimmed);
  if (defaultIsFile(projectCandidate)) {
    return projectCandidate;
  }
  return trimmed;
}

/**
 * Clone all dialogue lines in `manifest.voiceover.lines` in a single `voice-cloner clone`
 * invocation using case-insensitive `speakerRefs` matching, update `audioTracks` and
 * `subtitles` with exact measured WAV durations, optionally fit shot durations & BGM length
 * (`fitShotsToAudio`), validate zero timing issues via `validateVoiceoverTiming`, and
 * optionally persist `project.json` atomically (`writeManifest: true`).
 */
export async function cloneProjectVoiceovers(
  options: CloneProjectVoiceoversOptions,
): Promise<CloneProjectVoiceoversResult> {
  const lines = options.manifest.voiceover?.lines ?? [];
  if (lines.length === 0) {
    throw new Error(
      `Project manifest "${options.manifest.id}" has no voiceover.lines to clone.`,
    );
  }

  const speakerRefMap = new Map<string, string>();
  for (const [key, refValue] of Object.entries(options.speakerRefs)) {
    const normalizedKey = key.trim().toLowerCase();
    const trimmedRef = refValue.trim();
    if (normalizedKey && trimmedRef) {
      speakerRefMap.set(normalizedKey, trimmedRef);
    }
  }

  const outputSubdir = toPosixRelativePath(options.outputSubdir ?? 'audio/voiceovers').replace(
    /\/+$/,
    '',
  );
  const filenameSuffix = options.filenameSuffix ?? '-cloned';

  const jobs: VoiceClonerLineJob[] = [];
  const relativeSrcByLineId = new Map<string, string>();

  for (const line of lines) {
    const speaker = line.speaker?.trim();
    if (!speaker) {
      throw new Error(
        `Voiceover line "${line.id}" has no speaker specified; cannot match speakerRefs.`,
      );
    }

    const matchedRef = speakerRefMap.get(speaker.toLowerCase());
    if (!matchedRef) {
      const available = Array.from(speakerRefMap.keys()).sort();
      throw new Error(
        `No voice reference found in speakerRefs for speaker "${speaker}" (line "${line.id}"). ` +
          `Available speakers: ${available.length > 0 ? available.join(', ') : '(none)'}.`,
      );
    }

    const relFile = outputSubdir
      ? `${outputSubdir}/${line.id}${filenameSuffix}.wav`
      : `${line.id}${filenameSuffix}.wav`;
    const { absPath, relativeSrc } = resolveProjectSubpath(options.projectDir, relFile);

    relativeSrcByLineId.set(line.id, relativeSrc);
    jobs.push({
      lineId: line.id,
      speaker,
      voiceRef: resolveVoiceRefInput(options.projectDir, matchedRef),
      text: line.text,
      outPath: absPath,
    });
  }

  const cloneResult = await cloneVoicesWithCli({
    jobs,
    variant: options.variant,
    device: options.device,
    temperature: options.temperature,
    exaggeration: options.exaggeration,
    cfgWeight: options.cfgWeight,
    seed: options.seed,
    offline: options.offline,
    binPath: options.binPath,
    repoRoot: options.repoRoot,
    runtimeDir: options.runtimeDir,
    env: options.env,
    platform: options.platform,
    execRunner: options.execRunner,
    timeoutMs: options.timeoutMs,
  });

  const outputByLineId = new Map<string, ClonedVoiceLineResult>();
  for (const out of cloneResult.outputs) {
    outputByLineId.set(out.lineId, out);
  }

  const updatedManifest: ProjectManifest = structuredClone(options.manifest);
  const updatedLines: VoiceoverLineSpec[] = updatedManifest.voiceover?.lines ?? [];

  if (options.fitShotsToAudio) {
    const leadInSec = options.leadInSec ?? 0.25;
    const trailOutSec = options.trailOutSec ?? 0.4;
    const initialTimeline = computeShotTimeline(updatedManifest);

    // Map each line to its owning shot (explicit shotId or initial timeline containment).
    const linesByShotId = new Map<string, VoiceoverLineSpec[]>();
    for (const line of updatedLines) {
      let targetShotId = line.shotId;
      if (!targetShotId) {
        const containing = initialTimeline.find(
          (entry) =>
            entry.durationSec > 0 &&
            line.startSec >= entry.startSec - 0.001 &&
            line.startSec < entry.endSec - 0.001,
        );
        targetShotId = containing?.shot.id;
      }
      if (targetShotId) {
        const bucket = linesByShotId.get(targetShotId) ?? [];
        bucket.push(line);
        linesByShotId.set(targetShotId, bucket);
      }
    }

    const localStartByLineId = new Map<string, number>();

    for (const shot of updatedManifest.shots) {
      const shotLines = linesByShotId.get(shot.id);
      if (!shotLines || shotLines.length === 0) {
        continue;
      }
      shotLines.sort((a, b) => a.startSec - b.startSec);

      let localCursor = leadInSec;
      for (let i = 0; i < shotLines.length; i++) {
        const sl = shotLines[i];
        const measured = outputByLineId.get(sl.id)!;
        localStartByLineId.set(sl.id, round2(localCursor));
        localCursor += measured.durationSec;
        if (i < shotLines.length - 1) {
          localCursor += 0.25;
        }
      }

      const fittedDuration = Math.max(4.5, round2(localCursor + trailOutSec));
      // Guard against sub-centisecond rounding shortfalls when trailOutSec === 0.
      shot.durationSec = Math.max(fittedDuration, round2(localCursor + 0.005));
    }

    // Recompute sequential shot start/end windows after shot duration adjustments.
    const resizedTimeline = computeShotTimeline(updatedManifest);
    const resizedShotMap = new Map(resizedTimeline.map((entry) => [entry.shot.id, entry]));

    for (const [shotId, shotLines] of linesByShotId.entries()) {
      const window = resizedShotMap.get(shotId);
      if (!window) {
        continue;
      }
      for (const sl of shotLines) {
        const localStart = localStartByLineId.get(sl.id) ?? leadInSec;
        sl.startSec = round2(window.startSec + localStart);
        if (sl.maxEndSec !== undefined) {
          sl.maxEndSec = round2(window.endSec);
        }
      }
    }

    // Update BGM track durations to match the recomputed total project duration.
    const totalDurationSec = round2(computeProjectDurationSec(updatedManifest));
    if (updatedManifest.audioTracks) {
      for (const track of updatedManifest.audioTracks) {
        if (track.role === 'bgm') {
          track.durationSec = round2(Math.max(0, totalDurationSec - track.startSec));
        }
      }
    }
  }

  // Resolve optional speaker subtitle colors from manifest.voiceover.speakers.
  const speakerColorMap = new Map<string, string>();
  for (const spec of updatedManifest.voiceover?.speakers ?? []) {
    if (spec.subtitleColor) {
      speakerColorMap.set(spec.name.trim().toLowerCase(), spec.subtitleColor);
    }
  }

  const newVoiceoverTracks: ExternalAudioTrack[] = [];
  const newSubtitles: SubtitleCue[] = [];
  const clonedLineIdSet = new Set<string>();
  const clonedSubIdSet = new Set<string>();

  for (const line of updatedLines) {
    const out = outputByLineId.get(line.id)!;
    const relativeSrc = relativeSrcByLineId.get(line.id)!;
    const speakerColor =
      line.subtitleColor ??
      (line.speaker ? speakerColorMap.get(line.speaker.trim().toLowerCase()) : undefined);

    const track: ExternalAudioTrack = {
      id: line.id,
      type: 'external',
      role: 'voiceover',
      src: relativeSrc,
      startSec: line.startSec,
      durationSec: out.durationSec,
      gain: line.gain ?? 1.0,
      ...(line.speaker ? { speaker: line.speaker } : {}),
      ...(line.shotId ? { shotId: line.shotId } : {}),
    };

    const subtitle: SubtitleCue = {
      id: `sub_${line.id}`,
      startSec: line.startSec,
      endSec: round2(line.startSec + out.durationSec),
      text: line.subtitleText ?? line.text,
      ...(line.speaker ? { speaker: line.speaker } : {}),
      ...(speakerColor ? { speakerColor } : {}),
      ...(line.shotId ? { shotId: line.shotId } : {}),
    };

    clonedLineIdSet.add(line.id);
    clonedSubIdSet.add(subtitle.id);
    newVoiceoverTracks.push(track);
    newSubtitles.push(subtitle);
  }

  // Merge audioTracks: preserve non-cloned tracks, update cloned voiceover tracks in place or append.
  const newTrackById = new Map(newVoiceoverTracks.map((t) => [t.id, t]));
  const mergedTracks: AudioTrack[] = [];
  const placedTrackIds = new Set<string>();
  for (const existing of updatedManifest.audioTracks ?? []) {
    const replacement = newTrackById.get(existing.id);
    if (replacement) {
      mergedTracks.push(replacement);
      placedTrackIds.add(existing.id);
    } else {
      mergedTracks.push(existing);
    }
  }
  for (const track of newVoiceoverTracks) {
    if (!placedTrackIds.has(track.id)) {
      mergedTracks.push(track);
    }
  }
  updatedManifest.audioTracks = mergedTracks;

  // Merge subtitles: preserve unrelated cues, replace/insert cloned cues sorted by startSec.
  const preservedSubtitles = (updatedManifest.subtitles ?? []).filter(
    (cue) => !clonedSubIdSet.has(cue.id) && !clonedLineIdSet.has(cue.id),
  );
  updatedManifest.subtitles = [...preservedSubtitles, ...newSubtitles].sort(
    (a, b) => a.startSec - b.startSec,
  );

  // Validate timing against the updated manifest.
  const timingItems: VoiceoverTimingItem[] = updatedLines.map((line) => ({
    id: line.id,
    startSec: line.startSec,
    durationSec: outputByLineId.get(line.id)!.durationSec,
    maxEndSec: line.maxEndSec,
    shotId: line.shotId,
  }));
  const timingIssues = validateVoiceoverTiming(timingItems, updatedManifest);

  let manifestWritten = false;
  let manifestPath: string | undefined;
  if (options.writeManifest) {
    manifestPath = path.join(path.resolve(options.projectDir), 'project.json');
    writeUtf8Atomically(manifestPath, `${JSON.stringify(updatedManifest, null, 2)}\n`);
    manifestWritten = true;
  }

  return {
    binaryPath: cloneResult.binaryPath,
    variant: cloneResult.variant,
    manifest: updatedManifest,
    outputs: cloneResult.outputs,
    tracks: newVoiceoverTracks,
    subtitles: newSubtitles,
    timingIssues,
    hasTimingIssues: timingIssues.length > 0,
    commandDurationMs: cloneResult.commandDurationMs,
    warnings: cloneResult.warnings,
    manifestWritten,
    ...(manifestPath ? { manifestPath } : {}),
  };
}
