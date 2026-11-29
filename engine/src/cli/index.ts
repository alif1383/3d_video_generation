import { existsSync } from 'node:fs';
import { copyFile, mkdir, readdir, readFile, writeFile } from 'node:fs/promises';
import path from 'node:path';
import { fileURLToPath } from 'node:url';
import {
  applyRenderPresetToManifest,
  getRenderPreset,
  parseRenderStage,
  type ApplyRenderPresetOptions,
} from '../core/renderPresets.js';
import {
  computeEffectiveFrameGenFps,
  isValidVideoGenDimension,
  isValidWanFrameCount,
  validateProjectManifest,
  WAN_DEFAULT_FPS,
  WAN_DEFAULT_FRAMES,
  WAN_DEFAULT_HEIGHT,
  WAN_DEFAULT_WIDTH,
} from '../core/schema.js';
import type {
  AudioTrack,
  ContactSheetShot,
  ExportFps,
  ExportResolution,
  FrameGenConfig,
  FrameGenVariantEntry,
  FrameSequenceShot,
  KeyframesManifest,
  LipSyncBackendId,
  ProjectFrameGenIndex,
  ProjectManifest,
  RenderQualityStage,
  SubtitleCue,
  ThemeId,
  UpscaleConfig,
  UpscaleScale,
  UpscaleStage,
  VideoGenBackend,
  VideoGenConfig,
  VideoGenMode,
} from '../core/types.js';
import {
  detectFfmpegTools,
  encodePngSequenceWithFfmpeg,
  probeMediaWithFfprobe,
} from '../exporter/ffmpegOptional.js';
import {
  clampExportFps,
  resolveExportResolution,
  validateExportFps,
} from '../exporter/webCodecsMp4.js';
import {
  buildVariantId,
  formatBenchmarkMarkdown,
  readProjectFrameGenIndex,
  runFrameGenSweep,
  setupTools,
  type ExecRunner,
} from '../framegen/index.js';
import {
  DEFAULT_LIPSYNC_BACKEND,
  matchShotVoiceoverTrack,
  probeLipSyncBackends,
  runProjectLipSync,
} from '../lipsync/index.js';
import { sliceContactSheetFile } from '../slicer/nodeSlice.js';
import { getTheme, hasTheme, listThemes } from '../themes/index.js';
import {
  ComfyUiWan22Backend,
  DEFAULT_NEGATIVE_PROMPT,
  DEFAULT_WAN22_MODEL_LABEL,
  detectHardwareProfile,
  getVideoGenPromptPreset,
  inspectInstalledWan22Models,
  isWan22Ti2v5bModel,
  listVideoGenPromptPresets,
  parseGpuVendorPreference,
  probeRocmRuntime,
  probeVideoGenRuntime,
  resolveVideoGenRuntimePaths,
  setupVideoGenRuntime,
  WAN22_TI2V_5B_MODEL_ID,
  type GpuVendorPreference,
  type HardwareProfile,
  type VideoGenPromptPresetId,
  type VideoGenRuntimeProbeResult,
  type VideoGenSetupMode,
  type Wan22ModelInspection,
} from '../videogen/index.js';
import {
  DEFAULT_HERO_ASPECT_RATIO,
  DEFAULT_HERO_IMAGE_SIZE,
  MAX_REFERENCE_IMAGES,
  stageHeroFrame,
  validateHeroImageModel,
  type HeroFileReference,
  type HeroImageAspectRatio,
  type HeroImageClientFactory,
  type HeroImageModel,
  type HeroImageSize,
} from '../character/index.js';
import {
  cloneProjectVoiceovers,
  createDesignedVoice,
  deleteVoice,
  getVoice,
  listVoices,
  normalizeVoiceId,
  remixVoice,
  runVoiceClonerDoctor,
  setupVoiceCloner,
  synthesizeProjectVoiceovers,
  validateTtsModel,
  type GeminiTtsModel,
  type GeminiVoicesClientFactory,
  type VoiceClonerDevice,
  type VoiceClonerVariant,
} from '../voiceover/index.js';
import {
  readStudioUserConfig,
  resolveStudioConfigPath,
  writeStudioUserConfig,
} from '../core/userConfig.js';
import { runStudioDoctor } from './doctor.js';
import { runHeadlessBrowserExport } from './headlessExport.js';

/* -------------------------------------------------------------------------- */
/* Parsed CLI Command Contracts                                               */
/* -------------------------------------------------------------------------- */

export interface HelpCommand {
  command: 'help';
  topic?: string;
}

export interface FramegenSetupCommand {
  command: 'framegen-setup';
  engine: 'nihui' | 'tntwise' | 'all';
  withUpscaler: boolean;
  force: boolean;
}

export interface SliceCommand {
  command: 'slice';
  project?: string;
  shot?: string;
  sheet?: string;
  cols?: number;
  rows?: number;
  out?: string;
  stabilize: boolean;
  colorMatch: boolean;
  readingOrder?: 'row-major' | 'col-major';
  frameCount?: number;
  insetPx?: number;
}

export interface FramegenRunCommand {
  command: 'framegen-run';
  project: string;
  shot?: string;
  model: string;
  inbetweens: number[];
  sourceFps?: number;
  upscale?: UpscaleScale;
  upscaleStage: UpscaleStage;
  upscaleModel?: string;
  uhd: boolean;
  tta: boolean;
  gpuId: number;
}

export interface SweepCommand {
  command: 'sweep';
  project: string;
  shot?: string;
  models: string[];
  inbetweens: number[];
  sourceFps?: number;
  loopCount: number;
  upscale?: UpscaleScale;
  upscaleStage: UpscaleStage;
  upscaleModel?: string;
  uhd: boolean;
  tta: boolean;
  gpuId: number;
  exportQuad: boolean;
  exportFps: ExportFps[];
  resolution: ExportResolution;
}

export interface VoiceoverCommand {
  command: 'voiceover';
  project: string;
  model?: GeminiTtsModel;
  writeManifest: boolean;
  strict: boolean;
  force: boolean;
  apiKey?: string;
  delayBetweenApiCallsMs: number;
}

export interface ExportCommand {
  command: 'export';
  project: string;
  shot?: string;
  variant?: string;
  fps: ExportFps;
  resolution: ExportResolution;
  quad?: string[];
  sourceFps?: number;
  loopCount?: number;
  benchmarkOnly: boolean;
  theme?: string;
  cas?: number;
  hud?: boolean;
  out?: string;
  encoder: 'webcodecs' | 'ffmpeg';
}

export interface InitProjectCommand {
  command: 'init-project';
  name: string;
  theme: ThemeId;
  sheet: string;
  cols: number;
  rows: number;
  sourceFps: number;
  fps: ExportFps;
  title?: string;
}

export interface DevCommand {
  command: 'dev';
  port: number;
  host: string;
  project?: string;
}

export interface VideogenProbeCommand {
  command: 'videogen-probe';
  runtimeDir?: string;
  gpuVendor: GpuVendorPreference;
  json: boolean;
}

export interface VideogenSetupCommand {
  command: 'videogen-setup';
  mode: VideoGenSetupMode;
  runtimeDir?: string;
  gpuVendor: GpuVendorPreference;
  force: boolean;
  saveConfig?: boolean;
}

export interface VideogenPresetsCommand {
  command: 'videogen-presets';
}

export interface VideogenGenerateCommand {
  command: 'videogen-generate';
  project: string;
  shot?: string;
  shots?: string[];
  mode?: VideoGenMode;
  prompt?: string;
  preset?: VideoGenPromptPresetId;
  negativePrompt?: string;
  image?: string;
  endImage?: string;
  audio?: string;
  width?: number;
  height?: number;
  frames?: number;
  fps?: number;
  steps?: number;
  cfg?: number;
  shift?: number;
  seed?: number;
  useLightningLora: boolean;
  tiledVae: boolean;
  model?: string;
  lowVram?: boolean;
  rifeInbetweens?: number;
  rifeModel: string;
  upscale?: UpscaleScale;
  upscaleStage: UpscaleStage;
  upscaleModel?: string;
  gpuId: number;
  exportMp4: boolean;
  resolution: ExportResolution;
  exportFps?: ExportFps;
  runtimeDir?: string;
  comfyUrl?: string;
}

export type VoiceDesignGender = 'male' | 'female' | 'neutral';
export type VoiceDesignListType = 'prebuilt' | 'prompted' | 'replicated';

export interface VoiceDesignCreateCommand {
  command: 'voice-design-create';
  name: string;
  prompt: string;
  gender?: VoiceDesignGender;
  language?: string;
  model: GeminiTtsModel;
  previewOut?: string;
  apiKey?: string;
  json: boolean;
}

export interface VoiceDesignRemixCommand {
  command: 'voice-design-remix';
  base: string;
  prompt: string;
  name?: string;
  gender?: VoiceDesignGender;
  language?: string;
  model: GeminiTtsModel;
  previewOut?: string;
  apiKey?: string;
  json: boolean;
}

export interface VoiceDesignListCommand {
  command: 'voice-design-list';
  type?: VoiceDesignListType;
  language?: string;
  gender?: VoiceDesignGender;
  search?: string;
  pageSize: number;
  apiKey?: string;
  json: boolean;
}

export interface VoiceDesignGetCommand {
  command: 'voice-design-get';
  id: string;
  previewOut?: string;
  apiKey?: string;
  json: boolean;
}

export interface VoiceDesignDeleteCommand {
  command: 'voice-design-delete';
  id: string;
  apiKey?: string;
  json: boolean;
}

export interface StageHeroCommand {
  command: 'stage-hero';
  prompt: string;
  out: string;
  refs: HeroFileReference[];
  model: HeroImageModel;
  aspect: HeroImageAspectRatio;
  size: HeroImageSize;
  width?: number;
  height?: number;
  previousId?: string;
  apiKey?: string;
  json: boolean;
}

export interface RenderCommand {
  command: 'render';
  project: string;
  stage: RenderQualityStage;
  withRife?: boolean;
  fastLora?: boolean;
  autoS2V?: boolean;
  lowVram?: boolean;
  model?: string;
  skipLipSync: boolean;
  lipSyncBackend?: LipSyncBackendId;
  upscale?: '2x' | 'none';
  out?: string;
  dryRun: boolean;
  json: boolean;
  runtimeDir?: string;
  comfyUrl?: string;
}

export interface LipSyncProbeCommand {
  command: 'lipsync-probe';
  backend?: LipSyncBackendId;
  runtimeDir?: string;
  gpuVendor: GpuVendorPreference;
  json: boolean;
}

export interface LipSyncRunCommand {
  command: 'lipsync-run';
  project: string;
  shot?: string;
  backend?: LipSyncBackendId;
  inferenceSteps?: number;
  guidanceScale?: number;
  padPx?: number;
  runtimeDir?: string;
  gpuVendor: GpuVendorPreference;
  comfyUrl?: string;
  json: boolean;
}

export interface VoiceCloneDoctorCommand {
  command: 'voice-clone-doctor';
  device?: VoiceClonerDevice;
  binPath?: string;
  json: boolean;
}

export interface VoiceCloneSetupCommand {
  command: 'voice-clone-setup';
  repoUrl?: string;
  fromLocal?: string;
  installDir?: string;
  runtimeDir?: string;
  branch?: string;
  force: boolean;
  skipVenv: boolean;
  json: boolean;
}

export interface DoctorCommand {
  command: 'doctor';
  runtimeDir?: string;
  gpuVendor: GpuVendorPreference;
  json: boolean;
}

export interface ConfigGetCommand {
  command: 'config-get';
  json: boolean;
}

export interface ConfigSetCommand {
  command: 'config-set';
  runtimeDir?: string;
  voiceClonerDir?: string;
  toolsDir?: string;
  voiceClonerRepoUrl?: string;
  json: boolean;
}

export interface VoiceCloneCloneCommand {
  command: 'voice-clone-clone';
  project: string;
  speakerRefs: Record<string, string>;
  variant: VoiceClonerVariant;
  exaggeration?: number;
  cfgWeight?: number;
  temperature?: number;
  seed?: number;
  device?: VoiceClonerDevice;
  writeManifest: boolean;
  fitShots: boolean;
  offline: boolean;
  binPath?: string;
  json: boolean;
}

export type ParsedCliCommand =
  | HelpCommand
  | DoctorCommand
  | ConfigGetCommand
  | ConfigSetCommand
  | FramegenSetupCommand
  | SliceCommand
  | FramegenRunCommand
  | SweepCommand
  | VoiceoverCommand
  | VoiceDesignCreateCommand
  | VoiceDesignRemixCommand
  | VoiceDesignListCommand
  | VoiceDesignGetCommand
  | VoiceDesignDeleteCommand
  | StageHeroCommand
  | RenderCommand
  | LipSyncProbeCommand
  | LipSyncRunCommand
  | VoiceCloneDoctorCommand
  | VoiceCloneSetupCommand
  | VoiceCloneCloneCommand
  | ExportCommand
  | InitProjectCommand
  | DevCommand
  | VideogenProbeCommand
  | VideogenSetupCommand
  | VideogenPresetsCommand
  | VideogenGenerateCommand;

/* -------------------------------------------------------------------------- */
/* Pure Flag Parsing Helpers                                                  */
/* -------------------------------------------------------------------------- */

interface RawParsedTokens {
  positionals: string[];
  flags: Map<string, string | boolean>;
  multiFlags: Map<string, Array<string | boolean>>;
}

const BOOLEAN_FLAGS = new Set<string>([
  'help',
  'h',
  'json',
  'with-upscaler',
  'force',
  'no-stabilize',
  'no-color-match',
  'uhd',
  'tta',
  'export-quad',
  'write-manifest',
  'strict',
  'benchmark-only',
  'no-hud',
  'no-lora',
  'no-tiled-vae',
  'export',
  'with-rife',
  'fast-lora',
  'auto-s2v',
  'low-vram',
  'skip-lipsync',
  'dry-run',
  'fit-shots',
  'offline',
  'save-config',
  'skip-venv',
]);

const OPTIONAL_BOOL_VALUE_FLAGS = new Set<string>(['hud']);

function isBooleanLiteralToken(value: string): boolean {
  const lower = value.toLowerCase();
  return lower === '0' || lower === '1' || lower === 'true' || lower === 'false';
}

function appendMultiFlag(
  multiFlags: Map<string, Array<string | boolean>>,
  key: string,
  val: string | boolean,
): void {
  const list = multiFlags.get(key);
  if (list) {
    list.push(val);
  } else {
    multiFlags.set(key, [val]);
  }
}

function tokenizeFlags(args: readonly string[]): RawParsedTokens {
  const positionals: string[] = [];
  const flags = new Map<string, string | boolean>();
  const multiFlags = new Map<string, Array<string | boolean>>();

  for (let i = 0; i < args.length; i++) {
    const token = args[i];
    if (token === '--') {
      positionals.push(...args.slice(i + 1));
      break;
    }

    if (token.startsWith('--')) {
      const body = token.slice(2);
      const eqIdx = body.indexOf('=');
      if (eqIdx >= 0) {
        const key = body.slice(0, eqIdx);
        const val = body.slice(eqIdx + 1);
        flags.set(key, val);
        appendMultiFlag(multiFlags, key, val);
      } else if (OPTIONAL_BOOL_VALUE_FLAGS.has(body)) {
        const next = args[i + 1];
        if (next !== undefined && !next.startsWith('--') && isBooleanLiteralToken(next)) {
          flags.set(body, next);
          appendMultiFlag(multiFlags, body, next);
          i += 1;
        } else {
          flags.set(body, true);
          appendMultiFlag(multiFlags, body, true);
        }
      } else if (BOOLEAN_FLAGS.has(body)) {
        flags.set(body, true);
        appendMultiFlag(multiFlags, body, true);
      } else {
        const next = args[i + 1];
        if (next === undefined || next.startsWith('--')) {
          flags.set(body, true);
          appendMultiFlag(multiFlags, body, true);
        } else {
          flags.set(body, next);
          appendMultiFlag(multiFlags, body, next);
          i += 1;
        }
      }
      continue;
    }

    if (token === '-h') {
      flags.set('help', true);
      appendMultiFlag(multiFlags, 'help', true);
      continue;
    }

    positionals.push(token);
  }

  return { positionals, flags, multiFlags };
}

function getStringFlag(flags: Map<string, string | boolean>, name: string): string | undefined {
  const val = flags.get(name);
  if (typeof val === 'string') {
    const trimmed = val.trim();
    return trimmed.length > 0 ? trimmed : undefined;
  }
  return undefined;
}

function requireStringFlag(flags: Map<string, string | boolean>, name: string, ctx: string): string {
  const val = getStringFlag(flags, name);
  if (!val) {
    throw new Error(`${ctx}: missing required flag --${name}`);
  }
  return val;
}

function getBooleanFlag(flags: Map<string, string | boolean>, name: string): boolean {
  const val = flags.get(name);
  if (val === true) return true;
  if (typeof val === 'string') {
    return val === '1' || val.toLowerCase() === 'true' || val.toLowerCase() === 'yes';
  }
  return false;
}

function parsePositiveNumberFlag(
  flags: Map<string, string | boolean>,
  name: string,
  ctx: string,
): number | undefined {
  const raw = getStringFlag(flags, name);
  if (raw === undefined) return undefined;
  const num = Number(raw);
  if (!Number.isFinite(num) || num <= 0) {
    throw new Error(`${ctx}: --${name} must be a positive number, received "${raw}"`);
  }
  return num;
}

function parsePositiveIntFlag(
  flags: Map<string, string | boolean>,
  name: string,
  ctx: string,
): number | undefined {
  const raw = getStringFlag(flags, name);
  if (raw === undefined) return undefined;
  const num = Number(raw);
  if (!Number.isInteger(num) || num <= 0) {
    throw new Error(`${ctx}: --${name} must be a positive integer, received "${raw}"`);
  }
  return num;
}

function parseNonNegativeNumberFlag(
  flags: Map<string, string | boolean>,
  name: string,
  ctx: string,
): number | undefined {
  const raw = getStringFlag(flags, name);
  if (raw === undefined) return undefined;
  const num = Number(raw);
  if (!Number.isFinite(num) || num < 0) {
    throw new Error(`${ctx}: --${name} must be a non-negative number, received "${raw}"`);
  }
  return num;
}

function parseNonNegativeIntFlag(
  flags: Map<string, string | boolean>,
  name: string,
  ctx: string,
): number | undefined {
  const raw = getStringFlag(flags, name);
  if (raw === undefined) return undefined;
  const num = Number(raw);
  if (!Number.isInteger(num) || num < 0) {
    throw new Error(`${ctx}: --${name} must be a non-negative integer, received "${raw}"`);
  }
  return num;
}

function parseOptionalIntFlag(
  flags: Map<string, string | boolean>,
  name: string,
  ctx: string,
): number | undefined {
  const raw = getStringFlag(flags, name);
  if (raw === undefined) return undefined;
  const num = Number(raw);
  if (!Number.isInteger(num)) {
    throw new Error(`${ctx}: --${name} must be an integer, received "${raw}"`);
  }
  return num;
}

function parseIntFlag(
  flags: Map<string, string | boolean>,
  name: string,
  defaultValue: number,
  ctx: string,
): number {
  const raw = getStringFlag(flags, name);
  if (raw === undefined) return defaultValue;
  const num = Number(raw);
  if (!Number.isInteger(num)) {
    throw new Error(`${ctx}: --${name} must be an integer, received "${raw}"`);
  }
  return num;
}

function parseInbetweensList(raw: string, ctx: string): number[] {
  const parts = raw
    .split(',')
    .map((s) => s.trim())
    .filter((s) => s.length > 0);
  if (parts.length === 0) {
    throw new Error(`${ctx}: --inbetweens must contain at least one non-negative integer`);
  }
  const values: number[] = [];
  for (const part of parts) {
    const num = Number(part);
    if (!Number.isInteger(num) || num < 0) {
      throw new Error(`${ctx}: invalid in-between count "${part}" in --inbetweens`);
    }
    if (!values.includes(num)) {
      values.push(num);
    }
  }
  return values;
}

function parseUpscaleScale(raw: string | undefined, ctx: string): UpscaleScale | undefined {
  if (!raw) return undefined;
  const cleaned = raw.trim().toLowerCase().replace(/x$/, '');
  if (cleaned === '2') return 2;
  if (cleaned === '4') return 4;
  throw new Error(`${ctx}: --upscale must be 2 or 4 (or 2x/4x), received "${raw}"`);
}

function parseUpscaleStage(raw: string | undefined, ctx: string): UpscaleStage {
  if (!raw) return 'pre';
  const normalized = raw.trim().toLowerCase();
  if (normalized === 'pre' || normalized === 'post') {
    return normalized;
  }
  throw new Error(`${ctx}: --upscale-stage must be "pre" or "post", received "${raw}"`);
}

function parseCommaStrings(raw: string | undefined): string[] {
  if (!raw) return [];
  return raw
    .split(',')
    .map((s) => s.trim())
    .filter((s) => s.length > 0);
}

function parseVoiceDesignGender(
  raw: string | undefined,
  ctx: string,
): VoiceDesignGender | undefined {
  if (raw === undefined) return undefined;
  const normalized = raw.trim().toLowerCase();
  if (normalized === 'male' || normalized === 'female' || normalized === 'neutral') {
    return normalized;
  }
  throw new Error(`${ctx}: --gender must be "male", "female", or "neutral", received "${raw}"`);
}

function parseVoiceDesignListType(
  raw: string | undefined,
  ctx: string,
): VoiceDesignListType | undefined {
  if (raw === undefined) return undefined;
  const normalized = raw.trim().toLowerCase();
  if (normalized === 'prebuilt' || normalized === 'prompted' || normalized === 'replicated') {
    return normalized;
  }
  throw new Error(
    `${ctx}: --type must be "prebuilt", "prompted", or "replicated", received "${raw}"`,
  );
}

function parseGpuVendorFlag(
  flags: Map<string, string | boolean>,
  ctx: string,
): GpuVendorPreference {
  const raw = flags.get('gpu');
  if (raw === true) {
    throw new Error(`${ctx}: --gpu requires a value (auto, nvidia, amd, apple, cpu)`);
  }
  try {
    return parseGpuVendorPreference(typeof raw === 'string' ? raw : undefined);
  } catch (err) {
    const message = err instanceof Error ? err.message : String(err);
    throw new Error(`${ctx}: ${message}`);
  }
}

const HERO_IMAGE_SIZES = new Set<string>(['512', '1K', '2K', '4K']);

function parseHeroImageSize(raw: string | undefined, ctx: string): HeroImageSize {
  if (raw === undefined) return DEFAULT_HERO_IMAGE_SIZE;
  const normalized = raw.trim().toUpperCase();
  if (HERO_IMAGE_SIZES.has(normalized)) {
    return normalized as HeroImageSize;
  }
  throw new Error(`${ctx}: --size must be "512", "1K", "2K", or "4K", received "${raw}"`);
}

function parseHeroAspectRatio(raw: string | undefined, ctx: string): HeroImageAspectRatio {
  if (raw === undefined) return DEFAULT_HERO_ASPECT_RATIO;
  const trimmed = raw.trim();
  if (!/^[1-9]\d*:[1-9]\d*$/.test(trimmed)) {
    throw new Error(
      `${ctx}: --aspect must be a W:H ratio (e.g. "16:9", "4:3", "1:1"), received "${raw}"`,
    );
  }
  return trimmed as HeroImageAspectRatio;
}

const PATH_LIKE_PREFIX_RE = /^(?:[a-zA-Z]:[\\/]|[\\/]|[.]{1,2}[\\/])/;

/**
 * Parse a `stage-hero --ref` argument accepting either a plain file path (`path/to/img.jpg`,
 * `C:\path\img.jpg`) or `Label=path/to/img.jpg`. Only `=` acts as a label separator (never `:`),
 * preserving Windows drive letters safely.
 */
export function parseHeroRefSpec(raw: string, ctx = 'stage-hero'): HeroFileReference {
  const trimmed = raw.trim();
  if (trimmed.length === 0) {
    throw new Error(`${ctx}: --ref value must be non-empty`);
  }

  const eqIdx = trimmed.indexOf('=');
  if (eqIdx < 0) {
    return { path: trimmed };
  }

  const beforeEq = trimmed.slice(0, eqIdx).trim();
  const afterEq = trimmed.slice(eqIdx + 1).trim();

  if (PATH_LIKE_PREFIX_RE.test(beforeEq)) {
    return { path: trimmed };
  }

  if (beforeEq.length === 0) {
    throw new Error(`${ctx}: invalid --ref "${raw}": label before "=" must be non-empty`);
  }
  if (afterEq.length === 0) {
    throw new Error(`${ctx}: invalid --ref "${raw}": file path after "=" must be non-empty`);
  }

  return {
    label: beforeEq,
    path: afterEq,
  };
}

const VALID_LIPSYNC_BACKENDS = new Set<LipSyncBackendId>(['latentsync', 'musetalk', 'wan22-s2v']);
const VALID_VOICE_CLONER_VARIANTS = new Set<VoiceClonerVariant>(['turbo', 'original']);
const VALID_VOICE_CLONER_DEVICES = new Set<VoiceClonerDevice>([
  'auto',
  'rocm',
  'cuda',
  'mps',
  'cpu',
]);

function parseLipSyncBackendFlag(
  raw: string | undefined,
  ctx: string,
): LipSyncBackendId | undefined {
  if (raw === undefined) return undefined;
  const normalized = raw.trim().toLowerCase() as LipSyncBackendId;
  if (VALID_LIPSYNC_BACKENDS.has(normalized)) {
    return normalized;
  }
  throw new Error(
    `${ctx}: --backend must be "latentsync", "musetalk", or "wan22-s2v", received "${raw}"`,
  );
}

function parseRenderUpscaleMode(
  raw: string | undefined,
  ctx: string,
): '2x' | 'none' | undefined {
  if (raw === undefined) return undefined;
  const normalized = raw.trim().toLowerCase();
  if (normalized === '2x' || normalized === '2') {
    return '2x';
  }
  if (normalized === 'none') {
    return 'none';
  }
  throw new Error(`${ctx}: --upscale must be "2x" or "none", received "${raw}"`);
}

function parseVoiceClonerVariantFlag(
  raw: string | undefined,
  ctx: string,
): VoiceClonerVariant {
  if (raw === undefined) return 'turbo';
  const normalized = raw.trim().toLowerCase() as VoiceClonerVariant;
  if (VALID_VOICE_CLONER_VARIANTS.has(normalized)) {
    return normalized;
  }
  throw new Error(`${ctx}: --variant must be "turbo" or "original", received "${raw}"`);
}

function parseVoiceClonerDeviceFlag(
  raw: string | undefined,
  ctx: string,
): VoiceClonerDevice | undefined {
  if (raw === undefined) return undefined;
  const normalized = raw.trim().toLowerCase() as VoiceClonerDevice;
  if (VALID_VOICE_CLONER_DEVICES.has(normalized)) {
    return normalized;
  }
  throw new Error(
    `${ctx}: --device must be "auto", "rocm", "cuda", "mps", or "cpu", received "${raw}"`,
  );
}

/**
 * Parse a `voice-clone clone --ref Speaker=path.wav` entry reusing Windows-safe `=`-only parsing
 * so drive-letter paths like `JASON=d:\path\jason.wav` work reliably on Windows.
 */
export function parseSpeakerRefSpec(
  raw: string,
  ctx = 'voice-clone clone',
): { speaker: string; path: string } {
  const parsed = parseHeroRefSpec(raw, ctx);
  if (!parsed.label || parsed.label.trim().length === 0) {
    throw new Error(
      `${ctx}: invalid --ref "${raw}": expected "Speaker=path.wav" format using "=" separator`,
    );
  }
  return {
    speaker: parsed.label.trim(),
    path: parsed.path,
  };
}

/* -------------------------------------------------------------------------- */
/* Unified CLI Argument Parser                                                */
/* -------------------------------------------------------------------------- */

export function parseCliArgs(argv: readonly string[]): ParsedCliCommand {
  if (argv.length === 0 || argv[0] === '--help' || argv[0] === '-h' || argv[0] === 'help') {
    return { command: 'help', topic: argv[1] };
  }

  const primary = argv[0];

  if (primary === 'framegen') {
    const sub = argv[1];
    if (!sub || sub === '--help' || sub === '-h') {
      return { command: 'help', topic: 'framegen' };
    }
    const { flags } = tokenizeFlags(argv.slice(2));
    if (getBooleanFlag(flags, 'help')) {
      return { command: 'help', topic: `framegen ${sub}` };
    }

    if (sub === 'setup') {
      const engineRaw = (getStringFlag(flags, 'engine') ?? 'all').toLowerCase();
      if (engineRaw !== 'nihui' && engineRaw !== 'tntwise' && engineRaw !== 'all') {
        throw new Error(
          `framegen setup: --engine must be "nihui", "tntwise", or "all", received "${engineRaw}"`,
        );
      }
      return {
        command: 'framegen-setup',
        engine: engineRaw,
        withUpscaler: getBooleanFlag(flags, 'with-upscaler'),
        force: getBooleanFlag(flags, 'force'),
      };
    }

    if (sub === 'run') {
      const ctx = 'framegen run';
      const project = requireStringFlag(flags, 'project', ctx);
      const model = requireStringFlag(flags, 'model', ctx);
      const inbetweensRaw = requireStringFlag(flags, 'inbetweens', ctx);
      return {
        command: 'framegen-run',
        project,
        shot: getStringFlag(flags, 'shot'),
        model,
        inbetweens: parseInbetweensList(inbetweensRaw, ctx),
        sourceFps: parsePositiveNumberFlag(flags, 'source-fps', ctx),
        upscale: parseUpscaleScale(getStringFlag(flags, 'upscale'), ctx),
        upscaleStage: parseUpscaleStage(getStringFlag(flags, 'upscale-stage'), ctx),
        upscaleModel: getStringFlag(flags, 'upscale-model'),
        uhd: getBooleanFlag(flags, 'uhd'),
        tta: getBooleanFlag(flags, 'tta'),
        gpuId: parseIntFlag(flags, 'gpu', 0, ctx),
      };
    }

    throw new Error(`Unknown framegen subcommand "${sub}". Expected "setup" or "run".`);
  }

  if (primary === 'videogen') {
    const sub = argv[1];
    if (!sub || sub === '--help' || sub === '-h') {
      return { command: 'help', topic: 'videogen' };
    }
    const { flags } = tokenizeFlags(argv.slice(2));
    if (getBooleanFlag(flags, 'help')) {
      return { command: 'help', topic: `videogen ${sub}` };
    }

    if (sub === 'probe') {
      return {
        command: 'videogen-probe',
        runtimeDir: getStringFlag(flags, 'runtime-dir'),
        gpuVendor: parseGpuVendorFlag(flags, 'videogen probe'),
        json: getBooleanFlag(flags, 'json'),
      };
    }

    if (sub === 'setup') {
      const modeRaw = (getStringFlag(flags, 'mode') ?? 't2v').toLowerCase();
      if (
        modeRaw !== 't2v' &&
        modeRaw !== 'i2v' &&
        modeRaw !== 's2v' &&
        modeRaw !== 'ti2v-5b' &&
        modeRaw !== 'all'
      ) {
        throw new Error(
          `videogen setup: --mode must be "t2v", "i2v", "s2v", "ti2v-5b", or "all", received "${modeRaw}"`,
        );
      }
      const saveConfig = getBooleanFlag(flags, 'save-config');
      return {
        command: 'videogen-setup',
        mode: modeRaw,
        runtimeDir: getStringFlag(flags, 'runtime-dir'),
        gpuVendor: parseGpuVendorFlag(flags, 'videogen setup'),
        force: getBooleanFlag(flags, 'force'),
        ...(saveConfig ? { saveConfig: true } : {}),
      };
    }

    if (sub === 'presets') {
      return {
        command: 'videogen-presets',
      };
    }

    if (sub === 'generate') {
      const ctx = 'videogen generate';
      const project = requireStringFlag(flags, 'project', ctx);
      const rawShot = getStringFlag(flags, 'shot') ?? getStringFlag(flags, 'shots');
      const allShots = getBooleanFlag(flags, 'all');
      let shot: string | undefined;
      let shots: string[] | undefined;
      if (rawShot !== undefined && !allShots) {
        const parsedShots = rawShot
          .split(',')
          .map((s) => s.trim())
          .filter((s) => s.length > 0);
        if (parsedShots.length === 0) {
          throw new Error(`${ctx}: invalid shot id "${rawShot}"`);
        }
        for (const s of parsedShots) {
          if (!/^[a-zA-Z0-9][a-zA-Z0-9._-]*$/.test(s) || s.includes('..')) {
            throw new Error(`${ctx}: invalid shot id "${s}"`);
          }
        }
        shot = parsedShots[0];
        if (parsedShots.length > 1) {
          shots = parsedShots;
        }
      }

      const modeRaw = getStringFlag(flags, 'mode')?.toLowerCase();
      let mode: VideoGenMode | undefined;
      if (modeRaw !== undefined) {
        if (modeRaw !== 't2v' && modeRaw !== 'i2v' && modeRaw !== 's2v') {
          throw new Error(`${ctx}: --mode must be "t2v", "i2v", or "s2v", received "${modeRaw}"`);
        }
        mode = modeRaw;
      }

      const presetRaw = getStringFlag(flags, 'preset');
      let preset: VideoGenPromptPresetId | undefined;
      if (presetRaw !== undefined) {
        const matched = getVideoGenPromptPreset(presetRaw);
        if (!matched) {
          const validIds = listVideoGenPromptPresets()
            .map((p) => p.id)
            .join(', ');
          throw new Error(
            `${ctx}: unknown --preset "${presetRaw}". Available presets: ${validIds}`,
          );
        }
        preset = matched.id;
      }

      const width = parsePositiveIntFlag(flags, 'width', ctx);
      if (width !== undefined && !isValidVideoGenDimension(width)) {
        throw new Error(
          `${ctx}: --width must be an integer divisible by 16 in [256, 2048], received "${width}"`,
        );
      }

      const height = parsePositiveIntFlag(flags, 'height', ctx);
      if (height !== undefined && !isValidVideoGenDimension(height)) {
        throw new Error(
          `${ctx}: --height must be an integer divisible by 16 in [256, 2048], received "${height}"`,
        );
      }

      const frames = parsePositiveIntFlag(flags, 'frames', ctx);
      if (frames !== undefined && !isValidWanFrameCount(frames)) {
        throw new Error(
          `${ctx}: --frames must be an integer >= 5 matching 4k + 1 (e.g. 5, 9, ..., 49, 81), received "${frames}"`,
        );
      }

      const modelFlag = getStringFlag(flags, 'model');
      const lowVramFlag = getBooleanFlag(flags, 'low-vram');
      const steps = parsePositiveIntFlag(flags, 'steps', ctx);
      const minSteps = mode === 's2v' || lowVramFlag || isWan22Ti2v5bModel(modelFlag) ? 1 : 2;
      if (steps !== undefined && steps < minSteps) {
        throw new Error(`${ctx}: --steps must be an integer >= ${minSteps}, received "${steps}"`);
      }

      const exportFpsRaw = getStringFlag(flags, 'export-fps');
      const exportFps =
        exportFpsRaw !== undefined ? validateExportFps(Number(exportFpsRaw)) : undefined;

      return {
        command: 'videogen-generate',
        project,
        ...(shot !== undefined ? { shot } : {}),
        ...(shots !== undefined ? { shots } : {}),
        mode,
        prompt: getStringFlag(flags, 'prompt'),
        preset,
        negativePrompt: getStringFlag(flags, 'negative') ?? getStringFlag(flags, 'negative-prompt'),
        image: getStringFlag(flags, 'image'),
        endImage: getStringFlag(flags, 'end-image'),
        audio: getStringFlag(flags, 'audio'),
        width,
        height,
        frames,
        fps: parsePositiveNumberFlag(flags, 'fps', ctx),
        steps,
        cfg: parseNonNegativeNumberFlag(flags, 'cfg', ctx),
        shift: parseNonNegativeNumberFlag(flags, 'shift', ctx),
        seed: parseOptionalIntFlag(flags, 'seed', ctx),
        useLightningLora: !getBooleanFlag(flags, 'no-lora'),
        tiledVae: !getBooleanFlag(flags, 'no-tiled-vae'),
        ...(modelFlag !== undefined ? { model: modelFlag } : {}),
        ...(lowVramFlag ? { lowVram: true } : {}),
        rifeInbetweens: parseNonNegativeIntFlag(flags, 'rife-inbetweens', ctx),
        rifeModel: getStringFlag(flags, 'rife-model') ?? 'rife-v4.26',
        upscale: parseUpscaleScale(getStringFlag(flags, 'upscale'), ctx),
        upscaleStage: parseUpscaleStage(getStringFlag(flags, 'upscale-stage'), ctx),
        upscaleModel: getStringFlag(flags, 'upscale-model'),
        gpuId: parseIntFlag(flags, 'gpu', 0, ctx),
        exportMp4: getBooleanFlag(flags, 'export'),
        resolution: resolveExportResolution(getStringFlag(flags, 'resolution') ?? '1080p'),
        exportFps,
        runtimeDir: getStringFlag(flags, 'runtime-dir'),
        comfyUrl: getStringFlag(flags, 'comfy-url'),
      };
    }

    throw new Error(
      `Unknown videogen subcommand "${sub}". Expected "probe", "setup", "presets", or "generate".`,
    );
  }

  if (primary === 'slice') {
    const ctx = 'slice';
    const { flags } = tokenizeFlags(argv.slice(1));
    if (getBooleanFlag(flags, 'help')) {
      return { command: 'help', topic: 'slice' };
    }

    const project = getStringFlag(flags, 'project');
    const sheet = getStringFlag(flags, 'sheet');
    if (!project && !sheet) {
      throw new Error('slice: specify either --project <name> or --sheet <path> --cols <c> --rows <r> --out <dir>');
    }
    if (project && sheet) {
      throw new Error('slice: specify either --project or --sheet, not both');
    }

    let cols: number | undefined;
    let rows: number | undefined;
    let out: string | undefined;

    if (sheet) {
      cols = parsePositiveIntFlag(flags, 'cols', ctx);
      rows = parsePositiveIntFlag(flags, 'rows', ctx);
      out = requireStringFlag(flags, 'out', ctx);
      if (cols === undefined) throw new Error('slice: --cols is required with --sheet');
      if (rows === undefined) throw new Error('slice: --rows is required with --sheet');
    }

    const readingOrderRaw = getStringFlag(flags, 'reading-order');
    if (
      readingOrderRaw !== undefined &&
      readingOrderRaw !== 'row-major' &&
      readingOrderRaw !== 'col-major'
    ) {
      throw new Error(`slice: --reading-order must be "row-major" or "col-major"`);
    }

    const insetRaw = getStringFlag(flags, 'inset');
    let insetPx: number | undefined;
    if (insetRaw !== undefined) {
      const parsed = Number(insetRaw);
      if (!Number.isFinite(parsed) || parsed < 0) {
        throw new Error(`slice: --inset must be a non-negative number, received "${insetRaw}"`);
      }
      insetPx = parsed;
    }

    return {
      command: 'slice',
      project,
      shot: getStringFlag(flags, 'shot'),
      sheet,
      cols,
      rows,
      out,
      stabilize: !getBooleanFlag(flags, 'no-stabilize'),
      colorMatch: !getBooleanFlag(flags, 'no-color-match'),
      readingOrder: readingOrderRaw,
      frameCount: parsePositiveIntFlag(flags, 'frame-count', ctx),
      insetPx,
    };
  }

  if (primary === 'sweep') {
    const ctx = 'sweep';
    const { flags } = tokenizeFlags(argv.slice(1));
    if (getBooleanFlag(flags, 'help')) {
      return { command: 'help', topic: 'sweep' };
    }

    const project = requireStringFlag(flags, 'project', ctx);
    const models = parseCommaStrings(getStringFlag(flags, 'models') ?? 'rife-v4.6,rife-v4.26');
    if (models.length === 0) {
      throw new Error('sweep: --models must list at least one model');
    }
    const inbetweens = parseInbetweensList(
      getStringFlag(flags, 'inbetweens') ?? '0,1,2,3,5',
      ctx,
    );
    const exportFpsRaw = parseCommaStrings(getStringFlag(flags, 'export-fps'));
    const exportFps: ExportFps[] = exportFpsRaw.map((raw) => validateExportFps(Number(raw)));

    return {
      command: 'sweep',
      project,
      shot: getStringFlag(flags, 'shot'),
      models,
      inbetweens,
      sourceFps: parsePositiveNumberFlag(flags, 'source-fps', ctx),
      loopCount: parsePositiveNumberFlag(flags, 'loop', ctx) ?? 2,
      upscale: parseUpscaleScale(getStringFlag(flags, 'upscale'), ctx),
      upscaleStage: parseUpscaleStage(getStringFlag(flags, 'upscale-stage'), ctx),
      upscaleModel: getStringFlag(flags, 'upscale-model'),
      uhd: getBooleanFlag(flags, 'uhd'),
      tta: getBooleanFlag(flags, 'tta'),
      gpuId: parseIntFlag(flags, 'gpu', 0, ctx),
      exportQuad: getBooleanFlag(flags, 'export-quad'),
      exportFps,
      resolution: resolveExportResolution(getStringFlag(flags, 'resolution') ?? '1080p'),
    };
  }

  if (primary === 'voiceover') {
    const ctx = 'voiceover';
    const { flags } = tokenizeFlags(argv.slice(1));
    if (getBooleanFlag(flags, 'help')) {
      return { command: 'help', topic: 'voiceover' };
    }

    const project = requireStringFlag(flags, 'project', ctx);
    const modelRaw = getStringFlag(flags, 'model');
    const model = modelRaw ? validateTtsModel(modelRaw) : undefined;
    const delayMs = parseIntFlag(flags, 'delay-ms', 0, ctx);
    if (delayMs < 0) {
      throw new Error('voiceover: --delay-ms must be >= 0');
    }

    return {
      command: 'voiceover',
      project,
      model,
      writeManifest: getBooleanFlag(flags, 'write-manifest'),
      strict: getBooleanFlag(flags, 'strict'),
      force: getBooleanFlag(flags, 'force'),
      apiKey: getStringFlag(flags, 'api-key'),
      delayBetweenApiCallsMs: delayMs,
    };
  }

  if (primary === 'voice-design') {
    const sub = argv[1];
    if (!sub || sub === '--help' || sub === '-h') {
      return { command: 'help', topic: 'voice-design' };
    }
    const { flags } = tokenizeFlags(argv.slice(2));
    if (getBooleanFlag(flags, 'help')) {
      return { command: 'help', topic: `voice-design ${sub}` };
    }

    if (sub === 'create') {
      const ctx = 'voice-design create';
      const name = requireStringFlag(flags, 'name', ctx);
      const prompt = requireStringFlag(flags, 'prompt', ctx);
      const model = validateTtsModel(getStringFlag(flags, 'model'));
      return {
        command: 'voice-design-create',
        name,
        prompt,
        gender: parseVoiceDesignGender(getStringFlag(flags, 'gender'), ctx),
        language: getStringFlag(flags, 'language') ?? getStringFlag(flags, 'language-code'),
        model,
        previewOut: getStringFlag(flags, 'preview-out'),
        apiKey: getStringFlag(flags, 'api-key'),
        json: getBooleanFlag(flags, 'json'),
      };
    }

    if (sub === 'remix') {
      const ctx = 'voice-design remix';
      const base = requireStringFlag(flags, 'base', ctx);
      const prompt = requireStringFlag(flags, 'prompt', ctx);
      const model = validateTtsModel(getStringFlag(flags, 'model'));
      return {
        command: 'voice-design-remix',
        base,
        prompt,
        name: getStringFlag(flags, 'name'),
        gender: parseVoiceDesignGender(getStringFlag(flags, 'gender'), ctx),
        language: getStringFlag(flags, 'language') ?? getStringFlag(flags, 'language-code'),
        model,
        previewOut: getStringFlag(flags, 'preview-out'),
        apiKey: getStringFlag(flags, 'api-key'),
        json: getBooleanFlag(flags, 'json'),
      };
    }

    if (sub === 'list') {
      const ctx = 'voice-design list';
      const pageSize = parsePositiveIntFlag(flags, 'page-size', ctx) ?? 50;
      return {
        command: 'voice-design-list',
        type: parseVoiceDesignListType(getStringFlag(flags, 'type'), ctx),
        language: getStringFlag(flags, 'language') ?? getStringFlag(flags, 'language-code'),
        gender: parseVoiceDesignGender(getStringFlag(flags, 'gender'), ctx),
        search: getStringFlag(flags, 'search'),
        pageSize,
        apiKey: getStringFlag(flags, 'api-key'),
        json: getBooleanFlag(flags, 'json'),
      };
    }

    if (sub === 'get') {
      const ctx = 'voice-design get';
      const id = normalizeVoiceId(requireStringFlag(flags, 'id', ctx));
      return {
        command: 'voice-design-get',
        id,
        previewOut: getStringFlag(flags, 'preview-out'),
        apiKey: getStringFlag(flags, 'api-key'),
        json: getBooleanFlag(flags, 'json'),
      };
    }

    if (sub === 'delete') {
      const ctx = 'voice-design delete';
      const id = normalizeVoiceId(requireStringFlag(flags, 'id', ctx));
      return {
        command: 'voice-design-delete',
        id,
        apiKey: getStringFlag(flags, 'api-key'),
        json: getBooleanFlag(flags, 'json'),
      };
    }

    throw new Error(
      `Unknown voice-design action "${sub}". Expected "create", "remix", "list", "get", or "delete".`,
    );
  }

  if (primary === 'stage-hero') {
    const ctx = 'stage-hero';
    const { flags, multiFlags } = tokenizeFlags(argv.slice(1));
    if (getBooleanFlag(flags, 'help')) {
      return { command: 'help', topic: 'stage-hero' };
    }

    const prompt = requireStringFlag(flags, 'prompt', ctx);
    const out = requireStringFlag(flags, 'out', ctx);
    const rawRefs = multiFlags.get('ref') ?? [];
    const refs: HeroFileReference[] = rawRefs.map((entry) => {
      if (typeof entry !== 'string') {
        throw new Error(`${ctx}: --ref requires a file path (or Label=path)`);
      }
      return parseHeroRefSpec(entry, ctx);
    });
    if (refs.length > MAX_REFERENCE_IMAGES) {
      throw new Error(
        `${ctx}: too many --ref flags (${refs.length}); maximum supported is ${MAX_REFERENCE_IMAGES}`,
      );
    }

    const model = validateHeroImageModel(getStringFlag(flags, 'model'));
    const aspect = parseHeroAspectRatio(getStringFlag(flags, 'aspect'), ctx);
    const size = parseHeroImageSize(getStringFlag(flags, 'size'), ctx);
    const width = parsePositiveIntFlag(flags, 'width', ctx);
    const height = parsePositiveIntFlag(flags, 'height', ctx);

    return {
      command: 'stage-hero',
      prompt,
      out,
      refs,
      model,
      aspect,
      size,
      width,
      height,
      previousId: getStringFlag(flags, 'previous-id'),
      apiKey: getStringFlag(flags, 'api-key'),
      json: getBooleanFlag(flags, 'json'),
    };
  }

  if (primary === 'render') {
    const ctx = 'render';
    const { flags } = tokenizeFlags(argv.slice(1));
    if (getBooleanFlag(flags, 'help')) {
      return { command: 'help', topic: 'render' };
    }

    const project = requireStringFlag(flags, 'project', ctx);
    const rawStageFlag = flags.get('stage');
    if (rawStageFlag === true) {
      throw new Error(`${ctx}: --stage requires a value ("draft" or "final")`);
    }
    const stageRaw = getStringFlag(flags, 'stage');
    let stage: RenderQualityStage;
    try {
      stage = parseRenderStage(stageRaw);
    } catch (err) {
      const message = err instanceof Error ? err.message : String(err);
      throw new Error(`${ctx}: ${message}`);
    }

    const rawLipSyncBackend = getStringFlag(flags, 'lipsync-backend');
    const lipSyncBackend = parseLipSyncBackendFlag(rawLipSyncBackend, ctx);
    const upscale = parseRenderUpscaleMode(getStringFlag(flags, 'upscale'), ctx);
    const lowVram = getBooleanFlag(flags, 'low-vram');
    const model = getStringFlag(flags, 'model');

    return {
      command: 'render',
      project,
      stage,
      withRife: getBooleanFlag(flags, 'with-rife') ? true : undefined,
      fastLora: getBooleanFlag(flags, 'fast-lora') ? true : undefined,
      autoS2V: getBooleanFlag(flags, 'auto-s2v') ? true : undefined,
      ...(lowVram ? { lowVram: true } : {}),
      ...(model !== undefined ? { model } : {}),
      skipLipSync: getBooleanFlag(flags, 'skip-lipsync'),
      lipSyncBackend,
      upscale,
      out: getStringFlag(flags, 'out'),
      dryRun: getBooleanFlag(flags, 'dry-run'),
      json: getBooleanFlag(flags, 'json'),
      runtimeDir: getStringFlag(flags, 'runtime-dir'),
      comfyUrl: getStringFlag(flags, 'comfy-url'),
    };
  }

  if (primary === 'lipsync') {
    const sub = argv[1];
    if (!sub || sub === '--help' || sub === '-h') {
      return { command: 'help', topic: 'lipsync' };
    }
    const { flags } = tokenizeFlags(argv.slice(2));
    if (getBooleanFlag(flags, 'help')) {
      return { command: 'help', topic: `lipsync ${sub}` };
    }

    if (sub === 'probe') {
      const ctx = 'lipsync probe';
      return {
        command: 'lipsync-probe',
        backend: parseLipSyncBackendFlag(getStringFlag(flags, 'backend'), ctx),
        runtimeDir: getStringFlag(flags, 'runtime-dir'),
        gpuVendor: parseGpuVendorFlag(flags, ctx),
        json: getBooleanFlag(flags, 'json'),
      };
    }

    if (sub === 'run') {
      const ctx = 'lipsync run';
      const project = requireStringFlag(flags, 'project', ctx);
      return {
        command: 'lipsync-run',
        project,
        shot: getStringFlag(flags, 'shot'),
        backend: parseLipSyncBackendFlag(getStringFlag(flags, 'backend'), ctx),
        inferenceSteps: parsePositiveIntFlag(flags, 'steps', ctx),
        guidanceScale: parseNonNegativeNumberFlag(flags, 'guidance', ctx),
        padPx: parseOptionalIntFlag(flags, 'pad', ctx),
        runtimeDir: getStringFlag(flags, 'runtime-dir'),
        gpuVendor: parseGpuVendorFlag(flags, ctx),
        comfyUrl: getStringFlag(flags, 'comfy-url'),
        json: getBooleanFlag(flags, 'json'),
      };
    }

    throw new Error(`Unknown lipsync subcommand "${sub}". Expected "probe" or "run".`);
  }

  if (primary === 'voice-clone') {
    const sub = argv[1];
    if (!sub || sub === '--help' || sub === '-h') {
      return { command: 'help', topic: 'voice-clone' };
    }
    const { flags, multiFlags } = tokenizeFlags(argv.slice(2));
    if (getBooleanFlag(flags, 'help')) {
      return { command: 'help', topic: `voice-clone ${sub}` };
    }

    if (sub === 'doctor') {
      const ctx = 'voice-clone doctor';
      return {
        command: 'voice-clone-doctor',
        device: parseVoiceClonerDeviceFlag(getStringFlag(flags, 'device'), ctx),
        binPath: getStringFlag(flags, 'bin'),
        json: getBooleanFlag(flags, 'json'),
      };
    }

    if (sub === 'setup') {
      return {
        command: 'voice-clone-setup',
        repoUrl: getStringFlag(flags, 'repo'),
        fromLocal: getStringFlag(flags, 'from-local'),
        installDir: getStringFlag(flags, 'dir'),
        runtimeDir: getStringFlag(flags, 'runtime-dir'),
        branch: getStringFlag(flags, 'branch'),
        force: getBooleanFlag(flags, 'force'),
        skipVenv: getBooleanFlag(flags, 'skip-venv'),
        json: getBooleanFlag(flags, 'json'),
      };
    }

    if (sub === 'clone') {
      const ctx = 'voice-clone clone';
      const project = requireStringFlag(flags, 'project', ctx);
      const rawRefs = multiFlags.get('ref') ?? [];
      if (rawRefs.length === 0) {
        throw new Error(
          `${ctx}: at least one --ref Speaker=path.wav flag is required`,
        );
      }

      const speakerRefs: Record<string, string> = {};
      for (const entry of rawRefs) {
        if (typeof entry !== 'string') {
          throw new Error(`${ctx}: --ref requires a "Speaker=path.wav" value`);
        }
        const parsedRef = parseSpeakerRefSpec(entry, ctx);
        speakerRefs[parsedRef.speaker] = parsedRef.path;
      }

      const variant = parseVoiceClonerVariantFlag(getStringFlag(flags, 'variant'), ctx);
      const device = parseVoiceClonerDeviceFlag(getStringFlag(flags, 'device'), ctx);

      return {
        command: 'voice-clone-clone',
        project,
        speakerRefs,
        variant,
        exaggeration: parseNonNegativeNumberFlag(flags, 'exaggeration', ctx),
        cfgWeight: parseNonNegativeNumberFlag(flags, 'cfg-weight', ctx),
        temperature: parseNonNegativeNumberFlag(flags, 'temperature', ctx),
        seed: parseOptionalIntFlag(flags, 'seed', ctx),
        device,
        writeManifest: getBooleanFlag(flags, 'write-manifest'),
        fitShots: getBooleanFlag(flags, 'fit-shots'),
        offline: getBooleanFlag(flags, 'offline'),
        binPath: getStringFlag(flags, 'bin'),
        json: getBooleanFlag(flags, 'json'),
      };
    }

    throw new Error(`Unknown voice-clone subcommand "${sub}". Expected "doctor", "setup", or "clone".`);
  }

  if (primary === 'doctor') {
    const { flags } = tokenizeFlags(argv.slice(1));
    if (getBooleanFlag(flags, 'help')) {
      return { command: 'help', topic: 'doctor' };
    }
    return {
      command: 'doctor',
      runtimeDir: getStringFlag(flags, 'runtime-dir'),
      gpuVendor: parseGpuVendorFlag(flags, 'doctor'),
      json: getBooleanFlag(flags, 'json'),
    };
  }

  if (primary === 'config') {
    const sub = argv[1];
    if (!sub || sub === '--help' || sub === '-h') {
      return { command: 'help', topic: 'config' };
    }
    const { flags } = tokenizeFlags(argv.slice(2));
    if (getBooleanFlag(flags, 'help')) {
      return { command: 'help', topic: `config ${sub}` };
    }
    if (sub === 'get') {
      return {
        command: 'config-get',
        json: getBooleanFlag(flags, 'json'),
      };
    }
    if (sub === 'set') {
      return {
        command: 'config-set',
        runtimeDir: getStringFlag(flags, 'runtime-dir'),
        voiceClonerDir: getStringFlag(flags, 'voice-cloner-dir'),
        toolsDir: getStringFlag(flags, 'tools-dir'),
        voiceClonerRepoUrl: getStringFlag(flags, 'voice-cloner-repo'),
        json: getBooleanFlag(flags, 'json'),
      };
    }
    throw new Error(`Unknown config subcommand "${sub}". Expected "get" or "set".`);
  }

  if (primary === 'export') {
    const ctx = 'export';
    const { flags } = tokenizeFlags(argv.slice(1));
    if (getBooleanFlag(flags, 'help')) {
      return { command: 'help', topic: 'export' };
    }

    const project = requireStringFlag(flags, 'project', ctx);
    const fpsRaw = getStringFlag(flags, 'fps');
    const fps = fpsRaw !== undefined ? validateExportFps(Number(fpsRaw)) : 30;
    const resolution = resolveExportResolution(getStringFlag(flags, 'resolution') ?? '1080p');

    const quadRaw = getStringFlag(flags, 'quad');
    const quad = quadRaw ? parseCommaStrings(quadRaw) : undefined;
    if (quad && (quad.length === 0 || quad.length > 4)) {
      throw new Error('export: --quad accepts 1 to 4 comma-separated variant IDs');
    }

    const casRaw = getStringFlag(flags, 'cas');
    let cas: number | undefined;
    if (casRaw !== undefined) {
      const parsed = Number(casRaw);
      if (!Number.isFinite(parsed) || parsed < 0 || parsed > 1) {
        throw new Error(`export: --cas must be a number in [0, 1], received "${casRaw}"`);
      }
      cas = parsed;
    }

    let hud: boolean | undefined;
    if (flags.has('no-hud')) {
      hud = false;
    } else if (flags.has('hud')) {
      const hudVal = flags.get('hud');
      if (hudVal === true) {
        hud = true;
      } else if (typeof hudVal === 'string') {
        hud = hudVal !== '0' && hudVal.toLowerCase() !== 'false';
      }
    }

    const encoderRaw = (getStringFlag(flags, 'encoder') ?? 'webcodecs').toLowerCase();
    if (encoderRaw !== 'webcodecs' && encoderRaw !== 'ffmpeg') {
      throw new Error(`export: --encoder must be "webcodecs" or "ffmpeg", received "${encoderRaw}"`);
    }

    return {
      command: 'export',
      project,
      shot: getStringFlag(flags, 'shot'),
      variant: getStringFlag(flags, 'variant'),
      fps,
      resolution,
      quad,
      sourceFps: parsePositiveNumberFlag(flags, 'source-fps', ctx),
      loopCount: parsePositiveNumberFlag(flags, 'loop', ctx),
      benchmarkOnly: getBooleanFlag(flags, 'benchmark-only'),
      theme: getStringFlag(flags, 'theme'),
      cas,
      hud,
      out: getStringFlag(flags, 'out'),
      encoder: encoderRaw,
    };
  }

  if (primary === 'init-project') {
    const ctx = 'init-project';
    const { positionals, flags } = tokenizeFlags(argv.slice(1));
    if (getBooleanFlag(flags, 'help')) {
      return { command: 'help', topic: 'init-project' };
    }

    const name = positionals[0]?.trim() || getStringFlag(flags, 'name');
    if (!name) {
      throw new Error('init-project: missing required project <name>');
    }
    if (!/^[a-zA-Z0-9][a-zA-Z0-9._-]*$/.test(name) || name.includes('..')) {
      throw new Error(`init-project: invalid project name "${name}"`);
    }

    const theme = (getStringFlag(flags, 'theme') ?? 'gta-vice') as ThemeId;
    if (!hasTheme(theme)) {
      const available = listThemes().map((t) => t.id).join(', ');
      throw new Error(`init-project: unknown theme "${theme}". Available themes: ${available}`);
    }

    const sheet = requireStringFlag(flags, 'sheet', ctx);
    const cols = parsePositiveIntFlag(flags, 'cols', ctx) ?? 3;
    const rows = parsePositiveIntFlag(flags, 'rows', ctx) ?? 3;
    const sourceFps = parsePositiveNumberFlag(flags, 'source-fps', ctx) ?? 5;
    const fpsRaw = getStringFlag(flags, 'fps');
    const fps = fpsRaw !== undefined ? validateExportFps(Number(fpsRaw)) : 30;

    return {
      command: 'init-project',
      name,
      theme,
      sheet,
      cols,
      rows,
      sourceFps,
      fps,
      title: getStringFlag(flags, 'title'),
    };
  }

  if (primary === 'dev') {
    const ctx = 'dev';
    const { flags } = tokenizeFlags(argv.slice(1));
    if (getBooleanFlag(flags, 'help')) {
      return { command: 'help', topic: 'dev' };
    }

    const port = parsePositiveIntFlag(flags, 'port', ctx) ?? 5173;
    return {
      command: 'dev',
      port,
      host: getStringFlag(flags, 'host') ?? '127.0.0.1',
      project: getStringFlag(flags, 'project'),
    };
  }

  throw new Error(`Unknown command "${primary}". Run "pnpm studio --help" for usage.`);
}

/* -------------------------------------------------------------------------- */
/* Project Loading, Auto-Slicing & Init-Project Scaffolding                   */
/* -------------------------------------------------------------------------- */

async function loadValidatedProject(
  repoRoot: string,
  projectName: string,
): Promise<{ projectDir: string; manifestPath: string; manifest: ProjectManifest }> {
  const projectDir = path.join(path.resolve(repoRoot), 'projects', projectName);
  const manifestPath = path.join(projectDir, 'project.json');
  if (!existsSync(manifestPath)) {
    throw new Error(`Project manifest not found: "${manifestPath}"`);
  }
  const raw = await readFile(manifestPath, 'utf8');
  const parsed = JSON.parse(raw) as unknown;
  const validation = validateProjectManifest(parsed);
  if (!validation.valid || !validation.manifest) {
    throw new Error(
      `Invalid project manifest "${manifestPath}":\n  - ${validation.errors.join('\n  - ')}`,
    );
  }
  return { projectDir, manifestPath, manifest: validation.manifest };
}

function selectInterpolatableShots(
  manifest: ProjectManifest,
  shotId?: string,
): Array<ContactSheetShot | FrameSequenceShot> {
  const candidates = manifest.shots.filter(
    (s): s is ContactSheetShot | FrameSequenceShot =>
      s.type === 'contact_sheet' || s.type === 'frame_sequence',
  );
  if (shotId) {
    const match = candidates.find((s) => s.id === shotId);
    if (!match) {
      throw new Error(
        `Shot "${shotId}" not found or is not a contact_sheet/frame_sequence in project "${manifest.id}".`,
      );
    }
    return [match];
  }
  if (candidates.length === 0) {
    throw new Error(`Project "${manifest.id}" contains no contact_sheet or frame_sequence shots.`);
  }
  return candidates;
}

const SUPPORTED_FRAME_EXTENSIONS = new Set<string>(['.png', '.jpg', '.jpeg', '.webp']);

async function ensureShotKeyframes(
  projectDir: string,
  shot: ContactSheetShot | FrameSequenceShot,
  overrides: { stabilize?: boolean; colorMatch?: boolean; forceSlice?: boolean } = {},
): Promise<{ keyframePaths: string[]; keyframesDir: string; sourcePath: string }> {
  if (shot.type === 'frame_sequence') {
    const absDir = path.resolve(projectDir, shot.framesDir);
    if (!existsSync(absDir)) {
      throw new Error(`Frame sequence directory not found for shot "${shot.id}": "${absDir}"`);
    }

    let files: string[];
    if (shot.frameFiles && shot.frameFiles.length > 0) {
      files = shot.frameFiles;
    } else {
      const kfManifestPath = path.join(absDir, 'keyframes.json');
      let fromManifest: string[] | undefined;
      if (existsSync(kfManifestPath)) {
        try {
          const parsed = JSON.parse(await readFile(kfManifestPath, 'utf8')) as Partial<KeyframesManifest>;
          if (Array.isArray(parsed.keyframes) && parsed.keyframes.length > 0) {
            const names = parsed.keyframes
              .map((k) => (typeof k?.filename === 'string' ? k.filename.trim() : ''))
              .filter((name) => name.length > 0);
            if (names.length > 0) {
              fromManifest = names;
            }
          }
        } catch {
          // Fall back to canonical naming or directory discovery
        }
      }

      if (fromManifest && fromManifest.length > 0) {
        files = fromManifest;
      } else {
        const canonical = Array.from(
          { length: shot.frameCount },
          (_, i) => `${String(i + 1).padStart(4, '0')}.png`,
        );
        if (canonical.length > 0 && existsSync(path.resolve(absDir, canonical[0]))) {
          files = canonical;
        } else {
          const dirEntries = await readdir(absDir, { withFileTypes: true });
          const discovered = dirEntries
            .filter(
              (entry) =>
                entry.isFile() &&
                SUPPORTED_FRAME_EXTENSIONS.has(path.extname(entry.name).toLowerCase()),
            )
            .map((entry) => entry.name)
            .sort((a, b) => a.localeCompare(b, undefined, { numeric: true }));
          files = discovered.length > 0 ? discovered : canonical;
        }
      }
    }

    const keyframePaths = files.map((f) => path.resolve(absDir, f));
    const missingPath = keyframePaths.find((p) => !existsSync(p));
    if (missingPath) {
      throw new Error(
        `Missing frame sequence keyframe "${missingPath}" for shot "${shot.id}". ` +
          `Generate or populate frames inside "${absDir}" first.`,
      );
    }

    const relLabel = shot.framesDir.replace(/\\/g, '/').replace(/^\.\//, '');
    return {
      keyframePaths,
      keyframesDir: relLabel,
      sourcePath: relLabel,
    };
  }

  const keyframesOutDir = path.join(projectDir, '.framegen', shot.id, 'keyframes');
  const keyframesManifestPath = path.join(keyframesOutDir, 'keyframes.json');

  if (!overrides.forceSlice && existsSync(keyframesManifestPath)) {
    const parsed = JSON.parse(await readFile(keyframesManifestPath, 'utf8')) as KeyframesManifest;
    const paths = parsed.keyframes.map((k) => path.join(keyframesOutDir, k.filename));
    if (paths.length > 0 && paths.every((p) => existsSync(p))) {
      return {
        keyframePaths: paths,
        keyframesDir: `.framegen/${shot.id}/keyframes`,
        sourcePath: shot.src,
      };
    }
  }

  const absSheetPath = path.resolve(projectDir, shot.src);
  if (!existsSync(absSheetPath)) {
    throw new Error(`Contact sheet asset not found for shot "${shot.id}": "${absSheetPath}"`);
  }

  const sliced = await sliceContactSheetFile({
    inputPath: absSheetPath,
    outputDir: keyframesOutDir,
    shotId: shot.id,
    sourcePathLabel: shot.src,
    sliceOptions: {
      ...shot.grid,
      ...shot.sliceOptions,
      ...(overrides.stabilize !== undefined ? { stabilize: overrides.stabilize } : {}),
      ...(overrides.colorMatch !== undefined ? { colorMatch: overrides.colorMatch } : {}),
    },
  });

  return {
    keyframePaths: sliced.keyframePaths,
    keyframesDir: `.framegen/${shot.id}/keyframes`,
    sourcePath: shot.src,
  };
}

export interface InitProjectScaffoldOptions {
  repoRoot: string;
  name: string;
  theme: ThemeId;
  sheet: string;
  cols: number;
  rows: number;
  sourceFps: number;
  fps?: ExportFps;
  title?: string;
}

export interface InitProjectScaffoldResult {
  projectDir: string;
  manifestPath: string;
  sheetDestPath?: string;
  manifest: ProjectManifest;
}

function defaultBgmForTheme(theme: ThemeId): AudioTrack['type'] extends string ? AudioTrack : never {
  if (theme === 'gta-vice') {
    return {
      id: 'bgm_main',
      type: 'procedural',
      role: 'bgm',
      cue: 'miami-synthwave-bgm',
      startSec: 0,
      durationSec: 12,
      gain: 0.45,
      fadeInSec: 0.5,
      fadeOutSec: 1.0,
      duckOnVoiceover: true,
    };
  }
  if (theme === 'anime-action') {
    return {
      id: 'bgm_main',
      type: 'procedural',
      role: 'bgm',
      cue: 'chase-tension-bgm',
      startSec: 0,
      durationSec: 12,
      gain: 0.45,
      fadeInSec: 0.3,
      fadeOutSec: 0.8,
      duckOnVoiceover: true,
    };
  }
  return {
    id: 'bgm_main',
    type: 'procedural',
    role: 'bgm',
    cue: 'cinematic-drone',
    startSec: 0,
    durationSec: 12,
    gain: 0.42,
    fadeInSec: 0.5,
    fadeOutSec: 1.0,
    duckOnVoiceover: true,
  };
}

/**
 * Scaffold a new self-contained Frame-Gen Studio project under `<repoRoot>/projects/<name>`
 * with a schema-validated `project.json` and copied contact sheet asset.
 */
export async function initProjectScaffold(
  options: InitProjectScaffoldOptions,
): Promise<InitProjectScaffoldResult> {
  const absRepoRoot = path.resolve(options.repoRoot);
  const projectDir = path.join(absRepoRoot, 'projects', options.name);
  const assetsDir = path.join(projectDir, 'assets');
  await mkdir(assetsDir, { recursive: true });

  const resolvedSheetPath = path.resolve(options.sheet);
  let relativeSheetSrc: string;
  let sheetDestPath: string | undefined;

  if (existsSync(resolvedSheetPath)) {
    const basename = path.basename(resolvedSheetPath);
    sheetDestPath = path.join(assetsDir, basename);
    if (path.resolve(sheetDestPath) !== resolvedSheetPath) {
      await copyFile(resolvedSheetPath, sheetDestPath);
    }
    relativeSheetSrc = `assets/${basename}`;
  } else if (options.sheet.replace(/\\/g, '/').startsWith('assets/')) {
    relativeSheetSrc = options.sheet.replace(/\\/g, '/');
  } else {
    throw new Error(`Contact sheet file not found: "${options.sheet}"`);
  }

  const themePlugin = getTheme(options.theme);
  if (!themePlugin) {
    const available = listThemes()
      .map((t) => t.id)
      .join(', ');
    throw new Error(`Unknown theme "${options.theme}". Available themes: ${available}`);
  }
  const prettyTitle =
    options.title ??
    options.name
      .split(/[-_]+/)
      .map((word) => (word.length > 0 ? word[0].toUpperCase() + word.slice(1) : ''))
      .join(' ');

  const keyframeCount = options.cols * options.rows;
  const sheetDurationSec = keyframeCount > 1 ? ((keyframeCount - 1) / options.sourceFps) * 2 : 2;
  const totalDuration = 2.0 + sheetDurationSec + 2.0;

  const bgmTrack = defaultBgmForTheme(options.theme);
  if (bgmTrack.type === 'procedural') {
    bgmTrack.durationSec = Number(totalDuration.toFixed(3));
  }

  const manifest: ProjectManifest = {
    version: 1,
    id: options.name,
    title: prettyTitle,
    description: `Scaffolded ${themePlugin.name} contact-sheet project (${options.cols}x${options.rows} @ ${options.sourceFps} FPS).`,
    theme: options.theme,
    width: 1920,
    height: 1080,
    fps: options.fps ?? 30,
    defaultVfx: { ...themePlugin.defaultVfx },
    defaultFrameGen: {
      enabled: true,
      backend: 'rife-ncnn-vulkan',
      model: 'rife-v4.26',
      inbetweens: 3,
      gpuId: 0,
    },
    shots: [
      {
        id: 'intro_card',
        type: 'title_card',
        durationSec: 2.0,
        eyebrow: themePlugin.name.toUpperCase(),
        title: prettyTitle.toUpperCase(),
        subtitle: `${options.cols}x${options.rows} Neural Frame-Gen Showcase`,
        transitionOut: { type: 'crossfade', durationSec: 0.35 },
      },
      {
        id: 'main_contact_sheet',
        type: 'contact_sheet',
        label: 'Primary Contact Sheet',
        src: relativeSheetSrc,
        grid: {
          cols: options.cols,
          rows: options.rows,
          readingOrder: 'row-major',
        },
        sourceFps: options.sourceFps,
        loopCount: 2,
        sliceOptions: {
          stabilize: true,
          colorMatch: true,
        },
        camera: {
          zoomStart: 1.02,
          zoomEnd: 1.08,
          easing: 'easeInOut',
        },
        frameGen: {
          enabled: true,
          backend: 'rife-ncnn-vulkan',
          model: 'rife-v4.26',
          inbetweens: 3,
          gpuId: 0,
        },
        transitionOut: { type: 'fade-black', durationSec: 0.35 },
      },
      {
        id: 'outro_card',
        type: 'title_card',
        durationSec: 2.0,
        eyebrow: 'FRAME-GEN STUDIO',
        title: prettyTitle.toUpperCase(),
        subtitle: 'Powered by Local Vulkan RIFE',
      },
    ],
    audioTracks: [bgmTrack],
  };

  const validation = validateProjectManifest(manifest);
  if (!validation.valid) {
    throw new Error(
      `Internal error: generated manifest failed schema validation: ${validation.errors.join('; ')}`,
    );
  }

  const manifestPath = path.join(projectDir, 'project.json');
  await writeFile(manifestPath, `${JSON.stringify(manifest, null, 2)}\n`, 'utf8');

  return {
    projectDir,
    manifestPath,
    sheetDestPath,
    manifest,
  };
}

/* -------------------------------------------------------------------------- */
/* Sweep Export Variant Picker                                                */
/* -------------------------------------------------------------------------- */

function buildQuadMSweepVariants(
  variants: readonly FrameGenVariantEntry[],
  preferredModel: string,
): string[] {
  const modelVariants = variants
    .filter((v) => v.model === preferredModel)
    .sort((a, b) => a.inbetweens - b.inbetweens);
  const pool = modelVariants.length > 0 ? modelVariants : [...variants].sort((a, b) => a.inbetweens - b.inbetweens);
  if (pool.length <= 4) {
    return pool.map((v) => v.variantId);
  }
  // Prefer [0, 1, 3, 5] when present, otherwise evenly sample 4 across sorted M
  const targetMs = [0, 1, 3, 5];
  const picked: string[] = [];
  for (const m of targetMs) {
    const found = pool.find((v) => v.inbetweens === m && !picked.includes(v.variantId));
    if (found) picked.push(found.variantId);
  }
  for (const v of pool) {
    if (picked.length >= 4) break;
    if (!picked.includes(v.variantId)) picked.push(v.variantId);
  }
  return picked.slice(0, 4);
}

function buildQuadModelCompareVariants(
  variants: readonly FrameGenVariantEntry[],
  models: readonly string[],
): string[] {
  if (models.length < 2) return [];
  const [mA, mB] = [models[0], models[1]];
  const sharedMs = Array.from(
    new Set(
      variants
        .filter((v) => v.inbetweens > 0 && v.model === mA)
        .map((v) => v.inbetweens)
        .filter((m) => variants.some((v2) => v2.model === mB && v2.inbetweens === m)),
    ),
  ).sort((a, b) => a - b);

  const chosenMs =
    sharedMs.includes(3) && sharedMs.includes(5)
      ? [3, 5]
      : sharedMs.slice(-2);

  const picked: string[] = [];
  for (const m of chosenMs) {
    const vA = variants.find((v) => v.model === mA && v.inbetweens === m);
    const vB = variants.find((v) => v.model === mB && v.inbetweens === m);
    if (vA) picked.push(vA.variantId);
    if (vB) picked.push(vB.variantId);
  }
  return picked.slice(0, 4);
}

/* -------------------------------------------------------------------------- */
/* CLI Usage Documentation                                                    */
/* -------------------------------------------------------------------------- */

export function formatCliHelp(): string {
  return [
    'Frame-Gen Studio CLI — Real-Motion Wan 2.2 VideoGen, Contact-Sheet & Local Vulkan RIFE Engine',
    '',
    'Usage: pnpm studio <command> [options]',
    '',
    'Commands:',
    '  doctor [--runtime-dir <dir>] [--gpu <auto|nvidia|amd|apple|cpu>] [--json]',
    '  config get [--json]',
    '  config set [--runtime-dir <dir>] [--voice-cloner-dir <dir>] [--tools-dir <dir>] [--voice-cloner-repo <url>] [--json]',
    '  videogen probe [--runtime-dir <dir>] [--gpu <auto|nvidia|amd|apple|cpu>] [--json]',
    '  videogen setup [--mode t2v|i2v|s2v|ti2v-5b|all] [--runtime-dir <dir>] [--gpu <auto|nvidia|amd|apple|cpu>] [--save-config] [--force]',
    '  videogen presets',
    '  videogen generate --project <name> --shot <id> --mode <t2v|i2v|s2v> [--model wan2.2-14b-fp8|wan2.2-ti2v-5b] [--low-vram]',
    '                    [--prompt "..."] [--preset <id>] [--negative "..."] [--image <path>] [--audio <path>]',
    '                    [--width 832] [--height 480] [--frames 49] [--fps 16] [--steps 4] [--cfg 1] [--shift 5]',
    '                    [--seed <n>] [--no-lora] [--no-tiled-vae] [--rife-inbetweens <M>] [--rife-model rife-v4.26]',
    '                    [--upscale 2|4] [--upscale-stage pre|post] [--export] [--resolution 720p|1080p]',
    '                    [--runtime-dir <dir>] [--comfy-url <url>]',
    '  stage-hero --prompt <text> --out <path.png> [--ref <path> [--ref <label=path> ...]]',
    '             [--model gemini-3-pro-image|gemini-nano-banana-2.1] [--aspect 16:9] [--size 2K]',
    '             [--width <px>] [--height <px>] [--previous-id <interactionId>] [--api-key <key>] [--json]',
    '  framegen setup [--engine nihui|tntwise|all] [--with-upscaler] [--force]',
    '  slice --project <name> [--shot <id>] [--no-stabilize] [--no-color-match]',
    '  slice --sheet <path> --cols <c> --rows <r> --out <dir> [--no-stabilize] [--no-color-match]',
    '  framegen run --project <name> [--shot <id>] --model <rife-v4.6|rife-v4.26> --inbetweens <0,1,2,3,5>',
    '               [--source-fps <n>] [--upscale 2|4] [--upscale-stage pre|post] [--uhd] [--tta]',
    '  sweep --project <name> [--shot <id>] --models rife-v4.6,rife-v4.26 --inbetweens 0,1,2,3,5',
    '        [--source-fps 5] [--loop 2] [--upscale 2] [--upscale-stage pre] [--export-quad]',
    '        [--export-fps 20,30] [--resolution 720p|1080p]',
    '  render --project <name> --stage <draft|final> [--low-vram] [--model wan2.2-ti2v-5b|wan2.2-14b-fp8] [--with-rife] [--fast-lora] [--auto-s2v] [--skip-lipsync]',
    '         [--lipsync-backend latentsync|musetalk|wan22-s2v] [--upscale 2x|none] [--out <path.mp4>]',
    '         [--dry-run] [--json]',
    '  lipsync probe [--backend latentsync|musetalk|wan22-s2v] [--runtime-dir <dir>]',
    '                [--gpu <auto|nvidia|amd|apple|cpu>] [--json]',
    '  lipsync run --project <name> [--shot <id>] [--backend latentsync|musetalk|wan22-s2v]',
    '              [--runtime-dir <dir>] [--json]',
    '  voiceover --project <name> [--model gemini-3.8-flash-tts|gemini-3.8-flash-lite-tts] [--write-manifest]',
    '  voice-clone doctor [--device auto|rocm|cuda|mps|cpu] [--bin <path>] [--json]',
    '  voice-clone setup [--repo <github-url>] [--from-local <dir>] [--dir <installDir>] [--runtime-dir <dir>] [--branch main] [--force] [--skip-venv] [--json]',
    '  voice-clone clone --project <name> --ref <Speaker=path.wav> [--ref <Speaker2=path2.wav> ...]',
    '                    [--variant turbo|original] [--exaggeration <n>] [--cfg-weight <n>]',
    '                    [--temperature <n>] [--seed <n>] [--device auto|rocm|cuda|mps|cpu]',
    '                    [--write-manifest] [--fit-shots] [--bin <path>] [--json]',
    '  voice-design create --name <displayName> --prompt <description> [--gender male|female]',
    '                      [--language en-US] [--model gemini-3.8-flash-tts] [--preview-out <path.wav>]',
    '                      [--api-key <key>] [--json]',
    '  voice-design remix --base <voiceIdOrName> --prompt <instructions> [--name <displayName>]',
    '                     [--gender male|female] [--language en-US] [--model gemini-3.8-flash-tts]',
    '                     [--preview-out <path.wav>] [--api-key <key>] [--json]',
    '  voice-design list [--type prebuilt|prompted|replicated] [--language en-US] [--gender male|female]',
    '                    [--search <query>] [--page-size 50] [--api-key <key>] [--json]',
    '  voice-design get --id <voiceId> [--preview-out <path.wav>] [--api-key <key>] [--json]',
    '  voice-design delete --id <voiceId> [--api-key <key>] [--json]',
    '  export --project <name> [--variant <id>] [--fps 20|24|30|60] [--resolution 720p|1080p]',
    '         [--quad <v1,v2,v3,v4>] [--source-fps <n>] [--loop <n>] [--theme <id>] [--cas <0..1>]',
    '         [--out <path>] [--encoder webcodecs|ffmpeg]',
    '  init-project <name> --theme <gta-vice|cinema-clean|anime-action|cyberpunk-hud>',
    '               --sheet <path> [--cols 3] [--rows 3] [--source-fps 5]',
    '  dev [--port 5173] [--project vice-sunset-chase]',
  ].join('\n');
}

function logModelInspectionSummary(
  inspection: Wan22ModelInspection,
  log: (line: string) => void,
): void {
  log(`Wan 2.2 models dir: ${inspection.modelsDir}`);
  const groups = [
    { name: 'shared', group: inspection.shared },
    { name: 't2v', group: inspection.t2v },
    { name: 'i2v', group: inspection.i2v },
    { name: 's2v', group: inspection.s2v },
    ...(inspection.ti2v5b ? [{ name: 'ti2v-5b', group: inspection.ti2v5b }] : []),
  ] as const;

  for (const { name, group } of groups) {
    const total = group.installed.length + group.missing.length;
    const status = group.complete ? 'COMPLETE' : 'INCOMPLETE';
    log(`  [${name}] ${group.installed.length}/${total} (${status})`);
    for (const file of group.installed) {
      const gb = (file.sizeBytes / (1024 * 1024 * 1024)).toFixed(2);
      log(`    [OK]      ${file.spec.relativePath} (${gb} GB)`);
    }
    for (const file of group.missing) {
      const approxGb = (file.spec.approximateBytes / (1024 * 1024 * 1024)).toFixed(2);
      log(`    [MISSING] ${file.spec.relativePath} (~${approxGb} GB)`);
    }
  }

  log(
    `Ready modes (4-step LightX2V LoRA): ${inspection.readyModes.length > 0 ? inspection.readyModes.join(', ') : 'none'}`,
  );
  log(
    `Base ready modes (without LoRA):    ${inspection.baseReadyModes.length > 0 ? inspection.baseReadyModes.join(', ') : 'none'}`,
  );
  log(
    `Low-VRAM TI2V-5B ready (6-8 GB):    ${inspection.ti2v5bReady ? 'YES (t2v, i2v)' : 'no'}`,
  );
}

function logHardwareProfileSummary(
  hardware: HardwareProfile,
  log: (line: string) => void,
): void {
  log(`Hardware: ${hardware.vendor} (${hardware.backend}, detected via ${hardware.detectedBy})`);
  if (hardware.gpuName) {
    const details: string[] = [];
    if (hardware.vramGb !== undefined) {
      details.push(`${hardware.vramGb} GB VRAM`);
    }
    if (hardware.rocmArch) {
      details.push(`arch=${hardware.rocmArch}`);
    }
    if (hardware.driverVersion) {
      details.push(`driver=${hardware.driverVersion}`);
    }
    const suffix = details.length > 0 ? ` (${details.join(', ')})` : '';
    log(`  GPU: ${hardware.gpuName}${suffix}`);
  } else if (hardware.vramGb !== undefined) {
    log(`  Memory: ${hardware.vramGb} GB`);
  }
  log(`  PyTorch wheel index: ${hardware.torchIndexUrl ?? 'PyPI default'}`);
  for (const note of hardware.notes) {
    log(`  Note: ${note}`);
  }
}

function formatBackendLabel(backend?: HardwareProfile['backend']): string {
  switch (backend) {
    case 'cuda':
      return 'CUDA';
    case 'mps':
      return 'MPS';
    case 'cpu':
      return 'CPU';
    case 'rocm':
    default:
      return 'ROCm';
  }
}

/**
 * Resolve a shot media path (`inputImage` or `inputAudio`) relative to `projectDir` first,
 * falling back to `repoRoot`, and produce a clean POSIX manifest-relative path when inside `projectDir`.
 */
function resolveProjectMediaPath(
  rawPath: string,
  projectDir: string,
  repoRoot: string,
): { resolved: string; persisted: string } {
  const trimmed = rawPath.trim();
  let resolved: string;
  if (path.isAbsolute(trimmed)) {
    resolved = trimmed;
  } else {
    const projectCandidate = path.resolve(projectDir, trimmed);
    const repoCandidate = path.resolve(repoRoot, trimmed);
    if (existsSync(projectCandidate)) {
      resolved = projectCandidate;
    } else if (existsSync(repoCandidate)) {
      resolved = repoCandidate;
    } else {
      resolved = trimmed;
    }
  }

  let persisted: string;
  if (path.isAbsolute(resolved)) {
    const rel = path.relative(projectDir, resolved);
    if (rel && !rel.startsWith('..') && !path.isAbsolute(rel)) {
      persisted = rel.replace(/\\/g, '/');
    } else {
      persisted = resolved;
    }
  } else {
    persisted = resolved.replace(/\\/g, '/');
  }

  return { resolved, persisted };
}

/* -------------------------------------------------------------------------- */
/* Command Execution Dispatcher                                               */
/* -------------------------------------------------------------------------- */

export interface RunCliOptions {
  repoRoot?: string;
  log?: (line: string) => void;
  /** Optional dependency injection overrides for programmatic callers and tests. */
  videoGenBackend?: VideoGenBackend;
  setupVideoGen?: typeof setupVideoGenRuntime;
  probeVideoGen?: typeof probeVideoGenRuntime;
  detectHardware?: typeof detectHardwareProfile;
  probeRocm?: typeof probeRocmRuntime;
  runFrameGen?: typeof runFrameGenSweep;
  runHeadlessExport?: typeof runHeadlessBrowserExport;
  voicesClientFactory?: GeminiVoicesClientFactory;
  heroImageClientFactory?: HeroImageClientFactory;
  execRunner?: ExecRunner;
  probeLipSync?: typeof probeLipSyncBackends;
  runLipSync?: typeof runProjectLipSync;
}

export async function runCli(
  argv: readonly string[],
  options: RunCliOptions = {},
): Promise<number> {
  const repoRoot = path.resolve(options.repoRoot ?? process.cwd());
  const log = options.log ?? ((line: string) => console.log(line));
  const setupVideoGen = options.setupVideoGen ?? setupVideoGenRuntime;
  const runFrameGen = options.runFrameGen ?? runFrameGenSweep;
  const runHeadlessExport = options.runHeadlessExport ?? runHeadlessBrowserExport;
  const probeLipSync = options.probeLipSync ?? probeLipSyncBackends;
  const runLipSync = options.runLipSync ?? runProjectLipSync;
  const parsed = parseCliArgs(argv);

  switch (parsed.command) {
    case 'help': {
      log(formatCliHelp());
      return 0;
    }

    case 'videogen-probe': {
      let probeResult: VideoGenRuntimeProbeResult;
      if (options.probeVideoGen) {
        probeResult = await options.probeVideoGen({
          repoRoot,
          runtimeDir: parsed.runtimeDir,
          gpuVendor: parsed.gpuVendor,
        });
      } else if (options.probeRocm) {
        const paths = resolveVideoGenRuntimePaths(repoRoot, parsed.runtimeDir);
        const detectFn = options.detectHardware ?? detectHardwareProfile;
        const hardware = await detectFn({ overrideVendor: parsed.gpuVendor });
        const torch = await options.probeRocm(paths.runtimeDir);
        const models = inspectInstalledWan22Models(paths.runtimeDir);
        probeResult = {
          hardware,
          paths,
          models,
          torch,
          gpuAvailable: torch.available,
          deviceName: torch.gpuName,
          torchVersion: torch.torchVersion,
          hipVersion: torch.hipVersion,
          gpuCount: torch.gpuCount,
          vramMb: torch.vramMb,
          reason: torch.reason,
        };
      } else {
        probeResult = await probeVideoGenRuntime({
          repoRoot,
          runtimeDir: parsed.runtimeDir,
          gpuVendor: parsed.gpuVendor,
        });
      }

      if (parsed.json) {
        log(JSON.stringify(probeResult, null, 2));
        return 0;
      }

      const { paths, hardware, torch, models } = probeResult;
      log(`VideoGen runtime dir: ${paths.runtimeDir}`);
      log(`VideoGen cache dir:   ${paths.cacheDir}`);
      log(`ComfyUI directory:    ${paths.comfyDir}`);
      logHardwareProfileSummary(hardware, log);

      const backendLabel = formatBackendLabel(hardware.backend);
      if (torch.available) {
        const vramLabel =
          torch.vramMb !== undefined ? ` (${(torch.vramMb / 1024).toFixed(1)} GB VRAM)` : '';
        const hipSuffix = torch.hipVersion ? ` | HIP ${torch.hipVersion}` : '';
        log(
          `${backendLabel} GPU: READY — ${torch.gpuName ?? hardware.gpuName ?? `${backendLabel} GPU`}${vramLabel} | ` +
            `PyTorch ${torch.torchVersion ?? '?'}${hipSuffix} | devices=${torch.gpuCount}`,
        );
      } else {
        log(`${backendLabel} GPU: NOT READY — ${torch.reason ?? 'unavailable'}`);
      }

      logModelInspectionSummary(models, log);
      return 0;
    }

    case 'videogen-setup': {
      const paths = resolveVideoGenRuntimePaths(repoRoot, parsed.runtimeDir);
      log(
        `Setting up ComfyUI Wan 2.2 runtime (mode=${parsed.mode}, gpu=${parsed.gpuVendor}, runtimeDir=${paths.runtimeDir}, caches=${paths.cacheDir})...`,
      );
      const result = await setupVideoGen({
        repoRoot,
        runtimeDir: parsed.runtimeDir,
        mode: parsed.mode,
        gpuVendor: parsed.gpuVendor,
        force: parsed.force,
        saveConfig: parsed.saveConfig || Boolean(parsed.runtimeDir),
        onProgress: (msg) => log(`  ${msg}`),
      });

      if (result.hardware) {
        logHardwareProfileSummary(result.hardware, log);
      }

      for (const warning of result.warnings) {
        log(`  [WARN] ${warning}`);
      }

      const downloadedCount = result.downloads.filter((d) => !d.skipped).length;
      const skippedCount = result.downloads.filter((d) => d.skipped).length;
      log(
        `Setup complete: runtime=${result.paths.runtimeDir} | caches=${result.paths.cacheDir} | ` +
          `models downloaded=${downloadedCount}, skipped=${skippedCount}`,
      );

      const backendLabel = formatBackendLabel(result.hardware?.backend);
      if (result.rocm.available) {
        log(
          `${backendLabel} GPU: READY — ${result.rocm.gpuName ?? result.hardware?.gpuName ?? `${backendLabel} GPU`} (PyTorch ${result.rocm.torchVersion ?? '?'})`,
        );
      } else {
        log(`${backendLabel} GPU: NOT READY — ${result.rocm.reason ?? 'unavailable'}`);
      }
      logModelInspectionSummary(result.models, log);
      return 0;
    }

    case 'videogen-presets': {
      const presets = listVideoGenPromptPresets();
      log(`Curated VideoGen Prompt Presets (${presets.length}):`);
      for (const preset of presets) {
        log(
          `  ${preset.id} — ${preset.label} [theme=${preset.theme}, mode=${preset.recommendedMode}, ` +
            `${preset.defaultWidth}x${preset.defaultHeight}, ${preset.defaultFrames}f @ ${preset.defaultFps} FPS]`,
        );
        const preview =
          preset.prompt.length > 120 ? `${preset.prompt.slice(0, 117)}...` : preset.prompt;
        log(`    Prompt: ${preview}`);
      }
      return 0;
    }

    case 'videogen-generate': {
      const { projectDir, manifestPath, manifest: initialManifest } = await loadValidatedProject(
        repoRoot,
        parsed.project,
      );

      let targetShotIds: string[];
      if (parsed.shots && parsed.shots.length > 0) {
        targetShotIds = parsed.shots;
      } else if (parsed.shot) {
        targetShotIds = [parsed.shot];
      } else {
        targetShotIds = initialManifest.shots
          .filter(
            (s): s is FrameSequenceShot =>
              s.type === 'frame_sequence' && Boolean(s.videoGen && s.videoGen.enabled !== false),
          )
          .map((s) => s.id);
        if (targetShotIds.length === 0) {
          throw new Error(
            `videogen generate: project "${parsed.project}" has no videoGen-enabled frame_sequence shots. Pass --shot <id> to create or target one.`,
          );
        }
      }

      const backend =
        options.videoGenBackend ??
        new ComfyUiWan22Backend({
          repoRoot,
          runtimeDir: parsed.runtimeDir,
          comfyUrl: parsed.comfyUrl,
          lowVram: parsed.lowVram,
        });

      const runWithOptionalSharedServer = async <T>(fn: () => Promise<T>): Promise<T> => {
        if (targetShotIds.length > 1 && backend instanceof ComfyUiWan22Backend) {
          log(
            `Multi-shot VideoGen batch (${targetShotIds.length} shots: ${targetShotIds.join(', ')}) — keeping ComfyUI warm across all shots...`,
          );
          return await backend.withSharedServer(fn, {
            runtimeDir: parsed.runtimeDir,
            comfyUrl: parsed.comfyUrl,
            lowVram: parsed.lowVram,
            onProgress: (info) => log(`  [${info.phase} ${info.percent}%] ${info.message}`),
          });
        }
        return await fn();
      };

      let currentManifest: ProjectManifest = initialManifest;
      let lastGeneratedVariantId: string | undefined;
      let lastShotId: string = targetShotIds[0];

      const pendingPostRife: Array<{
        shotId: string;
        framesDirRel: string;
        fps: number;
        framePaths: string[];
        rifeM: number;
        upscale?: UpscaleConfig;
      }> = [];

      await runWithOptionalSharedServer(async () => {
        for (let shotIndex = 0; shotIndex < targetShotIds.length; shotIndex++) {
          const targetShotId = targetShotIds[shotIndex];
          lastShotId = targetShotId;
          const existingIdx = currentManifest.shots.findIndex((s) => s.id === targetShotId);
          let existingShot: FrameSequenceShot | undefined;
          if (existingIdx >= 0) {
            const matched = currentManifest.shots[existingIdx];
            if (matched.type !== 'frame_sequence') {
              throw new Error(
                `videogen generate: shot "${targetShotId}" in project "${parsed.project}" has type "${matched.type}"; expected a new shot id or an existing "frame_sequence" shot.`,
              );
            }
            existingShot = matched;
          }

          const preset = parsed.preset ? getVideoGenPromptPreset(parsed.preset) : undefined;
          const existingVg = existingShot?.videoGen;

          const mode: VideoGenMode =
            parsed.mode ??
            (parsed.audio ? 's2v' : undefined) ??
            (parsed.image ? (existingVg?.mode === 's2v' ? 's2v' : 'i2v') : undefined) ??
            existingVg?.mode ??
            preset?.recommendedMode ??
            't2v';

          const prompt = parsed.prompt ?? preset?.prompt ?? existingVg?.prompt;
          if (!prompt || prompt.trim().length === 0) {
            throw new Error(
              `videogen generate: missing prompt for shot "${targetShotId}". ` +
                'Pass --prompt "...", --preset <id>, or configure videoGen.prompt in project.json.',
            );
          }

          const negativePrompt =
            parsed.negativePrompt ??
            (parsed.preset ? preset?.negativePrompt : undefined) ??
            existingVg?.negativePrompt ??
            preset?.negativePrompt ??
            DEFAULT_NEGATIVE_PROMPT;

          let resolvedInputImage: string | undefined;
          let persistedInputImage: string | undefined;
          if (mode === 'i2v' || mode === 's2v') {
            const rawInputImage = parsed.image ?? existingVg?.inputImage;
            if (!rawInputImage || rawInputImage.trim().length === 0) {
              throw new Error(
                `videogen generate: mode="${mode}" requires --image <path> (or shot.videoGen.inputImage in project.json).`,
              );
            }
            const img = resolveProjectMediaPath(rawInputImage, projectDir, repoRoot);
            resolvedInputImage = img.resolved;
            persistedInputImage = img.persisted;
          }

          let resolvedEndImage: string | undefined;
          let persistedEndImage: string | undefined;
          if (mode === 'i2v') {
            const rawEndImage = parsed.endImage ?? existingVg?.endImage;
            if (rawEndImage && rawEndImage.trim().length > 0) {
              const endImg = resolveProjectMediaPath(rawEndImage, projectDir, repoRoot);
              resolvedEndImage = endImg.resolved;
              persistedEndImage = endImg.persisted;
            }
          }

          let resolvedInputAudio: string | undefined;
          let persistedInputAudio: string | undefined;
          if (mode === 's2v') {
            const rawInputAudio = parsed.audio ?? existingVg?.inputAudio;
            if (!rawInputAudio || rawInputAudio.trim().length === 0) {
              throw new Error(
                `videogen generate: mode="s2v" requires --audio <path> (or shot.videoGen.inputAudio in project.json).`,
              );
            }
            const aud = resolveProjectMediaPath(rawInputAudio, projectDir, repoRoot);
            resolvedInputAudio = aud.resolved;
            persistedInputAudio = aud.persisted;
          }

          const rawModel =
            parsed.model ??
            (parsed.lowVram && mode !== 's2v' ? WAN22_TI2V_5B_MODEL_ID : undefined) ??
            existingVg?.model ??
            DEFAULT_WAN22_MODEL_LABEL;
          const useTi2v5b = mode !== 's2v' && isWan22Ti2v5bModel(rawModel);
          const model = useTi2v5b ? WAN22_TI2V_5B_MODEL_ID : rawModel;

          const useLightningLora = useTi2v5b
            ? false
            : !parsed.useLightningLora
              ? false
              : (existingVg?.useLightningLora ?? true);
          const tiledVae = !parsed.tiledVae ? false : (existingVg?.tiledVae ?? true);
          const inheritExistingSampling =
            existingVg !== undefined &&
            (existingVg.useLightningLora ?? true) === useLightningLora &&
            isWan22Ti2v5bModel(existingVg.model) === useTi2v5b;
          const width = parsed.width ?? existingVg?.width ?? preset?.defaultWidth ?? WAN_DEFAULT_WIDTH;
          const height =
            parsed.height ?? existingVg?.height ?? preset?.defaultHeight ?? WAN_DEFAULT_HEIGHT;
          const frames =
            parsed.frames ?? existingVg?.frames ?? preset?.defaultFrames ?? WAN_DEFAULT_FRAMES;
          const fps =
            parsed.fps ??
            existingVg?.fps ??
            existingShot?.sourceFps ??
            preset?.defaultFps ??
            WAN_DEFAULT_FPS;
          const steps =
            parsed.steps ??
            (inheritExistingSampling ? existingVg.steps : undefined) ??
            (useTi2v5b ? 20 : useLightningLora ? 4 : 20);
          const cfg =
            parsed.cfg ??
            (inheritExistingSampling ? existingVg.cfg : undefined) ??
            (useTi2v5b ? 5.0 : useLightningLora ? 1.0 : 3.5);
          const shift =
            parsed.shift ??
            (inheritExistingSampling ? existingVg.shift : undefined) ??
            (useTi2v5b ? 8.0 : useLightningLora ? 5.0 : 8.0);
          const seed = parsed.seed ?? existingVg?.seed;
          const backendId = existingVg?.backend ?? 'comfyui-wan22';

          if (useTi2v5b) {
            resolvedEndImage = undefined;
            persistedEndImage = undefined;
          }

          const videoGenConfig: VideoGenConfig = {
            enabled: true,
            backend: backendId,
            mode,
            model,
            prompt,
            negativePrompt,
            ...(resolvedInputImage ? { inputImage: resolvedInputImage } : {}),
            ...(resolvedEndImage ? { endImage: resolvedEndImage } : {}),
            ...(resolvedInputAudio ? { inputAudio: resolvedInputAudio } : {}),
            width,
            height,
            frames,
            fps,
            steps,
            cfg,
            shift,
            ...(seed !== undefined ? { seed } : {}),
            useLightningLora,
            tiledVae,
          };

          const framesDirRel = `.videogen/${targetShotId}/frames`;
          const framesOutDir = path.join(projectDir, '.videogen', targetShotId, 'frames');

          const audioLogSuffix =
            mode === 's2v' && persistedInputAudio ? `, audio=${persistedInputAudio}` : '';
          const batchPrefix =
            targetShotIds.length > 1 ? `[${shotIndex + 1}/${targetShotIds.length}] ` : '';
          log(
            `${batchPrefix}Generating Wan 2.2 ${useTi2v5b ? `TI2V-5B (${mode.toUpperCase()})` : mode.toUpperCase()} for "${parsed.project}/${targetShotId}" ` +
              `(${width}x${height}, ${frames}f @ ${fps} FPS, steps=${steps}, cfg=${cfg}, shift=${shift}, ` +
              `lora=${useLightningLora ? 'on' : 'off'}, tiledVae=${tiledVae ? 'on' : 'off'}${parsed.lowVram ? ', lowVram=on' : ''}${audioLogSuffix})...`,
          );

          const vgResult = await backend.generate({
            projectDir,
            shotId: targetShotId,
            config: videoGenConfig,
            outputDir: framesOutDir,
            runtimeDir: parsed.runtimeDir,
            comfyUrl: parsed.comfyUrl,
            ...(parsed.lowVram ? { lowVram: true } : {}),
            onProgress: (info) => log(`  [${info.phase} ${info.percent}%] ${info.message}`),
          });

          const actualFrameCount =
            vgResult.framePaths.length > 0 ? vgResult.framePaths.length : frames;
          const actualWidth = isValidVideoGenDimension(vgResult.telemetry.width)
            ? vgResult.telemetry.width
            : width;
          const actualHeight = isValidVideoGenDimension(vgResult.telemetry.height)
            ? vgResult.telemetry.height
            : height;
          const persistedFrames = isValidWanFrameCount(actualFrameCount) ? actualFrameCount : frames;

          log(
            `VideoGen complete: ${actualFrameCount} frames (${actualWidth}x${actualHeight}) @ ${fps} FPS | ` +
              `GPU=${vgResult.telemetry.gpuName} | wall=${(vgResult.telemetry.totalWallTimeMs / 1000).toFixed(2)}s ` +
              `(${vgResult.telemetry.msPerGeneratedFrame.toFixed(1)} ms/f) | seed=${vgResult.telemetry.seed}`,
          );
          log(`  Frames -> ${vgResult.framesDir}`);

          const upscale: UpscaleConfig | undefined = parsed.upscale
            ? {
                enabled: true,
                scale: parsed.upscale,
                stage: parsed.upscaleStage,
                ...(parsed.upscaleModel ? { model: parsed.upscaleModel } : {}),
                gpuId: parsed.gpuId,
              }
            : undefined;

          const shouldRunFrameGen =
            (parsed.rifeInbetweens !== undefined && parsed.rifeInbetweens >= 1) ||
            upscale !== undefined;
          const rifeM = parsed.rifeInbetweens ?? 0;

          const updatedFrameGenConfig: FrameGenConfig | undefined = shouldRunFrameGen
            ? {
                enabled: true,
                backend: 'rife-ncnn-vulkan',
                model: parsed.rifeModel,
                inbetweens: rifeM,
                gpuId: parsed.gpuId,
                ...(upscale ? { upscale } : {}),
              }
            : existingShot?.frameGen;

          const persistedVideoGen: VideoGenConfig = {
            ...videoGenConfig,
            width: actualWidth,
            height: actualHeight,
            frames: persistedFrames,
            fps,
            seed: vgResult.telemetry.seed,
          };
          if ((mode === 'i2v' || mode === 's2v') && persistedInputImage) {
            persistedVideoGen.inputImage = persistedInputImage;
          } else {
            delete persistedVideoGen.inputImage;
          }
          if (mode === 'i2v' && persistedEndImage) {
            persistedVideoGen.endImage = persistedEndImage;
          } else {
            delete persistedVideoGen.endImage;
          }
          if (mode === 's2v' && persistedInputAudio) {
            persistedVideoGen.inputAudio = persistedInputAudio;
          } else {
            delete persistedVideoGen.inputAudio;
          }

          const nextShot: FrameSequenceShot = existingShot
            ? {
                ...existingShot,
                type: 'frame_sequence',
                framesDir: framesDirRel,
                frameCount: actualFrameCount,
                sourceFps: fps,
                videoGen: persistedVideoGen,
                ...(updatedFrameGenConfig ? { frameGen: updatedFrameGenConfig } : {}),
              }
            : {
                id: targetShotId,
                label: preset?.label ?? targetShotId,
                type: 'frame_sequence',
                framesDir: framesDirRel,
                frameCount: actualFrameCount,
                sourceFps: fps,
                loopCount: 1,
                pingPong: false,
                videoGen: persistedVideoGen,
                ...(updatedFrameGenConfig ? { frameGen: updatedFrameGenConfig } : {}),
              };
          delete nextShot.frameFiles;

          const nextShots = [...currentManifest.shots];
          if (existingIdx >= 0) {
            nextShots[existingIdx] = nextShot;
          } else {
            nextShots.push(nextShot);
          }

          const updatedManifest: ProjectManifest = {
            ...currentManifest,
            shots: nextShots,
          };
          const validation = validateProjectManifest(updatedManifest);
          if (!validation.valid) {
            throw new Error(
              `Updated manifest for "${parsed.project}" failed validation:\n  - ${validation.errors.join('\n  - ')}`,
            );
          }

          await writeFile(manifestPath, `${JSON.stringify(updatedManifest, null, 2)}\n`, 'utf8');
          currentManifest = updatedManifest;
          log(`Updated shot "${targetShotId}" in ${manifestPath}`);

          if (shouldRunFrameGen) {
            pendingPostRife.push({
              shotId: targetShotId,
              framesDirRel,
              fps,
              framePaths: vgResult.framePaths,
              rifeM,
              upscale,
            });
          }
        }
      });

      // Run optional RIFE / Real-ESRGAN AFTER ComfyUI shuts down so 16 GB VRAM is fully free for Vulkan!
      for (const item of pendingPostRife) {
        const targetEffFps = computeEffectiveFrameGenFps(item.fps, item.rifeM);
        log(
          `Running RIFE (${parsed.rifeModel}, M=${item.rifeM}, ${item.fps} -> ${targetEffFps} FPS` +
            `${item.upscale ? `, upscale=${item.upscale.scale}x-${item.upscale.stage}` : ''}) over ${item.framePaths.length} generated frames for "${item.shotId}"...`,
        );

        const sweepRes = await runFrameGen({
          projectDir,
          projectId: currentManifest.id,
          shotId: item.shotId,
          sourcePath: item.framesDirRel,
          sourceFps: item.fps,
          keyframePaths: item.framePaths,
          keyframesDir: item.framesDirRel,
          models: [parsed.rifeModel],
          inbetweensList: [item.rifeM],
          gpuId: parsed.gpuId,
          upscale: item.upscale,
          onProgress: (_p, msg) => log(`  ${msg}`),
        });

        for (const v of sweepRes.variants) {
          log(
            `  ${v.variantId}: ${v.totalFrames} frames (${v.width}x${v.height}) @ ${v.effectiveFps} FPS | ` +
              `wall=${v.telemetry.totalWallTimeMs.toFixed(1)}ms | synth=${v.telemetry.msPerSynthesizedFrame.toFixed(1)}ms/f | ` +
              `SHA-256=${v.telemetry.keyframeIntegrityVerified ? 'PASS' : 'FAIL'}`,
          );
        }
        lastGeneratedVariantId = sweepRes.variants[0]?.variantId;
      }

      if (parsed.exportMp4) {
        const exportFps: ExportFps = parsed.exportFps ?? clampExportFps(currentManifest.fps, 30);
        const exportSlug = targetShotIds.length === 1 ? lastShotId : 'batch';
        const exportName = `${parsed.project}-${exportSlug}${lastGeneratedVariantId ? `-${lastGeneratedVariantId}` : ''}-${parsed.resolution}-${exportFps}fps.mp4`;
        log(
          `Exporting headless WebCodecs MP4 -> ${exportName} (${parsed.resolution} @ ${exportFps} FPS${lastGeneratedVariantId ? `, variant=${lastGeneratedVariantId}` : ''})...`,
        );
        const exp = await runHeadlessExport({
          repoRoot,
          project: parsed.project,
          variant: lastGeneratedVariantId,
          fps: exportFps,
          resolution: parsed.resolution,
          exportName,
          onLog: (m) => log(`  ${m}`),
        });
        log(
          `Export complete -> ${exp.savedPath} (${(exp.sizeBytes / 1024).toFixed(1)} KB, ` +
            `container=${exp.containerValid ? 'VALID' : 'INVALID'}, fastStart=${exp.container.fastStart}, ${(exp.durationMs / 1000).toFixed(2)}s)`,
        );
        return exp.containerValid ? 0 : 1;
      }

      return 0;
    }

    case 'framegen-setup': {
      log(`Setting up Vulkan frame-gen tools (engine=${parsed.engine}, upscaler=${parsed.withUpscaler})...`);
      const result = await setupTools({
        engine: parsed.engine,
        withUpscaler: parsed.withUpscaler,
        force: parsed.force,
        onProgress: (msg) => log(`  ${msg}`),
      });
      log(`Tools directory: ${result.toolsDir}`);
      for (const comp of result.components) {
        log(
          `  [${comp.component}] ${comp.skipped ? 'already installed' : 'installed'} -> ${comp.binaryPath} (${comp.models.length} model(s): ${comp.models.join(', ')})`,
        );
      }
      if (result.gpu.available && result.gpu.primaryGpu) {
        log(`Vulkan GPU detected: [${result.gpu.primaryGpu.index}] ${result.gpu.primaryGpu.name}`);
      } else {
        log(`Vulkan GPU warning: ${result.gpu.reason ?? 'no Vulkan GPU detected'}`);
      }
      const ffmpegTools = await detectFfmpegTools();
      log(
        `Optional FFmpeg: ${ffmpegTools.ffmpegAvailable ? `detected (${ffmpegTools.ffmpegPath})` : 'not installed (optional; WebCodecs MP4 active)'}`,
      );
      return 0;
    }

    case 'slice': {
      if (parsed.sheet) {
        const res = await sliceContactSheetFile({
          inputPath: path.resolve(parsed.sheet),
          outputDir: path.resolve(parsed.out!),
          sliceOptions: {
            cols: parsed.cols!,
            rows: parsed.rows!,
            readingOrder: parsed.readingOrder,
            frameCount: parsed.frameCount,
            insetPx: parsed.insetPx,
            stabilize: parsed.stabilize,
            colorMatch: parsed.colorMatch,
          },
        });
        log(
          `Sliced ${res.manifest.frameCount} keyframes (${res.manifest.frameWidth}x${res.manifest.frameHeight}) -> ${res.manifestPath}`,
        );
        return 0;
      }

      const { projectDir, manifest } = await loadValidatedProject(repoRoot, parsed.project!);
      const shots = selectInterpolatableShots(manifest, parsed.shot).filter(
        (s): s is ContactSheetShot => s.type === 'contact_sheet',
      );
      if (shots.length === 0) {
        throw new Error(`No contact_sheet shots found to slice in project "${parsed.project}".`);
      }

      for (const shot of shots) {
        const sliced = await ensureShotKeyframes(projectDir, shot, {
          stabilize: parsed.stabilize,
          colorMatch: parsed.colorMatch,
          forceSlice: true,
        });
        log(
          `Sliced shot "${shot.id}" (${sliced.keyframePaths.length} keyframes) -> ${path.join(projectDir, sliced.keyframesDir)}`,
        );
      }
      return 0;
    }

    case 'framegen-run': {
      const { projectDir, manifest } = await loadValidatedProject(repoRoot, parsed.project);
      const shots = selectInterpolatableShots(manifest, parsed.shot);
      const upscale: UpscaleConfig | undefined = parsed.upscale
        ? {
            enabled: true,
            scale: parsed.upscale,
            stage: parsed.upscaleStage,
            ...(parsed.upscaleModel ? { model: parsed.upscaleModel } : {}),
            gpuId: parsed.gpuId,
            tta: parsed.tta,
          }
        : undefined;

      for (const shot of shots) {
        const kf = await ensureShotKeyframes(projectDir, shot);
        const sourceFps = parsed.sourceFps ?? shot.sourceFps;
        log(
          `Running ${parsed.model} (M=${parsed.inbetweens.join(',')}${upscale ? `, upscale=${upscale.scale}x-${upscale.stage}` : ''}) on shot "${shot.id}" (${kf.keyframePaths.length} keyframes @ ${sourceFps} FPS)...`,
        );

        const sweepRes = await runFrameGen({
          projectDir,
          projectId: manifest.id,
          shotId: shot.id,
          sourcePath: kf.sourcePath,
          sourceFps,
          keyframePaths: kf.keyframePaths,
          keyframesDir: kf.keyframesDir,
          models: [parsed.model],
          inbetweensList: parsed.inbetweens,
          gpuId: parsed.gpuId,
          uhd: parsed.uhd,
          ttaSpatial: parsed.tta,
          ttaTemporal: parsed.tta,
          upscale,
          onProgress: (_p, msg) => log(`  ${msg}`),
        });

        for (const v of sweepRes.variants) {
          log(
            `  ${v.variantId}: ${v.totalFrames} frames (${v.width}x${v.height}) @ ${v.effectiveFps} FPS | wall=${v.telemetry.totalWallTimeMs.toFixed(1)}ms | synth=${v.telemetry.msPerSynthesizedFrame.toFixed(1)}ms/f | SHA-256=${v.telemetry.keyframeIntegrityVerified ? 'PASS' : 'FAIL'}`,
          );
        }
      }
      return 0;
    }

    case 'sweep': {
      const { projectDir, manifest } = await loadValidatedProject(repoRoot, parsed.project);
      const shots = selectInterpolatableShots(manifest, parsed.shot);
      const upscale: UpscaleConfig | undefined = parsed.upscale
        ? {
            enabled: true,
            scale: parsed.upscale,
            stage: parsed.upscaleStage,
            ...(parsed.upscaleModel ? { model: parsed.upscaleModel } : {}),
            gpuId: parsed.gpuId,
            tta: parsed.tta,
          }
        : undefined;

      let latestIndex: ProjectFrameGenIndex | undefined;
      const allVariants: FrameGenVariantEntry[] = [];

      for (const shot of shots) {
        const kf = await ensureShotKeyframes(projectDir, shot);
        const sourceFps = parsed.sourceFps ?? shot.sourceFps;
        log(
          `Sweeping shot "${shot.id}" (${kf.keyframePaths.length} keyframes @ ${sourceFps} FPS): models=[${parsed.models.join(', ')}] x M=[${parsed.inbetweens.join(', ')}]...`,
        );

        const res = await runFrameGen({
          projectDir,
          projectId: manifest.id,
          shotId: shot.id,
          sourcePath: kf.sourcePath,
          sourceFps,
          keyframePaths: kf.keyframePaths,
          keyframesDir: kf.keyframesDir,
          models: parsed.models,
          inbetweensList: parsed.inbetweens,
          gpuId: parsed.gpuId,
          uhd: parsed.uhd,
          ttaSpatial: parsed.tta,
          ttaTemporal: parsed.tta,
          upscale,
          onProgress: (_p, msg) => log(`  ${msg}`),
        });

        latestIndex = res.index;
        allVariants.push(...res.variants);
      }

      if (latestIndex) {
        const framegenDir = path.join(projectDir, '.framegen');
        const benchmarkJsonPath = path.join(framegenDir, 'benchmark.json');
        const benchmarkMdPath = path.join(framegenDir, 'benchmark.md');
        const benchmarkPayload = {
          version: 1,
          projectId: latestIndex.projectId,
          gpuName: latestIndex.gpuName ?? 'Unknown',
          generatedAt: new Date().toISOString(),
          models: parsed.models,
          inbetweens: parsed.inbetweens,
          sourceFps: parsed.sourceFps,
          loopCount: parsed.loopCount,
          shots: latestIndex.shots,
        };
        await writeFile(benchmarkJsonPath, `${JSON.stringify(benchmarkPayload, null, 2)}\n`, 'utf8');
        await writeFile(benchmarkMdPath, formatBenchmarkMarkdown(latestIndex), 'utf8');
        log(`Benchmark JSON written -> ${benchmarkJsonPath}`);
        log(`Benchmark Markdown written -> ${benchmarkMdPath}`);
      }

      const benchmarkSourceFps = parsed.sourceFps ?? shots[0]?.sourceFps ?? 5;
      const exportsDir = path.join(repoRoot, 'exports');

      // Optional headless MP4 exports for individual FPS points
      if (parsed.exportFps.length > 0) {
        for (const model of parsed.models) {
          for (const targetFps of parsed.exportFps) {
            const matchingVariant = allVariants.find(
              (v) =>
                v.model === model &&
                Math.abs(computeEffectiveFrameGenFps(benchmarkSourceFps, v.inbetweens) - targetFps) < 0.01,
            );
            const upscaleTag = upscale?.enabled ? `-${upscale.scale}x-upscaled` : '';
            const outName = `${parsed.project}-${model}${upscaleTag}-${targetFps}fps.mp4`;
            const outPath = path.join(exportsDir, outName);
            const variantId =
              matchingVariant?.variantId ??
              buildVariantId(
                model,
                Math.max(0, Math.round(targetFps / benchmarkSourceFps) - 1),
                upscale,
              );

            log(`Exporting ${outName} (variant=${variantId}, ${parsed.resolution} @ ${targetFps} FPS)...`);
            const exp = await runHeadlessBrowserExport({
              repoRoot,
              project: parsed.project,
              shot: parsed.shot,
              variant: variantId,
              fps: targetFps,
              resolution: parsed.resolution,
              sourceFps: benchmarkSourceFps,
              loopCount: parsed.loopCount,
              benchmarkOnly: true,
              exportName: outName,
              outPath,
              onLog: (m) => log(`  ${m}`),
            });
            log(
              `  Saved ${exp.savedPath} (${(exp.sizeBytes / 1024).toFixed(1)} KB, container=${exp.containerValid ? 'VALID' : 'INVALID'})`,
            );
          }
        }
      }

      // Optional 2x2 Quad M-Sweep & Model-Compare MP4 exports
      if (parsed.exportQuad) {
        const quadFps: ExportFps = parsed.exportFps.includes(60)
          ? 60
          : parsed.exportFps.includes(30) || parsed.inbetweens.includes(5)
            ? 30
            : 20;
        const primaryModel = parsed.models[parsed.models.length - 1];
        const mSweepQuad = buildQuadMSweepVariants(allVariants, primaryModel);

        if (mSweepQuad.length > 0) {
          const outName = `${parsed.project}-quad-M-sweep.mp4`;
          log(`Exporting 2x2 Quad M-Sweep (${mSweepQuad.join(', ')}) -> ${outName}...`);
          const exp = await runHeadlessBrowserExport({
            repoRoot,
            project: parsed.project,
            shot: parsed.shot,
            quad: mSweepQuad,
            mode: 'quad',
            fps: quadFps,
            resolution: parsed.resolution,
            sourceFps: benchmarkSourceFps,
            loopCount: parsed.loopCount,
            benchmarkOnly: true,
            exportName: outName,
            outPath: path.join(exportsDir, outName),
            onLog: (m) => log(`  ${m}`),
          });
          log(
            `  Saved ${exp.savedPath} (${(exp.sizeBytes / 1024).toFixed(1)} KB, container=${exp.containerValid ? 'VALID' : 'INVALID'})`,
          );
        }

        if (parsed.models.length >= 2) {
          const modelCompareQuad = buildQuadModelCompareVariants(allVariants, parsed.models);
          if (modelCompareQuad.length > 0) {
            const outName = `${parsed.project}-quad-model-compare.mp4`;
            log(`Exporting 2x2 Quad Model-Compare (${modelCompareQuad.join(', ')}) -> ${outName}...`);
            const exp = await runHeadlessBrowserExport({
              repoRoot,
              project: parsed.project,
              shot: parsed.shot,
              quad: modelCompareQuad,
              mode: 'quad',
              fps: quadFps,
              resolution: parsed.resolution,
              sourceFps: benchmarkSourceFps,
              loopCount: parsed.loopCount,
              benchmarkOnly: true,
              exportName: outName,
              outPath: path.join(exportsDir, outName),
              onLog: (m) => log(`  ${m}`),
            });
            log(
              `  Saved ${exp.savedPath} (${(exp.sizeBytes / 1024).toFixed(1)} KB, container=${exp.containerValid ? 'VALID' : 'INVALID'})`,
            );
          }
        }
      }

      return 0;
    }

    case 'voiceover': {
      const { projectDir, manifestPath, manifest } = await loadValidatedProject(repoRoot, parsed.project);
      log(
        `Synthesizing Gemini 3.8 TTS voiceovers for "${manifest.id}" (model=${parsed.model ?? manifest.voiceover?.model ?? 'gemini-3.8-flash-tts'})...`,
      );

      const result = await synthesizeProjectVoiceovers(manifest, projectDir, {
        model: parsed.model,
        cwd: repoRoot,
        apiKey: parsed.apiKey,
        strictTiming: parsed.strict,
        forceRegenerate: parsed.force,
        delayBetweenApiCallsMs: parsed.delayBetweenApiCallsMs,
      });

      for (const entry of result.lines) {
        const endSec = entry.line.startSec + entry.wav.durationSec;
        log(
          `  [${entry.fromCache ? 'CACHE' : 'API  '}] ${entry.line.id} (${entry.line.speaker ?? 'voice'}) ` +
            `${entry.line.startSec.toFixed(2)}s -> ${endSec.toFixed(2)}s (${entry.wav.durationSec.toFixed(3)}s, ${entry.wav.sampleRate}Hz) -> ${entry.relativeSrc}`,
        );
      }

      log(
        `Summary: ${result.lines.length} line(s) | cacheHits=${result.cacheHits} | apiCalls=${result.apiCalls} | timing=${result.hasTimingIssues ? `${result.timingIssues.length} ISSUE(S)` : 'CLEAN (0 overlap/bleed)'}`,
      );
      for (const issue of result.timingIssues) {
        log(`  [TIMING ${issue.kind}] ${issue.message}`);
      }

      if (parsed.writeManifest && result.tracks.length > 0) {
        const synthesizedIds = new Set(result.tracks.map((t) => t.id));
        const keptAudio = (manifest.audioTracks ?? []).filter(
          (t) => !(t.role === 'voiceover' && synthesizedIds.has(t.id)),
        );
        const mergedAudio: AudioTrack[] = [...keptAudio, ...result.tracks];

        const existingSubtitles = manifest.subtitles ?? [];
        const synthSubById = new Map<string, SubtitleCue>(
          result.subtitles.map((s) => [s.id, s]),
        );
        const mergedSubtitles: SubtitleCue[] = existingSubtitles.map((sub) => {
          const direct = synthSubById.get(sub.id);
          if (direct) {
            synthSubById.delete(sub.id);
            return direct;
          }
          const prefixed = synthSubById.get(`sub_${sub.id}`);
          if (prefixed) {
            synthSubById.delete(`sub_${sub.id}`);
            return { ...prefixed, id: sub.id };
          }
          return sub;
        });
        for (const remaining of synthSubById.values()) {
          mergedSubtitles.push(remaining);
        }
        mergedSubtitles.sort((a, b) => a.startSec - b.startSec);

        const updatedManifest: ProjectManifest = {
          ...manifest,
          audioTracks: mergedAudio,
          subtitles: mergedSubtitles,
        };
        const recheck = validateProjectManifest(updatedManifest);
        if (!recheck.valid) {
          throw new Error(
            `Updated manifest failed validation: ${recheck.errors.join('; ')}`,
          );
        }
        await writeFile(manifestPath, `${JSON.stringify(updatedManifest, null, 2)}\n`, 'utf8');
        log(`Merged ${result.tracks.length} voiceover track(s) into ${manifestPath}`);
      }

      return result.hasTimingIssues && parsed.strict ? 1 : 0;
    }

    case 'voice-design-create': {
      const previewOutPath = parsed.previewOut
        ? path.resolve(repoRoot, parsed.previewOut)
        : undefined;
      const result = await createDesignedVoice({
        displayName: parsed.name,
        input: parsed.prompt,
        gender: parsed.gender,
        languageCode: parsed.language,
        model: parsed.model,
        previewOutPath,
        apiKey: parsed.apiKey,
        cwd: repoRoot,
        clientFactory: options.voicesClientFactory,
      });

      if (parsed.json) {
        log(
          JSON.stringify(
            {
              action: 'create',
              id: result.id,
              displayName: result.displayName,
              type: result.type,
              model: result.model,
              promptInput: result.promptInput,
              expireTime: result.expireTime,
              hasSampleAudio: Boolean(result.sampleAudioBuffer),
              previewPath: result.previewPath,
              previewDurationSec: result.previewDurationSec,
              previewWav: result.previewWav,
            },
            null,
            2,
          ),
        );
      } else {
        log(
          `Created designed voice "${result.displayName ?? result.id}" -> ${result.id} ` +
            `(model=${result.model}, type=${result.type})`,
        );
        if (result.expireTime) {
          log(`  Expires: ${result.expireTime}`);
        }
        if (result.previewPath) {
          const durLabel =
            result.previewDurationSec !== undefined
              ? `${result.previewDurationSec.toFixed(3)}s`
              : 'saved';
          log(`  Preview WAV -> ${result.previewPath} (${durLabel})`);
        }
      }
      return 0;
    }

    case 'voice-design-remix': {
      const previewOutPath = parsed.previewOut
        ? path.resolve(repoRoot, parsed.previewOut)
        : undefined;
      const result = await remixVoice({
        baseVoice: parsed.base,
        input: parsed.prompt,
        displayName: parsed.name,
        gender: parsed.gender,
        languageCode: parsed.language,
        model: parsed.model,
        previewOutPath,
        apiKey: parsed.apiKey,
        cwd: repoRoot,
        clientFactory: options.voicesClientFactory,
      });

      if (parsed.json) {
        log(
          JSON.stringify(
            {
              action: 'remix',
              id: result.id,
              displayName: result.displayName,
              type: result.type,
              model: result.model,
              baseVoice: result.baseVoice,
              promptInput: result.promptInput,
              expireTime: result.expireTime,
              hasSampleAudio: Boolean(result.sampleAudioBuffer),
              previewPath: result.previewPath,
              previewDurationSec: result.previewDurationSec,
              previewWav: result.previewWav,
            },
            null,
            2,
          ),
        );
      } else {
        log(
          `Remixed voice "${result.displayName ?? result.id}" from "${result.baseVoice ?? parsed.base}" -> ${result.id} ` +
            `(model=${result.model}, type=${result.type})`,
        );
        if (result.expireTime) {
          log(`  Expires: ${result.expireTime}`);
        }
        if (result.previewPath) {
          const durLabel =
            result.previewDurationSec !== undefined
              ? `${result.previewDurationSec.toFixed(3)}s`
              : 'saved';
          log(`  Preview WAV -> ${result.previewPath} (${durLabel})`);
        }
      }
      return 0;
    }

    case 'voice-design-list': {
      const result = await listVoices({
        type: parsed.type,
        languageCode: parsed.language,
        gender: parsed.gender,
        search: parsed.search,
        pageSize: parsed.pageSize,
        apiKey: parsed.apiKey,
        cwd: repoRoot,
        clientFactory: options.voicesClientFactory,
      });

      if (parsed.json) {
        log(
          JSON.stringify(
            {
              action: 'list',
              count: result.voices.length,
              nextPageToken: result.nextPageToken,
              voices: result.voices.map((v) => ({
                id: v.id,
                displayName: v.displayName,
                type: v.type,
                model: v.model,
                description: v.description,
                gender: v.gender,
                languageCode: v.languageCode,
                regionCode: v.regionCode,
                accent: v.accent,
                persona: v.persona,
                context: v.context,
                pitch: v.pitch,
                expireTime: v.expireTime,
                baseVoice: v.baseVoice,
                promptInput: v.promptInput,
                hasSampleAudio: v.hasSampleAudio,
              })),
            },
            null,
            2,
          ),
        );
      } else {
        log(`Voices (${result.voices.length}):`);
        for (const v of result.voices) {
          const namePart = v.displayName && v.displayName !== v.id ? ` — ${v.displayName}` : '';
          const meta = [
            `type=${v.type}`,
            ...(v.gender ? [`gender=${v.gender}`] : []),
            ...(v.languageCode ? [`lang=${v.languageCode}`] : []),
            ...(v.model ? [`model=${v.model}`] : []),
          ].join(', ');
          log(`  ${v.id}${namePart} [${meta}]`);
          if (v.description) {
            const desc =
              v.description.length > 120 ? `${v.description.slice(0, 117)}...` : v.description;
            log(`    ${desc}`);
          }
        }
        if (result.nextPageToken) {
          log(`  Next page token: ${result.nextPageToken}`);
        }
      }
      return 0;
    }

    case 'voice-design-get': {
      const previewOutPath = parsed.previewOut
        ? path.resolve(repoRoot, parsed.previewOut)
        : undefined;
      const result = await getVoice({
        voiceId: parsed.id,
        previewOutPath,
        apiKey: parsed.apiKey,
        cwd: repoRoot,
        clientFactory: options.voicesClientFactory,
      });

      if (parsed.json) {
        log(
          JSON.stringify(
            {
              action: 'get',
              id: result.id,
              displayName: result.displayName,
              type: result.type,
              model: result.model,
              description: result.description,
              gender: result.gender,
              languageCode: result.languageCode,
              regionCode: result.regionCode,
              accent: result.accent,
              persona: result.persona,
              context: result.context,
              pitch: result.pitch,
              expireTime: result.expireTime,
              baseVoice: result.baseVoice,
              promptInput: result.promptInput,
              hasSampleAudio: result.hasSampleAudio,
              previewPath: result.previewPath,
              previewDurationSec: result.previewDurationSec,
              previewWav: result.previewWav,
            },
            null,
            2,
          ),
        );
      } else {
        const meta = [
          `type=${result.type}`,
          ...(result.gender ? [`gender=${result.gender}`] : []),
          ...(result.languageCode ? [`lang=${result.languageCode}`] : []),
          ...(result.model ? [`model=${result.model}`] : []),
        ].join(', ');
        log(
          `Voice ${result.id}${result.displayName ? ` (${result.displayName})` : ''} [${meta}]`,
        );
        if (result.baseVoice) {
          log(`  Base voice: ${result.baseVoice}`);
        }
        if (result.promptInput) {
          log(`  Prompt: ${result.promptInput}`);
        }
        if (result.expireTime) {
          log(`  Expires: ${result.expireTime}`);
        }
        if (result.previewPath) {
          const durLabel =
            result.previewDurationSec !== undefined
              ? `${result.previewDurationSec.toFixed(3)}s`
              : 'saved';
          log(`  Preview WAV -> ${result.previewPath} (${durLabel})`);
        }
      }
      return 0;
    }

    case 'voice-design-delete': {
      const result = await deleteVoice({
        voiceId: parsed.id,
        apiKey: parsed.apiKey,
        cwd: repoRoot,
        clientFactory: options.voicesClientFactory,
      });

      if (parsed.json) {
        log(
          JSON.stringify(
            {
              action: 'delete',
              voiceId: result.voiceId,
              deleted: result.deleted,
            },
            null,
            2,
          ),
        );
      } else {
        log(`Deleted voice "${result.voiceId}".`);
      }
      return 0;
    }

    case 'stage-hero': {
      const resolvedRefs: HeroFileReference[] = parsed.refs.map((ref) => {
        let resolvedPath = ref.path;
        if (!path.isAbsolute(resolvedPath)) {
          const repoCandidate = path.resolve(repoRoot, resolvedPath);
          const cwdCandidate = path.resolve(resolvedPath);
          resolvedPath = existsSync(repoCandidate)
            ? repoCandidate
            : existsSync(cwdCandidate)
              ? cwdCandidate
              : repoCandidate;
        }
        return {
          path: resolvedPath,
          ...(ref.label ? { label: ref.label } : {}),
        };
      });

      const resolvedOutPath = path.resolve(repoRoot, parsed.out);

      if (!parsed.json) {
        const dimSuffix =
          parsed.width !== undefined || parsed.height !== undefined
            ? `, target=${parsed.width ?? 'auto'}x${parsed.height ?? 'auto'}`
            : '';
        log(
          `Staging hero frame via ${parsed.model} (${resolvedRefs.length} ref(s), ` +
            `aspect=${parsed.aspect}, size=${parsed.size}${dimSuffix})...`,
        );
      }

      const result = await stageHeroFrame({
        prompt: parsed.prompt,
        outPath: resolvedOutPath,
        references: resolvedRefs,
        model: parsed.model,
        aspectRatio: parsed.aspect,
        imageSize: parsed.size,
        targetWidth: parsed.width,
        targetHeight: parsed.height,
        previousInteractionId: parsed.previousId,
        apiKey: parsed.apiKey,
        cwd: repoRoot,
        clientFactory: options.heroImageClientFactory,
      });

      if (parsed.json) {
        log(
          JSON.stringify(
            {
              outPath: result.outPath,
              interactionId: result.interactionId,
              model: result.model,
              width: result.width,
              height: result.height,
              bytes: result.bytes,
              colorType: result.colorType,
              referenceCount: result.referenceCount,
            },
            null,
            2,
          ),
        );
      } else {
        log(
          `Hero frame staged -> ${result.outPath} (${result.width}x${result.height}, ` +
            `24-bit RGB PNG colorType=${result.colorType}, ${(result.bytes / 1024).toFixed(1)} KB, ` +
            `refs=${result.referenceCount}${result.interactionId ? `, interactionId=${result.interactionId}` : ''})`,
        );
      }
      return 0;
    }

    case 'render': {
      const { projectDir, manifestPath, manifest } = await loadValidatedProject(
        repoRoot,
        parsed.project,
      );

      const preset = getRenderPreset(parsed.stage);
      const presetOverrides: ApplyRenderPresetOptions = {
        ...(parsed.fastLora !== undefined ? { fastLora: parsed.fastLora } : {}),
        ...(parsed.skipLipSync ? { skipLipSync: true } : {}),
        ...(parsed.lipSyncBackend ? { lipSyncBackend: parsed.lipSyncBackend } : {}),
        ...(parsed.withRife !== undefined ? { withRife: parsed.withRife } : {}),
        ...(parsed.upscale === 'none' ? { skipUpscale: true } : {}),
        ...(parsed.autoS2V ? { autoS2VForDialogue: true } : {}),
        ...(parsed.lowVram ? { lowVram: true } : {}),
        ...(parsed.model ? { videoGenModel: parsed.model } : {}),
      };

      const stagedManifest = applyRenderPresetToManifest(
        manifest,
        parsed.stage,
        presetOverrides,
      );

      // If caller explicitly passed `--upscale 2x` on a draft stage, honor the override.
      if (parsed.upscale === '2x') {
        stagedManifest.defaultFrameGen = {
          ...(stagedManifest.defaultFrameGen ?? {
            enabled: false,
            backend: 'rife-ncnn-vulkan',
            model: preset.frameGen.model,
            inbetweens: 0,
          }),
          upscale: {
            ...(stagedManifest.defaultFrameGen?.upscale ?? {}),
            enabled: true,
            scale: 2,
            stage: preset.upscale.stage,
            model: preset.upscale.model,
          },
        };
        for (const shot of stagedManifest.shots) {
          if (shot.type === 'frame_sequence' || shot.type === 'contact_sheet') {
            if (shot.frameGen || (shot.type === 'frame_sequence' && shot.videoGen)) {
              shot.frameGen = {
                ...(shot.frameGen ?? {
                  enabled: false,
                  backend: 'rife-ncnn-vulkan',
                  model: preset.frameGen.model,
                  inbetweens: 0,
                }),
                upscale: {
                  ...(shot.frameGen?.upscale ?? {}),
                  enabled: true,
                  scale: 2,
                  stage: preset.upscale.stage,
                  model: preset.upscale.model,
                },
              };
            }
          }
        }
      }

      const videoGenShots = stagedManifest.shots.filter(
        (s): s is FrameSequenceShot =>
          s.type === 'frame_sequence' && Boolean(s.videoGen && s.videoGen.enabled !== false),
      );
      const s2vShots = videoGenShots.filter((s) => s.videoGen!.mode === 's2v');
      const interpolatableShots = stagedManifest.shots.filter(
        (s): s is ContactSheetShot | FrameSequenceShot =>
          s.type === 'frame_sequence' || s.type === 'contact_sheet',
      );
      const isNativeS2VShot = (s: ContactSheetShot | FrameSequenceShot): boolean =>
        s.type === 'frame_sequence' &&
        Boolean(s.videoGen && s.videoGen.enabled !== false && s.videoGen.mode === 's2v');
      const allDialogueShots = interpolatableShots.filter(
        (s) => matchShotVoiceoverTrack(stagedManifest, s.id, projectDir) !== null,
      );
      const dialogueShots = allDialogueShots.filter((s) => !isNativeS2VShot(s));
      const skippedNativeS2VShots = interpolatableShots.filter(
        (s) =>
          isNativeS2VShot(s) &&
          (allDialogueShots.some((d) => d.id === s.id) ||
            (s.type === 'frame_sequence' && Boolean(s.videoGen?.inputAudio))),
      );

      const effectiveLipSyncEnabled = Boolean(stagedManifest.defaultLipSync?.enabled);
      const effectiveLipSyncBackend: LipSyncBackendId =
        stagedManifest.defaultLipSync?.backend ?? preset.lipSync.backend;
      const willRunLipSync = effectiveLipSyncEnabled && dialogueShots.length > 0;

      const effectiveFrameGenEnabled = Boolean(stagedManifest.defaultFrameGen?.enabled);
      const effectiveRifeModel = stagedManifest.defaultFrameGen?.model ?? preset.frameGen.model;
      const effectiveRifeInbetweens = effectiveFrameGenEnabled
        ? Math.max(1, stagedManifest.defaultFrameGen?.inbetweens ?? preset.frameGen.inbetweens)
        : 0;
      const effectiveUpscaleEnabled = Boolean(stagedManifest.defaultFrameGen?.upscale?.enabled);
      const effectiveUpscaleScale: UpscaleScale =
        stagedManifest.defaultFrameGen?.upscale?.scale ?? preset.upscale.scale;
      const effectiveUpscaleStage: UpscaleStage =
        stagedManifest.defaultFrameGen?.upscale?.stage ?? preset.upscale.stage;
      const effectiveUpscaleModel =
        stagedManifest.defaultFrameGen?.upscale?.model ?? preset.upscale.model;
      const willRunFrameGenOrUpscale =
        interpolatableShots.length > 0 &&
        ((effectiveFrameGenEnabled && effectiveRifeInbetweens > 0) || effectiveUpscaleEnabled);

      const effectiveVfx = {
        filmicToneMap: stagedManifest.defaultVfx?.filmicToneMap ?? preset.vfxOverrides.filmicToneMap ?? 0,
        halation: stagedManifest.defaultVfx?.halation ?? preset.vfxOverrides.halation ?? 0,
        casSharpen: stagedManifest.defaultVfx?.casSharpen ?? preset.vfxOverrides.casSharpen ?? 0,
      };

      const exportResolution: ExportResolution =
        stagedManifest.width <= 1280 && stagedManifest.height <= 720 ? '720p' : '1080p';
      const exportFps: ExportFps = clampExportFps(stagedManifest.fps, 30);
      const defaultOutFilename = `${parsed.project}-${parsed.stage}-${exportResolution}-${exportFps}fps.mp4`;
      const exportOutPath = parsed.out
        ? path.resolve(repoRoot, parsed.out)
        : path.join(repoRoot, 'exports', defaultOutFilename);

      const sampleVg = videoGenShots[0]?.videoGen;
      const effectiveUseLightningLora =
        sampleVg?.useLightningLora ??
        (parsed.fastLora !== undefined ? parsed.fastLora : preset.videoGen.useLightningLora);
      const effectiveSteps =
        sampleVg?.steps ?? (effectiveUseLightningLora ? 4 : 20);
      const effectiveCfg =
        sampleVg?.cfg ?? (effectiveUseLightningLora ? 1.0 : 3.5);
      const effectiveShift =
        sampleVg?.shift ?? (effectiveUseLightningLora ? 5.0 : 8.0);
      const effectiveVgWidth = sampleVg?.width ?? preset.videoGen.width;
      const effectiveVgHeight = sampleVg?.height ?? preset.videoGen.height;
      const effectiveVgFrames =
        videoGenShots.length > 0
          ? Math.max(...videoGenShots.map((s) => s.videoGen!.frames))
          : preset.videoGen.maxFrames;

      const reviewGatePrompt =
        parsed.stage === 'draft'
          ? `Draft ready! Inspect the preview and, if the models/content/voices look good, finalize at full quality with: pnpm studio render --project ${parsed.project} --stage final`
          : undefined;

      const videoGenModesLabel =
        s2vShots.length > 0 ? ` [${s2vShots.length} native S2V]` : '';
      const lipSyncSummary = willRunLipSync
        ? `${effectiveLipSyncBackend} on ${dialogueShots.length} dialogue shot(s) (${dialogueShots.map((s) => s.id).join(', ')})` +
          (skippedNativeS2VShots.length > 0
            ? `; skipped ${skippedNativeS2VShots.length} native Wan 2.2 S2V shot(s) (${skippedNativeS2VShots.map((s) => s.id).join(', ')})`
            : '')
        : effectiveLipSyncEnabled
          ? skippedNativeS2VShots.length > 0
            ? `Skipped (all ${skippedNativeS2VShots.length} dialogue shot(s) already use native Wan 2.2 S2V: ${skippedNativeS2VShots.map((s) => s.id).join(', ')})`
            : `Skipped (no dialogue voiceover tracks matched; backend=${effectiveLipSyncBackend})`
          : `Disabled (${parsed.skipLipSync ? '--skip-lipsync' : 'stage preset'})` +
            (skippedNativeS2VShots.length > 0
              ? `; ${skippedNativeS2VShots.length} shot(s) use native Wan 2.2 S2V`
              : '');

      const plannedVideoGenShots = videoGenShots.map((s) => ({
        shotId: s.id,
        mode: s.videoGen!.mode,
        ...(s.videoGen!.inputImage ? { inputImage: s.videoGen!.inputImage } : {}),
        ...(s.videoGen!.inputAudio ? { inputAudio: s.videoGen!.inputAudio } : {}),
        width: s.videoGen!.width,
        height: s.videoGen!.height,
        frames: s.videoGen!.frames,
        fps: s.videoGen!.fps,
        steps: s.videoGen!.steps,
        cfg: s.videoGen!.cfg,
        shift: s.videoGen!.shift,
        useLightningLora: s.videoGen!.useLightningLora,
        tiledVae: s.videoGen!.tiledVae,
      }));

      const orderedStages = [
        {
          order: 1,
          stage: 'videogen',
          enabled: videoGenShots.length > 0,
          summary:
            videoGenShots.length > 0
              ? `Wan 2.2 (${effectiveVgWidth}x${effectiveVgHeight}, up to ${effectiveVgFrames}f, steps=${effectiveSteps}, cfg=${effectiveCfg}, shift=${effectiveShift}, lora=${effectiveUseLightningLora ? 'on' : 'off'}) across ${videoGenShots.length} shot(s)${videoGenModesLabel}`
              : 'Skipped (no videoGen shots)',
          shots: plannedVideoGenShots,
        },
        {
          order: 2,
          stage: 'lipsync',
          enabled: willRunLipSync,
          backend: effectiveLipSyncBackend,
          dialogueShotIds: dialogueShots.map((s) => s.id),
          skippedNativeS2VShotIds: skippedNativeS2VShots.map((s) => s.id),
          summary: lipSyncSummary,
        },
        {
          order: 3,
          stage: 'framegen-upscale',
          enabled: willRunFrameGenOrUpscale,
          rife: {
            enabled: effectiveFrameGenEnabled && effectiveRifeInbetweens > 0,
            model: effectiveRifeModel,
            inbetweens: effectiveRifeInbetweens,
          },
          upscale: {
            enabled: effectiveUpscaleEnabled,
            scale: effectiveUpscaleScale,
            stage: effectiveUpscaleStage,
            model: effectiveUpscaleModel,
          },
          shotIds: interpolatableShots.map((s) => s.id),
          summary: willRunFrameGenOrUpscale
            ? [
                effectiveFrameGenEnabled && effectiveRifeInbetweens > 0
                  ? `RIFE ${effectiveRifeModel} (M=${effectiveRifeInbetweens})`
                  : 'RIFE disabled',
                effectiveUpscaleEnabled
                  ? `Real-ESRGAN ${effectiveUpscaleScale}x (${effectiveUpscaleStage}, ${effectiveUpscaleModel})`
                  : 'Real-ESRGAN disabled',
              ].join(' + ')
            : 'Disabled (raw generated/sliced frames)',
        },
        {
          order: 4,
          stage: 'export',
          enabled: true,
          resolution: exportResolution,
          width: stagedManifest.width,
          height: stagedManifest.height,
          fps: exportFps,
          vfx: effectiveVfx,
          outputPath: exportOutPath,
          summary: `${exportResolution} (${stagedManifest.width}x${stagedManifest.height}) @ ${exportFps} FPS | filmicToneMap=${effectiveVfx.filmicToneMap}, halation=${effectiveVfx.halation}, casSharpen=${effectiveVfx.casSharpen} -> ${exportOutPath}`,
        },
      ];

      const planPayload = {
        dryRun: parsed.dryRun,
        project: parsed.project,
        stage: parsed.stage,
        label: preset.label,
        description: preset.description,
        videoGen: {
          enabled: videoGenShots.length > 0,
          width: effectiveVgWidth,
          height: effectiveVgHeight,
          frames: effectiveVgFrames,
          steps: effectiveSteps,
          cfg: effectiveCfg,
          shift: effectiveShift,
          useLightningLora: effectiveUseLightningLora,
          tiledVae: sampleVg?.tiledVae ?? preset.videoGen.tiledVae,
          shotCount: videoGenShots.length,
          s2vShotIds: s2vShots.map((s) => s.id),
        },
        lipSync: {
          enabled: effectiveLipSyncEnabled,
          willRun: willRunLipSync,
          backend: effectiveLipSyncBackend,
          dialogueShotIds: dialogueShots.map((s) => s.id),
          skippedNativeS2VShotIds: skippedNativeS2VShots.map((s) => s.id),
        },
        frameGen: {
          enabled: effectiveFrameGenEnabled,
          model: effectiveRifeModel,
          inbetweens: effectiveRifeInbetweens,
        },
        upscale: {
          enabled: effectiveUpscaleEnabled,
          scale: effectiveUpscaleScale,
          stage: effectiveUpscaleStage,
          model: effectiveUpscaleModel,
        },
        vfx: effectiveVfx,
        export: {
          resolution: exportResolution,
          width: stagedManifest.width,
          height: stagedManifest.height,
          fps: exportFps,
          outputPath: exportOutPath,
        },
        stages: orderedStages,
        ...(reviewGatePrompt ? { reviewGatePrompt } : {}),
      };

      if (parsed.dryRun) {
        if (parsed.json) {
          log(JSON.stringify(planPayload, null, 2));
        } else {
          log(`Render Dry-Run Plan: project="${parsed.project}" | stage=${parsed.stage} (${preset.label})`);
          log(`  ${preset.description}`);
          for (const step of orderedStages) {
            const flag = step.enabled ? 'RUN ' : 'SKIP';
            log(`  [${step.order}. ${flag}] ${step.stage}: ${step.summary}`);
            if (step.stage === 'videogen' && step.enabled && plannedVideoGenShots.length > 0) {
              for (const shotPlan of plannedVideoGenShots) {
                const audioNote = shotPlan.inputAudio ? `, audio=${shotPlan.inputAudio}` : '';
                log(
                  `      - ${shotPlan.shotId}: ${shotPlan.mode.toUpperCase()} ${shotPlan.width}x${shotPlan.height}, ${shotPlan.frames}f @ ${shotPlan.fps ?? WAN_DEFAULT_FPS} FPS${audioNote}`,
                );
              }
            }
          }
          if (reviewGatePrompt) {
            log('');
            log(reviewGatePrompt);
          }
        }
        return 0;
      }

      if (!parsed.json) {
        log(`Starting two-stage render: project="${parsed.project}" | stage=${parsed.stage} (${preset.label})`);
      }

      // Stage 1: Sequential Wan 2.2 VideoGen (VRAM safety — never run GPU jobs in parallel)
      if (videoGenShots.length > 0) {
        const backend =
          options.videoGenBackend ??
          new ComfyUiWan22Backend({
            repoRoot,
            runtimeDir: parsed.runtimeDir,
            comfyUrl: parsed.comfyUrl,
            lowVram: parsed.lowVram,
            promptTimeoutMs: parsed.stage === 'final' ? 60 * 60 * 1_000 : 30 * 60 * 1_000,
          });

        const runRenderVideoGenShots = async (): Promise<void> => {
          for (const shot of videoGenShots) {
            const vg = shot.videoGen!;
            let resolvedInputImage = vg.inputImage;
            if ((vg.mode === 'i2v' || vg.mode === 's2v') && resolvedInputImage) {
              resolvedInputImage = resolveProjectMediaPath(
                resolvedInputImage,
                projectDir,
                repoRoot,
              ).resolved;
            }
            let resolvedEndImage = vg.endImage;
            if (vg.mode === 'i2v' && resolvedEndImage) {
              resolvedEndImage = resolveProjectMediaPath(
                resolvedEndImage,
                projectDir,
                repoRoot,
              ).resolved;
            }
            let resolvedInputAudio = vg.inputAudio;
            if (vg.mode === 's2v' && resolvedInputAudio) {
              resolvedInputAudio = resolveProjectMediaPath(
                resolvedInputAudio,
                projectDir,
                repoRoot,
              ).resolved;
            }

            const framesDirRel = `.videogen/${shot.id}/frames`;
            const framesOutDir = path.join(projectDir, '.videogen', shot.id, 'frames');
            if (!parsed.json) {
              const audioSuffix = vg.mode === 's2v' && vg.inputAudio ? `, audio=${vg.inputAudio}` : '';
              const endSuffix = vg.mode === 'i2v' && vg.endImage ? `, endImage=${vg.endImage}` : '';
              log(
                `[1/4 VideoGen] Shot "${shot.id}" (${vg.mode.toUpperCase()} ${vg.width}x${vg.height}, ${vg.frames}f @ ${vg.fps} FPS, steps=${vg.steps}, lora=${vg.useLightningLora ? 'on' : 'off'}${endSuffix}${audioSuffix})...`,
              );
            }

            const vgResult = await backend.generate({
              projectDir,
              shotId: shot.id,
              config: {
                ...vg,
                ...(resolvedInputImage ? { inputImage: resolvedInputImage } : {}),
                ...(resolvedEndImage ? { endImage: resolvedEndImage } : {}),
                ...(resolvedInputAudio ? { inputAudio: resolvedInputAudio } : {}),
              },
              outputDir: framesOutDir,
              runtimeDir: parsed.runtimeDir,
              comfyUrl: parsed.comfyUrl,
              ...(parsed.lowVram ? { lowVram: true } : {}),
              onProgress: parsed.json
                ? undefined
                : (info) => log(`  [${info.phase} ${info.percent}%] ${info.message}`),
            });

            const actualCount = vgResult.framePaths.length > 0 ? vgResult.framePaths.length : vg.frames;
            shot.framesDir = framesDirRel;
            shot.frameCount = actualCount;
            delete shot.frameFiles;
            shot.videoGen = {
              ...vg,
              frames: isValidWanFrameCount(actualCount) ? actualCount : vg.frames,
              seed: vgResult.telemetry.seed,
            };
          }
        };

        if (videoGenShots.length > 1 && backend instanceof ComfyUiWan22Backend) {
          await backend.withSharedServer(runRenderVideoGenShots, {
            runtimeDir: parsed.runtimeDir,
            comfyUrl: parsed.comfyUrl,
            lowVram: parsed.lowVram,
            onProgress: parsed.json
              ? undefined
              : (info) => log(`  [${info.phase} ${info.percent}%] ${info.message}`),
          });
        } else {
          await runRenderVideoGenShots();
        }
      }

      // Stage 2: Optional Audio-Driven Lip-Sync on dialogue shots
      const lipSyncedDirByShot = new Map<string, string>();
      if (willRunLipSync) {
        if (!parsed.json) {
          log(
            `[2/4 Lip-Sync] Running ${effectiveLipSyncBackend} on ${dialogueShots.length} dialogue shot(s)...`,
          );
        }
        const lipRes = await runLipSync({
          projectDir,
          manifest: stagedManifest,
          shotIds: dialogueShots.map((s) => s.id),
          backend: effectiveLipSyncBackend,
          repoRoot,
          runtimeDir: parsed.runtimeDir,
          comfyUrl: parsed.comfyUrl,
          execRunner: options.execRunner,
        });
        for (const item of lipRes.processed) {
          lipSyncedDirByShot.set(item.shotId, item.outputFramesDir);
          if (!parsed.json) {
            log(
              `  Shot "${item.shotId}": ${item.frameCount} RGB24 frames (${item.width}x${item.height}) -> ${item.outputFramesDir}`,
            );
          }
        }
      }

      // Stage 3: Optional RIFE + Real-ESRGAN 2x Supersampling
      let generatedVariantId: string | undefined;
      if (willRunFrameGenOrUpscale) {
        const upscaleConfig: UpscaleConfig | undefined = effectiveUpscaleEnabled
          ? {
              enabled: true,
              scale: effectiveUpscaleScale,
              stage: effectiveUpscaleStage,
              model: effectiveUpscaleModel,
              gpuId: 0,
            }
          : undefined;

        for (const shot of interpolatableShots) {
          const lipDir = lipSyncedDirByShot.get(shot.id);
          let keyframePaths: string[];
          let keyframesDir: string;
          let sourcePath: string;

          if (lipDir && existsSync(lipDir)) {
            const entries = (await readdir(lipDir, { withFileTypes: true }))
              .filter((e) => e.isFile() && e.name.toLowerCase().endsWith('.png'))
              .map((e) => e.name)
              .sort((a, b) => a.localeCompare(b, undefined, { numeric: true }));
            keyframePaths = entries.map((f) => path.join(lipDir, f));
            keyframesDir = `.lipsync/${shot.id}`;
            sourcePath = `.lipsync/${shot.id}`;
          } else {
            const kf = await ensureShotKeyframes(projectDir, shot);
            keyframePaths = kf.keyframePaths;
            keyframesDir = kf.keyframesDir;
            sourcePath = kf.sourcePath;
          }

          const rifeM = effectiveFrameGenEnabled ? effectiveRifeInbetweens : 0;
          if (!parsed.json) {
            log(
              `[3/4 FrameGen] Shot "${shot.id}" (${effectiveRifeModel}, M=${rifeM}${upscaleConfig ? `, upscale=${upscaleConfig.scale}x-${upscaleConfig.stage}` : ''})...`,
            );
          }

          const sweepRes = await runFrameGen({
            projectDir,
            projectId: stagedManifest.id,
            shotId: shot.id,
            sourcePath,
            sourceFps: shot.sourceFps,
            keyframePaths,
            keyframesDir,
            models: [effectiveRifeModel],
            inbetweensList: [rifeM],
            gpuId: 0,
            upscale: upscaleConfig,
            onProgress: parsed.json ? undefined : (_p, msg) => log(`  ${msg}`),
          });
          if (!generatedVariantId && sweepRes.variants[0]?.variantId) {
            generatedVariantId = sweepRes.variants[0].variantId;
          }
        }
      } else if (lipSyncedDirByShot.size > 0) {
        // Point frame_sequence shots directly at lip-synced RGB24 frames when RIFE/upscale is skipped.
        for (const shot of stagedManifest.shots) {
          if (shot.type === 'frame_sequence' && lipSyncedDirByShot.has(shot.id)) {
            shot.framesDir = `.lipsync/${shot.id}`;
            delete shot.frameFiles;
          }
        }
      }

      // Persist `.render/stage-<stage>.json` metadata and write staged manifest for export.
      // For `--stage draft`, preserve and restore original `project.json` in `finally` so
      // a subsequent `render --stage final` still plans the full original frame counts/VFX.
      const recheck = validateProjectManifest(stagedManifest);
      if (!recheck.valid) {
        throw new Error(
          `render: staged manifest for "${parsed.project}" failed validation: ${recheck.errors.join('; ')}`,
        );
      }

      const originalManifestRaw = await readFile(manifestPath, 'utf8');

      const renderMetaDir = path.join(projectDir, '.render');
      await mkdir(renderMetaDir, { recursive: true });
      const stageMetaPath = path.join(renderMetaDir, `stage-${parsed.stage}.json`);
      await writeFile(
        stageMetaPath,
        `${JSON.stringify(
          {
            ...planPayload,
            dryRun: false,
            generatedVariantId,
            renderedAt: new Date().toISOString(),
          },
          null,
          2,
        )}\n`,
        'utf8',
      );

      // Stage 4: Headless WebCodecs MP4 Export
      if (!parsed.json) {
        log(
          `[4/4 Export] Rendering ${exportResolution} @ ${exportFps} FPS -> ${exportOutPath}...`,
        );
      }

      let exp: Awaited<ReturnType<typeof runHeadlessExport>>;
      try {
        await writeFile(manifestPath, `${JSON.stringify(stagedManifest, null, 2)}\n`, 'utf8');
        exp = await runHeadlessExport({
          repoRoot,
          project: parsed.project,
          variant: generatedVariantId,
          fps: exportFps,
          resolution: exportResolution,
          cas: effectiveVfx.casSharpen,
          exportName: path.basename(exportOutPath),
          outPath: exportOutPath,
          timeoutMs: parsed.stage === 'final' ? 900_000 : 300_000,
          onLog: parsed.json ? undefined : (m) => log(`  ${m}`),
        });
      } finally {
        if (parsed.stage === 'draft') {
          await writeFile(manifestPath, originalManifestRaw, 'utf8');
        }
      }

      if (parsed.json) {
        log(
          JSON.stringify(
            {
              ...planPayload,
              dryRun: false,
              stageMetadataPath: stageMetaPath,
              variantId: generatedVariantId,
              exportResult: {
                savedPath: exp.savedPath,
                sizeBytes: exp.sizeBytes,
                durationMs: exp.durationMs,
                containerValid: exp.containerValid,
                fastStart: exp.container.fastStart,
              },
            },
            null,
            2,
          ),
        );
      } else {
        log(
          `Render (${parsed.stage}) complete -> ${exp.savedPath} (${(exp.sizeBytes / 1024).toFixed(1)} KB, ` +
            `container=${exp.containerValid ? 'VALID' : 'INVALID'}, fastStart=${exp.container.fastStart}, ${(exp.durationMs / 1000).toFixed(2)}s)`,
        );
        if (reviewGatePrompt) {
          log('');
          log(reviewGatePrompt);
        }
      }

      return exp.containerValid ? 0 : 1;
    }

    case 'lipsync-probe': {
      const allProbes = await probeLipSync({
        repoRoot,
        runtimeDir: parsed.runtimeDir,
        gpuVendor: parsed.gpuVendor,
      });
      const probes = parsed.backend
        ? allProbes.filter((p) => p.backend === parsed.backend)
        : allProbes;

      if (parsed.json) {
        log(JSON.stringify({ backends: probes }, null, 2));
        return 0;
      }

      log(`Lip-Sync Backends (${probes.length}):`);
      for (const p of probes) {
        const status = p.installed && p.weightsReady ? 'READY' : p.installed ? 'NO WEIGHTS' : 'NOT INSTALLED';
        log(
          `  ${p.backend.padEnd(12)} | ${status.padEnd(13)} | installed=${String(p.installed).padEnd(5)} | weights=${String(p.weightsReady).padEnd(5)} | ${p.repoDir}`,
        );
        for (const note of p.notes) {
          log(`    Note: ${note}`);
        }
      }
      return 0;
    }

    case 'lipsync-run': {
      const { projectDir, manifest } = await loadValidatedProject(repoRoot, parsed.project);
      const backend =
        parsed.backend ?? manifest.defaultLipSync?.backend ?? DEFAULT_LIPSYNC_BACKEND;

      if (!parsed.json) {
        log(
          `Running lip-sync (backend=${backend}) on project "${parsed.project}"${parsed.shot ? ` (shot=${parsed.shot})` : ''}...`,
        );
      }

      const result = await runLipSync({
        projectDir,
        manifest,
        shotIds: parsed.shot ? [parsed.shot] : undefined,
        backend,
        inferenceSteps: parsed.inferenceSteps,
        guidanceScale: parsed.guidanceScale,
        padPx: parsed.padPx,
        repoRoot,
        runtimeDir: parsed.runtimeDir,
        gpuVendor: parsed.gpuVendor,
        comfyUrl: parsed.comfyUrl,
        execRunner: options.execRunner,
      });

      if (parsed.json) {
        log(JSON.stringify(result, null, 2));
      } else {
        log(
          `Lip-sync complete (backend=${result.backend}): processed=${result.processed.length}, skipped=${result.skipped.length}`,
        );
        for (const item of result.processed) {
          log(
            `  [OK]   ${item.shotId}: ${item.frameCount} RGB24 frames (${item.width}x${item.height}, ${(item.durationMs / 1000).toFixed(2)}s) -> ${item.outputFramesDir}`,
          );
        }
        for (const skip of result.skipped) {
          log(`  [SKIP] ${skip.shotId}: ${skip.reason}`);
        }
      }
      return 0;
    }

    case 'doctor': {
      const report = await runStudioDoctor({
        repoRoot,
        runtimeDir: parsed.runtimeDir,
        gpuVendor: parsed.gpuVendor,
        execRunner: options.execRunner,
      });

      if (parsed.json) {
        log(JSON.stringify(report, null, 2));
        return report.ok ? 0 : 1;
      }

      log(`Frame-Gen Studio Doctor (${report.platform}/${report.arch}, Node ${report.nodeVersion}${report.runningUnderAgyNode ? ' via agy-node' : ''})`);
      log(`  GPU Hardware:  ${report.hardware.vendor} (${report.hardware.backend.toUpperCase()})${report.hardware.gpuName ? ` — ${report.hardware.gpuName}` : ''} | System RAM: ${report.systemRamGb} GB${report.recommendLowVramMode ? ' [Low-VRAM TI2V-5B Recommended]' : ''}`);
      log(`  Runtime Dir:   ${report.paths.runtimeDir}${report.disk.availableGb !== undefined ? ` (${report.disk.availableGb} GB free)` : ''}`);
      log(`  Tools Dir:     ${report.paths.toolsDir}`);
      log(`  Config File:   ${report.paths.configPath}`);
      log(
        `  Tooling:       browser=${report.tooling.browserAvailable ? 'OK' : 'MISSING'} | ` +
          `git=${report.tooling.gitAvailable ? 'yes' : 'no (zip/iso-git fallback)'} | ` +
          `uv=${report.tooling.uvAvailable ? 'yes' : 'no'} | ` +
          `pnpm=${report.tooling.pnpmAvailable ? 'yes' : 'no (agy-node standalone)'}`,
      );
      log(
        `  Vulkan Tools:  nihui=${report.vulkanTools.nihuiRifeInstalled} | tntwise=${report.vulkanTools.tntwiseRifeInstalled} (${report.vulkanTools.rifeModelCount} models) | realesrgan=${report.vulkanTools.realesrganInstalled}`,
      );
      log(
        `  VideoGen:      ComfyUI=${report.videoGen.comfyInstalled} | PyTorchGPU=${report.videoGen.torchGpuReady} | ` +
          `shared=${report.videoGen.models.sharedReady} | ti2v-5b=${report.videoGen.models.ti2v5bReady} | i2v=${report.videoGen.models.i2vReady} | ` +
          `t2v=${report.videoGen.models.t2vReady} | s2v=${report.videoGen.models.s2vReady}`,
      );
      log(
        `  Voices:        voice-cloner=${report.voice.voiceClonerInstalled ? `OK (${report.paths.voiceClonerBinaryPath})` : 'not installed'} | ` +
          `GEMINI_API_KEY=${report.voice.geminiApiKeyConfigured ? 'configured' : 'not set'}`,
      );
      log(
        `  Tiers Ready:   Lite=${report.tiers.liteReady} | Low-VRAM-5B=${report.tiers.lowVram5bReady} | Standard-I2V=${report.tiers.standardI2vReady} | Full-Cinema=${report.tiers.fullCinemaReady}`,
      );
      if (report.nextSteps.length > 0) {
        log('  Next Steps:');
        for (const step of report.nextSteps) {
          log(`    - ${step}`);
        }
      }
      return report.ok ? 0 : 1;
    }

    case 'config-get': {
      const configPath = resolveStudioConfigPath();
      const config = readStudioUserConfig({ configPath });
      if (parsed.json) {
        log(JSON.stringify({ configPath, config }, null, 2));
      } else {
        log(`Config File: ${configPath}`);
        log(JSON.stringify(config, null, 2));
      }
      return 0;
    }

    case 'config-set': {
      const saved = await writeStudioUserConfig({
        ...(parsed.runtimeDir !== undefined ? { runtimeDir: parsed.runtimeDir } : {}),
        ...(parsed.voiceClonerDir !== undefined ? { voiceClonerDir: parsed.voiceClonerDir } : {}),
        ...(parsed.toolsDir !== undefined ? { toolsDir: parsed.toolsDir } : {}),
        ...(parsed.voiceClonerRepoUrl !== undefined
          ? { voiceClonerRepoUrl: parsed.voiceClonerRepoUrl }
          : {}),
      });
      if (parsed.json) {
        log(JSON.stringify(saved, null, 2));
      } else {
        log(`Saved Frame-Gen Studio config -> ${saved.configPath}`);
        log(JSON.stringify(saved.config, null, 2));
      }
      return 0;
    }

    case 'voice-clone-doctor': {
      const result = await runVoiceClonerDoctor({
        device: parsed.device,
        binPath: parsed.binPath,
        repoRoot,
        execRunner: options.execRunner,
      });

      if (parsed.json) {
        log(JSON.stringify(result, null, 2));
      } else {
        log(
          `Voice-Cloner Doctor: ${result.ok ? 'PASS' : 'FAIL'} (exitCode=${result.exitCode}, ${result.durationMs.toFixed(0)}ms)`,
        );
        log(`  Binary: ${result.binaryPath}`);
        if (result.deviceSummary) {
          log(`  Compute Device: ${result.deviceSummary}`);
        }
        if (!result.ok && result.stderr.trim().length > 0) {
          log(`  Details: ${result.stderr.trim()}`);
        }
      }
      return result.ok ? 0 : 1;
    }

    case 'voice-clone-setup': {
      if (!parsed.json) {
        log(`Setting up local voice_cloner inside Frame-Gen Studio runtime...`);
      }
      const result = await setupVoiceCloner({
        repoRoot,
        repoUrl: parsed.repoUrl,
        fromLocal: parsed.fromLocal,
        installDir: parsed.installDir,
        runtimeDir: parsed.runtimeDir,
        branch: parsed.branch,
        force: parsed.force,
        skipVenv: parsed.skipVenv,
        execRunner: options.execRunner,
        onProgress: parsed.json ? undefined : (m) => log(`  ${m}`),
      });

      if (parsed.json) {
        log(JSON.stringify(result, null, 2));
      } else {
        log(
          `Voice-Cloner setup complete (${result.sourceMethod}) -> ${result.installDir}`,
        );
        log(`  Binary: ${result.binaryPath}`);
        if (result.configPath) {
          log(`  Saved config: ${result.configPath}`);
        }
        if (result.doctor) {
          log(
            `  Doctor: ${result.doctor.ok ? 'PASS' : 'FAIL'}${result.doctor.deviceSummary ? ` (${result.doctor.deviceSummary})` : ''}`,
          );
        }
        for (const w of result.warnings) {
          log(`  [WARN] ${w}`);
        }
      }
      return 0;
    }

    case 'voice-clone-clone': {
      const { projectDir, manifest } = await loadValidatedProject(repoRoot, parsed.project);

      const resolvedSpeakerRefs: Record<string, string> = {};
      for (const [speaker, refPath] of Object.entries(parsed.speakerRefs)) {
        if (path.isAbsolute(refPath)) {
          resolvedSpeakerRefs[speaker] = refPath;
        } else {
          const projectCand = path.resolve(projectDir, refPath);
          const repoCand = path.resolve(repoRoot, refPath);
          const cwdCand = path.resolve(refPath);
          resolvedSpeakerRefs[speaker] = existsSync(projectCand)
            ? projectCand
            : existsSync(repoCand)
              ? repoCand
              : existsSync(cwdCand)
                ? cwdCand
                : refPath;
        }
      }

      if (!parsed.json) {
        log(
          `Cloning project voiceovers for "${parsed.project}" (variant=${parsed.variant}, speakers=${Object.keys(resolvedSpeakerRefs).join(', ')})...`,
        );
      }

      const result = await cloneProjectVoiceovers({
        projectDir,
        repoRoot,
        manifest,
        speakerRefs: resolvedSpeakerRefs,
        variant: parsed.variant,
        device: parsed.device,
        temperature: parsed.temperature,
        exaggeration: parsed.exaggeration,
        cfgWeight: parsed.cfgWeight,
        seed: parsed.seed,
        offline: parsed.offline,
        writeManifest: parsed.writeManifest,
        fitShotsToAudio: parsed.fitShots,
        binPath: parsed.binPath,
        execRunner: options.execRunner,
      });

      if (parsed.json) {
        log(
          JSON.stringify(
            {
              binaryPath: result.binaryPath,
              variant: result.variant,
              outputs: result.outputs,
              tracks: result.tracks,
              timingIssues: result.timingIssues,
              hasTimingIssues: result.hasTimingIssues,
              commandDurationMs: result.commandDurationMs,
              warnings: result.warnings,
              manifestWritten: result.manifestWritten,
              manifestPath: result.manifestPath,
            },
            null,
            2,
          ),
        );
      } else {
        for (const out of result.outputs) {
          log(
            `  [CLONE] ${out.lineId} (${out.speaker}): ${out.durationSec.toFixed(3)}s (${out.sampleRate}Hz, ${(out.bytes / 1024).toFixed(1)} KB) -> ${out.outputPath}`,
          );
        }
        log(
          `Voice-clone complete: ${result.outputs.length} line(s) | variant=${result.variant} | ` +
            `timing=${result.hasTimingIssues ? `${result.timingIssues.length} ISSUE(S)` : 'CLEAN (0 overlap/bleed)'}` +
            `${result.manifestWritten && result.manifestPath ? ` | updated ${result.manifestPath}` : ''}`,
        );
        for (const w of result.warnings) {
          log(`  [WARN] ${w}`);
        }
        for (const issue of result.timingIssues) {
          log(`  [TIMING ${issue.kind}] ${issue.message}`);
        }
      }

      return 0;
    }

    case 'export': {
      const { projectDir, manifest } = await loadValidatedProject(repoRoot, parsed.project);

      if (parsed.encoder === 'ffmpeg') {
        const indexPath = path.join(projectDir, '.framegen', 'index.json');
        const index = await readProjectFrameGenIndex(indexPath);
        const shots = selectInterpolatableShots(manifest, parsed.shot);
        const targetShot = shots[0];
        const shotManifest = index?.shots[targetShot.id];

        let inputDir: string;
        let frameFiles: string[] | undefined;

        if (shotManifest && shotManifest.variants.length > 0) {
          const chosenVariant = parsed.variant
            ? shotManifest.variants.find((v) => v.variantId === parsed.variant)
            : shotManifest.variants.find((v) => v.variantId === shotManifest.defaultVariantId) ??
              shotManifest.variants[0];
          if (!chosenVariant) {
            throw new Error(
              `Variant "${parsed.variant}" not found for shot "${targetShot.id}" in ${indexPath}.`,
            );
          }
          inputDir = path.resolve(projectDir, chosenVariant.framesDir);
          frameFiles = chosenVariant.frameFiles;
        } else {
          const kf = await ensureShotKeyframes(projectDir, targetShot);
          inputDir = path.resolve(projectDir, kf.keyframesDir);
          frameFiles = kf.keyframePaths.map((p) => path.basename(p));
        }

        const outPath = parsed.out
          ? path.resolve(parsed.out)
          : path.join(
              repoRoot,
              'exports',
              `${parsed.project}${parsed.variant ? `-${parsed.variant}` : ''}-${parsed.fps}fps.mp4`,
            );

        const dim =
          parsed.resolution === '720p'
            ? { width: 1280, height: 720 }
            : { width: 1920, height: 1080 };

        const res = await encodePngSequenceWithFfmpeg({
          inputDir,
          frameFiles,
          outputPath: outPath,
          fps: parsed.fps,
          width: dim.width,
          height: dim.height,
          loopCount: parsed.loopCount ?? 1,
        });

        log(
          `FFmpeg export complete -> ${res.outputPath} (${(res.sizeBytes / 1024).toFixed(1)} KB, ` +
            `${res.frameCount} frames @ ${res.fps} FPS, container=${res.container.valid ? 'VALID' : 'INVALID'}, fastStart=${res.container.fastStart})`,
        );

        const probe = await probeMediaWithFfprobe(res.outputPath);
        if (probe.available && probe.video) {
          log(
            `  ffprobe: ${probe.video.codecName} ${probe.video.width}x${probe.video.height} @ ${probe.video.fps?.toFixed(2) ?? '?'} FPS`,
          );
        }
        return res.container.valid ? 0 : 1;
      }

      const defaultExportName = parsed.out
        ? path.basename(parsed.out)
        : parsed.quad
          ? `${parsed.project}-quad-${parsed.fps}fps.mp4`
          : `${parsed.project}${parsed.variant ? `-${parsed.variant}` : ''}-${parsed.resolution}-${parsed.fps}fps.mp4`;

      const exp = await runHeadlessExport({
        repoRoot,
        project: parsed.project,
        shot: parsed.shot,
        variant: parsed.variant,
        quad: parsed.quad,
        fps: parsed.fps,
        resolution: parsed.resolution,
        sourceFps: parsed.sourceFps,
        loopCount: parsed.loopCount,
        benchmarkOnly: parsed.benchmarkOnly,
        theme: parsed.theme,
        cas: parsed.cas,
        hud: parsed.hud,
        exportName: defaultExportName,
        outPath: parsed.out ? path.resolve(parsed.out) : undefined,
        onLog: (m) => log(`  ${m}`),
      });

      log(
        `Export complete -> ${exp.savedPath} (${(exp.sizeBytes / 1024).toFixed(1)} KB, ` +
          `container=${exp.containerValid ? 'VALID' : 'INVALID'}, fastStart=${exp.container.fastStart}, ${(exp.durationMs / 1000).toFixed(2)}s)`,
      );

      const probe = await probeMediaWithFfprobe(exp.savedPath);
      if (probe.available && probe.video) {
        log(
          `  ffprobe: video=${probe.video.codecName} ${probe.video.width}x${probe.video.height}` +
            (probe.audio ? ` | audio=${probe.audio.codecName} ${probe.audio.sampleRate ?? '?'}Hz` : ''),
        );
      }

      return exp.containerValid ? 0 : 1;
    }

    case 'init-project': {
      const scaffold = await initProjectScaffold({
        repoRoot,
        name: parsed.name,
        theme: parsed.theme,
        sheet: parsed.sheet,
        cols: parsed.cols,
        rows: parsed.rows,
        sourceFps: parsed.sourceFps,
        fps: parsed.fps,
        title: parsed.title,
      });
      log(`Initialized project "${parsed.name}" (theme=${parsed.theme}) -> ${scaffold.manifestPath}`);
      if (scaffold.sheetDestPath) {
        log(`Copied contact sheet -> ${scaffold.sheetDestPath}`);
      }
      return 0;
    }

    case 'dev': {
      const { createServer } = await import('vite');
      const server = await createServer({
        root: repoRoot,
        server: {
          host: parsed.host,
          port: parsed.port,
          strictPort: false,
        },
      });
      await server.listen();
      const address = server.httpServer?.address();
      const actualPort = typeof address === 'object' && address !== null ? address.port : parsed.port;
      const query = parsed.project ? `/?project=${encodeURIComponent(parsed.project)}` : '/';
      log(`Frame-Gen Studio running at http://localhost:${actualPort}${query}`);

      await new Promise<void>((resolve) => {
        const shutdown = () => {
          void server.close().finally(() => resolve());
        };
        process.once('SIGINT', shutdown);
        process.once('SIGTERM', shutdown);
      });
      return 0;
    }
  }
}

/* -------------------------------------------------------------------------- */
/* Direct CLI Entrypoint Guard                                                */
/* -------------------------------------------------------------------------- */

function isDirectEntrypoint(): boolean {
  const entry = process.argv[1];
  if (!entry) return false;
  try {
    return path.resolve(entry) === path.resolve(fileURLToPath(import.meta.url));
  } catch {
    return false;
  }
}

if (isDirectEntrypoint()) {
  void runCli(process.argv.slice(2)).then(
    (code) => {
      process.exitCode = code;
    },
    (err: unknown) => {
      const message = err instanceof Error ? err.message : String(err);
      console.error(`Error: ${message}`);
      process.exitCode = 1;
    },
  );
}
