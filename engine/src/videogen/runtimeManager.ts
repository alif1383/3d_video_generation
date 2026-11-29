import { existsSync, readdirSync, statSync } from 'node:fs';
import { cp, mkdir, readFile, rename, rm, writeFile } from 'node:fs/promises';
import path from 'node:path';
import type { VideoGenMode } from '../core/types.js';
import { readStudioUserConfig, writeStudioUserConfig } from '../core/userConfig.js';
import {
  defaultExecRunner,
  type ExecCommandOptions,
  type ExecCommandResult,
  type ExecRunner,
} from '../framegen/toolManager.js';
import {
  detectHardwareProfile,
  ROCM_TORCH_INDEX_URL,
  selectTorchWheelSpec,
  type GpuVendorPreference,
  type HardwareProfile,
} from './hardwareDetect.js';

export type { ExecCommandOptions, ExecCommandResult, ExecRunner };

/* -------------------------------------------------------------------------- */
/* Constants & Verified HuggingFace Wan 2.2 14B FP8 Model Catalog             */
/* -------------------------------------------------------------------------- */

export const COMFYUI_REPO_URL = 'https://github.com/Comfy-Org/ComfyUI.git';
export const COMFYUI_ARCHIVE_URL =
  'https://github.com/Comfy-Org/ComfyUI/archive/refs/heads/master.zip';
export { ROCM_TORCH_INDEX_URL };
export const ROCM_TORCH_PACKAGES = [
  'torch[device-gfx1201]==2.13.0+rocm10.0.0',
  'torchvision[device-gfx1201]==0.28.0+rocm10.0.0',
  'torchaudio==2.11.0.2+rocm10.0.0',
] as const;

export type Wan22ModelCategory =
  | 'text_encoders'
  | 'vae'
  | 'diffusion_models'
  | 'loras'
  | 'audio_encoders';
export type Wan22ModelGroup = 'shared' | 't2v' | 'i2v' | 's2v' | 'ti2v-5b';
export type Wan22ModelRole =
  | 'text_encoder'
  | 'vae'
  | 't2v_high_noise'
  | 't2v_low_noise'
  | 't2v_lora_high_noise'
  | 't2v_lora_low_noise'
  | 'i2v_high_noise'
  | 'i2v_low_noise'
  | 'i2v_lora_high_noise'
  | 'i2v_lora_low_noise'
  | 's2v_model'
  | 's2v_audio_encoder'
  | 'ti2v_5b_model'
  | 'ti2v_5b_vae';

export interface Wan22ModelSpec {
  readonly id: Wan22ModelRole;
  readonly group: Wan22ModelGroup;
  readonly category: Wan22ModelCategory;
  readonly filename: string;
  /** Relative path beneath `<runtimeDir>/ComfyUI/models`. */
  readonly relativePath: string;
  readonly url: string;
  /** Approximate download size in bytes for budgeting/UI reporting. */
  readonly approximateBytes: number;
  readonly description: string;
}

const HF_WAN21_BASE =
  'https://huggingface.co/Comfy-Org/Wan_2.1_ComfyUI_repackaged/resolve/main/split_files';
const HF_WAN22_BASE =
  'https://huggingface.co/Comfy-Org/Wan_2.2_ComfyUI_Repackaged/resolve/main/split_files';

/**
 * Canonical filenames for all 12 verified Wan 2.2 14B FP8 (T2V, I2V, S2V) + 4-step LightX2V LoRA files.
 */
export const WAN22_MODEL_FILENAMES = {
  textEncoder: 'umt5_xxl_fp8_e4m3fn_scaled.safetensors',
  vae: 'wan_2.1_vae.safetensors',
  t2vHighNoise: 'wan2.2_t2v_high_noise_14B_fp8_scaled.safetensors',
  t2vLowNoise: 'wan2.2_t2v_low_noise_14B_fp8_scaled.safetensors',
  t2vLoraHighNoise: 'wan2.2_t2v_lightx2v_4steps_lora_v1.1_high_noise.safetensors',
  t2vLoraLowNoise: 'wan2.2_t2v_lightx2v_4steps_lora_v1.1_low_noise.safetensors',
  i2vHighNoise: 'wan2.2_i2v_high_noise_14B_fp8_scaled.safetensors',
  i2vLowNoise: 'wan2.2_i2v_low_noise_14B_fp8_scaled.safetensors',
  i2vLoraHighNoise: 'wan2.2_i2v_lightx2v_4steps_lora_v1_high_noise.safetensors',
  i2vLoraLowNoise: 'wan2.2_i2v_lightx2v_4steps_lora_v1_low_noise.safetensors',
  s2vModel: 'wan2.2_s2v_14B_fp8_scaled.safetensors',
  s2vAudioEncoder: 'wav2vec2_large_english_fp16.safetensors',
  ti2v5bModel: 'wan2.2_ti2v_5B_fp16.safetensors',
  ti2v5bVae: 'wan2.2_vae.safetensors',
} as const;

/**
 * Verified HuggingFace catalog for the lower-VRAM Wan 2.2 TI2V-5B dense model
 * (single-stage 5B UNet + high-compression 16x16x4 Wan 2.2 VAE — fits 6-8 GB VRAM + 16 GB RAM).
 */
export const WAN22_TI2V_5B_CATALOG: readonly Wan22ModelSpec[] = [
  {
    id: 'ti2v_5b_model',
    group: 'ti2v-5b',
    category: 'diffusion_models',
    filename: WAN22_MODEL_FILENAMES.ti2v5bModel,
    relativePath: `diffusion_models/${WAN22_MODEL_FILENAMES.ti2v5bModel}`,
    url: `${HF_WAN22_BASE}/diffusion_models/${WAN22_MODEL_FILENAMES.ti2v5bModel}`,
    approximateBytes: 9_999_658_848,
    description: 'Wan 2.2 TI2V 5B FP16 dense text/image-to-video model (Low-VRAM 6-8 GB mode)',
  },
  {
    id: 'ti2v_5b_vae',
    group: 'ti2v-5b',
    category: 'vae',
    filename: WAN22_MODEL_FILENAMES.ti2v5bVae,
    relativePath: `vae/${WAN22_MODEL_FILENAMES.ti2v5bVae}`,
    url: `${HF_WAN22_BASE}/vae/${WAN22_MODEL_FILENAMES.ti2v5bVae}`,
    approximateBytes: 1_409_400_960,
    description: 'Wan 2.2 high-compression (16x16x4, 48-ch) video VAE required by Wan 2.2 TI2V-5B',
  },
] as const;

/**
 * Verified HuggingFace catalog of all 10 Wan 2.2 14B FP8 + LightX2V 4-step LoRA files
 * (shared text encoder & VAE, T2V dual-expert + LoRAs, I2V dual-expert + LoRAs).
 */
export const WAN22_MODEL_CATALOG: readonly Wan22ModelSpec[] = [
  {
    id: 'text_encoder',
    group: 'shared',
    category: 'text_encoders',
    filename: WAN22_MODEL_FILENAMES.textEncoder,
    relativePath: `text_encoders/${WAN22_MODEL_FILENAMES.textEncoder}`,
    url: `${HF_WAN21_BASE}/text_encoders/${WAN22_MODEL_FILENAMES.textEncoder}`,
    approximateBytes: 6_735_000_000,
    description: 'UMT5-XXL FP8 scaled text encoder shared by Wan 2.2 T2V and I2V',
  },
  {
    id: 'vae',
    group: 'shared',
    category: 'vae',
    filename: WAN22_MODEL_FILENAMES.vae,
    relativePath: `vae/${WAN22_MODEL_FILENAMES.vae}`,
    url: `${HF_WAN22_BASE}/vae/${WAN22_MODEL_FILENAMES.vae}`,
    approximateBytes: 254_000_000,
    description: 'Wan 2.1 spatio-temporal video VAE shared by Wan 2.2 T2V and I2V',
  },
  {
    id: 't2v_high_noise',
    group: 't2v',
    category: 'diffusion_models',
    filename: WAN22_MODEL_FILENAMES.t2vHighNoise,
    relativePath: `diffusion_models/${WAN22_MODEL_FILENAMES.t2vHighNoise}`,
    url: `${HF_WAN22_BASE}/diffusion_models/${WAN22_MODEL_FILENAMES.t2vHighNoise}`,
    approximateBytes: 14_300_000_000,
    description: 'Wan 2.2 T2V 14B FP8 high-noise MoE expert',
  },
  {
    id: 't2v_low_noise',
    group: 't2v',
    category: 'diffusion_models',
    filename: WAN22_MODEL_FILENAMES.t2vLowNoise,
    relativePath: `diffusion_models/${WAN22_MODEL_FILENAMES.t2vLowNoise}`,
    url: `${HF_WAN22_BASE}/diffusion_models/${WAN22_MODEL_FILENAMES.t2vLowNoise}`,
    approximateBytes: 14_300_000_000,
    description: 'Wan 2.2 T2V 14B FP8 low-noise MoE expert',
  },
  {
    id: 't2v_lora_high_noise',
    group: 't2v',
    category: 'loras',
    filename: WAN22_MODEL_FILENAMES.t2vLoraHighNoise,
    relativePath: `loras/${WAN22_MODEL_FILENAMES.t2vLoraHighNoise}`,
    url: `${HF_WAN22_BASE}/loras/${WAN22_MODEL_FILENAMES.t2vLoraHighNoise}`,
    approximateBytes: 1_225_000_000,
    description: 'Wan 2.2 T2V LightX2V 4-step acceleration LoRA v1.1 (high-noise)',
  },
  {
    id: 't2v_lora_low_noise',
    group: 't2v',
    category: 'loras',
    filename: WAN22_MODEL_FILENAMES.t2vLoraLowNoise,
    relativePath: `loras/${WAN22_MODEL_FILENAMES.t2vLoraLowNoise}`,
    url: `${HF_WAN22_BASE}/loras/${WAN22_MODEL_FILENAMES.t2vLoraLowNoise}`,
    approximateBytes: 1_225_000_000,
    description: 'Wan 2.2 T2V LightX2V 4-step acceleration LoRA v1.1 (low-noise)',
  },
  {
    id: 'i2v_high_noise',
    group: 'i2v',
    category: 'diffusion_models',
    filename: WAN22_MODEL_FILENAMES.i2vHighNoise,
    relativePath: `diffusion_models/${WAN22_MODEL_FILENAMES.i2vHighNoise}`,
    url: `${HF_WAN22_BASE}/diffusion_models/${WAN22_MODEL_FILENAMES.i2vHighNoise}`,
    approximateBytes: 14_300_000_000,
    description: 'Wan 2.2 I2V 14B FP8 high-noise MoE expert',
  },
  {
    id: 'i2v_low_noise',
    group: 'i2v',
    category: 'diffusion_models',
    filename: WAN22_MODEL_FILENAMES.i2vLowNoise,
    relativePath: `diffusion_models/${WAN22_MODEL_FILENAMES.i2vLowNoise}`,
    url: `${HF_WAN22_BASE}/diffusion_models/${WAN22_MODEL_FILENAMES.i2vLowNoise}`,
    approximateBytes: 14_300_000_000,
    description: 'Wan 2.2 I2V 14B FP8 low-noise MoE expert',
  },
  {
    id: 'i2v_lora_high_noise',
    group: 'i2v',
    category: 'loras',
    filename: WAN22_MODEL_FILENAMES.i2vLoraHighNoise,
    relativePath: `loras/${WAN22_MODEL_FILENAMES.i2vLoraHighNoise}`,
    url: `${HF_WAN22_BASE}/loras/${WAN22_MODEL_FILENAMES.i2vLoraHighNoise}`,
    approximateBytes: 1_225_000_000,
    description: 'Wan 2.2 I2V LightX2V 4-step acceleration LoRA v1 (high-noise)',
  },
  {
    id: 'i2v_lora_low_noise',
    group: 'i2v',
    category: 'loras',
    filename: WAN22_MODEL_FILENAMES.i2vLoraLowNoise,
    relativePath: `loras/${WAN22_MODEL_FILENAMES.i2vLoraLowNoise}`,
    url: `${HF_WAN22_BASE}/loras/${WAN22_MODEL_FILENAMES.i2vLoraLowNoise}`,
    approximateBytes: 1_225_000_000,
    description: 'Wan 2.2 I2V LightX2V 4-step acceleration LoRA v1 (low-noise)',
  },
  {
    id: 's2v_model',
    group: 's2v',
    category: 'diffusion_models',
    filename: WAN22_MODEL_FILENAMES.s2vModel,
    relativePath: `diffusion_models/${WAN22_MODEL_FILENAMES.s2vModel}`,
    url: `${HF_WAN22_BASE}/diffusion_models/${WAN22_MODEL_FILENAMES.s2vModel}`,
    approximateBytes: 16_394_832_474,
    description: 'Wan 2.2 S2V 14B FP8 audio-driven speech-to-video diffusion model',
  },
  {
    id: 's2v_audio_encoder',
    group: 's2v',
    category: 'audio_encoders',
    filename: WAN22_MODEL_FILENAMES.s2vAudioEncoder,
    relativePath: `audio_encoders/${WAN22_MODEL_FILENAMES.s2vAudioEncoder}`,
    url: `${HF_WAN22_BASE}/audio_encoders/${WAN22_MODEL_FILENAMES.s2vAudioEncoder}`,
    approximateBytes: 630_997_322,
    description: 'Wav2Vec2 Large English FP16 audio encoder for Wan 2.2 S2V',
  },
] as const;

/* -------------------------------------------------------------------------- */
/* Runtime Paths & Environment Pinning                                        */
/* -------------------------------------------------------------------------- */

export interface RuntimePathResolveOptions {
  env?: NodeJS.ProcessEnv;
  platform?: NodeJS.Platform;
  /** When false, skip persistent StudioUserConfig lookup (useful in isolated tests). */
  useUserConfig?: boolean;
  /** Explicit config.json path override for user config lookup. */
  configPath?: string;
}

export interface VideoGenRuntimePaths {
  runtimeDir: string;
  comfyDir: string;
  venvDir: string;
  venvPython: string;
  cacheDir: string;
  uvCacheDir: string;
  uvPythonDir: string;
  pipCacheDir: string;
  hfHomeDir: string;
  tmpDir: string;
  modelsDir: string;
}

/**
 * Resolve all canonical paths for the local ComfyUI + Wan 2.2 runtime.
 *
 * Precedence for `runtimeDir`:
 * 1. Explicit `runtimeDir` argument
 * 2. `VIDEOGEN_RUNTIME_DIR` environment variable
 * 3. Existing local `path.resolve(repoRoot, '.runtime')`
 * 4. Persistent `StudioUserConfig.runtimeDir` (shared across workspaces)
 * 5. Fallback `path.resolve(repoRoot, '.runtime')`
 */
export function resolveVideoGenRuntimePaths(
  repoRoot: string = process.cwd(),
  runtimeDir?: string,
  options?: RuntimePathResolveOptions,
): VideoGenRuntimePaths {
  const env = options?.env ?? process.env;
  const platform = options?.platform ?? process.platform;
  const resolvedRoot = path.resolve(repoRoot);

  const explicit = runtimeDir?.trim();
  const fromEnv = env.VIDEOGEN_RUNTIME_DIR?.trim();
  const localDefault = path.resolve(resolvedRoot, '.runtime');

  let fromConfig: string | undefined;
  const allowUserConfig =
    options?.useUserConfig !== false &&
    (options?.configPath !== undefined ||
      options?.env === undefined ||
      Boolean(options.env.FRAMEGEN_CONFIG_PATH?.trim()));
  if (!explicit && !fromEnv && !existsSync(localDefault) && allowUserConfig) {
    fromConfig = readStudioUserConfig({
      configPath: options?.configPath,
      env,
      platform,
    }).runtimeDir;
  }

  const resolvedRuntimeDir = explicit
    ? path.resolve(resolvedRoot, explicit)
    : fromEnv
      ? path.resolve(resolvedRoot, fromEnv)
      : fromConfig
        ? path.resolve(fromConfig)
        : localDefault;

  const comfyDir = path.join(resolvedRuntimeDir, 'ComfyUI');
  const venvDir = path.join(resolvedRuntimeDir, 'venv');
  const venvPython =
    platform === 'win32'
      ? path.join(venvDir, 'Scripts', 'python.exe')
      : path.join(venvDir, 'bin', 'python');
  const cacheDir = path.join(resolvedRuntimeDir, 'cache');

  return {
    runtimeDir: resolvedRuntimeDir,
    comfyDir,
    venvDir,
    venvPython,
    cacheDir,
    uvCacheDir: path.join(cacheDir, 'uv'),
    uvPythonDir: path.join(cacheDir, 'python'),
    pipCacheDir: path.join(cacheDir, 'pip'),
    hfHomeDir: path.join(cacheDir, 'hf'),
    tmpDir: path.join(cacheDir, 'tmp'),
    modelsDir: path.join(comfyDir, 'models'),
  };
}

/**
 * Build a subprocess environment that pins every Python/uv/pip/HuggingFace/temp cache
 * strictly inside `<runtimeDir>/cache` (preventing writes to `C:` system drive) and
 * disables ROCm's persistent GPU resource cache (`GPU_RESOURCE_CACHE_SIZE='0'`) to avoid
 * second-run slowdowns on RDNA 4 / RX 9070 XT.
 */
export function buildRuntimeEnv(
  runtimeDir: string,
  baseEnv: NodeJS.ProcessEnv = process.env,
  hardware?: Pick<HardwareProfile, 'vendor' | 'extraEnv'>,
): NodeJS.ProcessEnv {
  const resolvedRuntime = path.resolve(runtimeDir);
  const cacheDir = path.join(resolvedRuntime, 'cache');
  const tmpDir = path.join(cacheDir, 'tmp');

  const extraEnv = hardware?.extraEnv ?? {};
  const extraUpperKeys = new Set(Object.keys(extraEnv).map((key) => key.toUpperCase()));
  const includeRocmCacheDisable = hardware === undefined || hardware.vendor === 'amd';

  const env: NodeJS.ProcessEnv = { ...baseEnv };
  // Clear case-variant temp/runtime keys in case a plain object was supplied on Windows/tests.
  for (const key of Object.keys(env)) {
    const upper = key.toUpperCase();
    if (
      upper === 'UV_CACHE_DIR' ||
      upper === 'UV_PYTHON_INSTALL_DIR' ||
      upper === 'PIP_CACHE_DIR' ||
      upper === 'HF_HOME' ||
      upper === 'TORCH_HOME' ||
      upper === 'XDG_CACHE_HOME' ||
      upper === 'TEMP' ||
      upper === 'TMP' ||
      (includeRocmCacheDisable && upper === 'GPU_RESOURCE_CACHE_SIZE') ||
      extraUpperKeys.has(upper)
    ) {
      delete env[key];
    }
  }

  env.UV_CACHE_DIR = path.join(cacheDir, 'uv');
  env.UV_PYTHON_INSTALL_DIR = path.join(cacheDir, 'python');
  env.PIP_CACHE_DIR = path.join(cacheDir, 'pip');
  env.HF_HOME = path.join(cacheDir, 'hf');
  env.TORCH_HOME = path.join(cacheDir, 'torch');
  env.XDG_CACHE_HOME = path.join(cacheDir, 'xdg');
  env.TEMP = tmpDir;
  env.TMP = tmpDir;

  if (includeRocmCacheDisable) {
    env.GPU_RESOURCE_CACHE_SIZE = '0';
  }

  for (const [key, value] of Object.entries(extraEnv)) {
    env[key] = value;
  }

  return env;
}

/**
 * Returns true if `targetPath` resolves onto the Windows `C:` system drive.
 */
export function isWindowsSystemDrivePath(
  targetPath: string,
  platform: NodeJS.Platform = process.platform,
): boolean {
  if (platform !== 'win32') {
    return false;
  }
  const normalized = path.win32.resolve(targetPath);
  return /^c:[\\/]/i.test(normalized);
}

/* -------------------------------------------------------------------------- */
/* Installed Wan 2.2 Model Inspection                                         */
/* -------------------------------------------------------------------------- */

export interface InstalledModelFileStatus {
  spec: Wan22ModelSpec;
  fullPath: string;
  installed: boolean;
  sizeBytes: number;
}

export interface ModelGroupInspection {
  installed: InstalledModelFileStatus[];
  missing: InstalledModelFileStatus[];
  complete: boolean;
}

export interface Wan22ModelInspection {
  runtimeDir: string;
  modelsDir: string;
  shared: ModelGroupInspection;
  t2v: ModelGroupInspection;
  i2v: ModelGroupInspection;
  s2v: ModelGroupInspection;
  /** Optional low-VRAM Wan 2.2 TI2V-5B model + Wan 2.2 VAE group inspection. */
  ti2v5b?: ModelGroupInspection;
  /** True when UMT5-XXL text encoder + Wan 2.2 TI2V-5B model + Wan 2.2 VAE are installed. */
  ti2v5bReady?: boolean;
  /** Modes with all required shared + mode weights installed (including LoRAs for T2V/I2V and audio encoder for S2V). */
  readyModes: VideoGenMode[];
  /** Modes with shared + mode diffusion models (and audio encoder for S2V) installed (usable with `useLightningLora: false`). */
  baseReadyModes: VideoGenMode[];
  installedFiles: string[];
  missingFiles: string[];
}

export interface InspectModelsOptions {
  /** Minimum file size in bytes required to treat a model file as installed (default: 1). */
  minSizeBytes?: number;
}

function getFileSizeIfValid(filePath: string): number | null {
  try {
    const stats = statSync(filePath);
    if (!stats.isFile()) {
      return null;
    }
    return stats.size;
  } catch {
    return null;
  }
}

function inspectModelGroup(
  modelsDir: string,
  specs: readonly Wan22ModelSpec[],
  minSizeBytes: number,
): ModelGroupInspection {
  const installed: InstalledModelFileStatus[] = [];
  const missing: InstalledModelFileStatus[] = [];

  for (const spec of specs) {
    const fullPath = path.join(modelsDir, ...spec.relativePath.split('/'));
    const size = getFileSizeIfValid(fullPath);
    const isInstalled = size !== null && size >= minSizeBytes;
    const entry: InstalledModelFileStatus = {
      spec,
      fullPath,
      installed: isInstalled,
      sizeBytes: size ?? 0,
    };
    if (isInstalled) {
      installed.push(entry);
    } else {
      missing.push(entry);
    }
  }

  return {
    installed,
    missing,
    complete: missing.length === 0,
  };
}

/**
 * Inspect `<runtimeDir>/ComfyUI/models` for all 12 verified Wan 2.2 files
 * across `shared`, `t2v`, `i2v`, and `s2v`, and report which generation modes are ready.
 */
export function inspectInstalledWan22Models(
  runtimeDir: string,
  options?: InspectModelsOptions,
): Wan22ModelInspection {
  const minSizeBytes = Math.max(1, options?.minSizeBytes ?? 1);
  const resolvedRuntime = path.resolve(runtimeDir);
  const modelsDir = path.join(resolvedRuntime, 'ComfyUI', 'models');

  const sharedSpecs = WAN22_MODEL_CATALOG.filter((spec) => spec.group === 'shared');
  const t2vSpecs = WAN22_MODEL_CATALOG.filter((spec) => spec.group === 't2v');
  const i2vSpecs = WAN22_MODEL_CATALOG.filter((spec) => spec.group === 'i2v');
  const s2vSpecs = WAN22_MODEL_CATALOG.filter((spec) => spec.group === 's2v');

  const shared = inspectModelGroup(modelsDir, sharedSpecs, minSizeBytes);
  const t2v = inspectModelGroup(modelsDir, t2vSpecs, minSizeBytes);
  const i2v = inspectModelGroup(modelsDir, i2vSpecs, minSizeBytes);
  const s2v = inspectModelGroup(modelsDir, s2vSpecs, minSizeBytes);
  const ti2v5b = inspectModelGroup(modelsDir, WAN22_TI2V_5B_CATALOG, minSizeBytes);
  const textEncoderInstalled = shared.installed.some((entry) => entry.spec.id === 'text_encoder');
  const ti2v5bReady = textEncoderInstalled && ti2v5b.complete;

  const readyModes: VideoGenMode[] = [];
  if (shared.complete && t2v.complete) {
    readyModes.push('t2v');
  }
  if (shared.complete && i2v.complete) {
    readyModes.push('i2v');
  }
  if (shared.complete && s2v.complete) {
    readyModes.push('s2v');
  }

  const hasBaseDiffusion = (group: ModelGroupInspection): boolean => {
    const missingDiffusion = group.missing.filter(
      (entry) => entry.spec.category === 'diffusion_models',
    );
    return missingDiffusion.length === 0;
  };

  const baseReadyModes: VideoGenMode[] = [];
  if (shared.complete && hasBaseDiffusion(t2v)) {
    baseReadyModes.push('t2v');
  }
  if (shared.complete && hasBaseDiffusion(i2v)) {
    baseReadyModes.push('i2v');
  }
  if (shared.complete && s2v.complete) {
    baseReadyModes.push('s2v');
  }

  const allGroups = [shared, t2v, i2v, s2v];
  const installedFiles = allGroups.flatMap((g) => g.installed.map((f) => f.spec.filename));
  const missingFiles = allGroups.flatMap((g) => g.missing.map((f) => f.spec.filename));

  return {
    runtimeDir: resolvedRuntime,
    modelsDir,
    shared,
    t2v,
    i2v,
    s2v,
    ti2v5b,
    ti2v5bReady,
    readyModes,
    baseReadyModes,
    installedFiles,
    missingFiles,
  };
}

/* -------------------------------------------------------------------------- */
/* ROCm PyTorch Hardware Probing                                              */
/* -------------------------------------------------------------------------- */

export interface RocmRuntimeProbeResult {
  available: boolean;
  pythonPath: string;
  torchVersion?: string;
  hipVersion?: string;
  gpuCount: number;
  gpuName?: string;
  vramMb?: number;
  reason?: string;
}

const ROCM_PROBE_PYTHON_SCRIPT = [
  'import json, torch',
  'cuda_avail = bool(torch.cuda.is_available())',
  'mps_backend = getattr(torch.backends, "mps", None)',
  'mps_avail = bool(mps_backend and mps_backend.is_available())',
  'avail = cuda_avail or mps_avail',
  'count = int(torch.cuda.device_count()) if cuda_avail else (1 if mps_avail else 0)',
  'name = torch.cuda.get_device_name(0) if cuda_avail and count > 0 else ("Apple Silicon (MPS)" if mps_avail else None)',
  'vram_mb = int(round(torch.cuda.get_device_properties(0).total_memory / (1024 * 1024))) if cuda_avail and count > 0 else None',
  'print(json.dumps({"available": avail, "gpuAvailable": avail, "mpsAvailable": mps_avail, "torchVersion": getattr(torch, "__version__", None), "hipVersion": getattr(torch.version, "hip", None), "gpuCount": count, "gpuName": name, "deviceName": name, "vramMb": vram_mb}))',
].join('; ');

function readOptionalString(record: Record<string, unknown>, ...keys: string[]): string | undefined {
  for (const key of keys) {
    const val = record[key];
    if (typeof val === 'string' && val.trim().length > 0) {
      return val.trim();
    }
  }
  return undefined;
}

function readOptionalNumber(record: Record<string, unknown>, ...keys: string[]): number | undefined {
  for (const key of keys) {
    const val = record[key];
    if (typeof val === 'number' && Number.isFinite(val)) {
      return val;
    }
  }
  return undefined;
}

/**
 * Parse stdout produced by `probeRocmRuntime`'s Python probe script.
 * Tolerates leading ROCm/PyTorch informational lines before the JSON line.
 */
export function parseRocmProbeOutput(
  stdout: string,
  pythonPath = '',
): RocmRuntimeProbeResult {
  const lines = stdout
    .split(/\r?\n/)
    .map((line) => line.trim())
    .filter((line) => line.length > 0);

  for (let i = lines.length - 1; i >= 0; i--) {
    const line = lines[i];
    if (!line.startsWith('{') || !line.endsWith('}')) {
      continue;
    }
    try {
      const parsed = JSON.parse(line) as unknown;
      if (typeof parsed !== 'object' || parsed === null || Array.isArray(parsed)) {
        continue;
      }
      const record = parsed as Record<string, unknown>;
      const rawAvailable =
        record.available ??
        record.gpuAvailable ??
        record.cuda_available ??
        record.cudaAvailable;
      const mpsAvailable = Boolean(record.mpsAvailable ?? record.mps_available);
      const available = Boolean(rawAvailable) || mpsAvailable;
      const gpuCountRaw =
        readOptionalNumber(record, 'gpuCount', 'gpu_count', 'count') ?? (mpsAvailable ? 1 : 0);
      const gpuCount = Math.max(0, Math.floor(gpuCountRaw));
      const torchVersion = readOptionalString(record, 'torchVersion', 'torch_version');
      const hipVersion = readOptionalString(record, 'hipVersion', 'hip_version');
      const gpuName =
        readOptionalString(record, 'gpuName', 'deviceName', 'gpu_name', 'name') ??
        (mpsAvailable ? 'Apple Silicon (MPS)' : undefined);
      const vramMb = readOptionalNumber(record, 'vramMb', 'vram_mb');

      return {
        available: available && gpuCount > 0,
        pythonPath,
        torchVersion,
        hipVersion,
        gpuCount,
        gpuName,
        vramMb: vramMb !== undefined ? Math.round(vramMb) : undefined,
        reason:
          available && gpuCount > 0
            ? undefined
            : 'torch.cuda.is_available() returned false or no ROCm GPU detected',
      };
    } catch {
      // Continue checking earlier lines.
    }
  }

  // Fallback parser for human-readable probe lines (e.g. `2.13.0+rocm10.0.0 cuda_avail= True count= 1 name= AMD Radeon RX 9070 XT`).
  const combined = lines.join('\n');
  const availMatch = /cuda_avail\s*=\s*(true|false)/i.exec(combined);
  if (availMatch) {
    const avail = availMatch[1].toLowerCase() === 'true';
    const torchMatch = /^([0-9]+\.[0-9]+\.[0-9]+[^\s]*)/m.exec(combined);
    const countMatch = /count\s*=\s*(\d+)/i.exec(combined);
    const nameMatch = /name\s*=\s*([^\r\n]+)/i.exec(combined);
    const gpuCount = countMatch ? Number(countMatch[1]) : avail ? 1 : 0;
    const rawName = nameMatch?.[1]?.trim();
    const gpuName = rawName && rawName.toLowerCase() !== 'none' ? rawName : undefined;
    return {
      available: avail && gpuCount > 0,
      pythonPath,
      torchVersion: torchMatch?.[1],
      gpuCount,
      gpuName,
      reason: avail && gpuCount > 0 ? undefined : 'No ROCm GPU detected in PyTorch output',
    };
  }

  return {
    available: false,
    pythonPath,
    gpuCount: 0,
    reason:
      lines.length > 0
        ? `Unable to parse ROCm PyTorch probe output: ${lines[lines.length - 1]}`
        : 'ROCm PyTorch probe produced empty output',
  };
}

/**
 * Probe the local ROCm PyTorch environment by invoking `<venvPython> -c "import torch; ..."`
 * with caches strictly pinned inside `<runtimeDir>/cache`.
 */
export async function probeRocmRuntime(
  runtimeDir: string,
  execRunner?: ExecRunner,
  options?: { platform?: NodeJS.Platform; signal?: AbortSignal; timeoutMs?: number },
): Promise<RocmRuntimeProbeResult> {
  const resolvedRuntimeDir = path.resolve(runtimeDir);
  const paths = resolveVideoGenRuntimePaths(path.dirname(resolvedRuntimeDir), resolvedRuntimeDir, {
    platform: options?.platform,
  });

  if (!execRunner && !existsSync(paths.venvPython)) {
    return {
      available: false,
      pythonPath: paths.venvPython,
      gpuCount: 0,
      reason: `Runtime Python interpreter not found at "${paths.venvPython}". Run "pnpm studio videogen setup" first.`,
    };
  }

  const runner = execRunner ?? defaultExecRunner;
  const env = buildRuntimeEnv(paths.runtimeDir);

  try {
    const result = await runner(paths.venvPython, ['-c', ROCM_PROBE_PYTHON_SCRIPT], {
      cwd: paths.runtimeDir,
      env,
      signal: options?.signal,
      timeoutMs: options?.timeoutMs ?? 30_000,
    });

    if (result.exitCode !== 0) {
      const detail = result.stderr.trim() || result.stdout.trim() || `exit code ${result.exitCode}`;
      return {
        available: false,
        pythonPath: paths.venvPython,
        gpuCount: 0,
        reason: `ROCm PyTorch probe failed (exit ${result.exitCode}): ${detail}`,
      };
    }

    return parseRocmProbeOutput(result.stdout, paths.venvPython);
  } catch (err) {
    return {
      available: false,
      pythonPath: paths.venvPython,
      gpuCount: 0,
      reason: `ROCm PyTorch probe error: ${err instanceof Error ? err.message : String(err)}`,
    };
  }
}

export interface ProbeVideoGenRuntimeOptions {
  repoRoot?: string;
  runtimeDir?: string;
  gpuVendor?: GpuVendorPreference;
  platform?: NodeJS.Platform;
  arch?: string;
  env?: NodeJS.ProcessEnv;
  execRunner?: ExecRunner;
  signal?: AbortSignal;
  timeoutMs?: number;
}

export interface VideoGenRuntimeProbeResult {
  hardware: HardwareProfile;
  paths: VideoGenRuntimePaths;
  models: Wan22ModelInspection;
  torch: RocmRuntimeProbeResult;
  gpuAvailable: boolean;
  deviceName?: string;
  torchVersion?: string;
  hipVersion?: string;
  gpuCount: number;
  vramMb?: number;
  reason?: string;
}

/**
 * Probe host hardware (CUDA / ROCm / Apple Silicon MPS / CPU), PyTorch GPU availability,
 * and installed Wan 2.2 model weights in one consolidated report.
 */
export async function probeVideoGenRuntime(
  options: ProbeVideoGenRuntimeOptions = {},
): Promise<VideoGenRuntimeProbeResult> {
  const repoRoot = options.repoRoot ?? process.cwd();
  const platform = options.platform ?? process.platform;
  const paths = resolveVideoGenRuntimePaths(repoRoot, options.runtimeDir, {
    env: options.env,
    platform,
  });

  const hardware = await detectHardwareProfile({
    platform,
    arch: options.arch,
    overrideVendor: options.gpuVendor,
    env: options.env,
    execRunner: options.execRunner,
  });

  const torch = await probeRocmRuntime(paths.runtimeDir, options.execRunner, {
    platform,
    signal: options.signal,
    timeoutMs: options.timeoutMs,
  });

  const models = inspectInstalledWan22Models(paths.runtimeDir);

  return {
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
}

/* -------------------------------------------------------------------------- */
/* Resumable Setup & Model Downloader                                         */
/* -------------------------------------------------------------------------- */

export type VideoGenSetupMode = VideoGenMode | 'ti2v-5b' | 'all';

export interface DownloadFileOptions {
  url: string;
  destPath: string;
  env: NodeJS.ProcessEnv;
  signal?: AbortSignal;
  onProgress?: (message: string) => void;
}

export type DownloadRunner = (options: DownloadFileOptions) => Promise<void>;

export interface SetupVideoGenRuntimeOptions {
  repoRoot?: string;
  runtimeDir?: string;
  /** Which Wan 2.2 weight set(s) to download: `'t2v'`, `'i2v'`, or `'all'` (default: `'t2v'`). */
  mode?: VideoGenSetupMode;
  /** Optional GPU vendor override (`'auto' | 'nvidia' | 'amd' | 'apple' | 'cpu'`). */
  gpuVendor?: GpuVendorPreference;
  skipComfyInstall?: boolean;
  skipTorchInstall?: boolean;
  skipModelDownload?: boolean;
  force?: boolean;
  /** When true, throw on Windows if `runtimeDir` resolves to `C:` drive. */
  rejectSystemDrive?: boolean;
  /** When true, persist the resolved `runtimeDir` to Frame-Gen Studio's shared user config. */
  saveConfig?: boolean;
  /** Optional explicit user config path override. */
  configPath?: string;
  env?: NodeJS.ProcessEnv;
  platform?: NodeJS.Platform;
  arch?: string;
  execRunner?: ExecRunner;
  downloadRunner?: DownloadRunner;
  onProgress?: (message: string) => void;
  signal?: AbortSignal;
}

export interface SetupModelDownloadResult {
  spec: Wan22ModelSpec;
  destPath: string;
  skipped: boolean;
}

export interface SetupVideoGenRuntimeResult {
  paths: VideoGenRuntimePaths;
  env: NodeJS.ProcessEnv;
  mode: VideoGenSetupMode;
  hardware?: HardwareProfile;
  comfyCloned: boolean;
  venvCreated: boolean;
  torchInstalled: boolean;
  downloads: SetupModelDownloadResult[];
  models: Wan22ModelInspection;
  rocm: RocmRuntimeProbeResult;
  warnings: string[];
}

/**
 * Return the list of `Wan22ModelSpec` entries required for a given setup mode.
 * Note: `'s2v'` includes `shared`, `s2v` (`s2v_model` + `s2v_audio_encoder`), and
 * `t2v_lora_high_noise` for 4-step LightX2V draft acceleration.
 */
export function getWan22SpecsForMode(mode: VideoGenSetupMode): Wan22ModelSpec[] {
  if (mode === 'ti2v-5b') {
    const textEncoder = WAN22_MODEL_CATALOG.find((spec) => spec.id === 'text_encoder');
    return [...(textEncoder ? [textEncoder] : []), ...WAN22_TI2V_5B_CATALOG];
  }
  return WAN22_MODEL_CATALOG.filter((spec) => {
    if (spec.group === 'shared') return true;
    if (mode === 'all') return true;
    if (mode === 's2v') {
      return spec.group === 's2v' || spec.id === 't2v_lora_high_noise';
    }
    return spec.group === mode;
  });
}

/** Alias for `getWan22SpecsForMode`. */
export const getWan22ModelsForMode = getWan22SpecsForMode;

/**
 * Default resumable file downloader backed by `curl.exe -fL -C -` (or `curl` on POSIX).
 * Downloads to `<destPath>.part` and atomically renames to `<destPath>` upon completion
 * so interrupted downloads resume cleanly and never masquerade as complete weights.
 */
export function createCurlDownloadRunner(
  execRunner: ExecRunner = defaultExecRunner,
  platform: NodeJS.Platform = process.platform,
): DownloadRunner {
  return async ({ url, destPath, env, signal, onProgress }) => {
    await mkdir(path.dirname(destPath), { recursive: true });
    const partPath = `${destPath}.part`;
    const curlBin = platform === 'win32' ? 'curl.exe' : 'curl';

    onProgress?.(`Downloading ${path.basename(destPath)} (resumable)...`);
    const result = await execRunner(
      curlBin,
      ['-fL', '-C', '-', '--retry', '3', '--retry-delay', '2', '-o', partPath, url],
      {
        cwd: path.dirname(destPath),
        env,
        signal,
      },
    );

    if (result.exitCode !== 0) {
      throw new Error(
        `Failed to download "${url}" (exit ${result.exitCode}): ${result.stderr.trim() || result.stdout.trim()}`,
      );
    }

    await rename(partPath, destPath);
  };
}

/**
 * Filter ComfyUI's `requirements.txt` to exclude bare `torch`/`torchvision`/`torchaudio`
 * entries so installing ComfyUI dependencies never overwrites the AMD ROCm 10.0 PyTorch wheel.
 */
async function prepareFilteredComfyRequirements(
  requirementsPath: string,
  tmpDir: string,
): Promise<string> {
  if (!existsSync(requirementsPath)) {
    return requirementsPath;
  }
  const raw = await readFile(requirementsPath, 'utf8');
  const filteredLines = raw.split(/\r?\n/).filter((line) => {
    const trimmed = line.trim();
    if (trimmed.length === 0 || trimmed.startsWith('#')) {
      return true;
    }
    return !/^(torch|torchvision|torchaudio)(\b|[=<>!~\[])/i.test(trimmed);
  });
  const filteredPath = path.join(tmpDir, 'comfy-requirements-no-torch.txt');
  await mkdir(tmpDir, { recursive: true });
  await writeFile(filteredPath, `${filteredLines.join('\n')}\n`, 'utf8');
  return filteredPath;
}

/**
 * Extract a GitHub zip archive (e.g. ComfyUI master.zip) into `destDir` without requiring `git`.
 * Unwraps the single top-level directory inside the zip archive cleanly.
 */
async function extractZipToDir(
  zipPath: string,
  destDir: string,
  tmpDir: string,
  execRunner: ExecRunner,
  platform: NodeJS.Platform,
  env: NodeJS.ProcessEnv,
  signal?: AbortSignal,
): Promise<void> {
  const stagingDir = path.join(tmpDir, `extract-${Date.now()}-${Math.random().toString(36).slice(2, 8)}`);
  await mkdir(stagingDir, { recursive: true });
  try {
    const extractRes =
      platform === 'win32'
        ? await execRunner(
            'powershell',
            [
              '-NoProfile',
              '-NonInteractive',
              '-Command',
              `Expand-Archive -LiteralPath '${zipPath.replace(/'/g, "''")}' -DestinationPath '${stagingDir.replace(/'/g, "''")}' -Force`,
            ],
            { cwd: tmpDir, env, signal },
          )
        : await execRunner('unzip', ['-qo', zipPath, '-d', stagingDir], {
            cwd: tmpDir,
            env,
            signal,
          });

    if (extractRes.exitCode !== 0) {
      throw new Error(
        `Failed to extract archive "${zipPath}" (exit ${extractRes.exitCode}): ${extractRes.stderr.trim() || extractRes.stdout.trim()}`,
      );
    }

    const entries = readdirSync(stagingDir, { withFileTypes: true });
    const singleDir =
      entries.length === 1 && entries[0].isDirectory()
        ? path.join(stagingDir, entries[0].name)
        : stagingDir;

    await mkdir(path.dirname(destDir), { recursive: true });
    await cp(singleDir, destDir, { recursive: true, force: true });
  } finally {
    await rm(stagingDir, { recursive: true, force: true }).catch(() => undefined);
  }
}

/**
 * Resumable cross-platform installer for the local Video Diffusion runtime:
 * 1. Creates `<runtimeDir>` + cache & model directories strictly under `<runtimeDir>`.
 * 2. Installs upstream ComfyUI via `git clone --depth 1` (or zero-`git` GitHub zipball fallback).
 * 3. Creates Python 3.13 venv and installs auto-detected CUDA / ROCm / Apple MPS / CPU PyTorch
 *    + ComfyUI requirements without overwriting the matched PyTorch build.
 * 4. Resumably downloads the requested Wan 2.2 14B FP8 + 4-step LightX2V LoRA files.
 * 5. Probes GPU PyTorch & inspects installed weights.
 */
export async function setupVideoGenRuntime(
  options: SetupVideoGenRuntimeOptions = {},
): Promise<SetupVideoGenRuntimeResult> {
  const repoRoot = options.repoRoot ?? process.cwd();
  const mode: VideoGenSetupMode = options.mode ?? 't2v';
  const platform = options.platform ?? process.platform;
  const execRunner = options.execRunner ?? defaultExecRunner;
  const downloadRunner = options.downloadRunner ?? createCurlDownloadRunner(execRunner, platform);
  const paths = resolveVideoGenRuntimePaths(repoRoot, options.runtimeDir, {
    env: options.env,
    platform,
    configPath: options.configPath,
  });

  const warnings: string[] = [];
  if (isWindowsSystemDrivePath(paths.runtimeDir, platform)) {
    const msg =
      `VideoGen runtime path "${paths.runtimeDir}" targets Windows C: drive. ` +
      'Pin VIDEOGEN_RUNTIME_DIR (or pass --runtime-dir) to a high-capacity non-system drive to protect system disk space.';
    if (options.rejectSystemDrive) {
      throw new Error(msg);
    }
    warnings.push(msg);
  }

  const preliminaryEnv = buildRuntimeEnv(paths.runtimeDir, options.env);
  let hardware = await detectHardwareProfile({
    platform,
    arch: options.arch,
    overrideVendor: options.gpuVendor,
    env: preliminaryEnv,
    execRunner,
  });

  // Preserve backward compatibility for legacy Windows callers that omit gpuVendor and run
  // under a minimal mocked execRunner where WMI/nvidia-smi probing is not stubbed.
  const hasExplicitEnvVendor = Boolean(options.env?.FRAMEGEN_GPU_VENDOR?.trim());
  if (
    options.gpuVendor === undefined &&
    !hasExplicitEnvVendor &&
    platform === 'win32' &&
    hardware.detectedBy === 'fallback'
  ) {
    const amdSpec = selectTorchWheelSpec('amd', 'win32', 'gfx1201');
    hardware = {
      ...hardware,
      vendor: amdSpec.vendor,
      backend: amdSpec.backend,
      rocmArch: 'gfx1201',
      torchIndexUrl: amdSpec.indexUrl,
      torchPackages: amdSpec.packages,
      comfyExtraArgs: amdSpec.comfyExtraArgs,
      extraEnv: { ...amdSpec.extraEnv },
      notes: [...amdSpec.notes],
    };
  }

  const env = buildRuntimeEnv(paths.runtimeDir, options.env, hardware);

  // Prepare runtime & cache directories strictly inside runtimeDir BEFORE git clone
  // (never pre-create ComfyUI/ or ComfyUI/models/ before git clone so fresh clones succeed cleanly).
  const preCloneDirs = [
    paths.runtimeDir,
    paths.cacheDir,
    paths.uvCacheDir,
    paths.uvPythonDir,
    paths.pipCacheDir,
    paths.hfHomeDir,
    path.join(paths.cacheDir, 'torch'),
    path.join(paths.cacheDir, 'xdg'),
    paths.tmpDir,
  ];
  for (const dir of preCloneDirs) {
    await mkdir(dir, { recursive: true });
  }

  // Step 1: Install upstream ComfyUI if absent (never delete comfyDir to protect downloaded models/).
  // Uses `git clone --depth 1` when git is installed, or falls back cleanly to the GitHub zip archive
  // so users without Git installed can still set up ComfyUI automatically.
  let comfyCloned = false;
  if (!options.skipComfyInstall) {
    const comfyMainPy = path.join(paths.comfyDir, 'main.py');
    if (!existsSync(comfyMainPy)) {
      options.onProgress?.(`Cloning upstream ComfyUI into ${paths.comfyDir}...`);
      let gitMissing = false;
      let cloneResult: ExecCommandResult | undefined;
      try {
        cloneResult = await execRunner(
          'git',
          ['clone', '--depth', '1', COMFYUI_REPO_URL, paths.comfyDir],
          {
            cwd: paths.runtimeDir,
            env,
            signal: options.signal,
          },
        );
        if (
          cloneResult.exitCode !== 0 &&
          /enoent|not recognized|command not found|not found/i.test(
            `${cloneResult.stderr}\n${cloneResult.stdout}`,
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
        const zipPath = path.join(paths.tmpDir, 'comfyui-master.zip');
        options.onProgress?.(
          `Native git not found — downloading ComfyUI archive (${COMFYUI_ARCHIVE_URL}) into ${paths.comfyDir}...`,
        );
        await downloadRunner({
          url: COMFYUI_ARCHIVE_URL,
          destPath: zipPath,
          env,
          signal: options.signal,
          onProgress: options.onProgress,
        });
        await extractZipToDir(
          zipPath,
          paths.comfyDir,
          paths.tmpDir,
          execRunner,
          platform,
          env,
          options.signal,
        );
        await rm(zipPath, { force: true }).catch(() => undefined);
        warnings.push('Installed ComfyUI via GitHub zip archive fallback (native git not installed).');
        comfyCloned = true;
      } else if (cloneResult && cloneResult.exitCode !== 0) {
        throw new Error(
          `Failed to clone ComfyUI (exit ${cloneResult.exitCode}): ${cloneResult.stderr.trim() || cloneResult.stdout.trim()}`,
        );
      } else {
        comfyCloned = true;
      }
    } else if (options.force) {
      options.onProgress?.(`Updating existing ComfyUI checkout in ${paths.comfyDir}...`);
      const pullResult = await execRunner('git', ['-C', paths.comfyDir, 'pull', '--ff-only'], {
        cwd: paths.runtimeDir,
        env,
        signal: options.signal,
      });
      if (pullResult.exitCode !== 0) {
        warnings.push(
          `ComfyUI git pull failed (exit ${pullResult.exitCode}): ${pullResult.stderr.trim() || pullResult.stdout.trim()}`,
        );
      }
    } else {
      options.onProgress?.(`ComfyUI already present at ${paths.comfyDir} (skipping clone).`);
    }
  }

  // Prepare ComfyUI model subdirectories AFTER Step 1 so fresh git clone always targets an absent directory.
  const modelDirs = [
    paths.modelsDir,
    path.join(paths.modelsDir, 'text_encoders'),
    path.join(paths.modelsDir, 'vae'),
    path.join(paths.modelsDir, 'diffusion_models'),
    path.join(paths.modelsDir, 'loras'),
    path.join(paths.modelsDir, 'audio_encoders'),
  ];
  for (const dir of modelDirs) {
    await mkdir(dir, { recursive: true });
  }

  // Step 2: Create Python 3.13 venv & install ROCm 10.0 PyTorch + ComfyUI requirements
  let venvCreated = false;
  let torchInstalled = false;
  if (!options.skipTorchInstall) {
    if (!existsSync(paths.venvPython) || options.force) {
      options.onProgress?.(`Creating Python 3.13 virtual environment in ${paths.venvDir}...`);
      const venvResult = await execRunner(
        'uv',
        ['venv', '--seed', '--python', '3.13', paths.venvDir],
        {
          cwd: paths.runtimeDir,
          env,
          signal: options.signal,
        },
      );
      if (venvResult.exitCode !== 0) {
        throw new Error(
          `Failed to create Python 3.13 venv (exit ${venvResult.exitCode}): ${venvResult.stderr.trim() || venvResult.stdout.trim()}`,
        );
      }
      venvCreated = true;
    }

    const existingProbe =
      !options.force && !venvCreated
        ? await probeRocmRuntime(paths.runtimeDir, execRunner, {
            platform,
            signal: options.signal,
          })
        : undefined;

    if (!existingProbe?.available) {
      const indexNote = hardware.torchIndexUrl ? ` from ${hardware.torchIndexUrl}` : ' from PyPI';
      options.onProgress?.(
        `Installing ${hardware.backend.toUpperCase()} PyTorch (${hardware.torchPackages[0]}${indexNote}) into ${paths.venvDir}...`,
      );
      const torchPipArgs = [
        'pip',
        'install',
        '--python',
        paths.venvPython,
        ...(hardware.torchIndexUrl ? ['--index-url', hardware.torchIndexUrl] : []),
        ...hardware.torchPackages,
      ];
      const torchResult = await execRunner('uv', torchPipArgs, {
        cwd: paths.runtimeDir,
        env,
        signal: options.signal,
      });
      if (torchResult.exitCode !== 0) {
        throw new Error(
          `Failed to install ${hardware.backend.toUpperCase()} PyTorch (exit ${torchResult.exitCode}): ${torchResult.stderr.trim() || torchResult.stdout.trim()}`,
        );
      }
      torchInstalled = true;

      const reqPath = path.join(paths.comfyDir, 'requirements.txt');
      const filteredReqPath = await prepareFilteredComfyRequirements(reqPath, paths.tmpDir);
      options.onProgress?.(
        `Installing ComfyUI Python dependencies (preserving ${hardware.backend.toUpperCase()} PyTorch)...`,
      );
      const reqResult = await execRunner(
        'uv',
        ['pip', 'install', '--python', paths.venvPython, '-r', filteredReqPath],
        {
          cwd: paths.runtimeDir,
          env,
          signal: options.signal,
        },
      );
      if (reqResult.exitCode !== 0) {
        throw new Error(
          `Failed to install ComfyUI requirements (exit ${reqResult.exitCode}): ${reqResult.stderr.trim() || reqResult.stdout.trim()}`,
        );
      }
    } else {
      options.onProgress?.(
        `${hardware.backend.toUpperCase()} PyTorch already ready (${existingProbe.torchVersion ?? 'detected'}, ${existingProbe.gpuName ?? 'GPU'}) — skipping reinstall.`,
      );
    }
  }

  // Step 3: Resumable download of requested Wan 2.2 model weights
  const downloads: SetupModelDownloadResult[] = [];
  if (!options.skipModelDownload) {
    const specs = getWan22SpecsForMode(mode);
    for (const spec of specs) {
      const destPath = path.join(paths.modelsDir, ...spec.relativePath.split('/'));
      const existingSize = getFileSizeIfValid(destPath);
      if (!options.force && existingSize !== null && existingSize > 0) {
        options.onProgress?.(`Model already present: ${spec.filename} (skipping).`);
        downloads.push({ spec, destPath, skipped: true });
        continue;
      }

      await downloadRunner({
        url: spec.url,
        destPath,
        env,
        signal: options.signal,
        onProgress: options.onProgress,
      });
      downloads.push({ spec, destPath, skipped: false });
    }
  }

  const rocm = await probeRocmRuntime(paths.runtimeDir, execRunner, {
    platform,
    signal: options.signal,
  });
  const models = inspectInstalledWan22Models(paths.runtimeDir);

  if (options.saveConfig) {
    await writeStudioUserConfig(
      { runtimeDir: paths.runtimeDir },
      { configPath: options.configPath, env: options.env, platform },
    );
  }

  return {
    paths,
    env,
    mode,
    hardware,
    comfyCloned,
    venvCreated,
    torchInstalled,
    downloads,
    models,
    rocm,
    warnings,
  };
}
