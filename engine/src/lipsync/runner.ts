import { existsSync, statSync } from 'node:fs';
import { mkdir, readdir, readFile, writeFile } from 'node:fs/promises';
import path from 'node:path';
import sharp from 'sharp';
import {
  computeShotTimeline,
  isValidVideoGenDimension,
  normalizeWanFrameCount,
  WAN_DEFAULT_FPS,
  WAN_DEFAULT_FRAMES,
  WAN_DEFAULT_HEIGHT,
  WAN_DEFAULT_WIDTH,
} from '../core/schema.js';
import type {
  ExternalAudioTrack,
  ProjectManifest,
  ProjectShot,
} from '../core/types.js';
import { formatFrameFilename, readPngColorType } from '../framegen/rifeNcnn.js';
import { defaultExecRunner, type ExecRunner } from '../framegen/toolManager.js';
import { DEFAULT_COMFYUI_URL } from '../videogen/comfyClient.js';
import type { GpuVendorPreference, HardwareProfile } from '../videogen/hardwareDetect.js';
import {
  buildRuntimeEnv,
  resolveVideoGenRuntimePaths,
  WAN22_MODEL_FILENAMES,
  type RuntimePathResolveOptions,
} from '../videogen/runtimeManager.js';
import {
  DEFAULT_NEGATIVE_PROMPT,
  type ComfyNodeLink,
  type ComfyWorkflowGraph,
} from '../videogen/workflows.js';
import {
  DEFAULT_LIPSYNC_BACKEND,
  getLipSyncBackend,
  listLipSyncBackends,
  registerLipSyncBackend,
  requireLipSyncBackend,
  type LipSyncBackend,
  type LipSyncBackendName,
  type LipSyncBackendProbe,
  type LipSyncProbeOptions,
  type LipSyncRequest,
  type LipSyncResult,
} from './backend.js';

/* -------------------------------------------------------------------------- */
/* Zero-C: Runtime Paths & Environment Pinning                                */
/* -------------------------------------------------------------------------- */

const PNG_COLOR_TYPE_RGB = 2;

export const WAN22_S2V_DEFAULT_UNET = 'wan2.2_s2v_14B_fp8_scaled.safetensors';
export const WAN22_S2V_DEFAULT_AUDIO_ENCODER = 'wav2vec2_large_english_fp16.safetensors';

export interface LipSyncPaths {
  runtimeDir: string;
  lipsyncRoot: string;
  latentSyncDir: string;
  museTalkDir: string;
  wan22S2vDir: string;
  comfyDir: string;
  modelsDir: string;
  cacheDir: string;
  venvPython: string;
}

/**
 * Resolve all local lip-sync workspace paths strictly inside `<runtimeDir>/lipsync/`
 * (reusing `resolveVideoGenRuntimePaths` so zero files or caches ever hit `C:`).
 *
 * Precedence for `runtimeDir`:
 * 1. Explicit `runtimeDir` argument
 * 2. `VIDEOGEN_RUNTIME_DIR` environment variable
 * 3. `path.resolve(repoRoot, '.runtime')`
 */
export function resolveLipSyncPaths(
  repoRoot: string,
  runtimeDir?: string,
  options?: RuntimePathResolveOptions,
): LipSyncPaths {
  const vgPaths = resolveVideoGenRuntimePaths(repoRoot, runtimeDir, options);
  const lipsyncRoot = path.join(vgPaths.runtimeDir, 'lipsync');

  return {
    runtimeDir: vgPaths.runtimeDir,
    lipsyncRoot,
    latentSyncDir: path.join(lipsyncRoot, 'LatentSync'),
    museTalkDir: path.join(lipsyncRoot, 'MuseTalk'),
    wan22S2vDir: path.join(lipsyncRoot, 'wan22-s2v'),
    comfyDir: vgPaths.comfyDir,
    modelsDir: vgPaths.modelsDir,
    cacheDir: path.join(lipsyncRoot, 'cache'),
    venvPython: vgPaths.venvPython,
  };
}

/**
 * Build a subprocess environment pinned strictly inside `<runtimeDir>/cache` and
 * `<runtimeDir>/lipsync/cache` with ROCm resource cache safety enabled.
 */
export function buildLipSyncRuntimeEnv(
  runtimeDir: string,
  baseEnv: NodeJS.ProcessEnv = process.env,
  hardware?: Pick<HardwareProfile, 'vendor' | 'extraEnv'>,
): NodeJS.ProcessEnv {
  const env = buildRuntimeEnv(runtimeDir, baseEnv, hardware);
  env.LIPSYNC_CACHE_DIR = path.join(path.resolve(runtimeDir), 'lipsync', 'cache');
  return env;
}

/* -------------------------------------------------------------------------- */
/* Shot-to-Voiceover Track Matching                                           */
/* -------------------------------------------------------------------------- */

export interface MatchedShotVoiceover {
  track: ExternalAudioTrack;
  audioPath: string;
  offsetInShotSec: number;
  durationSec: number;
}

/**
 * Match a project shot to its corresponding external `voiceover` audio track.
 *
 * Matching order:
 * 1. Explicit `track.shotId === shotId` on an external `voiceover` track.
 * 2. Timeline overlap fallback against `computeShotTimeline(manifest)` (strictly positive overlap,
 *    selecting the track with the largest overlap inside `[shot.startSec, shot.endSec)`).
 *
 * Returns `null` cleanly for non-dialogue shots or unknown shot IDs.
 */
export function matchShotVoiceoverTrack(
  manifest: ProjectManifest,
  shotId: string,
  projectDir: string,
): MatchedShotVoiceover | null {
  const timeline = computeShotTimeline(manifest);
  const shotEntry = timeline.find((entry) => entry.shot.id === shotId);
  if (!shotEntry) {
    return null;
  }

  const voiceoverTracks = (manifest.audioTracks ?? []).filter(
    (track): track is ExternalAudioTrack =>
      track.type === 'external' && track.role === 'voiceover' && track.src.trim().length > 0,
  );

  if (voiceoverTracks.length === 0) {
    return null;
  }

  const computeMatch = (track: ExternalAudioTrack): MatchedShotVoiceover => {
    const offsetInShotSec = Number(Math.max(0, track.startSec - shotEntry.startSec).toFixed(6));
    let durationSec: number;

    if (
      track.durationSec !== undefined &&
      Number.isFinite(track.durationSec) &&
      track.durationSec > 0
    ) {
      const overlapStart = Math.max(shotEntry.startSec, track.startSec);
      const overlapEnd = Math.min(shotEntry.endSec, track.startSec + track.durationSec);
      const overlapped = overlapEnd - overlapStart;
      durationSec = Number((overlapped > 0 ? overlapped : track.durationSec).toFixed(6));
    } else {
      durationSec = Number(Math.max(0, shotEntry.durationSec - offsetInShotSec).toFixed(6));
    }

    return {
      track,
      audioPath: path.resolve(projectDir, track.src),
      offsetInShotSec,
      durationSec,
    };
  };

  // 1. Explicit shotId link takes highest precedence.
  const explicitMatch = voiceoverTracks.find((track) => track.shotId === shotId);
  if (explicitMatch) {
    return computeMatch(explicitMatch);
  }

  // 2. Fallback to timeline window overlap (ignoring boundary touches <= 1e-6 s).
  let bestTrack: ExternalAudioTrack | undefined;
  let bestOverlap = 0;

  for (const track of voiceoverTracks) {
    // Do not steal a track that is explicitly bound to a different shot.
    if (track.shotId && track.shotId !== shotId) {
      continue;
    }

    const trackStart = track.startSec;
    if (
      track.durationSec !== undefined &&
      Number.isFinite(track.durationSec) &&
      track.durationSec > 0
    ) {
      const trackEnd = trackStart + track.durationSec;
      const overlap = Math.min(shotEntry.endSec, trackEnd) - Math.max(shotEntry.startSec, trackStart);
      if (overlap > 1e-6 && overlap > bestOverlap) {
        bestOverlap = overlap;
        bestTrack = track;
      }
    } else if (trackStart >= shotEntry.startSec - 1e-6 && trackStart < shotEntry.endSec - 1e-6) {
      const overlap = shotEntry.endSec - Math.max(shotEntry.startSec, trackStart);
      if (overlap > bestOverlap) {
        bestOverlap = overlap;
        bestTrack = track;
      }
    }
  }

  return bestTrack ? computeMatch(bestTrack) : null;
}

/* -------------------------------------------------------------------------- */
/* Pure Command-Argument & ComfyUI Workflow Builders                          */
/* -------------------------------------------------------------------------- */

export interface LatentSyncCommandOptions {
  repoDir: string;
  inputFramesDir: string;
  audioPath: string;
  outputFramesDir: string;
  fps: number;
  inferenceSteps?: number;
  guidanceScale?: number;
  configPath?: string;
  checkpointPath?: string;
  seed?: number;
  audioOffsetSec?: number;
  audioDurationSec?: number;
}

/**
 * Pure CLI argument builder for LatentSync 1.6 (`scripts/inference.py` via `.runtime/venv` Python).
 */
export function buildLatentSyncCommandArgs(opts: LatentSyncCommandOptions): string[] {
  if (!opts.repoDir?.trim()) {
    throw new Error('LatentSync command requires a non-empty repoDir');
  }
  if (!opts.inputFramesDir?.trim()) {
    throw new Error('LatentSync command requires a non-empty inputFramesDir');
  }
  if (!opts.audioPath?.trim()) {
    throw new Error('LatentSync command requires a non-empty audioPath');
  }
  if (!opts.outputFramesDir?.trim()) {
    throw new Error('LatentSync command requires a non-empty outputFramesDir');
  }
  if (!Number.isFinite(opts.fps) || opts.fps <= 0) {
    throw new RangeError(`LatentSync fps must be a positive finite number, received ${String(opts.fps)}`);
  }

  const inferenceSteps = opts.inferenceSteps ?? 20;
  if (!Number.isInteger(inferenceSteps) || inferenceSteps < 1) {
    throw new RangeError(
      `LatentSync inferenceSteps must be a positive integer, received ${String(inferenceSteps)}`,
    );
  }

  const guidanceScale = opts.guidanceScale ?? 1.5;
  if (!Number.isFinite(guidanceScale) || guidanceScale < 0) {
    throw new RangeError(
      `LatentSync guidanceScale must be a non-negative finite number, received ${String(guidanceScale)}`,
    );
  }

  const scriptPath = path.join(opts.repoDir, 'scripts', 'inference.py');
  const configPath = opts.configPath ?? path.join(opts.repoDir, 'configs', 'unet', 'stage2_512.yaml');
  const checkpointPath =
    opts.checkpointPath ?? path.join(opts.repoDir, 'checkpoints', 'latentsync_unet.pt');

  const args: string[] = [
    scriptPath,
    '--unet_config_path',
    configPath,
    '--inference_ckpt_path',
    checkpointPath,
    '--video_path',
    opts.inputFramesDir,
    '--audio_path',
    opts.audioPath,
    '--video_out_path',
    opts.outputFramesDir,
    '--inference_steps',
    String(inferenceSteps),
    '--guidance_scale',
    String(guidanceScale),
    '--fps',
    String(opts.fps),
  ];

  if (opts.seed !== undefined && Number.isFinite(opts.seed)) {
    args.push('--seed', String(Math.floor(Math.abs(opts.seed))));
  }
  if (opts.audioOffsetSec !== undefined && Number.isFinite(opts.audioOffsetSec) && opts.audioOffsetSec > 0) {
    args.push('--audio_offset', String(opts.audioOffsetSec));
  }
  if (opts.audioDurationSec !== undefined && Number.isFinite(opts.audioDurationSec) && opts.audioDurationSec > 0) {
    args.push('--audio_duration', String(opts.audioDurationSec));
  }

  return args;
}

export interface MuseTalkCommandOptions {
  repoDir: string;
  inputFramesDir: string;
  audioPath: string;
  outputFramesDir: string;
  fps: number;
  padPx?: number;
  version?: 'v1' | 'v15';
  unetModelPath?: string;
  unetConfigPath?: string;
  batchSize?: number;
  audioOffsetSec?: number;
  audioDurationSec?: number;
}

/**
 * Pure CLI argument builder for MuseTalk v1.5 (`scripts/inference.py` with face-region padding).
 */
export function buildMuseTalkCommandArgs(opts: MuseTalkCommandOptions): string[] {
  if (!opts.repoDir?.trim()) {
    throw new Error('MuseTalk command requires a non-empty repoDir');
  }
  if (!opts.inputFramesDir?.trim()) {
    throw new Error('MuseTalk command requires a non-empty inputFramesDir');
  }
  if (!opts.audioPath?.trim()) {
    throw new Error('MuseTalk command requires a non-empty audioPath');
  }
  if (!opts.outputFramesDir?.trim()) {
    throw new Error('MuseTalk command requires a non-empty outputFramesDir');
  }
  if (!Number.isFinite(opts.fps) || opts.fps <= 0) {
    throw new RangeError(`MuseTalk fps must be a positive finite number, received ${String(opts.fps)}`);
  }

  const padPx = opts.padPx ?? 8;
  if (!Number.isInteger(padPx)) {
    throw new RangeError(`MuseTalk padPx must be an integer, received ${String(padPx)}`);
  }

  const batchSize = opts.batchSize ?? 8;
  if (!Number.isInteger(batchSize) || batchSize < 1) {
    throw new RangeError(`MuseTalk batchSize must be a positive integer, received ${String(batchSize)}`);
  }

  const version = opts.version ?? 'v15';
  const modelSubdir = version === 'v15' ? 'musetalkV15' : 'musetalk';
  const scriptPath = path.join(opts.repoDir, 'scripts', 'inference.py');
  const unetModelPath =
    opts.unetModelPath ?? path.join(opts.repoDir, 'models', modelSubdir, 'unet.pth');
  const unetConfigPath =
    opts.unetConfigPath ?? path.join(opts.repoDir, 'models', modelSubdir, 'musetalk.json');

  const args: string[] = [
    scriptPath,
    '--version',
    version,
    '--unet_model_path',
    unetModelPath,
    '--unet_config',
    unetConfigPath,
    '--video_path',
    opts.inputFramesDir,
    '--audio_path',
    opts.audioPath,
    '--result_dir',
    opts.outputFramesDir,
    '--fps',
    String(opts.fps),
    '--bbox_shift',
    String(padPx),
    '--batch_size',
    String(batchSize),
  ];

  if (opts.audioOffsetSec !== undefined && Number.isFinite(opts.audioOffsetSec) && opts.audioOffsetSec > 0) {
    args.push('--audio_offset', String(opts.audioOffsetSec));
  }
  if (opts.audioDurationSec !== undefined && Number.isFinite(opts.audioDurationSec) && opts.audioDurationSec > 0) {
    args.push('--audio_duration', String(opts.audioDurationSec));
  }

  return args;
}

export interface Wan22S2VModelOverrides {
  s2vUnet?: string;
  audioEncoder?: string;
  textEncoder?: string;
  vae?: string;
  lora?: string;
}

export interface BuildWan22S2VWorkflowOptions {
  heroImageName: string;
  audioName: string;
  prompt: string;
  negativePrompt?: string;
  width?: number;
  height?: number;
  frames?: number;
  fps?: number;
  steps?: number;
  cfg?: number;
  shift?: number;
  seed?: number;
  /**
   * Insert a 4-step LightX2V `LoraLoaderModelOnly` node between `UNETLoader` and
   * `ModelSamplingSD3` (defaults: `steps=4, cfg=1.0, shift=5.0`).
   * When omitted or `false`, builds the un-distilled S2V graph (`steps=20, cfg=3.5, shift=8.0`).
   */
  useLightningLora?: boolean;
  /**
   * Optional LightX2V LoRA filename inside ComfyUI `models/loras/`
   * (default: `wan2.2_t2v_lightx2v_4steps_lora_v1.1_high_noise.safetensors`).
   */
  loraName?: string;
  /**
   * @deprecated Stock ComfyUI 0.46.0 `WanSoundImageToVideo` does not accept `audio_scale`.
   * Retained for backwards compatibility and intentionally omitted from ComfyUI node inputs.
   */
  audioScale?: number;
  tiledVae?: boolean;
  filenamePrefix?: string;
  models?: Wan22S2VModelOverrides;
}

export interface BuiltWan22S2VWorkflow {
  workflow: ComfyWorkflowGraph;
  width: number;
  height: number;
  frames: number;
  fps: number;
  steps: number;
  cfg: number;
  shift: number;
  seed: number;
  useLightningLora: boolean;
  loraName?: string;
  /** @deprecated Ignored by stock ComfyUI 0.46.0 `WanSoundImageToVideo`; omitted from node inputs. */
  audioScale: number;
  tiledVae: boolean;
  saveNodeId: string;
  filenamePrefix: string;
}

/**
 * Pure ComfyUI API workflow JSON builder for audio-driven Wan 2.2 S2V (stock ComfyUI 0.46.0 nodes:
 * `UNETLoader`, optional `LoraLoaderModelOnly`, `ModelSamplingSD3`, `AudioEncoderLoader`,
 * `LoadAudio`, `AudioEncoderEncode`, `WanSoundImageToVideo`, `KSampler`, `VAEDecodeTiled`, `SaveImage`).
 */
export function buildWan22S2VWorkflow(opts: BuildWan22S2VWorkflowOptions): BuiltWan22S2VWorkflow {
  const heroImageName = opts.heroImageName?.trim() ?? '';
  if (heroImageName.length === 0) {
    throw new Error('Wan 2.2 S2V workflow requires a non-empty heroImageName');
  }
  const audioName = opts.audioName?.trim() ?? '';
  if (audioName.length === 0) {
    throw new Error('Wan 2.2 S2V workflow requires a non-empty audioName');
  }
  const prompt = opts.prompt?.trim() ?? '';
  if (prompt.length === 0) {
    throw new Error('Wan 2.2 S2V workflow requires a non-empty prompt');
  }

  const width = opts.width ?? WAN_DEFAULT_WIDTH;
  const height = opts.height ?? WAN_DEFAULT_HEIGHT;
  if (!isValidVideoGenDimension(width)) {
    throw new RangeError(
      `Wan 2.2 S2V width must be an integer divisible by 16 in [256, 2048], received ${String(width)}`,
    );
  }
  if (!isValidVideoGenDimension(height)) {
    throw new RangeError(
      `Wan 2.2 S2V height must be an integer divisible by 16 in [256, 2048], received ${String(height)}`,
    );
  }

  const rawFrames = opts.frames ?? WAN_DEFAULT_FRAMES;
  if (!Number.isFinite(rawFrames) || rawFrames <= 0) {
    throw new RangeError(
      `Wan 2.2 S2V frames must be a positive finite number, received ${String(rawFrames)}`,
    );
  }
  const frames = normalizeWanFrameCount(rawFrames);

  const fps = opts.fps ?? WAN_DEFAULT_FPS;
  if (!Number.isFinite(fps) || fps <= 0) {
    throw new RangeError(`Wan 2.2 S2V fps must be a positive finite number, received ${String(fps)}`);
  }

  const useLightningLora = opts.useLightningLora === true;

  const steps = opts.steps ?? (useLightningLora ? 4 : 20);
  if (!Number.isInteger(steps) || steps < 1) {
    throw new RangeError(`Wan 2.2 S2V steps must be a positive integer, received ${String(steps)}`);
  }

  const cfg = opts.cfg ?? (useLightningLora ? 1.0 : 3.5);
  if (!Number.isFinite(cfg) || cfg < 0) {
    throw new RangeError(`Wan 2.2 S2V cfg must be a non-negative finite number, received ${String(cfg)}`);
  }

  const shift = opts.shift ?? (useLightningLora ? 5.0 : 8.0);
  if (!Number.isFinite(shift) || shift < 0) {
    throw new RangeError(`Wan 2.2 S2V shift must be a non-negative finite number, received ${String(shift)}`);
  }

  const audioScale = opts.audioScale ?? 1.0;
  if (!Number.isFinite(audioScale) || audioScale < 0) {
    throw new RangeError(
      `Wan 2.2 S2V audioScale must be a non-negative finite number, received ${String(audioScale)}`,
    );
  }

  if (opts.loraName !== undefined && opts.loraName.trim().length === 0) {
    throw new Error('Wan 2.2 S2V loraName must be a non-empty string when provided');
  }
  const resolvedLoraName =
    opts.loraName?.trim() ??
    opts.models?.lora?.trim() ??
    WAN22_MODEL_FILENAMES.t2vLoraHighNoise;

  const rawSeed = opts.seed ?? 42;
  if (!Number.isFinite(rawSeed)) {
    throw new RangeError(`Wan 2.2 S2V seed must be a finite number, received ${String(rawSeed)}`);
  }
  const seed = Math.floor(Math.abs(rawSeed));

  const tiledVae = opts.tiledVae !== false;
  const negativePrompt = opts.negativePrompt ?? DEFAULT_NEGATIVE_PROMPT;
  const filenamePrefix = opts.filenamePrefix?.trim() || 'framegen_wan22_s2v';

  const modelNames = {
    s2vUnet: opts.models?.s2vUnet ?? WAN22_S2V_DEFAULT_UNET,
    audioEncoder: opts.models?.audioEncoder ?? WAN22_S2V_DEFAULT_AUDIO_ENCODER,
    textEncoder: opts.models?.textEncoder ?? WAN22_MODEL_FILENAMES.textEncoder,
    vae: opts.models?.vae ?? WAN22_MODEL_FILENAMES.vae,
    lora: resolvedLoraName,
  };

  let modelInput: ComfyNodeLink = ['5', 0];

  const workflow: ComfyWorkflowGraph = {
    '1': {
      class_type: 'CLIPLoader',
      inputs: {
        clip_name: modelNames.textEncoder,
        type: 'wan',
        device: 'default',
      },
      _meta: { title: 'Load Wan UMT5-XXL Text Encoder' },
    },
    '2': {
      class_type: 'CLIPTextEncode',
      inputs: {
        text: prompt,
        clip: ['1', 0] satisfies ComfyNodeLink,
      },
      _meta: { title: 'CLIP Text Encode (Positive)' },
    },
    '3': {
      class_type: 'CLIPTextEncode',
      inputs: {
        text: negativePrompt,
        clip: ['1', 0] satisfies ComfyNodeLink,
      },
      _meta: { title: 'CLIP Text Encode (Negative)' },
    },
    '4': {
      class_type: 'VAELoader',
      inputs: {
        vae_name: modelNames.vae,
      },
      _meta: { title: 'Load Wan 2.1 Video VAE' },
    },
    '5': {
      class_type: 'UNETLoader',
      inputs: {
        unet_name: modelNames.s2vUnet,
        weight_dtype: 'default',
      },
      _meta: { title: 'Load Wan 2.2 S2V 14B FP8 Diffusion Model' },
    },
    '6': {
      class_type: 'AudioEncoderLoader',
      inputs: {
        audio_encoder_name: modelNames.audioEncoder,
      },
      _meta: { title: 'Load Wav2Vec2 Audio Encoder' },
    },
    '7': {
      class_type: 'LoadImage',
      inputs: {
        image: heroImageName,
      },
      _meta: { title: 'Load Hero Reference Image (S2V)' },
    },
    '8': {
      class_type: 'LoadAudio',
      inputs: {
        audio: audioName,
      },
      _meta: { title: 'Load Dialogue WAV Audio' },
    },
    '9': {
      class_type: 'AudioEncoderEncode',
      inputs: {
        audio_encoder: ['6', 0] satisfies ComfyNodeLink,
        audio: ['8', 0] satisfies ComfyNodeLink,
      },
      _meta: { title: 'Encode Speech Features for Lip-Sync' },
    },
  };

  if (useLightningLora) {
    workflow['15'] = {
      class_type: 'LoraLoaderModelOnly',
      inputs: {
        model: ['5', 0] satisfies ComfyNodeLink,
        lora_name: modelNames.lora,
        strength_model: 1.0,
      },
      _meta: { title: 'LightX2V 4-Step LoRA (Wan 2.2 S2V)' },
    };
    modelInput = ['15', 0];
  }

  workflow['10'] = {
    class_type: 'ModelSamplingSD3',
    inputs: {
      model: modelInput,
      shift,
    },
    _meta: { title: 'ModelSamplingSD3 (Wan 2.2 S2V)' },
  };

  workflow['11'] = {
    class_type: 'WanSoundImageToVideo',
    inputs: {
      positive: ['2', 0] satisfies ComfyNodeLink,
      negative: ['3', 0] satisfies ComfyNodeLink,
      vae: ['4', 0] satisfies ComfyNodeLink,
      width,
      height,
      length: frames,
      batch_size: 1,
      ref_image: ['7', 0] satisfies ComfyNodeLink,
      audio_encoder_output: ['9', 0] satisfies ComfyNodeLink,
    },
    _meta: { title: 'WanSoundImageToVideo Audio-Driven Conditioning' },
  };

  workflow['12'] = {
    class_type: 'KSampler',
    inputs: {
      model: ['10', 0] satisfies ComfyNodeLink,
      seed,
      steps,
      cfg,
      sampler_name: 'euler',
      scheduler: 'simple',
      positive: ['11', 0] satisfies ComfyNodeLink,
      negative: ['11', 1] satisfies ComfyNodeLink,
      latent_image: ['11', 2] satisfies ComfyNodeLink,
      denoise: 1.0,
    },
    _meta: { title: 'KSampler (Wan 2.2 S2V)' },
  };

  if (tiledVae) {
    workflow['13'] = {
      class_type: 'VAEDecodeTiled',
      inputs: {
        samples: ['12', 0] satisfies ComfyNodeLink,
        vae: ['4', 0] satisfies ComfyNodeLink,
        tile_size: 256,
        overlap: 64,
        temporal_size: 128,
        temporal_overlap: 8,
      },
      _meta: { title: 'VAEDecodeTiled (16 GB VRAM Safe)' },
    };
  } else {
    workflow['13'] = {
      class_type: 'VAEDecode',
      inputs: {
        samples: ['12', 0] satisfies ComfyNodeLink,
        vae: ['4', 0] satisfies ComfyNodeLink,
      },
      _meta: { title: 'VAEDecode' },
    };
  }

  const saveNodeId = '14';
  workflow[saveNodeId] = {
    class_type: 'SaveImage',
    inputs: {
      images: ['13', 0] satisfies ComfyNodeLink,
      filename_prefix: filenamePrefix,
    },
    _meta: { title: 'Save Lossless PNG Frames' },
  };

  return {
    workflow,
    width,
    height,
    frames,
    fps,
    steps,
    cfg,
    shift,
    seed,
    useLightningLora,
    ...(useLightningLora ? { loraName: modelNames.lora } : {}),
    audioScale,
    tiledVae,
    saveNodeId,
    filenamePrefix,
  };
}

/* -------------------------------------------------------------------------- */
/* Lossless 24-Bit RGB PNG (`colorType === 2`) Normalization                  */
/* -------------------------------------------------------------------------- */

export interface NormalizeRgb24Result {
  outputFramesDir: string;
  frameFiles: string[];
  frameCount: number;
  normalizedCount: number;
  alreadyRgb24Count: number;
  allRgb24: boolean;
  width: number;
  height: number;
}

function compareFrameFilenames(a: string, b: string): number {
  const numA = /^(\d+)\.png$/i.exec(a);
  const numB = /^(\d+)\.png$/i.exec(b);
  if (numA && numB) {
    const diff = Number(numA[1]) - Number(numB[1]);
    if (diff !== 0) {
      return diff;
    }
  }
  return a.localeCompare(b);
}

async function listSortedPngFiles(dirPath: string): Promise<string[]> {
  if (!existsSync(dirPath)) {
    return [];
  }
  const entries = await readdir(dirPath, { withFileTypes: true });
  return entries
    .filter((entry) => entry.isFile() && entry.name.toLowerCase().endsWith('.png'))
    .map((entry) => entry.name)
    .sort(compareFrameFilenames);
}

/**
 * Inspect every PNG frame inside `outputFramesDir` (`0001.png .. NNNN.png`) and re-encode any
 * non-24-bit RGB PNG (e.g., RGBA `colorType === 6`, grayscale `0`, palette `3`, gray+alpha `4`)
 * into lossless 24-bit sRGB (`colorType === 2`) via `sharp`.
 *
 * This guarantees downstream Windows `rife-ncnn-vulkan` and `realesrgan-ncnn-vulkan` never hit
 * the 32-bit RGBA tiled-checkerboard stride bug.
 */
export async function normalizeOutputFramesToRgb24(
  outputFramesDir: string,
): Promise<NormalizeRgb24Result> {
  const resolvedDir = path.resolve(outputFramesDir);
  const frameFiles = await listSortedPngFiles(resolvedDir);

  if (frameFiles.length === 0) {
    return {
      outputFramesDir: resolvedDir,
      frameFiles: [],
      frameCount: 0,
      normalizedCount: 0,
      alreadyRgb24Count: 0,
      allRgb24: true,
      width: 0,
      height: 0,
    };
  }

  let normalizedCount = 0;
  let alreadyRgb24Count = 0;
  let allRgb24 = true;
  let width = 0;
  let height = 0;

  for (let i = 0; i < frameFiles.length; i++) {
    const filePath = path.join(resolvedDir, frameFiles[i]);
    const colorType = await readPngColorType(filePath);

    if (colorType === PNG_COLOR_TYPE_RGB) {
      alreadyRgb24Count += 1;
    } else {
      const srcBytes = await readFile(filePath);
      const rgbBytes = await sharp(srcBytes)
        .removeAlpha()
        .toColourspace('srgb')
        .png({ compressionLevel: 6, palette: false })
        .toBuffer();
      await writeFile(filePath, rgbBytes);
      normalizedCount += 1;

      const verifiedType = await readPngColorType(filePath);
      if (verifiedType !== PNG_COLOR_TYPE_RGB) {
        allRgb24 = false;
      }
    }

    if (i === 0) {
      const meta = await sharp(filePath).metadata();
      width = meta.width ?? 0;
      height = meta.height ?? 0;
    }
  }

  return {
    outputFramesDir: resolvedDir,
    frameFiles,
    frameCount: frameFiles.length,
    normalizedCount,
    alreadyRgb24Count,
    allRgb24,
    width,
    height,
  };
}

/* -------------------------------------------------------------------------- */
/* Internal Helpers                                                           */
/* -------------------------------------------------------------------------- */

function isNonEmptyFile(filePath: string): boolean {
  try {
    const stats = statSync(filePath);
    return stats.isFile() && stats.size > 0;
  } catch {
    return false;
  }
}

function validateBasicRequest(request: LipSyncRequest): void {
  if (!request.shotId?.trim()) {
    throw new Error('LipSyncRequest requires a non-empty shotId');
  }
  if (!request.inputFramesDir?.trim()) {
    throw new Error('LipSyncRequest requires a non-empty inputFramesDir');
  }
  if (!request.audioPath?.trim()) {
    throw new Error('LipSyncRequest requires a non-empty audioPath');
  }
  if (!request.outputFramesDir?.trim()) {
    throw new Error('LipSyncRequest requires a non-empty outputFramesDir');
  }
  if (!Number.isFinite(request.fps) || request.fps <= 0) {
    throw new RangeError(`LipSyncRequest fps must be a positive finite number, received ${String(request.fps)}`);
  }
  if (!existsSync(request.inputFramesDir)) {
    throw new Error(`LipSync inputFramesDir does not exist: "${request.inputFramesDir}"`);
  }
  if (!existsSync(request.audioPath)) {
    throw new Error(`LipSync audioPath does not exist: "${request.audioPath}"`);
  }
}

export interface LipSyncShotMetadata {
  version: 1;
  shotId: string;
  backend: string;
  inputFramesDir: string;
  outputFramesDir: string;
  audioPath: string;
  fps: number;
  inputFrameCount: number;
  frameCount: number;
  frameCountParity: boolean;
  width: number;
  height: number;
  durationMs: number;
  allRgb24: boolean;
  normalizedRgb24Count: number;
  frameFiles: string[];
  generatedAt: string;
}

async function writeLipSyncMetadata(params: {
  request: LipSyncRequest;
  backendId: string;
  inputFrameCount: number;
  normalized: NormalizeRgb24Result;
  durationMs: number;
}): Promise<LipSyncResult> {
  const { request, backendId, inputFrameCount, normalized, durationMs } = params;
  const outputFramesDir = path.resolve(request.outputFramesDir);
  const metadataPath = path.join(outputFramesDir, 'lipsync.json');

  const metadata: LipSyncShotMetadata = {
    version: 1,
    shotId: request.shotId,
    backend: backendId,
    inputFramesDir: path.resolve(request.inputFramesDir),
    outputFramesDir,
    audioPath: path.resolve(request.audioPath),
    fps: request.fps,
    inputFrameCount,
    frameCount: normalized.frameCount,
    frameCountParity: inputFrameCount > 0 ? normalized.frameCount === inputFrameCount : true,
    width: normalized.width,
    height: normalized.height,
    durationMs,
    allRgb24: normalized.allRgb24,
    normalizedRgb24Count: normalized.normalizedCount,
    frameFiles: normalized.frameFiles,
    generatedAt: new Date().toISOString(),
  };

  await writeFile(metadataPath, `${JSON.stringify(metadata, null, 2)}\n`, 'utf8');

  return {
    shotId: request.shotId,
    backend: backendId,
    inputFramesDir: path.resolve(request.inputFramesDir),
    outputFramesDir,
    audioPath: path.resolve(request.audioPath),
    frameCount: normalized.frameCount,
    width: normalized.width,
    height: normalized.height,
    durationMs,
    allRgb24: normalized.allRgb24,
    metadataPath,
  };
}

/* -------------------------------------------------------------------------- */
/* Concrete Lip-Sync Backends                                                 */
/* -------------------------------------------------------------------------- */

export class LatentSyncBackend implements LipSyncBackend {
  readonly id = 'latentsync' as const;
  readonly displayName = 'LatentSync 1.6 (Local Audio-Driven Lip-Sync)';

  async probe(options: LipSyncProbeOptions = {}): Promise<LipSyncBackendProbe> {
    const repoRoot = options.repoRoot ?? process.cwd();
    const paths = resolveLipSyncPaths(repoRoot, options.runtimeDir, {
      env: options.env,
      platform: options.platform,
    });

    const scriptPath = path.join(paths.latentSyncDir, 'scripts', 'inference.py');
    const ckptPath = path.join(paths.latentSyncDir, 'checkpoints', 'latentsync_unet.pt');
    const installed = existsSync(scriptPath);
    const weightsReady = isNonEmptyFile(ckptPath);
    const pythonReady = existsSync(paths.venvPython);

    const notes: string[] = [];
    if (!pythonReady) {
      notes.push(
        `Runtime Python venv not found at "${paths.venvPython}". Run "pnpm studio videogen setup" first (all files stay inside "${paths.runtimeDir}", zero C: writes).`,
      );
    }
    if (!installed) {
      notes.push(
        `LatentSync 1.6 repo not found at "${paths.latentSyncDir}". Clone ByteDance LatentSync into "${paths.latentSyncDir}" so "${scriptPath}" exists.`,
      );
    }
    if (!weightsReady) {
      notes.push(
        `LatentSync UNet checkpoint missing at "${ckptPath}". Download LatentSync 1.6 weights into "${path.join(paths.latentSyncDir, 'checkpoints')}" (zero C: writes).`,
      );
    }
    if (installed && weightsReady && pythonReady) {
      notes.push('LatentSync 1.6 repo, checkpoint weights, and local runtime Python are ready.');
    }

    return {
      backend: this.id,
      installed,
      repoDir: paths.latentSyncDir,
      weightsReady,
      pythonPath: paths.venvPython,
      notes,
    };
  }

  async run(request: LipSyncRequest): Promise<LipSyncResult> {
    validateBasicRequest(request);

    const repoRoot = request.repoRoot ?? process.cwd();
    const paths = resolveLipSyncPaths(repoRoot, request.runtimeDir, {
      env: request.env,
      platform: request.platform,
    });
    const probe = await this.probe({
      repoRoot,
      runtimeDir: request.runtimeDir,
      env: request.env,
      platform: request.platform,
      gpuVendor: request.gpuVendor,
    });

    if (!probe.installed || !probe.weightsReady || !existsSync(probe.pythonPath)) {
      throw new Error(
        `LatentSync backend is not ready for shot "${request.shotId}": ${probe.notes.join(' ')}`,
      );
    }

    const inputFrames = await listSortedPngFiles(path.resolve(request.inputFramesDir));
    const outputFramesDir = path.resolve(request.outputFramesDir);
    await mkdir(outputFramesDir, { recursive: true });
    await mkdir(paths.cacheDir, { recursive: true });

    const args = buildLatentSyncCommandArgs({
      repoDir: paths.latentSyncDir,
      inputFramesDir: path.resolve(request.inputFramesDir),
      audioPath: path.resolve(request.audioPath),
      outputFramesDir,
      fps: request.fps,
      inferenceSteps: request.inferenceSteps,
      guidanceScale: request.guidanceScale,
      seed: request.seed,
      audioOffsetSec: request.audioOffsetSec,
      audioDurationSec: request.audioDurationSec,
    });

    const runner = request.execRunner ?? defaultExecRunner;
    const env = buildLipSyncRuntimeEnv(paths.runtimeDir, request.env);
    const startMs = performance.now();

    const execResult = await runner(paths.venvPython, args, {
      cwd: paths.latentSyncDir,
      env,
      signal: request.signal,
    });

    if (execResult.exitCode !== 0) {
      const detail = (execResult.stderr || execResult.stdout).trim();
      throw new Error(
        `LatentSync failed for shot "${request.shotId}" with exit code ${execResult.exitCode}${detail ? `: ${detail}` : ''}`,
      );
    }

    const normalized = await normalizeOutputFramesToRgb24(outputFramesDir);
    if (normalized.frameCount === 0) {
      throw new Error(
        `LatentSync exited 0 for shot "${request.shotId}" but produced no PNG frames in "${outputFramesDir}"`,
      );
    }

    const durationMs = Number(Math.max(1, performance.now() - startMs).toFixed(2));
    return writeLipSyncMetadata({
      request,
      backendId: this.id,
      inputFrameCount: inputFrames.length,
      normalized,
      durationMs,
    });
  }
}

export class MuseTalkBackend implements LipSyncBackend {
  readonly id = 'musetalk' as const;
  readonly displayName = 'MuseTalk v1.5 (Local Face-Region Lip-Sync)';

  async probe(options: LipSyncProbeOptions = {}): Promise<LipSyncBackendProbe> {
    const repoRoot = options.repoRoot ?? process.cwd();
    const paths = resolveLipSyncPaths(repoRoot, options.runtimeDir, {
      env: options.env,
      platform: options.platform,
    });

    const scriptPath = path.join(paths.museTalkDir, 'scripts', 'inference.py');
    const unetPath = path.join(paths.museTalkDir, 'models', 'musetalkV15', 'unet.pth');
    const configPath = path.join(paths.museTalkDir, 'models', 'musetalkV15', 'musetalk.json');
    const installed = existsSync(scriptPath);
    const weightsReady = isNonEmptyFile(unetPath) && isNonEmptyFile(configPath);
    const pythonReady = existsSync(paths.venvPython);

    const notes: string[] = [];
    if (!pythonReady) {
      notes.push(
        `Runtime Python venv not found at "${paths.venvPython}". Run "pnpm studio videogen setup" first (all files stay inside "${paths.runtimeDir}", zero C: writes).`,
      );
    }
    if (!installed) {
      notes.push(
        `MuseTalk v1.5 repo not found at "${paths.museTalkDir}". Clone TMElyralab/MuseTalk into "${paths.museTalkDir}" so "${scriptPath}" exists.`,
      );
    }
    if (!weightsReady) {
      notes.push(
        `MuseTalk v1.5 weights missing ("${unetPath}" and "${configPath}"). Download MuseTalk v1.5 checkpoints into "${path.join(paths.museTalkDir, 'models', 'musetalkV15')}" (zero C: writes).`,
      );
    }
    if (installed && weightsReady && pythonReady) {
      notes.push('MuseTalk v1.5 repo, weights, and local runtime Python are ready.');
    }

    return {
      backend: this.id,
      installed,
      repoDir: paths.museTalkDir,
      weightsReady,
      pythonPath: paths.venvPython,
      notes,
    };
  }

  async run(request: LipSyncRequest): Promise<LipSyncResult> {
    validateBasicRequest(request);

    const repoRoot = request.repoRoot ?? process.cwd();
    const paths = resolveLipSyncPaths(repoRoot, request.runtimeDir, {
      env: request.env,
      platform: request.platform,
    });
    const probe = await this.probe({
      repoRoot,
      runtimeDir: request.runtimeDir,
      env: request.env,
      platform: request.platform,
      gpuVendor: request.gpuVendor,
    });

    if (!probe.installed || !probe.weightsReady || !existsSync(probe.pythonPath)) {
      throw new Error(
        `MuseTalk backend is not ready for shot "${request.shotId}": ${probe.notes.join(' ')}`,
      );
    }

    const inputFrames = await listSortedPngFiles(path.resolve(request.inputFramesDir));
    const outputFramesDir = path.resolve(request.outputFramesDir);
    await mkdir(outputFramesDir, { recursive: true });
    await mkdir(paths.cacheDir, { recursive: true });

    const args = buildMuseTalkCommandArgs({
      repoDir: paths.museTalkDir,
      inputFramesDir: path.resolve(request.inputFramesDir),
      audioPath: path.resolve(request.audioPath),
      outputFramesDir,
      fps: request.fps,
      padPx: request.padPx,
      audioOffsetSec: request.audioOffsetSec,
      audioDurationSec: request.audioDurationSec,
    });

    const runner = request.execRunner ?? defaultExecRunner;
    const env = buildLipSyncRuntimeEnv(paths.runtimeDir, request.env);
    const startMs = performance.now();

    const execResult = await runner(paths.venvPython, args, {
      cwd: paths.museTalkDir,
      env,
      signal: request.signal,
    });

    if (execResult.exitCode !== 0) {
      const detail = (execResult.stderr || execResult.stdout).trim();
      throw new Error(
        `MuseTalk failed for shot "${request.shotId}" with exit code ${execResult.exitCode}${detail ? `: ${detail}` : ''}`,
      );
    }

    const normalized = await normalizeOutputFramesToRgb24(outputFramesDir);
    if (normalized.frameCount === 0) {
      throw new Error(
        `MuseTalk exited 0 for shot "${request.shotId}" but produced no PNG frames in "${outputFramesDir}"`,
      );
    }

    const durationMs = Number(Math.max(1, performance.now() - startMs).toFixed(2));
    return writeLipSyncMetadata({
      request,
      backendId: this.id,
      inputFrameCount: inputFrames.length,
      normalized,
      durationMs,
    });
  }
}

export class Wan22S2VBackend implements LipSyncBackend {
  readonly id = 'wan22-s2v' as const;
  readonly displayName = 'Wan 2.2 S2V / FantasyTalking (ComfyUI Audio-Driven)';

  async probe(options: LipSyncProbeOptions = {}): Promise<LipSyncBackendProbe> {
    const repoRoot = options.repoRoot ?? process.cwd();
    const paths = resolveLipSyncPaths(repoRoot, options.runtimeDir, {
      env: options.env,
      platform: options.platform,
    });

    const comfyMain = path.join(paths.comfyDir, 'main.py');
    const s2vUnetPath = path.join(paths.modelsDir, 'diffusion_models', WAN22_S2V_DEFAULT_UNET);
    const audioEncoderPath = path.join(
      paths.modelsDir,
      'audio_encoders',
      WAN22_S2V_DEFAULT_AUDIO_ENCODER,
    );
    const vaePath = path.join(paths.modelsDir, 'vae', WAN22_MODEL_FILENAMES.vae);

    const installed = existsSync(comfyMain);
    const weightsReady =
      isNonEmptyFile(s2vUnetPath) && isNonEmptyFile(audioEncoderPath) && isNonEmptyFile(vaePath);
    const pythonReady = existsSync(paths.venvPython);

    const notes: string[] = [];
    if (!pythonReady) {
      notes.push(
        `Runtime Python venv not found at "${paths.venvPython}". Run "pnpm studio videogen setup" first.`,
      );
    }
    if (!installed) {
      notes.push(
        `ComfyUI installation not found at "${paths.comfyDir}". Run "pnpm studio videogen setup" to install ComfyUI inside "${paths.runtimeDir}".`,
      );
    }
    if (!weightsReady) {
      notes.push(
        `Wan 2.2 S2V weights missing. Place "${WAN22_S2V_DEFAULT_UNET}" in "${path.join(paths.modelsDir, 'diffusion_models')}", "${WAN22_S2V_DEFAULT_AUDIO_ENCODER}" in "${path.join(paths.modelsDir, 'audio_encoders')}", and "${WAN22_MODEL_FILENAMES.vae}" in "${path.join(paths.modelsDir, 'vae')}".`,
      );
    }
    if (installed && weightsReady && pythonReady) {
      notes.push('ComfyUI and Wan 2.2 S2V diffusion + audio encoder weights are ready.');
    }

    return {
      backend: this.id,
      installed,
      repoDir: paths.comfyDir,
      weightsReady,
      pythonPath: paths.venvPython,
      notes,
    };
  }

  async run(request: LipSyncRequest): Promise<LipSyncResult> {
    validateBasicRequest(request);

    const repoRoot = request.repoRoot ?? process.cwd();
    const paths = resolveLipSyncPaths(repoRoot, request.runtimeDir, {
      env: request.env,
      platform: request.platform,
    });
    const probe = await this.probe({
      repoRoot,
      runtimeDir: request.runtimeDir,
      env: request.env,
      platform: request.platform,
      gpuVendor: request.gpuVendor,
    });

    if (!probe.installed || !probe.weightsReady || !existsSync(probe.pythonPath)) {
      throw new Error(
        `Wan 2.2 S2V backend is not ready for shot "${request.shotId}": ${probe.notes.join(' ')}`,
      );
    }

    const inputFrames = await listSortedPngFiles(path.resolve(request.inputFramesDir));
    const heroImagePath =
      request.heroImagePath ??
      (inputFrames.length > 0 ? path.join(path.resolve(request.inputFramesDir), inputFrames[0]) : '');

    if (!heroImagePath || !existsSync(heroImagePath)) {
      throw new Error(
        `Wan 2.2 S2V requires a starting hero image (heroImagePath or at least one PNG in "${request.inputFramesDir}")`,
      );
    }

    const outputFramesDir = path.resolve(request.outputFramesDir);
    await mkdir(outputFramesDir, { recursive: true });
    await mkdir(paths.cacheDir, { recursive: true });

    const built = buildWan22S2VWorkflow({
      heroImageName: path.basename(heroImagePath),
      audioName: path.basename(request.audioPath),
      prompt:
        request.prompt?.trim() ||
        'Natural cinematic close-up speaking with synchronized lip movement, subtle head motion, realistic facial expression.',
      negativePrompt: request.negativePrompt,
      width: request.width,
      height: request.height,
      frames: request.frames ?? (inputFrames.length >= 5 ? inputFrames.length : WAN_DEFAULT_FRAMES),
      fps: request.fps,
      steps: request.inferenceSteps,
      cfg: request.guidanceScale,
      seed: request.seed,
      tiledVae: true,
      filenamePrefix: `lipsync_${request.shotId}`,
    });

    const workflowPath = path.join(outputFramesDir, 'wan22-s2v-workflow.json');
    await writeFile(workflowPath, `${JSON.stringify(built.workflow, null, 2)}\n`, 'utf8');

    const startMs = performance.now();

    if (request.execRunner) {
      const env = buildLipSyncRuntimeEnv(paths.runtimeDir, request.env);
      const execResult = await request.execRunner(
        paths.venvPython,
        [
          path.join(paths.comfyDir, 'main.py'),
          '--workflow',
          workflowPath,
          '--output-dir',
          outputFramesDir,
        ],
        {
          cwd: paths.comfyDir,
          env,
          signal: request.signal,
        },
      );
      if (execResult.exitCode !== 0) {
        const detail = (execResult.stderr || execResult.stdout).trim();
        throw new Error(
          `Wan 2.2 S2V failed for shot "${request.shotId}" with exit code ${execResult.exitCode}${detail ? `: ${detail}` : ''}`,
        );
      }
    } else {
      const fetchFn = request.fetchFn ?? fetch;
      const baseUrl = (request.comfyUrl ?? DEFAULT_COMFYUI_URL).replace(/\/+$/, '');
      const promptResp = await fetchFn(`${baseUrl}/prompt`, {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({ prompt: built.workflow }),
        signal: request.signal,
      });

      if (!promptResp.ok) {
        throw new Error(
          `ComfyUI Wan 2.2 S2V submission failed (${promptResp.status}) at "${baseUrl}/prompt". Ensure ComfyUI is running locally.`,
        );
      }

      const submitted = (await promptResp.json()) as { prompt_id?: string };
      const promptId = submitted.prompt_id;
      if (!promptId) {
        throw new Error('ComfyUI /prompt response did not include a prompt_id');
      }

      const historyResp = await fetchFn(`${baseUrl}/history/${encodeURIComponent(promptId)}`, {
        signal: request.signal,
      });
      if (!historyResp.ok) {
        throw new Error(`Failed to fetch ComfyUI history (${historyResp.status}) for prompt "${promptId}"`);
      }

      const historyJson = (await historyResp.json()) as Record<
        string,
        { outputs?: Record<string, { images?: Array<{ filename: string; subfolder: string; type: string }> }> }
      >;
      const images = historyJson[promptId]?.outputs?.[built.saveNodeId]?.images ?? [];
      for (let i = 0; i < images.length; i++) {
        const img = images[i];
        const params = new URLSearchParams({
          filename: img.filename,
          subfolder: img.subfolder ?? '',
          type: img.type ?? 'output',
        });
        const imgResp = await fetchFn(`${baseUrl}/view?${params.toString()}`, {
          signal: request.signal,
        });
        if (!imgResp.ok) {
          throw new Error(`Failed to download ComfyUI S2V output frame "${img.filename}"`);
        }
        const bytes = Buffer.from(await imgResp.arrayBuffer());
        await writeFile(path.join(outputFramesDir, formatFrameFilename(i, 4)), bytes);
      }
    }

    const normalized = await normalizeOutputFramesToRgb24(outputFramesDir);
    if (normalized.frameCount === 0) {
      throw new Error(
        `Wan 2.2 S2V finished for shot "${request.shotId}" but produced no PNG frames in "${outputFramesDir}"`,
      );
    }

    const durationMs = Number(Math.max(1, performance.now() - startMs).toFixed(2));
    return writeLipSyncMetadata({
      request,
      backendId: this.id,
      inputFrameCount: inputFrames.length,
      normalized,
      durationMs,
    });
  }
}

/* -------------------------------------------------------------------------- */
/* Default Built-In Registration                                              */
/* -------------------------------------------------------------------------- */

export function registerBuiltinLipSyncBackends(): void {
  if (!getLipSyncBackend('latentsync')) {
    registerLipSyncBackend(new LatentSyncBackend());
  }
  if (!getLipSyncBackend('musetalk')) {
    registerLipSyncBackend(new MuseTalkBackend());
  }
  if (!getLipSyncBackend('wan22-s2v')) {
    registerLipSyncBackend(new Wan22S2VBackend());
  }
}

// Auto-register the 3 built-in lip-sync backends on module load.
registerBuiltinLipSyncBackends();

/* -------------------------------------------------------------------------- */
/* Probing & Project-Level Orchestration                                      */
/* -------------------------------------------------------------------------- */

/**
 * Probe all registered lip-sync backends (`latentsync`, `musetalk`, `wan22-s2v`, plus any custom
 * registered backends) for local installation and weight readiness.
 */
export async function probeLipSyncBackends(
  options: LipSyncProbeOptions = {},
): Promise<LipSyncBackendProbe[]> {
  const backends = listLipSyncBackends();
  const results: LipSyncBackendProbe[] = [];
  for (const backend of backends) {
    results.push(await backend.probe(options));
  }
  return results;
}

export interface RunProjectLipSyncOptions {
  projectDir: string;
  manifest?: ProjectManifest;
  shotIds?: readonly string[];
  backend?: LipSyncBackendName;
  inferenceSteps?: number;
  guidanceScale?: number;
  padPx?: number;
  /**
   * When `true`, also run post-pass lip-sync on shots whose `videoGen.mode === 's2v'`.
   * Defaults to `false` so Stage 2 Final never double-lip-syncs audio-driven Wan 2.2 S2V shots.
   */
  forceS2VShots?: boolean;
  repoRoot?: string;
  runtimeDir?: string;
  gpuVendor?: GpuVendorPreference;
  execRunner?: ExecRunner;
  env?: NodeJS.ProcessEnv;
  platform?: NodeJS.Platform;
  signal?: AbortSignal;
  comfyUrl?: string;
  fetchFn?: typeof fetch;
  /** Optional custom resolver for a shot's input PNG frames directory. */
  resolveInputFramesDir?: (shot: ProjectShot, projectDir: string) => string | null;
}

export interface SkippedLipSyncShot {
  shotId: string;
  reason: string;
}

export interface RunProjectLipSyncResult {
  projectDir: string;
  backend: string;
  processed: LipSyncResult[];
  skipped: SkippedLipSyncShot[];
}

async function resolveDefaultShotInputFramesDir(
  shot: ProjectShot,
  projectDir: string,
): Promise<string | null> {
  const candidates: string[] = [path.join(projectDir, '.videogen', shot.id)];

  if (shot.type === 'frame_sequence') {
    candidates.push(path.resolve(projectDir, shot.framesDir));
  }

  candidates.push(path.join(projectDir, '.framegen', shot.id, 'keyframes'));

  for (const candidate of candidates) {
    const pngs = await listSortedPngFiles(candidate);
    if (pngs.length > 0) {
      return candidate;
    }
  }

  return null;
}

/**
 * Run local audio-driven lip-sync sequentially across all dialogue shots in a project whose
 * timeline or `shotId` matches an external `voiceover` audio track.
 *
 * - Writes lip-synced 24-bit RGB PNG frames and `.lipsync/<shotId>/lipsync.json` metadata.
 * - Skips non-dialogue, non-frame-sequence, and audio-driven Wan 2.2 S2V (`videoGen.mode === 's2v'`)
 *   shots cleanly with explicit reasons in `skipped` (unless `forceS2VShots: true`).
 * - Throws actionable setup guidance if the chosen backend repo or weights are not installed.
 */
export async function runProjectLipSync(
  options: RunProjectLipSyncOptions,
): Promise<RunProjectLipSyncResult> {
  const projectDir = path.resolve(options.projectDir);
  const manifest: ProjectManifest =
    options.manifest ??
    (JSON.parse(await readFile(path.join(projectDir, 'project.json'), 'utf8')) as ProjectManifest);

  const backendId = options.backend ?? DEFAULT_LIPSYNC_BACKEND;
  const backend = requireLipSyncBackend(backendId);

  const requestedShotSet =
    options.shotIds && options.shotIds.length > 0 ? new Set(options.shotIds) : null;

  const processed: LipSyncResult[] = [];
  const skipped: SkippedLipSyncShot[] = [];

  for (const shot of manifest.shots) {
    if (requestedShotSet && !requestedShotSet.has(shot.id)) {
      continue;
    }

    if (shot.type !== 'frame_sequence' && shot.type !== 'contact_sheet') {
      skipped.push({
        shotId: shot.id,
        reason: `Shot type "${shot.type}" is not a frame-sequence or contact-sheet shot`,
      });
      continue;
    }

    if (
      !options.forceS2VShots &&
      shot.type === 'frame_sequence' &&
      (shot.videoGen?.mode as string | undefined) === 's2v'
    ) {
      skipped.push({
        shotId: shot.id,
        reason: 'Shot already generated with audio-driven Wan 2.2 S2V',
      });
      continue;
    }

    const matchedVoiceover = matchShotVoiceoverTrack(manifest, shot.id, projectDir);
    if (!matchedVoiceover) {
      skipped.push({
        shotId: shot.id,
        reason: 'No matching voiceover audio track for shot (non-dialogue shot)',
      });
      continue;
    }

    if (!existsSync(matchedVoiceover.audioPath)) {
      throw new Error(
        `Matched voiceover audio file for shot "${shot.id}" not found at "${matchedVoiceover.audioPath}". Run "pnpm studio voiceover" first.`,
      );
    }

    const inputFramesDir =
      options.resolveInputFramesDir?.(shot, projectDir) ??
      (await resolveDefaultShotInputFramesDir(shot, projectDir));

    if (!inputFramesDir) {
      throw new Error(
        `No input PNG frames found for dialogue shot "${shot.id}" in "${projectDir}". Run "pnpm studio videogen generate" or "pnpm studio slice" first.`,
      );
    }

    const outputFramesDir = path.join(projectDir, '.lipsync', shot.id);
    const fps =
      shot.type === 'frame_sequence' || shot.type === 'contact_sheet'
        ? shot.sourceFps
        : manifest.fps;

    const result = await backend.run({
      shotId: shot.id,
      inputFramesDir,
      audioPath: matchedVoiceover.audioPath,
      outputFramesDir,
      fps,
      audioOffsetSec: matchedVoiceover.offsetInShotSec,
      audioDurationSec: matchedVoiceover.durationSec,
      backend: backend.id,
      inferenceSteps: options.inferenceSteps,
      guidanceScale: options.guidanceScale,
      padPx: options.padPx,
      repoRoot: options.repoRoot,
      runtimeDir: options.runtimeDir,
      gpuVendor: options.gpuVendor,
      execRunner: options.execRunner,
      env: options.env,
      platform: options.platform,
      signal: options.signal,
      comfyUrl: options.comfyUrl,
      fetchFn: options.fetchFn,
    });

    processed.push(result);
  }

  return {
    projectDir,
    backend: backend.id,
    processed,
    skipped,
  };
}
