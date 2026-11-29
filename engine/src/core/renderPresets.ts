import {
  computeShotTimeline,
  EXPORT_RESOLUTION_DIMENSIONS,
  isValidVideoGenDimension,
  normalizeWanFrameCount,
  WAN_DEFAULT_FPS,
} from './schema.js';
import type {
  ExportResolution,
  ExternalAudioTrack,
  FrameSequenceShot,
  LipSyncBackendId,
  ProjectManifest,
  RenderQualityStage,
  UpscaleScale,
  UpscaleStage,
  VfxConfig,
} from './types.js';

export const DEFAULT_MAX_S2V_FRAMES = 97;

export interface RenderPresetConfig {
  stage: RenderQualityStage;
  label: string;
  description: string;
  videoGen: {
    width: number;
    height: number;
    maxFrames: number;
    maxS2VFrames: number;
    useLightningLora: boolean;
    steps: number;
    cfg: number;
    shift: number;
    tiledVae: boolean;
  };
  lipSync: {
    enabled: boolean;
    backend: LipSyncBackendId;
  };
  upscale: {
    enabled: boolean;
    scale: UpscaleScale;
    stage: UpscaleStage;
    model: string;
  };
  frameGen: {
    enabled: boolean;
    model: string;
    inbetweens: number;
  };
  vfxOverrides: Pick<VfxConfig, 'filmicToneMap' | 'halation' | 'casSharpen'>;
  export: {
    resolution: ExportResolution;
    fps: number;
  };
}

export interface ApplyRenderPresetOptions {
  /**
   * Override LightX2V 4-step LoRA mode:
   * - `true`: forces 4-step fast LoRA (`steps: 4, cfg: 1.0, shift: 5.0`)
   * - `false`: forces 20-step un-distilled Wan 2.2 (`steps: 20, cfg: 3.5, shift: 8.0`)
   */
  fastLora?: boolean;
  /** Disable lip-sync even when applying the `'final'` preset. */
  skipLipSync?: boolean;
  /** Explicit lip-sync backend override (e.g. `'latentsync'`, `'musetalk'`, `'wan22-s2v'`). */
  lipSyncBackend?: LipSyncBackendId;
  /** Enable or disable RIFE frame generation explicitly (`true` forces M >= 1 even in draft). */
  withRife?: boolean;
  /** Disable Real-ESRGAN upscaling even when applying the `'final'` preset. */
  skipUpscale?: boolean;
  /** Override maximum Wan 2.2 frame cap for non-S2V shots (snapped to valid `4k + 1` via `normalizeWanFrameCount`). */
  maxFrames?: number;
  /** Override maximum Wan 2.2 S2V frame cap (default: `97` for ~6.0s @ 16 FPS). */
  maxS2VFrames?: number;
  /**
   * Automatically promote I2V dialogue shots that have a matched external voiceover track
   * to native Wan 2.2 S2V (`mode: 's2v'`) with `inputAudio` wired from the matched track.
   * Defaults to `false` so existing manifests only use S2V when explicitly configured or opted in.
   */
  autoS2VForDialogue?: boolean;
  /** Override Wan 2.2 generation width (must be divisible by 16 in [256, 2048]). */
  width?: number;
  /** Override Wan 2.2 generation height (must be divisible by 16 in [256, 2048]). */
  height?: number;
  /**
   * Low-VRAM mode for 6-11 GB GPUs / 16 GB RAM: switches T2V/I2V shots to compact
   * Wan 2.2 TI2V-5B (`wan2.2-ti2v-5b`, single-stage 20-step `cfg: 5.0, shift: 8.0`, no 14B LoRA)
   * with mod-32 dimensions (`832x480` draft, `1024x576` final) and disables unsupported `endImage`.
   */
  lowVram?: boolean;
  /** Explicit VideoGen model override (e.g. `'wan2.2-ti2v-5b'` or `'wan2.2-14b-fp8'`). */
  videoGenModel?: string;
  /** Keep existing manifest/shot VFX untouched instead of applying preset VFX overrides. */
  skipVfx?: boolean;
  /** Partial VFX overrides merged on top of the preset's `vfxOverrides`. */
  vfxOverrides?: Partial<Pick<VfxConfig, 'filmicToneMap' | 'halation' | 'casSharpen'>>;
}

function isTi2v5bModelOverride(model?: string): boolean {
  if (typeof model !== 'string') return false;
  const normalized = model.trim().toLowerCase();
  return (
    normalized === 'wan2.2-ti2v-5b' ||
    normalized === 'wan22-ti2v-5b' ||
    normalized === 'ti2v-5b' ||
    normalized === 'ti2v5b' ||
    normalized === '5b' ||
    (normalized.includes('ti2v') && normalized.includes('5b'))
  );
}

function snapMod32Dimension(dim: number): number {
  return Math.max(256, Math.min(2048, Math.round(dim / 32) * 32));
}

/**
 * Compute the real-time Wan 2.2 `4k + 1` frame count needed to cover `durationSec`
 * at `fps` (default: `16`), clamped to `[5, maxFrames]` (default `maxFrames = 97`,
 * covering ~6.0s at 16 FPS while staying within 16 GB VRAM).
 */
export function computeS2VFrameCount(
  durationSec: number,
  fps = WAN_DEFAULT_FPS,
  maxFrames = DEFAULT_MAX_S2V_FRAMES,
): number {
  const safeMax =
    Number.isFinite(maxFrames) && maxFrames >= 5
      ? 4 * Math.floor((Math.floor(maxFrames) - 1) / 4) + 1
      : 5;
  if (!Number.isFinite(durationSec) || durationSec <= 0) {
    return 5;
  }
  const safeFps = Number.isFinite(fps) && fps > 0 ? fps : WAN_DEFAULT_FPS;
  const snapped = normalizeWanFrameCount(Math.ceil(durationSec * safeFps) + 1);
  return Math.max(5, Math.min(safeMax, snapped));
}

export const DRAFT_RENDER_PRESET: RenderPresetConfig = {
  stage: 'draft',
  label: 'Draft (Fast Iteration)',
  description:
    'Fast 832x480 4-step LightX2V LoRA draft (up to 49f for T2V/I2V, real-time up to 97f for S2V) with post-pass lip-sync, Real-ESRGAN, RIFE, and filmic VFX disabled for rapid 720p iteration.',
  videoGen: {
    width: 832,
    height: 480,
    maxFrames: 49,
    maxS2VFrames: DEFAULT_MAX_S2V_FRAMES,
    useLightningLora: true,
    steps: 4,
    cfg: 1.0,
    shift: 5.0,
    tiledVae: true,
  },
  lipSync: {
    enabled: false,
    backend: 'latentsync',
  },
  upscale: {
    enabled: false,
    scale: 2,
    stage: 'post',
    model: 'realesr-animevideov3',
  },
  frameGen: {
    enabled: false,
    model: 'rife-v4.26',
    inbetweens: 0,
  },
  vfxOverrides: {
    filmicToneMap: 0,
    halation: 0,
    casSharpen: 0,
  },
  export: {
    resolution: '720p',
    fps: 30,
  },
};

export const FINAL_RENDER_PRESET: RenderPresetConfig = {
  stage: 'final',
  label: 'Final (Cinema Master)',
  description:
    'High-detail 1024x576 20-step un-distilled Wan 2.2 master (up to 81f for T2V/I2V, real-time up to 97f for S2V) with LatentSync lip-sync on non-S2V shots, RIFE v4.26 M=1 smoothing, 2x Real-ESRGAN supersampling (2048x1152 -> 1080p), and filmic S-curve + practical halation.',
  videoGen: {
    width: 1024,
    height: 576,
    maxFrames: 81,
    maxS2VFrames: DEFAULT_MAX_S2V_FRAMES,
    useLightningLora: false,
    steps: 20,
    cfg: 3.5,
    shift: 8.0,
    tiledVae: true,
  },
  lipSync: {
    enabled: true,
    backend: 'latentsync',
  },
  upscale: {
    enabled: true,
    scale: 2,
    stage: 'post',
    model: 'realesr-animevideov3',
  },
  frameGen: {
    enabled: true,
    model: 'rife-v4.26',
    inbetweens: 1,
  },
  vfxOverrides: {
    filmicToneMap: 0.45,
    halation: 0.22,
    casSharpen: 0.15,
  },
  export: {
    resolution: '1080p',
    fps: 30,
  },
};

export const RENDER_PRESETS: Readonly<Record<RenderQualityStage, RenderPresetConfig>> = {
  draft: DRAFT_RENDER_PRESET,
  final: FINAL_RENDER_PRESET,
};

const VALID_RENDER_STAGES: readonly RenderQualityStage[] = ['draft', 'final'];

function clonePreset(preset: RenderPresetConfig): RenderPresetConfig {
  return {
    stage: preset.stage,
    label: preset.label,
    description: preset.description,
    videoGen: { ...preset.videoGen },
    lipSync: { ...preset.lipSync },
    upscale: { ...preset.upscale },
    frameGen: { ...preset.frameGen },
    vfxOverrides: { ...preset.vfxOverrides },
    export: { ...preset.export },
  };
}

function deepCloneManifest(manifest: ProjectManifest): ProjectManifest {
  if (typeof structuredClone === 'function') {
    return structuredClone(manifest);
  }
  return JSON.parse(JSON.stringify(manifest)) as ProjectManifest;
}

/**
 * Parse and validate a render quality stage string (`'draft' | 'final'`, case-insensitive).
 * Defaults empty/undefined input to `'draft'` and throws a descriptive error on unknown values.
 */
export function parseRenderStage(value?: string): RenderQualityStage {
  if (value === undefined || value.trim().length === 0) {
    return 'draft';
  }
  const normalized = value.trim().toLowerCase();
  if ((VALID_RENDER_STAGES as readonly string[]).includes(normalized)) {
    return normalized as RenderQualityStage;
  }
  throw new Error(
    `Invalid render stage "${value}". Expected one of: ${VALID_RENDER_STAGES.join(', ')}.`,
  );
}

/**
 * Return a fresh copy of the preset configuration for the requested render quality stage.
 */
export function getRenderPreset(stage: RenderQualityStage): RenderPresetConfig {
  const canonical = parseRenderStage(stage);
  return clonePreset(RENDER_PRESETS[canonical]);
}

/**
 * Pure, non-mutating manifest transformer that applies either the `'draft'` or `'final'`
 * two-stage render preset (with optional overrides) to a deep clone of `manifest`.
 *
 * Updates:
 * - Export dimensions (`720p` / `1080p`) and `fps`
 * - Wan 2.2 `videoGen` resolution, `4k + 1` frame cap snapping via `normalizeWanFrameCount`,
 *   LoRA / steps / cfg / shift / tiledVae
 * - `defaultLipSync` & per-shot `lipSync`
 * - `defaultFrameGen` & per-shot `frameGen` (including 2x Real-ESRGAN `upscale`)
 * - `defaultVfx` (and matching shot-level `filmicToneMap` / `halation` / `casSharpen` keys)
 */
function findMatchedVoiceoverTrack(
  manifest: ProjectManifest,
  shot: FrameSequenceShot,
  timelineWindows: Map<string, { startSec: number; endSec: number }>,
): ExternalAudioTrack | undefined {
  const voiceoverTracks = (manifest.audioTracks ?? []).filter(
    (track): track is ExternalAudioTrack =>
      track.type === 'external' && track.role === 'voiceover' && track.src.trim().length > 0,
  );
  if (voiceoverTracks.length === 0) {
    return undefined;
  }

  if (shot.lipSync?.audioTrackId) {
    const byExplicitId = voiceoverTracks.find((t) => t.id === shot.lipSync?.audioTrackId);
    if (byExplicitId) {
      return byExplicitId;
    }
  }

  const byShotId = voiceoverTracks.find((t) => t.shotId === shot.id);
  if (byShotId) {
    return byShotId;
  }

  if (shot.videoGen?.inputAudio) {
    const byInputAudio = voiceoverTracks.find((t) => t.src === shot.videoGen?.inputAudio);
    if (byInputAudio) {
      return byInputAudio;
    }
  }

  const win = timelineWindows.get(shot.id);
  if (win) {
    const byWindow = voiceoverTracks.find(
      (t) => t.startSec >= win.startSec - 0.05 && t.startSec < win.endSec - 0.05,
    );
    if (byWindow) {
      return byWindow;
    }
  }

  return undefined;
}

export function applyRenderPresetToManifest(
  manifest: ProjectManifest,
  stage: RenderQualityStage,
  overrides?: ApplyRenderPresetOptions,
): ProjectManifest {
  const preset = getRenderPreset(stage);
  const cloned = deepCloneManifest(manifest);

  const timelineWindows = new Map<string, { startSec: number; endSec: number }>();
  for (const entry of computeShotTimeline(cloned)) {
    timelineWindows.set(entry.shot.id, {
      startSec: entry.startSec,
      endSec: entry.endSec,
    });
  }

  const useLightningLora =
    overrides?.fastLora !== undefined ? overrides.fastLora : preset.videoGen.useLightningLora;

  // Keep sampler defaults consistent with LoRA vs un-distilled Wan 2.2 when fastLora is overridden.
  const steps =
    overrides?.fastLora !== undefined
      ? useLightningLora
        ? DRAFT_RENDER_PRESET.videoGen.steps
        : FINAL_RENDER_PRESET.videoGen.steps
      : preset.videoGen.steps;
  const cfg =
    overrides?.fastLora !== undefined
      ? useLightningLora
        ? DRAFT_RENDER_PRESET.videoGen.cfg
        : FINAL_RENDER_PRESET.videoGen.cfg
      : preset.videoGen.cfg;
  const shift =
    overrides?.fastLora !== undefined
      ? useLightningLora
        ? DRAFT_RENDER_PRESET.videoGen.shift
        : FINAL_RENDER_PRESET.videoGen.shift
      : preset.videoGen.shift;

  const videoWidth =
    overrides?.width !== undefined && isValidVideoGenDimension(overrides.width)
      ? overrides.width
      : preset.videoGen.width;
  const videoHeight =
    overrides?.height !== undefined && isValidVideoGenDimension(overrides.height)
      ? overrides.height
      : preset.videoGen.height;

  const maxFrames = normalizeWanFrameCount(overrides?.maxFrames ?? preset.videoGen.maxFrames);
  const maxS2VFrames = overrides?.maxS2VFrames ?? preset.videoGen.maxS2VFrames;
  const autoS2VForDialogue = overrides?.autoS2VForDialogue === true;

  const lipSyncEnabled = overrides?.skipLipSync ? false : preset.lipSync.enabled;
  const lipSyncBackend: LipSyncBackendId = overrides?.lipSyncBackend ?? preset.lipSync.backend;

  const frameGenEnabled =
    overrides?.withRife !== undefined ? overrides.withRife : preset.frameGen.enabled;
  const frameGenInbetweens = frameGenEnabled ? Math.max(1, preset.frameGen.inbetweens || 1) : 0;

  const upscaleEnabled = overrides?.skipUpscale ? false : preset.upscale.enabled;

  const effectiveVfxOverrides: Pick<VfxConfig, 'filmicToneMap' | 'halation' | 'casSharpen'> = {
    filmicToneMap: overrides?.vfxOverrides?.filmicToneMap ?? preset.vfxOverrides.filmicToneMap,
    halation: overrides?.vfxOverrides?.halation ?? preset.vfxOverrides.halation,
    casSharpen: overrides?.vfxOverrides?.casSharpen ?? preset.vfxOverrides.casSharpen,
  };

  const exportDims = EXPORT_RESOLUTION_DIMENSIONS[preset.export.resolution];
  cloned.width = exportDims.width;
  cloned.height = exportDims.height;
  cloned.fps = preset.export.fps;

  if (!overrides?.skipVfx) {
    cloned.defaultVfx = {
      ...(cloned.defaultVfx ?? {}),
      ...effectiveVfxOverrides,
    };
  }

  cloned.defaultFrameGen = {
    ...(cloned.defaultFrameGen ?? {}),
    enabled: frameGenEnabled,
    backend: cloned.defaultFrameGen?.backend ?? 'rife-ncnn-vulkan',
    model: preset.frameGen.model,
    inbetweens: frameGenInbetweens,
    upscale: {
      ...(cloned.defaultFrameGen?.upscale ?? {}),
      enabled: upscaleEnabled,
      scale: preset.upscale.scale,
      stage: preset.upscale.stage,
      model: preset.upscale.model,
    },
  };

  cloned.defaultLipSync = {
    ...(cloned.defaultLipSync ?? {}),
    enabled: lipSyncEnabled,
    backend:
      overrides?.lipSyncBackend !== undefined
        ? lipSyncBackend
        : cloned.defaultLipSync?.backend ?? lipSyncBackend,
  };

  for (const shot of cloned.shots) {
    if (!overrides?.skipVfx && shot.vfx) {
      if (shot.vfx.filmicToneMap !== undefined) {
        shot.vfx.filmicToneMap = effectiveVfxOverrides.filmicToneMap;
      }
      if (shot.vfx.halation !== undefined) {
        shot.vfx.halation = effectiveVfxOverrides.halation;
      }
      if (shot.vfx.casSharpen !== undefined) {
        shot.vfx.casSharpen = effectiveVfxOverrides.casSharpen;
      }
    }

    if (shot.type === 'frame_sequence') {
      const matchedVoiceover = shot.videoGen
        ? findMatchedVoiceoverTrack(cloned, shot, timelineWindows)
        : undefined;

      if (shot.videoGen) {
        let effectiveMode = shot.videoGen.mode;
        let effectiveInputAudio = shot.videoGen.inputAudio;

        if (
          autoS2VForDialogue &&
          effectiveMode === 'i2v' &&
          typeof shot.videoGen.inputImage === 'string' &&
          shot.videoGen.inputImage.trim().length > 0 &&
          matchedVoiceover
        ) {
          effectiveMode = 's2v';
          effectiveInputAudio = effectiveInputAudio || matchedVoiceover.src;
        }

        let snappedFrames: number;
        if (effectiveMode === 's2v') {
          const vgFps = shot.videoGen.fps ?? WAN_DEFAULT_FPS;
          const usesMatchedVoiceoverFile =
            matchedVoiceover !== undefined &&
            (effectiveInputAudio === undefined || matchedVoiceover.src === effectiveInputAudio);
          const matchedAudioDuration =
            usesMatchedVoiceoverFile &&
            matchedVoiceover.durationSec !== undefined &&
            Number.isFinite(matchedVoiceover.durationSec) &&
            matchedVoiceover.durationSec > 0
              ? matchedVoiceover.durationSec
              : undefined;
          const fallbackDuration =
            shot.durationSec !== undefined &&
            Number.isFinite(shot.durationSec) &&
            shot.durationSec > 0
              ? shot.durationSec
              : Math.max(0, (shot.videoGen.frames - 1) / vgFps);
          snappedFrames = computeS2VFrameCount(
            matchedAudioDuration ?? fallbackDuration,
            vgFps,
            maxS2VFrames,
          );
        } else {
          const cappedFrames = Math.min(shot.videoGen.frames, maxFrames);
          snappedFrames = normalizeWanFrameCount(cappedFrames);
        }

        const targetModel =
          overrides?.videoGenModel ??
          (overrides?.lowVram && effectiveMode !== 's2v' ? 'wan2.2-ti2v-5b' : shot.videoGen.model);
        const useTi2v5b = effectiveMode !== 's2v' && isTi2v5bModelOverride(targetModel);

        const shotVideoWidth = useTi2v5b ? snapMod32Dimension(videoWidth) : videoWidth;
        const shotVideoHeight = useTi2v5b ? snapMod32Dimension(videoHeight) : videoHeight;
        const shotUseLightningLora = useTi2v5b ? false : useLightningLora;
        const shotSteps = useTi2v5b ? 20 : steps;
        const shotCfg = useTi2v5b ? 5.0 : cfg;
        const shotShift = useTi2v5b ? 8.0 : shift;

        shot.videoGen = {
          ...shot.videoGen,
          mode: effectiveMode,
          ...(targetModel !== undefined ? { model: useTi2v5b ? 'wan2.2-ti2v-5b' : targetModel } : {}),
          ...(effectiveInputAudio !== undefined ? { inputAudio: effectiveInputAudio } : {}),
          width: shotVideoWidth,
          height: shotVideoHeight,
          frames: snappedFrames,
          useLightningLora: shotUseLightningLora,
          steps: shotSteps,
          cfg: shotCfg,
          shift: shotShift,
          tiledVae: preset.videoGen.tiledVae,
        };
        if (useTi2v5b && shot.videoGen.endImage !== undefined) {
          delete shot.videoGen.endImage;
        }
        shot.frameCount = snappedFrames;
      }

      if (shot.frameGen || shot.videoGen) {
        shot.frameGen = {
          ...(shot.frameGen ?? {}),
          enabled: frameGenEnabled,
          backend: shot.frameGen?.backend ?? 'rife-ncnn-vulkan',
          model: preset.frameGen.model,
          inbetweens: frameGenInbetweens,
          upscale: {
            ...(shot.frameGen?.upscale ?? {}),
            enabled: upscaleEnabled,
            scale: preset.upscale.scale,
            stage: preset.upscale.stage,
            model: preset.upscale.model,
          },
        };
      }

      if (shot.lipSync || shot.videoGen) {
        const isS2V = shot.videoGen?.mode === 's2v';
        shot.lipSync = {
          ...(shot.lipSync ?? {}),
          enabled: isS2V ? false : lipSyncEnabled,
          backend:
            overrides?.lipSyncBackend !== undefined
              ? lipSyncBackend
              : shot.lipSync?.backend ?? lipSyncBackend,
        };
      }
    } else if (shot.type === 'contact_sheet' && shot.frameGen) {
      shot.frameGen = {
        ...shot.frameGen,
        enabled: frameGenEnabled,
        model: preset.frameGen.model,
        inbetweens: frameGenInbetweens,
        upscale: {
          ...(shot.frameGen.upscale ?? {}),
          enabled: upscaleEnabled,
          scale: preset.upscale.scale,
          stage: preset.upscale.stage,
          model: preset.upscale.model,
        },
      };
    }
  }

  return cloned;
}
