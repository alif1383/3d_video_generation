import {
  isValidVideoGenDimension,
  normalizeWanFrameCount,
  WAN_DEFAULT_FPS,
  WAN_DEFAULT_FRAMES,
  WAN_DEFAULT_HEIGHT,
  WAN_DEFAULT_WIDTH,
} from '../core/schema.js';
import type { ThemeId, VideoGenConfig, VideoGenMode } from '../core/types.js';
import { WAN22_MODEL_FILENAMES } from './runtimeManager.js';

/* -------------------------------------------------------------------------- */
/* ComfyUI Workflow Graph Types                                               */
/* -------------------------------------------------------------------------- */

export type ComfyNodeLink = readonly [nodeId: string, outputSlot: number];

export interface ComfyWorkflowNode {
  class_type: string;
  inputs: Record<string, unknown>;
  _meta?: {
    title: string;
  };
}

export type ComfyWorkflowGraph = Record<string, ComfyWorkflowNode>;

export interface Wan22ModelFilenameOverrides {
  highNoiseUnet?: string;
  lowNoiseUnet?: string;
  highNoiseLora?: string;
  lowNoiseLora?: string;
  s2vUnet?: string;
  s2vLora?: string;
  audioEncoder?: string;
  textEncoder?: string;
  vae?: string;
}

export interface Wan22TiledVaeOptions {
  tileSize?: number;
  overlap?: number;
  temporalSize?: number;
  temporalOverlap?: number;
}

export interface BuildWan22WorkflowOptions {
  config: VideoGenConfig;
  /** Output filename prefix passed to ComfyUI `SaveImage` (default: `'framegen_wan22'`). */
  filenamePrefix?: string;
  /** Uploaded image filename inside ComfyUI's input folder (required for I2V and S2V unless `config.inputImage` is set). */
  uploadedImageName?: string;
  /** Optional uploaded closing anchor image filename inside ComfyUI's input folder for I2V First-Last-Frame (`WanFirstLastFrameToVideo`). */
  uploadedEndImageName?: string;
  /** Uploaded audio filename inside ComfyUI's input folder (required for S2V unless `config.inputAudio` is set). */
  uploadedAudioName?: string;
  /** Optional custom model filenames in ComfyUI's `models/` subdirectories. */
  models?: Wan22ModelFilenameOverrides;
  /** Optional `VAEDecodeTiled` tuning parameters (defaults: 256 / 64 / 128 / 8). */
  tiledVaeOptions?: Wan22TiledVaeOptions;
}

export interface BuiltWan22Workflow {
  workflow: ComfyWorkflowGraph;
  mode: VideoGenMode;
  width: number;
  height: number;
  frames: number;
  steps: number;
  splitStep: number;
  cfg: number;
  shift: number;
  seed: number;
  useLightningLora: boolean;
  tiledVae: boolean;
  saveNodeId: string;
  filenamePrefix: string;
}

/* -------------------------------------------------------------------------- */
/* Default Negative Prompt & Multi-Genre Prompt Presets                       */
/* -------------------------------------------------------------------------- */

export const DEFAULT_NEGATIVE_PROMPT =
  'blurry, out of focus, motion smear, static frozen background, slideshow, jitter, flicker, ' +
  'warped geometry, melting wheels, deformed vehicle, extra limbs, distorted faces, ' +
  'oversaturated, overexposed, low quality, jpeg artifacts, compression blocks, watermark, text overlay, UI hud, logo';

export type VideoGenPromptPresetId =
  | 'gta-ocean-drive-chase'
  | 'gta-causeway-pursuit'
  | 'gta-sunset-cruise'
  | 'cinema-noir-rain'
  | 'anime-rooftop-duel'
  | 'cyberpunk-neon-run';

export interface VideoGenPromptPreset {
  readonly id: VideoGenPromptPresetId;
  readonly label: string;
  readonly theme: ThemeId;
  readonly recommendedMode: VideoGenMode;
  readonly prompt: string;
  readonly negativePrompt: string;
  readonly defaultWidth: number;
  readonly defaultHeight: number;
  readonly defaultFrames: number;
  readonly defaultFps: number;
}

export const VIDEOGEN_PROMPT_PRESETS: Readonly<Record<VideoGenPromptPresetId, VideoGenPromptPreset>> =
  {
    'gta-ocean-drive-chase': {
      id: 'gta-ocean-drive-chase',
      label: 'GTA 6 — Ocean Drive High-Speed Chase',
      theme: 'gta-vice',
      recommendedMode: 't2v',
      prompt:
        'Dynamic third-person chase camera tracking closely behind a metallic magenta widebody supercar speeding at 150 MPH down rain-slicked Ocean Drive in Miami at twilight. ' +
        'Wet asphalt races rapidly beneath spinning wheels with white tire smoke and glowing red tail-light trails. ' +
        'Art Deco hotels, pink and cyan neon signs, and silhouetted palm trees stream past with strong 3D parallax, while two police cruisers pursue close behind with flashing red and blue lightbar reflections streaking across the wet road. ' +
        'Photorealistic next-gen open-world video game cinematography, crisp detail, continuous forward motion.',
      negativePrompt: DEFAULT_NEGATIVE_PROMPT,
      defaultWidth: WAN_DEFAULT_WIDTH,
      defaultHeight: WAN_DEFAULT_HEIGHT,
      defaultFrames: WAN_DEFAULT_FRAMES,
      defaultFps: WAN_DEFAULT_FPS,
    },
    'gta-causeway-pursuit': {
      id: 'gta-causeway-pursuit',
      label: 'GTA 6 — Vice Bay Causeway Pursuit',
      theme: 'gta-vice',
      recommendedMode: 't2v',
      prompt:
        'Low tracking action camera behind a matte-black muscle coupe weaving through highway traffic at high speed across a long Miami ocean causeway bridge at golden sunset. ' +
        'Concrete guardrails, bridge lamps, and sparkling turquoise bay water rush past with rapid 3D perspective motion. ' +
        'A police helicopter banks low overhead casting a sweeping searchlight beam across the road while patrol cars weave aggressively in pursuit. ' +
        'Ultra-crisp next-gen gameplay cinematography, natural lens flares, relentless forward speed.',
      negativePrompt: DEFAULT_NEGATIVE_PROMPT,
      defaultWidth: WAN_DEFAULT_WIDTH,
      defaultHeight: WAN_DEFAULT_HEIGHT,
      defaultFrames: WAN_DEFAULT_FRAMES,
      defaultFps: WAN_DEFAULT_FPS,
    },
    'gta-sunset-cruise': {
      id: 'gta-sunset-cruise',
      label: 'GTA 6 — Vice Beach Sunset Cruise',
      theme: 'gta-vice',
      recommendedMode: 'i2v',
      prompt:
        'Smooth cinematic dolly camera gliding alongside a vintage white convertible sports car cruising along a palm-lined Miami beachfront boulevard during a vivid coral-and-violet tropical sunset. ' +
        'Warm sunset sunlight glides across glossy hood reflections, palm fronds sway in the ocean breeze, and glowing pastel hotel marquees pass smoothly in deep 3D parallax. ' +
        'Photorealistic blockbuster game trailer cinematography, crisp focus, fluid continuous motion.',
      negativePrompt: DEFAULT_NEGATIVE_PROMPT,
      defaultWidth: WAN_DEFAULT_WIDTH,
      defaultHeight: WAN_DEFAULT_HEIGHT,
      defaultFrames: WAN_DEFAULT_FRAMES,
      defaultFps: WAN_DEFAULT_FPS,
    },
    'cinema-noir-rain': {
      id: 'cinema-noir-rain',
      label: 'Cinema Clean — Neo-Noir Rain Alley',
      theme: 'cinema-clean',
      recommendedMode: 't2v',
      prompt:
        'Slow anamorphic Steadicam push-in down a rain-drenched downtown street at midnight as a lone detective in a dark trench coat walks steadily through drifting steam vents and falling rain. ' +
        'Warm amber sodium streetlights and distant passing headlights shimmer in deep puddles on cracked cobblestones. ' +
        '35mm theatrical film look, subtle volumetric mist, dramatic chiaroscuro lighting, natural camera movement.',
      negativePrompt: DEFAULT_NEGATIVE_PROMPT,
      defaultWidth: WAN_DEFAULT_WIDTH,
      defaultHeight: WAN_DEFAULT_HEIGHT,
      defaultFrames: WAN_DEFAULT_FRAMES,
      defaultFps: WAN_DEFAULT_FPS,
    },
    'anime-rooftop-duel': {
      id: 'anime-rooftop-duel',
      label: 'Anime Action — Neon Rooftop Sword Duel',
      theme: 'anime-action',
      recommendedMode: 't2v',
      prompt:
        'High-energy sakuga anime action camera orbiting dynamically around two agile swordsmen clashing sparks atop a rain-swept Tokyo skyscraper rooftop at night. ' +
        'Flowing coats whip violently in the wind, glowing cyan and crimson blade arcs slash through swirling rain droplets, and towering city skyscrapers rotate dramatically in background 3D perspective. ' +
        'High-budget theatrical anime feature film animation, razor-sharp linework, fluid kinetic choreography.',
      negativePrompt: DEFAULT_NEGATIVE_PROMPT,
      defaultWidth: WAN_DEFAULT_WIDTH,
      defaultHeight: WAN_DEFAULT_HEIGHT,
      defaultFrames: WAN_DEFAULT_FRAMES,
      defaultFps: WAN_DEFAULT_FPS,
    },
    'cyberpunk-neon-run': {
      id: 'cyberpunk-neon-run',
      label: 'Cyberpunk HUD — Megacity Hoverbike Run',
      theme: 'cyberpunk-hud',
      recommendedMode: 't2v',
      prompt:
        'First-person high-speed chase camera weaving between holographic kanji billboards and elevated transit monorails on a sleek cyberpunk street bike tearing through a rain-soaked vertical megacity canyon at night. ' +
        'Electric teal and magenta neon reflections streak across chrome fairings and wet elevated highway decks as drones dart overhead. ' +
        'Razor-sharp sci-fi cinematography, high-velocity 3D parallax, rich atmospheric depth.',
      negativePrompt: DEFAULT_NEGATIVE_PROMPT,
      defaultWidth: WAN_DEFAULT_WIDTH,
      defaultHeight: WAN_DEFAULT_HEIGHT,
      defaultFrames: WAN_DEFAULT_FRAMES,
      defaultFps: WAN_DEFAULT_FPS,
    },
  };

export function getVideoGenPromptPreset(id: string): VideoGenPromptPreset | undefined {
  return (VIDEOGEN_PROMPT_PRESETS as Record<string, VideoGenPromptPreset | undefined>)[id];
}

export function listVideoGenPromptPresets(): VideoGenPromptPreset[] {
  return Object.values(VIDEOGEN_PROMPT_PRESETS);
}

/* -------------------------------------------------------------------------- */
/* Pure Wan 2.2 14B ComfyUI API Workflow Builders (Zero Custom Nodes)         */
/* -------------------------------------------------------------------------- */

const DEFAULT_SEED = 42;
const DEFAULT_TILED_VAE: Required<Wan22TiledVaeOptions> = {
  tileSize: 256,
  overlap: 64,
  // 128 covers all standard Wan 2.2 clips (up to 97f S2V) in one continuous temporal pass,
  // avoiding causal-VAE Tile 2 brightness/contrast dips at frame 57..64 while keeping
  // spatial 256x256 tiling 16 GB VRAM safe.
  temporalSize: 128,
  temporalOverlap: 8,
};

interface ResolvedCommonParams {
  prompt: string;
  negativePrompt: string;
  width: number;
  height: number;
  frames: number;
  steps: number;
  splitStep: number;
  cfg: number;
  shift: number;
  seed: number;
  useLightningLora: boolean;
  tiledVae: boolean;
  filenamePrefix: string;
  tiledVaeOptions: Required<Wan22TiledVaeOptions>;
}

function resolveCommonWorkflowParams(
  options: BuildWan22WorkflowOptions,
  minSteps = 2,
): ResolvedCommonParams {
  const { config } = options;

  const prompt = typeof config.prompt === 'string' ? config.prompt.trim() : '';
  if (prompt.length === 0) {
    throw new Error('Wan 2.2 workflow requires a non-empty prompt');
  }

  if (!isValidVideoGenDimension(config.width)) {
    throw new RangeError(
      `VideoGen width must be an integer divisible by 16 in [256, 2048], received ${String(config.width)}`,
    );
  }
  if (!isValidVideoGenDimension(config.height)) {
    throw new RangeError(
      `VideoGen height must be an integer divisible by 16 in [256, 2048], received ${String(config.height)}`,
    );
  }
  if (!Number.isFinite(config.frames) || config.frames <= 0) {
    throw new RangeError(
      `VideoGen frames must be a positive finite number, received ${String(config.frames)}`,
    );
  }
  const frames = normalizeWanFrameCount(config.frames);

  const useLightningLora = config.useLightningLora !== false;
  const tiledVae = config.tiledVae !== false;

  const steps = config.steps ?? (useLightningLora ? 4 : 20);
  if (!Number.isInteger(steps) || steps < minSteps) {
    throw new RangeError(
      `Wan 2.2 sampling requires an integer steps >= ${minSteps}, received ${String(steps)}`,
    );
  }
  const splitStep = minSteps >= 2 ? Math.floor(steps / 2) : 0;

  const cfg = config.cfg ?? (useLightningLora ? 1.0 : 3.5);
  if (!Number.isFinite(cfg) || cfg < 0) {
    throw new RangeError(`VideoGen cfg must be a non-negative finite number, received ${String(cfg)}`);
  }

  const shift = config.shift ?? (useLightningLora ? 5.0 : 8.0);
  if (!Number.isFinite(shift) || shift < 0) {
    throw new RangeError(
      `VideoGen shift must be a non-negative finite number, received ${String(shift)}`,
    );
  }

  const rawSeed = config.seed ?? DEFAULT_SEED;
  if (!Number.isFinite(rawSeed)) {
    throw new RangeError(`VideoGen seed must be a finite number, received ${String(rawSeed)}`);
  }
  const seed = Math.floor(Math.abs(rawSeed));

  const negativePrompt =
    config.negativePrompt !== undefined ? config.negativePrompt : DEFAULT_NEGATIVE_PROMPT;
  const filenamePrefix = options.filenamePrefix?.trim() || 'framegen_wan22';

  const tiledVaeOptions: Required<Wan22TiledVaeOptions> = {
    tileSize: options.tiledVaeOptions?.tileSize ?? DEFAULT_TILED_VAE.tileSize,
    overlap: options.tiledVaeOptions?.overlap ?? DEFAULT_TILED_VAE.overlap,
    temporalSize: options.tiledVaeOptions?.temporalSize ?? DEFAULT_TILED_VAE.temporalSize,
    temporalOverlap: options.tiledVaeOptions?.temporalOverlap ?? DEFAULT_TILED_VAE.temporalOverlap,
  };

  return {
    prompt,
    negativePrompt,
    width: config.width,
    height: config.height,
    frames,
    steps,
    splitStep,
    cfg,
    shift,
    seed,
    useLightningLora,
    tiledVae,
    filenamePrefix,
    tiledVaeOptions,
  };
}

function buildDualExpertWan22Graph(
  mode: VideoGenMode,
  params: ResolvedCommonParams,
  modelNames: {
    highNoiseUnet: string;
    lowNoiseUnet: string;
    highNoiseLora: string;
    lowNoiseLora: string;
    textEncoder: string;
    vae: string;
  },
  uploadedImageName?: string,
  uploadedEndImageName?: string,
): BuiltWan22Workflow {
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
        text: params.prompt,
        clip: ['1', 0] satisfies ComfyNodeLink,
      },
      _meta: { title: 'CLIP Text Encode (Positive)' },
    },
    '3': {
      class_type: 'CLIPTextEncode',
      inputs: {
        text: params.negativePrompt,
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
        unet_name: modelNames.highNoiseUnet,
        weight_dtype: 'default',
      },
      _meta: { title: `Load Wan 2.2 ${mode.toUpperCase()} High-Noise Expert` },
    },
    '6': {
      class_type: 'UNETLoader',
      inputs: {
        unet_name: modelNames.lowNoiseUnet,
        weight_dtype: 'default',
      },
      _meta: { title: `Load Wan 2.2 ${mode.toUpperCase()} Low-Noise Expert` },
    },
  };

  let highModelInput: ComfyNodeLink = ['5', 0];
  let lowModelInput: ComfyNodeLink = ['6', 0];

  if (params.useLightningLora) {
    workflow['7'] = {
      class_type: 'LoraLoaderModelOnly',
      inputs: {
        model: ['5', 0] satisfies ComfyNodeLink,
        lora_name: modelNames.highNoiseLora,
        strength_model: 1.0,
      },
      _meta: { title: 'LightX2V 4-Step LoRA (High-Noise)' },
    };
    workflow['8'] = {
      class_type: 'LoraLoaderModelOnly',
      inputs: {
        model: ['6', 0] satisfies ComfyNodeLink,
        lora_name: modelNames.lowNoiseLora,
        strength_model: 1.0,
      },
      _meta: { title: 'LightX2V 4-Step LoRA (Low-Noise)' },
    };
    highModelInput = ['7', 0];
    lowModelInput = ['8', 0];
  }

  workflow['9'] = {
    class_type: 'ModelSamplingSD3',
    inputs: {
      model: highModelInput,
      shift: params.shift,
    },
    _meta: { title: 'ModelSamplingSD3 (High-Noise)' },
  };

  workflow['10'] = {
    class_type: 'ModelSamplingSD3',
    inputs: {
      model: lowModelInput,
      shift: params.shift,
    },
    _meta: { title: 'ModelSamplingSD3 (Low-Noise)' },
  };

  let positiveCond: ComfyNodeLink;
  let negativeCond: ComfyNodeLink;
  let initialLatent: ComfyNodeLink;

  if (mode === 'i2v') {
    workflow['11'] = {
      class_type: 'LoadImage',
      inputs: {
        image: uploadedImageName,
      },
      _meta: { title: 'Load Start Image (I2V)' },
    };
    if (uploadedEndImageName) {
      workflow['17'] = {
        class_type: 'LoadImage',
        inputs: {
          image: uploadedEndImageName,
        },
        _meta: { title: 'Load End Image (FLF2V)' },
      };
      workflow['12'] = {
        class_type: 'WanFirstLastFrameToVideo',
        inputs: {
          positive: ['2', 0] satisfies ComfyNodeLink,
          negative: ['3', 0] satisfies ComfyNodeLink,
          vae: ['4', 0] satisfies ComfyNodeLink,
          width: params.width,
          height: params.height,
          length: params.frames,
          batch_size: 1,
          start_image: ['11', 0] satisfies ComfyNodeLink,
          end_image: ['17', 0] satisfies ComfyNodeLink,
        },
        _meta: { title: 'WanFirstLastFrameToVideo Conditioning & Latent' },
      };
    } else {
      workflow['12'] = {
        class_type: 'WanImageToVideo',
        inputs: {
          positive: ['2', 0] satisfies ComfyNodeLink,
          negative: ['3', 0] satisfies ComfyNodeLink,
          vae: ['4', 0] satisfies ComfyNodeLink,
          width: params.width,
          height: params.height,
          length: params.frames,
          batch_size: 1,
          start_image: ['11', 0] satisfies ComfyNodeLink,
        },
        _meta: { title: 'WanImageToVideo Conditioning & Latent' },
      };
    }
    positiveCond = ['12', 0];
    negativeCond = ['12', 1];
    initialLatent = ['12', 2];
  } else {
    workflow['11'] = {
      class_type: 'EmptyHunyuanLatentVideo',
      inputs: {
        width: params.width,
        height: params.height,
        length: params.frames,
        batch_size: 1,
      },
      _meta: { title: 'Empty Video Latent (T2V)' },
    };
    positiveCond = ['2', 0];
    negativeCond = ['3', 0];
    initialLatent = ['11', 0];
  }

  workflow['13'] = {
    class_type: 'KSamplerAdvanced',
    inputs: {
      model: ['9', 0] satisfies ComfyNodeLink,
      add_noise: 'enable',
      noise_seed: params.seed,
      steps: params.steps,
      cfg: params.cfg,
      sampler_name: 'euler',
      scheduler: 'simple',
      positive: positiveCond,
      negative: negativeCond,
      latent_image: initialLatent,
      start_at_step: 0,
      end_at_step: params.splitStep,
      return_with_leftover_noise: 'enable',
    },
    _meta: { title: 'KSamplerAdvanced (High-Noise Expert)' },
  };

  workflow['14'] = {
    class_type: 'KSamplerAdvanced',
    inputs: {
      model: ['10', 0] satisfies ComfyNodeLink,
      add_noise: 'disable',
      noise_seed: params.seed,
      steps: params.steps,
      cfg: params.cfg,
      sampler_name: 'euler',
      scheduler: 'simple',
      positive: positiveCond,
      negative: negativeCond,
      latent_image: ['13', 0] satisfies ComfyNodeLink,
      start_at_step: params.splitStep,
      end_at_step: 10000,
      return_with_leftover_noise: 'disable',
    },
    _meta: { title: 'KSamplerAdvanced (Low-Noise Expert)' },
  };

  if (params.tiledVae) {
    workflow['15'] = {
      class_type: 'VAEDecodeTiled',
      inputs: {
        samples: ['14', 0] satisfies ComfyNodeLink,
        vae: ['4', 0] satisfies ComfyNodeLink,
        tile_size: params.tiledVaeOptions.tileSize,
        overlap: params.tiledVaeOptions.overlap,
        temporal_size: params.tiledVaeOptions.temporalSize,
        temporal_overlap: params.tiledVaeOptions.temporalOverlap,
      },
      _meta: { title: 'VAEDecodeTiled (16 GB VRAM Safe)' },
    };
  } else {
    workflow['15'] = {
      class_type: 'VAEDecode',
      inputs: {
        samples: ['14', 0] satisfies ComfyNodeLink,
        vae: ['4', 0] satisfies ComfyNodeLink,
      },
      _meta: { title: 'VAEDecode' },
    };
  }

  const saveNodeId = '16';
  workflow[saveNodeId] = {
    class_type: 'SaveImage',
    inputs: {
      images: ['15', 0] satisfies ComfyNodeLink,
      filename_prefix: params.filenamePrefix,
    },
    _meta: { title: 'Save Lossless PNG Frames' },
  };

  return {
    workflow,
    mode,
    width: params.width,
    height: params.height,
    frames: params.frames,
    steps: params.steps,
    splitStep: params.splitStep,
    cfg: params.cfg,
    shift: params.shift,
    seed: params.seed,
    useLightningLora: params.useLightningLora,
    tiledVae: params.tiledVae,
    saveNodeId,
    filenamePrefix: params.filenamePrefix,
  };
}

/**
 * Build a pure, stock-node ComfyUI API workflow graph for Wan 2.2 14B FP8 Text-to-Video (T2V).
 * Zero custom nodes required.
 */
export function buildWan22T2vWorkflow(options: BuildWan22WorkflowOptions): BuiltWan22Workflow {
  const params = resolveCommonWorkflowParams(options);
  return buildDualExpertWan22Graph('t2v', params, {
    highNoiseUnet: options.models?.highNoiseUnet ?? WAN22_MODEL_FILENAMES.t2vHighNoise,
    lowNoiseUnet: options.models?.lowNoiseUnet ?? WAN22_MODEL_FILENAMES.t2vLowNoise,
    highNoiseLora: options.models?.highNoiseLora ?? WAN22_MODEL_FILENAMES.t2vLoraHighNoise,
    lowNoiseLora: options.models?.lowNoiseLora ?? WAN22_MODEL_FILENAMES.t2vLoraLowNoise,
    textEncoder: options.models?.textEncoder ?? WAN22_MODEL_FILENAMES.textEncoder,
    vae: options.models?.vae ?? WAN22_MODEL_FILENAMES.vae,
  });
}

/**
 * Build a pure, stock-node ComfyUI API workflow graph for Wan 2.2 14B FP8 Image-to-Video (I2V).
 * Wires `LoadImage` -> `WanImageToVideo` into dual-expert `KSamplerAdvanced` + `VAEDecodeTiled`.
 * Zero custom nodes required.
 */
export function buildWan22I2vWorkflow(options: BuildWan22WorkflowOptions): BuiltWan22Workflow {
  const rawImage =
    options.uploadedImageName !== undefined ? options.uploadedImageName : options.config.inputImage;
  const resolvedImage = typeof rawImage === 'string' ? rawImage.trim() : '';
  if (resolvedImage.length === 0) {
    throw new Error(
      "Wan 2.2 I2V workflow requires a non-empty uploadedImageName (or config.inputImage) for LoadImage",
    );
  }

  const rawEndImage =
    options.uploadedEndImageName !== undefined
      ? options.uploadedEndImageName
      : options.config.endImage;
  const resolvedEndImage =
    typeof rawEndImage === 'string' && rawEndImage.trim().length > 0
      ? rawEndImage.trim()
      : undefined;

  const params = resolveCommonWorkflowParams(options);
  return buildDualExpertWan22Graph(
    'i2v',
    params,
    {
      highNoiseUnet: options.models?.highNoiseUnet ?? WAN22_MODEL_FILENAMES.i2vHighNoise,
      lowNoiseUnet: options.models?.lowNoiseUnet ?? WAN22_MODEL_FILENAMES.i2vLowNoise,
      highNoiseLora: options.models?.highNoiseLora ?? WAN22_MODEL_FILENAMES.i2vLoraHighNoise,
      lowNoiseLora: options.models?.lowNoiseLora ?? WAN22_MODEL_FILENAMES.i2vLoraLowNoise,
      textEncoder: options.models?.textEncoder ?? WAN22_MODEL_FILENAMES.textEncoder,
      vae: options.models?.vae ?? WAN22_MODEL_FILENAMES.vae,
    },
    resolvedImage,
    resolvedEndImage,
  );
}

/**
 * Build a pure, stock-node ComfyUI 0.46.0 API workflow graph for Wan 2.2 S2V 14B FP8
 * (audio-driven Speech-to-Video).
 *
 * Uses verified stock nodes only (zero custom nodes):
 * - `CLIPLoader`, `CLIPTextEncode`, `VAELoader`, `UNETLoader` (`wan2.2_s2v_14B_fp8_scaled.safetensors`)
 * - Optional `LoraLoaderModelOnly` (`wan2.2_t2v_lightx2v_4steps_lora_v1.1_high_noise.safetensors`, `strength_model: 1.0`)
 * - `ModelSamplingSD3` (`shift: 5.0` with LoRA, `8.0` un-distilled)
 * - `LoadImage`, `AudioEncoderLoader` (`wav2vec2_large_english_fp16.safetensors`), `LoadAudio`, `AudioEncoderEncode`
 * - `WanSoundImageToVideo` (outputs: `[0] positive`, `[1] negative`, `[2] latent`; NO `audio_scale` input)
 * - `KSampler`, `VAEDecodeTiled` (or `VAEDecode`), `SaveImage`
 */
export function buildWan22S2vWorkflow(options: BuildWan22WorkflowOptions): BuiltWan22Workflow {
  const rawImage =
    options.uploadedImageName !== undefined ? options.uploadedImageName : options.config.inputImage;
  const resolvedImage = typeof rawImage === 'string' ? rawImage.trim() : '';
  if (resolvedImage.length === 0) {
    throw new Error(
      'Wan 2.2 S2V workflow requires a non-empty uploadedImageName (or config.inputImage) for LoadImage',
    );
  }

  const rawAudio =
    options.uploadedAudioName !== undefined ? options.uploadedAudioName : options.config.inputAudio;
  const resolvedAudio = typeof rawAudio === 'string' ? rawAudio.trim() : '';
  if (resolvedAudio.length === 0) {
    throw new Error(
      'Wan 2.2 S2V workflow requires a non-empty uploadedAudioName (or config.inputAudio) for LoadAudio',
    );
  }

  const params = resolveCommonWorkflowParams(options, 1);
  const modelNames = {
    s2vUnet:
      options.models?.s2vUnet ?? options.models?.highNoiseUnet ?? WAN22_MODEL_FILENAMES.s2vModel,
    s2vLora:
      options.models?.s2vLora ??
      options.models?.highNoiseLora ??
      WAN22_MODEL_FILENAMES.t2vLoraHighNoise,
    audioEncoder: options.models?.audioEncoder ?? WAN22_MODEL_FILENAMES.s2vAudioEncoder,
    textEncoder: options.models?.textEncoder ?? WAN22_MODEL_FILENAMES.textEncoder,
    vae: options.models?.vae ?? WAN22_MODEL_FILENAMES.vae,
  };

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
        text: params.prompt,
        clip: ['1', 0] satisfies ComfyNodeLink,
      },
      _meta: { title: 'CLIP Text Encode (Positive)' },
    },
    '3': {
      class_type: 'CLIPTextEncode',
      inputs: {
        text: params.negativePrompt,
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
  };

  let modelInput: ComfyNodeLink = ['5', 0];
  if (params.useLightningLora) {
    workflow['6'] = {
      class_type: 'LoraLoaderModelOnly',
      inputs: {
        model: ['5', 0] satisfies ComfyNodeLink,
        lora_name: modelNames.s2vLora,
        strength_model: 1.0,
      },
      _meta: { title: 'LightX2V 4-Step LoRA (Wan 2.2 S2V)' },
    };
    modelInput = ['6', 0];
  }

  workflow['7'] = {
    class_type: 'ModelSamplingSD3',
    inputs: {
      model: modelInput,
      shift: params.shift,
    },
    _meta: { title: 'ModelSamplingSD3 (Wan 2.2 S2V)' },
  };

  workflow['8'] = {
    class_type: 'LoadImage',
    inputs: {
      image: resolvedImage,
    },
    _meta: { title: 'Load Reference Image (S2V)' },
  };

  workflow['9'] = {
    class_type: 'AudioEncoderLoader',
    inputs: {
      audio_encoder_name: modelNames.audioEncoder,
    },
    _meta: { title: 'Load Wav2Vec2 Audio Encoder' },
  };

  workflow['10'] = {
    class_type: 'LoadAudio',
    inputs: {
      audio: resolvedAudio,
    },
    _meta: { title: 'Load Driving Speech Audio (S2V)' },
  };

  workflow['11'] = {
    class_type: 'AudioEncoderEncode',
    inputs: {
      audio_encoder: ['9', 0] satisfies ComfyNodeLink,
      audio: ['10', 0] satisfies ComfyNodeLink,
    },
    _meta: { title: 'Encode Speech Audio Features' },
  };

  workflow['12'] = {
    class_type: 'WanSoundImageToVideo',
    inputs: {
      positive: ['2', 0] satisfies ComfyNodeLink,
      negative: ['3', 0] satisfies ComfyNodeLink,
      vae: ['4', 0] satisfies ComfyNodeLink,
      width: params.width,
      height: params.height,
      length: params.frames,
      batch_size: 1,
      ref_image: ['8', 0] satisfies ComfyNodeLink,
      audio_encoder_output: ['11', 0] satisfies ComfyNodeLink,
    },
    _meta: { title: 'WanSoundImageToVideo Conditioning & Latent' },
  };

  workflow['13'] = {
    class_type: 'KSampler',
    inputs: {
      model: ['7', 0] satisfies ComfyNodeLink,
      seed: params.seed,
      steps: params.steps,
      cfg: params.cfg,
      sampler_name: 'euler',
      scheduler: 'simple',
      positive: ['12', 0] satisfies ComfyNodeLink,
      negative: ['12', 1] satisfies ComfyNodeLink,
      latent_image: ['12', 2] satisfies ComfyNodeLink,
      denoise: 1.0,
    },
    _meta: { title: 'KSampler (Wan 2.2 S2V)' },
  };

  if (params.tiledVae) {
    workflow['15'] = {
      class_type: 'VAEDecodeTiled',
      inputs: {
        samples: ['13', 0] satisfies ComfyNodeLink,
        vae: ['4', 0] satisfies ComfyNodeLink,
        tile_size: params.tiledVaeOptions.tileSize,
        overlap: params.tiledVaeOptions.overlap,
        temporal_size: params.tiledVaeOptions.temporalSize,
        temporal_overlap: params.tiledVaeOptions.temporalOverlap,
      },
      _meta: { title: 'VAEDecodeTiled (16 GB VRAM Safe)' },
    };
  } else {
    workflow['15'] = {
      class_type: 'VAEDecode',
      inputs: {
        samples: ['13', 0] satisfies ComfyNodeLink,
        vae: ['4', 0] satisfies ComfyNodeLink,
      },
      _meta: { title: 'VAEDecode' },
    };
  }

  const saveNodeId = '16';
  workflow[saveNodeId] = {
    class_type: 'SaveImage',
    inputs: {
      images: ['15', 0] satisfies ComfyNodeLink,
      filename_prefix: params.filenamePrefix,
    },
    _meta: { title: 'Save Lossless PNG Frames' },
  };

  return {
    workflow,
    mode: 's2v',
    width: params.width,
    height: params.height,
    frames: params.frames,
    steps: params.steps,
    splitStep: 0,
    cfg: params.cfg,
    shift: params.shift,
    seed: params.seed,
    useLightningLora: params.useLightningLora,
    tiledVae: params.tiledVae,
    saveNodeId,
    filenamePrefix: params.filenamePrefix,
  };
}

/**
 * Convenience dispatcher selecting `buildWan22T2vWorkflow`, `buildWan22I2vWorkflow`,
 * or `buildWan22S2vWorkflow` based on `options.config.mode`.
 */
export function buildWan22Workflow(options: BuildWan22WorkflowOptions): BuiltWan22Workflow {
  if (options.config.mode === 's2v') {
    return buildWan22S2vWorkflow(options);
  }
  if (options.config.mode === 'i2v') {
    return buildWan22I2vWorkflow(options);
  }
  if (options.config.mode === 't2v') {
    return buildWan22T2vWorkflow(options);
  }
  throw new Error(`Unsupported Wan 2.2 video generation mode: "${String(options.config.mode)}"`);
}
