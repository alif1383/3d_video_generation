/**
 * Frozen core contracts for Frame-Gen Studio.
 * All subsystems (slicer, framegen, videogen, themes, compositor, audio, voiceover, exporter, CLI, UI)
 * build strictly against these shared TypeScript types.
 */

/* -------------------------------------------------------------------------- */
/* Slicer Contracts                                                           */
/* -------------------------------------------------------------------------- */

/** Raw tightly-packed RGBA8888 pixel buffer shared between browser Canvas and Node sharp. */
export interface PixelBuffer {
  readonly width: number;
  readonly height: number;
  /** Length must equal width * height * 4. */
  readonly data: Uint8ClampedArray;
}

export interface Rect {
  x: number;
  y: number;
  width: number;
  height: number;
}

export type GridReadingOrder = 'row-major' | 'col-major';

export interface GridDetectionOptions {
  /** Number of columns in the contact sheet (e.g. 3 for 3x3, 4 for 4x3). */
  cols: number;
  /** Number of rows in the contact sheet (e.g. 3 for 3x3, 4 for 4x4). */
  rows: number;
  /** Reading order of cells. Defaults to 'row-major'. */
  readingOrder?: GridReadingOrder;
  /** Optional number of frames to retain (defaults to cols * rows). */
  frameCount?: number;
  /** Optional explicit list of 0-based cell indices to extract in order. */
  cellIndices?: number[];
  /** Optional manual outer margin overrides in pixels. */
  marginLeft?: number;
  marginRight?: number;
  marginTop?: number;
  marginBottom?: number;
  /** Optional manual inter-cell gutter overrides in pixels. */
  gutterX?: number;
  gutterY?: number;
  /** Optional extra inward pixel trim applied to every detected cell. */
  insetPx?: number;
  /** Skip automatic border/gutter detection and use uniform division plus manual overrides. */
  disableAutoDetect?: boolean;
}

export interface GridLayout {
  cols: number;
  rows: number;
  readingOrder: GridReadingOrder;
  imageWidth: number;
  imageHeight: number;
  marginLeft: number;
  marginRight: number;
  marginTop: number;
  marginBottom: number;
  gutterX: number;
  gutterY: number;
  cellWidth: number;
  cellHeight: number;
  /** Ordered list of detected cell crop rectangles. */
  cells: Rect[];
  /** True if auto-detection found explicit dividers/margins rather than falling back to uniform grid. */
  detectedDividers: boolean;
}

export interface AlignmentOffset {
  /** Horizontal pixel translation applied to align frame to the reference frame. */
  dx: number;
  /** Vertical pixel translation applied to align frame to the reference frame. */
  dy: number;
  /** Normalized cross-correlation peak score in [-1, 1]. */
  score: number;
}

export interface ColorStats {
  meanR: number;
  meanG: number;
  meanB: number;
  stdR: number;
  stdG: number;
  stdB: number;
}

export interface SliceContactSheetOptions extends GridDetectionOptions {
  /** Enable 2D gradient-NCC sub-pixel stabilization (default: true). */
  stabilize?: boolean;
  /** Maximum pixel shift search radius for stabilization (default: 16). */
  stabilizeMaxShiftPx?: number;
  /** Reference frame index for stabilization & color matching (default: 0). */
  referenceFrameIndex?: number;
  /** Enable per-channel RGB mean/std exposure & palette matching (default: true). */
  colorMatch?: boolean;
  /** Blend factor for color matching in [0, 1] (default: 0.75). */
  colorMatchStrength?: number;
  /** Optional fractional inward crop ratio applied after stabilization (e.g. 0.02). */
  cropPaddingRatio?: number;
}

export interface SlicedContactSheet {
  layout: GridLayout;
  /** Ordered, cleaned RGBA keyframe buffers with uniform dimensions. */
  frames: PixelBuffer[];
  frameWidth: number;
  frameHeight: number;
  alignments: AlignmentOffset[];
  referenceColorStats: ColorStats;
  frameColorStats: ColorStats[];
}

export interface KeyframeFileEntry {
  index: number;
  filename: string;
  sha256: string;
  sourceCell: Rect;
  alignment: AlignmentOffset;
  colorStats: ColorStats;
}

export interface KeyframesManifest {
  version: 1;
  shotId: string;
  sourcePath: string;
  createdAt: string;
  frameWidth: number;
  frameHeight: number;
  frameCount: number;
  layout: GridLayout;
  keyframes: KeyframeFileEntry[];
}

/* -------------------------------------------------------------------------- */
/* FrameGen & Upscaler Contracts                                              */
/* -------------------------------------------------------------------------- */

export type UpscaleStage = 'pre' | 'post';

export type UpscaleScale = 2 | 4;

export interface UpscaleConfig {
  enabled: boolean;
  scale: UpscaleScale;
  /** 'pre' upscales K keyframes before RIFE (default); 'post' upscales all interpolated frames. */
  stage: UpscaleStage;
  /** Optional Real-ESRGAN model name (e.g. 'realesr-animevideov3', 'realesrgan-x4plus'). */
  model?: string;
  /** Optional tile size (0 = automatic). */
  tileSize?: number;
  /** Optional Vulkan GPU index (-1 = CPU, 0+ = GPU). */
  gpuId?: number;
  /** Enable test-time augmentation (-x). */
  tta?: boolean;
}

export type FrameGenBackendId = 'rife-ncnn-vulkan' | 'raw' | (string & {});

export interface FrameGenConfig {
  /** Whether neural frame generation is active for this shot. */
  enabled?: boolean;
  /** Pluggable backend identifier (default: 'rife-ncnn-vulkan'). */
  backend?: FrameGenBackendId;
  /** Model identifier (e.g. 'rife-v4.6', 'rife-v4.25', 'rife-v4.26', 'rife-v4.26-large'). */
  model: string;
  /** Number of interpolated frames M inserted between each adjacent keyframe pair (0 = raw). */
  inbetweens: number;
  /** Enable UHD mode (-u). */
  uhd?: boolean;
  /** Enable spatial test-time augmentation (-x). */
  ttaSpatial?: boolean;
  /** Enable temporal test-time augmentation (-z). */
  ttaTemporal?: boolean;
  /** Vulkan GPU device index (default: 0). */
  gpuId?: number;
  /** Optional neural upscaling settings. */
  upscale?: UpscaleConfig;
}

export interface FrameGenTelemetry {
  backend: FrameGenBackendId;
  model: string;
  gpuName: string;
  gpuId: number;
  keyframeCount: number;
  inbetweens: number;
  totalFrames: number;
  synthesizedFrames: number;
  inputWidth: number;
  inputHeight: number;
  outputWidth: number;
  outputHeight: number;
  /** End-to-end wall-clock duration including process spawn & disk I/O (ms). */
  totalWallTimeMs: number;
  /** Cumulative inference time across synthesized intermediate frames (ms). */
  inferenceTimeMs: number;
  /** Average inference duration per synthesized frame (ms; 0 when M = 0). */
  msPerSynthesizedFrame: number;
  /** Effective frames generated per second over total wall time. */
  effectiveFpsThroughput: number;
  /** Optional upscaler wall-clock duration (ms). */
  upscaleTimeMs?: number;
  /** True when every integer keyframe slot i*(M+1) passed exact SHA-256 verification. */
  keyframeIntegrityVerified: boolean;
  /** ISO-8601 timestamp when generation completed. */
  generatedAt: string;
}

export interface FrameGenVariantEntry {
  /** Stable identifier, e.g. 'rife-v4.26_m3' or 'rife-v4.26_m3_up2x-pre'. */
  variantId: string;
  backend: FrameGenBackendId;
  model: string;
  inbetweens: number;
  sourceFps: number;
  effectiveFps: number;
  keyframeCount: number;
  totalFrames: number;
  width: number;
  height: number;
  upscale?: UpscaleConfig;
  /** Relative path to this variant's frame sequence directory. */
  framesDir: string;
  /** Ordered frame filenames (e.g. '000001.png' .. '000049.png'). */
  frameFiles: string[];
  /** 0-based frame indices holding verbatim keyframes: [0, M+1, ..., (K-1)*(M+1)]. */
  keyframeSlots: number[];
  /** SHA-256 digests of the keyframes stored at keyframeSlots. */
  keyframeSha256: string[];
  telemetry: FrameGenTelemetry;
}

export interface FrameGenShotManifest {
  version: 1;
  shotId: string;
  sourcePath: string;
  sourceFps: number;
  keyframeCount: number;
  keyframesDir: string;
  defaultVariantId?: string;
  variants: FrameGenVariantEntry[];
}

export interface ProjectFrameGenIndex {
  version: 1;
  projectId: string;
  updatedAt: string;
  gpuName?: string;
  shots: Record<string, FrameGenShotManifest>;
}

export interface FrameGenRunOptions {
  /** Ordered absolute paths to the K clean input keyframe PNGs. */
  keyframePaths: string[];
  /** Target output directory where 000001.png..00000N.png will be written. */
  outputDir: string;
  /** Model, inbetweens M, GPU, and optional upscale configuration. */
  config: FrameGenConfig;
  /** Source keyframe FPS used to compute effectiveFps metadata. */
  sourceFps: number;
  /** Optional explicit variantId override. */
  variantId?: string;
  /** Optional relative directory path to persist as framesDir on the returned variant entry. */
  framesDirLabel?: string;
  /** Optional progress callback receiving progress in [0, 1] and a status message. */
  onProgress?: (progress: number, message: string) => void;
  /** Optional cancellation signal. */
  signal?: AbortSignal;
}

export interface FrameGenBackend {
  readonly id: FrameGenBackendId;
  readonly name: string;
  /** Verify backend binaries/models are installed and usable. */
  isAvailable(model?: string): Promise<{ available: boolean; reason?: string; gpuName?: string }>;
  /** Enumerate installed models supported by this backend. */
  listModels(): Promise<string[]>;
  /** Execute interpolation for the given keyframes and return the resulting variant manifest entry. */
  run(options: FrameGenRunOptions): Promise<FrameGenVariantEntry>;
}

/* -------------------------------------------------------------------------- */
/* VideoGen Contracts                                                         */
/* -------------------------------------------------------------------------- */

export type VideoGenMode = 't2v' | 'i2v' | 's2v';

export type VideoGenBackendId = 'comfyui-wan22' | (string & {});

export interface VideoGenConfig {
  /** Whether local video diffusion generation is enabled for this shot. */
  enabled?: boolean;
  /** Pluggable video generation backend identifier (default: 'comfyui-wan22'). */
  backend?: VideoGenBackendId;
  /** Generation mode: text-to-video ('t2v'), image-to-video ('i2v'), or speech-to-video ('s2v'). */
  mode: VideoGenMode;
  /** Optional model identifier override (e.g. 'wan2.2-14b-fp8' or 'wan2.2-ti2v-5b'). */
  model?: string;
  /** Positive text prompt describing the desired scene and motion. */
  prompt: string;
  /** Optional negative prompt describing undesired artifacts. */
  negativePrompt?: string;
  /** Relative or absolute path to the starting hero still image (required when mode === 'i2v' or 's2v'). */
  inputImage?: string;
  /**
   * Optional relative or absolute path to a closing anchor still image (valid when mode === 'i2v').
   * When provided, switches the ComfyUI graph from `WanImageToVideo` to stock
   * `WanFirstLastFrameToVideo` (`FLF2V`) so motion is pinned cleanly at both start and end frames.
   */
  endImage?: string;
  /** Relative or absolute path to the driving speech/dialogue audio file (required when mode === 's2v'). */
  inputAudio?: string;
  /** Output width in pixels (must be divisible by 16 in [256, 2048]; default: 832). */
  width: number;
  /** Output height in pixels (must be divisible by 16 in [256, 2048]; default: 480). */
  height: number;
  /** Generated frame count matching Wan 2.2 4k + 1 constraint (>= 5; e.g. 49 or 81). */
  frames: number;
  /** Native frame rate of the generated video sequence (default: 16). */
  fps?: number;
  /** Number of diffusion sampling steps (default: 4 with LightX2V LoRA). */
  steps?: number;
  /** Classifier-free guidance scale (default: 1.0 with 4-step LoRA). */
  cfg?: number;
  /** ModelSamplingSD3 flow-matching shift parameter (default: 5.0). */
  shift?: number;
  /** Deterministic PRNG seed for latent initialization. */
  seed?: number;
  /** Enable 4-step LightX2V acceleration LoRA (default: true). */
  useLightningLora?: boolean;
  /** Use VAEDecodeTiled to keep peak VRAM comfortably within 16 GB (default: true). */
  tiledVae?: boolean;
  /** Optional output directory override for generated raw frames. */
  outputDir?: string;
}

export interface VideoGenTelemetry {
  backend: string;
  mode: VideoGenMode;
  model: string;
  gpuName: string;
  width: number;
  height: number;
  frames: number;
  fps: number;
  steps: number;
  seed: number;
  totalWallTimeMs: number;
  msPerGeneratedFrame: number;
  peakVramMb?: number;
  framesDir: string;
}

export interface VideoGenRunOptions {
  projectDir: string;
  shotId: string;
  config: VideoGenConfig;
  outputDir: string;
  runtimeDir?: string;
  comfyUrl?: string;
  /** Enable low-VRAM ComfyUI offload (--lowvram, CPU text encoder, tighter VAEDecodeTiled). */
  lowVram?: boolean;
  signal?: AbortSignal;
  onProgress?: (info: { phase: string; percent: number; message: string }) => void;
}

export interface VideoGenRunResult {
  framesDir: string;
  framePaths: string[];
  keyframesManifestPath: string;
  telemetryPath: string;
  telemetry: VideoGenTelemetry;
}

export interface VideoGenBackend {
  readonly id: VideoGenBackendId;
  readonly label: string;
  isAvailable(runtimeDir?: string): Promise<boolean>;
  generate(options: VideoGenRunOptions): Promise<VideoGenRunResult>;
}

/* -------------------------------------------------------------------------- */
/* Lip-Sync & Render Quality Stage Contracts                                  */
/* -------------------------------------------------------------------------- */

export type RenderQualityStage = 'draft' | 'final';

export type LipSyncBackendId = 'latentsync' | 'musetalk' | 'wan22-s2v' | (string & {});

export interface LipSyncConfig {
  /** Whether audio-driven lip-sync post-processing is enabled for this shot. */
  enabled: boolean;
  /** Pluggable lip-sync backend identifier (e.g. 'latentsync', 'musetalk', 'wan22-s2v'). */
  backend: LipSyncBackendId;
  /** Optional linked voiceover audio track id driving mouth motion. */
  audioTrackId?: string;
  /** Optional diffusion/inference step count (positive integer). */
  inferenceSteps?: number;
  /** Optional classifier-free guidance scale (>= 0). */
  guidanceScale?: number;
  /** Optional face-crop bounding-box padding in pixels (>= 0). */
  padPx?: number;
}

/* -------------------------------------------------------------------------- */
/* Themes & Compositor Contracts                                              */
/* -------------------------------------------------------------------------- */

export type ThemeId =
  | 'gta-vice'
  | 'gta-photoreal'
  | 'cinema-clean'
  | 'anime-action'
  | 'cyberpunk-hud'
  | (string & {});

export type TransitionType =
  | 'cut'
  | 'crossfade'
  | 'fade-black'
  | 'flash-white'
  | 'whip-pan'
  | 'glitch-cut'
  | 'iris';

export interface TransitionSpec {
  type: TransitionType;
  durationSec: number;
}

export type CameraEasing =
  | 'linear'
  | 'easeIn'
  | 'easeOut'
  | 'easeInOut'
  | 'cubicOut'
  | 'expoOut';

export interface SpeedRampPoint {
  /** Normalized shot time in [0, 1]. Points must be ordered with non-decreasing t. */
  t: number;
  /** Relative playback speed multiplier (> 0; e.g. 0.4 = slow-mo, 1.8 = speed-up). */
  speed: number;
}

export interface CameraConfig {
  zoomStart?: number;
  zoomEnd?: number;
  /** Horizontal pan offset as a fraction of viewport width. */
  panXStart?: number;
  panXEnd?: number;
  /** Vertical pan offset as a fraction of viewport height. */
  panYStart?: number;
  panYEnd?: number;
  /** Camera roll/tilt in degrees. */
  tiltStartDeg?: number;
  tiltEndDeg?: number;
  /** Handheld shake amplitude in pixels (1080p reference scale). */
  shakePx?: number;
  /** Handheld shake frequency in Hz. */
  shakeFreqHz?: number;
  /** Deterministic seed for procedural shake. */
  shakeSeed?: number;
  /** Easing function applied to camera transform curves. */
  easing?: CameraEasing;
  /** Optional piecewise speed ramp integrated monotonically over [0, 1]. */
  speedRamp?: SpeedRampPoint[];
}

export interface VfxConfig {
  /** Bloom / glow intensity in [0, 1]. */
  bloom?: number;
  /** Film grain strength in [0, 1]. */
  grain?: number;
  /** Edge vignette strength in [0, 1]. */
  vignette?: number;
  /** Chromatic aberration offset in pixels (>= 0). */
  chromaticAberrationPx?: number;
  /** Police red/blue alternating edge light leak intensity in [0, 1]. */
  sirenLightLeak?: number;
  /** Siren alternation frequency in Hz. */
  sirenFreqHz?: number;
  /** Cinematic letterbox bar height ratio per top/bottom edge in [0, 0.45]. */
  letterboxRatio?: number;
  /** AMD CAS-inspired contrast-adaptive sharpening strength in [0, 1]. */
  casSharpen?: number;
  /** Subtle ACES-inspired filmic S-curve tone-map strength in [0, 1] (default: 0). */
  filmicToneMap?: number;
  /** Subtle warm practical-light halation on highlights (luma > 0.82) in [0, 1] (default: 0). */
  halation?: number;
  /** Optional CSS filter string override applied during composition. */
  colorFilterCss?: string;
}

export type HudStyle =
  | 'none'
  | 'gta-gameplay'
  | 'cinema-timecode'
  | 'anime-speedlines'
  | 'cyberpunk-visor'
  | (string & {});

export interface HudConfig {
  enabled: boolean;
  style?: HudStyle;
  /** Wanted stars (0..6, used by GTA gameplay HUD). */
  wantedStars?: number;
  /** Starting speedometer readout (MPH). */
  speedStartMph?: number;
  /** Ending speedometer readout (MPH). */
  speedEndMph?: number;
  /** Street or zone banner text (e.g. 'OCEAN DRIVE — VICE BEACH'). */
  locationLabel?: string;
  /** Mission objective text (e.g. 'LOSE THE VCPD'). */
  objectiveText?: string;
  /** Player health ratio in [0, 1]. */
  health?: number;
  /** Player armor ratio in [0, 1]. */
  armor?: number;
  /** Optional custom corner telemetry/status text. */
  badgeText?: string;
}

export interface SubtitleCue {
  id: string;
  /** Global timeline start time in seconds. */
  startSec: number;
  /** Exclusive global timeline end time in seconds (active while startSec <= t < endSec). */
  endSec: number;
  text: string;
  speaker?: string;
  /** Optional CSS color override for speaker label / highlight. */
  speakerColor?: string;
  /** Optional linked shot id for zero-bleed validation. */
  shotId?: string;
}

export interface BaseShot {
  id: string;
  label?: string;
  transitionIn?: TransitionSpec;
  transitionOut?: TransitionSpec;
  vfx?: VfxConfig;
  hud?: HudConfig;
}

export interface TitleCardShot extends BaseShot {
  type: 'title_card';
  durationSec: number;
  title: string;
  subtitle?: string;
  eyebrow?: string;
  badge?: string;
  backgroundColor?: string;
  accentColor?: string;
  secondaryAccentColor?: string;
  /** Optional relative path to a still image blended behind the title card. */
  backgroundAsset?: string;
}

export interface ParallaxStillShot extends BaseShot {
  type: 'parallax_still';
  /** Relative path to source image asset. */
  src: string;
  durationSec: number;
  camera?: CameraConfig;
}

export interface ContactSheetShot extends BaseShot {
  type: 'contact_sheet';
  /** Relative path to source contact-sheet image asset. */
  src: string;
  grid: GridDetectionOptions;
  /** Native playback rate of the raw sliced keyframes (e.g. 5 FPS for benchmark, 1.8-2.0 for trailer). */
  sourceFps: number;
  /** Optional explicit duration override in seconds; otherwise derived via fencepost math. */
  durationSec?: number;
  /** Number of playback loops (default: 1). */
  loopCount?: number;
  /** Play forward then backward per loop cycle (default: false). */
  pingPong?: boolean;
  /** Optional slicer stabilization & color-matching options. */
  sliceOptions?: Partial<Omit<SliceContactSheetOptions, 'cols' | 'rows'>>;
  camera?: CameraConfig;
  frameGen?: FrameGenConfig;
}

export interface FrameSequenceShot extends BaseShot {
  type: 'frame_sequence';
  /** Relative path to folder containing ordered source frame images. */
  framesDir: string;
  /** Optional explicit ordered frame filenames inside framesDir. */
  frameFiles?: string[];
  /** Number of source keyframes K in the sequence. */
  frameCount: number;
  /** Native playback rate of the source keyframes. */
  sourceFps: number;
  /** Optional explicit duration override in seconds; otherwise derived via fencepost math. */
  durationSec?: number;
  /** Number of playback loops (default: 1). */
  loopCount?: number;
  /** Play forward then backward per loop cycle (default: false). */
  pingPong?: boolean;
  camera?: CameraConfig;
  frameGen?: FrameGenConfig;
  videoGen?: VideoGenConfig;
  lipSync?: LipSyncConfig;
}

export type ProjectShot =
  | TitleCardShot
  | ParallaxStillShot
  | ContactSheetShot
  | FrameSequenceShot;

/** Canvas 2D context type compatible with DOM Canvas, OffscreenCanvas, and unit-test mocks. */
export type Canvas2DContext = CanvasRenderingContext2D | OffscreenCanvasRenderingContext2D;

export interface TitleCardRenderContext {
  ctx: Canvas2DContext;
  width: number;
  height: number;
  shot: TitleCardShot;
  /** Elapsed time inside this title card shot in seconds. */
  localTimeSec: number;
  /** Normalized progress in [0, 1]. */
  progress: number;
  /** Optional preloaded image corresponding to `shot.backgroundAsset`. */
  backgroundImage?: CanvasImageSource | null;
}

export interface HudRenderContext {
  ctx: Canvas2DContext;
  width: number;
  height: number;
  hud: HudConfig;
  /** Global timeline time in seconds. */
  globalTimeSec: number;
  /** Elapsed time inside the active shot in seconds. */
  localTimeSec: number;
  /** Normalized progress inside the active shot in [0, 1]. */
  shotProgress: number;
  /** Total duration of the active shot in seconds. */
  shotDurationSec: number;
  /** Active shot id. */
  shotId: string;
}

export interface ThemePalette {
  primary: string;
  secondary: string;
  accent: string;
  background: string;
  text: string;
  subtitleText: string;
}

export interface ThemePlugin {
  readonly id: ThemeId;
  readonly name: string;
  readonly description: string;
  readonly palette?: ThemePalette;
  readonly defaultVfx: VfxConfig;
  readonly colorFilterCss: string;
  renderTitleCard(context: TitleCardRenderContext): void;
  renderHud(context: HudRenderContext): void;
}

/* -------------------------------------------------------------------------- */
/* Audio & Voiceover Contracts                                                */
/* -------------------------------------------------------------------------- */

export type ProceduralCueName =
  | 'miami-synthwave-bgm'
  | 'chase-tension-bgm'
  | 'v8-engine-rev'
  | 'police-siren'
  | 'tire-screech'
  | 'whoosh-cut'
  | 'bass-drop'
  | 'cinematic-drone'
  | 'anime-impact';

export type AudioTrackRole = 'bgm' | 'sfx' | 'voiceover';

export interface BaseAudioTrack {
  id: string;
  role: AudioTrackRole;
  /** Start time on the global project timeline in seconds. */
  startSec: number;
  /** Optional explicit duration in seconds. */
  durationSec?: number;
  /** Linear gain multiplier (>= 0, default: 1.0). */
  gain?: number;
  /** Fade-in duration in seconds (default: 0). */
  fadeInSec?: number;
  /** Fade-out duration in seconds (default: 0). */
  fadeOutSec?: number;
  /** Automatically attenuate when a voiceover track is active (default: true for role === 'bgm'). */
  duckOnVoiceover?: boolean;
  /** Gain multiplier applied while ducked in [0, 1] (default: ~0.25). */
  duckGain?: number;
  /** Optional linked shot id for zero-bleed audio validation. */
  shotId?: string;
}

export interface ProceduralAudioTrack extends BaseAudioTrack {
  type: 'procedural';
  cue: ProceduralCueName;
  /** Required synthesis duration in seconds. */
  durationSec: number;
  /** Optional cue intensity in [0, 1]. */
  intensity?: number;
}

export interface ExternalAudioTrack extends BaseAudioTrack {
  type: 'external';
  /** Relative path to WAV/MP3/OGG audio asset inside the project. */
  src: string;
  /** Optional start offset inside the source audio file in seconds. */
  offsetSec?: number;
  /** Loop external audio across durationSec. */
  loop?: boolean;
  /** Optional speaker label when role === 'voiceover'. */
  speaker?: string;
}

export type AudioTrack = ProceduralAudioTrack | ExternalAudioTrack;

export interface VoiceoverSpeakerSpec {
  /** Logical speaker identifier referenced in scripts (e.g. 'Dispatch', 'Lucia', 'Jason', 'Air1'). */
  name: string;
  /** Gemini TTS prebuilt voice name (e.g. 'Kore', 'Puck', 'Charon', 'Fenrir', 'Aoede'). */
  voice: string;
  /** Optional delivery/style prompt for this character. */
  stylePrompt?: string;
  /** Optional CSS accent color for synchronized subtitles. */
  subtitleColor?: string;
}

export interface VoiceoverLineSpec {
  /** Unique cue identifier (e.g. 'vo_01_dispatch'). */
  id: string;
  /** Global timeline start time in seconds. */
  startSec: number;
  /** Optional latest permissible end time in seconds for zero-bleed verification. */
  maxEndSec?: number;
  /** Optional linked shot id. */
  shotId?: string;
  /** Spoken script text (single-speaker or `Speaker: line` multi-speaker transcript). */
  text: string;
  /** Single-speaker preset or logical speaker name. */
  speaker?: string;
  /** Explicit Gemini prebuilt voice override for single-speaker mode. */
  voice?: string;
  /** Delivery/style annotation for Gemini 3.8 TTS. */
  stylePrompt?: string;
  /** Multi-speaker voice mapping when synthesizing dialogue with multiple speakers. */
  speakers?: VoiceoverSpeakerSpec[];
  /** Relative WAV output path inside the project (defaults to `audio/voiceovers/<id>.wav`). */
  outputPath?: string;
  /** Gain multiplier for the generated ExternalAudioTrack. */
  gain?: number;
  /** Optional custom subtitle text override. */
  subtitleText?: string;
  /** Optional custom subtitle color override. */
  subtitleColor?: string;
}

export interface WavMetadata {
  fileSizeBytes: number;
  /** 1 = PCM, 3 = IEEE float. */
  audioFormat: number;
  numChannels: number;
  sampleRate: number;
  byteRate: number;
  blockAlign: number;
  bitsPerSample: number;
  dataOffset: number;
  dataSizeBytes: number;
  sampleFrames: number;
  durationMs: number;
  durationSec: number;
}

/* -------------------------------------------------------------------------- */
/* Project & Export Contracts                                                 */
/* -------------------------------------------------------------------------- */

export type ExportResolution = '720p' | '1080p';

export type ExportFps = 20 | 24 | 30 | 60;

export interface ExportDimensions {
  width: number;
  height: number;
}

export interface QuadSlotSpec {
  /** Primary corner pill label (e.g. 'RIFE v4.26 (+3 | 20 FPS)'). */
  label: string;
  /** Secondary corner pill sublabel (e.g. '33 frames · 0.62s'). */
  sublabel?: string;
  shotId?: string;
  variantId?: string;
  effectiveFps?: number;
  totalFrames?: number;
  accentColor?: string;
}

export interface ProjectVoiceoverConfig {
  /** Gemini TTS model id (default: 'gemini-3.8-flash-tts'). */
  model?: string;
  speakers?: VoiceoverSpeakerSpec[];
  lines: VoiceoverLineSpec[];
}

export interface ProjectManifest {
  version?: 1;
  id: string;
  title: string;
  description?: string;
  /** Active visual theme id (preferred). */
  theme?: ThemeId;
  /** Backward-compatible alias for `theme`. */
  stylePreset?: ThemeId;
  width: number;
  height: number;
  fps: number;
  defaultVfx?: VfxConfig;
  shots: ProjectShot[];
  audioTracks?: AudioTrack[];
  subtitles?: SubtitleCue[];
  voiceover?: ProjectVoiceoverConfig;
  defaultFrameGen?: FrameGenConfig;
  defaultLipSync?: LipSyncConfig;
}

export interface ShotTimelineEntry {
  shot: ProjectShot;
  shotIndex: number;
  startSec: number;
  endSec: number;
  durationSec: number;
}

export interface ResolvedShotWindow extends ShotTimelineEntry {
  /** Elapsed time inside this shot clamped to [0, durationSec]. */
  localTimeSec: number;
  /** Normalized progress inside this shot clamped to [0, 1]. */
  progress: number;
}

export interface ManifestValidationResult {
  valid: boolean;
  errors: string[];
  manifest?: ProjectManifest;
}
