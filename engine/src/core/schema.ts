import type {
  CameraEasing,
  ContactSheetShot,
  ExportDimensions,
  ExportFps,
  ExportResolution,
  FrameSequenceShot,
  ManifestValidationResult,
  ProceduralCueName,
  ProjectManifest,
  ProjectShot,
  ResolvedShotWindow,
  ShotTimelineEntry,
  ThemeId,
  TransitionType,
  VideoGenMode,
} from './types.js';

export const EXPORT_RESOLUTION_DIMENSIONS: Readonly<Record<ExportResolution, ExportDimensions>> = {
  '720p': { width: 1280, height: 720 },
  '1080p': { width: 1920, height: 1080 },
};

export const SUPPORTED_EXPORT_FPS: readonly ExportFps[] = [20, 24, 30, 60];

export const WAN_DEFAULT_WIDTH = 832;
export const WAN_DEFAULT_HEIGHT = 480;
export const WAN_DEFAULT_FPS = 16;
export const WAN_DEFAULT_FRAMES = 49;
export const WAN_LONG_FRAMES = 81;

export const VIDEO_GEN_MODES: readonly VideoGenMode[] = ['t2v', 'i2v', 's2v'];

export const TRANSITION_TYPES: readonly TransitionType[] = [
  'cut',
  'crossfade',
  'fade-black',
  'flash-white',
  'whip-pan',
  'glitch-cut',
  'iris',
];

export const CAMERA_EASINGS: readonly CameraEasing[] = [
  'linear',
  'easeIn',
  'easeOut',
  'easeInOut',
  'cubicOut',
  'expoOut',
];

export const PROCEDURAL_CUE_NAMES: readonly ProceduralCueName[] = [
  'miami-synthwave-bgm',
  'chase-tension-bgm',
  'v8-engine-rev',
  'police-siren',
  'tire-screech',
  'whoosh-cut',
  'bass-drop',
  'cinematic-drone',
  'anime-impact',
];

const TRANSITION_TYPE_SET = new Set<string>(TRANSITION_TYPES);
const CAMERA_EASING_SET = new Set<string>(CAMERA_EASINGS);
const PROCEDURAL_CUE_SET = new Set<string>(PROCEDURAL_CUE_NAMES);
const AUDIO_ROLE_SET = new Set<string>(['bgm', 'sfx', 'voiceover']);
const VIDEO_GEN_MODE_SET = new Set<string>(VIDEO_GEN_MODES);

function assertNonNegativeInteger(value: number, label: string): void {
  if (!Number.isFinite(value) || !Number.isInteger(value) || value < 0) {
    throw new RangeError(`${label} must be a non-negative integer, received ${String(value)}`);
  }
}

/**
 * Compute the exact total frame count after inserting `inbetweens` (M) neural frames
 * between every adjacent pair of `keyframes` (K):
 *
 *   N = (K - 1) * (M + 1) + 1
 *
 * Boundary handling:
 * - K <= 0 (or non-finite): returns 0
 * - K === 1: returns 1 (no intervals exist to interpolate)
 */
export function computeTotalInterpolatedFrames(keyframes: number, inbetweens: number): number {
  assertNonNegativeInteger(inbetweens, 'inbetweens');
  if (!Number.isFinite(keyframes)) {
    return 0;
  }
  const k = Math.floor(keyframes);
  if (k <= 0) {
    return 0;
  }
  if (k === 1) {
    return 1;
  }
  return (k - 1) * (inbetweens + 1) + 1;
}

/**
 * Compute the effective playback frame rate after inserting M in-between frames per pair:
 *
 *   effectiveFps = sourceFps * (M + 1)
 *
 * Because total intervals scale by the exact same factor (M + 1), shot duration remains
 * strictly invariant across every value of M.
 */
export function computeEffectiveFrameGenFps(sourceFps: number, inbetweens: number): number {
  if (!Number.isFinite(sourceFps) || sourceFps <= 0) {
    throw new RangeError(`sourceFps must be a positive finite number, received ${String(sourceFps)}`);
  }
  assertNonNegativeInteger(inbetweens, 'inbetweens');
  return sourceFps * (inbetweens + 1);
}

/**
 * Compute the exact 0-based integer frame indices where the original K keyframes sit
 * verbatim inside the interpolated sequence:
 *
 *   slots = [0, M + 1, 2 * (M + 1), ..., (K - 1) * (M + 1)]
 *
 * Copying original keyframes verbatim into these exact slots guarantees zero drift
 * and allows SHA-256 verification against the sliced source keyframes.
 */
export function computeKeyframeSlotIndices(keyframes: number, inbetweens: number): number[] {
  assertNonNegativeInteger(inbetweens, 'inbetweens');
  if (!Number.isFinite(keyframes)) {
    return [];
  }
  const k = Math.floor(keyframes);
  if (k <= 0) {
    return [];
  }
  const stride = inbetweens + 1;
  const slots: number[] = new Array<number>(k);
  for (let i = 0; i < k; i++) {
    slots[i] = i * stride;
  }
  return slots;
}

/**
 * Compute the normalized interpolation timesteps strictly inside (0, 1) for each adjacent
 * keyframe pair when inserting M in-between frames:
 *
 *   timesteps = [1 / (M + 1), 2 / (M + 1), ..., M / (M + 1)]
 *
 * For M = 0, returns [].
 */
export function computePairTimesteps(inbetweens: number): number[] {
  assertNonNegativeInteger(inbetweens, 'inbetweens');
  const timesteps: number[] = new Array<number>(inbetweens);
  const denom = inbetweens + 1;
  for (let i = 1; i <= inbetweens; i++) {
    timesteps[i - 1] = i / denom;
  }
  return timesteps;
}

/**
 * Resolve the effective source keyframe count K for a contact_sheet or frame_sequence shot.
 */
export function getShotKeyframeCount(shot: ContactSheetShot | FrameSequenceShot): number {
  if (shot.type === 'contact_sheet') {
    if (shot.grid.cellIndices && shot.grid.cellIndices.length > 0) {
      return shot.grid.cellIndices.length;
    }
    if (shot.grid.frameCount !== undefined) {
      return Math.max(0, Math.floor(shot.grid.frameCount));
    }
    return Math.max(0, Math.floor(shot.grid.cols) * Math.floor(shot.grid.rows));
  }
  if (shot.frameFiles && shot.frameFiles.length > 0) {
    return shot.frameFiles.length;
  }
  return Math.max(0, Math.floor(shot.frameCount));
}

/**
 * Resolve the active ThemeId for a project manifest, honoring `theme` first,
 * then backward-compatible `stylePreset`, defaulting to `'gta-vice'`.
 */
export function resolveProjectThemeId(
  manifest: Pick<ProjectManifest, 'theme' | 'stylePreset'>,
): ThemeId {
  if (manifest.theme && manifest.theme.trim().length > 0) {
    return manifest.theme;
  }
  if (manifest.stylePreset && manifest.stylePreset.trim().length > 0) {
    return manifest.stylePreset;
  }
  return 'gta-vice';
}

/**
 * Compute a shot's exact duration in seconds using documented fencepost mathematics.
 *
 * Fencepost convention for `contact_sheet` and `frame_sequence` shots:
 * - If an explicit positive `shot.durationSec` is provided, it is returned directly.
 * - Otherwise, with K keyframes at `sourceFps` and `loopCount` (default 1):
 *   - For K >= 2, standard forward playback spans K - 1 inter-keyframe intervals per loop:
 *       durationSec = ((K - 1) / sourceFps) * loopCount
 *     This duration is strictly invariant across any RIFE in-between count M because
 *     ((K - 1) * (M + 1)) / (sourceFps * (M + 1)) === (K - 1) / sourceFps.
 *   - For K >= 2 with `pingPong: true`, each loop sweeps forward (K - 1 intervals)
 *     and back (K - 1 intervals) without double-holding the turnaround endpoints:
 *       durationSec = (2 * (K - 1) / sourceFps) * loopCount
 *   - Guard for K === 1: holds the single frame for (1 / sourceFps) * loopCount seconds.
 *   - Guard for K <= 0 or non-positive sourceFps/loopCount: returns 0.
 * - For `title_card` and `parallax_still`: returns `shot.durationSec` clamped to >= 0.
 */
export function computeShotDurationSec(shot: ProjectShot): number {
  if (shot.type === 'title_card' || shot.type === 'parallax_still') {
    return Number.isFinite(shot.durationSec) && shot.durationSec > 0 ? shot.durationSec : 0;
  }

  if (shot.durationSec !== undefined && Number.isFinite(shot.durationSec) && shot.durationSec > 0) {
    return shot.durationSec;
  }

  const k = getShotKeyframeCount(shot);
  const sourceFps = shot.sourceFps;
  const loopCount = shot.loopCount ?? 1;

  if (
    k <= 0 ||
    !Number.isFinite(sourceFps) ||
    sourceFps <= 0 ||
    !Number.isFinite(loopCount) ||
    loopCount <= 0
  ) {
    return 0;
  }

  if (k === 1) {
    return (1 / sourceFps) * loopCount;
  }

  const intervalsPerLoop = shot.pingPong ? 2 * (k - 1) : k - 1;
  return (intervalsPerLoop / sourceFps) * loopCount;
}

/**
 * Compute sequential non-overlapping timeline windows for every shot in the project.
 */
export function computeShotTimeline(manifest: ProjectManifest): ShotTimelineEntry[] {
  const entries: ShotTimelineEntry[] = [];
  let cursor = 0;
  for (let i = 0; i < manifest.shots.length; i++) {
    const shot = manifest.shots[i];
    const durationSec = computeShotDurationSec(shot);
    const startSec = cursor;
    const endSec = cursor + durationSec;
    entries.push({
      shot,
      shotIndex: i,
      startSec,
      endSec,
      durationSec,
    });
    cursor = endSec;
  }
  return entries;
}

/**
 * Compute the total project duration in seconds as the exact sum of shot durations.
 */
export function computeProjectDurationSec(manifest: ProjectManifest): number {
  let total = 0;
  for (const shot of manifest.shots) {
    total += computeShotDurationSec(shot);
  }
  return total;
}

/**
 * Resolve which shot is active at global timeline timestamp `timeSec`.
 *
 * Boundary semantics:
 * - Returns `null` if the project has no positive-duration shots.
 * - `timeSec <= 0` clamps to the first positive-duration shot at `localTimeSec = 0, progress = 0`.
 * - Exact boundary `timeSec === shot[i].endSec` transitions cleanly into the next positive-duration shot.
 * - `timeSec >= totalDurationSec` clamps to the final positive-duration shot at `progress = 1`.
 */
export function resolveShotAtTime(
  manifest: ProjectManifest,
  timeSec: number,
): ResolvedShotWindow | null {
  const timeline = computeShotTimeline(manifest);
  const playable = timeline.filter((entry) => entry.durationSec > 0);
  if (playable.length === 0) {
    return null;
  }

  const totalDuration = playable[playable.length - 1].endSec;
  const clampedTime = Number.isFinite(timeSec)
    ? Math.max(0, Math.min(timeSec, totalDuration))
    : 0;

  for (let i = 0; i < playable.length; i++) {
    const entry = playable[i];
    const isLast = i === playable.length - 1;
    if (clampedTime < entry.endSec || isLast) {
      const atExactEnd = isLast && clampedTime >= entry.endSec;
      const localTimeSec = atExactEnd
        ? entry.durationSec
        : Math.max(0, Math.min(entry.durationSec, clampedTime - entry.startSec));
      const progress = atExactEnd ? 1 : Math.max(0, Math.min(1, localTimeSec / entry.durationSec));
      return {
        ...entry,
        localTimeSec,
        progress,
      };
    }
  }

  return null;
}

/**
 * Map a shot-local timestamp into a 0-based frame index in `[0, totalFrames - 1]`.
 *
 * Fencepost alignment:
 * - Uses `Math.round(phase * (totalFrames - 1))` so that at native or integer-multiple
 *   sampling rates (e.g., 20 FPS on M=3 / 33 frames over 1.6s, or 30 FPS on M=5 / 49 frames
 *   over 1.6s), every frame `0 .. N - 1` hits its exact slot with zero floating-point drops
 *   or duplicate holds.
 * - Supports `loopCount >= 1` and `pingPong` turnaround without double-holding endpoints.
 * - At exact end `localTimeSec >= durationSec` on an integer loop count:
 *   - `pingPong = false`: lands cleanly on `totalFrames - 1`.
 *   - `pingPong = true`: returns cleanly to `0`.
 */
export function mapTimeToFrameIndex(
  localTimeSec: number,
  durationSec: number,
  totalFrames: number,
  pingPong = false,
  loopCount = 1,
): number {
  const n = Math.floor(totalFrames);
  if (!Number.isFinite(n) || n <= 1) {
    return 0;
  }
  if (!Number.isFinite(durationSec) || durationSec <= 0 || !Number.isFinite(localTimeSec)) {
    return 0;
  }

  const loops = Number.isFinite(loopCount) && loopCount > 0 ? loopCount : 1;
  const clampedTime = Math.max(0, Math.min(localTimeSec, durationSec));
  const u = clampedTime / durationSec;

  let cycleU: number;
  if (u >= 1) {
    if (Number.isInteger(loops)) {
      cycleU = 1;
    } else {
      const frac = loops - Math.floor(loops);
      cycleU = frac > 0 ? frac : 1;
    }
  } else {
    const scaled = (clampedTime * loops) / durationSec;
    const nearestInt = Math.round(scaled);
    if (nearestInt >= 1 && nearestInt < loops && Math.abs(scaled - nearestInt) <= 1e-12) {
      cycleU = 0;
    } else {
      cycleU = scaled - Math.floor(scaled);
    }
  }

  const phase = pingPong
    ? cycleU <= 0.5
      ? cycleU * 2
      : (1 - cycleU) * 2
    : cycleU;

  const rawIndex = Math.round(phase * (n - 1));
  return Math.max(0, Math.min(n - 1, rawIndex));
}

/* -------------------------------------------------------------------------- */
/* VideoGen (Wan 2.2) Geometry & Frame Count Helpers                          */
/* -------------------------------------------------------------------------- */

/**
 * Returns true if `frames` satisfies the Wan 2.2 temporal VAE constraint:
 * an integer `>= 5` of the form `4k + 1` (e.g. 5, 9, 13, ..., 49, 81).
 */
export function isValidWanFrameCount(frames: number): boolean {
  return Number.isInteger(frames) && frames >= 5 && (frames - 1) % 4 === 0;
}

/**
 * Snaps any positive integer (or numeric input) to the nearest valid Wan 2.2
 * `4k + 1` frame count (`>= 5`, e.g. 49 for 3.0s @ 16 FPS or 81 for 5.0s @ 16 FPS).
 */
export function normalizeWanFrameCount(frames: number): number {
  if (!Number.isFinite(frames) || frames <= 5) {
    return 5;
  }
  const k = Math.max(1, Math.round((frames - 1) / 4));
  return 4 * k + 1;
}

/**
 * Returns true if a video diffusion dimension is an integer multiple of 16 in [256, 2048].
 */
export function isValidVideoGenDimension(px: number): boolean {
  return Number.isInteger(px) && px >= 256 && px <= 2048 && px % 16 === 0;
}

/* -------------------------------------------------------------------------- */
/* Project Manifest Validation                                                */
/* -------------------------------------------------------------------------- */

function isPlainObject(value: unknown): value is Record<string, unknown> {
  return typeof value === 'object' && value !== null && !Array.isArray(value);
}

function isNonEmptyString(value: unknown): value is string {
  return typeof value === 'string' && value.trim().length > 0;
}

function isPositiveFinite(value: unknown): value is number {
  return typeof value === 'number' && Number.isFinite(value) && value > 0;
}

function isNonNegativeFinite(value: unknown): value is number {
  return typeof value === 'number' && Number.isFinite(value) && value >= 0;
}

function isPositiveInteger(value: unknown): value is number {
  return typeof value === 'number' && Number.isInteger(value) && value > 0;
}

function isNonNegativeInteger(value: unknown): value is number {
  return typeof value === 'number' && Number.isInteger(value) && value >= 0;
}

function validateNumberInRange(
  value: unknown,
  min: number,
  max: number,
  path: string,
  errors: string[],
): void {
  if (typeof value !== 'number' || !Number.isFinite(value) || value < min || value > max) {
    errors.push(`${path}: must be a finite number in [${min}, ${max}]`);
  }
}

function validateTransition(value: unknown, path: string, errors: string[]): void {
  if (!isPlainObject(value)) {
    errors.push(`${path}: must be an object`);
    return;
  }
  if (typeof value.type !== 'string' || !TRANSITION_TYPE_SET.has(value.type)) {
    errors.push(`${path}.type: must be one of ${TRANSITION_TYPES.join(', ')}`);
  }
  if (!isNonNegativeFinite(value.durationSec)) {
    errors.push(`${path}.durationSec: must be a non-negative finite number`);
  }
}

function validateVfx(value: unknown, path: string, errors: string[]): void {
  if (!isPlainObject(value)) {
    errors.push(`${path}: must be an object`);
    return;
  }
  const unitFields = [
    'bloom',
    'grain',
    'vignette',
    'sirenLightLeak',
    'casSharpen',
    'filmicToneMap',
    'halation',
  ] as const;
  for (const field of unitFields) {
    if (value[field] !== undefined) {
      validateNumberInRange(value[field], 0, 1, `${path}.${field}`, errors);
    }
  }
  if (value.chromaticAberrationPx !== undefined && !isNonNegativeFinite(value.chromaticAberrationPx)) {
    errors.push(`${path}.chromaticAberrationPx: must be a non-negative finite number`);
  }
  if (value.sirenFreqHz !== undefined && !isPositiveFinite(value.sirenFreqHz)) {
    errors.push(`${path}.sirenFreqHz: must be a positive finite number`);
  }
  if (value.letterboxRatio !== undefined) {
    validateNumberInRange(value.letterboxRatio, 0, 0.45, `${path}.letterboxRatio`, errors);
  }
  if (value.colorFilterCss !== undefined && typeof value.colorFilterCss !== 'string') {
    errors.push(`${path}.colorFilterCss: must be a string`);
  }
}

function validateHud(value: unknown, path: string, errors: string[]): void {
  if (!isPlainObject(value)) {
    errors.push(`${path}: must be an object`);
    return;
  }
  if (typeof value.enabled !== 'boolean') {
    errors.push(`${path}.enabled: must be a boolean`);
  }
  if (value.style !== undefined && !isNonEmptyString(value.style)) {
    errors.push(`${path}.style: must be a non-empty string`);
  }
  if (value.wantedStars !== undefined) {
    validateNumberInRange(value.wantedStars, 0, 6, `${path}.wantedStars`, errors);
  }
  if (value.health !== undefined) {
    validateNumberInRange(value.health, 0, 1, `${path}.health`, errors);
  }
  if (value.armor !== undefined) {
    validateNumberInRange(value.armor, 0, 1, `${path}.armor`, errors);
  }
  if (value.speedStartMph !== undefined && !isNonNegativeFinite(value.speedStartMph)) {
    errors.push(`${path}.speedStartMph: must be a non-negative finite number`);
  }
  if (value.speedEndMph !== undefined && !isNonNegativeFinite(value.speedEndMph)) {
    errors.push(`${path}.speedEndMph: must be a non-negative finite number`);
  }
}

function validateCamera(value: unknown, path: string, errors: string[]): void {
  if (!isPlainObject(value)) {
    errors.push(`${path}: must be an object`);
    return;
  }
  const finiteFields = [
    'zoomStart',
    'zoomEnd',
    'panXStart',
    'panXEnd',
    'panYStart',
    'panYEnd',
    'tiltStartDeg',
    'tiltEndDeg',
    'shakeSeed',
  ] as const;
  for (const field of finiteFields) {
    if (value[field] !== undefined && (typeof value[field] !== 'number' || !Number.isFinite(value[field]))) {
      errors.push(`${path}.${field}: must be a finite number`);
    }
  }
  if (value.zoomStart !== undefined && (!isPositiveFinite(value.zoomStart))) {
    errors.push(`${path}.zoomStart: must be > 0`);
  }
  if (value.zoomEnd !== undefined && (!isPositiveFinite(value.zoomEnd))) {
    errors.push(`${path}.zoomEnd: must be > 0`);
  }
  if (value.shakePx !== undefined && !isNonNegativeFinite(value.shakePx)) {
    errors.push(`${path}.shakePx: must be a non-negative finite number`);
  }
  if (value.shakeFreqHz !== undefined && !isPositiveFinite(value.shakeFreqHz)) {
    errors.push(`${path}.shakeFreqHz: must be a positive finite number`);
  }
  if (value.easing !== undefined && (typeof value.easing !== 'string' || !CAMERA_EASING_SET.has(value.easing))) {
    errors.push(`${path}.easing: must be one of ${CAMERA_EASINGS.join(', ')}`);
  }
  if (value.speedRamp !== undefined) {
    if (!Array.isArray(value.speedRamp) || value.speedRamp.length === 0) {
      errors.push(`${path}.speedRamp: must be a non-empty array`);
    } else {
      let prevT = -Infinity;
      for (let i = 0; i < value.speedRamp.length; i++) {
        const pt = value.speedRamp[i];
        const ptPath = `${path}.speedRamp[${i}]`;
        if (!isPlainObject(pt)) {
          errors.push(`${ptPath}: must be an object`);
          continue;
        }
        validateNumberInRange(pt.t, 0, 1, `${ptPath}.t`, errors);
        if (typeof pt.t === 'number' && Number.isFinite(pt.t)) {
          if (pt.t < prevT) {
            errors.push(`${ptPath}.t: must be non-decreasing`);
          }
          prevT = pt.t;
        }
        if (!isPositiveFinite(pt.speed)) {
          errors.push(`${ptPath}.speed: must be a positive finite number`);
        }
      }
    }
  }
}

function validateFrameGen(value: unknown, path: string, errors: string[]): void {
  if (!isPlainObject(value)) {
    errors.push(`${path}: must be an object`);
    return;
  }
  if (value.enabled !== undefined && typeof value.enabled !== 'boolean') {
    errors.push(`${path}.enabled: must be a boolean`);
  }
  if (value.backend !== undefined && !isNonEmptyString(value.backend)) {
    errors.push(`${path}.backend: must be a non-empty string`);
  }
  if (!isNonEmptyString(value.model)) {
    errors.push(`${path}.model: must be a non-empty string`);
  }
  if (!isNonNegativeInteger(value.inbetweens)) {
    errors.push(`${path}.inbetweens: must be a non-negative integer`);
  }
  if (value.uhd !== undefined && typeof value.uhd !== 'boolean') {
    errors.push(`${path}.uhd: must be a boolean`);
  }
  if (value.ttaSpatial !== undefined && typeof value.ttaSpatial !== 'boolean') {
    errors.push(`${path}.ttaSpatial: must be a boolean`);
  }
  if (value.ttaTemporal !== undefined && typeof value.ttaTemporal !== 'boolean') {
    errors.push(`${path}.ttaTemporal: must be a boolean`);
  }
  if (value.gpuId !== undefined && (!Number.isInteger(value.gpuId) || (value.gpuId as number) < -1)) {
    errors.push(`${path}.gpuId: must be an integer >= -1`);
  }
  if (value.upscale !== undefined) {
    const up = value.upscale;
    const upPath = `${path}.upscale`;
    if (!isPlainObject(up)) {
      errors.push(`${upPath}: must be an object`);
    } else {
      if (typeof up.enabled !== 'boolean') {
        errors.push(`${upPath}.enabled: must be a boolean`);
      }
      if (up.scale !== 2 && up.scale !== 4) {
        errors.push(`${upPath}.scale: must be 2 or 4`);
      }
      if (up.stage !== 'pre' && up.stage !== 'post') {
        errors.push(`${upPath}.stage: must be 'pre' or 'post'`);
      }
      if (up.model !== undefined && !isNonEmptyString(up.model)) {
        errors.push(`${upPath}.model: must be a non-empty string`);
      }
      if (up.tileSize !== undefined && !isNonNegativeInteger(up.tileSize)) {
        errors.push(`${upPath}.tileSize: must be a non-negative integer`);
      }
      if (up.gpuId !== undefined && (!Number.isInteger(up.gpuId) || (up.gpuId as number) < -1)) {
        errors.push(`${upPath}.gpuId: must be an integer >= -1`);
      }
      if (up.tta !== undefined && typeof up.tta !== 'boolean') {
        errors.push(`${upPath}.tta: must be a boolean`);
      }
    }
  }
}

function validateVideoGen(value: unknown, path: string, errors: string[]): void {
  if (!isPlainObject(value)) {
    errors.push(`${path}: must be an object`);
    return;
  }
  if (value.enabled !== undefined && typeof value.enabled !== 'boolean') {
    errors.push(`${path}.enabled: must be a boolean`);
  }
  if (value.backend !== undefined && !isNonEmptyString(value.backend)) {
    errors.push(`${path}.backend: must be a non-empty string`);
  }
  if (typeof value.mode !== 'string' || !VIDEO_GEN_MODE_SET.has(value.mode)) {
    errors.push(`${path}.mode: must be one of ${VIDEO_GEN_MODES.join(', ')}`);
  }
  if (value.model !== undefined && !isNonEmptyString(value.model)) {
    errors.push(`${path}.model: must be a non-empty string`);
  }
  if (!isNonEmptyString(value.prompt)) {
    errors.push(`${path}.prompt: must be a non-empty string`);
  }
  if (value.negativePrompt !== undefined && typeof value.negativePrompt !== 'string') {
    errors.push(`${path}.negativePrompt: must be a string`);
  }
  if (value.mode === 'i2v' || value.mode === 's2v') {
    if (!isNonEmptyString(value.inputImage)) {
      errors.push(`${path}.inputImage: must be a non-empty string when mode is '${value.mode}'`);
    }
  } else if (value.inputImage !== undefined && !isNonEmptyString(value.inputImage)) {
    errors.push(`${path}.inputImage: must be a non-empty string`);
  }
  if (value.endImage !== undefined && !isNonEmptyString(value.endImage)) {
    errors.push(`${path}.endImage: must be a non-empty string`);
  }
  if (value.mode === 's2v') {
    if (!isNonEmptyString(value.inputAudio)) {
      errors.push(`${path}.inputAudio: must be a non-empty string when mode is 's2v'`);
    }
  } else if (value.inputAudio !== undefined && !isNonEmptyString(value.inputAudio)) {
    errors.push(`${path}.inputAudio: must be a non-empty string`);
  }
  if (typeof value.width !== 'number' || !isValidVideoGenDimension(value.width)) {
    errors.push(`${path}.width: must be an integer divisible by 16 in [256, 2048]`);
  }
  if (typeof value.height !== 'number' || !isValidVideoGenDimension(value.height)) {
    errors.push(`${path}.height: must be an integer divisible by 16 in [256, 2048]`);
  }
  if (typeof value.frames !== 'number' || !isValidWanFrameCount(value.frames)) {
    errors.push(`${path}.frames: must be an integer >= 5 matching 4k + 1`);
  }
  if (value.fps !== undefined && !isPositiveFinite(value.fps)) {
    errors.push(`${path}.fps: must be a positive finite number`);
  }
  if (value.steps !== undefined && !isPositiveInteger(value.steps)) {
    errors.push(`${path}.steps: must be a positive integer`);
  }
  if (value.cfg !== undefined && !isNonNegativeFinite(value.cfg)) {
    errors.push(`${path}.cfg: must be a non-negative finite number`);
  }
  if (value.shift !== undefined && !isNonNegativeFinite(value.shift)) {
    errors.push(`${path}.shift: must be a non-negative finite number`);
  }
  if (
    value.seed !== undefined &&
    (typeof value.seed !== 'number' || !Number.isFinite(value.seed))
  ) {
    errors.push(`${path}.seed: must be a finite number`);
  }
  if (value.useLightningLora !== undefined && typeof value.useLightningLora !== 'boolean') {
    errors.push(`${path}.useLightningLora: must be a boolean`);
  }
  if (value.tiledVae !== undefined && typeof value.tiledVae !== 'boolean') {
    errors.push(`${path}.tiledVae: must be a boolean`);
  }
  if (value.outputDir !== undefined && !isNonEmptyString(value.outputDir)) {
    errors.push(`${path}.outputDir: must be a non-empty string`);
  }
}

function validateLipSync(value: unknown, path: string, errors: string[]): void {
  if (!isPlainObject(value)) {
    errors.push(`${path}: must be an object`);
    return;
  }
  if (typeof value.enabled !== 'boolean') {
    errors.push(`${path}.enabled: must be a boolean`);
  }
  if (!isNonEmptyString(value.backend)) {
    errors.push(`${path}.backend: must be a non-empty string`);
  }
  if (value.audioTrackId !== undefined && !isNonEmptyString(value.audioTrackId)) {
    errors.push(`${path}.audioTrackId: must be a non-empty string`);
  }
  if (value.inferenceSteps !== undefined && !isPositiveInteger(value.inferenceSteps)) {
    errors.push(`${path}.inferenceSteps: must be a positive integer`);
  }
  if (value.guidanceScale !== undefined && !isNonNegativeFinite(value.guidanceScale)) {
    errors.push(`${path}.guidanceScale: must be a non-negative finite number`);
  }
  if (value.padPx !== undefined && !isNonNegativeFinite(value.padPx)) {
    errors.push(`${path}.padPx: must be a non-negative finite number`);
  }
}

function validateGrid(value: unknown, path: string, errors: string[]): void {
  if (!isPlainObject(value)) {
    errors.push(`${path}: must be an object`);
    return;
  }
  const colsValid = isPositiveInteger(value.cols);
  const rowsValid = isPositiveInteger(value.rows);
  if (!colsValid) {
    errors.push(`${path}.cols: must be a positive integer`);
  }
  if (!rowsValid) {
    errors.push(`${path}.rows: must be a positive integer`);
  }
  const maxCells = colsValid && rowsValid ? (value.cols as number) * (value.rows as number) : 0;

  if (
    value.readingOrder !== undefined &&
    value.readingOrder !== 'row-major' &&
    value.readingOrder !== 'col-major'
  ) {
    errors.push(`${path}.readingOrder: must be 'row-major' or 'col-major'`);
  }
  if (value.frameCount !== undefined) {
    if (!isPositiveInteger(value.frameCount) || (maxCells > 0 && value.frameCount > maxCells)) {
      errors.push(`${path}.frameCount: must be an integer in [1, cols * rows]`);
    }
  }
  if (value.cellIndices !== undefined) {
    if (!Array.isArray(value.cellIndices) || value.cellIndices.length === 0) {
      errors.push(`${path}.cellIndices: must be a non-empty array of valid 0-based cell indices`);
    } else {
      for (let i = 0; i < value.cellIndices.length; i++) {
        const idx = value.cellIndices[i];
        if (!isNonNegativeInteger(idx) || (maxCells > 0 && idx >= maxCells)) {
          errors.push(`${path}.cellIndices[${i}]: must be an integer in [0, cols * rows - 1]`);
        }
      }
    }
  }

  const nonNegPxFields = [
    'marginLeft',
    'marginRight',
    'marginTop',
    'marginBottom',
    'gutterX',
    'gutterY',
    'insetPx',
  ] as const;
  for (const field of nonNegPxFields) {
    if (value[field] !== undefined && !isNonNegativeFinite(value[field])) {
      errors.push(`${path}.${field}: must be a non-negative finite number`);
    }
  }
  if (value.disableAutoDetect !== undefined && typeof value.disableAutoDetect !== 'boolean') {
    errors.push(`${path}.disableAutoDetect: must be a boolean`);
  }
}

/**
 * Strictly validate an untrusted JSON object against the frozen ProjectManifest contract.
 */
export function validateProjectManifest(input: unknown): ManifestValidationResult {
  const errors: string[] = [];

  if (!isPlainObject(input)) {
    return { valid: false, errors: ['manifest: must be a JSON object'] };
  }

  if (input.version !== undefined && input.version !== 1) {
    errors.push('version: must be 1 if specified');
  }
  if (!isNonEmptyString(input.id)) {
    errors.push('id: must be a non-empty string');
  }
  if (!isNonEmptyString(input.title)) {
    errors.push('title: must be a non-empty string');
  }
  if (input.description !== undefined && typeof input.description !== 'string') {
    errors.push('description: must be a string');
  }
  if (input.theme !== undefined && !isNonEmptyString(input.theme)) {
    errors.push('theme: must be a non-empty string');
  }
  if (input.stylePreset !== undefined && !isNonEmptyString(input.stylePreset)) {
    errors.push('stylePreset: must be a non-empty string');
  }
  if (!isPositiveInteger(input.width) || input.width < 16) {
    errors.push('width: must be an integer >= 16');
  }
  if (!isPositiveInteger(input.height) || input.height < 16) {
    errors.push('height: must be an integer >= 16');
  }
  if (!isPositiveFinite(input.fps) || input.fps > 240) {
    errors.push('fps: must be a finite number in (0, 240]');
  }
  if (input.defaultVfx !== undefined) {
    validateVfx(input.defaultVfx, 'defaultVfx', errors);
  }
  if (input.defaultFrameGen !== undefined) {
    validateFrameGen(input.defaultFrameGen, 'defaultFrameGen', errors);
  }
  if (input.defaultLipSync !== undefined) {
    validateLipSync(input.defaultLipSync, 'defaultLipSync', errors);
  }

  // Validate shots
  if (!Array.isArray(input.shots) || input.shots.length === 0) {
    errors.push('shots: must be a non-empty array');
  } else {
    const seenShotIds = new Set<string>();
    for (let i = 0; i < input.shots.length; i++) {
      const shot = input.shots[i];
      const shotPath = `shots[${i}]`;
      if (!isPlainObject(shot)) {
        errors.push(`${shotPath}: must be an object`);
        continue;
      }

      if (!isNonEmptyString(shot.id)) {
        errors.push(`${shotPath}.id: must be a non-empty string`);
      } else if (seenShotIds.has(shot.id)) {
        errors.push(`${shotPath}.id: duplicate shot id "${shot.id}"`);
      } else {
        seenShotIds.add(shot.id);
      }

      if (shot.transitionIn !== undefined) {
        validateTransition(shot.transitionIn, `${shotPath}.transitionIn`, errors);
      }
      if (shot.transitionOut !== undefined) {
        validateTransition(shot.transitionOut, `${shotPath}.transitionOut`, errors);
      }
      if (shot.vfx !== undefined) {
        validateVfx(shot.vfx, `${shotPath}.vfx`, errors);
      }
      if (shot.hud !== undefined) {
        validateHud(shot.hud, `${shotPath}.hud`, errors);
      }

      switch (shot.type) {
        case 'title_card': {
          if (!isPositiveFinite(shot.durationSec)) {
            errors.push(`${shotPath}.durationSec: must be a positive finite number`);
          }
          if (!isNonEmptyString(shot.title)) {
            errors.push(`${shotPath}.title: must be a non-empty string`);
          }
          break;
        }
        case 'parallax_still': {
          if (!isNonEmptyString(shot.src)) {
            errors.push(`${shotPath}.src: must be a non-empty string`);
          }
          if (!isPositiveFinite(shot.durationSec)) {
            errors.push(`${shotPath}.durationSec: must be a positive finite number`);
          }
          if (shot.camera !== undefined) {
            validateCamera(shot.camera, `${shotPath}.camera`, errors);
          }
          break;
        }
        case 'contact_sheet': {
          if (!isNonEmptyString(shot.src)) {
            errors.push(`${shotPath}.src: must be a non-empty string`);
          }
          validateGrid(shot.grid, `${shotPath}.grid`, errors);
          if (!isPositiveFinite(shot.sourceFps)) {
            errors.push(`${shotPath}.sourceFps: must be a positive finite number`);
          }
          if (shot.durationSec !== undefined && !isPositiveFinite(shot.durationSec)) {
            errors.push(`${shotPath}.durationSec: must be a positive finite number`);
          }
          if (shot.loopCount !== undefined && !isPositiveFinite(shot.loopCount)) {
            errors.push(`${shotPath}.loopCount: must be a positive finite number`);
          }
          if (shot.pingPong !== undefined && typeof shot.pingPong !== 'boolean') {
            errors.push(`${shotPath}.pingPong: must be a boolean`);
          }
          if (shot.camera !== undefined) {
            validateCamera(shot.camera, `${shotPath}.camera`, errors);
          }
          if (shot.frameGen !== undefined) {
            validateFrameGen(shot.frameGen, `${shotPath}.frameGen`, errors);
          }
          break;
        }
        case 'frame_sequence': {
          if (!isNonEmptyString(shot.framesDir)) {
            errors.push(`${shotPath}.framesDir: must be a non-empty string`);
          }
          if (!isPositiveInteger(shot.frameCount)) {
            errors.push(`${shotPath}.frameCount: must be a positive integer`);
          }
          if (shot.frameFiles !== undefined) {
            if (
              !Array.isArray(shot.frameFiles) ||
              shot.frameFiles.length === 0 ||
              !shot.frameFiles.every((f) => isNonEmptyString(f))
            ) {
              errors.push(`${shotPath}.frameFiles: must be a non-empty array of non-empty strings`);
            }
          }
          if (!isPositiveFinite(shot.sourceFps)) {
            errors.push(`${shotPath}.sourceFps: must be a positive finite number`);
          }
          if (shot.durationSec !== undefined && !isPositiveFinite(shot.durationSec)) {
            errors.push(`${shotPath}.durationSec: must be a positive finite number`);
          }
          if (shot.loopCount !== undefined && !isPositiveFinite(shot.loopCount)) {
            errors.push(`${shotPath}.loopCount: must be a positive finite number`);
          }
          if (shot.pingPong !== undefined && typeof shot.pingPong !== 'boolean') {
            errors.push(`${shotPath}.pingPong: must be a boolean`);
          }
          if (shot.camera !== undefined) {
            validateCamera(shot.camera, `${shotPath}.camera`, errors);
          }
          if (shot.frameGen !== undefined) {
            validateFrameGen(shot.frameGen, `${shotPath}.frameGen`, errors);
          }
          if (shot.videoGen !== undefined) {
            validateVideoGen(shot.videoGen, `${shotPath}.videoGen`, errors);
          }
          if (shot.lipSync !== undefined) {
            validateLipSync(shot.lipSync, `${shotPath}.lipSync`, errors);
          }
          break;
        }
        default: {
          errors.push(
            `${shotPath}.type: must be one of 'title_card', 'parallax_still', 'contact_sheet', 'frame_sequence'`,
          );
          break;
        }
      }
    }
  }

  // Validate audioTracks
  if (input.audioTracks !== undefined) {
    if (!Array.isArray(input.audioTracks)) {
      errors.push('audioTracks: must be an array');
    } else {
      const seenTrackIds = new Set<string>();
      for (let i = 0; i < input.audioTracks.length; i++) {
        const track = input.audioTracks[i];
        const trackPath = `audioTracks[${i}]`;
        if (!isPlainObject(track)) {
          errors.push(`${trackPath}: must be an object`);
          continue;
        }
        if (!isNonEmptyString(track.id)) {
          errors.push(`${trackPath}.id: must be a non-empty string`);
        } else if (seenTrackIds.has(track.id)) {
          errors.push(`${trackPath}.id: duplicate audio track id "${track.id}"`);
        } else {
          seenTrackIds.add(track.id);
        }
        if (typeof track.role !== 'string' || !AUDIO_ROLE_SET.has(track.role)) {
          errors.push(`${trackPath}.role: must be one of 'bgm', 'sfx', 'voiceover'`);
        }
        if (!isNonNegativeFinite(track.startSec)) {
          errors.push(`${trackPath}.startSec: must be a non-negative finite number`);
        }
        if (track.gain !== undefined && !isNonNegativeFinite(track.gain)) {
          errors.push(`${trackPath}.gain: must be a non-negative finite number`);
        }
        if (track.fadeInSec !== undefined && !isNonNegativeFinite(track.fadeInSec)) {
          errors.push(`${trackPath}.fadeInSec: must be a non-negative finite number`);
        }
        if (track.fadeOutSec !== undefined && !isNonNegativeFinite(track.fadeOutSec)) {
          errors.push(`${trackPath}.fadeOutSec: must be a non-negative finite number`);
        }
        if (track.duckGain !== undefined) {
          validateNumberInRange(track.duckGain, 0, 1, `${trackPath}.duckGain`, errors);
        }

        if (track.type === 'procedural') {
          if (typeof track.cue !== 'string' || !PROCEDURAL_CUE_SET.has(track.cue)) {
            errors.push(`${trackPath}.cue: must be one of ${PROCEDURAL_CUE_NAMES.join(', ')}`);
          }
          if (!isPositiveFinite(track.durationSec)) {
            errors.push(`${trackPath}.durationSec: must be a positive finite number`);
          }
          if (track.intensity !== undefined) {
            validateNumberInRange(track.intensity, 0, 1, `${trackPath}.intensity`, errors);
          }
        } else if (track.type === 'external') {
          if (!isNonEmptyString(track.src)) {
            errors.push(`${trackPath}.src: must be a non-empty string`);
          }
          if (track.durationSec !== undefined && !isPositiveFinite(track.durationSec)) {
            errors.push(`${trackPath}.durationSec: must be a positive finite number`);
          }
          if (track.offsetSec !== undefined && !isNonNegativeFinite(track.offsetSec)) {
            errors.push(`${trackPath}.offsetSec: must be a non-negative finite number`);
          }
        } else {
          errors.push(`${trackPath}.type: must be 'procedural' or 'external'`);
        }
      }
    }
  }

  // Validate subtitles
  if (input.subtitles !== undefined) {
    if (!Array.isArray(input.subtitles)) {
      errors.push('subtitles: must be an array');
    } else {
      for (let i = 0; i < input.subtitles.length; i++) {
        const cue = input.subtitles[i];
        const cuePath = `subtitles[${i}]`;
        if (!isPlainObject(cue)) {
          errors.push(`${cuePath}: must be an object`);
          continue;
        }
        if (!isNonEmptyString(cue.id)) {
          errors.push(`${cuePath}.id: must be a non-empty string`);
        }
        if (!isNonEmptyString(cue.text)) {
          errors.push(`${cuePath}.text: must be a non-empty string`);
        }
        if (!isNonNegativeFinite(cue.startSec)) {
          errors.push(`${cuePath}.startSec: must be a non-negative finite number`);
        }
        if (!isPositiveFinite(cue.endSec)) {
          errors.push(`${cuePath}.endSec: must be a positive finite number`);
        } else if (isNonNegativeFinite(cue.startSec) && cue.endSec <= cue.startSec) {
          errors.push(`${cuePath}.endSec: must be strictly greater than startSec`);
        }
      }
    }
  }

  // Validate voiceover script config
  if (input.voiceover !== undefined) {
    const vo = input.voiceover;
    if (!isPlainObject(vo)) {
      errors.push('voiceover: must be an object');
    } else {
      if (vo.model !== undefined && !isNonEmptyString(vo.model)) {
        errors.push('voiceover.model: must be a non-empty string');
      }
      if (vo.speakers !== undefined) {
        if (!Array.isArray(vo.speakers)) {
          errors.push('voiceover.speakers: must be an array');
        } else {
          for (let i = 0; i < vo.speakers.length; i++) {
            const sp = vo.speakers[i];
            if (!isPlainObject(sp) || !isNonEmptyString(sp.name) || !isNonEmptyString(sp.voice)) {
              errors.push(`voiceover.speakers[${i}]: must have non-empty name and voice strings`);
            }
          }
        }
      }
      if (!Array.isArray(vo.lines)) {
        errors.push('voiceover.lines: must be an array');
      } else {
        const seenLineIds = new Set<string>();
        for (let i = 0; i < vo.lines.length; i++) {
          const line = vo.lines[i];
          const linePath = `voiceover.lines[${i}]`;
          if (!isPlainObject(line)) {
            errors.push(`${linePath}: must be an object`);
            continue;
          }
          if (!isNonEmptyString(line.id)) {
            errors.push(`${linePath}.id: must be a non-empty string`);
          } else if (seenLineIds.has(line.id)) {
            errors.push(`${linePath}.id: duplicate voiceover line id "${line.id}"`);
          } else {
            seenLineIds.add(line.id);
          }
          if (!isNonNegativeFinite(line.startSec)) {
            errors.push(`${linePath}.startSec: must be a non-negative finite number`);
          }
          if (
            line.maxEndSec !== undefined &&
            (!isPositiveFinite(line.maxEndSec) ||
              (isNonNegativeFinite(line.startSec) && line.maxEndSec <= line.startSec))
          ) {
            errors.push(`${linePath}.maxEndSec: must be a finite number strictly greater than startSec`);
          }
          if (!isNonEmptyString(line.text)) {
            errors.push(`${linePath}.text: must be a non-empty string`);
          }
          if (line.gain !== undefined && !isNonNegativeFinite(line.gain)) {
            errors.push(`${linePath}.gain: must be a non-negative finite number`);
          }
          if (line.speakers !== undefined) {
            if (!Array.isArray(line.speakers) || line.speakers.length === 0) {
              errors.push(`${linePath}.speakers: must be a non-empty array`);
            } else {
              for (let j = 0; j < line.speakers.length; j++) {
                const sp = line.speakers[j];
                if (!isPlainObject(sp) || !isNonEmptyString(sp.name) || !isNonEmptyString(sp.voice)) {
                  errors.push(`${linePath}.speakers[${j}]: must have non-empty name and voice strings`);
                }
              }
            }
          }
        }
      }
    }
  }

  if (errors.length > 0) {
    return { valid: false, errors };
  }

  return {
    valid: true,
    errors: [],
    manifest: input as unknown as ProjectManifest,
  };
}
