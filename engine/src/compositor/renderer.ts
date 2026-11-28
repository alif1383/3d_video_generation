import {
  computeShotTimeline,
  mapTimeToFrameIndex,
  resolveProjectThemeId,
  resolveShotAtTime,
} from '../core/schema.js';
import type {
  Canvas2DContext,
  ContactSheetShot,
  FrameSequenceShot,
  ProjectManifest,
  ProjectShot,
  Rect,
  ResolvedShotWindow,
  ShotTimelineEntry,
  SubtitleCue,
  ThemeId,
  ThemePlugin,
  TransitionSpec,
  TransitionType,
} from '../core/types.js';
import {
  applyCameraTransform,
  clamp01,
  evaluateCameraTransform,
  evaluateEasing,
  remapSpeedRampProgress,
  type CameraTransform,
} from './camera.js';
import { renderSubtitles, type SubtitleRenderOptions } from './subtitles.js';
import {
  applyCasToCanvas,
  applyVfxOverlay,
  mergeVfxConfigs,
  type ExtendedVfxConfig,
} from './vfx.js';

export type FrameSourceImage = CanvasImageSource;

export interface LoadedShotFrames {
  /** Preloaded GPU neural-interpolated frames (preferred when available). */
  neuralFrames?: readonly FrameSourceImage[];
  /** Preloaded raw sliced keyframes (fallback when neural frames are unavailable or disabled). */
  rawKeyframes?: readonly FrameSourceImage[];
  /** Still image for `parallax_still` or optional background for `title_card`. */
  stillImage?: FrameSourceImage | null;
  /** Optional named FrameGen variant frame arrays keyed by `variantId`. */
  variants?: Readonly<Record<string, readonly FrameSourceImage[]>>;
}

export type ShotAssetMap = Readonly<Record<string, LoadedShotFrames | undefined>>;

export interface OffscreenCanvasLike {
  width: number;
  height: number;
  getContext(type: '2d'): Canvas2DContext | null;
}

export interface RenderProjectFrameOptions {
  /** Project manifest describing shots, timeline, VFX, subtitles, and theme. */
  manifest: ProjectManifest;
  /** Dependency-injected theme resolver (keeps compositor decoupled from `src/themes/`). */
  resolveTheme: (id: ThemeId) => ThemePlugin;
  /** Optional live theme override. */
  themeOverride?: ThemeId;
  /** Preloaded image frames & stills keyed by `shot.id`. */
  assets?: ShotAssetMap;
  /** Active FrameGen variantId override (global string or per-shot map). */
  activeVariantId?: string | Readonly<Record<string, string>>;
  /** Force raw sliced keyframes instead of neural frames (e.g. M=0 raw comparison). */
  forceRawKeyframes?: boolean;
  /** Optional VFX overrides layered on top of theme -> manifest -> shot VFX. */
  vfxOverride?: ExtendedVfxConfig;
  /** Suppress HUD overlay rendering. */
  disableHud?: boolean;
  /** Suppress subtitle rendering. */
  disableSubtitles?: boolean;
  /** Suppress CAS sharpening pass even when `vfx.casSharpen > 0`. */
  disableCas?: boolean;
  /**
   * Optional explicit backing-store pixel region for CAS and filmic/halation `getImageData`/`putImageData`.
   * Required when rendering into a translated/clipped sub-viewport (e.g. Quad-Compare or A/B Wipe)
   * because Canvas2D `getImageData`/`putImageData` ignore context transforms and clips.
   */
  casRegion?: Rect;
  /** Optional subtitle rendering customization. */
  subtitleOptions?: SubtitleRenderOptions;
  /** Optional offscreen canvas factory for smooth cross-dissolve composition. */
  createOffscreenCanvas?: (width: number, height: number) => OffscreenCanvasLike | null;
}

export interface RenderedFrameInfo {
  shotId: string | null;
  shotIndex: number;
  shotType: ProjectShot['type'] | null;
  localTimeSec: number;
  shotProgress: number;
  remappedProgress: number;
  frameIndex: number | null;
  totalFrames: number;
  usedNeuralFrames: boolean;
  variantId: string | null;
  themeId: ThemeId;
  camera: CameraTransform | null;
  effectiveVfx: ExtendedVfxConfig;
  activeSubtitles: SubtitleCue[];
}

type CanonicalTransition =
  | 'cut'
  | 'crossfade'
  | 'fade-black'
  | 'flash-white'
  | 'whip-pan'
  | 'glitch-cut'
  | 'iris';

export type TransitionTypeLike =
  | TransitionType
  | 'none'
  | 'dip-black'
  | 'flash'
  | 'cross-dissolve';

/** Normalize official `TransitionType` values and human-friendly aliases. */
export function normalizeTransitionType(type: TransitionTypeLike | string | undefined): CanonicalTransition {
  switch (type) {
    case 'crossfade':
    case 'cross-dissolve':
      return 'crossfade';
    case 'fade-black':
    case 'dip-black':
      return 'fade-black';
    case 'flash-white':
    case 'flash':
      return 'flash-white';
    case 'whip-pan':
      return 'whip-pan';
    case 'glitch-cut':
      return 'glitch-cut';
    case 'iris':
      return 'iris';
    case 'cut':
    case 'none':
    default:
      return 'cut';
  }
}

function getSourceDimensions(source: FrameSourceImage): { width: number; height: number } {
  const rec = source as unknown as Record<string, unknown>;
  const w =
    typeof rec.naturalWidth === 'number' && rec.naturalWidth > 0
      ? rec.naturalWidth
      : typeof rec.videoWidth === 'number' && rec.videoWidth > 0
        ? rec.videoWidth
        : typeof rec.width === 'number' && rec.width > 0
          ? rec.width
          : 0;
  const h =
    typeof rec.naturalHeight === 'number' && rec.naturalHeight > 0
      ? rec.naturalHeight
      : typeof rec.videoHeight === 'number' && rec.videoHeight > 0
        ? rec.videoHeight
        : typeof rec.height === 'number' && rec.height > 0
          ? rec.height
          : 0;
  return { width: w, height: h };
}

/**
 * Draw an image source to cover `(width, height)` cleanly with preserved aspect ratio.
 */
function drawImageCover(
  ctx: Canvas2DContext,
  source: FrameSourceImage,
  width: number,
  height: number,
): void {
  const { width: srcW, height: srcH } = getSourceDimensions(source);
  if (srcW <= 0 || srcH <= 0) {
    ctx.drawImage(source, 0, 0, width, height);
    return;
  }

  const srcAspect = srcW / srcH;
  const dstAspect = width / height;

  let drawW = width;
  let drawH = height;
  let offsetX = 0;
  let offsetY = 0;

  if (srcAspect > dstAspect) {
    drawH = height;
    drawW = height * srcAspect;
    offsetX = (width - drawW) * 0.5;
  } else {
    drawW = width;
    drawH = width / srcAspect;
    offsetY = (height - drawH) * 0.5;
  }

  ctx.drawImage(source, offsetX, offsetY, drawW, drawH);
}

function resolveRequestedVariantId(
  shotId: string,
  activeVariantId: RenderProjectFrameOptions['activeVariantId'],
): string | null {
  if (!activeVariantId) {
    return null;
  }
  if (typeof activeVariantId === 'string') {
    return activeVariantId.trim().length > 0 ? activeVariantId : null;
  }
  const perShot = activeVariantId[shotId];
  return perShot && perShot.trim().length > 0 ? perShot : null;
}

interface ResolvedFramesResult {
  frames: readonly FrameSourceImage[];
  usedNeuralFrames: boolean;
  variantId: string | null;
}

function resolveShotFrames(
  shot: ContactSheetShot | FrameSequenceShot,
  assets: ShotAssetMap | undefined,
  activeVariantId: RenderProjectFrameOptions['activeVariantId'],
  forceRawKeyframes: boolean,
): ResolvedFramesResult {
  const asset = assets?.[shot.id];
  if (!asset) {
    return { frames: [], usedNeuralFrames: false, variantId: null };
  }

  const requestedVariant = resolveRequestedVariantId(shot.id, activeVariantId);

  if (forceRawKeyframes) {
    if (asset.rawKeyframes && asset.rawKeyframes.length > 0) {
      return { frames: asset.rawKeyframes, usedNeuralFrames: false, variantId: 'raw' };
    }
    return { frames: [], usedNeuralFrames: false, variantId: 'raw' };
  }

  if (requestedVariant && asset.variants) {
    const variantFrames = asset.variants[requestedVariant];
    if (variantFrames && variantFrames.length > 0) {
      const isRawVariant =
        requestedVariant === 'raw' ||
        requestedVariant.endsWith('_m0') ||
        requestedVariant.endsWith('-m0');
      return {
        frames: variantFrames,
        usedNeuralFrames: !isRawVariant,
        variantId: requestedVariant,
      };
    }
  }

  if (asset.neuralFrames && asset.neuralFrames.length > 0) {
    return {
      frames: asset.neuralFrames,
      usedNeuralFrames: true,
      variantId: requestedVariant,
    };
  }

  if (asset.rawKeyframes && asset.rawKeyframes.length > 0) {
    return {
      frames: asset.rawKeyframes,
      usedNeuralFrames: false,
      variantId: 'raw',
    };
  }

  return { frames: [], usedNeuralFrames: false, variantId: null };
}

function drawMissingAssetPlaceholder(
  ctx: Canvas2DContext,
  width: number,
  height: number,
  shotId: string,
): void {
  ctx.save();
  ctx.fillStyle = '#0d111a';
  ctx.fillRect(0, 0, width, height);
  ctx.strokeStyle = 'rgba(255, 255, 255, 0.12)';
  ctx.lineWidth = 1;
  ctx.strokeRect(12, 12, Math.max(0, width - 24), Math.max(0, height - 24));
  ctx.fillStyle = 'rgba(226, 232, 240, 0.72)';
  ctx.font = '600 16px system-ui, sans-serif';
  ctx.textAlign = 'center';
  ctx.textBaseline = 'middle';
  ctx.fillText(`Missing media: ${shotId}`, width * 0.5, height * 0.5);
  ctx.restore();
}

interface ShotVisualResult {
  remappedProgress: number;
  frameIndex: number | null;
  totalFrames: number;
  usedNeuralFrames: boolean;
  variantId: string | null;
  camera: CameraTransform | null;
}

function renderSingleShotVisual(
  ctx: Canvas2DContext,
  width: number,
  height: number,
  windowEntry: ResolvedShotWindow,
  globalTimeSec: number,
  theme: ThemePlugin,
  colorFilterCss: string,
  options: RenderProjectFrameOptions,
  whipPanOffsetPx = 0,
  skipBackdrop = false,
): ShotVisualResult {
  const { shot, durationSec, localTimeSec, progress } = windowEntry;
  const asset = options.assets?.[shot.id];

  ctx.save();
  if (whipPanOffsetPx !== 0) {
    ctx.translate(whipPanOffsetPx, 0);
  }

  if (shot.type === 'title_card') {
    theme.renderTitleCard({
      ctx,
      width,
      height,
      shot,
      localTimeSec,
      progress,
      backgroundImage: asset?.stillImage ?? null,
    });
    ctx.restore();
    return {
      remappedProgress: progress,
      frameIndex: null,
      totalFrames: 0,
      usedNeuralFrames: false,
      variantId: null,
      camera: null,
    };
  }

  // Smooth image resampling for camera scale/pan while sampling ONE discrete frame (zero frame-blending blur).
  if ('imageSmoothingEnabled' in ctx) {
    ctx.imageSmoothingEnabled = true;
  }

  const remappedProgress = remapSpeedRampProgress(shot.camera?.speedRamp, progress);
  const camera = evaluateCameraTransform(
    shot.camera,
    remappedProgress,
    globalTimeSec,
    width,
    height,
  );

  if (!skipBackdrop) {
    // Fill dark backdrop before camera transform so strong tilt/pan never exposes transparent pixels.
    ctx.fillStyle = theme.palette?.background ?? '#05070c';
    ctx.fillRect(-Math.abs(whipPanOffsetPx), 0, width + Math.abs(whipPanOffsetPx) * 2, height);
  }

  ctx.save();
  if ('filter' in ctx && colorFilterCss && colorFilterCss !== 'none') {
    ctx.filter = colorFilterCss;
  }
  applyCameraTransform(ctx, width, height, camera);

  if (shot.type === 'parallax_still') {
    if (asset?.stillImage) {
      drawImageCover(ctx, asset.stillImage, width, height);
    } else {
      drawMissingAssetPlaceholder(ctx, width, height, shot.id);
    }
    ctx.restore();
    ctx.restore();
    return {
      remappedProgress,
      frameIndex: 0,
      totalFrames: asset?.stillImage ? 1 : 0,
      usedNeuralFrames: false,
      variantId: null,
      camera,
    };
  }

  // `contact_sheet` or `frame_sequence` — strict crisp nearest-frame discrete sampling (no double blur).
  const resolved = resolveShotFrames(
    shot,
    options.assets,
    options.activeVariantId,
    Boolean(options.forceRawKeyframes),
  );

  let frameIndex: number | null = null;
  if (resolved.frames.length > 0) {
    const remappedLocalSec = remappedProgress * durationSec;
    frameIndex = mapTimeToFrameIndex(
      remappedLocalSec,
      durationSec,
      resolved.frames.length,
      Boolean(shot.pingPong),
      shot.loopCount ?? 1,
    );
    const selectedFrame = resolved.frames[frameIndex];
    drawImageCover(ctx, selectedFrame, width, height);
  } else {
    drawMissingAssetPlaceholder(ctx, width, height, shot.id);
  }

  ctx.restore();
  ctx.restore();

  return {
    remappedProgress,
    frameIndex,
    totalFrames: resolved.frames.length,
    usedNeuralFrames: resolved.usedNeuralFrames,
    variantId: resolved.variantId,
    camera,
  };
}

interface ActiveTransitionState {
  type: CanonicalTransition;
  /** Normalized progress in [0, 1] through the transition window. */
  u: number;
  direction: 'in' | 'out';
}

function resolveActiveTransition(
  spec: TransitionSpec | undefined,
  elapsedSec: number,
  direction: 'in' | 'out',
): ActiveTransitionState | null {
  if (!spec || !Number.isFinite(spec.durationSec) || spec.durationSec <= 0) {
    return null;
  }
  const canonical = normalizeTransitionType(spec.type);
  if (canonical === 'cut') {
    return null;
  }
  if (direction === 'out') {
    if (elapsedSec < 0 || elapsedSec > spec.durationSec) {
      return null;
    }
  } else if (elapsedSec < 0 || elapsedSec >= spec.durationSec) {
    return null;
  }
  const u = clamp01(elapsedSec / spec.durationSec);
  return { type: canonical, u, direction };
}

function drawGlitchOverlay(
  ctx: Canvas2DContext,
  width: number,
  height: number,
  intensity: number,
  timeSec: number,
): void {
  if (intensity <= 0) {
    return;
  }
  const bands = 6;
  const seed = Math.floor(timeSec * 60);
  ctx.save();
  ctx.globalCompositeOperation = 'screen';
  for (let i = 0; i < bands; i++) {
    const hash = Math.abs(Math.sin((seed + 1) * 12.9898 + i * 78.233) * 43758.5453) % 1;
    const bandY = Math.floor(hash * height);
    const bandH = Math.max(2, Math.round((0.015 + (i % 3) * 0.012) * height * intensity));
    const color =
      i % 2 === 0
        ? `rgba(0, 240, 255, ${(0.35 * intensity).toFixed(4)})`
        : `rgba(255, 32, 136, ${(0.35 * intensity).toFixed(4)})`;
    ctx.fillStyle = color;
    ctx.fillRect(0, bandY, width, bandH);
  }
  ctx.restore();
}

function drawTransitionOverlay(
  ctx: Canvas2DContext,
  width: number,
  height: number,
  transition: ActiveTransitionState,
  timeSec: number,
): void {
  // Intensity is 1 at the cut boundary and 0 at the inner end of the transition window.
  const edgeStrength = transition.direction === 'in' ? 1 - transition.u : transition.u;
  const smoothStrength = edgeStrength * edgeStrength * (3 - 2 * edgeStrength);

  switch (transition.type) {
    case 'fade-black': {
      ctx.save();
      ctx.fillStyle = `rgba(0, 0, 0, ${clamp01(smoothStrength).toFixed(4)})`;
      ctx.fillRect(0, 0, width, height);
      ctx.restore();
      break;
    }
    case 'flash-white': {
      const flashAlpha = clamp01(edgeStrength * edgeStrength * 0.96);
      ctx.save();
      ctx.fillStyle = `rgba(255, 255, 255, ${flashAlpha.toFixed(4)})`;
      ctx.fillRect(0, 0, width, height);
      ctx.restore();
      break;
    }
    case 'glitch-cut': {
      drawGlitchOverlay(ctx, width, height, edgeStrength, timeSec);
      break;
    }
    case 'iris': {
      const openRatio = clamp01(1 - smoothStrength);
      const maxR = Math.hypot(width * 0.5, height * 0.5) * 1.02;
      const r = maxR * openRatio;
      ctx.save();
      ctx.fillStyle = '#000000';
      ctx.beginPath();
      ctx.rect(0, 0, width, height);
      ctx.arc(width * 0.5, height * 0.5, r, 0, Math.PI * 2, true);
      ctx.fill();
      ctx.restore();
      break;
    }
    case 'whip-pan':
    case 'crossfade':
    case 'cut':
      break;
  }
}

function findPreviousPlayableEntry(
  timeline: readonly ShotTimelineEntry[],
  currentShotIndex: number,
): ShotTimelineEntry | null {
  for (let i = currentShotIndex - 1; i >= 0; i--) {
    if (timeline[i].durationSec > 0) {
      return timeline[i];
    }
  }
  return null;
}

/**
 * Unified Frame-Gen Studio compositor rendering one complete frame at `timeSec`.
 *
 * Pipeline order:
 * 1. Shot visual (discrete nearest neural/raw frame, parallax still, or themed title card) + virtual camera + color filter
 * 2. Shot boundary transitions (`crossfade`/`cross-dissolve`, `whip-pan`, `fade-black`/`dip-black`, `flash-white`/`flash`, `glitch-cut`, `iris`, `cut`/`none`)
 * 3. Optional AMD CAS-inspired Contrast Adaptive Sharpening pass on footage shots
 * 4. Post-process VFX overlays (bloom, chromatic edge, police siren leak, speed lines, scanlines, grain, vignette, letterbox bars)
 * 5. Post-framegen crisp HUD via injected `ThemePlugin.renderHud`
 * 6. Post-framegen crisp speaker-colored subtitles with strict `[startSec, endSec)` zero-bleed
 */
export function renderProjectFrame(
  ctx: Canvas2DContext,
  width: number,
  height: number,
  timeSec: number,
  options: RenderProjectFrameOptions,
): RenderedFrameInfo {
  const themeId = options.themeOverride ?? resolveProjectThemeId(options.manifest);
  const theme = options.resolveTheme(themeId);

  const safeW = Number.isFinite(width) && width > 0 ? Math.round(width) : 0;
  const safeH = Number.isFinite(height) && height > 0 ? Math.round(height) : 0;
  const safeTime = Number.isFinite(timeSec) ? timeSec : 0;

  if (safeW === 0 || safeH === 0) {
    return {
      shotId: null,
      shotIndex: -1,
      shotType: null,
      localTimeSec: 0,
      shotProgress: 0,
      remappedProgress: 0,
      frameIndex: null,
      totalFrames: 0,
      usedNeuralFrames: false,
      variantId: null,
      themeId,
      camera: null,
      effectiveVfx: {},
      activeSubtitles: [],
    };
  }

  const timeline = computeShotTimeline(options.manifest);
  const shotWindow = resolveShotAtTime(options.manifest, safeTime);

  if (!shotWindow) {
    ctx.save();
    ctx.fillStyle = theme.palette?.background ?? '#000000';
    ctx.fillRect(0, 0, safeW, safeH);
    ctx.restore();
    return {
      shotId: null,
      shotIndex: -1,
      shotType: null,
      localTimeSec: 0,
      shotProgress: 0,
      remappedProgress: 0,
      frameIndex: null,
      totalFrames: 0,
      usedNeuralFrames: false,
      variantId: null,
      themeId,
      camera: null,
      effectiveVfx: mergeVfxConfigs(theme.defaultVfx, options.manifest.defaultVfx, options.vfxOverride),
      activeSubtitles: [],
    };
  }

  const { shot, localTimeSec, durationSec } = shotWindow;
  const effectiveVfx = mergeVfxConfigs(
    theme.defaultVfx,
    options.manifest.defaultVfx,
    shot.vfx,
    options.vfxOverride,
  );
  const colorFilterCss = effectiveVfx.colorFilterCss ?? theme.colorFilterCss ?? 'none';

  const transIn = resolveActiveTransition(shot.transitionIn, localTimeSec, 'in');
  const transOut =
    shot.transitionOut && shot.transitionOut.durationSec > 0
      ? resolveActiveTransition(
          shot.transitionOut,
          shot.transitionOut.durationSec - (durationSec - localTimeSec),
          'out',
        )
      : null;

  let whipPanOffsetPx = 0;
  if (transIn?.type === 'whip-pan') {
    whipPanOffsetPx += (1 - evaluateEasing(transIn.u, 'cubicOut')) * safeW * 0.35;
  }
  if (transOut?.type === 'whip-pan') {
    whipPanOffsetPx -= evaluateEasing(transOut.u, 'easeIn') * safeW * 0.35;
  }

  let visualResult: ShotVisualResult;

  // Handle crossfade / cross-dissolve blending from previous shot.
  if (transIn?.type === 'crossfade') {
    const prevEntry = findPreviousPlayableEntry(timeline, shotWindow.shotIndex);
    if (prevEntry) {
      const prevVfx = mergeVfxConfigs(
        theme.defaultVfx,
        options.manifest.defaultVfx,
        prevEntry.shot.vfx,
        options.vfxOverride,
      );
      const prevFilter = prevVfx.colorFilterCss ?? theme.colorFilterCss ?? 'none';
      const prevWindow: ResolvedShotWindow = {
        ...prevEntry,
        localTimeSec: prevEntry.durationSec,
        progress: 1,
      };
      renderSingleShotVisual(
        ctx,
        safeW,
        safeH,
        prevWindow,
        safeTime,
        theme,
        prevFilter,
        options,
        0,
      );
    } else {
      ctx.save();
      ctx.fillStyle = theme.palette?.background ?? '#000000';
      ctx.fillRect(0, 0, safeW, safeH);
      ctx.restore();
    }

    const alpha = evaluateEasing(transIn.u, 'easeInOut');
    let offscreen: OffscreenCanvasLike | null = options.createOffscreenCanvas?.(safeW, safeH) ?? null;
    if (!offscreen && !options.createOffscreenCanvas && typeof OffscreenCanvas !== 'undefined') {
      try {
        offscreen = new OffscreenCanvas(safeW, safeH) as unknown as OffscreenCanvasLike;
      } catch {
        offscreen = null;
      }
    }
    const offCtx = offscreen?.getContext('2d') ?? null;

    if (offscreen && offCtx) {
      visualResult = renderSingleShotVisual(
        offCtx,
        safeW,
        safeH,
        shotWindow,
        safeTime,
        theme,
        colorFilterCss,
        options,
        whipPanOffsetPx,
        false,
      );
      ctx.save();
      ctx.globalAlpha = alpha;
      ctx.drawImage(offscreen as unknown as CanvasImageSource, 0, 0, safeW, safeH);
      ctx.restore();
    } else {
      ctx.save();
      ctx.globalAlpha = alpha;
      // Skip opaque backdrop fill in fallback in-place crossfade to avoid (1 - alpha)^2 brightness dip.
      visualResult = renderSingleShotVisual(
        ctx,
        safeW,
        safeH,
        shotWindow,
        safeTime,
        theme,
        colorFilterCss,
        options,
        whipPanOffsetPx,
        true,
      );
      ctx.restore();
    }
  } else {
    visualResult = renderSingleShotVisual(
      ctx,
      safeW,
      safeH,
      shotWindow,
      safeTime,
      theme,
      colorFilterCss,
      options,
      whipPanOffsetPx,
      false,
    );
  }

  // Optional AMD CAS-inspired sharpening pass on footage shots BEFORE HUD & subtitles.
  if (
    !options.disableCas &&
    shot.type !== 'title_card' &&
    effectiveVfx.casSharpen !== undefined &&
    effectiveVfx.casSharpen > 0
  ) {
    applyCasToCanvas(ctx, safeW, safeH, effectiveVfx.casSharpen, options.casRegion);
  }

  // Post-process VFX overlays (filmic tone-map, halation, bloom, chromatic edge, siren leak, speed lines, scanlines, grain, vignette, letterbox).
  applyVfxOverlay(ctx, safeW, safeH, effectiveVfx, safeTime, options.casRegion);

  // Post-framegen crisp HUD via injected ThemePlugin.
  if (!options.disableHud && shot.hud?.enabled) {
    ctx.save();
    theme.renderHud({
      ctx,
      width: safeW,
      height: safeH,
      hud: shot.hud,
      globalTimeSec: safeTime,
      localTimeSec,
      shotProgress: shotWindow.progress,
      shotDurationSec: durationSec,
      shotId: shot.id,
    });
    ctx.restore();
  }

  // Transition screen overlays (fade-black / dip-black, flash-white / flash, glitch-cut, iris).
  if (transIn) {
    drawTransitionOverlay(ctx, safeW, safeH, transIn, safeTime);
  }
  if (transOut) {
    drawTransitionOverlay(ctx, safeW, safeH, transOut, safeTime);
  }

  // Post-framegen crisp subtitles with strict [startSec, endSec) zero-bleed.
  let activeSubtitles: SubtitleCue[] = [];
  if (!options.disableSubtitles && options.manifest.subtitles && options.manifest.subtitles.length > 0) {
    activeSubtitles = renderSubtitles(ctx, safeW, safeH, options.manifest.subtitles, safeTime, {
      activeShotId: shot.id,
      letterboxRatio: effectiveVfx.letterboxRatio,
      textColor: theme.palette?.subtitleText,
      defaultSpeakerColor: theme.palette?.accent,
      ...options.subtitleOptions,
    });
  }

  return {
    shotId: shot.id,
    shotIndex: shotWindow.shotIndex,
    shotType: shot.type,
    localTimeSec,
    shotProgress: shotWindow.progress,
    remappedProgress: visualResult.remappedProgress,
    frameIndex: visualResult.frameIndex,
    totalFrames: visualResult.totalFrames,
    usedNeuralFrames: visualResult.usedNeuralFrames,
    variantId: visualResult.variantId,
    themeId,
    camera: visualResult.camera,
    effectiveVfx,
    activeSubtitles,
  };
}
