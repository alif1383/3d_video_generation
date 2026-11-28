import { StudioAudioMixer } from '../audio/index.js';
import {
  renderAbWipeFrame,
  renderProjectFrame,
  renderQuadCompareFrame,
  type FrameSourceImage,
  type LoadedShotFrames,
  type RenderedFrameInfo,
  type RenderProjectFrameOptions,
  type ShotAssetMap,
} from '../compositor/index.js';
import {
  computeProjectDurationSec,
  computeShotTimeline,
  getShotKeyframeCount,
  mapTimeToFrameIndex,
  resolveProjectThemeId,
  resolveShotAtTime,
  validateProjectManifest,
} from '../core/schema.js';
import type {
  Canvas2DContext,
  ContactSheetShot,
  ExportFps,
  ExportResolution,
  FrameGenShotManifest,
  FrameGenVariantEntry,
  FrameSequenceShot,
  KeyframesManifest,
  PixelBuffer,
  ProjectFrameGenIndex,
  ProjectManifest,
  ProjectShot,
  ShotTimelineEntry,
  SlicedContactSheet,
  ThemeId,
  VideoGenTelemetry,
} from '../core/types.js';
import {
  clampExportFps,
  exportProjectToMp4,
  reportExportErrorToServer,
  resolveExportResolution,
  type ExportProgressInfo,
  type ProjectExportResult,
} from '../exporter/webCodecsMp4.js';
import { sliceContactSheet } from '../slicer/index.js';
import { listThemes, resolveTheme } from '../themes/index.js';
import {
  AbCompareController,
  formatVariantFps,
  resolveVariantId,
  type VariantOption,
  type ViewMode,
} from './abCompare.js';

/* -------------------------------------------------------------------------- */
/* Window Global Hooks (Headless Export & E2E Automation)                     */
/* -------------------------------------------------------------------------- */

export interface StudioExportOverrides {
  resolution?: ExportResolution;
  fps?: ExportFps;
  upload?: boolean;
  uploadName?: string;
  autoDownload?: boolean;
}

export interface StudioRuntimeSnapshot {
  ready: boolean;
  projectId: string;
  mode: ViewMode;
  activeVariantId: string;
  quadSlots: readonly string[];
  themeId: ThemeId;
  durationSec: number;
  variantCount: number;
  slicerInspectorOpen: boolean;
}

declare global {
  interface Window {
    __STUDIO_READY__: boolean;
    __STUDIO_EXPORT_MP4__: (overrides?: StudioExportOverrides) => Promise<ProjectExportResult>;
    __STUDIO_STATE__?: () => StudioRuntimeSnapshot;
  }
}

/* -------------------------------------------------------------------------- */
/* Query Parameter & API Types                                                */
/* -------------------------------------------------------------------------- */

interface StudioProjectListItem {
  id: string;
  title: string;
  theme: string;
  path: string;
}

interface StudioQueryParams {
  project: string;
  projectExplicit: boolean;
  variant?: string;
  quad?: string[];
  mode?: ViewMode;
  ab?: [string, string];
  wipeRatio?: number;
  fps?: ExportFps;
  resolution?: ExportResolution;
  sourceFps?: number;
  loopCount?: number;
  benchmarkOnly: boolean;
  shotId?: string;
  theme?: ThemeId;
  casStrength?: number;
  hudEnabled?: boolean;
  autoExport: boolean;
  exportName?: string;
}

interface ContactSheetInspectionRecord {
  shot: ContactSheetShot;
  sourceImage: HTMLImageElement;
  sliced: SlicedContactSheet;
}

interface FrameSequenceMetadataRecord {
  telemetry?: VideoGenTelemetry;
  keyframeSha256Preview?: string;
  width?: number;
  height?: number;
  loadedFrameCount: number;
}

const DEFAULT_PROJECT_ID = 'vice-sunset-chase';
const PREVIEW_WIDTH = 1280;
const PREVIEW_HEIGHT = 720;
const IMAGE_PRELOAD_CONCURRENCY = 8;

const VARIANT_PALETTE = [
  '#94a3b8', // Raw +0
  '#38bdf8', // +1
  '#a78bfa', // +2
  '#ff4fa3', // +3
  '#ffb347', // +5
  '#34d399', // Upscaled / Extra
] as const;

/* -------------------------------------------------------------------------- */
/* Pure Utilities                                                             */
/* -------------------------------------------------------------------------- */

function parseBooleanFlag(raw: string | null): boolean | undefined {
  if (raw === null) return undefined;
  const norm = raw.trim().toLowerCase();
  if (norm === '1' || norm === 'true' || norm === 'yes' || norm === 'on') return true;
  if (norm === '0' || norm === 'false' || norm === 'no' || norm === 'off') return false;
  return undefined;
}

function parsePositiveNumber(raw: string | null): number | undefined {
  if (raw === null || raw.trim() === '') return undefined;
  const num = Number(raw);
  return Number.isFinite(num) && num > 0 ? num : undefined;
}

function parseStudioQueryParams(search: string): StudioQueryParams {
  const sp = new URLSearchParams(search);
  const rawProject = sp.get('project')?.trim() ?? '';
  const projectExplicit = rawProject.length > 0;
  const project = projectExplicit ? rawProject : DEFAULT_PROJECT_ID;
  const variant = sp.get('variant')?.trim() || undefined;

  const quadRaw = sp.get('quad')?.trim();
  const quad = quadRaw
    ? quadRaw
        .split(',')
        .map((s) => s.trim())
        .filter((s) => s.length > 0)
    : undefined;

  const modeRaw = sp.get('mode')?.trim().toLowerCase();
  let mode: ViewMode | undefined;
  if (modeRaw === 'single' || modeRaw === 'quad' || modeRaw === 'ab') {
    mode = modeRaw;
  } else if (quad && quad.length > 0) {
    mode = 'quad';
  }

  const abRaw = sp.get('ab')?.trim();
  let ab: [string, string] | undefined;
  if (abRaw) {
    const parts = abRaw
      .split(',')
      .map((s) => s.trim())
      .filter((s) => s.length > 0);
    if (parts.length >= 2) {
      ab = [parts[0], parts[1]];
    }
  }

  const wipeRaw = sp.get('wipe');
  let wipeRatio: number | undefined;
  if (wipeRaw !== null && wipeRaw.trim() !== '') {
    const parsed = Number(wipeRaw);
    if (Number.isFinite(parsed)) {
      wipeRatio = parsed > 1 ? parsed / 100 : parsed;
    }
  }

  const fpsRaw = parsePositiveNumber(sp.get('fps'));
  const fps = fpsRaw !== undefined ? clampExportFps(fpsRaw, 30) : undefined;

  let resolution: ExportResolution | undefined;
  const resRaw = sp.get('resolution')?.trim();
  if (resRaw) {
    try {
      resolution = resolveExportResolution(resRaw);
    } catch {
      resolution = undefined;
    }
  }

  const sourceFps = parsePositiveNumber(sp.get('source_fps'));
  const loopCount = parsePositiveNumber(sp.get('loop'));
  const benchmarkOnly = parseBooleanFlag(sp.get('benchmark_only')) === true;
  const shotId = sp.get('shot')?.trim() || undefined;
  const theme = sp.get('theme')?.trim() || undefined;

  let casStrength: number | undefined;
  const casRaw = sp.get('cas');
  if (casRaw !== null && casRaw.trim() !== '') {
    const parsed = Number(casRaw);
    if (Number.isFinite(parsed)) {
      casStrength = Math.max(0, Math.min(1, parsed > 1 ? parsed / 100 : parsed));
    }
  }

  const hudEnabled = parseBooleanFlag(sp.get('hud'));
  const autoExport = parseBooleanFlag(sp.get('auto_export')) === true;
  const exportName = sp.get('export_name')?.trim() || undefined;

  return {
    project,
    projectExplicit,
    variant,
    quad,
    mode,
    ab,
    wipeRatio,
    fps,
    resolution,
    sourceFps,
    loopCount,
    benchmarkOnly,
    shotId,
    theme,
    casStrength,
    hudEnabled,
    autoExport,
    exportName,
  };
}

function resolveProjectAssetUrl(projectId: string, relativePath: string): string {
  const trimmed = relativePath.trim();
  if (
    trimmed.startsWith('http://') ||
    trimmed.startsWith('https://') ||
    trimmed.startsWith('data:') ||
    trimmed.startsWith('blob:') ||
    trimmed.startsWith('/')
  ) {
    return trimmed;
  }
  const normalized = trimmed.replace(/\\/g, '/').replace(/^\.\//, '').replace(/^\/+/, '');
  return `/projects/${encodeURIComponent(projectId)}/${normalized}`;
}

function joinUrlPath(base: string, segment: string): string {
  const cleanBase = base.replace(/\/+$/, '');
  const cleanSeg = segment.replace(/^\/+/, '');
  return `${cleanBase}/${cleanSeg}`;
}

function formatTimecode(seconds: number): string {
  const safe = Number.isFinite(seconds) && seconds > 0 ? seconds : 0;
  const mins = Math.floor(safe / 60);
  const secs = Math.floor(safe % 60);
  const hundredths = Math.floor((safe - Math.floor(safe)) * 100);
  return `${String(mins).padStart(2, '0')}:${String(secs).padStart(2, '0')}.${String(hundredths).padStart(2, '0')}`;
}

function requireElement<T extends HTMLElement>(id: string): T {
  const el = document.getElementById(id);
  if (!el) {
    throw new Error(`Required Studio UI element "#${id}" was not found in index.html.`);
  }
  return el as T;
}

function isInteractiveTextTarget(target: EventTarget | null): boolean {
  if (!(target instanceof HTMLElement)) {
    return false;
  }
  const tag = target.tagName;
  return (
    tag === 'INPUT' ||
    tag === 'SELECT' ||
    tag === 'TEXTAREA' ||
    target.isContentEditable
  );
}

async function runWithConcurrency<T, R>(
  items: readonly T[],
  limit: number,
  worker: (item: T, index: number) => Promise<R>,
): Promise<R[]> {
  const results: R[] = new Array<R>(items.length);
  let cursor = 0;

  const runner = async (): Promise<void> => {
    while (cursor < items.length) {
      const idx = cursor++;
      results[idx] = await worker(items[idx], idx);
    }
  };

  const poolSize = Math.max(1, Math.min(limit, items.length));
  await Promise.all(Array.from({ length: poolSize }, () => runner()));
  return results;
}

async function loadDecodedImage(url: string): Promise<HTMLImageElement> {
  return await new Promise<HTMLImageElement>((resolve, reject) => {
    const img = new Image();
    img.crossOrigin = 'anonymous';
    img.decoding = 'async';
    img.onload = () => {
      if (typeof img.decode === 'function') {
        img
          .decode()
          .catch(() => {})
          .finally(() => resolve(img));
      } else {
        resolve(img);
      }
    };
    img.onerror = () => {
      reject(new Error(`Failed to load image: ${url}`));
    };
    img.src = url;
  });
}

function imageToPixelBuffer(img: HTMLImageElement): PixelBuffer {
  const width = img.naturalWidth || img.width;
  const height = img.naturalHeight || img.height;
  if (width <= 0 || height <= 0) {
    throw new Error(`Image has zero dimensions (${width}x${height}).`);
  }
  const canvas = document.createElement('canvas');
  canvas.width = width;
  canvas.height = height;
  const ctx = canvas.getContext('2d', { willReadFrequently: true });
  if (!ctx) {
    throw new Error('Unable to acquire 2D context for in-browser contact-sheet slicing.');
  }
  ctx.drawImage(img, 0, 0, width, height);
  const imageData = ctx.getImageData(0, 0, width, height);
  return {
    width,
    height,
    data: imageData.data,
  };
}

function pixelBufferToCanvas(buffer: PixelBuffer): HTMLCanvasElement {
  const canvas = document.createElement('canvas');
  canvas.width = buffer.width;
  canvas.height = buffer.height;
  const ctx = canvas.getContext('2d');
  if (!ctx) {
    throw new Error('Unable to acquire 2D context for sliced keyframe surface.');
  }
  const copy = new Uint8ClampedArray(buffer.data.length);
  copy.set(buffer.data);
  ctx.putImageData(new ImageData(copy, buffer.width, buffer.height), 0, 0);
  return canvas;
}

/**
 * Apply benchmark/CLI query overrides (`?source_fps=`, `?loop=`, `?benchmark_only=1`, `?shot=`)
 * cleanly without mutating the source manifest.
 */
function applyManifestQueryOverrides(
  rawManifest: ProjectManifest,
  params: StudioQueryParams,
): ProjectManifest {
  let shots: ProjectShot[] = rawManifest.shots.map((shot) => ({ ...shot }));

  if (params.shotId) {
    const matched = shots.filter((s) => s.id === params.shotId);
    if (matched.length > 0) {
      shots = matched;
    }
  } else if (params.benchmarkOnly) {
    const benchmarkShots = shots.filter(
      (s) => s.type === 'contact_sheet' || s.type === 'frame_sequence',
    );
    if (benchmarkShots.length > 0) {
      shots = benchmarkShots;
    }
  }

  if (params.sourceFps !== undefined || params.loopCount !== undefined) {
    shots = shots.map((shot) => {
      if (shot.type !== 'contact_sheet' && shot.type !== 'frame_sequence') {
        return shot;
      }
      return {
        ...shot,
        sourceFps: params.sourceFps ?? shot.sourceFps,
        loopCount: params.loopCount ?? shot.loopCount,
        durationSec: undefined,
      };
    });
  }

  const keptIds = new Set(shots.map((s) => s.id));
  const timelineModified =
    params.benchmarkOnly ||
    params.shotId !== undefined ||
    params.sourceFps !== undefined ||
    params.loopCount !== undefined;

  if (!timelineModified) {
    return {
      ...rawManifest,
      shots,
    };
  }

  // Benchmark-only runs produce clean visual comparisons without trailer audio or subtitles.
  if (params.benchmarkOnly) {
    return {
      ...rawManifest,
      shots,
      audioTracks: [],
      subtitles: [],
    };
  }

  // Compute original vs. modified timelines so any track or subtitle bound to a removed
  // or shifted shot window is dropped rather than bleeding across scene cuts.
  const origTimeline = computeShotTimeline(rawManifest);
  const nextTimeline = computeShotTimeline({ ...rawManifest, shots });
  const origById = new Map<string, ShotTimelineEntry>(origTimeline.map((e) => [e.shot.id, e]));
  const nextById = new Map<string, ShotTimelineEntry>(nextTimeline.map((e) => [e.shot.id, e]));

  let firstShiftedStartSec = Infinity;
  for (const orig of origTimeline) {
    const next = nextById.get(orig.shot.id);
    if (
      !next ||
      Math.abs(orig.startSec - next.startSec) > 1e-6 ||
      Math.abs(orig.endSec - next.endSec) > 1e-6
    ) {
      firstShiftedStartSec = Math.min(firstShiftedStartSec, orig.startSec);
    }
  }

  const isShotUnshifted = (shotId: string): boolean => {
    const orig = origById.get(shotId);
    const next = nextById.get(shotId);
    if (!orig || !next) return false;
    return (
      Math.abs(orig.startSec - next.startSec) <= 1e-6 &&
      Math.abs(orig.endSec - next.endSec) <= 1e-6
    );
  };

  const audioTracks = rawManifest.audioTracks?.filter((track) => {
    if (track.shotId !== undefined) {
      return keptIds.has(track.shotId) && isShotUnshifted(track.shotId);
    }
    if (params.shotId !== undefined) {
      // Single-shot isolation: only keep tracks explicitly bound to that unshifted shot.
      return false;
    }
    if (track.role === 'bgm') {
      return true;
    }
    const endSec = track.durationSec !== undefined ? track.startSec + track.durationSec : track.startSec;
    return track.startSec < firstShiftedStartSec - 1e-6 && endSec <= firstShiftedStartSec + 1e-6;
  });

  const subtitles = rawManifest.subtitles?.filter((cue) => {
    if (cue.shotId !== undefined) {
      return keptIds.has(cue.shotId) && isShotUnshifted(cue.shotId);
    }
    return cue.startSec < firstShiftedStartSec - 1e-6 && cue.endSec <= firstShiftedStartSec + 1e-6;
  });

  return {
    ...rawManifest,
    shots,
    audioTracks: audioTracks ?? [],
    subtitles: subtitles ?? [],
  };
}

/**
 * Discover and sort all unique FrameGen variants across the project's shots,
 * always providing a `'raw'` (+0) baseline for both `contact_sheet` and `frame_sequence` shots.
 */
function buildDiscoveredVariants(
  manifest: ProjectManifest,
  frameGenIndex: ProjectFrameGenIndex | null,
  sourceFpsOverride?: number,
  frameSequenceMeta?: ReadonlyMap<string, FrameSequenceMetadataRecord>,
): VariantOption[] {
  const firstAnimatedShot = manifest.shots.find(
    (s): s is ContactSheetShot | FrameSequenceShot =>
      s.type === 'contact_sheet' || s.type === 'frame_sequence',
  );
  const seqMeta =
    firstAnimatedShot?.type === 'frame_sequence'
      ? frameSequenceMeta?.get(firstAnimatedShot.id)
      : undefined;
  const baseSourceFps = sourceFpsOverride ?? firstAnimatedShot?.sourceFps ?? 5;
  const baseKeyframeCount =
    seqMeta && seqMeta.loadedFrameCount > 0
      ? seqMeta.loadedFrameCount
      : firstAnimatedShot
        ? getShotKeyframeCount(firstAnimatedShot)
        : 9;
  const isFrameSequence = firstAnimatedShot?.type === 'frame_sequence';
  const isVideoGen =
    isFrameSequence && Boolean(firstAnimatedShot.videoGen || seqMeta?.telemetry);
  const rawModel = isVideoGen
    ? (seqMeta?.telemetry?.model ?? firstAnimatedShot.videoGen?.model ?? 'wan2.2-14b-fp8')
    : 'Raw Keyframes';
  const rawBackend = isVideoGen
    ? (seqMeta?.telemetry?.backend ?? firstAnimatedShot.videoGen?.backend ?? 'comfyui-wan22')
    : isFrameSequence
      ? 'frame-sequence'
      : 'slicer-in-browser';
  const rawWidth =
    seqMeta?.width ??
    seqMeta?.telemetry?.width ??
    (isFrameSequence ? firstAnimatedShot.videoGen?.width : undefined);
  const rawHeight =
    seqMeta?.height ??
    seqMeta?.telemetry?.height ??
    (isFrameSequence ? firstAnimatedShot.videoGen?.height : undefined);

  const discovered = new Map<string, VariantOption>();

  const rawOption: VariantOption = {
    id: 'raw',
    label: `${isVideoGen ? 'Native VideoGen' : 'Raw Keyframes'} (+0 · ${formatVariantFps(baseSourceFps) ?? `${baseSourceFps} FPS`})`,
    shortLabel: 'Raw +0',
    model: rawModel,
    backend: rawBackend,
    inbetweens: 0,
    effectiveFps: baseSourceFps,
    totalFrames: baseKeyframeCount,
    keyframeCount: baseKeyframeCount,
    msPerFrame: seqMeta?.telemetry?.msPerGeneratedFrame,
    totalWallTimeMs: seqMeta?.telemetry?.totalWallTimeMs,
    keyframeIntegrityVerified: true,
    keyframeSha256Preview: seqMeta?.keyframeSha256Preview,
    gpuName: seqMeta?.telemetry?.gpuName,
    width: rawWidth,
    height: rawHeight,
    accentColor: VARIANT_PALETTE[0],
    isRaw: true,
  };

  let hasDiskRawVariant = false;

  if (frameGenIndex && frameGenIndex.shots) {
    const shotEntries = Object.values(frameGenIndex.shots);
    for (const shotManifest of shotEntries) {
      for (const entry of shotManifest.variants) {
        if (discovered.has(entry.variantId)) {
          continue;
        }
        const isRaw = !entry.upscale?.enabled && (entry.inbetweens === 0 || entry.backend === 'raw');
        if (isRaw) {
          hasDiskRawVariant = true;
        }
        const effectiveFps =
          sourceFpsOverride !== undefined
            ? sourceFpsOverride * (entry.inbetweens + 1)
            : entry.effectiveFps;
        const upscaleLabel = entry.upscale?.enabled
          ? `${entry.upscale.scale}x ${entry.upscale.stage}`
          : undefined;

        const mTag = entry.inbetweens === 0 ? '+0 Raw' : `+${entry.inbetweens}`;
        const fpsLabel = formatVariantFps(effectiveFps);
        const shortParts = [
          isRaw ? 'Raw +0' : `${entry.model.replace(/^rife-/, '')} ${mTag}`,
          upscaleLabel,
        ].filter(Boolean);

        const labelParts = [
          isRaw ? `Raw (${entry.model})` : entry.model,
          mTag,
          upscaleLabel ? `${upscaleLabel} Upscaled` : undefined,
          fpsLabel,
          entry.telemetry.synthesizedFrames > 0
            ? `${entry.telemetry.msPerSynthesizedFrame.toFixed(1)} ms/f`
            : undefined,
        ].filter(Boolean);

        const paletteIdx = upscaleLabel
          ? 5
          : entry.inbetweens === 0
            ? 0
            : entry.inbetweens === 1
              ? 1
              : entry.inbetweens === 2
                ? 2
                : entry.inbetweens === 3
                  ? 3
                  : 4;

        discovered.set(entry.variantId, {
          id: entry.variantId,
          label: labelParts.join(' · '),
          shortLabel: shortParts.join(' '),
          model: entry.model,
          backend: entry.backend,
          inbetweens: entry.inbetweens,
          effectiveFps,
          totalFrames: entry.totalFrames,
          keyframeCount: entry.keyframeCount,
          msPerFrame: entry.telemetry.msPerSynthesizedFrame,
          totalWallTimeMs: entry.telemetry.totalWallTimeMs,
          throughputFps: entry.telemetry.effectiveFpsThroughput,
          upscaleTimeMs: entry.telemetry.upscaleTimeMs,
          upscaleLabel,
          keyframeIntegrityVerified: entry.telemetry.keyframeIntegrityVerified,
          keyframeSha256Preview: entry.keyframeSha256?.[0]?.slice(0, 16),
          gpuName: entry.telemetry.gpuName || frameGenIndex.gpuName,
          width: entry.width,
          height: entry.height,
          accentColor: VARIANT_PALETTE[paletteIdx],
          isRaw,
        });
      }
    }
  }

  // Always retain the in-browser sliced 'raw' baseline if no explicit M=0 disk variant exists,
  // or keep 'raw' available as first option so M=0 comparison always works immediately.
  if (!hasDiskRawVariant) {
    discovered.set('raw', rawOption);
  }

  const list = Array.from(discovered.values());
  list.sort((a, b) => {
    if (a.isRaw !== b.isRaw) return a.isRaw ? -1 : 1;
    const aUp = a.upscaleLabel ? 1 : 0;
    const bUp = b.upscaleLabel ? 1 : 0;
    if (aUp !== bUp) return aUp - bUp;
    if (a.inbetweens !== b.inbetweens) return a.inbetweens - b.inbetweens;
    return a.model.localeCompare(b.model) || a.id.localeCompare(b.id);
  });

  return list;
}

/* -------------------------------------------------------------------------- */
/* Slicer Green-Grid Inspector Canvas Overlay                                 */
/* -------------------------------------------------------------------------- */

function drawSlicerGridInspector(
  ctx: Canvas2DContext,
  width: number,
  height: number,
  record: ContactSheetInspectionRecord | undefined,
  activeFrameIndex: number | null,
): void {
  ctx.save();
  ctx.fillStyle = '#070a12';
  ctx.fillRect(0, 0, width, height);

  if (!record) {
    ctx.fillStyle = '#cbd5e1';
    ctx.font = '600 18px "Segoe UI", system-ui, sans-serif';
    ctx.textAlign = 'center';
    ctx.textBaseline = 'middle';
    ctx.fillText(
      'No contact-sheet shot available in this project to inspect.',
      width * 0.5,
      height * 0.5,
    );
    ctx.restore();
    return;
  }

  const { shot, sourceImage, sliced } = record;
  const { layout, alignments } = sliced;

  const headerH = 44;
  const pad = 18;
  const availW = Math.max(1, width - pad * 2);
  const availH = Math.max(1, height - headerH - pad * 2);
  const scale = Math.min(availW / layout.imageWidth, availH / layout.imageHeight);
  const drawW = layout.imageWidth * scale;
  const drawH = layout.imageHeight * scale;
  const originX = Math.round((width - drawW) * 0.5);
  const originY = Math.round(headerH + (availH - drawH) * 0.5);

  // 1. Raw contact sheet rendered at full contain fit
  ctx.drawImage(sourceImage, originX, originY, drawW, drawH);

  // 2. Highlight detected outer margins in translucent warm amber
  ctx.fillStyle = 'rgba(255, 158, 68, 0.28)';
  if (layout.marginTop > 0) {
    ctx.fillRect(originX, originY, drawW, layout.marginTop * scale);
  }
  if (layout.marginBottom > 0) {
    const mh = layout.marginBottom * scale;
    ctx.fillRect(originX, originY + drawH - mh, drawW, mh);
  }
  if (layout.marginLeft > 0) {
    ctx.fillRect(originX, originY, layout.marginLeft * scale, drawH);
  }
  if (layout.marginRight > 0) {
    const mw = layout.marginRight * scale;
    ctx.fillRect(originX + drawW - mw, originY, mw, drawH);
  }

  // Outer sheet frame
  ctx.strokeStyle = 'rgba(255, 255, 255, 0.35)';
  ctx.lineWidth = 1;
  ctx.strokeRect(originX + 0.5, originY + 0.5, drawW - 1, drawH - 1);

  // 3. Crisp neon green detected cell rectangles + cell index & NCC alignment shift readouts
  let maxShiftPx = 0;
  for (let i = 0; i < layout.cells.length; i++) {
    const cell = layout.cells[i];
    const align = alignments[i] ?? { dx: 0, dy: 0, score: 1 };
    const shiftMag = Math.hypot(align.dx, align.dy);
    if (shiftMag > maxShiftPx) {
      maxShiftPx = shiftMag;
    }

    const cx = originX + cell.x * scale;
    const cy = originY + cell.y * scale;
    const cw = cell.width * scale;
    const ch = cell.height * scale;
    const isCurrent = activeFrameIndex === i;

    ctx.strokeStyle = isCurrent ? '#00e5ff' : '#22c55e';
    ctx.lineWidth = isCurrent ? 3 : 2;
    ctx.strokeRect(cx, cy, cw, ch);

    if (isCurrent) {
      ctx.fillStyle = 'rgba(0, 229, 255, 0.12)';
      ctx.fillRect(cx, cy, cw, ch);
    }

    // Top-left cell index pill
    const badgeLabel = `#${i + 1} · ${cell.width}×${cell.height}`;
    ctx.font = '700 12px ui-monospace, "Consolas", monospace';
    const topW = Math.min(cw - 8, ctx.measureText(badgeLabel).width + 12);
    ctx.fillStyle = isCurrent ? 'rgba(0, 45, 62, 0.9)' : 'rgba(6, 28, 16, 0.88)';
    ctx.fillRect(cx + 4, cy + 4, topW, 20);
    ctx.fillStyle = isCurrent ? '#67e8f9' : '#4ade80';
    ctx.textAlign = 'left';
    ctx.textBaseline = 'middle';
    ctx.fillText(badgeLabel, cx + 10, cy + 14);

    // Bottom-left NCC alignment shift pill
    const shiftLabel =
      i === 0
        ? 'REF (0.0, 0.0)'
        : `Δ(${align.dx >= 0 ? '+' : ''}${align.dx.toFixed(1)}, ${align.dy >= 0 ? '+' : ''}${align.dy.toFixed(1)}) · ${align.score.toFixed(2)}`;
    ctx.font = '600 11px ui-monospace, "Consolas", monospace';
    const botW = Math.min(cw - 8, ctx.measureText(shiftLabel).width + 12);
    ctx.fillStyle = 'rgba(8, 10, 18, 0.86)';
    ctx.fillRect(cx + 4, cy + ch - 23, botW, 19);
    ctx.fillStyle = shiftMag > 4 ? '#ffe07d' : '#cbd5e1';
    ctx.fillText(shiftLabel, cx + 10, cy + ch - 13.5);
  }

  // 4. Top Inspector Telemetry Ribbon
  ctx.fillStyle = 'rgba(9, 13, 24, 0.94)';
  ctx.fillRect(0, 0, width, headerH);
  ctx.strokeStyle = 'rgba(74, 222, 128, 0.45)';
  ctx.lineWidth = 1;
  ctx.beginPath();
  ctx.moveTo(0, headerH - 0.5);
  ctx.lineTo(width, headerH - 0.5);
  ctx.stroke();

  ctx.fillStyle = '#4ade80';
  ctx.font = '800 13px ui-monospace, "Consolas", monospace';
  ctx.textAlign = 'left';
  ctx.textBaseline = 'middle';
  ctx.fillText('SLICER GREEN-GRID INSPECTOR', 16, headerH * 0.5);

  const summary =
    `${shot.id} · ${layout.cols}×${layout.rows} (${layout.cells.length} cells) · ` +
    `Cell ${layout.cellWidth}×${layout.cellHeight} · Gutter ${layout.gutterX}/${layout.gutterY}px · ` +
    `Margins L${layout.marginLeft} R${layout.marginRight} T${layout.marginTop} B${layout.marginBottom} · ` +
    `${layout.detectedDividers ? 'AUTO-DETECTED' : 'UNIFORM'} · Max Δ ${maxShiftPx.toFixed(2)}px`;
  ctx.fillStyle = '#e2e8f0';
  ctx.font = '600 12px ui-monospace, "Consolas", monospace';
  ctx.textAlign = 'right';
  ctx.fillText(summary, width - 16, headerH * 0.5);

  ctx.restore();
}

/* -------------------------------------------------------------------------- */
/* Studio UI Controller                                                       */
/* -------------------------------------------------------------------------- */

class FrameGenStudioApp {
  private readonly queryParams: StudioQueryParams;
  private readonly canvas: HTMLCanvasElement;
  private readonly ctx: CanvasRenderingContext2D;
  private readonly compareController: AbCompareController;

  // DOM Controls
  private readonly projectSelect: HTMLSelectElement;
  private readonly variantSelect: HTMLSelectElement;
  private readonly variantHotkeyBar: HTMLElement;
  private readonly themeSelect: HTMLSelectElement;
  private readonly hudToggle: HTMLInputElement;
  private readonly casToggle: HTMLInputElement;
  private readonly casSlider: HTMLInputElement;
  private readonly casValueOutput: HTMLElement;
  private readonly exportResolutionSelect: HTMLSelectElement;
  private readonly exportFpsSelect: HTMLSelectElement;
  private readonly exportMp4Btn: HTMLButtonElement;
  private readonly cancelExportBtn: HTMLButtonElement;
  private readonly exportProgress: HTMLProgressElement;
  private readonly exportStatusText: HTMLElement;

  private readonly playPauseBtn: HTMLButtonElement;
  private readonly restartBtn: HTMLButtonElement;
  private readonly stepBackBtn: HTMLButtonElement;
  private readonly stepFwdBtn: HTMLButtonElement;
  private readonly timecodeOutput: HTMLElement;
  private readonly timelineScrub: HTMLInputElement;
  private readonly timelineMarkers: HTMLElement;
  private readonly loopToggle: HTMLInputElement;
  private readonly muteBtn: HTMLButtonElement;
  private readonly volumeSlider: HTMLInputElement;
  private readonly volumeValueOutput: HTMLElement;

  private readonly slicerInspectorBtn: HTMLButtonElement;
  private readonly slicerControlsPanel: HTMLElement;
  private readonly slicerShotSelect: HTMLSelectElement;
  private readonly slicerSummaryReadout: HTMLElement;

  private readonly studioTitleEl: HTMLElement;
  private readonly activeShotPill: HTMLElement;
  private readonly gpuStatusPill: HTMLElement;
  private readonly benchmarkOverrideBadge: HTMLElement;
  private readonly stageOverlay: HTMLElement;
  private readonly stageOverlayText: HTMLElement;
  private readonly errorBanner: HTMLElement;
  private readonly statusAnnouncer: HTMLElement;
  private readonly footerRenderStats: HTMLElement;

  // Telemetry DOM
  private readonly teleShaBadge: HTMLElement;
  private readonly teleModel: HTMLElement;
  private readonly teleMFrames: HTMLElement;
  private readonly teleEffFps: HTMLElement;
  private readonly teleGpuSpeed: HTMLElement;
  private readonly teleResUpscale: HTMLElement;
  private readonly teleShotFrame: HTMLElement;
  private readonly teleShaHash: HTMLElement;

  // Modal Dialog
  private readonly shortcutsBtn: HTMLButtonElement;
  private readonly shortcutsDialog: HTMLDialogElement;

  // Studio Runtime State
  private projectId: string;
  private manifest: ProjectManifest | null = null;
  private timeline: ShotTimelineEntry[] = [];
  private durationSec = 0;
  private frameGenIndex: ProjectFrameGenIndex | null = null;
  private assets: Record<string, LoadedShotFrames> = {};
  private contactSheetInspections = new Map<string, ContactSheetInspectionRecord>();
  private frameSequenceMetadata = new Map<string, FrameSequenceMetadataRecord>();
  private audioMixer: StudioAudioMixer | null = null;

  private activeThemeId: ThemeId = 'gta-vice';
  private hudEnabled = true;
  private casEnabled = true;
  private casStrength = 0.4;
  private slicerInspectorOpen = false;
  private selectedSlicerShotId: string | null = null;

  private isPlaying = false;
  private isExporting = false;
  private exportAbortController: AbortController | null = null;
  private currentTimeSec = 0;
  private rafId: number | null = null;
  private lastTickMs = 0;
  private lastFrameInfo: RenderedFrameInfo | null = null;
  private lastRenderMs = 0;
  private readonly needsRangeFallback: boolean;

  constructor() {
    this.queryParams = parseStudioQueryParams(window.location.search);
    this.projectId = this.queryParams.project;
    this.needsRangeFallback =
      typeof CSS !== 'undefined' && typeof CSS.supports === 'function'
        ? !CSS.supports('accent-color', 'auto')
        : false;

    this.canvas = requireElement<HTMLCanvasElement>('studio-canvas');
    if (this.canvas.width <= 0 || this.canvas.height <= 0) {
      this.canvas.width = PREVIEW_WIDTH;
      this.canvas.height = PREVIEW_HEIGHT;
    }
    const ctx = this.canvas.getContext('2d', { willReadFrequently: true });
    if (!ctx) {
      throw new Error('Failed to initialize Canvas 2D rendering context.');
    }
    this.ctx = ctx;

    // Resolve all DOM controls
    this.projectSelect = requireElement<HTMLSelectElement>('project-select');
    this.variantSelect = requireElement<HTMLSelectElement>('variant-select');
    this.variantHotkeyBar = requireElement<HTMLElement>('variant-hotkey-bar');
    this.themeSelect = requireElement<HTMLSelectElement>('theme-select');
    this.hudToggle = requireElement<HTMLInputElement>('hud-toggle');
    this.casToggle = requireElement<HTMLInputElement>('cas-toggle');
    this.casSlider = requireElement<HTMLInputElement>('cas-slider');
    this.casValueOutput = requireElement<HTMLElement>('cas-value');
    this.exportResolutionSelect = requireElement<HTMLSelectElement>('export-resolution');
    this.exportFpsSelect = requireElement<HTMLSelectElement>('export-fps');
    this.exportMp4Btn = requireElement<HTMLButtonElement>('export-mp4-btn');
    this.cancelExportBtn = requireElement<HTMLButtonElement>('cancel-export-btn');
    this.exportProgress = requireElement<HTMLProgressElement>('export-progress');
    this.exportStatusText = requireElement<HTMLElement>('export-status-text');

    this.playPauseBtn = requireElement<HTMLButtonElement>('play-pause-btn');
    this.restartBtn = requireElement<HTMLButtonElement>('restart-btn');
    this.stepBackBtn = requireElement<HTMLButtonElement>('step-back-btn');
    this.stepFwdBtn = requireElement<HTMLButtonElement>('step-fwd-btn');
    this.timecodeOutput = requireElement<HTMLElement>('timecode-output');
    this.timelineScrub = requireElement<HTMLInputElement>('timeline-scrub');
    this.timelineMarkers = requireElement<HTMLElement>('timeline-shot-markers');
    this.loopToggle = requireElement<HTMLInputElement>('loop-toggle');
    this.muteBtn = requireElement<HTMLButtonElement>('mute-btn');
    this.volumeSlider = requireElement<HTMLInputElement>('volume-slider');
    this.volumeValueOutput = requireElement<HTMLElement>('volume-value');

    this.slicerInspectorBtn = requireElement<HTMLButtonElement>('slicer-inspector-btn');
    this.slicerControlsPanel = requireElement<HTMLElement>('slicer-controls-panel');
    this.slicerShotSelect = requireElement<HTMLSelectElement>('slicer-shot-select');
    this.slicerSummaryReadout = requireElement<HTMLElement>('slicer-summary-readout');

    this.studioTitleEl = requireElement<HTMLElement>('studio-title');
    this.activeShotPill = requireElement<HTMLElement>('active-shot-pill');
    this.gpuStatusPill = requireElement<HTMLElement>('gpu-status-pill');
    this.benchmarkOverrideBadge = requireElement<HTMLElement>('benchmark-override-badge');
    this.stageOverlay = requireElement<HTMLElement>('stage-overlay');
    this.stageOverlayText = requireElement<HTMLElement>('stage-overlay-text');
    this.errorBanner = requireElement<HTMLElement>('error-banner');
    this.statusAnnouncer = requireElement<HTMLElement>('status-announcer');
    this.footerRenderStats = requireElement<HTMLElement>('footer-render-stats');

    this.teleShaBadge = requireElement<HTMLElement>('tele-sha-badge');
    this.teleModel = requireElement<HTMLElement>('tele-model');
    this.teleMFrames = requireElement<HTMLElement>('tele-m-frames');
    this.teleEffFps = requireElement<HTMLElement>('tele-eff-fps');
    this.teleGpuSpeed = requireElement<HTMLElement>('tele-gpu-speed');
    this.teleResUpscale = requireElement<HTMLElement>('tele-res-upscale');
    this.teleShotFrame = requireElement<HTMLElement>('tele-shot-frame');
    this.teleShaHash = requireElement<HTMLElement>('tele-sha-hash');

    this.shortcutsBtn = requireElement<HTMLButtonElement>('shortcuts-btn');
    this.shortcutsDialog = requireElement<HTMLDialogElement>('shortcuts-dialog');

    // Initialize interactive A/B Wipe & 2x2 Quad comparison controller
    this.compareController = new AbCompareController({
      elements: {
        canvas: this.canvas,
        wipeSlider: requireElement<HTMLInputElement>('ab-wipe-slider'),
        wipeValueOutput: requireElement<HTMLElement>('ab-wipe-value'),
        abSelectA: requireElement<HTMLSelectElement>('ab-select-a'),
        abSelectB: requireElement<HTMLSelectElement>('ab-select-b'),
        quadSelects: [
          requireElement<HTMLSelectElement>('quad-slot-0'),
          requireElement<HTMLSelectElement>('quad-slot-1'),
          requireElement<HTMLSelectElement>('quad-slot-2'),
          requireElement<HTMLSelectElement>('quad-slot-3'),
        ],
        modeButtons: {
          single: requireElement<HTMLButtonElement>('mode-single-btn'),
          quad: requireElement<HTMLButtonElement>('mode-quad-btn'),
          ab: requireElement<HTMLButtonElement>('mode-ab-btn'),
        },
        abControlsPanel: requireElement<HTMLElement>('ab-controls-panel'),
        quadControlsPanel: requireElement<HTMLElement>('quad-controls-panel'),
      },
      initialWipeRatio: this.queryParams.wipeRatio ?? 0.5,
      onChange: (_state, reason) => {
        if (reason === 'mode') {
          if (this.slicerInspectorOpen) {
            this.setSlicerInspectorOpen(false);
          }
          const modeLabel =
            this.compareController.getState().mode === 'quad'
              ? '2 by 2 Quad Compare'
              : this.compareController.getState().mode === 'ab'
                ? 'A/B Split Wipe'
                : 'Single View';
          this.announce(`View mode switched to ${modeLabel}.`);
        }
        this.syncVariantSelectorUi();
        this.updateTelemetryPanel();
        this.renderCurrentFrame();
      },
    });

    this.populateThemeSelect();
    this.applyInitialControlQueryParams();
    this.setupDialogProgressiveFallbacks();
    this.bindControls();
    this.registerWindowHooks();
  }

  async boot(): Promise<void> {
    window.__STUDIO_READY__ = false;

    if (this.queryParams.autoExport) {
      window.addEventListener('error', (ev) => {
        void reportExportErrorToServer(ev.message || 'Uncaught window error during auto export');
      });
      window.addEventListener('unhandledrejection', (ev) => {
        const msg = ev.reason instanceof Error ? ev.reason.message : String(ev.reason);
        void reportExportErrorToServer(msg || 'Unhandled rejection during auto export');
      });
    }

    try {
      await this.loadProjectList();
      await this.loadProject(this.projectId, true);
      window.__STUDIO_READY__ = true;

      if (this.queryParams.autoExport) {
        await this.runExport({
          upload: true,
          autoDownload: false,
          uploadName: this.queryParams.exportName,
          resolution: this.queryParams.resolution,
          fps: this.queryParams.fps,
        });
      }
    } catch (err) {
      const message = err instanceof Error ? err.message : String(err);
      this.showError(message);
      this.hideOverlay();
      if (this.queryParams.autoExport) {
        await reportExportErrorToServer(message);
      }
    }
  }

  /* ---------------------------------------------------------------------- */
  /* Project Discovery, Loading & Preloading                                */
  /* ---------------------------------------------------------------------- */

  private async loadProjectList(): Promise<void> {
    let projects: StudioProjectListItem[] = [];
    try {
      const res = await fetch('/api/projects');
      if (res.ok) {
        const data = (await res.json()) as { projects?: StudioProjectListItem[] };
        if (Array.isArray(data.projects)) {
          projects = data.projects;
        }
      }
    } catch {
      // Static server fallback without API middleware
    }

    if (projects.length === 0) {
      projects = [
        {
          id: this.projectId,
          title:
            this.projectId === DEFAULT_PROJECT_ID
              ? 'Vice Sunset — Causeway Pursuit'
              : this.projectId,
          theme: 'gta-vice',
          path: `/projects/${encodeURIComponent(this.projectId)}/project.json`,
        },
      ];
    } else if (!this.queryParams.projectExplicit && !projects.some((p) => p.id === this.projectId)) {
      this.projectId = projects[0].id;
    }

    this.projectSelect.textContent = '';
    for (const proj of projects) {
      const opt = document.createElement('option');
      opt.value = proj.id;
      opt.textContent = `${proj.title} (${proj.id})`;
      this.projectSelect.appendChild(opt);
    }
    if (this.queryParams.projectExplicit && !projects.some((p) => p.id === this.projectId)) {
      const opt = document.createElement('option');
      opt.value = this.projectId;
      opt.textContent = this.projectId;
      this.projectSelect.appendChild(opt);
    }
    this.projectSelect.value = this.projectId;
  }

  private async loadProject(projectId: string, applyInitialQueryOverrides: boolean): Promise<void> {
    this.pausePlayback();
    this.clearError();
    this.showOverlay(`Loading project "${projectId}"…`);

    this.projectId = projectId;
    this.projectSelect.value = projectId;
    this.assets = {};
    this.contactSheetInspections.clear();
    this.frameSequenceMetadata.clear();
    this.frameGenIndex = null;

    if (this.audioMixer) {
      await this.audioMixer.dispose();
    }
    this.audioMixer = new StudioAudioMixer({
      masterGain: Number(this.volumeSlider.value) / 100,
      muted: this.muteBtn.getAttribute('aria-pressed') === 'true',
      resolveAssetUrl: (src) => resolveProjectAssetUrl(this.projectId, src),
    });

    // 1. Fetch & validate project.json
    const manifestUrl = `/projects/${encodeURIComponent(projectId)}/project.json`;
    const manifestRes = await fetch(manifestUrl);
    if (!manifestRes.ok) {
      throw new Error(
        `Failed to load project manifest at "${manifestUrl}" (HTTP ${manifestRes.status}).`,
      );
    }
    const rawJson: unknown = await manifestRes.json();
    const validation = validateProjectManifest(rawJson);
    if (!validation.valid || !validation.manifest) {
      throw new Error(
        `Invalid project.json for "${projectId}": ${validation.errors.slice(0, 4).join('; ')}`,
      );
    }

    const effectiveManifest = applyInitialQueryOverrides
      ? applyManifestQueryOverrides(validation.manifest, this.queryParams)
      : validation.manifest;
    this.manifest = effectiveManifest;
    this.timeline = computeShotTimeline(effectiveManifest);
    this.durationSec = computeProjectDurationSec(effectiveManifest);
    this.currentTimeSec = 0;

    // Update page & stage titles
    this.studioTitleEl.textContent = effectiveManifest.title;
    document.title = `${effectiveManifest.title} | Frame-Gen Studio`;

    // Sync benchmark override indicator badge
    this.updateBenchmarkOverrideBadge(applyInitialQueryOverrides);

    // Resolve active theme, CAS, and HUD defaults
    const manifestTheme = resolveProjectThemeId(effectiveManifest);
    this.activeThemeId =
      applyInitialQueryOverrides && this.queryParams.theme
        ? this.queryParams.theme
        : manifestTheme;
    this.themeSelect.value = this.activeThemeId;

    const defaultCas = effectiveManifest.defaultVfx?.casSharpen ?? 0.4;
    if (applyInitialQueryOverrides && this.queryParams.casStrength !== undefined) {
      this.casStrength = this.queryParams.casStrength;
      this.casEnabled = this.casStrength > 0;
    } else {
      this.casStrength = defaultCas;
      this.casEnabled = defaultCas > 0;
    }
    this.syncCasControlsUi();

    if (applyInitialQueryOverrides && this.queryParams.hudEnabled !== undefined) {
      this.hudEnabled = this.queryParams.hudEnabled;
      this.hudToggle.checked = this.hudEnabled;
    }

    // 2. Fetch FrameGen variant index from API (with static fallback)
    this.frameGenIndex = await this.fetchFrameGenIndex(projectId);
    const gpuLabel =
      this.frameGenIndex?.gpuName ||
      Object.values(this.frameGenIndex?.shots ?? {})
        .flatMap((s) => s.variants)
        .find((v) => v.telemetry.gpuName && v.telemetry.gpuName !== 'CPU / Raw Bypass')?.telemetry
        .gpuName;
    this.gpuStatusPill.textContent = gpuLabel ? `GPU: ${gpuLabel}` : 'GPU: Browser Canvas Fallback';

    // 3. Preload all shot visual assets (stills, in-browser sliced contact sheets, GPU frame sequences)
    await this.preloadProjectAssets(effectiveManifest, this.frameGenIndex);

    if (!gpuLabel) {
      const videoGenGpu = Array.from(this.frameSequenceMetadata.values())
        .map((m) => m.telemetry?.gpuName)
        .find((name) => name && name !== 'Unknown GPU');
      if (videoGenGpu) {
        this.gpuStatusPill.textContent = `GPU: ${videoGenGpu}`;
      }
    }

    // 4. Populate discovered variants across Single / A/B / Quad controllers
    const discoveredVariants = buildDiscoveredVariants(
      effectiveManifest,
      this.frameGenIndex,
      applyInitialQueryOverrides ? this.queryParams.sourceFps : undefined,
      this.frameSequenceMetadata,
    );

    // Ensure every un-upscaled raw variant ID maps cleanly to rawKeyframes on partially swept shots
    // so selecting a disk M=0 ID never falls through to asset.neuralFrames.
    const rawVariantIds = discoveredVariants.filter((v) => v.isRaw).map((v) => v.id);
    if (rawVariantIds.length > 0) {
      for (const shotAsset of Object.values(this.assets)) {
        if (!shotAsset?.rawKeyframes || shotAsset.rawKeyframes.length === 0) {
          continue;
        }
        const mergedVariants: Record<string, readonly FrameSourceImage[]> = {
          ...(shotAsset.variants ?? {}),
        };
        let mutated = false;
        for (const rawId of rawVariantIds) {
          if (!mergedVariants[rawId]) {
            mergedVariants[rawId] = shotAsset.rawKeyframes;
            mutated = true;
          }
        }
        if (mutated) {
          shotAsset.variants = mergedVariants;
        }
      }
    }

    const preferredSingle = applyInitialQueryOverrides
      ? this.queryParams.variant
      : undefined;

    this.compareController.setVariants(discoveredVariants, {
      mode: applyInitialQueryOverrides ? this.queryParams.mode : undefined,
      singleVariantId: preferredSingle,
      abVariantA: applyInitialQueryOverrides ? this.queryParams.ab?.[0] : undefined,
      abVariantB: applyInitialQueryOverrides ? this.queryParams.ab?.[1] : undefined,
      wipeRatio: applyInitialQueryOverrides ? this.queryParams.wipeRatio : undefined,
      quadSlots: applyInitialQueryOverrides ? this.queryParams.quad : undefined,
      resetSelections: true,
    });

    this.populateVariantControls(discoveredVariants);
    this.populateSlicerShotSelect();
    this.renderTimelineMarkers();
    this.syncTimelineScrubUi();
    this.updateTelemetryPanel();
    this.renderCurrentFrame();
    this.hideOverlay();
    this.announce(
      `Loaded ${effectiveManifest.title} with ${discoveredVariants.length} variant${discoveredVariants.length === 1 ? '' : 's'}.`,
    );
  }

  private async fetchFrameGenIndex(projectId: string): Promise<ProjectFrameGenIndex | null> {
    const urls = [
      `/api/framegen?name=${encodeURIComponent(projectId)}`,
      `/projects/${encodeURIComponent(projectId)}/.framegen/index.json`,
    ];
    for (const url of urls) {
      try {
        const res = await fetch(url);
        if (!res.ok) continue;
        const parsed = (await res.json()) as Partial<ProjectFrameGenIndex>;
        if (parsed && parsed.version === 1 && parsed.shots && typeof parsed.shots === 'object') {
          return parsed as ProjectFrameGenIndex;
        }
      } catch {
        // Try next URL
      }
    }
    return null;
  }

  private async preloadProjectAssets(
    manifest: ProjectManifest,
    frameGenIndex: ProjectFrameGenIndex | null,
  ): Promise<void> {
    const totalShots = manifest.shots.length;

    for (let sIdx = 0; sIdx < totalShots; sIdx++) {
      const shot = manifest.shots[sIdx];
      this.showOverlay(
        `Preloading shot ${sIdx + 1}/${totalShots}: ${shot.label ?? shot.id}…`,
      );

      if (shot.type === 'title_card') {
        if (shot.backgroundAsset) {
          try {
            const img = await loadDecodedImage(
              resolveProjectAssetUrl(this.projectId, shot.backgroundAsset),
            );
            this.assets[shot.id] = { stillImage: img };
          } catch {
            this.assets[shot.id] = { stillImage: null };
          }
        }
        continue;
      }

      if (shot.type === 'parallax_still') {
        try {
          const img = await loadDecodedImage(resolveProjectAssetUrl(this.projectId, shot.src));
          this.assets[shot.id] = { stillImage: img };
        } catch {
          this.assets[shot.id] = { stillImage: null };
        }
        continue;
      }

      if (shot.type === 'contact_sheet') {
        await this.preloadContactSheetShot(shot, frameGenIndex?.shots[shot.id]);
        continue;
      }

      if (shot.type === 'frame_sequence') {
        await this.preloadFrameSequenceShot(shot, frameGenIndex?.shots[shot.id]);
      }
    }
  }

  private async preloadContactSheetShot(
    shot: ContactSheetShot,
    shotFrameGen: FrameGenShotManifest | undefined,
  ): Promise<void> {
    let rawKeyframes: FrameSourceImage[] = [];

    try {
      const sheetUrl = resolveProjectAssetUrl(this.projectId, shot.src);
      const sheetImage = await loadDecodedImage(sheetUrl);
      const pixelBuffer = imageToPixelBuffer(sheetImage);
      const sliced = sliceContactSheet(pixelBuffer, {
        ...shot.grid,
        ...shot.sliceOptions,
      });
      this.contactSheetInspections.set(shot.id, {
        shot,
        sourceImage: sheetImage,
        sliced,
      });
      rawKeyframes = sliced.frames.map((frameBuf) => pixelBufferToCanvas(frameBuf));
    } catch {
      rawKeyframes = [];
    }

    const variantsMap: Record<string, readonly FrameSourceImage[]> = {};
    if (rawKeyframes.length > 0) {
      variantsMap.raw = rawKeyframes;
    }

    let defaultNeuralFrames: readonly FrameSourceImage[] | undefined;

    if (shotFrameGen && shotFrameGen.variants.length > 0) {
      for (const variant of shotFrameGen.variants) {
        const frames = await this.loadVariantFrames(variant);
        if (frames.length > 0) {
          variantsMap[variant.variantId] = frames;
          if (
            variant.variantId === shotFrameGen.defaultVariantId ||
            (!defaultNeuralFrames && variant.inbetweens > 0)
          ) {
            defaultNeuralFrames = frames;
          }
          if (rawKeyframes.length === 0 && variant.inbetweens === 0 && !variant.upscale?.enabled) {
            rawKeyframes = [...frames];
            variantsMap.raw = frames;
          }
        }
      }
    }

    this.assets[shot.id] = {
      rawKeyframes,
      neuralFrames: defaultNeuralFrames,
      variants: variantsMap,
    };
  }

  private async preloadFrameSequenceShot(
    shot: Extract<ProjectShot, { type: 'frame_sequence' }>,
    shotFrameGen: FrameGenShotManifest | undefined,
  ): Promise<void> {
    const baseDirUrl = resolveProjectAssetUrl(this.projectId, shot.framesDir);
    let filenames: string[] = [];
    let keyframeSha256Preview: string | undefined;
    let frameWidth: number | undefined = shot.videoGen?.width;
    let frameHeight: number | undefined = shot.videoGen?.height;
    let videoGenTelemetry: VideoGenTelemetry | undefined;

    if (shot.frameFiles && shot.frameFiles.length > 0) {
      filenames = shot.frameFiles;
    } else {
      // Inspect keyframes.json emitted by ComfyUiWan22Backend / nodeSlice when available
      try {
        const kfRes = await fetch(joinUrlPath(baseDirUrl, 'keyframes.json'));
        if (kfRes.ok) {
          const parsed = (await kfRes.json()) as Partial<KeyframesManifest>;
          if (Array.isArray(parsed.keyframes) && parsed.keyframes.length > 0) {
            const manifestFiles = parsed.keyframes
              .map((k) => (typeof k?.filename === 'string' ? k.filename.trim() : ''))
              .filter((f) => f.length > 0);
            if (manifestFiles.length > 0) {
              filenames = manifestFiles;
            }
            const firstSha = parsed.keyframes[0]?.sha256;
            if (typeof firstSha === 'string' && firstSha.length > 0) {
              keyframeSha256Preview = firstSha.slice(0, 16);
            }
          }
          if (typeof parsed.frameWidth === 'number' && parsed.frameWidth > 0) {
            frameWidth = parsed.frameWidth;
          }
          if (typeof parsed.frameHeight === 'number' && parsed.frameHeight > 0) {
            frameHeight = parsed.frameHeight;
          }
        }
      } catch {
        // Fall back to canonical 0001.png..000K.png filenames below
      }

      if (filenames.length === 0) {
        filenames = Array.from(
          { length: shot.frameCount },
          (_, i) => `${String(i + 1).padStart(4, '0')}.png`,
        );
      }
    }

    // Best-effort VideoGen telemetry load (.videogen/<shotId>/frames/videogen.json)
    if (shot.videoGen || shot.framesDir.includes('.videogen')) {
      try {
        const vgRes = await fetch(joinUrlPath(baseDirUrl, 'videogen.json'));
        if (vgRes.ok) {
          const parsed = (await vgRes.json()) as Partial<VideoGenTelemetry>;
          if (parsed && typeof parsed.backend === 'string' && typeof parsed.frames === 'number') {
            videoGenTelemetry = parsed as VideoGenTelemetry;
            if (parsed.width && parsed.width > 0) frameWidth = parsed.width;
            if (parsed.height && parsed.height > 0) frameHeight = parsed.height;
          }
        }
      } catch {
        // Optional telemetry file
      }
    }

    // Load first frame to fail fast cleanly when frames have not been generated yet,
    // then preload remaining frames concurrently.
    let rawKeyframes: FrameSourceImage[] = [];
    if (filenames.length > 0) {
      try {
        const firstImg = await loadDecodedImage(joinUrlPath(baseDirUrl, filenames[0]));
        if (!frameWidth && firstImg.naturalWidth > 0) frameWidth = firstImg.naturalWidth;
        if (!frameHeight && firstImg.naturalHeight > 0) frameHeight = firstImg.naturalHeight;
        if (filenames.length === 1) {
          rawKeyframes = [firstImg];
        } else {
          const rest = await runWithConcurrency(
            filenames.slice(1),
            IMAGE_PRELOAD_CONCURRENCY,
            (file) => loadDecodedImage(joinUrlPath(baseDirUrl, file)),
          );
          rawKeyframes = [firstImg, ...rest];
        }
      } catch {
        rawKeyframes = [];
      }
    }

    const variantsMap: Record<string, readonly FrameSourceImage[]> = {};
    if (rawKeyframes.length > 0) {
      variantsMap.raw = rawKeyframes;
    }

    let defaultNeuralFrames: readonly FrameSourceImage[] | undefined;
    if (shotFrameGen && shotFrameGen.variants.length > 0) {
      for (const variant of shotFrameGen.variants) {
        const frames = await this.loadVariantFrames(variant);
        if (frames.length > 0) {
          variantsMap[variant.variantId] = frames;
          if (
            variant.variantId === shotFrameGen.defaultVariantId ||
            (!defaultNeuralFrames && variant.inbetweens > 0)
          ) {
            defaultNeuralFrames = frames;
          }
          if (rawKeyframes.length === 0 && variant.inbetweens === 0 && !variant.upscale?.enabled) {
            rawKeyframes = [...frames];
            variantsMap.raw = frames;
          }
        }
      }
    }

    this.frameSequenceMetadata.set(shot.id, {
      telemetry: videoGenTelemetry,
      keyframeSha256Preview,
      width: frameWidth,
      height: frameHeight,
      loadedFrameCount: rawKeyframes.length,
    });

    this.assets[shot.id] = {
      rawKeyframes,
      neuralFrames: defaultNeuralFrames,
      variants: variantsMap,
    };
  }

  private async loadVariantFrames(
    variant: FrameGenVariantEntry,
  ): Promise<HTMLImageElement[]> {
    const dirUrl = resolveProjectAssetUrl(this.projectId, variant.framesDir);
    let files = variant.frameFiles;

    // Fallback: inspect variant's frames.json if frameFiles list was omitted
    if (!files || files.length === 0) {
      try {
        const metaRes = await fetch(joinUrlPath(dirUrl, 'frames.json'));
        if (metaRes.ok) {
          const meta = (await metaRes.json()) as {
            variants?: FrameGenVariantEntry[];
            frameFiles?: string[];
          };
          const matched = meta.variants?.find((v) => v.variantId === variant.variantId);
          files = matched?.frameFiles ?? meta.frameFiles ?? [];
        }
      } catch {
        files = [];
      }
    }

    if (!files || files.length === 0) {
      return [];
    }

    try {
      return await runWithConcurrency(files, IMAGE_PRELOAD_CONCURRENCY, (file) =>
        loadDecodedImage(joinUrlPath(dirUrl, file)),
      );
    } catch {
      return [];
    }
  }

  /* ---------------------------------------------------------------------- */
  /* Compositor Frame Rendering (Live Preview + Export)                     */
  /* ---------------------------------------------------------------------- */

  private buildBaseRenderOptions(): RenderProjectFrameOptions {
    if (!this.manifest) {
      throw new Error('Cannot render frame before a project manifest is loaded.');
    }
    const compareState = this.compareController.getState();
    const activeVariant = this.compareController.getVariantById(compareState.singleVariantId);
    const forceRaw = activeVariant
      ? activeVariant.isRaw && activeVariant.id === 'raw'
      : compareState.singleVariantId === 'raw';

    return {
      manifest: this.manifest,
      resolveTheme,
      themeOverride: this.activeThemeId,
      assets: this.assets as ShotAssetMap,
      activeVariantId: forceRaw ? undefined : compareState.singleVariantId,
      forceRawKeyframes: forceRaw,
      vfxOverride: {
        casSharpen: this.casEnabled ? this.casStrength : 0,
      },
      disableHud: !this.hudEnabled,
      disableCas: !this.casEnabled || this.casStrength <= 0,
      disableSubtitles: this.queryParams.benchmarkOnly,
    };
  }

  private renderSceneToContext(
    ctx: Canvas2DContext,
    width: number,
    height: number,
    timeSec: number,
    allowSlicerOverlay: boolean,
  ): RenderedFrameInfo | null {
    if (!this.manifest) {
      ctx.fillStyle = '#080710';
      ctx.fillRect(0, 0, width, height);
      return null;
    }

    if (allowSlicerOverlay && this.slicerInspectorOpen) {
      const record = this.resolveActiveSlicerInspectionRecord(timeSec);
      let activeCellIndex: number | null = null;
      if (record) {
        const win = resolveShotAtTime(this.manifest, timeSec);
        if (win && win.shot.id === record.shot.id) {
          activeCellIndex = mapTimeToFrameIndex(
            win.localTimeSec,
            win.durationSec,
            record.sliced.layout.cells.length,
            Boolean(record.shot.pingPong),
            record.shot.loopCount ?? 1,
          );
        }
      }
      drawSlicerGridInspector(ctx, width, height, record, activeCellIndex);
      this.updateSlicerSummaryText(record);
      return null;
    }

    const baseOptions = this.buildBaseRenderOptions();
    const compareState = this.compareController.getState();
    const activeShotWindow = resolveShotAtTime(this.manifest, timeSec);
    const activeSourceFps =
      activeShotWindow &&
      (activeShotWindow.shot.type === 'contact_sheet' ||
        activeShotWindow.shot.type === 'frame_sequence')
        ? activeShotWindow.shot.sourceFps
        : this.queryParams.sourceFps;

    if (compareState.mode === 'quad') {
      renderQuadCompareFrame(ctx, width, height, timeSec, {
        slots: this.compareController.buildQuadCompareSlots(activeSourceFps),
        baseRenderOptions: baseOptions,
        audioPolicy: 'single-external',
      });
      return null;
    }

    if (compareState.mode === 'ab') {
      const { left, right } = this.compareController.buildAbWipeSides(activeSourceFps);
      renderAbWipeFrame(ctx, width, height, timeSec, {
        left,
        right,
        splitRatio: compareState.wipeRatio,
        baseRenderOptions: baseOptions,
      });
      return null;
    }

    return renderProjectFrame(ctx, width, height, timeSec, baseOptions);
  }

  private renderCurrentFrame(): void {
    const start = performance.now();
    this.lastFrameInfo = this.renderSceneToContext(
      this.ctx,
      this.canvas.width,
      this.canvas.height,
      this.currentTimeSec,
      true,
    );
    this.lastRenderMs = performance.now() - start;

    this.syncLiveFrameReadouts();
  }

  /* ---------------------------------------------------------------------- */
  /* Playback Clock & Synchronized Single WebAudio                          */
  /* ---------------------------------------------------------------------- */

  private async startPlayback(): Promise<void> {
    if (!this.manifest || this.durationSec <= 0 || this.isExporting) {
      return;
    }
    if (this.currentTimeSec >= this.durationSec - 0.01) {
      this.currentTimeSec = 0;
    }

    this.isPlaying = true;
    this.lastTickMs = performance.now();
    this.syncPlayButtonUi();

    if (this.audioMixer && this.manifest.audioTracks && this.manifest.audioTracks.length > 0) {
      try {
        await this.audioMixer.startPlayback(this.manifest.audioTracks, this.currentTimeSec, {
          ignoreMissingExternal: true,
          totalDurationSec: this.durationSec,
        });
      } catch {
        // Continue silent visual playback if browser autoplay policy blocks AudioContext
      }
    }

    if (this.rafId === null) {
      this.rafId = requestAnimationFrame(this.onAnimationFrame);
    }
  }

  private pausePlayback(): void {
    this.isPlaying = false;
    if (this.rafId !== null) {
      cancelAnimationFrame(this.rafId);
      this.rafId = null;
    }
    this.audioMixer?.stopPlayback();
    this.syncPlayButtonUi();
  }

  private togglePlayback(): void {
    if (this.isPlaying) {
      this.pausePlayback();
    } else {
      void this.startPlayback();
    }
  }

  private seekTo(targetSec: number, restartAudioIfPlaying = true): void {
    const clamped = Math.max(0, Math.min(this.durationSec, targetSec));
    this.currentTimeSec = clamped;
    this.syncTimelineScrubUi();
    this.renderCurrentFrame();

    if (
      this.isPlaying &&
      restartAudioIfPlaying &&
      this.audioMixer &&
      this.manifest?.audioTracks?.length
    ) {
      void this.audioMixer
        .startPlayback(this.manifest.audioTracks, this.currentTimeSec, {
          ignoreMissingExternal: true,
          totalDurationSec: this.durationSec,
        })
        .catch(() => {});
    }
  }

  private readonly onAnimationFrame = (nowMs: number): void => {
    if (!this.isPlaying) {
      this.rafId = null;
      return;
    }

    const dtSec = Math.min(0.1, Math.max(0, (nowMs - this.lastTickMs) / 1000));
    this.lastTickMs = nowMs;
    this.currentTimeSec += dtSec;

    if (this.currentTimeSec >= this.durationSec) {
      if (this.loopToggle.checked && this.durationSec > 0) {
        this.currentTimeSec = this.currentTimeSec % this.durationSec;
        if (this.audioMixer && this.manifest?.audioTracks?.length) {
          void this.audioMixer
            .startPlayback(this.manifest.audioTracks, this.currentTimeSec, {
              ignoreMissingExternal: true,
              totalDurationSec: this.durationSec,
            })
            .catch(() => {});
        }
      } else {
        this.currentTimeSec = this.durationSec;
        this.syncTimelineScrubUi();
        this.renderCurrentFrame();
        this.pausePlayback();
        return;
      }
    }

    this.syncTimelineScrubUi();
    this.renderCurrentFrame();
    this.rafId = requestAnimationFrame(this.onAnimationFrame);
  };

  /* ---------------------------------------------------------------------- */
  /* WebCodecs MP4 Export (Interactive & Headless)                          */
  /* ---------------------------------------------------------------------- */

  private async runExport(overrides?: StudioExportOverrides): Promise<ProjectExportResult> {
    if (!this.manifest) {
      throw new Error('Cannot export MP4 before a project is loaded.');
    }
    if (this.isExporting) {
      throw new Error('An MP4 export is already in progress.');
    }

    this.pausePlayback();
    this.clearError();
    this.isExporting = true;
    this.exportAbortController = new AbortController();
    this.exportMp4Btn.disabled = true;
    this.cancelExportBtn.hidden = false;
    this.exportProgress.value = 0;

    const resolution = overrides?.resolution ?? resolveExportResolution(this.exportResolutionSelect.value);
    const fps = overrides?.fps ?? clampExportFps(Number(this.exportFpsSelect.value), 30);
    const upload = overrides?.upload ?? false;
    const autoDownload = overrides?.autoDownload ?? !upload;

    const modeSuffix =
      this.compareController.getState().mode === 'quad'
        ? 'quad'
        : this.compareController.getState().mode === 'ab'
          ? 'ab-wipe'
          : this.compareController.getState().singleVariantId;
    const defaultExportName = `${this.manifest.id}-${modeSuffix}-${resolution}-${fps}fps.mp4`;
    const uploadName = overrides?.uploadName ?? defaultExportName;

    const onProgress = (info: ExportProgressInfo): void => {
      this.exportProgress.value = info.percent;
      this.exportProgress.textContent = `${info.percent}%`;
      this.exportStatusText.textContent = info.message;
    };

    try {
      const result = await exportProjectToMp4({
        manifest: this.manifest,
        durationSec: this.durationSec,
        resolution,
        fps,
        audioMixer: this.audioMixer ?? undefined,
        autoDownload,
        upload,
        uploadName,
        signal: this.exportAbortController.signal,
        onProgress,
        renderFrame: (ctx, width, height, timeSec) => {
          this.renderSceneToContext(ctx, width, height, timeSec, false);
        },
      });

      const mb = (result.sizeBytes / (1024 * 1024)).toFixed(2);
      const summary = result.savedPath
        ? `Saved ${result.filename} (${mb} MB, ${result.width}×${result.height} @ ${result.fps} FPS).`
        : `Exported ${result.filename} (${mb} MB, ${result.width}×${result.height} @ ${result.fps} FPS).`;
      this.exportStatusText.textContent = summary;
      this.announce(summary);
      return result;
    } catch (err) {
      const message = err instanceof Error ? err.message : String(err);
      this.exportStatusText.textContent = `Export failed: ${message}`;
      this.showError(`MP4 Export Error: ${message}`);
      throw err;
    } finally {
      this.isExporting = false;
      this.exportAbortController = null;
      this.exportMp4Btn.disabled = false;
      this.cancelExportBtn.hidden = true;
    }
  }

  /* ---------------------------------------------------------------------- */
  /* UI Population & Synchronization                                        */
  /* ---------------------------------------------------------------------- */

  private populateThemeSelect(): void {
    this.themeSelect.textContent = '';
    for (const theme of listThemes()) {
      const opt = document.createElement('option');
      opt.value = theme.id;
      opt.textContent = theme.name;
      this.themeSelect.appendChild(opt);
    }
  }

  private applyInitialControlQueryParams(): void {
    if (this.queryParams.resolution) {
      this.exportResolutionSelect.value = this.queryParams.resolution;
    }
    if (this.queryParams.fps) {
      this.exportFpsSelect.value = String(this.queryParams.fps);
    }
    if (this.queryParams.hudEnabled !== undefined) {
      this.hudEnabled = this.queryParams.hudEnabled;
      this.hudToggle.checked = this.hudEnabled;
    }
    this.syncRangeFallbackVar(this.volumeSlider);
    this.syncRangeFallbackVar(this.casSlider);
    this.syncRangeFallbackVar(this.timelineScrub);
  }

  private populateVariantControls(variants: readonly VariantOption[]): void {
    this.variantSelect.textContent = '';
    for (const v of variants) {
      const opt = document.createElement('option');
      opt.value = v.id;
      opt.textContent = v.label;
      this.variantSelect.appendChild(opt);
    }

    // Populate quick-switch hotkey pills [1]..[5]
    this.variantHotkeyBar.textContent = '';
    const quickVariants = variants.slice(0, 5);
    quickVariants.forEach((v, idx) => {
      const btn = document.createElement('button');
      btn.type = 'button';
      btn.className = 'hotkey-pill';
      btn.dataset.variantId = v.id;

      const dot = document.createElement('span');
      dot.className = 'hotkey-dot';
      dot.style.backgroundColor = v.accentColor;
      dot.setAttribute('aria-hidden', 'true');

      const kbd = document.createElement('kbd');
      kbd.textContent = String(idx + 1);

      const labelSpan = document.createElement('span');
      labelSpan.textContent = v.shortLabel;

      btn.append(dot, kbd, labelSpan);
      btn.addEventListener('click', () => {
        this.switchLiveVariant(v.id);
      });
      this.variantHotkeyBar.appendChild(btn);
    });

    this.syncVariantSelectorUi();
  }

  private syncVariantSelectorUi(): void {
    const activeId = this.compareController.getState().singleVariantId;
    if (this.variantSelect.value !== activeId) {
      this.variantSelect.value = activeId;
    }
    const pills = this.variantHotkeyBar.querySelectorAll<HTMLButtonElement>('.hotkey-pill');
    for (const pill of pills) {
      const active = pill.dataset.variantId === activeId;
      pill.classList.toggle('is-active', active);
      pill.setAttribute('aria-pressed', active ? 'true' : 'false');
    }
  }

  private switchLiveVariant(variantId: string): void {
    const resolved = resolveVariantId(variantId, this.compareController.getVariants());
    if (!resolved) {
      return;
    }
    this.compareController.setSingleVariant(resolved);
    if (this.compareController.getState().mode !== 'single') {
      this.compareController.setMode('single');
    }
    const variant = this.compareController.getVariantById(resolved);
    if (variant) {
      this.announce(`Switched to ${variant.shortLabel}.`);
    }
  }

  private populateSlicerShotSelect(): void {
    this.slicerShotSelect.textContent = '';
    const entries = Array.from(this.contactSheetInspections.values());
    if (entries.length === 0) {
      const opt = document.createElement('option');
      opt.value = '';
      opt.textContent = 'No contact sheets loaded';
      this.slicerShotSelect.appendChild(opt);
      this.selectedSlicerShotId = null;
      return;
    }

    for (const entry of entries) {
      const opt = document.createElement('option');
      opt.value = entry.shot.id;
      opt.textContent = `${entry.shot.label ?? entry.shot.id} (${entry.shot.grid.cols}×${entry.shot.grid.rows})`;
      this.slicerShotSelect.appendChild(opt);
    }

    if (!this.selectedSlicerShotId || !this.contactSheetInspections.has(this.selectedSlicerShotId)) {
      this.selectedSlicerShotId = entries[0].shot.id;
    }
    this.slicerShotSelect.value = this.selectedSlicerShotId;
  }

  private resolveActiveSlicerInspectionRecord(
    timeSec: number,
  ): ContactSheetInspectionRecord | undefined {
    if (this.manifest) {
      const activeWin = resolveShotAtTime(this.manifest, timeSec);
      if (activeWin && this.contactSheetInspections.has(activeWin.shot.id)) {
        if (this.selectedSlicerShotId !== activeWin.shot.id) {
          this.selectedSlicerShotId = activeWin.shot.id;
          this.slicerShotSelect.value = activeWin.shot.id;
        }
        return this.contactSheetInspections.get(activeWin.shot.id);
      }
    }
    if (this.selectedSlicerShotId) {
      return this.contactSheetInspections.get(this.selectedSlicerShotId);
    }
    return this.contactSheetInspections.values().next().value;
  }

  private updateSlicerSummaryText(record: ContactSheetInspectionRecord | undefined): void {
    if (!record) {
      this.slicerSummaryReadout.textContent = 'No contact-sheet shot available to inspect.';
      return;
    }
    const { layout, alignments } = record.sliced;
    let maxDx = 0;
    let maxDy = 0;
    for (const a of alignments) {
      maxDx = Math.max(maxDx, Math.abs(a.dx));
      maxDy = Math.max(maxDy, Math.abs(a.dy));
    }
    this.slicerSummaryReadout.textContent =
      `${layout.cols}×${layout.rows} (${layout.cells.length} cells) · ` +
      `Cell ${layout.cellWidth}×${layout.cellHeight}px · ` +
      `Margins L${layout.marginLeft}/R${layout.marginRight}/T${layout.marginTop}/B${layout.marginBottom} · ` +
      `Gutter ${layout.gutterX}/${layout.gutterY}px · ` +
      `Max NCC shift Δx=${maxDx.toFixed(1)}px, Δy=${maxDy.toFixed(1)}px`;
  }

  private setSlicerInspectorOpen(open: boolean): void {
    this.slicerInspectorOpen = open;
    this.slicerInspectorBtn.setAttribute('aria-pressed', open ? 'true' : 'false');
    this.slicerControlsPanel.hidden = !open;
    this.renderCurrentFrame();
    this.announce(open ? 'Slicer Green-Grid Inspector enabled.' : 'Slicer Green-Grid Inspector closed.');
  }

  private updateBenchmarkOverrideBadge(active: boolean): void {
    const parts: string[] = [];
    if (active && this.queryParams.benchmarkOnly) parts.push('benchmark_only=1');
    if (active && this.queryParams.sourceFps !== undefined) {
      parts.push(`sourceFps=${this.queryParams.sourceFps}`);
    }
    if (active && this.queryParams.loopCount !== undefined) {
      parts.push(`loop=${this.queryParams.loopCount}x`);
    }
    if (active && this.queryParams.shotId) {
      parts.push(`shot=${this.queryParams.shotId}`);
    }
    if (parts.length > 0) {
      this.benchmarkOverrideBadge.textContent = `Benchmark override: ${parts.join(' · ')} (${this.durationSec.toFixed(2)}s)`;
      this.benchmarkOverrideBadge.hidden = false;
    } else {
      this.benchmarkOverrideBadge.hidden = true;
    }
  }

  private renderTimelineMarkers(): void {
    this.timelineMarkers.textContent = '';
    if (this.durationSec <= 0) return;

    for (const entry of this.timeline) {
      const seg = document.createElement('span');
      seg.className = 'timeline-marker-seg';
      if (entry.shot.type === 'contact_sheet' || entry.shot.type === 'frame_sequence') {
        seg.classList.add('is-contact-sheet');
      } else if (entry.shot.type === 'title_card') {
        seg.classList.add('is-title-card');
      }
      seg.dataset.shotId = entry.shot.id;
      seg.style.flex = `${Math.max(0.01, entry.durationSec / this.durationSec)} 1 0%`;
      this.timelineMarkers.appendChild(seg);
    }
  }

  private syncTimelineScrubUi(): void {
    const ratio = this.durationSec > 0 ? this.currentTimeSec / this.durationSec : 0;
    const sliderVal = Math.round(Math.max(0, Math.min(1, ratio)) * 1000);
    this.timelineScrub.value = String(sliderVal);
    this.timecodeOutput.textContent = `${formatTimecode(this.currentTimeSec)} / ${formatTimecode(this.durationSec)}`;
    this.syncRangeFallbackVar(this.timelineScrub);
  }

  private syncPlayButtonUi(): void {
    this.playPauseBtn.textContent = this.isPlaying ? 'Pause' : 'Play';
    this.playPauseBtn.setAttribute('aria-pressed', this.isPlaying ? 'true' : 'false');
  }

  private syncCasControlsUi(): void {
    const pct = Math.round(this.casStrength * 100);
    this.casToggle.checked = this.casEnabled;
    this.casSlider.value = String(pct);
    this.casSlider.disabled = !this.casEnabled;
    this.casValueOutput.textContent = this.casEnabled ? `${pct}%` : 'Off';
    this.syncRangeFallbackVar(this.casSlider);
  }

  private syncRangeFallbackVar(input: HTMLInputElement): void {
    if (!this.needsRangeFallback) return;
    const min = Number(input.min || 0);
    const max = Number(input.max || 100);
    const val = Number(input.value || 0);
    const pct = max > min ? ((val - min) / (max - min)) * 100 : 0;
    input.style.setProperty('--progress', `${pct.toFixed(1)}%`);
  }

  private updateTelemetryPanel(): void {
    const compareState = this.compareController.getState();
    const activeId =
      compareState.mode === 'ab' ? compareState.abVariantB : compareState.singleVariantId;
    const variant = this.compareController.getVariantById(activeId);

    if (!variant) {
      this.teleModel.textContent = '—';
      this.teleMFrames.textContent = '—';
      this.teleEffFps.textContent = '—';
      this.teleGpuSpeed.textContent = '—';
      this.teleResUpscale.textContent = '—';
      this.teleShaHash.textContent = '—';
      this.setShaBadge('neutral', 'NO VARIANT');
      return;
    }

    const activeWin = this.manifest ? resolveShotAtTime(this.manifest, this.currentTimeSec) : null;
    const shotSourceFps =
      activeWin &&
      (activeWin.shot.type === 'contact_sheet' || activeWin.shot.type === 'frame_sequence')
        ? activeWin.shot.sourceFps
        : this.queryParams.sourceFps;
    const effectiveFps =
      shotSourceFps !== undefined
        ? shotSourceFps * (variant.inbetweens + 1)
        : variant.effectiveFps;

    this.teleModel.textContent = `${variant.model} (${variant.backend})`;
    this.teleMFrames.textContent =
      variant.totalFrames !== undefined
        ? `M = ${variant.inbetweens} · ${variant.totalFrames} frames`
        : `M = ${variant.inbetweens}`;
    this.teleEffFps.textContent = formatVariantFps(effectiveFps) ?? '—';

    if (variant.inbetweens === 0 || variant.isRaw) {
      if (variant.msPerFrame !== undefined && variant.msPerFrame > 0) {
        const wallSec =
          variant.totalWallTimeMs !== undefined
            ? ` · ${(variant.totalWallTimeMs / 1000).toFixed(1)}s wall`
            : '';
        this.teleGpuSpeed.textContent = `${variant.msPerFrame.toFixed(1)} ms/f${wallSec} (VideoGen)`;
      } else {
        this.teleGpuSpeed.textContent = '0.0 ms/f (Raw Keyframes)';
      }
    } else if (variant.msPerFrame !== undefined) {
      const wallSec =
        variant.totalWallTimeMs !== undefined
          ? ` · ${(variant.totalWallTimeMs / 1000).toFixed(2)}s wall`
          : '';
      this.teleGpuSpeed.textContent = `${variant.msPerFrame.toFixed(1)} ms/f${wallSec}`;
    } else {
      this.teleGpuSpeed.textContent = 'Cached GPU frames';
    }

    const dims =
      variant.width && variant.height ? `${variant.width}×${variant.height}` : 'Native';
    this.teleResUpscale.textContent = variant.upscaleLabel
      ? `${dims} · ${variant.upscaleLabel} Real-ESRGAN`
      : `${dims} · 1x Native`;

    if (variant.isRaw) {
      this.setShaBadge('neutral', 'RAW BASELINE');
      this.teleShaHash.textContent = variant.keyframeSha256Preview
        ? `${variant.keyframeSha256Preview}… (verbatim keyframes)`
        : variant.backend === 'slicer-in-browser'
          ? 'In-browser sliced lossless keyframes'
          : 'Native 24-bit RGB frame sequence';
    } else if (variant.keyframeIntegrityVerified) {
      this.setShaBadge('verified', 'SHA-256 EXACT ✓');
      this.teleShaHash.textContent = variant.keyframeSha256Preview
        ? `${variant.keyframeSha256Preview}… · all i*(M+1) slots verified`
        : 'All integer keyframe slots verified bit-for-bit';
    } else {
      this.setShaBadge('warn', 'UNVERIFIED');
      this.teleShaHash.textContent = 'Keyframe digest check not recorded';
    }
  }

  private setShaBadge(state: 'verified' | 'neutral' | 'warn', label: string): void {
    this.teleShaBadge.textContent = label;
    this.teleShaBadge.className = `sha-badge sha-badge--${state}`;
  }

  private syncLiveFrameReadouts(): void {
    if (!this.manifest) return;

    const activeWin = resolveShotAtTime(this.manifest, this.currentTimeSec);
    if (activeWin) {
      this.activeShotPill.textContent = `Shot: ${activeWin.shot.label ?? activeWin.shot.id}`;
      const markers = this.timelineMarkers.querySelectorAll<HTMLElement>('.timeline-marker-seg');
      for (const marker of markers) {
        marker.classList.toggle('is-active', marker.dataset.shotId === activeWin.shot.id);
      }
    }

    if (this.lastFrameInfo && this.lastFrameInfo.frameIndex !== null) {
      this.teleShotFrame.textContent = `${this.lastFrameInfo.shotId ?? '—'} · f${this.lastFrameInfo.frameIndex + 1}/${Math.max(1, this.lastFrameInfo.totalFrames)}`;
    } else if (activeWin) {
      this.teleShotFrame.textContent = `${activeWin.shot.id} (${activeWin.shot.type})`;
    } else {
      this.teleShotFrame.textContent = '—';
    }

    const modeTag = this.slicerInspectorOpen
      ? 'Slicer Grid'
      : this.compareController.getState().mode.toUpperCase();
    this.footerRenderStats.textContent = `${modeTag} · ${this.canvas.width}×${this.canvas.height} · ${this.lastRenderMs.toFixed(1)} ms/frame`;
  }

  private showOverlay(message: string): void {
    this.stageOverlayText.textContent = message;
    this.stageOverlay.hidden = false;
    this.stageOverlay.setAttribute('aria-busy', 'true');
  }

  private hideOverlay(): void {
    this.stageOverlay.hidden = true;
    this.stageOverlay.setAttribute('aria-busy', 'false');
  }

  private showError(message: string): void {
    this.errorBanner.textContent = message;
    this.errorBanner.hidden = false;
  }

  private clearError(): void {
    this.errorBanner.textContent = '';
    this.errorBanner.hidden = true;
  }

  private announce(message: string): void {
    this.statusAnnouncer.textContent = '';
    requestAnimationFrame(() => {
      this.statusAnnouncer.textContent = message;
    });
  }

  /* ---------------------------------------------------------------------- */
  /* Dialog Fallbacks & Event Bindings                                      */
  /* ---------------------------------------------------------------------- */

  private setupDialogProgressiveFallbacks(): void {
    // Fallback for Invoker Commands (`command="show-modal"` / `commandfor`)
    if (!('commandForElement' in HTMLButtonElement.prototype)) {
      this.shortcutsBtn.addEventListener('click', () => {
        if (!this.shortcutsDialog.open) {
          this.shortcutsDialog.showModal();
        }
      });
    }

    // Reset returnValue on close so stale return values never leak across openings
    this.shortcutsDialog.addEventListener('close', () => {
      this.shortcutsDialog.returnValue = '';
    });

    // Mandatory fallback for `closedby="any"` light-dismiss on browsers lacking `closedBy`
    if (!('closedBy' in HTMLDialogElement.prototype)) {
      const isOutsideDialog = (e: PointerEvent): boolean => {
        const r = this.shortcutsDialog.getBoundingClientRect();
        return e.clientX < r.left || e.clientX > r.right || e.clientY < r.top || e.clientY > r.bottom;
      };
      let pressedOutside = false;
      this.shortcutsDialog.addEventListener('pointerdown', (e) => {
        pressedOutside = isOutsideDialog(e);
      });
      this.shortcutsDialog.addEventListener('pointerup', (e) => {
        if (pressedOutside && isOutsideDialog(e)) {
          this.shortcutsDialog.close();
        }
        pressedOutside = false;
      });
    }
  }

  private bindControls(): void {
    this.projectSelect.addEventListener('change', () => {
      const nextId = this.projectSelect.value;
      if (nextId && nextId !== this.projectId) {
        void this.loadProject(nextId, false).catch((err) => {
          this.showError(err instanceof Error ? err.message : String(err));
          this.hideOverlay();
        });
      }
    });

    this.variantSelect.addEventListener('change', () => {
      this.switchLiveVariant(this.variantSelect.value);
    });

    this.themeSelect.addEventListener('change', () => {
      this.activeThemeId = this.themeSelect.value;
      this.renderCurrentFrame();
      this.announce(`Theme switched to ${resolveTheme(this.activeThemeId).name}.`);
    });

    this.hudToggle.addEventListener('change', () => {
      this.hudEnabled = this.hudToggle.checked;
      this.renderCurrentFrame();
      this.announce(this.hudEnabled ? 'HUD overlay enabled.' : 'HUD overlay hidden.');
    });

    this.casToggle.addEventListener('change', () => {
      this.casEnabled = this.casToggle.checked;
      this.syncCasControlsUi();
      this.renderCurrentFrame();
    });

    this.casSlider.addEventListener('input', () => {
      const pct = Number(this.casSlider.value);
      this.casStrength = Math.max(0, Math.min(1, pct / 100));
      this.casValueOutput.textContent = `${Math.round(pct)}%`;
      this.syncRangeFallbackVar(this.casSlider);
      this.renderCurrentFrame();
    });

    this.slicerInspectorBtn.addEventListener('click', () => {
      this.setSlicerInspectorOpen(!this.slicerInspectorOpen);
    });

    this.slicerShotSelect.addEventListener('change', () => {
      this.selectedSlicerShotId = this.slicerShotSelect.value || null;
      this.renderCurrentFrame();
    });

    // Transport controls
    this.playPauseBtn.addEventListener('click', () => {
      this.togglePlayback();
    });

    this.restartBtn.addEventListener('click', () => {
      this.seekTo(0, true);
    });

    this.stepBackBtn.addEventListener('click', () => {
      this.pausePlayback();
      const stepSec = 1 / clampExportFps(Number(this.exportFpsSelect.value), 30);
      this.seekTo(this.currentTimeSec - stepSec, false);
    });

    this.stepFwdBtn.addEventListener('click', () => {
      this.pausePlayback();
      const stepSec = 1 / clampExportFps(Number(this.exportFpsSelect.value), 30);
      this.seekTo(this.currentTimeSec + stepSec, false);
    });

    this.timelineScrub.addEventListener('input', () => {
      const frac = Number(this.timelineScrub.value) / 1000;
      this.seekTo(frac * this.durationSec, false);
    });

    this.timelineScrub.addEventListener('change', () => {
      const frac = Number(this.timelineScrub.value) / 1000;
      this.seekTo(frac * this.durationSec, true);
    });

    // Audio controls
    this.muteBtn.addEventListener('click', () => {
      const nextMuted = this.muteBtn.getAttribute('aria-pressed') !== 'true';
      this.muteBtn.setAttribute('aria-pressed', nextMuted ? 'true' : 'false');
      this.muteBtn.textContent = nextMuted ? 'Muted' : 'Audio On';
      this.audioMixer?.setMuted(nextMuted);
      this.announce(nextMuted ? 'Audio muted.' : 'Audio unmuted.');
    });

    this.volumeSlider.addEventListener('input', () => {
      const pct = Number(this.volumeSlider.value);
      this.volumeValueOutput.textContent = `${Math.round(pct)}%`;
      this.audioMixer?.setMasterGain(Math.max(0, Math.min(1, pct / 100)));
      this.syncRangeFallbackVar(this.volumeSlider);
    });

    // Export controls
    this.exportMp4Btn.addEventListener('click', () => {
      void this.runExport({ autoDownload: true, upload: false }).catch(() => {
        // Error banner already updated inside runExport
      });
    });

    this.cancelExportBtn.addEventListener('click', () => {
      this.exportAbortController?.abort();
    });

    // Global keyboard shortcuts
    window.addEventListener('keydown', (event: KeyboardEvent) => {
      if (this.shortcutsDialog.open) return;
      if (event.ctrlKey || event.metaKey || event.altKey) return;
      if (isInteractiveTextTarget(event.target)) return;

      // Let focused A/B wipe canvas handle its own arrow keys
      if (
        event.target === this.canvas &&
        this.compareController.getState().mode === 'ab' &&
        (event.key === 'ArrowLeft' ||
          event.key === 'ArrowRight' ||
          event.key === 'Home' ||
          event.key === 'End')
      ) {
        return;
      }

      if (event.key === ' ') {
        event.preventDefault();
        this.togglePlayback();
        return;
      }

      if (event.key >= '1' && event.key <= '5') {
        const idx = Number(event.key) - 1;
        const variants = this.compareController.getVariants();
        if (variants[idx]) {
          event.preventDefault();
          this.switchLiveVariant(variants[idx].id);
        }
        return;
      }

      const lower = event.key.toLowerCase();
      if (lower === 's') {
        event.preventDefault();
        this.compareController.setMode('single');
      } else if (lower === 'q') {
        event.preventDefault();
        this.compareController.setMode('quad');
      } else if (lower === 'b') {
        event.preventDefault();
        this.compareController.setMode('ab');
      } else if (lower === 'g') {
        event.preventDefault();
        this.setSlicerInspectorOpen(!this.slicerInspectorOpen);
      } else if (lower === 'h') {
        event.preventDefault();
        this.hudEnabled = !this.hudEnabled;
        this.hudToggle.checked = this.hudEnabled;
        this.renderCurrentFrame();
        this.announce(this.hudEnabled ? 'HUD overlay enabled.' : 'HUD overlay hidden.');
      } else if (lower === 'm') {
        event.preventDefault();
        this.muteBtn.click();
      } else if (event.key === '?') {
        event.preventDefault();
        if (!this.shortcutsDialog.open) {
          this.shortcutsDialog.showModal();
        }
      } else if (event.key === 'ArrowLeft') {
        event.preventDefault();
        this.pausePlayback();
        const stepSec = 1 / clampExportFps(Number(this.exportFpsSelect.value), 30);
        this.seekTo(this.currentTimeSec - stepSec, false);
      } else if (event.key === 'ArrowRight') {
        event.preventDefault();
        this.pausePlayback();
        const stepSec = 1 / clampExportFps(Number(this.exportFpsSelect.value), 30);
        this.seekTo(this.currentTimeSec + stepSec, false);
      }
    });
  }

  private registerWindowHooks(): void {
    window.__STUDIO_READY__ = false;
    window.__STUDIO_EXPORT_MP4__ = (overrides) => this.runExport(overrides);
    window.__STUDIO_STATE__ = () => {
      const compare = this.compareController.getState();
      return {
        ready: window.__STUDIO_READY__,
        projectId: this.projectId,
        mode: compare.mode,
        activeVariantId: compare.singleVariantId,
        quadSlots: compare.quadSlots,
        themeId: this.activeThemeId,
        durationSec: this.durationSec,
        variantCount: this.compareController.getVariants().length,
        slicerInspectorOpen: this.slicerInspectorOpen,
      };
    };
  }
}

/* -------------------------------------------------------------------------- */
/* Bootstrap                                                                  */
/* -------------------------------------------------------------------------- */

const studioApp = new FrameGenStudioApp();
void studioApp.boot();
