import type {
  Canvas2DContext,
  FrameGenTelemetry,
  QuadSlotSpec,
  Rect,
  ThemeId,
} from '../core/types.js';
import {
  renderProjectFrame,
  type RenderProjectFrameOptions,
  type ShotAssetMap,
} from './renderer.js';
import type { ExtendedVfxConfig } from './vfx.js';

export interface QuadSlotInput extends QuadSlotSpec {
  /** Optional explicit model name (e.g. 'rife-v4.26'). */
  model?: string;
  /** Optional in-between count M (0 = Raw, >0 = +M GPU). */
  inbetweens?: number;
  /** Optional average inference duration per synthesized frame in ms. */
  msPerFrame?: number;
  /** Optional telemetry snapshot to derive model, inbetweens, and ms/f automatically. */
  telemetry?: Partial<
    Pick<FrameGenTelemetry, 'model' | 'inbetweens' | 'msPerSynthesizedFrame' | 'totalWallTimeMs'>
  >;
}

export interface QuadDividerLine {
  x1: number;
  y1: number;
  x2: number;
  y2: number;
  thickness: number;
  rect: Rect;
}

export interface QuadViewportLayout {
  width: number;
  height: number;
  dividerThickness: number;
  /** Four 2x2 quadrant rectangles in row-major order: [topLeft, topRight, bottomLeft, bottomRight]. */
  rects: readonly [Rect, Rect, Rect, Rect];
  /** Vertical divider separating left and right columns. */
  verticalDivider: QuadDividerLine;
  /** Horizontal divider separating top and bottom rows. */
  horizontalDivider: QuadDividerLine;
}

export interface QuadCompareSlot {
  /** Metadata for this quadrant's corner badge pill. */
  spec: QuadSlotInput;
  /** Optional custom quadrant renderer (invoked with translated & clipped quadrant context at `timeSec`). */
  render?: (ctx: Canvas2DContext, slotWidth: number, slotHeight: number, timeSec: number) => void;
  /** Optional per-slot FrameGen variant override when delegating to `renderProjectFrame`. */
  variantId?: string | Readonly<Record<string, string>>;
  /** Force raw sliced keyframes for this quadrant (e.g. M=0 baseline slot). */
  forceRawKeyframes?: boolean;
  /** Optional theme override for this quadrant. */
  themeOverride?: ThemeId;
  /** Optional VFX override for this quadrant (e.g. CAS on vs off). */
  vfxOverride?: ExtendedVfxConfig;
  /** Optional preloaded assets override for this quadrant. */
  assetsOverride?: ShotAssetMap;
}

export interface RenderQuadCompareOptions {
  /** Up to 4 synchronized comparison slots in [TL, TR, BL, BR] order. */
  slots: readonly QuadCompareSlot[];
  /** Shared compositor options used when a slot does not provide a custom `render` callback. */
  baseRenderOptions?: RenderProjectFrameOptions;
  /** Center divider width in pixels (default: 2). */
  dividerThickness?: number;
  /** Center divider fill color (default: 'rgba(255, 255, 255, 0.32)'). */
  dividerColor?: string;
  /** Canvas background fill color for empty slots (default: '#06090f'). */
  backgroundColor?: string;
  /** Render crisp corner pill badges inside each quadrant (default: true). */
  showBadges?: boolean;
  /**
   * Audio is strictly single-source and managed externally to visual quad rendering
   * so 4 visual viewports never stack or clip audio 4x.
   */
  readonly audioPolicy?: 'single-external';
}

export interface RenderedQuadCompareInfo {
  layout: QuadViewportLayout;
  timeSec: number;
  renderedSlots: number;
  badges: readonly (string | null)[];
  /** Always 1 — enforces single-source audio invariant outside quad rendering. */
  readonly audioSourceCount: 1;
}

export interface AbWipeSide {
  /** Metadata for this side's label badge. */
  spec: QuadSlotInput;
  /** Optional custom renderer for this side at full `(width, height)` and `timeSec`. */
  render?: (ctx: Canvas2DContext, width: number, height: number, timeSec: number) => void;
  /** Optional variant override when delegating to `renderProjectFrame`. */
  variantId?: string | Readonly<Record<string, string>>;
  /** Force raw sliced keyframes for this side. */
  forceRawKeyframes?: boolean;
  /** Optional theme override for this side. */
  themeOverride?: ThemeId;
  /** Optional VFX override for this side. */
  vfxOverride?: ExtendedVfxConfig;
  /** Optional preloaded assets override for this side. */
  assetsOverride?: ShotAssetMap;
}

export interface RenderAbWipeOptions {
  /** Left side (A). */
  left: AbWipeSide;
  /** Right side (B). */
  right: AbWipeSide;
  /** Normalized split position in [0, 1]. Out-of-range values are safely clamped; NaN defaults to 0.5. */
  splitRatio: number;
  /** Shared compositor options used when `left.render` or `right.render` is omitted. */
  baseRenderOptions?: RenderProjectFrameOptions;
  /** Vertical wipe divider & knob color (default: '#ffffff'). */
  handleColor?: string;
  /** Divider stroke width in pixels (default: 2). */
  handleWidthPx?: number;
  /** Render left/right side badges (default: true). */
  showLabels?: boolean;
}

export interface RenderedAbWipeInfo {
  splitRatio: number;
  splitX: number;
  timeSec: number;
  leftBadge: string;
  rightBadge: string;
  /** Always 1 — visual A/B wipe never duplicates audio. */
  readonly audioSourceCount: 1;
}

/**
 * Clamp an A/B wipe split ratio safely to `[0, 1]`.
 * `NaN` defaults to `0.5`; `-Infinity` clamps to `0`; `+Infinity` clamps to `1`.
 */
export function clampWipeRatio(ratio: number): number {
  if (Number.isNaN(ratio)) {
    return 0.5;
  }
  if (ratio <= 0) {
    return 0;
  }
  if (ratio >= 1) {
    return 1;
  }
  return ratio;
}

/**
 * Compute exact integer-aligned 2x2 quadrant viewports and center divider geometry
 * for a canvas of size `(width, height)`.
 */
export function computeQuadViewports(
  width: number,
  height: number,
  dividerThickness = 2,
): QuadViewportLayout {
  const safeW = Number.isFinite(width) && width > 0 ? Math.round(width) : 0;
  const safeH = Number.isFinite(height) && height > 0 ? Math.round(height) : 0;
  const maxDivider = Math.max(0, Math.min(safeW, safeH) - 2);
  const d =
    safeW >= 2 && safeH >= 2 && Number.isFinite(dividerThickness) && dividerThickness > 0
      ? Math.min(maxDivider, Math.round(dividerThickness))
      : 0;

  const leftW = Math.floor((safeW - d) / 2);
  const rightX = leftW + d;
  const rightW = Math.max(0, safeW - rightX);

  const topH = Math.floor((safeH - d) / 2);
  const bottomY = topH + d;
  const bottomH = Math.max(0, safeH - bottomY);

  const topLeft: Rect = { x: 0, y: 0, width: leftW, height: topH };
  const topRight: Rect = { x: rightX, y: 0, width: rightW, height: topH };
  const bottomLeft: Rect = { x: 0, y: bottomY, width: leftW, height: bottomH };
  const bottomRight: Rect = { x: rightX, y: bottomY, width: rightW, height: bottomH };

  const verticalCenterX = leftW + d * 0.5;
  const horizontalCenterY = topH + d * 0.5;

  return {
    width: safeW,
    height: safeH,
    dividerThickness: d,
    rects: [topLeft, topRight, bottomLeft, bottomRight],
    verticalDivider: {
      x1: verticalCenterX,
      y1: 0,
      x2: verticalCenterX,
      y2: safeH,
      thickness: d,
      rect: { x: leftW, y: 0, width: d, height: safeH },
    },
    horizontalDivider: {
      x1: 0,
      y1: horizontalCenterY,
      x2: safeW,
      y2: horizontalCenterY,
      thickness: d,
      rect: { x: 0, y: topH, width: safeW, height: d },
    },
  };
}

function formatFpsValue(fps: number): string {
  const rounded = Math.round(fps * 10) / 10;
  return Number.isInteger(rounded) ? `${rounded} FPS` : `${rounded.toFixed(1)} FPS`;
}

/**
 * Format a concise corner pill badge string in the canonical form:
 * `Model • +M GPU • FPS • ms/f`
 *
 * Gracefully handles both rich telemetry inputs and minimal `QuadSlotSpec` objects
 * without duplicating metrics already embedded in `slot.label`.
 */
export function formatQuadBadge(slot: QuadSlotInput): string {
  const parts: string[] = [];

  const explicitModel = slot.model?.trim() || slot.telemetry?.model?.trim();
  const baseLabel = explicitModel || slot.label.trim() || 'Variant';
  parts.push(baseLabel);

  const labelLower = baseLabel.toLowerCase();

  const inbetweens = slot.inbetweens ?? slot.telemetry?.inbetweens;
  if (inbetweens !== undefined && Number.isFinite(inbetweens) && inbetweens >= 0) {
    const m = Math.floor(inbetweens);
    parts.push(m === 0 ? '+0 Raw' : `+${m} GPU`);
  }

  if (slot.effectiveFps !== undefined && Number.isFinite(slot.effectiveFps) && slot.effectiveFps > 0) {
    const fpsText = formatFpsValue(slot.effectiveFps);
    if (!labelLower.includes(fpsText.toLowerCase())) {
      parts.push(fpsText);
    }
  }

  const msPerFrame = slot.msPerFrame ?? slot.telemetry?.msPerSynthesizedFrame;
  if (msPerFrame !== undefined && Number.isFinite(msPerFrame) && msPerFrame >= 0) {
    const explicitlyProvided = slot.msPerFrame !== undefined;
    if (msPerFrame > 0 || explicitlyProvided || (inbetweens !== undefined && inbetweens > 0)) {
      parts.push(`${msPerFrame.toFixed(1)} ms/f`);
    }
  }

  if (slot.sublabel && slot.sublabel.trim().length > 0) {
    const sub = slot.sublabel.trim();
    if (!parts.some((p) => p.toLowerCase() === sub.toLowerCase())) {
      parts.push(sub);
    }
  } else if (
    inbetweens === undefined &&
    slot.totalFrames !== undefined &&
    Number.isFinite(slot.totalFrames) &&
    slot.totalFrames > 0
  ) {
    parts.push(`${Math.floor(slot.totalFrames)}f`);
  }

  return parts.join(' • ');
}

function measureBadgeWidth(ctx: Canvas2DContext, text: string, fontSize: number): number {
  if (typeof ctx.measureText === 'function') {
    const metrics = ctx.measureText(text);
    if (metrics && Number.isFinite(metrics.width) && metrics.width >= 0) {
      return metrics.width;
    }
  }
  return text.length * fontSize * 0.58;
}

function drawRoundedPill(
  ctx: Canvas2DContext,
  x: number,
  y: number,
  w: number,
  h: number,
  r: number,
): void {
  const rad = Math.max(0, Math.min(r, w * 0.5, h * 0.5));
  ctx.beginPath();
  ctx.moveTo(x + rad, y);
  ctx.lineTo(x + w - rad, y);
  ctx.quadraticCurveTo(x + w, y, x + w, y + rad);
  ctx.lineTo(x + w, y + h - rad);
  ctx.quadraticCurveTo(x + w, y + h, x + w - rad, y + h);
  ctx.lineTo(x + rad, y + h);
  ctx.quadraticCurveTo(x, y + h, x, y + h - rad);
  ctx.lineTo(x, y + rad);
  ctx.quadraticCurveTo(x, y, x + rad, y);
  ctx.closePath();
}

function drawCornerBadge(
  ctx: Canvas2DContext,
  text: string,
  containerWidth: number,
  containerHeight: number,
  align: 'left' | 'right',
  accentColor?: string,
): void {
  if (!text || containerWidth <= 20 || containerHeight <= 20) {
    return;
  }

  const fontSize = Math.max(11, Math.min(16, Math.round(containerHeight * 0.036)));
  const margin = Math.max(8, Math.round(Math.min(containerWidth, containerHeight) * 0.024));
  const padX = Math.round(fontSize * 0.72);
  const padY = Math.round(fontSize * 0.42);
  const dotRadius = Math.max(3, Math.round(fontSize * 0.24));
  const dotGap = dotRadius * 2 + 7;

  ctx.save();
  ctx.font = `700 ${fontSize}px Inter, "Segoe UI", system-ui, sans-serif`;
  const textW = measureBadgeWidth(ctx, text, fontSize);
  const pillW = Math.min(Math.max(40, containerWidth - margin * 2), Math.ceil(textW + padX * 2 + dotGap));
  const pillH = Math.ceil(fontSize + padY * 2);
  const pillX = align === 'left' ? margin : Math.max(margin, containerWidth - margin - pillW);
  const pillY = margin;

  ctx.fillStyle = 'rgba(7, 10, 18, 0.82)';
  drawRoundedPill(ctx, pillX, pillY, pillW, pillH, Math.round(pillH * 0.42));
  ctx.fill();

  ctx.strokeStyle = 'rgba(255, 255, 255, 0.2)';
  ctx.lineWidth = 1;
  ctx.stroke();

  // Accent status dot
  const dotX = pillX + padX + dotRadius;
  const dotY = pillY + pillH * 0.5;
  ctx.fillStyle = accentColor || '#38bdf8';
  ctx.beginPath();
  ctx.arc(dotX, dotY, dotRadius, 0, Math.PI * 2);
  ctx.fill();

  // Crisp label text
  ctx.fillStyle = '#f8fafc';
  ctx.textAlign = 'left';
  ctx.textBaseline = 'middle';
  ctx.fillText(text, dotX + dotRadius + 6, dotY);

  ctx.restore();
}

function buildSlotRenderOptions(
  base: RenderProjectFrameOptions,
  slot: Pick<
    QuadCompareSlot,
    'variantId' | 'forceRawKeyframes' | 'themeOverride' | 'vfxOverride' | 'assetsOverride'
  > & { spec: QuadSlotInput },
  localRegion?: Rect,
): RenderProjectFrameOptions {
  const mergedVariant = slot.variantId ?? slot.spec.variantId ?? base.activeVariantId;
  const casRegion: Rect | undefined = localRegion
    ? {
        x: (base.casRegion?.x ?? 0) + localRegion.x,
        y: (base.casRegion?.y ?? 0) + localRegion.y,
        width: localRegion.width,
        height: localRegion.height,
      }
    : base.casRegion;

  return {
    ...base,
    activeVariantId: mergedVariant,
    forceRawKeyframes: slot.forceRawKeyframes ?? base.forceRawKeyframes,
    themeOverride: slot.themeOverride ?? base.themeOverride,
    vfxOverride: slot.vfxOverride ? { ...base.vfxOverride, ...slot.vfxOverride } : base.vfxOverride,
    assets: slot.assetsOverride ?? base.assets,
    casRegion,
  };
}

/**
 * Render up to 4 synchronized variant streams onto one 2x2 canvas at the exact same `timeSec`,
 * with crisp divider geometry and corner pill badges.
 *
 * Audio invariance: visual quad rendering performs zero audio playback/mixing; callers keep a
 * single external audio mix locked to the master `timeSec` clock.
 */
export function renderQuadCompareFrame(
  ctx: Canvas2DContext,
  width: number,
  height: number,
  timeSec: number,
  options: RenderQuadCompareOptions,
): RenderedQuadCompareInfo {
  const safeTime = Number.isFinite(timeSec) ? timeSec : 0;
  const layout = computeQuadViewports(width, height, options.dividerThickness ?? 2);
  const badges: Array<string | null> = [null, null, null, null];

  if (layout.width === 0 || layout.height === 0) {
    return {
      layout,
      timeSec: safeTime,
      renderedSlots: 0,
      badges,
      audioSourceCount: 1,
    };
  }

  ctx.save();
  ctx.fillStyle = options.backgroundColor ?? '#06090f';
  ctx.fillRect(0, 0, layout.width, layout.height);
  ctx.restore();

  const showBadges = options.showBadges !== false;
  let renderedSlots = 0;

  for (let i = 0; i < 4; i++) {
    const rect = layout.rects[i];
    const slot = options.slots[i];

    if (!slot || rect.width <= 0 || rect.height <= 0) {
      continue;
    }

    ctx.save();
    ctx.beginPath();
    ctx.rect(rect.x, rect.y, rect.width, rect.height);
    ctx.clip();
    ctx.translate(rect.x, rect.y);

    if (slot.render) {
      slot.render(ctx, rect.width, rect.height, safeTime);
      renderedSlots++;
    } else if (options.baseRenderOptions) {
      renderProjectFrame(
        ctx,
        rect.width,
        rect.height,
        safeTime,
        buildSlotRenderOptions(options.baseRenderOptions, slot, rect),
      );
      renderedSlots++;
    }

    const badgeText = formatQuadBadge(slot.spec);
    badges[i] = badgeText;
    if (showBadges) {
      drawCornerBadge(ctx, badgeText, rect.width, rect.height, 'left', slot.spec.accentColor);
    }

    ctx.restore();
  }

  // Draw crisp 2x2 dividers on top of quadrant seams.
  if (layout.dividerThickness > 0) {
    ctx.save();
    ctx.fillStyle = options.dividerColor ?? 'rgba(255, 255, 255, 0.32)';
    const v = layout.verticalDivider.rect;
    const h = layout.horizontalDivider.rect;
    ctx.fillRect(v.x, v.y, v.width, v.height);
    ctx.fillRect(h.x, h.y, h.width, h.height);
    ctx.restore();
  }

  return {
    layout,
    timeSec: safeTime,
    renderedSlots,
    badges,
    audioSourceCount: 1,
  };
}

/**
 * Render a synchronized A/B split-wipe comparison frame at `timeSec`:
 * Variant A on `[0, splitX]` and Variant B on `[splitX, width]`, separated by a
 * clamped `[0..1]` wipe handle with crisp side labels.
 */
export function renderAbWipeFrame(
  ctx: Canvas2DContext,
  width: number,
  height: number,
  timeSec: number,
  options: RenderAbWipeOptions,
): RenderedAbWipeInfo {
  const safeW = Number.isFinite(width) && width > 0 ? Math.round(width) : 0;
  const safeH = Number.isFinite(height) && height > 0 ? Math.round(height) : 0;
  const safeTime = Number.isFinite(timeSec) ? timeSec : 0;
  const splitRatio = clampWipeRatio(options.splitRatio);
  const splitX = Math.round(safeW * splitRatio);

  const leftBadge = formatQuadBadge(options.left.spec);
  const rightBadge = formatQuadBadge(options.right.spec);

  if (safeW === 0 || safeH === 0) {
    return {
      splitRatio,
      splitX: 0,
      timeSec: safeTime,
      leftBadge,
      rightBadge,
      audioSourceCount: 1,
    };
  }

  // Render Side A clipped to [0, splitX]
  if (splitX > 0) {
    const leftRegion: Rect = { x: 0, y: 0, width: splitX, height: safeH };
    ctx.save();
    ctx.beginPath();
    ctx.rect(0, 0, splitX, safeH);
    ctx.clip();
    if (options.left.render) {
      options.left.render(ctx, safeW, safeH, safeTime);
    } else if (options.baseRenderOptions) {
      renderProjectFrame(
        ctx,
        safeW,
        safeH,
        safeTime,
        buildSlotRenderOptions(options.baseRenderOptions, options.left, leftRegion),
      );
    }
    ctx.restore();
  }

  // Render Side B clipped to [splitX, safeW]
  if (splitX < safeW) {
    const rightRegion: Rect = { x: splitX, y: 0, width: safeW - splitX, height: safeH };
    ctx.save();
    ctx.beginPath();
    ctx.rect(splitX, 0, safeW - splitX, safeH);
    ctx.clip();
    if (options.right.render) {
      options.right.render(ctx, safeW, safeH, safeTime);
    } else if (options.baseRenderOptions) {
      renderProjectFrame(
        ctx,
        safeW,
        safeH,
        safeTime,
        buildSlotRenderOptions(options.baseRenderOptions, options.right, rightRegion),
      );
    }
    ctx.restore();
  }

  // Draw crisp vertical wipe line and centered circular grab handle.
  const handleColor = options.handleColor ?? '#ffffff';
  const handleWidth = Math.max(1, Math.round(options.handleWidthPx ?? 2));
  const clampedHandleX = Math.max(0, Math.min(safeW, splitX));

  ctx.save();
  ctx.fillStyle = handleColor;
  ctx.fillRect(Math.round(clampedHandleX - handleWidth * 0.5), 0, handleWidth, safeH);

  const knobRadius = Math.max(12, Math.min(20, Math.round(safeH * 0.024)));
  const knobY = Math.round(safeH * 0.5);
  ctx.fillStyle = 'rgba(7, 10, 18, 0.88)';
  ctx.strokeStyle = handleColor;
  ctx.lineWidth = 2;
  ctx.beginPath();
  ctx.arc(clampedHandleX, knobY, knobRadius, 0, Math.PI * 2);
  ctx.fill();
  ctx.stroke();

  // Left/right chevron indicators inside the wipe handle knob
  const chevronOffset = Math.round(knobRadius * 0.34);
  const chevronSize = Math.round(knobRadius * 0.28);
  ctx.strokeStyle = handleColor;
  ctx.lineWidth = 2;
  ctx.beginPath();
  // Left '<'
  ctx.moveTo(clampedHandleX - chevronOffset + chevronSize * 0.6, knobY - chevronSize);
  ctx.lineTo(clampedHandleX - chevronOffset - chevronSize * 0.4, knobY);
  ctx.lineTo(clampedHandleX - chevronOffset + chevronSize * 0.6, knobY + chevronSize);
  // Right '>'
  ctx.moveTo(clampedHandleX + chevronOffset - chevronSize * 0.6, knobY - chevronSize);
  ctx.lineTo(clampedHandleX + chevronOffset + chevronSize * 0.4, knobY);
  ctx.lineTo(clampedHandleX + chevronOffset - chevronSize * 0.6, knobY + chevronSize);
  ctx.stroke();
  ctx.restore();

  // Crisp side labels pinned in top-left (A) and top-right (B) corners.
  if (options.showLabels !== false) {
    drawCornerBadge(ctx, leftBadge, safeW, safeH, 'left', options.left.spec.accentColor ?? '#38bdf8');
    drawCornerBadge(
      ctx,
      rightBadge,
      safeW,
      safeH,
      'right',
      options.right.spec.accentColor ?? '#f472b6',
    );
  }

  return {
    splitRatio,
    splitX,
    timeSec: safeTime,
    leftBadge,
    rightBadge,
    audioSourceCount: 1,
  };
}
