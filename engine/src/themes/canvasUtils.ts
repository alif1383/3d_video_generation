import type { Canvas2DContext } from '../core/types.js';

/** Clamp a numeric value into [min, max]. */
export function clamp(value: number, min: number, max: number): number {
  if (!Number.isFinite(value)) {
    return min;
  }
  return Math.max(min, Math.min(max, value));
}

/** Clamp a numeric value into [0, 1]. */
export function clamp01(value: number): number {
  return clamp(value, 0, 1);
}

/** Linearly interpolate between a and b at normalized factor t. */
export function lerp(a: number, b: number, t: number): number {
  return a + (b - a) * clamp01(t);
}

/** Return `value` when finite, otherwise `fallback`. */
export function finiteOr(value: number | undefined, fallback: number): number {
  return value !== undefined && Number.isFinite(value) ? value : fallback;
}

/** Smooth cubic ease-out curve on [0, 1]. */
export function easeOutCubic(t: number): number {
  const u = clamp01(t);
  return 1 - (1 - u) ** 3;
}

/** Smooth quadratic ease-in-out curve on [0, 1]. */
export function easeInOutQuad(t: number): number {
  const u = clamp01(t);
  return u < 0.5 ? 2 * u * u : 1 - (-2 * u + 2) ** 2 / 2;
}

/**
 * Compute a smooth title-card opacity envelope across normalized shot progress in [0, 1].
 * Keeps text legible throughout the shot while gently animating intro/outro fades.
 */
export function computeTitleOpacity(
  progress: number,
  fadeInEnd = 0.16,
  fadeOutStart = 0.86,
): number {
  const u = clamp01(progress);
  let alpha = 1;
  if (fadeInEnd > 0 && u < fadeInEnd) {
    alpha = Math.min(alpha, easeOutCubic(u / fadeInEnd));
  }
  if (fadeOutStart < 1 && u > fadeOutStart) {
    alpha = Math.min(alpha, 1 - easeInOutQuad((u - fadeOutStart) / (1 - fadeOutStart)));
  }
  return clamp01(alpha);
}

/**
 * Trace a rounded rectangle path using universally supported Canvas2D primitives
 * (compatible with DOM Canvas, OffscreenCanvas, and lightweight test mocks).
 */
export function drawRoundedRectPath(
  ctx: Canvas2DContext,
  x: number,
  y: number,
  width: number,
  height: number,
  radius: number,
): void {
  const w = Math.max(0, width);
  const h = Math.max(0, height);
  const r = Math.max(0, Math.min(radius, w / 2, h / 2));

  ctx.beginPath();
  ctx.moveTo(x + r, y);
  ctx.lineTo(x + w - r, y);
  ctx.quadraticCurveTo(x + w, y, x + w, y + r);
  ctx.lineTo(x + w, y + h - r);
  ctx.quadraticCurveTo(x + w, y + h, x + w - r, y + h);
  ctx.lineTo(x + r, y + h);
  ctx.quadraticCurveTo(x, y + h, x, y + h - r);
  ctx.lineTo(x, y + r);
  ctx.quadraticCurveTo(x, y, x + r, y);
  ctx.closePath();
}

/**
 * Trace a 5-point (or custom-point) star polygon centered at (cx, cy).
 */
export function drawStarPath(
  ctx: Canvas2DContext,
  cx: number,
  cy: number,
  outerRadius: number,
  innerRadius: number,
  points = 5,
): void {
  const count = Math.max(3, Math.floor(points));
  const step = Math.PI / count;
  ctx.beginPath();
  for (let i = 0; i < count * 2; i++) {
    const r = i % 2 === 0 ? outerRadius : innerRadius;
    const angle = -Math.PI / 2 + i * step;
    const px = cx + Math.cos(angle) * r;
    const py = cy + Math.sin(angle) * r;
    if (i === 0) {
      ctx.moveTo(px, py);
    } else {
      ctx.lineTo(px, py);
    }
  }
  ctx.closePath();
}

interface DimensionalImageSource {
  naturalWidth?: number;
  naturalHeight?: number;
  videoWidth?: number;
  videoHeight?: number;
  width?: number;
  height?: number;
}

function getImageSourceDimensions(
  image: CanvasImageSource,
): { srcWidth: number; srcHeight: number } | null {
  const candidate = image as unknown as DimensionalImageSource;
  const rawW = candidate.naturalWidth ?? candidate.videoWidth ?? candidate.width;
  const rawH = candidate.naturalHeight ?? candidate.videoHeight ?? candidate.height;
  if (
    typeof rawW === 'number' &&
    typeof rawH === 'number' &&
    Number.isFinite(rawW) &&
    Number.isFinite(rawH) &&
    rawW > 0 &&
    rawH > 0
  ) {
    return { srcWidth: rawW, srcHeight: rawH };
  }
  return null;
}

/**
 * Draw an optional background image in aspect-preserving "cover" mode,
 * gracefully handling mock CanvasImageSource objects with or without explicit dimensions.
 */
export function drawCoverBackgroundImage(
  ctx: Canvas2DContext,
  image: CanvasImageSource | null | undefined,
  width: number,
  height: number,
  alpha = 0.5,
): boolean {
  if (!image || width <= 0 || height <= 0) {
    return false;
  }

  ctx.save();
  ctx.globalAlpha = clamp01(alpha);
  const dims = getImageSourceDimensions(image);
  if (dims) {
    const targetAspect = width / height;
    const sourceAspect = dims.srcWidth / dims.srcHeight;
    let sx = 0;
    let sy = 0;
    let sw = dims.srcWidth;
    let sh = dims.srcHeight;

    if (sourceAspect > targetAspect) {
      sw = dims.srcHeight * targetAspect;
      sx = (dims.srcWidth - sw) / 2;
    } else {
      sh = dims.srcWidth / targetAspect;
      sy = (dims.srcHeight - sh) / 2;
    }

    ctx.drawImage(image, sx, sy, sw, sh, 0, 0, width, height);
  } else {
    ctx.drawImage(image, 0, 0, width, height);
  }
  ctx.restore();
  return true;
}

/**
 * Safely measure text width, falling back to a heuristic estimate if a mock omits width.
 */
export function measureTextWidthSafe(
  ctx: Canvas2DContext,
  text: string,
  fallbackFontPx: number,
): number {
  if (typeof ctx.measureText === 'function') {
    const metrics = ctx.measureText(text);
    if (metrics && typeof metrics.width === 'number' && Number.isFinite(metrics.width) && metrics.width > 0) {
      return metrics.width;
    }
  }
  return text.length * fallbackFontPx * 0.58;
}

/**
 * Safely set line dash on Canvas2D contexts that implement `setLineDash`.
 */
export function setLineDashSafe(ctx: Canvas2DContext, segments: number[]): void {
  if (typeof ctx.setLineDash === 'function') {
    ctx.setLineDash(segments);
  }
}

/**
 * Format a timestamp in seconds into SMPTE-style `HH:MM:SS:FF`.
 */
export function formatTimecode(timeSec: number, fps = 24): string {
  const safeFps = Number.isFinite(fps) && fps > 0 ? Math.round(fps) : 24;
  const safeSec = Number.isFinite(timeSec) && timeSec > 0 ? timeSec : 0;
  const totalFrames = Math.floor(safeSec * safeFps + 1e-6);
  const frames = totalFrames % safeFps;
  const totalSeconds = Math.floor(totalFrames / safeFps);
  const seconds = totalSeconds % 60;
  const totalMinutes = Math.floor(totalSeconds / 60);
  const minutes = totalMinutes % 60;
  const hours = Math.floor(totalMinutes / 60) % 100;

  const pad2 = (n: number): string => String(n).padStart(2, '0');
  return `${pad2(hours)}:${pad2(minutes)}:${pad2(seconds)}:${pad2(frames)}`;
}

/**
 * Split multi-line title strings cleanly while filtering empty lines if needed.
 */
export function splitTitleLines(text: string): string[] {
  const lines = text.split(/\r?\n/).map((line) => line.trim()).filter((line) => line.length > 0);
  return lines.length > 0 ? lines : [text];
}
