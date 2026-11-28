import type {
  Canvas2DContext,
  PixelBuffer,
  Rect,
  VfxConfig,
} from '../core/types.js';

export interface ExtendedVfxConfig extends VfxConfig {
  /** Optional radial anime speed lines intensity in [0, 1]. */
  speedLines?: number;
  /** Optional CRT/cyberpunk horizontal scanlines intensity in [0, 1]. */
  scanlines?: number;
}

export interface LetterboxGeometry {
  /** Height in pixels of each letterbox bar (top and bottom). */
  barHeight: number;
  /** Top letterbox bar rectangle. */
  top: Rect;
  /** Bottom letterbox bar rectangle. */
  bottom: Rect;
  /** Remaining visible content rectangle between the two bars. */
  contentRect: Rect;
}

const MAX_LETTERBOX_RATIO = 0.45;
const CAS_MAX_PEAK_WEIGHT = 0.16;
const DEFAULT_HALATION_THRESHOLD = 0.82;
const HALATION_GAIN = 0.85;
const HALATION_TINT_R = 1.0;
const HALATION_TINT_G = 0.42;
const HALATION_TINT_B = 0.12;

// ACES-inspired rational filmic S-curve coefficients normalized to f(0)=0, f(1)=1, pivot at x0=0.48:
// f(x) = x * (a * x + b) / (c * x^2 + d * x + e), strictly monotonic with a*d > b*c.
const FILMIC_A = 1.88;
const FILMIC_B = 0.32;
const FILMIC_C = 1.0;
const FILMIC_D = 0.4;
const FILMIC_E = 0.8;

function clampUnit(value: number | undefined): number {
  if (value === undefined || !Number.isFinite(value)) {
    return 0;
  }
  return Math.max(0, Math.min(1, value));
}

function clampNonNegative(value: number | undefined): number {
  if (value === undefined || !Number.isFinite(value) || value <= 0) {
    return 0;
  }
  return value;
}

/**
 * Merge layered VFX configurations (e.g. theme defaults -> project defaults -> shot overrides -> UI overrides).
 * Explicitly defined `0` values cleanly override earlier non-zero values.
 */
export function mergeVfxConfigs(
  ...configs: Array<ExtendedVfxConfig | undefined>
): ExtendedVfxConfig {
  const merged: ExtendedVfxConfig = {};
  for (const cfg of configs) {
    if (!cfg) {
      continue;
    }
    if (cfg.bloom !== undefined) merged.bloom = cfg.bloom;
    if (cfg.grain !== undefined) merged.grain = cfg.grain;
    if (cfg.vignette !== undefined) merged.vignette = cfg.vignette;
    if (cfg.chromaticAberrationPx !== undefined) {
      merged.chromaticAberrationPx = cfg.chromaticAberrationPx;
    }
    if (cfg.sirenLightLeak !== undefined) merged.sirenLightLeak = cfg.sirenLightLeak;
    if (cfg.sirenFreqHz !== undefined) merged.sirenFreqHz = cfg.sirenFreqHz;
    if (cfg.letterboxRatio !== undefined) merged.letterboxRatio = cfg.letterboxRatio;
    if (cfg.casSharpen !== undefined) merged.casSharpen = cfg.casSharpen;
    if (cfg.filmicToneMap !== undefined) merged.filmicToneMap = cfg.filmicToneMap;
    if (cfg.halation !== undefined) merged.halation = cfg.halation;
    if (cfg.colorFilterCss !== undefined) merged.colorFilterCss = cfg.colorFilterCss;
    if (cfg.speedLines !== undefined) merged.speedLines = cfg.speedLines;
    if (cfg.scanlines !== undefined) merged.scanlines = cfg.scanlines;
  }
  return merged;
}

/**
 * Compute top and bottom anamorphic letterbox bar rectangles and inner safe content rectangle.
 * `letterboxRatio` is clamped to `[0, 0.45]` per edge so visible content never collapses.
 */
export function computeLetterboxGeometry(
  width: number,
  height: number,
  letterboxRatio: number | undefined,
): LetterboxGeometry {
  const safeW = Number.isFinite(width) && width > 0 ? Math.round(width) : 0;
  const safeH = Number.isFinite(height) && height > 0 ? Math.round(height) : 0;

  if (safeW === 0 || safeH === 0 || letterboxRatio === undefined || !Number.isFinite(letterboxRatio)) {
    return {
      barHeight: 0,
      top: { x: 0, y: 0, width: safeW, height: 0 },
      bottom: { x: 0, y: safeH, width: safeW, height: 0 },
      contentRect: { x: 0, y: 0, width: safeW, height: safeH },
    };
  }

  const clampedRatio = Math.max(0, Math.min(MAX_LETTERBOX_RATIO, letterboxRatio));
  const barHeight = Math.min(Math.floor(safeH * MAX_LETTERBOX_RATIO), Math.round(safeH * clampedRatio));
  const contentHeight = Math.max(0, safeH - barHeight * 2);

  return {
    barHeight,
    top: { x: 0, y: 0, width: safeW, height: barHeight },
    bottom: { x: 0, y: safeH - barHeight, width: safeW, height: barHeight },
    contentRect: { x: 0, y: barHeight, width: safeW, height: contentHeight },
  };
}

/**
 * Pure AMD FidelityFX-inspired Contrast Adaptive Sharpening (CAS) filter operating on RGBA8888 buffers.
 *
 * Accepts either a `PixelBuffer` or DOM `ImageData` (structurally compatible).
 * - Non-mutating: always returns a freshly allocated `PixelBuffer`.
 * - Exact identity when `strength <= 0` or non-finite, and on uniform flat patches.
 * - Adapts sharpening strength down on extreme contrast edges to prevent ringing/haloing.
 * - Strictly clamps every output RGB channel to `[0..255]` with zero NaN/overflow and preserves alpha.
 */
export function applyCasSharpen(buffer: PixelBuffer, strength: number): PixelBuffer {
  const width = Number.isFinite(buffer.width) && buffer.width > 0 ? Math.floor(buffer.width) : 0;
  const height = Number.isFinite(buffer.height) && buffer.height > 0 ? Math.floor(buffer.height) : 0;
  const expectedLength = width * height * 4;

  if (width === 0 || height === 0 || buffer.data.length < expectedLength) {
    return {
      width,
      height,
      data: new Uint8ClampedArray(expectedLength),
    };
  }

  const src = buffer.data;
  const clampedStrength = clampUnit(strength);

  // Fast exact-identity path when sharpening is disabled or image is too small for neighbors.
  if (clampedStrength === 0 || (width === 1 && height === 1)) {
    return {
      width,
      height,
      data: new Uint8ClampedArray(src.subarray(0, expectedLength)),
    };
  }

  const out = new Uint8ClampedArray(expectedLength);
  const peak = CAS_MAX_PEAK_WEIGHT * clampedStrength;
  const inv255 = 1 / 255;

  for (let y = 0; y < height; y++) {
    const yUp = y > 0 ? y - 1 : 0;
    const yDown = y < height - 1 ? y + 1 : height - 1;
    const row = y * width;
    const rowUp = yUp * width;
    const rowDown = yDown * width;

    for (let x = 0; x < width; x++) {
      const xLeft = x > 0 ? x - 1 : 0;
      const xRight = x < width - 1 ? x + 1 : width - 1;

      const idxE = (row + x) * 4;
      const idxB = (rowUp + x) * 4;
      const idxH = (rowDown + x) * 4;
      const idxD = (row + xLeft) * 4;
      const idxF = (row + xRight) * 4;

      const idxA = (rowUp + xLeft) * 4;
      const idxC = (rowUp + xRight) * 4;
      const idxG = (rowDown + xLeft) * 4;
      const idxI = (rowDown + xRight) * 4;

      for (let ch = 0; ch < 3; ch++) {
        const e = src[idxE + ch] * inv255;
        const b = src[idxB + ch] * inv255;
        const d = src[idxD + ch] * inv255;
        const f = src[idxF + ch] * inv255;
        const h = src[idxH + ch] * inv255;

        // Soft 3x3 min/max envelope matching AMD FidelityFX CAS.
        let mn = Math.min(b, d, e, f, h);
        let mx = Math.max(b, d, e, f, h);

        const a = src[idxA + ch] * inv255;
        const c = src[idxC + ch] * inv255;
        const g = src[idxG + ch] * inv255;
        const iPx = src[idxI + ch] * inv255;

        const mn2 = Math.min(mn, a, c, g, iPx);
        const mx2 = Math.max(mx, a, c, g, iPx);
        mn = 0.5 * (mn + mn2);
        mx = 0.5 * (mx + mx2);

        const rcpMax = mx > 1e-6 ? 1 / mx : 0;
        const amp = Math.sqrt(Math.max(0, Math.min(mn, 1 - mx) * rcpMax));
        const w = -amp * peak;
        const denom = 1 + 4 * w;

        const sharpened = denom > 1e-6 ? (w * (b + d + f + h) + e) / denom : e;
        const byteVal = Math.round(sharpened * 255);
        out[idxE + ch] = byteVal < 0 ? 0 : byteVal > 255 ? 255 : byteVal;
      }

      // Preserve original alpha verbatim.
      out[idxE + 3] = src[idxE + 3];
    }
  }

  return { width, height, data: out };
}

/**
 * Apply CAS sharpening directly to a Canvas2D surface when `getImageData` / `putImageData` are available.
 *
 * Because HTML5 Canvas2D `getImageData`/`putImageData` operate strictly in backing-store coordinates
 * (ignoring `ctx.translate()` and `ctx.clip()`), callers rendering into a sub-viewport (such as
 * Quad-Compare or A/B Wipe) should supply an explicit `region` in backing-store pixels.
 *
 * Returns `true` if sharpening was applied, `false` if skipped (strength=0, empty region,
 * unsupported mock, or tainted canvas).
 */
export function applyCasToCanvas(
  ctx: Canvas2DContext,
  width: number,
  height: number,
  strength: number | undefined,
  region?: Rect,
): boolean {
  const clamped = clampUnit(strength);
  const rx = region && Number.isFinite(region.x) ? Math.max(0, Math.round(region.x)) : 0;
  const ry = region && Number.isFinite(region.y) ? Math.max(0, Math.round(region.y)) : 0;
  const rw = region
    ? Number.isFinite(region.width)
      ? Math.round(region.width)
      : 0
    : Number.isFinite(width)
      ? Math.round(width)
      : 0;
  const rh = region
    ? Number.isFinite(region.height)
      ? Math.round(region.height)
      : 0
    : Number.isFinite(height)
      ? Math.round(height)
      : 0;

  if (clamped === 0 || rw <= 0 || rh <= 0) {
    return false;
  }
  if (typeof ctx.getImageData !== 'function' || typeof ctx.putImageData !== 'function') {
    return false;
  }

  try {
    const imgData = ctx.getImageData(rx, ry, rw, rh);
    if (!imgData || !imgData.data || imgData.data.length === 0) {
      return false;
    }
    const sharpened = applyCasSharpen(
      { width: imgData.width, height: imgData.height, data: imgData.data },
      clamped,
    );
    imgData.data.set(sharpened.data);
    ctx.putImageData(imgData, rx, ry);
    return true;
  } catch {
    // Gracefully skip on cross-origin tainted canvases or minimal test mocks.
    return false;
  }
}

/**
 * Precompute a 256-entry ACES-inspired subtle filmic S-curve tone-map LUT in `[0..255]`.
 *
 * Properties:
 * - Exact identity (`lut[i] === i`) when `strength <= 0` or non-finite.
 * - Anchors pure black (`lut[0] === 0`) and pure white (`lut[255] === 255`).
 * - Strictly monotonic (`lut[i] <= lut[i + 1]`) for all `i in [0..254]`.
 * - Gently deepens shadow toe while smoothly rolling off bright highlights without harsh clipping.
 */
export function buildFilmicToneMapLut(strength: number): Uint8Array {
  const lut = new Uint8Array(256);
  const clamped = clampUnit(strength);

  if (clamped === 0) {
    for (let i = 0; i < 256; i++) {
      lut[i] = i;
    }
    return lut;
  }

  lut[0] = 0;
  lut[255] = 255;

  for (let i = 1; i < 255; i++) {
    const x = i / 255;
    const filmic = (x * (FILMIC_A * x + FILMIC_B)) / (x * (FILMIC_C * x + FILMIC_D) + FILMIC_E);
    const blended = x + clamped * (filmic - x);
    const byteVal = Math.round(blended * 255);
    lut[i] = byteVal < 0 ? 0 : byteVal > 255 ? 255 : byteVal;
  }

  return lut;
}

/**
 * Apply the ACES-inspired filmic S-curve tone-map LUT to an RGBA8888 pixel buffer.
 * - Non-mutating: always returns a freshly allocated `PixelBuffer`.
 * - Exact identity copy when `strength <= 0` or non-finite.
 * - Preserves alpha channel verbatim.
 */
export function applyFilmicToneMap(buffer: PixelBuffer, strength: number): PixelBuffer {
  const width = Number.isFinite(buffer.width) && buffer.width > 0 ? Math.floor(buffer.width) : 0;
  const height = Number.isFinite(buffer.height) && buffer.height > 0 ? Math.floor(buffer.height) : 0;
  const expectedLength = width * height * 4;

  if (width === 0 || height === 0 || buffer.data.length < expectedLength) {
    return {
      width,
      height,
      data: new Uint8ClampedArray(expectedLength),
    };
  }

  const src = buffer.data;
  const clamped = clampUnit(strength);
  if (clamped === 0) {
    return {
      width,
      height,
      data: new Uint8ClampedArray(src.subarray(0, expectedLength)),
    };
  }

  const lut = buildFilmicToneMapLut(clamped);
  const out = new Uint8ClampedArray(expectedLength);

  for (let i = 0; i < expectedLength; i += 4) {
    out[i] = lut[src[i]];
    out[i + 1] = lut[src[i + 1]];
    out[i + 2] = lut[src[i + 2]];
    out[i + 3] = src[i + 3];
  }

  return { width, height, data: out };
}

function boxBlur1DHorizontal(
  src: Float32Array,
  dst: Float32Array,
  width: number,
  height: number,
  radius: number,
): void {
  const win = 2 * radius + 1;
  const invWin = 1 / win;

  for (let y = 0; y < height; y++) {
    const row = y * width;
    let sum = 0;
    for (let k = -radius; k <= radius; k++) {
      const sx = k < 0 ? 0 : k >= width ? width - 1 : k;
      sum += src[row + sx];
    }

    for (let x = 0; x < width; x++) {
      const avg = sum * invWin;
      dst[row + x] = avg > 1e-6 ? avg : 0;
      const removeX = x - radius < 0 ? 0 : x - radius;
      const addX = x + radius + 1 >= width ? width - 1 : x + radius + 1;
      sum += src[row + addX] - src[row + removeX];
    }
  }
}

function boxBlur1DVertical(
  src: Float32Array,
  dst: Float32Array,
  width: number,
  height: number,
  radius: number,
): void {
  const win = 2 * radius + 1;
  const invWin = 1 / win;

  for (let x = 0; x < width; x++) {
    let sum = 0;
    for (let k = -radius; k <= radius; k++) {
      const sy = k < 0 ? 0 : k >= height ? height - 1 : k;
      sum += src[sy * width + x];
    }

    for (let y = 0; y < height; y++) {
      const avg = sum * invWin;
      dst[y * width + x] = avg > 1e-6 ? avg : 0;
      const removeY = y - radius < 0 ? 0 : y - radius;
      const addY = y + radius + 1 >= height ? height - 1 : y + radius + 1;
      sum += src[addY * width + x] - src[removeY * width + x];
    }
  }
}

/**
 * Apply subtle 35mm celluloid practical-light halation strictly around highlights above `threshold`.
 *
 * - Non-mutating: always returns a freshly allocated `PixelBuffer`.
 * - Exact identity when `strength <= 0` or when no pixel exceeds `threshold` (dark/midtone frames
 *   are 100% untouched — zero fake neon wash!).
 * - Extracts only highlights with Rec.709 luma `> threshold` (default `0.82`), applies a fast
 *   two-pass separable warm red-orange-amber halo blur (`R: 1.0, G: 0.42, B: 0.12`), and screen-blends
 *   softly over the source while preserving alpha verbatim.
 */
export function applyPracticalHalation(
  buffer: PixelBuffer,
  strength: number,
  threshold = DEFAULT_HALATION_THRESHOLD,
): PixelBuffer {
  const width = Number.isFinite(buffer.width) && buffer.width > 0 ? Math.floor(buffer.width) : 0;
  const height = Number.isFinite(buffer.height) && buffer.height > 0 ? Math.floor(buffer.height) : 0;
  const expectedLength = width * height * 4;

  if (width === 0 || height === 0 || buffer.data.length < expectedLength) {
    return {
      width,
      height,
      data: new Uint8ClampedArray(expectedLength),
    };
  }

  const src = buffer.data;
  const clampedStrength = clampUnit(strength);
  if (clampedStrength === 0) {
    return {
      width,
      height,
      data: new Uint8ClampedArray(src.subarray(0, expectedLength)),
    };
  }

  const safeThreshold =
    Number.isFinite(threshold) ? Math.max(0, Math.min(0.999, threshold)) : DEFAULT_HALATION_THRESHOLD;
  const invRange = 1 / (1 - safeThreshold);
  const inv255 = 1 / 255;
  const pixelCount = width * height;

  const mask = new Float32Array(pixelCount);
  let hasHighlight = false;

  for (let p = 0; p < pixelCount; p++) {
    const i = p * 4;
    const luma = (0.2126 * src[i] + 0.7152 * src[i + 1] + 0.0722 * src[i + 2]) * inv255;
    if (luma > safeThreshold) {
      const excess = (luma - safeThreshold) * invRange;
      mask[p] = excess > 1 ? 1 : excess;
      hasHighlight = true;
    }
  }

  if (!hasHighlight) {
    return {
      width,
      height,
      data: new Uint8ClampedArray(src.subarray(0, expectedLength)),
    };
  }

  let blurred: Float32Array;
  if (width === 1 && height === 1) {
    blurred = mask;
  } else {
    const radius = Math.max(1, Math.min(16, Math.round(Math.min(width, height) * 0.012)));
    const tmp = new Float32Array(pixelCount);
    const pass1 = new Float32Array(pixelCount);
    const pass2 = new Float32Array(pixelCount);

    // Two separable box-blur passes approximate a smooth Gaussian optical halo in O(W*H).
    boxBlur1DHorizontal(mask, tmp, width, height, radius);
    boxBlur1DVertical(tmp, pass1, width, height, radius);
    boxBlur1DHorizontal(pass1, tmp, width, height, radius);
    boxBlur1DVertical(tmp, pass2, width, height, radius);
    blurred = pass2;
  }

  const out = new Uint8ClampedArray(expectedLength);
  const scale = clampedStrength * HALATION_GAIN;

  for (let p = 0; p < pixelCount; p++) {
    const i = p * 4;
    const h = blurred[p];
    if (h <= 0) {
      out[i] = src[i];
      out[i + 1] = src[i + 1];
      out[i + 2] = src[i + 2];
      out[i + 3] = src[i + 3];
      continue;
    }

    const haloR = Math.min(1, h * scale * HALATION_TINT_R);
    const haloG = Math.min(1, h * scale * HALATION_TINT_G);
    const haloB = Math.min(1, h * scale * HALATION_TINT_B);

    const sr = src[i] * inv255;
    const sg = src[i + 1] * inv255;
    const sb = src[i + 2] * inv255;

    // Soft screen blend: out = src + halo * (1 - src)
    const outR = Math.round((sr + haloR * (1 - sr)) * 255);
    const outG = Math.round((sg + haloG * (1 - sg)) * 255);
    const outB = Math.round((sb + haloB * (1 - sb)) * 255);

    out[i] = outR > 255 ? 255 : outR;
    out[i + 1] = outG > 255 ? 255 : outG;
    out[i + 2] = outB > 255 ? 255 : outB;
    out[i + 3] = src[i + 3];
  }

  return { width, height, data: out };
}

/**
 * Apply filmic S-curve tone-mapping and/or practical-light halation directly to a Canvas2D surface
 * in a single `getImageData` -> `putImageData` round-trip.
 *
 * Supports an explicit backing-store `region` for translated/clipped sub-viewports (Quad-Compare /
 * A/B Wipe), matching `applyCasToCanvas`. Returns `true` if grading was applied, `false` if skipped.
 */
export function applyFilmicGradeToCanvas(
  ctx: Canvas2DContext,
  width: number,
  height: number,
  filmicToneMap: number | undefined,
  halation: number | undefined,
  region?: Rect,
): boolean {
  const clampedToneMap = clampUnit(filmicToneMap);
  const clampedHalation = clampUnit(halation);

  const rx = region && Number.isFinite(region.x) ? Math.max(0, Math.round(region.x)) : 0;
  const ry = region && Number.isFinite(region.y) ? Math.max(0, Math.round(region.y)) : 0;
  const rw = region
    ? Number.isFinite(region.width)
      ? Math.round(region.width)
      : 0
    : Number.isFinite(width)
      ? Math.round(width)
      : 0;
  const rh = region
    ? Number.isFinite(region.height)
      ? Math.round(region.height)
      : 0
    : Number.isFinite(height)
      ? Math.round(height)
      : 0;

  if ((clampedToneMap === 0 && clampedHalation === 0) || rw <= 0 || rh <= 0) {
    return false;
  }
  if (typeof ctx.getImageData !== 'function' || typeof ctx.putImageData !== 'function') {
    return false;
  }

  try {
    const imgData = ctx.getImageData(rx, ry, rw, rh);
    if (!imgData || !imgData.data || imgData.data.length === 0) {
      return false;
    }

    let current: PixelBuffer = {
      width: imgData.width,
      height: imgData.height,
      data: imgData.data,
    };

    if (clampedHalation > 0) {
      current = applyPracticalHalation(current, clampedHalation);
    }
    if (clampedToneMap > 0) {
      current = applyFilmicToneMap(current, clampedToneMap);
    }

    imgData.data.set(current.data);
    ctx.putImageData(imgData, rx, ry);
    return true;
  } catch {
    // Gracefully skip on cross-origin tainted canvases or minimal test mocks.
    return false;
  }
}

/** Deterministic fast PRNG (Mulberry32) for repeatable grain and anime speed lines. */
function mulberry32(seed: number): () => number {
  let a = seed >>> 0;
  return () => {
    a = (a + 0x6d2b79f5) >>> 0;
    let t = Math.imul(a ^ (a >>> 15), 1 | a);
    t = (t + Math.imul(t ^ (t >>> 7), 61 | t)) ^ t;
    return ((t ^ (t >>> 14)) >>> 0) / 0x100000000;
  };
}

function drawBloomOverlay(
  ctx: Canvas2DContext,
  width: number,
  height: number,
  bloom: number,
): void {
  ctx.save();
  ctx.globalCompositeOperation = 'screen';

  const cx = width * 0.5;
  const cy = height * 0.42;
  const radius = Math.max(width, height) * 0.65;
  const grad = ctx.createRadialGradient(cx, cy, radius * 0.05, cx, cy, radius);
  grad.addColorStop(0, `rgba(255, 196, 150, ${(0.28 * bloom).toFixed(4)})`);
  grad.addColorStop(0.45, `rgba(255, 108, 178, ${(0.14 * bloom).toFixed(4)})`);
  grad.addColorStop(1, 'rgba(255, 108, 178, 0)');

  ctx.fillStyle = grad;
  ctx.fillRect(0, 0, width, height);
  ctx.restore();
}

function drawChromaticEdgeTint(
  ctx: Canvas2DContext,
  width: number,
  height: number,
  aberrationPx: number,
): void {
  const edgeWidth = Math.min(width * 0.22, Math.max(12, aberrationPx * 18));
  const alpha = Math.min(0.28, 0.04 + aberrationPx * 0.035);

  ctx.save();
  ctx.globalCompositeOperation = 'screen';

  const leftGrad = ctx.createLinearGradient(0, 0, edgeWidth, 0);
  leftGrad.addColorStop(0, `rgba(0, 235, 255, ${alpha.toFixed(4)})`);
  leftGrad.addColorStop(1, 'rgba(0, 235, 255, 0)');
  ctx.fillStyle = leftGrad;
  ctx.fillRect(0, 0, edgeWidth, height);

  const rightGrad = ctx.createLinearGradient(width, 0, width - edgeWidth, 0);
  rightGrad.addColorStop(0, `rgba(255, 42, 128, ${alpha.toFixed(4)})`);
  rightGrad.addColorStop(1, 'rgba(255, 42, 128, 0)');
  ctx.fillStyle = rightGrad;
  ctx.fillRect(width - edgeWidth, 0, edgeWidth, height);

  ctx.restore();
}

function drawPoliceSirenLeak(
  ctx: Canvas2DContext,
  width: number,
  height: number,
  intensity: number,
  freqHz: number,
  timeSec: number,
): void {
  const phase = timeSec * freqHz * Math.PI * 2;
  // Strobe-like alternating red / blue pulse envelopes.
  const redPulse = Math.pow(Math.max(0, Math.sin(phase)), 1.6);
  const bluePulse = Math.pow(Math.max(0, -Math.sin(phase)), 1.6);

  const redAlpha = intensity * 0.42 * (0.18 + 0.82 * redPulse);
  const blueAlpha = intensity * 0.44 * (0.18 + 0.82 * bluePulse);
  const radius = Math.max(width, height) * 0.55;

  ctx.save();
  ctx.globalCompositeOperation = 'screen';

  const leftGrad = ctx.createRadialGradient(0, height * 0.3, 0, 0, height * 0.3, radius);
  leftGrad.addColorStop(0, `rgba(255, 24, 56, ${redAlpha.toFixed(4)})`);
  leftGrad.addColorStop(0.6, `rgba(255, 24, 56, ${(redAlpha * 0.25).toFixed(4)})`);
  leftGrad.addColorStop(1, 'rgba(255, 24, 56, 0)');
  ctx.fillStyle = leftGrad;
  ctx.fillRect(0, 0, width, height);

  const rightGrad = ctx.createRadialGradient(width, height * 0.3, 0, width, height * 0.3, radius);
  rightGrad.addColorStop(0, `rgba(24, 132, 255, ${blueAlpha.toFixed(4)})`);
  rightGrad.addColorStop(0.6, `rgba(24, 132, 255, ${(blueAlpha * 0.25).toFixed(4)})`);
  rightGrad.addColorStop(1, 'rgba(24, 132, 255, 0)');
  ctx.fillStyle = rightGrad;
  ctx.fillRect(0, 0, width, height);

  ctx.restore();
}

function drawSpeedLines(
  ctx: Canvas2DContext,
  width: number,
  height: number,
  intensity: number,
  timeSec: number,
): void {
  const frameStep = Math.floor(timeSec * 24);
  const rng = mulberry32((frameStep * 2654435761) ^ 0x517cc1b7);
  const cx = width * 0.5;
  const cy = height * 0.5;
  const outerR = Math.hypot(cx, cy) * 1.08;
  const lineCount = Math.max(16, Math.round(28 + intensity * 44));

  ctx.save();
  ctx.globalCompositeOperation = 'screen';

  for (let i = 0; i < lineCount; i++) {
    const baseAngle = (i / lineCount) * Math.PI * 2;
    const angle = baseAngle + (rng() - 0.5) * 0.08;
    const innerFactor = 0.42 + rng() * 0.34;
    const innerR = outerR * innerFactor;
    const alpha = (0.12 + rng() * 0.38) * intensity;

    ctx.strokeStyle = `rgba(255, 255, 255, ${alpha.toFixed(4)})`;
    ctx.lineWidth = 1 + rng() * (1.8 + intensity * 1.5);
    ctx.beginPath();
    ctx.moveTo(cx + Math.cos(angle) * innerR, cy + Math.sin(angle) * innerR);
    ctx.lineTo(cx + Math.cos(angle) * outerR, cy + Math.sin(angle) * outerR);
    ctx.stroke();
  }

  ctx.restore();
}

function drawScanlines(
  ctx: Canvas2DContext,
  width: number,
  height: number,
  intensity: number,
): void {
  const spacing = height >= 900 ? 4 : 3;
  const alpha = 0.28 * intensity;

  ctx.save();
  ctx.fillStyle = `rgba(0, 0, 0, ${alpha.toFixed(4)})`;
  for (let y = 0; y < height; y += spacing) {
    ctx.fillRect(0, y, width, 1);
  }
  ctx.restore();
}

function drawFilmGrain(
  ctx: Canvas2DContext,
  width: number,
  height: number,
  grain: number,
  timeSec: number,
): void {
  const frameStep = Math.floor(timeSec * 30);
  const rng = mulberry32((frameStep * 1597334677) ^ 0x9e3779b9);
  const speckleCount = Math.min(420, Math.max(60, Math.round(260 * grain)));
  const speckSize = Math.max(1, Math.round(Math.min(width, height) / 480));

  ctx.save();
  for (let i = 0; i < speckleCount; i++) {
    const x = rng() * width;
    const y = rng() * height;
    const bright = rng() > 0.5;
    const alpha = (0.04 + rng() * 0.14) * grain;
    ctx.fillStyle = bright
      ? `rgba(255, 255, 255, ${alpha.toFixed(4)})`
      : `rgba(0, 0, 0, ${alpha.toFixed(4)})`;
    ctx.fillRect(x, y, speckSize, speckSize);
  }
  ctx.restore();
}

function drawVignette(
  ctx: Canvas2DContext,
  width: number,
  height: number,
  vignette: number,
): void {
  const cx = width * 0.5;
  const cy = height * 0.5;
  const innerR = Math.min(width, height) * 0.34;
  const outerR = Math.hypot(cx, cy) * 1.05;

  ctx.save();
  const grad = ctx.createRadialGradient(cx, cy, innerR, cx, cy, outerR);
  grad.addColorStop(0, 'rgba(0, 0, 0, 0)');
  grad.addColorStop(0.65, `rgba(0, 0, 0, ${(0.28 * vignette).toFixed(4)})`);
  grad.addColorStop(1, `rgba(0, 0, 0, ${(0.82 * vignette).toFixed(4)})`);
  ctx.fillStyle = grad;
  ctx.fillRect(0, 0, width, height);
  ctx.restore();
}

function drawLetterboxBars(
  ctx: Canvas2DContext,
  width: number,
  height: number,
  letterboxRatio: number,
): LetterboxGeometry {
  const geom = computeLetterboxGeometry(width, height, letterboxRatio);
  if (geom.barHeight <= 0) {
    return geom;
  }

  ctx.save();
  ctx.fillStyle = '#000000';
  ctx.fillRect(geom.top.x, geom.top.y, geom.top.width, geom.top.height);
  ctx.fillRect(geom.bottom.x, geom.bottom.y, geom.bottom.width, geom.bottom.height);
  ctx.restore();

  return geom;
}

/**
 * Apply post-process VFX overlays onto a Canvas2D context:
 * filmic S-curve tone-map & practical-light halation, bloom glow, chromatic edge tint,
 * pulsing red/blue police siren edge leak, radial anime speed lines, horizontal scanlines,
 * deterministic film grain, edge vignette, and anamorphic letterbox bars.
 */
export function applyVfxOverlay(
  ctx: Canvas2DContext,
  width: number,
  height: number,
  vfx: ExtendedVfxConfig | undefined,
  timeSec: number,
  region?: Rect,
): LetterboxGeometry {
  const safeW = Number.isFinite(width) && width > 0 ? width : 0;
  const safeH = Number.isFinite(height) && height > 0 ? height : 0;
  const safeTime = Number.isFinite(timeSec) ? timeSec : 0;

  if (!vfx || safeW === 0 || safeH === 0) {
    return computeLetterboxGeometry(safeW, safeH, 0);
  }

  const filmicToneMap = clampUnit(vfx.filmicToneMap);
  const halation = clampUnit(vfx.halation);
  if (filmicToneMap > 0 || halation > 0) {
    applyFilmicGradeToCanvas(ctx, safeW, safeH, filmicToneMap, halation, region);
  }

  const bloom = clampUnit(vfx.bloom);
  if (bloom > 0) {
    drawBloomOverlay(ctx, safeW, safeH, bloom);
  }

  const chromaticPx = clampNonNegative(vfx.chromaticAberrationPx);
  if (chromaticPx > 0) {
    drawChromaticEdgeTint(ctx, safeW, safeH, chromaticPx);
  }

  const siren = clampUnit(vfx.sirenLightLeak);
  if (siren > 0) {
    const freqHz =
      vfx.sirenFreqHz !== undefined && Number.isFinite(vfx.sirenFreqHz) && vfx.sirenFreqHz > 0
        ? vfx.sirenFreqHz
        : 2.6;
    drawPoliceSirenLeak(ctx, safeW, safeH, siren, freqHz, safeTime);
  }

  const speedLines = clampUnit(vfx.speedLines);
  if (speedLines > 0) {
    drawSpeedLines(ctx, safeW, safeH, speedLines, safeTime);
  }

  const scanlines = clampUnit(vfx.scanlines);
  if (scanlines > 0) {
    drawScanlines(ctx, safeW, safeH, scanlines);
  }

  const grain = clampUnit(vfx.grain);
  if (grain > 0) {
    drawFilmGrain(ctx, safeW, safeH, grain, safeTime);
  }

  const vignette = clampUnit(vfx.vignette);
  if (vignette > 0) {
    drawVignette(ctx, safeW, safeH, vignette);
  }

  const letterboxRatio = clampNonNegative(vfx.letterboxRatio);
  if (letterboxRatio > 0) {
    return drawLetterboxBars(ctx, safeW, safeH, letterboxRatio);
  }

  return computeLetterboxGeometry(safeW, safeH, 0);
}
