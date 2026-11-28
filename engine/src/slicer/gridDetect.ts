import type {
  GridDetectionOptions,
  GridLayout,
  GridReadingOrder,
  PixelBuffer,
  Rect,
} from '../core/types.js';

/**
 * Extended detection options supporting uniform `marginPx` / `gutterPx` shorthands
 * in addition to all frozen `GridDetectionOptions` per-edge overrides.
 */
export interface DetectContactSheetGridOptions extends GridDetectionOptions {
  /** Uniform fallback margin override applied to any unspecified outer edge (px). */
  marginPx?: number;
  /** Uniform fallback inter-cell gutter override applied to any unspecified axis (px). */
  gutterPx?: number;
}

interface LineStats {
  meanR: number;
  meanG: number;
  meanB: number;
  /** RMS standard deviation across R, G, B along the scanline. */
  std: number;
  /** Mean adjacent-sample channel difference along the scanline. */
  meanGrad: number;
  /** Fraction of samples deviating > 22 levels on any RGB channel from line mean. */
  outlierFrac: number;
}

interface Span {
  start: number;
  end: number;
}

interface DividerRun {
  start: number;
  end: number;
  width: number;
  center: number;
  meanR: number;
  meanG: number;
  meanB: number;
  avgStd: number;
}

const FLAT_GLOBAL_STD_THRESHOLD = 3.5;
const FLAT_AXIS_MEDIAN_STD_THRESHOLD = 4.0;
const MAX_MARGIN_RATIO = 0.25;
const MAX_MARGIN_CELL_RATIO = 0.8;
const MAX_GUTTER_CELL_RATIO = 0.35;
const COLOR_SAME_THRESHOLD = 22;
const DIVIDER_COLOR_CONSISTENCY_THRESHOLD = 38;
const OUTLIER_CHANNEL_DIFF = 22;
const MAX_LINE_SAMPLES = 512;

export function assertValidPixelBuffer(buffer: PixelBuffer, label = 'buffer'): void {
  if (!Number.isInteger(buffer.width) || buffer.width <= 0) {
    throw new RangeError(`${label}.width must be a positive integer, received ${String(buffer.width)}`);
  }
  if (!Number.isInteger(buffer.height) || buffer.height <= 0) {
    throw new RangeError(`${label}.height must be a positive integer, received ${String(buffer.height)}`);
  }
  const expectedLength = buffer.width * buffer.height * 4;
  if (!(buffer.data instanceof Uint8ClampedArray) || buffer.data.length !== expectedLength) {
    throw new RangeError(
      `${label}.data must be a Uint8ClampedArray of length ${expectedLength}, received ${String(buffer.data?.length)}`,
    );
  }
}

function assertPositiveInteger(value: number, label: string): void {
  if (!Number.isInteger(value) || value <= 0) {
    throw new RangeError(`${label} must be a positive integer, received ${String(value)}`);
  }
}

function assertNonNegativeFinite(value: number, label: string): void {
  if (!Number.isFinite(value) || value < 0) {
    throw new RangeError(`${label} must be a non-negative finite number, received ${String(value)}`);
  }
}

function rgbMaxChannelDist(
  r1: number,
  g1: number,
  b1: number,
  r2: number,
  g2: number,
  b2: number,
): number {
  const dr = Math.abs(r1 - r2);
  const dg = Math.abs(g1 - g2);
  const db = Math.abs(b1 - b2);
  return Math.max(dr, dg, db);
}

function medianOf(values: number[]): number {
  if (values.length === 0) {
    return 0;
  }
  const sorted = [...values].sort((a, b) => a - b);
  const mid = Math.floor(sorted.length / 2);
  if (sorted.length % 2 === 1) {
    return sorted[mid];
  }
  return (sorted[mid - 1] + sorted[mid]) * 0.5;
}

/**
 * Compute global per-channel RGB standard deviation (max over R, G, B) using a uniform
 * sampling grid so large sheets remain fast while accurately flagging flat/solid images.
 */
function computeGlobalMaxChannelStd(sheet: PixelBuffer): number {
  const { width, height, data } = sheet;
  const stepX = Math.max(1, Math.floor(width / 128));
  const stepY = Math.max(1, Math.floor(height / 128));

  let sumR = 0;
  let sumG = 0;
  let sumB = 0;
  let count = 0;

  for (let y = 0; y < height; y += stepY) {
    const rowOff = y * width * 4;
    for (let x = 0; x < width; x += stepX) {
      const idx = rowOff + x * 4;
      sumR += data[idx];
      sumG += data[idx + 1];
      sumB += data[idx + 2];
      count++;
    }
  }

  if (count === 0) {
    return 0;
  }

  const meanR = sumR / count;
  const meanG = sumG / count;
  const meanB = sumB / count;

  let varR = 0;
  let varG = 0;
  let varB = 0;
  for (let y = 0; y < height; y += stepY) {
    const rowOff = y * width * 4;
    for (let x = 0; x < width; x += stepX) {
      const idx = rowOff + x * 4;
      const dr = data[idx] - meanR;
      const dg = data[idx + 1] - meanG;
      const db = data[idx + 2] - meanB;
      varR += dr * dr;
      varG += dg * dg;
      varB += db * db;
    }
  }

  return Math.sqrt(Math.max(varR, varG, varB) / count);
}

function computeRowStatsRange(
  sheet: PixelBuffer,
  x0: number,
  x1: number,
  y0: number,
  y1: number,
): LineStats[] {
  const { width, data } = sheet;
  const spanW = Math.max(1, x1 - x0);
  const step = Math.max(1, Math.floor(spanW / MAX_LINE_SAMPLES));
  const result: LineStats[] = new Array<LineStats>(y1 - y0);

  for (let y = y0; y < y1; y++) {
    const rowBase = y * width * 4;
    let sumR = 0;
    let sumG = 0;
    let sumB = 0;
    let sumGrad = 0;
    let count = 0;
    let prevR = 0;
    let prevG = 0;
    let prevB = 0;

    for (let x = x0; x < x1; x += step) {
      const idx = rowBase + x * 4;
      const r = data[idx];
      const g = data[idx + 1];
      const b = data[idx + 2];
      sumR += r;
      sumG += g;
      sumB += b;
      if (count > 0) {
        sumGrad += (Math.abs(r - prevR) + Math.abs(g - prevG) + Math.abs(b - prevB)) / 3;
      }
      prevR = r;
      prevG = g;
      prevB = b;
      count++;
    }

    const meanR = count > 0 ? sumR / count : 0;
    const meanG = count > 0 ? sumG / count : 0;
    const meanB = count > 0 ? sumB / count : 0;

    let varSum = 0;
    let outliers = 0;
    for (let x = x0; x < x1; x += step) {
      const idx = rowBase + x * 4;
      const dr = data[idx] - meanR;
      const dg = data[idx + 1] - meanG;
      const db = data[idx + 2] - meanB;
      varSum += (dr * dr + dg * dg + db * db) / 3;
      if (
        Math.abs(dr) > OUTLIER_CHANNEL_DIFF ||
        Math.abs(dg) > OUTLIER_CHANNEL_DIFF ||
        Math.abs(db) > OUTLIER_CHANNEL_DIFF
      ) {
        outliers++;
      }
    }

    result[y - y0] = {
      meanR,
      meanG,
      meanB,
      std: count > 0 ? Math.sqrt(varSum / count) : 0,
      meanGrad: count > 1 ? sumGrad / (count - 1) : 0,
      outlierFrac: count > 0 ? outliers / count : 0,
    };
  }

  return result;
}

function computeColStatsRange(
  sheet: PixelBuffer,
  x0: number,
  x1: number,
  y0: number,
  y1: number,
): LineStats[] {
  const { width, data } = sheet;
  const spanH = Math.max(1, y1 - y0);
  const step = Math.max(1, Math.floor(spanH / MAX_LINE_SAMPLES));
  const result: LineStats[] = new Array<LineStats>(x1 - x0);

  for (let x = x0; x < x1; x++) {
    let sumR = 0;
    let sumG = 0;
    let sumB = 0;
    let sumGrad = 0;
    let count = 0;
    let prevR = 0;
    let prevG = 0;
    let prevB = 0;

    for (let y = y0; y < y1; y += step) {
      const idx = (y * width + x) * 4;
      const r = data[idx];
      const g = data[idx + 1];
      const b = data[idx + 2];
      sumR += r;
      sumG += g;
      sumB += b;
      if (count > 0) {
        sumGrad += (Math.abs(r - prevR) + Math.abs(g - prevG) + Math.abs(b - prevB)) / 3;
      }
      prevR = r;
      prevG = g;
      prevB = b;
      count++;
    }

    const meanR = count > 0 ? sumR / count : 0;
    const meanG = count > 0 ? sumG / count : 0;
    const meanB = count > 0 ? sumB / count : 0;

    let varSum = 0;
    let outliers = 0;
    for (let y = y0; y < y1; y += step) {
      const idx = (y * width + x) * 4;
      const dr = data[idx] - meanR;
      const dg = data[idx + 1] - meanG;
      const db = data[idx + 2] - meanB;
      varSum += (dr * dr + dg * dg + db * db) / 3;
      if (
        Math.abs(dr) > OUTLIER_CHANNEL_DIFF ||
        Math.abs(dg) > OUTLIER_CHANNEL_DIFF ||
        Math.abs(db) > OUTLIER_CHANNEL_DIFF
      ) {
        outliers++;
      }
    }

    result[x - x0] = {
      meanR,
      meanG,
      meanB,
      std: count > 0 ? Math.sqrt(varSum / count) : 0,
      meanGrad: count > 1 ? sumGrad / (count - 1) : 0,
      outlierFrac: count > 0 ? outliers / count : 0,
    };
  }

  return result;
}

function computeCentralMedianStd(stats: readonly LineStats[]): number {
  const n = stats.length;
  if (n === 0) {
    return 0;
  }
  const start = Math.floor(n * 0.1);
  const end = Math.max(start + 1, Math.ceil(n * 0.9));
  const values: number[] = [];
  for (let i = start; i < end; i++) {
    values.push(stats[i].std);
  }
  return medianOf(values);
}

function isUniformLine(stat: LineStats, stdThreshold: number): boolean {
  return stat.std <= stdThreshold && stat.meanGrad <= 9 && stat.outlierFrac <= 0.08;
}

/**
 * Scan inward from one edge of a 1D line-stats array to detect an outer margin strip.
 * Returns the detected margin width in pixels (0 if none).
 */
function detectEdgeMargin(
  stats: readonly LineStats[],
  fromEnd: boolean,
  maxMargin: number,
  medianAxisStd: number,
): { width: number; color?: [number, number, number] } {
  const n = stats.length;
  if (n === 0 || maxMargin <= 0 || medianAxisStd < FLAT_AXIS_MEDIAN_STD_THRESHOLD) {
    return { width: 0 };
  }

  const stdThreshold = Math.min(13, Math.max(3.0, medianAxisStd * 0.35));
  const firstIdx = fromEnd ? n - 1 : 0;
  const first = stats[firstIdx];
  if (!isUniformLine(first, stdThreshold)) {
    return { width: 0 };
  }

  let runLen = 0;
  let sumR = 0;
  let sumG = 0;
  let sumB = 0;

  while (runLen < maxMargin) {
    const idx = fromEnd ? n - 1 - runLen : runLen;
    const s = stats[idx];
    if (!isUniformLine(s, stdThreshold)) {
      break;
    }
    const dist = rgbMaxChannelDist(s.meanR, s.meanG, s.meanB, first.meanR, first.meanG, first.meanB);
    if (dist > COLOR_SAME_THRESHOLD) {
      break;
    }
    sumR += s.meanR;
    sumG += s.meanG;
    sumB += s.meanB;
    runLen++;
  }

  // If the uniform strip hits the hard cap and continues seamlessly beyond it,
  // it is likely uniform scene content (e.g. sky or studio backdrop) rather than a bounded border.
  if (runLen >= maxMargin) {
    const probeIdx = fromEnd ? n - 1 - runLen : runLen;
    if (probeIdx >= 0 && probeIdx < n) {
      const probe = stats[probeIdx];
      const probeDist = rgbMaxChannelDist(
        probe.meanR,
        probe.meanG,
        probe.meanB,
        first.meanR,
        first.meanG,
        first.meanB,
      );
      if (isUniformLine(probe, stdThreshold) && probeDist <= COLOR_SAME_THRESHOLD) {
        return { width: 0 };
      }
    }
  }

  if (runLen === 0) {
    return { width: 0 };
  }

  const avgR = sumR / runLen;
  const avgG = sumG / runLen;
  const avgB = sumB / runLen;

  // Absorb at most 1px of JPEG ringing immediately adjacent to a detected outer margin
  // if that transition line is still very close to the margin color and low variance.
  if (runLen < maxMargin) {
    const nextIdx = fromEnd ? n - 1 - runLen : runLen;
    if (nextIdx >= 0 && nextIdx < n) {
      const next = stats[nextIdx];
      const nextDist = rgbMaxChannelDist(next.meanR, next.meanG, next.meanB, avgR, avgG, avgB);
      if (nextDist <= 18 && next.std <= Math.min(20, medianAxisStd * 0.45)) {
        runLen++;
      }
    }
  }

  return { width: runLen, color: [avgR, avgG, avgB] };
}

/**
 * Extract contiguous uniform runs of consistent color from `stats` within `[winStart, winEnd)`.
 */
function findUniformRunsInWindow(
  stats: readonly LineStats[],
  winStart: number,
  winEnd: number,
  stdThreshold: number,
  maxRunWidth: number,
): DividerRun[] {
  const n = stats.length;
  const clampedStart = Math.max(1, winStart);
  const clampedEnd = Math.min(n - 1, winEnd);
  const runs: DividerRun[] = [];

  // Expand slightly outside window to capture full run extent for runs intersecting the window.
  let i = clampedStart;
  while (i < clampedEnd) {
    if (!isUniformLine(stats[i], stdThreshold)) {
      i++;
      continue;
    }

    const seed = stats[i];
    // Expand left while uniform and same color
    let start = i;
    while (start > 1) {
      const prev = stats[start - 1];
      if (!isUniformLine(prev, stdThreshold)) {
        break;
      }
      if (
        rgbMaxChannelDist(prev.meanR, prev.meanG, prev.meanB, seed.meanR, seed.meanG, seed.meanB) >
        COLOR_SAME_THRESHOLD
      ) {
        break;
      }
      start--;
    }

    // Expand right while uniform and same color
    let end = i + 1;
    while (end < n - 1) {
      const next = stats[end];
      if (!isUniformLine(next, stdThreshold)) {
        break;
      }
      if (
        rgbMaxChannelDist(next.meanR, next.meanG, next.meanB, seed.meanR, seed.meanG, seed.meanB) >
        COLOR_SAME_THRESHOLD
      ) {
        break;
      }
      end++;
    }

    const width = end - start;
    if (width >= 1 && width <= maxRunWidth) {
      let sumR = 0;
      let sumG = 0;
      let sumB = 0;
      let sumStd = 0;
      for (let k = start; k < end; k++) {
        sumR += stats[k].meanR;
        sumG += stats[k].meanG;
        sumB += stats[k].meanB;
        sumStd += stats[k].std;
      }
      runs.push({
        start,
        end,
        width,
        center: (start + end) * 0.5,
        meanR: sumR / width,
        meanG: sumG / width,
        meanB: sumB / width,
        avgStd: sumStd / width,
      });
    }

    i = Math.max(i + 1, end);
  }

  return runs;
}

/**
 * Refine a detected divider run by absorbing up to 1px of JPEG compression ringing
 * on either side when the adjacent line stays very close to the divider color.
 */
function refineDividerRunForRinging(
  run: DividerRun,
  stats: readonly LineStats[],
  medianAxisStd: number,
  maxRunWidth: number,
): DividerRun {
  let { start, end } = run;
  const maxRingStd = Math.min(22, medianAxisStd * 0.48);

  if (end - start < maxRunWidth && start > 1) {
    const left = stats[start - 1];
    const dist = rgbMaxChannelDist(left.meanR, left.meanG, left.meanB, run.meanR, run.meanG, run.meanB);
    if (dist <= 18 && left.std <= maxRingStd) {
      start--;
    }
  }

  if (end - start < maxRunWidth && end < stats.length - 1) {
    const right = stats[end];
    const dist = rgbMaxChannelDist(right.meanR, right.meanG, right.meanB, run.meanR, run.meanG, run.meanB);
    if (dist <= 18 && right.std <= maxRingStd) {
      end++;
    }
  }

  const width = end - start;
  return {
    ...run,
    start,
    end,
    width,
    center: (start + end) * 0.5,
  };
}

/**
 * Detect `count - 1` inter-cell divider bands along one axis within an inner content range.
 * Returns `null` if no consistent divider grid is found (e.g. borderless or flat).
 */
function detectAxisDividers(
  stats: readonly LineStats[],
  count: number,
  preferredMarginColor?: [number, number, number],
): { bands: DividerRun[]; gutterPx: number } | null {
  if (count <= 1) {
    return null;
  }
  const innerDim = stats.length;
  if (innerDim < count * 2) {
    return null;
  }

  const medianAxisStd = computeCentralMedianStd(stats);
  if (medianAxisStd < FLAT_AXIS_MEDIAN_STD_THRESHOLD) {
    return null;
  }

  const stdThreshold = Math.min(14, Math.max(3.2, medianAxisStd * 0.38));
  const approxCellSize = innerDim / count;
  const searchRadius = Math.max(4, Math.floor(approxCellSize * 0.2));
  const maxRunWidth = Math.max(1, Math.floor(approxCellSize * MAX_GUTTER_CELL_RATIO));

  const chosen: DividerRun[] = [];

  for (let k = 1; k < count; k++) {
    const nominalCenter = (k / count) * innerDim;
    const winStart = Math.floor(nominalCenter - searchRadius);
    const winEnd = Math.ceil(nominalCenter + searchRadius);

    const candidates = findUniformRunsInWindow(stats, winStart, winEnd, stdThreshold, maxRunWidth);
    if (candidates.length === 0) {
      return null;
    }

    // Score each candidate run: prefer closeness to nominal divider center, low std,
    // and matching margin color (if outer margins were detected).
    let bestRun = candidates[0];
    let bestScore = Infinity;

    for (const run of candidates) {
      const centerDistNorm = Math.abs(run.center - nominalCenter) / Math.max(1, searchRadius);
      const stdPenalty = run.avgStd / Math.max(1, stdThreshold);
      let colorPenalty = 0;
      if (preferredMarginColor) {
        const cDist = rgbMaxChannelDist(
          run.meanR,
          run.meanG,
          run.meanB,
          preferredMarginColor[0],
          preferredMarginColor[1],
          preferredMarginColor[2],
        );
        colorPenalty = cDist <= 28 ? -0.35 : cDist / 255;
      }
      const score = centerDistNorm * 1.2 + stdPenalty * 0.5 + colorPenalty;
      if (score < bestScore) {
        bestScore = score;
        bestRun = run;
      }
    }

    const refined = refineDividerRunForRinging(bestRun, stats, medianAxisStd, maxRunWidth);
    chosen.push(refined);
  }

  // Verify dividers do not overlap and are strictly increasing.
  for (let i = 1; i < chosen.length; i++) {
    if (chosen[i].start <= chosen[i - 1].end) {
      return null;
    }
  }

  // Verify color consistency across all detected dividers along this axis.
  const first = chosen[0];
  for (let i = 1; i < chosen.length; i++) {
    const dist = rgbMaxChannelDist(
      chosen[i].meanR,
      chosen[i].meanG,
      chosen[i].meanB,
      first.meanR,
      first.meanG,
      first.meanB,
    );
    if (dist > DIVIDER_COLOR_CONSISTENCY_THRESHOLD) {
      return null;
    }
  }

  // Verify width consistency across all detected dividers along this axis.
  const widths = chosen.map((r) => r.width);
  const medWidth = medianOf(widths);
  const maxAllowedDelta = Math.max(4, Math.ceil(medWidth * 0.5));
  for (const w of widths) {
    if (Math.abs(w - medWidth) > maxAllowedDelta) {
      return null;
    }
  }

  // For single-divider axes (count === 2), verify the divider actually separates distinct interior content
  // on both sides so an accidental 1px uniform feature in a borderless sheet is not misread as a gutter.
  if (count === 2) {
    const band = chosen[0];
    const leftProbe = band.start > 0 ? stats[band.start - 1] : null;
    const rightProbe = band.end < innerDim ? stats[band.end] : null;
    const leftJump =
      leftProbe !== null &&
      (leftProbe.std > stdThreshold ||
        rgbMaxChannelDist(
          leftProbe.meanR,
          leftProbe.meanG,
          leftProbe.meanB,
          band.meanR,
          band.meanG,
          band.meanB,
        ) > COLOR_SAME_THRESHOLD);
    const rightJump =
      rightProbe !== null &&
      (rightProbe.std > stdThreshold ||
        rgbMaxChannelDist(
          rightProbe.meanR,
          rightProbe.meanG,
          rightProbe.meanB,
          band.meanR,
          band.meanG,
          band.meanB,
        ) > COLOR_SAME_THRESHOLD);
    if (!leftJump || !rightJump) {
      return null;
    }
  }

  return {
    bands: chosen,
    gutterPx: Math.max(1, Math.round(medWidth)),
  };
}

function buildUniformSpans(
  innerStart: number,
  innerEnd: number,
  count: number,
  gutterPx: number,
  axisLabel: string,
): Span[] {
  const avail = innerEnd - innerStart;
  const totalGutter = Math.max(0, count - 1) * gutterPx;
  const rawCell = (avail - totalGutter) / count;
  if (rawCell < 1) {
    throw new RangeError(
      `Margins and ${axisLabel} gutter (${gutterPx}px) leave less than 1px per cell (available=${avail}px, count=${count})`,
    );
  }

  const uniformCell = Math.max(1, Math.floor(rawCell));
  const spans: Span[] = new Array<Span>(count);
  for (let i = 0; i < count; i++) {
    const start = Math.round(innerStart + i * (rawCell + gutterPx));
    const clampedStart = Math.min(Math.max(innerStart, start), innerEnd - uniformCell);
    spans[i] = { start: clampedStart, end: clampedStart + uniformCell };
  }
  return spans;
}

function buildSpansFromDividerBands(
  innerStart: number,
  innerEnd: number,
  bands: readonly DividerRun[],
): Span[] {
  const spans: Span[] = [];
  let cursor = innerStart;
  for (const band of bands) {
    const bandStartAbs = innerStart + band.start;
    const bandEndAbs = innerStart + band.end;
    spans.push({ start: cursor, end: Math.max(cursor + 1, bandStartAbs) });
    cursor = bandEndAbs;
  }
  spans.push({ start: cursor, end: Math.max(cursor + 1, innerEnd) });
  return spans;
}

function applyInsetToRect(rect: Rect, insetPx: number, imageWidth: number, imageHeight: number): Rect {
  if (insetPx <= 0) {
    return rect;
  }
  const inset = Math.round(insetPx);
  const maxInsetX = Math.floor((rect.width - 1) / 2);
  const maxInsetY = Math.floor((rect.height - 1) / 2);
  const effInsetX = Math.min(inset, maxInsetX);
  const effInsetY = Math.min(inset, maxInsetY);
  const x = Math.max(0, Math.min(imageWidth - 1, rect.x + effInsetX));
  const y = Math.max(0, Math.min(imageHeight - 1, rect.y + effInsetY));
  const width = Math.max(1, Math.min(imageWidth - x, rect.width - 2 * effInsetX));
  const height = Math.max(1, Math.min(imageHeight - y, rect.height - 2 * effInsetY));
  return { x, y, width, height };
}

/**
 * Automatically detect outer margins and inter-cell divider gutters in a contact sheet
 * for arbitrary `cols x rows`, with full manual override support and flat-image protection.
 */
export function detectContactSheetGrid(
  sheet: PixelBuffer,
  options: DetectContactSheetGridOptions,
): GridLayout {
  assertValidPixelBuffer(sheet, 'sheet');
  assertPositiveInteger(options.cols, 'cols');
  assertPositiveInteger(options.rows, 'rows');

  const cols = options.cols;
  const rows = options.rows;
  const totalSlots = cols * rows;
  const readingOrder: GridReadingOrder = options.readingOrder ?? 'row-major';
  if (readingOrder !== 'row-major' && readingOrder !== 'col-major') {
    throw new RangeError(`readingOrder must be 'row-major' or 'col-major', received ${String(readingOrder)}`);
  }

  if (options.frameCount !== undefined) {
    if (!Number.isInteger(options.frameCount) || options.frameCount < 1 || options.frameCount > totalSlots) {
      throw new RangeError(
        `frameCount must be an integer in [1, ${totalSlots}], received ${String(options.frameCount)}`,
      );
    }
  }

  if (options.cellIndices !== undefined) {
    if (!Array.isArray(options.cellIndices) || options.cellIndices.length === 0) {
      throw new RangeError('cellIndices must be a non-empty array of valid 0-based cell indices');
    }
    for (let i = 0; i < options.cellIndices.length; i++) {
      const idx = options.cellIndices[i];
      if (!Number.isInteger(idx) || idx < 0 || idx >= totalSlots) {
        throw new RangeError(
          `cellIndices[${i}] must be an integer in [0, ${totalSlots - 1}], received ${String(idx)}`,
        );
      }
    }
  }

  const insetPx = options.insetPx ?? 0;
  assertNonNegativeFinite(insetPx, 'insetPx');

  const manualMarginLeft = options.marginLeft ?? options.marginPx;
  const manualMarginRight = options.marginRight ?? options.marginPx;
  const manualMarginTop = options.marginTop ?? options.marginPx;
  const manualMarginBottom = options.marginBottom ?? options.marginPx;
  const manualGutterX = options.gutterX ?? options.gutterPx;
  const manualGutterY = options.gutterY ?? options.gutterPx;

  if (manualMarginLeft !== undefined) assertNonNegativeFinite(manualMarginLeft, 'marginLeft');
  if (manualMarginRight !== undefined) assertNonNegativeFinite(manualMarginRight, 'marginRight');
  if (manualMarginTop !== undefined) assertNonNegativeFinite(manualMarginTop, 'marginTop');
  if (manualMarginBottom !== undefined) assertNonNegativeFinite(manualMarginBottom, 'marginBottom');
  if (manualGutterX !== undefined) assertNonNegativeFinite(manualGutterX, 'gutterX');
  if (manualGutterY !== undefined) assertNonNegativeFinite(manualGutterY, 'gutterY');

  const { width: imageWidth, height: imageHeight } = sheet;
  const disableAutoDetect = options.disableAutoDetect === true;

  // Flat-image guard: prevent auto-detect from falsely eating uniform/solid images.
  const isFlatImage = !disableAutoDetect && computeGlobalMaxChannelStd(sheet) < FLAT_GLOBAL_STD_THRESHOLD;
  const shouldAutoDetect = !disableAutoDetect && !isFlatImage;

  let marginLeft = 0;
  let marginRight = 0;
  let marginTop = 0;
  let marginBottom = 0;
  let autoDetectedAny = false;
  let detectedMarginColor: [number, number, number] | undefined;

  if (shouldAutoDetect) {
    const fullRowStats = computeRowStatsRange(sheet, 0, imageWidth, 0, imageHeight);
    const fullColStats = computeColStatsRange(sheet, 0, imageWidth, 0, imageHeight);
    const medianRowStd = computeCentralMedianStd(fullRowStats);
    const medianColStd = computeCentralMedianStd(fullColStats);

    const maxMarginY = Math.min(
      Math.floor(imageHeight * MAX_MARGIN_RATIO),
      Math.floor((imageHeight / rows) * MAX_MARGIN_CELL_RATIO),
    );
    const maxMarginX = Math.min(
      Math.floor(imageWidth * MAX_MARGIN_RATIO),
      Math.floor((imageWidth / cols) * MAX_MARGIN_CELL_RATIO),
    );

    const topRes =
      manualMarginTop === undefined
        ? detectEdgeMargin(fullRowStats, false, maxMarginY, medianRowStd)
        : { width: Math.round(manualMarginTop) };
    const bottomRes =
      manualMarginBottom === undefined
        ? detectEdgeMargin(fullRowStats, true, maxMarginY, medianRowStd)
        : { width: Math.round(manualMarginBottom) };
    const leftRes =
      manualMarginLeft === undefined
        ? detectEdgeMargin(fullColStats, false, maxMarginX, medianColStd)
        : { width: Math.round(manualMarginLeft) };
    const rightRes =
      manualMarginRight === undefined
        ? detectEdgeMargin(fullColStats, true, maxMarginX, medianColStd)
        : { width: Math.round(manualMarginRight) };

    marginTop = topRes.width;
    marginBottom = bottomRes.width;
    marginLeft = leftRes.width;
    marginRight = rightRes.width;

    if (
      (manualMarginTop === undefined && topRes.width > 0) ||
      (manualMarginBottom === undefined && bottomRes.width > 0) ||
      (manualMarginLeft === undefined && leftRes.width > 0) ||
      (manualMarginRight === undefined && rightRes.width > 0)
    ) {
      autoDetectedAny = true;
    }

    detectedMarginColor =
      ('color' in topRes ? topRes.color : undefined) ??
      ('color' in leftRes ? leftRes.color : undefined) ??
      ('color' in bottomRes ? bottomRes.color : undefined) ??
      ('color' in rightRes ? rightRes.color : undefined);
  } else {
    marginLeft = Math.round(manualMarginLeft ?? 0);
    marginRight = Math.round(manualMarginRight ?? 0);
    marginTop = Math.round(manualMarginTop ?? 0);
    marginBottom = Math.round(manualMarginBottom ?? 0);
  }

  const innerX0 = marginLeft;
  const innerX1 = imageWidth - marginRight;
  const innerY0 = marginTop;
  const innerY1 = imageHeight - marginBottom;

  if (innerX1 - innerX0 < cols) {
    throw new RangeError(
      `Horizontal margins (left=${marginLeft}, right=${marginRight}) exceed available image width (${imageWidth}) for ${cols} cols`,
    );
  }
  if (innerY1 - innerY0 < rows) {
    throw new RangeError(
      `Vertical margins (top=${marginTop}, bottom=${marginBottom}) exceed available image height (${imageHeight}) for ${rows} rows`,
    );
  }

  let gutterX = 0;
  let gutterY = 0;
  let colSpans: Span[];
  let rowSpans: Span[];

  // Vertical gutters (between columns)
  if (cols === 1) {
    gutterX = 0;
    colSpans = [{ start: innerX0, end: innerX1 }];
  } else if (manualGutterX !== undefined) {
    gutterX = Math.round(manualGutterX);
    colSpans = buildUniformSpans(innerX0, innerX1, cols, gutterX, 'horizontal');
  } else if (shouldAutoDetect) {
    const innerColStats = computeColStatsRange(sheet, innerX0, innerX1, innerY0, innerY1);
    const detectedX = detectAxisDividers(innerColStats, cols, detectedMarginColor);
    if (detectedX) {
      gutterX = detectedX.gutterPx;
      colSpans = buildSpansFromDividerBands(innerX0, innerX1, detectedX.bands);
      autoDetectedAny = true;
    } else {
      gutterX = 0;
      colSpans = buildUniformSpans(innerX0, innerX1, cols, 0, 'horizontal');
    }
  } else {
    gutterX = 0;
    colSpans = buildUniformSpans(innerX0, innerX1, cols, 0, 'horizontal');
  }

  // Horizontal gutters (between rows)
  if (rows === 1) {
    gutterY = 0;
    rowSpans = [{ start: innerY0, end: innerY1 }];
  } else if (manualGutterY !== undefined) {
    gutterY = Math.round(manualGutterY);
    rowSpans = buildUniformSpans(innerY0, innerY1, rows, gutterY, 'vertical');
  } else if (shouldAutoDetect) {
    const innerRowStats = computeRowStatsRange(sheet, innerX0, innerX1, innerY0, innerY1);
    const detectedY = detectAxisDividers(innerRowStats, rows, detectedMarginColor);
    if (detectedY) {
      gutterY = detectedY.gutterPx;
      rowSpans = buildSpansFromDividerBands(innerY0, innerY1, detectedY.bands);
      autoDetectedAny = true;
    } else {
      gutterY = 0;
      rowSpans = buildUniformSpans(innerY0, innerY1, rows, 0, 'vertical');
    }
  } else {
    gutterY = 0;
    rowSpans = buildUniformSpans(innerY0, innerY1, rows, 0, 'vertical');
  }

  // Build ordered grid cells according to readingOrder
  const orderedCells: Rect[] = new Array<Rect>(totalSlots);
  for (let slot = 0; slot < totalSlots; slot++) {
    const col = readingOrder === 'row-major' ? slot % cols : Math.floor(slot / rows);
    const row = readingOrder === 'row-major' ? Math.floor(slot / cols) : slot % rows;
    const rawRect: Rect = {
      x: colSpans[col].start,
      y: rowSpans[row].start,
      width: Math.max(1, colSpans[col].end - colSpans[col].start),
      height: Math.max(1, rowSpans[row].end - rowSpans[row].start),
    };
    orderedCells[slot] = applyInsetToRect(rawRect, insetPx, imageWidth, imageHeight);
  }

  let selectedCells: Rect[];
  if (options.cellIndices && options.cellIndices.length > 0) {
    selectedCells = options.cellIndices.map((idx) => orderedCells[idx]);
  } else if (options.frameCount !== undefined) {
    selectedCells = orderedCells.slice(0, options.frameCount);
  } else {
    selectedCells = orderedCells;
  }

  const cellWidth = Math.max(1, Math.round(medianOf(selectedCells.map((c) => c.width))));
  const cellHeight = Math.max(1, Math.round(medianOf(selectedCells.map((c) => c.height))));

  return {
    cols,
    rows,
    readingOrder,
    imageWidth,
    imageHeight,
    marginLeft,
    marginRight,
    marginTop,
    marginBottom,
    gutterX,
    gutterY,
    cellWidth,
    cellHeight,
    cells: selectedCells,
    detectedDividers: autoDetectedAny,
  };
}
