import type { Canvas2DContext, SubtitleCue } from '../core/types.js';
import { computeLetterboxGeometry } from './vfx.js';

export interface SubtitleRenderOptions {
  /** Optional active shot id; cues tagged with a different `shotId` are suppressed for zero-bleed safety. */
  activeShotId?: string;
  /** Extra vertical margin above the bottom edge (or letterbox bar), in pixels. */
  bottomMarginPx?: number;
  /** Optional letterbox ratio in [0, 0.45] to keep subtitles inside the visible safe area. */
  letterboxRatio?: number;
  /** Font family used for subtitle typography. */
  fontFamily?: string;
  /** Font size in pixels (defaults to responsive ~3.1% of height clamped to [14, 38]). */
  fontSizePx?: number;
  /** Maximum subtitle bar width as a fraction of viewport width (default: 0.78). */
  maxWidthRatio?: number;
  /** Primary subtitle body text color (default: '#f8fafc'). */
  textColor?: string;
  /** Fallback speaker accent color when cue has no explicit `speakerColor`. */
  defaultSpeakerColor?: string;
  /** Optional mapping of speaker names to CSS colors. */
  speakerColors?: Readonly<Record<string, string>>;
  /** Background pill fill color (default: 'rgba(6, 9, 16, 0.82)'). */
  backgroundColor?: string;
  /** Optional subtle border stroke color around subtitle pill. */
  borderColor?: string;
  /** Maximum wrapped lines per subtitle cue (default: 3). */
  maxLines?: number;
}

const DEFAULT_SPEAKER_COLORS: Readonly<Record<string, string>> = {
  dispatch: '#38bdf8',
  'vcpd dispatch': '#38bdf8',
  lucia: '#f472b6',
  jason: '#fbbf24',
  air1: '#60a5fa',
  'air-1': '#60a5fa',
  'vcpd air-1': '#60a5fa',
  narrator: '#e2e8f0',
};

/**
 * Select active subtitle cues at `localTimeSec` with strict half-open `[startSec, endSec)`
 * non-bleed semantics.
 *
 * - A cue is active iff `cue.startSec <= localTimeSec && localTimeSec < cue.endSec`.
 * - At exact `localTimeSec === cue.endSec` (or past it), the cue is strictly inactive (zero bleed).
 * - When `activeShotId` is provided, cues carrying a non-matching `cue.shotId` are excluded.
 */
export function getActiveSubtitles(
  cues: readonly SubtitleCue[] | undefined,
  localTimeSec: number,
  activeShotId?: string,
): SubtitleCue[] {
  if (!cues || cues.length === 0 || !Number.isFinite(localTimeSec)) {
    return [];
  }

  const matched: Array<{ cue: SubtitleCue; index: number }> = [];
  for (let i = 0; i < cues.length; i++) {
    const cue = cues[i];
    if (!cue) {
      continue;
    }
    if (!Number.isFinite(cue.startSec) || !Number.isFinite(cue.endSec)) {
      continue;
    }
    if (cue.endSec <= cue.startSec) {
      continue;
    }
    if (localTimeSec < cue.startSec || localTimeSec >= cue.endSec) {
      continue;
    }
    if (activeShotId !== undefined && cue.shotId !== undefined && cue.shotId !== activeShotId) {
      continue;
    }
    if (typeof cue.text !== 'string' || cue.text.trim().length === 0) {
      continue;
    }
    matched.push({ cue, index: i });
  }

  matched.sort((a, b) =>
    a.cue.startSec !== b.cue.startSec ? a.cue.startSec - b.cue.startSec : a.index - b.index,
  );
  return matched.map((entry) => entry.cue);
}

/**
 * Resolve the display accent color for a subtitle cue's speaker label.
 */
export function resolveSpeakerColor(
  cue: Pick<SubtitleCue, 'speaker' | 'speakerColor'>,
  options?: Pick<SubtitleRenderOptions, 'speakerColors' | 'defaultSpeakerColor'>,
): string {
  if (cue.speakerColor && cue.speakerColor.trim().length > 0) {
    return cue.speakerColor.trim();
  }

  const speaker = cue.speaker?.trim();
  if (speaker) {
    const map = options?.speakerColors;
    if (map) {
      if (map[speaker]) {
        return map[speaker];
      }
      const lower = speaker.toLowerCase();
      for (const [key, color] of Object.entries(map)) {
        if (key.toLowerCase() === lower && color) {
          return color;
        }
      }
    }

    const builtin = DEFAULT_SPEAKER_COLORS[speaker.toLowerCase()];
    if (builtin) {
      return builtin;
    }
  }

  return options?.defaultSpeakerColor ?? '#f9a8d4';
}

function splitLongWord(
  word: string,
  maxWidthPx: number,
  measureWidth: (text: string) => number,
): string[] {
  if (word.length <= 1 || measureWidth(word) <= maxWidthPx) {
    return [word];
  }

  const chunks: string[] = [];
  let current = '';
  for (const ch of word) {
    const next = current + ch;
    if (current.length > 0 && measureWidth(next) > maxWidthPx) {
      chunks.push(current);
      current = ch;
    } else {
      current = next;
    }
  }
  if (current.length > 0) {
    chunks.push(current);
  }
  return chunks;
}

function truncateLineWithEllipsis(
  line: string,
  maxWidthPx: number,
  measureWidth: (text: string) => number,
): string {
  const ellipsis = '…';
  if (measureWidth(line + ellipsis) <= maxWidthPx) {
    return `${line}${ellipsis}`;
  }

  let trimmed = line;
  while (trimmed.length > 0 && measureWidth(`${trimmed}${ellipsis}`) > maxWidthPx) {
    trimmed = trimmed.slice(0, -1).trimEnd();
  }
  return trimmed.length > 0 ? `${trimmed}${ellipsis}` : ellipsis;
}

/**
 * Wrap subtitle text cleanly across explicit line breaks and word boundaries so lines fit
 * within `maxWidthPx` according to `measureWidth`.
 */
export function wrapSubtitleText(
  text: string,
  maxWidthPx: number,
  measureWidth: (segment: string) => number,
  maxLines?: number,
): string[] {
  const trimmed = text.trim();
  if (trimmed.length === 0) {
    return [];
  }

  const safeMaxWidth = Number.isFinite(maxWidthPx) && maxWidthPx > 0 ? maxWidthPx : Infinity;
  const paragraphs = trimmed.split(/\r?\n/);
  const lines: string[] = [];

  for (const paragraph of paragraphs) {
    const cleanPara = paragraph.trim();
    if (cleanPara.length === 0) {
      continue;
    }

    const words = cleanPara.split(/\s+/);
    let currentLine = '';

    for (const rawWord of words) {
      const pieces =
        Number.isFinite(safeMaxWidth) && measureWidth(rawWord) > safeMaxWidth
          ? splitLongWord(rawWord, safeMaxWidth, measureWidth)
          : [rawWord];

      for (const word of pieces) {
        if (currentLine.length === 0) {
          currentLine = word;
        } else {
          const candidate = `${currentLine} ${word}`;
          if (measureWidth(candidate) <= safeMaxWidth) {
            currentLine = candidate;
          } else {
            lines.push(currentLine);
            currentLine = word;
          }
        }
      }
    }

    if (currentLine.length > 0) {
      lines.push(currentLine);
    }
  }

  if (maxLines !== undefined && Number.isInteger(maxLines) && maxLines > 0 && lines.length > maxLines) {
    const kept = lines.slice(0, maxLines);
    kept[maxLines - 1] = truncateLineWithEllipsis(kept[maxLines - 1], safeMaxWidth, measureWidth);
    return kept;
  }

  return lines;
}

function measureTextSafe(ctx: Canvas2DContext, text: string, fontSizePx: number): number {
  if (typeof ctx.measureText === 'function') {
    const metrics = ctx.measureText(text);
    if (metrics && Number.isFinite(metrics.width) && metrics.width >= 0) {
      return metrics.width;
    }
  }
  return text.length * fontSizePx * 0.56;
}

function traceRoundedRect(
  ctx: Canvas2DContext,
  x: number,
  y: number,
  w: number,
  h: number,
  radius: number,
): void {
  const r = Math.max(0, Math.min(radius, w * 0.5, h * 0.5));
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
 * Render already-selected active subtitle cues as crisp post-framegen bottom bars.
 */
export function renderActiveSubtitleCues(
  ctx: Canvas2DContext,
  width: number,
  height: number,
  activeCues: readonly SubtitleCue[],
  options: SubtitleRenderOptions = {},
): void {
  if (activeCues.length === 0 || !Number.isFinite(width) || !Number.isFinite(height) || width <= 0 || height <= 0) {
    return;
  }

  const fontSizePx =
    options.fontSizePx !== undefined && Number.isFinite(options.fontSizePx) && options.fontSizePx > 0
      ? options.fontSizePx
      : Math.max(14, Math.min(38, Math.round(height * 0.031)));

  const fontFamily =
    options.fontFamily ?? 'Inter, "Segoe UI", system-ui, -apple-system, sans-serif';
  const maxWidthRatio =
    options.maxWidthRatio !== undefined &&
    Number.isFinite(options.maxWidthRatio) &&
    options.maxWidthRatio > 0.1 &&
    options.maxWidthRatio <= 1
      ? options.maxWidthRatio
      : 0.78;
  const maxLines = options.maxLines ?? 3;
  const textColor = options.textColor ?? '#f8fafc';
  const backgroundColor = options.backgroundColor ?? 'rgba(6, 9, 16, 0.82)';
  const borderColor = options.borderColor ?? 'rgba(255, 255, 255, 0.16)';

  const padX = Math.round(fontSizePx * 0.85);
  const padY = Math.round(fontSizePx * 0.48);
  const lineHeight = Math.round(fontSizePx * 1.34);
  const cueGap = Math.round(fontSizePx * 0.45);
  const maxTextWidth = Math.max(80, width * maxWidthRatio - padX * 2);

  const letterbox = computeLetterboxGeometry(width, height, options.letterboxRatio);
  const safeBottom =
    letterbox.barHeight > 0
      ? Math.max(0, height - letterbox.barHeight - Math.round(height * 0.025))
      : Math.max(0, height - Math.round(height * 0.055));
  let cursorBottomY = safeBottom - (options.bottomMarginPx ?? 0);

  ctx.save();
  ctx.textBaseline = 'middle';

  const bodyFont = `600 ${fontSizePx}px ${fontFamily}`;
  const speakerFont = `800 ${fontSizePx}px ${fontFamily}`;

  // Stack active cues bottom-up so the most recent cue anchors near the bottom safe edge.
  for (let c = activeCues.length - 1; c >= 0; c--) {
    const cue = activeCues[c];
    const speakerLabel = cue.speaker?.trim();
    const speakerPrefix = speakerLabel ? `${speakerLabel.toUpperCase()}: ` : '';

    ctx.font = speakerFont;
    const speakerPrefixWidth = speakerPrefix
      ? measureTextSafe(ctx, speakerPrefix, fontSizePx)
      : 0;

    ctx.font = bodyFont;
    const measureBody = (s: string) => measureTextSafe(ctx, s, fontSizePx);

    // Wrap full cue text; account for speaker prefix on the first line while preserving explicit newlines.
    const firstLineBudget = Math.max(60, maxTextWidth - speakerPrefixWidth);
    let lines: string[];
    if (speakerPrefix.length > 0 && firstLineBudget < maxTextWidth) {
      const paragraphs = cue.text
        .trim()
        .split(/\r?\n/)
        .map((p) => p.trim())
        .filter((p) => p.length > 0);
      if (paragraphs.length === 0) {
        lines = [];
      } else {
        const firstWords = paragraphs[0].split(/\s+/);
        const firstLineWords: string[] = [];
        let idx = 0;
        while (idx < firstWords.length) {
          const word = firstWords[idx];
          const candidate =
            firstLineWords.length === 0 ? word : `${firstLineWords.join(' ')} ${word}`;
          if (measureBody(candidate) <= firstLineBudget) {
            firstLineWords.push(word);
            idx++;
          } else if (firstLineWords.length === 0) {
            const pieces = splitLongWord(word, firstLineBudget, measureBody);
            firstLineWords.push(pieces[0]);
            if (pieces.length > 1) {
              firstWords[idx] = pieces.slice(1).join('');
            } else {
              idx++;
            }
            break;
          } else {
            break;
          }
        }
        const remainingParagraphs: string[] = [];
        const restFirst = firstWords.slice(idx).join(' ').trim();
        if (restFirst.length > 0) {
          remainingParagraphs.push(restFirst);
        }
        for (let p = 1; p < paragraphs.length; p++) {
          remainingParagraphs.push(paragraphs[p]);
        }
        const restLines =
          remainingParagraphs.length > 0
            ? wrapSubtitleText(
                remainingParagraphs.join('\n'),
                maxTextWidth,
                measureBody,
                Math.max(1, maxLines - 1),
              )
            : [];
        lines =
          maxLines === 1
            ? [
                restLines.length > 0
                  ? truncateLineWithEllipsis(firstLineWords.join(' '), firstLineBudget, measureBody)
                  : firstLineWords.join(' '),
              ]
            : [firstLineWords.join(' '), ...restLines];
      }
    } else {
      lines = wrapSubtitleText(cue.text, maxTextWidth, measureBody, maxLines);
    }

    if (lines.length === 0) {
      continue;
    }

    let boxContentWidth = 0;
    for (let i = 0; i < lines.length; i++) {
      const lineWidth = measureBody(lines[i]) + (i === 0 ? speakerPrefixWidth : 0);
      if (lineWidth > boxContentWidth) {
        boxContentWidth = lineWidth;
      }
    }

    const boxWidth = Math.min(width - 24, Math.ceil(boxContentWidth + padX * 2));
    const boxHeight = Math.ceil(lines.length * lineHeight + padY * 2);
    const boxX = Math.round((width - boxWidth) * 0.5);
    const boxY = Math.max(12, Math.round(cursorBottomY - boxHeight));
    const cornerRadius = Math.max(6, Math.round(fontSizePx * 0.35));

    // Pill backdrop
    ctx.fillStyle = backgroundColor;
    traceRoundedRect(ctx, boxX, boxY, boxWidth, boxHeight, cornerRadius);
    ctx.fill();

    if (borderColor) {
      ctx.strokeStyle = borderColor;
      ctx.lineWidth = 1;
      ctx.stroke();
    }

    // Accent bar on left edge when speaker is present
    const speakerColor = resolveSpeakerColor(cue, options);
    if (speakerPrefix) {
      ctx.fillStyle = speakerColor;
      ctx.fillRect(boxX + 1, boxY + 6, 3, Math.max(4, boxHeight - 12));
    }

    // Crisp text lines
    ctx.textAlign = 'left';
    for (let i = 0; i < lines.length; i++) {
      const lineText = lines[i];
      const lineY = boxY + padY + lineHeight * (i + 0.5);
      const lineBodyW = measureBody(lineText);
      const totalLineW = lineBodyW + (i === 0 ? speakerPrefixWidth : 0);
      const startX = Math.round(boxX + (boxWidth - totalLineW) * 0.5);

      if (i === 0 && speakerPrefix) {
        ctx.font = speakerFont;
        ctx.fillStyle = speakerColor;
        ctx.fillText(speakerPrefix, startX, lineY);

        ctx.font = bodyFont;
        ctx.fillStyle = textColor;
        ctx.fillText(lineText, startX + speakerPrefixWidth, lineY);
      } else {
        ctx.font = bodyFont;
        ctx.fillStyle = textColor;
        ctx.fillText(lineText, startX, lineY);
      }
    }

    cursorBottomY = boxY - cueGap;
  }

  ctx.restore();
}

/**
 * Select active subtitle cues at `timeSec` (strict `[startSec, endSec)` zero-bleed)
 * and render them crisply onto the Canvas2D surface. Returns the rendered active cues.
 */
export function renderSubtitles(
  ctx: Canvas2DContext,
  width: number,
  height: number,
  cues: readonly SubtitleCue[],
  timeSec: number,
  options: SubtitleRenderOptions = {},
): SubtitleCue[] {
  const active = getActiveSubtitles(cues, timeSec, options.activeShotId);
  if (active.length === 0) {
    return [];
  }
  renderActiveSubtitleCues(ctx, width, height, active, options);
  return active;
}
