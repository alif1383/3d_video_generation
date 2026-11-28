import type {
  AlignmentOffset,
  ColorStats,
  PixelBuffer,
  SliceContactSheetOptions,
  SlicedContactSheet,
} from '../core/types.js';
import { computeColorStats, matchSequenceColors } from './colorMatch.js';
import {
  assertValidPixelBuffer,
  detectContactSheetGrid,
  type DetectContactSheetGridOptions,
} from './gridDetect.js';
import { computeFrameAlignment, cropAndResizeCell, translateBuffer } from './stabilize.js';

export type SlicePipelineOptions = SliceContactSheetOptions &
  Pick<DetectContactSheetGridOptions, 'marginPx' | 'gutterPx'>;

const DEFAULT_STABILIZE_MAX_SHIFT_PX = 16;
const DEFAULT_COLOR_MATCH_STRENGTH = 0.75;
const MIN_APPLY_ALIGNMENT_SCORE = 0.0;

/**
 * Shared browser/Node contact-sheet slicing & pre-cleaning pipeline.
 *
 * Stages:
 * 1. Auto/manual outer-margin & inter-cell divider detection (`detectContactSheetGrid`).
 * 2. Native-resolution cell extraction normalized to uniform `(cellWidth, cellHeight)`.
 * 3. Optional 2D gradient + zero-mean luma NCC sub-pixel stabilization (`computeFrameAlignment` + `translateBuffer`).
 * 4. Optional post-stabilization inward crop (`cropPaddingRatio`) to remove clamped edges.
 * 5. Optional per-channel RGB exposure/color normalization (`matchSequenceColors`).
 */
export function sliceContactSheet(
  sheet: PixelBuffer,
  options: SlicePipelineOptions,
): SlicedContactSheet {
  assertValidPixelBuffer(sheet, 'sheet');

  const layout = detectContactSheetGrid(sheet, options);
  const frameCount = layout.cells.length;

  const refIdx = options.referenceFrameIndex ?? 0;
  if (!Number.isInteger(refIdx) || refIdx < 0 || refIdx >= frameCount) {
    throw new RangeError(
      `referenceFrameIndex must be an integer in [0, ${frameCount - 1}], received ${String(refIdx)}`,
    );
  }

  const cropPaddingRatio = options.cropPaddingRatio ?? 0;
  if (!Number.isFinite(cropPaddingRatio) || cropPaddingRatio < 0 || cropPaddingRatio >= 0.5) {
    throw new RangeError(
      `cropPaddingRatio must be a finite number in [0, 0.5), received ${String(cropPaddingRatio)}`,
    );
  }

  const baseWidth = layout.cellWidth;
  const baseHeight = layout.cellHeight;

  // Step 1: Extract every detected cell to uniform native dimensions
  const rawFrames: PixelBuffer[] = layout.cells.map((cell) =>
    cropAndResizeCell(sheet, cell, baseWidth, baseHeight),
  );

  // Step 2: Optional 2D gradient-NCC sub-pixel stabilization against referenceFrameIndex
  const enableStabilize = options.stabilize ?? true;
  const maxShiftPx = options.stabilizeMaxShiftPx ?? DEFAULT_STABILIZE_MAX_SHIFT_PX;

  const alignments: AlignmentOffset[] = new Array<AlignmentOffset>(frameCount);
  const stabilizedFrames: PixelBuffer[] = new Array<PixelBuffer>(frameCount);

  if (enableStabilize && frameCount > 1) {
    const refFrame = rawFrames[refIdx];
    for (let i = 0; i < frameCount; i++) {
      if (i === refIdx) {
        alignments[i] = { dx: 0, dy: 0, score: 1 };
        stabilizedFrames[i] = refFrame;
      } else {
        const offset = computeFrameAlignment(refFrame, rawFrames[i], { maxShiftPx });
        if (offset.score > MIN_APPLY_ALIGNMENT_SCORE) {
          alignments[i] = offset;
          stabilizedFrames[i] = translateBuffer(rawFrames[i], offset.dx, offset.dy);
        } else {
          alignments[i] = { dx: 0, dy: 0, score: offset.score };
          stabilizedFrames[i] = rawFrames[i];
        }
      }
    }
  } else {
    for (let i = 0; i < frameCount; i++) {
      alignments[i] = { dx: 0, dy: 0, score: 1 };
      stabilizedFrames[i] = rawFrames[i];
    }
  }

  // Step 3: Optional inward crop to trim edge-clamped stabilization border
  let workingFrames = stabilizedFrames;
  let frameWidth = baseWidth;
  let frameHeight = baseHeight;

  if (cropPaddingRatio > 0) {
    const padX = Math.floor(baseWidth * cropPaddingRatio);
    const padY = Math.floor(baseHeight * cropPaddingRatio);
    const croppedW = Math.max(1, baseWidth - 2 * padX);
    const croppedH = Math.max(1, baseHeight - 2 * padY);
    if (croppedW < baseWidth || croppedH < baseHeight) {
      workingFrames = stabilizedFrames.map((frame) =>
        cropAndResizeCell(
          frame,
          { x: padX, y: padY, width: croppedW, height: croppedH },
          croppedW,
          croppedH,
        ),
      );
      frameWidth = croppedW;
      frameHeight = croppedH;
    }
  }

  // Step 4: Optional per-channel RGB exposure/color normalization
  const enableColorMatch = options.colorMatch ?? true;
  const colorMatchStrength = options.colorMatchStrength ?? DEFAULT_COLOR_MATCH_STRENGTH;

  let finalFrames: PixelBuffer[];
  let referenceColorStats: ColorStats;
  let frameColorStats: ColorStats[];

  if (enableColorMatch && frameCount > 1 && colorMatchStrength > 0) {
    const matched = matchSequenceColors(workingFrames, {
      referenceFrameIndex: refIdx,
      strength: colorMatchStrength,
    });
    finalFrames = matched.frames;
    referenceColorStats = matched.referenceStats;
    frameColorStats = matched.frameStats;
  } else {
    finalFrames = workingFrames;
    frameColorStats = workingFrames.map((frame) => computeColorStats(frame));
    referenceColorStats = frameColorStats[refIdx];
  }

  return {
    layout,
    frames: finalFrames,
    frameWidth,
    frameHeight,
    alignments,
    referenceColorStats,
    frameColorStats,
  };
}
