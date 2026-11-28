/**
 * Browser- and Node-safe Stage 1 Slicer & Pre-Cleaner barrel.
 *
 * NOTE: Node-only sharp I/O lives in `./nodeSlice.js` and is intentionally NOT
 * re-exported here so browser/Vite builds can import from `src/slicer/index.js`
 * cleanly without bundling native Node dependencies.
 */

export {
  assertValidPixelBuffer,
  detectContactSheetGrid,
  type DetectContactSheetGridOptions,
} from './gridDetect.js';

export {
  computeFrameAlignment,
  cropAndResizeCell,
  translateBuffer,
  type FrameAlignmentOptions,
} from './stabilize.js';

export {
  computeColorStats,
  matchFrameColor,
  matchSequenceColors,
  type MatchSequenceColorsOptions,
  type MatchSequenceColorsResult,
} from './colorMatch.js';

export { sliceContactSheet, type SlicePipelineOptions } from './pipeline.js';
