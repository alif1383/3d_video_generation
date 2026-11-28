import type { Canvas2DContext, PixelBuffer } from '../../src/core/types.js';

export interface RecordedCall {
  method: string;
  args: unknown[];
}

export interface MockCanvasContextResult {
  ctx: Canvas2DContext;
  calls: RecordedCall[];
  saveDepth(): number;
  getBuffer(): PixelBuffer | null;
}

export interface MockCanvasOptions {
  /** Optional backing pixel buffer to support `getImageData` / `putImageData`. */
  pixelBuffer?: PixelBuffer;
  /** Simulate a cross-origin tainted canvas throwing on `getImageData`. */
  throwOnGetImageData?: boolean;
  /** Omit `getImageData` / `putImageData` to simulate minimal contexts. */
  omitImageDataMethods?: boolean;
  /** Fixed character width multiplier for deterministic `measureText`. */
  charWidthPx?: number;
}

/**
 * Call-recording mock Canvas2D context compatible with `Canvas2DContext` in Node/Vitest.
 */
export function createMockCanvasContext(options: MockCanvasOptions = {}): MockCanvasContextResult {
  const calls: RecordedCall[] = [];
  let depth = 0;
  let backingBuffer: PixelBuffer | null = options.pixelBuffer
    ? {
        width: options.pixelBuffer.width,
        height: options.pixelBuffer.height,
        data: new Uint8ClampedArray(options.pixelBuffer.data),
      }
    : null;

  const charWidth = options.charWidthPx ?? 8;

  const record = (method: string, ...args: unknown[]): void => {
    calls.push({ method, args });
  };

  const makeGradient = (kind: string, args: unknown[]) => {
    const stops: Array<[number, string]> = [];
    record(kind, ...args);
    return {
      addColorStop(offset: number, color: string) {
        stops.push([offset, color]);
        record('addColorStop', offset, color);
      },
      stops,
    };
  };

  const mock: Record<string, unknown> = {
    fillStyle: '#000000',
    strokeStyle: '#000000',
    lineWidth: 1,
    globalAlpha: 1,
    globalCompositeOperation: 'source-over',
    font: '16px sans-serif',
    textAlign: 'left',
    textBaseline: 'alphabetic',
    filter: 'none',
    imageSmoothingEnabled: true,
    imageSmoothingQuality: 'high',

    save() {
      depth++;
      record('save');
    },
    restore() {
      depth--;
      record('restore');
    },
    translate(x: number, y: number) {
      record('translate', x, y);
    },
    rotate(angle: number) {
      record('rotate', angle);
    },
    scale(x: number, y: number) {
      record('scale', x, y);
    },
    beginPath() {
      record('beginPath');
    },
    closePath() {
      record('closePath');
    },
    moveTo(x: number, y: number) {
      record('moveTo', x, y);
    },
    lineTo(x: number, y: number) {
      record('lineTo', x, y);
    },
    quadraticCurveTo(cpx: number, cpy: number, x: number, y: number) {
      record('quadraticCurveTo', cpx, cpy, x, y);
    },
    arc(x: number, y: number, r: number, startAngle: number, endAngle: number, ccw?: boolean) {
      record('arc', x, y, r, startAngle, endAngle, ccw);
    },
    rect(x: number, y: number, w: number, h: number) {
      record('rect', x, y, w, h);
    },
    clip() {
      record('clip');
    },
    fill() {
      record('fill', mock.fillStyle);
    },
    stroke() {
      record('stroke', mock.strokeStyle);
    },
    fillRect(x: number, y: number, w: number, h: number) {
      record('fillRect', x, y, w, h, mock.fillStyle, mock.globalAlpha);
    },
    strokeRect(x: number, y: number, w: number, h: number) {
      record('strokeRect', x, y, w, h, mock.strokeStyle);
    },
    clearRect(x: number, y: number, w: number, h: number) {
      record('clearRect', x, y, w, h);
    },
    fillText(text: string, x: number, y: number) {
      record('fillText', text, x, y, mock.fillStyle);
    },
    drawImage(...args: unknown[]) {
      record('drawImage', ...args);
    },
    measureText(text: string) {
      record('measureText', text);
      return { width: text.length * charWidth };
    },
    createLinearGradient(...args: unknown[]) {
      return makeGradient('createLinearGradient', args);
    },
    createRadialGradient(...args: unknown[]) {
      return makeGradient('createRadialGradient', args);
    },
  };

  if (!options.omitImageDataMethods) {
    mock.getImageData = (sx: number, sy: number, sw: number, sh: number) => {
      record('getImageData', sx, sy, sw, sh);
      if (options.throwOnGetImageData) {
        throw new Error('SecurityError: tainted canvas');
      }
      const w = Math.max(0, Math.round(sw));
      const h = Math.max(0, Math.round(sh));
      if (backingBuffer && w > 0 && h > 0) {
        if (sx === 0 && sy === 0 && w === backingBuffer.width && h === backingBuffer.height) {
          return {
            width: backingBuffer.width,
            height: backingBuffer.height,
            data: new Uint8ClampedArray(backingBuffer.data),
          };
        }
        const slice = new Uint8ClampedArray(w * h * 4);
        for (let row = 0; row < h; row++) {
          const srcY = sy + row;
          if (srcY < 0 || srcY >= backingBuffer.height) continue;
          for (let col = 0; col < w; col++) {
            const srcX = sx + col;
            if (srcX < 0 || srcX >= backingBuffer.width) continue;
            const srcIdx = (srcY * backingBuffer.width + srcX) * 4;
            const dstIdx = (row * w + col) * 4;
            slice[dstIdx] = backingBuffer.data[srcIdx];
            slice[dstIdx + 1] = backingBuffer.data[srcIdx + 1];
            slice[dstIdx + 2] = backingBuffer.data[srcIdx + 2];
            slice[dstIdx + 3] = backingBuffer.data[srcIdx + 3];
          }
        }
        return { width: w, height: h, data: slice };
      }
      return {
        width: w,
        height: h,
        data: new Uint8ClampedArray(w * h * 4),
      };
    };

    mock.putImageData = (imgData: ImageData, dx: number, dy: number) => {
      record('putImageData', imgData.width, imgData.height, dx, dy);
      if (backingBuffer) {
        for (let row = 0; row < imgData.height; row++) {
          const dstY = dy + row;
          if (dstY < 0 || dstY >= backingBuffer.height) continue;
          for (let col = 0; col < imgData.width; col++) {
            const dstX = dx + col;
            if (dstX < 0 || dstX >= backingBuffer.width) continue;
            const srcIdx = (row * imgData.width + col) * 4;
            const dstIdx = (dstY * backingBuffer.width + dstX) * 4;
            backingBuffer.data[dstIdx] = imgData.data[srcIdx];
            backingBuffer.data[dstIdx + 1] = imgData.data[srcIdx + 1];
            backingBuffer.data[dstIdx + 2] = imgData.data[srcIdx + 2];
            backingBuffer.data[dstIdx + 3] = imgData.data[srcIdx + 3];
          }
        }
      }
    };
  }

  return {
    ctx: mock as unknown as Canvas2DContext,
    calls,
    saveDepth: () => depth,
    getBuffer: () => backingBuffer,
  };
}
