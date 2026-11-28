/**
 * Pure-JS zero-dependency `sharp`-compatible PNG shim (`node:zlib` + `Buffer`)
 * for running Frame-Gen Studio standalone under `agy-node` without native `node_modules/sharp`.
 *
 * Supports:
 * - Lossless PNG decode (8-bit RGB, RGBA, Grayscale, Grayscale+Alpha, Indexed Palette)
 * - `.metadata()`, `.rotate()`, `.resize(w, h, opts)`, `.ensureAlpha()`, `.removeAlpha()`
 * - `.raw().toBuffer({ resolveWithObject })`
 * - `.png({ compressionLevel }).toBuffer()` strictly emitting 24-bit RGB (`colorType = 2`) when
 *   3-channel or `.removeAlpha()` is active, keeping 100% RIFE/Real-ESRGAN Vulkan compatibility!
 */

import fs from 'node:fs';
import zlib from 'node:zlib';

const PNG_SIG = Buffer.from([137, 80, 78, 71, 13, 10, 26, 10]);

const CRC_TABLE = (() => {
  const table = new Uint32Array(256);
  for (let n = 0; n < 256; n++) {
    let c = n;
    for (let k = 0; k < 8; k++) {
      c = c & 1 ? 0xedb88320 ^ (c >>> 1) : c >>> 1;
    }
    table[n] = c >>> 0;
  }
  return table;
})();

function crc32(buf) {
  let c = 0xffffffff;
  for (let i = 0; i < buf.length; i++) {
    c = CRC_TABLE[(c ^ buf[i]) & 0xff] ^ (c >>> 8);
  }
  return (c ^ 0xffffffff) >>> 0;
}

function makeChunk(type, data) {
  const typeBuf = Buffer.from(type, 'ascii');
  const lenBuf = Buffer.alloc(4);
  lenBuf.writeUInt32BE(data.length, 0);
  const crcInput = Buffer.concat([typeBuf, data]);
  const crcBuf = Buffer.alloc(4);
  crcBuf.writeUInt32BE(crc32(crcInput), 0);
  return Buffer.concat([lenBuf, typeBuf, data, crcBuf]);
}

function paethPredictor(a, b, c) {
  const p = a + b - c;
  const pa = Math.abs(p - a);
  const pb = Math.abs(p - b);
  const pc = Math.abs(p - c);
  if (pa <= pb && pa <= pc) return a;
  if (pb <= pc) return b;
  return c;
}

function decodePng(buf) {
  if (buf.length < 24 || !buf.subarray(0, 8).equals(PNG_SIG)) {
    throw new Error(
      'sharp-shim supports lossless PNG files in zero-install mode. Convert JPG/WebP inputs to PNG or run `pnpm install` for native sharp.',
    );
  }
  let offset = 8;
  let width = 0;
  let height = 0;
  let bitDepth = 8;
  let colorType = 2;
  let palette = null;
  let trns = null;
  const idatChunks = [];

  while (offset + 8 <= buf.length) {
    const len = buf.readUInt32BE(offset);
    const type = buf.subarray(offset + 4, offset + 8).toString('ascii');
    const data = buf.subarray(offset + 8, offset + 8 + len);
    offset += 12 + len;

    if (type === 'IHDR') {
      width = data.readUInt32BE(0);
      height = data.readUInt32BE(4);
      bitDepth = data[8];
      colorType = data[9];
      const interlace = data[12];
      if (bitDepth !== 8 || interlace !== 0) {
        throw new Error(`sharp-shim: unsupported PNG bitDepth=${bitDepth} interlace=${interlace}`);
      }
    } else if (type === 'PLTE') {
      palette = data;
    } else if (type === 'tRNS') {
      trns = data;
    } else if (type === 'IDAT') {
      idatChunks.push(data);
    } else if (type === 'IEND') {
      break;
    }
  }

  const bppMap = { 0: 1, 2: 3, 3: 1, 4: 2, 6: 4 };
  const bpp = bppMap[colorType];
  if (!bpp) {
    throw new Error(`sharp-shim: unsupported PNG colorType=${colorType}`);
  }

  const raw = zlib.inflateSync(Buffer.concat(idatChunks));
  const stride = width * bpp;
  const unfilt = Buffer.alloc(height * stride);

  for (let y = 0; y < height; y++) {
    const filter = raw[y * (stride + 1)];
    const rowStart = y * (stride + 1) + 1;
    const outStart = y * stride;
    for (let x = 0; x < stride; x++) {
      const val = raw[rowStart + x];
      const a = x >= bpp ? unfilt[outStart + x - bpp] : 0;
      const b = y > 0 ? unfilt[outStart - stride + x] : 0;
      const c = x >= bpp && y > 0 ? unfilt[outStart - stride + x - bpp] : 0;
      let recon = val;
      if (filter === 1) recon = (val + a) & 0xff;
      else if (filter === 2) recon = (val + b) & 0xff;
      else if (filter === 3) recon = (val + ((a + b) >> 1)) & 0xff;
      else if (filter === 4) recon = (val + paethPredictor(a, b, c)) & 0xff;
      unfilt[outStart + x] = recon;
    }
  }

  // Convert to RGBA buffer internally for uniform transforms
  const rgba = Buffer.alloc(width * height * 4);
  for (let i = 0; i < width * height; i++) {
    const oi = i * 4;
    if (colorType === 6) {
      rgba[oi] = unfilt[oi];
      rgba[oi + 1] = unfilt[oi + 1];
      rgba[oi + 2] = unfilt[oi + 2];
      rgba[oi + 3] = unfilt[oi + 3];
    } else if (colorType === 2) {
      const si = i * 3;
      rgba[oi] = unfilt[si];
      rgba[oi + 1] = unfilt[si + 1];
      rgba[oi + 2] = unfilt[si + 2];
      rgba[oi + 3] = 255;
    } else if (colorType === 0) {
      const v = unfilt[i];
      rgba[oi] = v;
      rgba[oi + 1] = v;
      rgba[oi + 2] = v;
      rgba[oi + 3] = 255;
    } else if (colorType === 4) {
      const si = i * 2;
      const v = unfilt[si];
      rgba[oi] = v;
      rgba[oi + 1] = v;
      rgba[oi + 2] = v;
      rgba[oi + 3] = unfilt[si + 1];
    } else if (colorType === 3 && palette) {
      const idx = unfilt[i];
      rgba[oi] = palette[idx * 3] ?? 0;
      rgba[oi + 1] = palette[idx * 3 + 1] ?? 0;
      rgba[oi + 2] = palette[idx * 3 + 2] ?? 0;
      rgba[oi + 3] = trns && idx < trns.length ? trns[idx] : 255;
    }
  }

  return {
    width,
    height,
    channels: colorType === 6 || colorType === 4 ? 4 : 3,
    hasAlpha: colorType === 6 || colorType === 4,
    rgba,
  };
}

function encodePng(width, height, data, channels, compressionLevel = 6) {
  const colorType = channels === 4 ? 6 : 2;
  const ihdr = Buffer.alloc(13);
  ihdr.writeUInt32BE(width, 0);
  ihdr.writeUInt32BE(height, 4);
  ihdr[8] = 8; // bit depth
  ihdr[9] = colorType;
  ihdr[10] = 0;
  ihdr[11] = 0;
  ihdr[12] = 0;

  const stride = width * channels;
  const raw = Buffer.alloc(height * (stride + 1));
  for (let y = 0; y < height; y++) {
    raw[y * (stride + 1)] = 0; // filter None (fast & deterministic)
    data.copy(raw, y * (stride + 1) + 1, y * stride, (y + 1) * stride);
  }
  const compressed = zlib.deflateSync(raw, { level: Math.max(0, Math.min(9, compressionLevel)) });
  return Buffer.concat([
    PNG_SIG,
    makeChunk('IHDR', ihdr),
    makeChunk('IDAT', compressed),
    makeChunk('IEND', Buffer.alloc(0)),
  ]);
}

function resizeRgbaBilinear(src, sw, sh, dw, dh) {
  if (sw === dw && sh === dh) return Buffer.from(src);
  const dst = Buffer.alloc(dw * dh * 4);
  const xRatio = sw / dw;
  const yRatio = sh / dh;
  for (let y = 0; y < dh; y++) {
    const sy = Math.min(sh - 1, Math.max(0, (y + 0.5) * yRatio - 0.5));
    const y0 = Math.floor(sy);
    const y1 = Math.min(sh - 1, y0 + 1);
    const fy = sy - y0;
    for (let x = 0; x < dw; x++) {
      const sx = Math.min(sw - 1, Math.max(0, (x + 0.5) * xRatio - 0.5));
      const x0 = Math.floor(sx);
      const x1 = Math.min(sw - 1, x0 + 1);
      const fx = sx - x0;
      const i00 = (y0 * sw + x0) * 4;
      const i10 = (y0 * sw + x1) * 4;
      const i01 = (y1 * sw + x0) * 4;
      const i11 = (y1 * sw + x1) * 4;
      const di = (y * dw + x) * 4;
      for (let c = 0; c < 4; c++) {
        const top = src[i00 + c] * (1 - fx) + src[i10 + c] * fx;
        const bot = src[i01 + c] * (1 - fx) + src[i11 + c] * fx;
        dst[di + c] = Math.round(top * (1 - fy) + bot * fy);
      }
    }
  }
  return dst;
}

class SharpPipeline {
  constructor(input, options = {}) {
    this._input = input;
    this._inputOptions = options;
    this._targetChannels = null;
    this._resize = null;
    this._format = 'png';
    this._pngOpts = { compressionLevel: 6 };
  }

  _loadSource() {
    if (this._inputOptions && this._inputOptions.raw) {
      const { width, height, channels } = this._inputOptions.raw;
      const buf = Buffer.isBuffer(this._input)
        ? this._input
        : Buffer.from(this._input.buffer, this._input.byteOffset, this._input.byteLength);
      const rgba = Buffer.alloc(width * height * 4);
      if (channels === 4) {
        buf.copy(rgba, 0, 0, width * height * 4);
      } else if (channels === 3) {
        for (let i = 0; i < width * height; i++) {
          rgba[i * 4] = buf[i * 3];
          rgba[i * 4 + 1] = buf[i * 3 + 1];
          rgba[i * 4 + 2] = buf[i * 3 + 2];
          rgba[i * 4 + 3] = 255;
        }
      } else {
        throw new Error(`sharp-shim: unsupported raw channels=${channels}`);
      }
      return { width, height, channels, hasAlpha: channels === 4, rgba };
    }

    const bytes =
      typeof this._input === 'string'
        ? fs.readFileSync(this._input)
        : Buffer.isBuffer(this._input)
          ? this._input
          : Buffer.from(this._input);
    return decodePng(bytes);
  }

  rotate() {
    return this;
  }

  resize(widthOrOpts, height) {
    if (typeof widthOrOpts === 'object' && widthOrOpts !== null) {
      this._resize = { width: widthOrOpts.width, height: widthOrOpts.height };
    } else {
      this._resize = { width: widthOrOpts, height };
    }
    return this;
  }

  ensureAlpha() {
    this._targetChannels = 4;
    return this;
  }

  removeAlpha() {
    this._targetChannels = 3;
    return this;
  }

  raw() {
    this._format = 'raw';
    return this;
  }

  png(opts = {}) {
    this._format = 'png';
    this._pngOpts = { ...this._pngOpts, ...opts };
    return this;
  }

  async metadata() {
    const src = this._loadSource();
    return {
      format: 'png',
      width: src.width,
      height: src.height,
      channels: src.channels,
      hasAlpha: src.hasAlpha,
      space: 'srgb',
    };
  }

  async toBuffer(opts) {
    const src = this._loadSource();
    let width = src.width;
    let height = src.height;
    let rgba = src.rgba;

    if (this._resize && (this._resize.width || this._resize.height)) {
      const targetW = this._resize.width ?? Math.round((width * this._resize.height) / height);
      const targetH = this._resize.height ?? Math.round((height * this._resize.width) / width);
      rgba = resizeRgbaBilinear(rgba, width, height, targetW, targetH);
      width = targetW;
      height = targetH;
    }

    const channels = this._targetChannels ?? src.channels;
    let packed;
    if (channels === 4) {
      packed = rgba;
    } else {
      packed = Buffer.alloc(width * height * 3);
      for (let i = 0; i < width * height; i++) {
        packed[i * 3] = rgba[i * 4];
        packed[i * 3 + 1] = rgba[i * 4 + 1];
        packed[i * 3 + 2] = rgba[i * 4 + 2];
      }
    }

    const data =
      this._format === 'raw'
        ? packed
        : encodePng(width, height, packed, channels, this._pngOpts.compressionLevel ?? 6);

    if (opts && opts.resolveWithObject) {
      return {
        data,
        info: {
          format: this._format,
          width,
          height,
          channels,
          size: data.length,
        },
      };
    }
    return data;
  }

  async toFile(destPath) {
    const { data, info } = await this.toBuffer({ resolveWithObject: true });
    fs.writeFileSync(destPath, data);
    return info;
  }
}

export default function sharp(input, options) {
  return new SharpPipeline(input, options);
}
