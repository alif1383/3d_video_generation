import type { WavMetadata } from '../core/types.js';

/**
 * Extended WAV metadata strictly conforming to `WavMetadata` while also providing
 * convenient aliases (`channels`, `dataBytes`) for callers.
 */
export interface ParsedWavMetadata extends WavMetadata {
  /** Alias for `numChannels`. */
  channels: number;
  /** Alias for `dataSizeBytes`. */
  dataBytes: number;
}

/** Error thrown when a buffer is not a valid, intact RIFF/WAVE audio file. */
export class WavParseError extends Error {
  constructor(message: string) {
    super(message);
    this.name = 'WavParseError';
  }
}

const WAV_FORMAT_PCM = 1;
const WAV_FORMAT_IEEE_FLOAT = 3;
const WAV_FORMAT_EXTENSIBLE = 0xfffe;

function readFourCC(bytes: Uint8Array, offset: number): string {
  return String.fromCharCode(
    bytes[offset],
    bytes[offset + 1],
    bytes[offset + 2],
    bytes[offset + 3],
  );
}

function writeFourCC(bytes: Uint8Array, offset: number, fourCC: string): void {
  for (let i = 0; i < 4; i++) {
    bytes[offset + i] = fourCC.charCodeAt(i) & 0xff;
  }
}

/**
 * Quick header check to detect whether a byte buffer begins with a RIFF/WAVE signature.
 */
export function isRiffWav(buf: Uint8Array): boolean {
  if (buf.byteLength < 12) {
    return false;
  }
  return readFourCC(buf, 0) === 'RIFF' && readFourCC(buf, 8) === 'WAVE';
}

/**
 * Parse a RIFF/WAVE binary buffer and return exact audio format and duration metadata.
 *
 * Handles arbitrary chunk ordering (`fmt `, `LIST`, `JUNK`, `INFO`, `fact`, `bext`, `data`, etc.)
 * as well as odd-sized chunk word-alignment padding, and rejects corrupt, non-RIFF, or truncated
 * buffers with a descriptive `WavParseError`.
 */
export function parseWavMetadata(buf: Uint8Array): ParsedWavMetadata {
  if (!(buf instanceof Uint8Array)) {
    throw new WavParseError('Expected Uint8Array input for WAV parsing.');
  }
  if (buf.byteLength < 12) {
    throw new WavParseError(
      `WAV buffer too small (${buf.byteLength} bytes); minimum RIFF header is 12 bytes.`,
    );
  }

  const riffTag = readFourCC(buf, 0);
  const waveTag = readFourCC(buf, 8);
  if (riffTag !== 'RIFF' || waveTag !== 'WAVE') {
    throw new WavParseError(
      `Invalid RIFF/WAVE header: expected "RIFF"..."WAVE", found "${riffTag}"..."${waveTag}".`,
    );
  }

  const view = new DataView(buf.buffer, buf.byteOffset, buf.byteLength);
  const declaredRiffSize = view.getUint32(4, true);

  if (declaredRiffSize < 4) {
    throw new WavParseError(
      `Corrupt RIFF chunk size (${declaredRiffSize}); must be at least 4 bytes for "WAVE" tag.`,
    );
  }

  // Some streaming WAV producers write 0xFFFFFFFF for unknown total length; otherwise verify intactness.
  if (declaredRiffSize !== 0xffffffff) {
    const declaredTotalBytes = 8 + declaredRiffSize;
    if (declaredTotalBytes > buf.byteLength) {
      throw new WavParseError(
        `Truncated WAV file: RIFF header declares ${declaredTotalBytes} bytes, but buffer has ${buf.byteLength} bytes.`,
      );
    }
  }

  const scanLimit =
    declaredRiffSize !== 0xffffffff
      ? Math.min(buf.byteLength, 8 + declaredRiffSize)
      : buf.byteLength;

  let hasFmt = false;
  let audioFormat = 0;
  let numChannels = 0;
  let sampleRate = 0;
  let byteRate = 0;
  let blockAlign = 0;
  let bitsPerSample = 0;

  let hasData = false;
  let dataOffset = 0;
  let dataSizeBytes = 0;

  let offset = 12;
  while (offset < scanLimit) {
    if (offset + 8 > scanLimit) {
      throw new WavParseError(
        `Truncated chunk header at byte offset ${offset} (${scanLimit - offset} bytes remaining).`,
      );
    }

    const chunkId = readFourCC(buf, offset);
    const chunkSize = view.getUint32(offset + 4, true);
    const chunkDataStart = offset + 8;
    const chunkDataEnd = chunkDataStart + chunkSize;

    if (chunkDataEnd > buf.byteLength) {
      throw new WavParseError(
        `Truncated "${chunkId}" chunk at offset ${offset}: declares ${chunkSize} bytes, only ${buf.byteLength - chunkDataStart} bytes available.`,
      );
    }
    if (chunkDataEnd > scanLimit) {
      throw new WavParseError(
        `Chunk "${chunkId}" at offset ${offset} extends past RIFF boundary (${chunkDataEnd} > ${scanLimit}).`,
      );
    }

    if (chunkId === 'fmt ') {
      if (chunkSize < 16) {
        throw new WavParseError(
          `Corrupt "fmt " chunk: size ${chunkSize} is smaller than minimum 16 bytes.`,
        );
      }

      const rawFormat = view.getUint16(chunkDataStart + 0, true);
      numChannels = view.getUint16(chunkDataStart + 2, true);
      sampleRate = view.getUint32(chunkDataStart + 4, true);
      byteRate = view.getUint32(chunkDataStart + 8, true);
      blockAlign = view.getUint16(chunkDataStart + 12, true);
      bitsPerSample = view.getUint16(chunkDataStart + 14, true);

      if (rawFormat === WAV_FORMAT_EXTENSIBLE) {
        if (chunkSize < 40) {
          throw new WavParseError(
            `Corrupt WAVE_FORMAT_EXTENSIBLE "fmt " chunk: expected at least 40 bytes, found ${chunkSize}.`,
          );
        }
        const subFormatCode = view.getUint16(chunkDataStart + 24, true);
        audioFormat = subFormatCode;
      } else {
        audioFormat = rawFormat;
      }

      if (audioFormat !== WAV_FORMAT_PCM && audioFormat !== WAV_FORMAT_IEEE_FLOAT) {
        throw new WavParseError(
          `Unsupported WAV audio format code ${audioFormat}; only PCM (1) and IEEE float (3) are supported.`,
        );
      }
      if (numChannels < 1) {
        throw new WavParseError(`Invalid channel count in "fmt " chunk: ${numChannels}.`);
      }
      if (sampleRate < 1) {
        throw new WavParseError(`Invalid sample rate in "fmt " chunk: ${sampleRate}.`);
      }
      if (bitsPerSample < 8 || bitsPerSample % 8 !== 0) {
        throw new WavParseError(
          `Invalid bitsPerSample in "fmt " chunk: ${bitsPerSample} (must be a positive multiple of 8).`,
        );
      }
      if (audioFormat === WAV_FORMAT_IEEE_FLOAT && bitsPerSample !== 32 && bitsPerSample !== 64) {
        throw new WavParseError(
          `Invalid bitsPerSample (${bitsPerSample}) for IEEE float WAV (expected 32 or 64).`,
        );
      }

      const expectedBlockAlign = numChannels * (bitsPerSample / 8);
      if (blockAlign !== expectedBlockAlign) {
        throw new WavParseError(
          `Corrupt "fmt " chunk: blockAlign is ${blockAlign}, expected ${expectedBlockAlign} (${numChannels} ch * ${bitsPerSample / 8} bytes).`,
        );
      }
      const expectedByteRate = sampleRate * expectedBlockAlign;
      if (byteRate !== expectedByteRate) {
        throw new WavParseError(
          `Corrupt "fmt " chunk: byteRate is ${byteRate}, expected ${expectedByteRate}.`,
        );
      }

      hasFmt = true;
    } else if (chunkId === 'data') {
      if (!hasData) {
        dataOffset = chunkDataStart;
        dataSizeBytes = chunkSize;
        hasData = true;
      }
    }

    // RIFF chunks are word-aligned (2-byte boundary): odd-sized chunks are followed by 1 pad byte.
    const padByte = chunkSize % 2;
    offset = chunkDataEnd + padByte;
    if (padByte === 1 && chunkDataEnd === scanLimit) {
      break;
    }
  }

  if (!hasFmt) {
    throw new WavParseError('Missing required "fmt " chunk in WAV file.');
  }
  if (!hasData) {
    throw new WavParseError('Missing required "data" chunk in WAV file.');
  }
  if (dataSizeBytes % blockAlign !== 0) {
    throw new WavParseError(
      `Corrupt "data" chunk: size ${dataSizeBytes} bytes is not a whole multiple of blockAlign (${blockAlign} bytes).`,
    );
  }

  const sampleFrames = dataSizeBytes / blockAlign;
  const durationSec = sampleFrames / sampleRate;
  const durationMs = durationSec * 1000;

  return {
    fileSizeBytes: buf.byteLength,
    audioFormat,
    numChannels,
    channels: numChannels,
    sampleRate,
    byteRate,
    blockAlign,
    bitsPerSample,
    dataOffset,
    dataSizeBytes,
    dataBytes: dataSizeBytes,
    sampleFrames,
    durationMs,
    durationSec,
  };
}

/**
 * Wrap raw interleaved PCM bytes into a standard 44-byte RIFF/WAVE container.
 */
export function wrapPcmAsWav(
  pcmBytes: Uint8Array,
  sampleRate = 24000,
  channels = 1,
  bitsPerSample = 16,
): Uint8Array {
  if (!Number.isInteger(sampleRate) || sampleRate <= 0) {
    throw new RangeError(`sampleRate must be a positive integer, received ${String(sampleRate)}`);
  }
  if (!Number.isInteger(channels) || channels <= 0) {
    throw new RangeError(`channels must be a positive integer, received ${String(channels)}`);
  }
  if (
    bitsPerSample !== 8 &&
    bitsPerSample !== 16 &&
    bitsPerSample !== 24 &&
    bitsPerSample !== 32
  ) {
    throw new RangeError(
      `bitsPerSample must be 8, 16, 24, or 32, received ${String(bitsPerSample)}`,
    );
  }

  const blockAlign = channels * (bitsPerSample / 8);
  if (pcmBytes.byteLength % blockAlign !== 0) {
    throw new RangeError(
      `pcmBytes length (${pcmBytes.byteLength}) must be a multiple of blockAlign (${blockAlign}).`,
    );
  }

  const byteRate = sampleRate * blockAlign;
  const dataSize = pcmBytes.byteLength;
  const totalSize = 44 + dataSize;
  const out = new Uint8Array(totalSize);
  const view = new DataView(out.buffer);

  writeFourCC(out, 0, 'RIFF');
  view.setUint32(4, 36 + dataSize, true);
  writeFourCC(out, 8, 'WAVE');

  writeFourCC(out, 12, 'fmt ');
  view.setUint32(16, 16, true); // PCM fmt chunk size
  view.setUint16(20, WAV_FORMAT_PCM, true);
  view.setUint16(22, channels, true);
  view.setUint32(24, sampleRate, true);
  view.setUint32(28, byteRate, true);
  view.setUint16(32, blockAlign, true);
  view.setUint16(34, bitsPerSample, true);

  writeFourCC(out, 36, 'data');
  view.setUint32(40, dataSize, true);
  out.set(pcmBytes, 44);

  return out;
}

/**
 * Build a minimal valid RIFF/WAVE silent PCM buffer of exact duration for tests & placeholders.
 *
 * @param durationSec Duration in seconds (>= 0).
 * @param sampleRate Sample rate in Hz (default: 24000, matching Gemini 3.8 TTS native output).
 * @param channels Number of audio channels (default: 1).
 * @param bitsPerSample Bits per sample: 8, 16, 24, or 32 (default: 16).
 */
export function buildSilentWav(
  durationSec: number,
  sampleRate = 24000,
  channels = 1,
  bitsPerSample = 16,
): Uint8Array {
  if (!Number.isFinite(durationSec) || durationSec < 0) {
    throw new RangeError(
      `durationSec must be a non-negative finite number, received ${String(durationSec)}`,
    );
  }
  if (!Number.isInteger(sampleRate) || sampleRate <= 0) {
    throw new RangeError(`sampleRate must be a positive integer, received ${String(sampleRate)}`);
  }
  if (!Number.isInteger(channels) || channels <= 0) {
    throw new RangeError(`channels must be a positive integer, received ${String(channels)}`);
  }
  if (
    bitsPerSample !== 8 &&
    bitsPerSample !== 16 &&
    bitsPerSample !== 24 &&
    bitsPerSample !== 32
  ) {
    throw new RangeError(
      `bitsPerSample must be 8, 16, 24, or 32, received ${String(bitsPerSample)}`,
    );
  }

  const sampleFrames = Math.round(durationSec * sampleRate);
  const blockAlign = channels * (bitsPerSample / 8);
  const pcm = new Uint8Array(sampleFrames * blockAlign);
  if (bitsPerSample === 8) {
    // 8-bit PCM is unsigned; 128 represents zero amplitude.
    pcm.fill(0x80);
  }

  return wrapPcmAsWav(pcm, sampleRate, channels, bitsPerSample);
}
