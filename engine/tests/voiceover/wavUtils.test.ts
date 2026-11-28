import { describe, expect, it } from 'vitest';
import {
  buildSilentWav,
  isRiffWav,
  parseWavMetadata,
  WavParseError,
  wrapPcmAsWav,
} from '../../src/voiceover/wavUtils.js';

function writeAscii(target: Uint8Array, offset: number, text: string): void {
  for (let i = 0; i < text.length; i++) {
    target[offset + i] = text.charCodeAt(i) & 0xff;
  }
}

interface CustomChunkSpec {
  id: string;
  payload: Uint8Array;
}

/**
 * Assemble an arbitrary RIFF/WAVE file from ordered chunks (automatically adding RIFF
 * word-alignment padding after odd-sized chunks).
 */
function buildCustomWav(
  chunks: CustomChunkSpec[],
  riffSizeOverride?: number,
): Uint8Array {
  let bodyBytes = 4; // "WAVE"
  for (const ch of chunks) {
    bodyBytes += 8 + ch.payload.byteLength + (ch.payload.byteLength % 2);
  }
  const out = new Uint8Array(8 + bodyBytes);
  const view = new DataView(out.buffer);
  writeAscii(out, 0, 'RIFF');
  view.setUint32(4, riffSizeOverride ?? bodyBytes, true);
  writeAscii(out, 8, 'WAVE');

  let offset = 12;
  for (const ch of chunks) {
    writeAscii(out, offset, ch.id);
    view.setUint32(offset + 4, ch.payload.byteLength, true);
    out.set(ch.payload, offset + 8);
    offset += 8 + ch.payload.byteLength + (ch.payload.byteLength % 2);
  }
  return out;
}

function makeFmtPayload(opts: {
  audioFormat?: number;
  channels: number;
  sampleRate: number;
  bitsPerSample: number;
  blockAlign?: number;
  byteRate?: number;
}): Uint8Array {
  const payload = new Uint8Array(16);
  const view = new DataView(payload.buffer);
  const blockAlign = opts.blockAlign ?? opts.channels * (opts.bitsPerSample / 8);
  const byteRate = opts.byteRate ?? opts.sampleRate * blockAlign;
  view.setUint16(0, opts.audioFormat ?? 1, true);
  view.setUint16(2, opts.channels, true);
  view.setUint32(4, opts.sampleRate, true);
  view.setUint32(8, byteRate, true);
  view.setUint16(12, blockAlign, true);
  view.setUint16(14, opts.bitsPerSample, true);
  return payload;
}

describe('wavUtils — parseWavMetadata & buildSilentWav', () => {
  describe('exact duration parsing across sample rates, channels & bit depths', () => {
    it('parses 24 kHz mono 16-bit PCM with <1ms precision', () => {
      const durations = [0, 0.25, 1.0, 2.345, 4.75];
      for (const expectedSec of durations) {
        const wav = buildSilentWav(expectedSec, 24000, 1, 16);
        expect(isRiffWav(wav)).toBe(true);

        const meta = parseWavMetadata(wav);
        expect(meta.audioFormat).toBe(1);
        expect(meta.sampleRate).toBe(24000);
        expect(meta.numChannels).toBe(1);
        expect(meta.channels).toBe(1);
        expect(meta.bitsPerSample).toBe(16);
        expect(meta.blockAlign).toBe(2);
        expect(meta.byteRate).toBe(48000);
        expect(meta.dataOffset).toBe(44);
        expect(meta.dataSizeBytes).toBe(Math.round(expectedSec * 24000) * 2);
        expect(meta.dataBytes).toBe(meta.dataSizeBytes);
        expect(meta.fileSizeBytes).toBe(44 + meta.dataSizeBytes);
        expect(Math.abs(meta.durationSec - expectedSec)).toBeLessThan(0.001);
        expect(Math.abs(meta.durationMs - expectedSec * 1000)).toBeLessThan(1);
      }
    });

    it('parses 48 kHz stereo 16-bit PCM accurately', () => {
      const wav = buildSilentWav(3.125, 48000, 2, 16);
      const meta = parseWavMetadata(wav);

      expect(meta.sampleRate).toBe(48000);
      expect(meta.numChannels).toBe(2);
      expect(meta.channels).toBe(2);
      expect(meta.bitsPerSample).toBe(16);
      expect(meta.blockAlign).toBe(4);
      expect(meta.byteRate).toBe(192000);
      expect(meta.sampleFrames).toBe(150000);
      expect(meta.dataSizeBytes).toBe(600000);
      expect(meta.durationSec).toBeCloseTo(3.125, 6);
      expect(meta.durationMs).toBeCloseTo(3125, 3);
    });

    it('parses 48 kHz mono and 24 kHz stereo WAVs accurately', () => {
      const mono48 = parseWavMetadata(buildSilentWav(1.5, 48000, 1, 16));
      expect(mono48.sampleRate).toBe(48000);
      expect(mono48.channels).toBe(1);
      expect(mono48.durationSec).toBeCloseTo(1.5, 6);

      const stereo24 = parseWavMetadata(buildSilentWav(2.4, 24000, 2, 16));
      expect(stereo24.sampleRate).toBe(24000);
      expect(stereo24.channels).toBe(2);
      expect(stereo24.dataBytes).toBe(2.4 * 24000 * 4);
      expect(stereo24.durationSec).toBeCloseTo(2.4, 6);
    });

    it('supports 8-bit unsigned silence, 24-bit PCM, and 32-bit IEEE float WAVs', () => {
      const wav8 = buildSilentWav(0.5, 24000, 1, 8);
      const meta8 = parseWavMetadata(wav8);
      expect(meta8.bitsPerSample).toBe(8);
      expect(meta8.durationSec).toBeCloseTo(0.5, 6);
      // 8-bit PCM silence must be 0x80 (128).
      expect(wav8[meta8.dataOffset]).toBe(0x80);

      const wav24 = buildSilentWav(0.25, 48000, 2, 24);
      const meta24 = parseWavMetadata(wav24);
      expect(meta24.bitsPerSample).toBe(24);
      expect(meta24.blockAlign).toBe(6);
      expect(meta24.durationSec).toBeCloseTo(0.25, 6);

      // 32-bit IEEE float (format = 3)
      const floatFmt = makeFmtPayload({
        audioFormat: 3,
        channels: 2,
        sampleRate: 48000,
        bitsPerSample: 32,
      });
      const floatSamples = new Uint8Array(48000 * 2 * 4); // 1.0s
      const floatWav = buildCustomWav([
        { id: 'fmt ', payload: floatFmt },
        { id: 'data', payload: floatSamples },
      ]);
      const metaFloat = parseWavMetadata(floatWav);
      expect(metaFloat.audioFormat).toBe(3);
      expect(metaFloat.bitsPerSample).toBe(32);
      expect(metaFloat.durationSec).toBeCloseTo(1.0, 6);
    });

    it('supports WAVE_FORMAT_EXTENSIBLE (0xFFFE) with PCM subformat', () => {
      const extFmt = new Uint8Array(40);
      const v = new DataView(extFmt.buffer);
      v.setUint16(0, 0xfffe, true); // WAVE_FORMAT_EXTENSIBLE
      v.setUint16(2, 2, true); // stereo
      v.setUint32(4, 48000, true);
      v.setUint32(8, 48000 * 4, true);
      v.setUint16(12, 4, true);
      v.setUint16(14, 16, true);
      v.setUint16(16, 22, true); // cbSize
      v.setUint16(18, 16, true); // validBitsPerSample
      v.setUint32(20, 3, true); // stereo speaker mask
      v.setUint16(24, 1, true); // KSDATAFORMAT_SUBTYPE_PCM

      const data = new Uint8Array(48000 * 4 * 0.5); // 0.5s
      const wav = buildCustomWav([
        { id: 'fmt ', payload: extFmt },
        { id: 'data', payload: data },
      ]);
      const meta = parseWavMetadata(wav);
      expect(meta.audioFormat).toBe(1);
      expect(meta.numChannels).toBe(2);
      expect(meta.sampleRate).toBe(48000);
      expect(meta.durationSec).toBeCloseTo(0.5, 6);
    });
  });

  describe('non-standard chunks, arbitrary chunk order, and byteOffset views', () => {
    it('skips JUNK, odd-sized LIST, and fact chunks appearing before data', () => {
      const junkPayload = new Uint8Array(28);
      // Odd length (13 bytes) tests RIFF 2-byte word alignment padding!
      const listPayload = new TextEncoder().encode('INFOINAM\x04\x00\x00\x00!');
      expect(listPayload.byteLength % 2).toBe(1);
      const factPayload = new Uint8Array(4);
      const fmtPayload = makeFmtPayload({ channels: 1, sampleRate: 24000, bitsPerSample: 16 });
      const dataPayload = new Uint8Array(24000 * 2 * 2); // 2.0s

      const wav = buildCustomWav([
        { id: 'JUNK', payload: junkPayload },
        { id: 'LIST', payload: listPayload },
        { id: 'fmt ', payload: fmtPayload },
        { id: 'fact', payload: factPayload },
        { id: 'data', payload: dataPayload },
      ]);

      const meta = parseWavMetadata(wav);
      expect(meta.sampleRate).toBe(24000);
      expect(meta.channels).toBe(1);
      expect(meta.dataBytes).toBe(96000);
      expect(meta.durationSec).toBeCloseTo(2.0, 6);
      expect(meta.dataOffset).toBeGreaterThan(44);
    });

    it('parses WAV cleanly when data chunk appears before fmt chunk', () => {
      const fmtPayload = makeFmtPayload({ channels: 2, sampleRate: 48000, bitsPerSample: 16 });
      const dataPayload = new Uint8Array(48000 * 4 * 0.75); // 0.75s
      const trailingList = new TextEncoder().encode('INFOICMT\x04\x00\x00\x00GTA6');

      const wav = buildCustomWav([
        { id: 'data', payload: dataPayload },
        { id: 'fmt ', payload: fmtPayload },
        { id: 'LIST', payload: trailingList },
      ]);

      const meta = parseWavMetadata(wav);
      expect(meta.sampleRate).toBe(48000);
      expect(meta.numChannels).toBe(2);
      expect(meta.durationSec).toBeCloseTo(0.75, 6);
      expect(meta.dataOffset).toBe(20); // 12-byte RIFF header + 8-byte data chunk header
    });

    it('handles a Uint8Array subarray view with non-zero byteOffset', () => {
      const innerWav = buildSilentWav(1.25, 24000, 1, 16);
      const padded = new Uint8Array(innerWav.byteLength + 37);
      padded.set(innerWav, 19);
      const slice = padded.subarray(19, 19 + innerWav.byteLength);

      const meta = parseWavMetadata(slice);
      expect(meta.sampleRate).toBe(24000);
      expect(meta.durationSec).toBeCloseTo(1.25, 6);
      expect(meta.fileSizeBytes).toBe(innerWav.byteLength);
    });

    it('accepts streaming RIFF size 0xFFFFFFFF when chunk headers are intact', () => {
      const fmtPayload = makeFmtPayload({ channels: 1, sampleRate: 24000, bitsPerSample: 16 });
      const dataPayload = new Uint8Array(24000 * 2); // 1.0s
      const wav = buildCustomWav(
        [
          { id: 'fmt ', payload: fmtPayload },
          { id: 'data', payload: dataPayload },
        ],
        0xffffffff,
      );

      const meta = parseWavMetadata(wav);
      expect(meta.durationSec).toBeCloseTo(1.0, 6);
    });
  });

  describe('corrupt, truncated, and non-RIFF rejection', () => {
    it('rejects empty and undersized buffers', () => {
      expect(isRiffWav(new Uint8Array(0))).toBe(false);
      expect(() => parseWavMetadata(new Uint8Array(0))).toThrow(WavParseError);
      expect(() => parseWavMetadata(new Uint8Array(11))).toThrow(WavParseError);
    });

    it('rejects non-RIFF and non-WAVE files', () => {
      const mp3Header = new TextEncoder().encode('ID3\x04\x00\x00\x00\x00\x00\x00fake-mp3-data');
      expect(isRiffWav(mp3Header)).toBe(false);
      expect(() => parseWavMetadata(mp3Header)).toThrow(WavParseError);

      const aviHeader = new Uint8Array(44);
      writeAscii(aviHeader, 0, 'RIFF');
      new DataView(aviHeader.buffer).setUint32(4, 36, true);
      writeAscii(aviHeader, 8, 'AVI ');
      expect(isRiffWav(aviHeader)).toBe(false);
      expect(() => parseWavMetadata(aviHeader)).toThrow(WavParseError);
    });

    it('rejects truncated WAV files where RIFF size or data chunk exceeds buffer', () => {
      const valid = buildSilentWav(1.0, 24000, 1, 16);
      // Cut off the last 100 bytes
      const truncated = valid.subarray(0, valid.byteLength - 100);
      expect(() => parseWavMetadata(truncated)).toThrow(WavParseError);

      // Streaming RIFF header (0xFFFFFFFF) but truncated data chunk payload
      const fmtPayload = makeFmtPayload({ channels: 1, sampleRate: 24000, bitsPerSample: 16 });
      const streamWav = buildCustomWav(
        [
          { id: 'fmt ', payload: fmtPayload },
          { id: 'data', payload: new Uint8Array(400) },
        ],
        0xffffffff,
      );
      expect(() => parseWavMetadata(streamWav.subarray(0, streamWav.byteLength - 20))).toThrow(
        WavParseError,
      );
    });

    it('rejects WAV missing fmt or data chunk', () => {
      const fmtOnly = buildCustomWav([
        { id: 'fmt ', payload: makeFmtPayload({ channels: 1, sampleRate: 24000, bitsPerSample: 16 }) },
      ]);
      expect(() => parseWavMetadata(fmtOnly)).toThrow(/Missing required "data"/);

      const dataOnly = buildCustomWav([{ id: 'data', payload: new Uint8Array(100) }]);
      expect(() => parseWavMetadata(dataOnly)).toThrow(/Missing required "fmt "/);
    });

    it('rejects corrupt fmt chunk (too small, unsupported format, bad blockAlign/byteRate)', () => {
      const shortFmt = buildCustomWav([
        { id: 'fmt ', payload: new Uint8Array(12) },
        { id: 'data', payload: new Uint8Array(16) },
      ]);
      expect(() => parseWavMetadata(shortFmt)).toThrow(WavParseError);

      const badFormat = buildCustomWav([
        {
          id: 'fmt ',
          payload: makeFmtPayload({
            audioFormat: 7, // mu-law
            channels: 1,
            sampleRate: 24000,
            bitsPerSample: 8,
          }),
        },
        { id: 'data', payload: new Uint8Array(16) },
      ]);
      expect(() => parseWavMetadata(badFormat)).toThrow(/Unsupported WAV audio format/);

      const badBlockAlign = buildCustomWav([
        {
          id: 'fmt ',
          payload: makeFmtPayload({
            channels: 2,
            sampleRate: 24000,
            bitsPerSample: 16,
            blockAlign: 2, // should be 4
          }),
        },
        { id: 'data', payload: new Uint8Array(16) },
      ]);
      expect(() => parseWavMetadata(badBlockAlign)).toThrow(/blockAlign/);

      const badByteRate = buildCustomWav([
        {
          id: 'fmt ',
          payload: makeFmtPayload({
            channels: 1,
            sampleRate: 24000,
            bitsPerSample: 16,
            byteRate: 99999,
          }),
        },
        { id: 'data', payload: new Uint8Array(16) },
      ]);
      expect(() => parseWavMetadata(badByteRate)).toThrow(/byteRate/);
    });

    it('rejects data chunk with partial sample frame not divisible by blockAlign', () => {
      const fmtPayload = makeFmtPayload({ channels: 2, sampleRate: 48000, bitsPerSample: 16 });
      const badData = new Uint8Array(10); // blockAlign = 4, 10 % 4 !== 0
      const wav = buildCustomWav([
        { id: 'fmt ', payload: fmtPayload },
        { id: 'data', payload: badData },
      ]);
      expect(() => parseWavMetadata(wav)).toThrow(/whole multiple of blockAlign/);
    });

    it('validates arguments to buildSilentWav and wrapPcmAsWav', () => {
      expect(() => buildSilentWav(-1, 24000)).toThrow(RangeError);
      expect(() => buildSilentWav(1, 0)).toThrow(RangeError);
      expect(() => buildSilentWav(1, 24000, 0)).toThrow(RangeError);
      expect(() => buildSilentWav(1, 24000, 1, 12)).toThrow(RangeError);
      expect(() => wrapPcmAsWav(new Uint8Array(3), 24000, 2, 16)).toThrow(RangeError);
    });
  });
});
