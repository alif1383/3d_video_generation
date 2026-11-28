import { mkdtemp, rm, writeFile } from 'node:fs/promises';
import os from 'node:os';
import path from 'node:path';
import { afterEach, describe, expect, it, vi } from 'vitest';
import type { StudioAudioMixer } from '../../src/audio/index.js';
import type { ProjectManifest } from '../../src/core/types.js';
import {
  clampExportFps,
  detectFfmpegTools,
  encodePngSequenceWithFfmpeg,
  EXPORT_RESOLUTION_SPECS,
  exportProjectToMp4,
  inspectMp4Container,
  probeMediaWithFfprobe,
  probeSupportedAudioCodec,
  probeSupportedVideoCodec,
  reportExportErrorToServer,
  resolveExportResolution,
  sanitizeExportFilename,
  uploadExportToServer,
  validateExportFps,
  type ExportProgressInfo,
} from '../../src/exporter/index.js';
import type { ExecRunner } from '../../src/framegen/toolManager.js';

/* -------------------------------------------------------------------------- */
/* Helpers to Build Synthetic ISO BMFF MP4 Buffers                            */
/* -------------------------------------------------------------------------- */

function makeAtom(type: string, payload: Uint8Array): Uint8Array {
  const size = 8 + payload.byteLength;
  const out = new Uint8Array(size);
  const view = new DataView(out.buffer);
  view.setUint32(0, size, false);
  for (let i = 0; i < 4; i++) {
    out[4 + i] = type.charCodeAt(i);
  }
  out.set(payload, 8);
  return out;
}

function makeFtypAtom(majorBrand = 'isom', minorVersion = 512, brands = ['isom', 'iso2', 'mp41']): Uint8Array {
  const payload = new Uint8Array(8 + brands.length * 4);
  for (let i = 0; i < 4; i++) {
    payload[i] = majorBrand.charCodeAt(i);
  }
  new DataView(payload.buffer).setUint32(4, minorVersion, false);
  brands.forEach((b, idx) => {
    for (let i = 0; i < 4; i++) {
      payload[8 + idx * 4 + i] = b.charCodeAt(i);
    }
  });
  return makeAtom('ftyp', payload);
}

function concatBytes(...chunks: Uint8Array[]): Uint8Array {
  const total = chunks.reduce((acc, c) => acc + c.byteLength, 0);
  const out = new Uint8Array(total);
  let offset = 0;
  for (const chunk of chunks) {
    out.set(chunk, offset);
    offset += chunk.byteLength;
  }
  return out;
}

function makeSampleManifest(): ProjectManifest {
  return {
    version: 1,
    id: 'unit-test-project',
    title: 'Unit Test Project',
    theme: 'gta-vice',
    width: 1280,
    height: 720,
    fps: 20,
    shots: [
      {
        id: 'card_1',
        type: 'title_card',
        durationSec: 0.25,
        title: 'TEST',
      },
    ],
    audioTracks: [
      {
        id: 'bgm_1',
        type: 'procedural',
        role: 'bgm',
        cue: 'miami-synthwave-bgm',
        startSec: 0,
        durationSec: 0.25,
        gain: 0.5,
      },
    ],
  };
}

/* -------------------------------------------------------------------------- */
/* Global Mock Cleanup                                                        */
/* -------------------------------------------------------------------------- */

const ORIGINAL_GLOBALS = {
  VideoEncoder: (globalThis as Record<string, unknown>).VideoEncoder,
  AudioEncoder: (globalThis as Record<string, unknown>).AudioEncoder,
  VideoFrame: (globalThis as Record<string, unknown>).VideoFrame,
  AudioData: (globalThis as Record<string, unknown>).AudioData,
  EncodedVideoChunk: (globalThis as Record<string, unknown>).EncodedVideoChunk,
  EncodedAudioChunk: (globalThis as Record<string, unknown>).EncodedAudioChunk,
  OffscreenCanvas: (globalThis as Record<string, unknown>).OffscreenCanvas,
  fetch: globalThis.fetch,
};

function restoreGlobals(): void {
  const g = globalThis as Record<string, unknown>;
  for (const [key, val] of Object.entries(ORIGINAL_GLOBALS)) {
    if (val === undefined) {
      delete g[key];
    } else {
      g[key] = val;
    }
  }
}

afterEach(() => {
  restoreGlobals();
  vi.restoreAllMocks();
});

/* -------------------------------------------------------------------------- */
/* Resolution, FPS & Filename Validation Tests                                */
/* -------------------------------------------------------------------------- */

describe('Export specs, FPS clamping, and resolution validation', () => {
  it('exposes frozen 720p and 1080p specs', () => {
    expect(EXPORT_RESOLUTION_SPECS['720p']).toMatchObject({
      width: 1280,
      height: 720,
    });
    expect(EXPORT_RESOLUTION_SPECS['720p'].videoBitsPerSecond).toBeGreaterThan(0);
    expect(EXPORT_RESOLUTION_SPECS['1080p']).toMatchObject({
      width: 1920,
      height: 1080,
    });
    expect(EXPORT_RESOLUTION_SPECS['1080p'].videoBitsPerSecond).toBeGreaterThan(
      EXPORT_RESOLUTION_SPECS['720p'].videoBitsPerSecond,
    );
  });

  it('validates export resolutions cleanly', () => {
    expect(resolveExportResolution(undefined)).toBe('1080p');
    expect(resolveExportResolution('720p')).toBe('720p');
    expect(resolveExportResolution('1080P')).toBe('1080p');
    expect(() => resolveExportResolution('4k')).toThrow(RangeError);
  });

  it('clamps and strictly validates export FPS values (20/24/30/60)', () => {
    expect(clampExportFps(20)).toBe(20);
    expect(clampExportFps(24)).toBe(24);
    expect(clampExportFps(30)).toBe(30);
    expect(clampExportFps(60)).toBe(60);
    expect(clampExportFps(5)).toBe(20);
    expect(clampExportFps(25)).toBe(24);
    expect(clampExportFps(50)).toBe(60);
    expect(clampExportFps(120)).toBe(60);
    expect(clampExportFps(Number.NaN, 24)).toBe(24);
    expect(clampExportFps(-10, 30)).toBe(30);

    expect(validateExportFps(20)).toBe(20);
    expect(validateExportFps(60)).toBe(60);
    expect(() => validateExportFps(25)).toThrow(RangeError);
    expect(() => validateExportFps(120)).toThrow(RangeError);
  });

  it('sanitizes export filenames safely', () => {
    expect(sanitizeExportFilename('vice-chase.mp4', '.mp4')).toBe('vice-chase.mp4');
    expect(sanitizeExportFilename('../evil/path/my clip!.webm', '.mp4')).toBe('my-clip.mp4');
    expect(sanitizeExportFilename('../../../test', '.webm')).toBe('test.webm');
  });
});

/* -------------------------------------------------------------------------- */
/* Codec Probing Tests                                                        */
/* -------------------------------------------------------------------------- */

describe('WebCodecs AVC video and AAC/Opus audio codec probing', () => {
  it('returns null when VideoEncoder or AudioEncoder globals are absent', async () => {
    delete (globalThis as Record<string, unknown>).VideoEncoder;
    delete (globalThis as Record<string, unknown>).AudioEncoder;

    expect(await probeSupportedVideoCodec(1920, 1080, 30, 14_000_000)).toBeNull();
    expect(await probeSupportedAudioCodec(48_000, 2)).toBeNull();
  });

  it('probes H.264 AVC profiles and falls back to software acceleration', async () => {
    const probed: VideoEncoderConfig[] = [];
    (globalThis as Record<string, unknown>).VideoEncoder = {
      isConfigSupported: async (cfg: VideoEncoderConfig) => {
        probed.push(cfg);
        const supported =
          cfg.hardwareAcceleration === 'prefer-software' && cfg.codec === 'avc1.4d4028';
        return { supported, config: cfg };
      },
    };

    const chosen = await probeSupportedVideoCodec(1280, 720, 30, 8_000_000);
    expect(chosen).not.toBeNull();
    expect(chosen?.codec).toBe('avc1.4d4028');
    expect(chosen?.hardwareAcceleration).toBe('prefer-software');
    expect(chosen?.avc).toEqual({ format: 'avc' });
    expect(probed.length).toBeGreaterThan(2);
  });

  it('prefers AAC-LC audio codec and falls back to Opus when AAC is unavailable', async () => {
    // 1. AAC supported
    (globalThis as Record<string, unknown>).AudioEncoder = {
      isConfigSupported: async (cfg: AudioEncoderConfig) => ({
        supported: cfg.codec === 'mp4a.40.2',
        config: cfg,
      }),
    };
    const aacRes = await probeSupportedAudioCodec(48_000, 2);
    expect(aacRes?.muxerCodec).toBe('aac');
    expect(aacRes?.config.codec).toBe('mp4a.40.2');

    // 2. AAC unsupported -> Opus fallback
    (globalThis as Record<string, unknown>).AudioEncoder = {
      isConfigSupported: async (cfg: AudioEncoderConfig) => ({
        supported: cfg.codec === 'opus',
        config: cfg,
      }),
    };
    const opusRes = await probeSupportedAudioCodec(48_000, 2);
    expect(opusRes?.muxerCodec).toBe('opus');
    expect(opusRes?.config.codec).toBe('opus');
  });
});

/* -------------------------------------------------------------------------- */
/* Full WebCodecs Encode + mp4-muxer Lifecycle Tests                          */
/* -------------------------------------------------------------------------- */

describe('exportProjectToMp4 full WebCodecs + mp4-muxer lifecycle', () => {
  function installWebCodecsMocks(options: { simulateBackpressure?: boolean } = {}) {
    const encodedVideoFrames: Array<{ timestamp: number; duration: number; keyFrame?: boolean }> = [];
    const encodedAudioChunks: Array<{ timestamp: number; frames: number; channels: number }> = [];
    let closedVideoFrames = 0;
    let closedAudioData = 0;

    // Minimal AVCC decoderConfigurationRecord (version=1, profile=High, compat=0, level=4.2, lengthSizeMinusOne=3, 1 SPS, 1 PPS)
    const avccDesc = new Uint8Array([
      0x01, 0x64, 0x00, 0x2a, 0xff, 0xe1, 0x00, 0x04, 0x67, 0x64, 0x00, 0x2a,
      0x01, 0x00, 0x04, 0x68, 0xee, 0x3c, 0x80,
    ]);
    // AAC-LC 48kHz stereo AudioSpecificConfig (0x11 0x90)
    const aacDesc = new Uint8Array([0x11, 0x90]);

    class MockVideoFrame {
      timestamp: number;
      duration: number;
      constructor(_source: unknown, init: { timestamp: number; duration?: number }) {
        this.timestamp = init.timestamp;
        this.duration = init.duration ?? 50_000;
      }
      close() {
        closedVideoFrames += 1;
      }
    }

    class MockAudioData {
      timestamp: number;
      numberOfFrames: number;
      numberOfChannels: number;
      constructor(init: { timestamp: number; numberOfFrames: number; numberOfChannels: number }) {
        this.timestamp = init.timestamp;
        this.numberOfFrames = init.numberOfFrames;
        this.numberOfChannels = init.numberOfChannels;
      }
      close() {
        closedAudioData += 1;
      }
    }

    class MockEncodedVideoChunk {
      readonly type: 'key' | 'delta';
      readonly timestamp: number;
      readonly duration: number;
      readonly byteLength: number;
      private readonly payload: Uint8Array;
      constructor(init: { type: 'key' | 'delta'; timestamp: number; duration: number; data: Uint8Array }) {
        this.type = init.type;
        this.timestamp = init.timestamp;
        this.duration = init.duration;
        this.payload = init.data;
        this.byteLength = init.data.byteLength;
      }
      copyTo(dest: BufferSource): void {
        const view =
          dest instanceof ArrayBuffer
            ? new Uint8Array(dest)
            : new Uint8Array(dest.buffer, dest.byteOffset, dest.byteLength);
        view.set(this.payload);
      }
    }

    class MockEncodedAudioChunk {
      readonly type: 'key' | 'delta';
      readonly timestamp: number;
      readonly duration: number;
      readonly byteLength: number;
      private readonly payload: Uint8Array;
      constructor(init: { type: 'key' | 'delta'; timestamp: number; duration: number; data: Uint8Array }) {
        this.type = init.type;
        this.timestamp = init.timestamp;
        this.duration = init.duration;
        this.payload = init.data;
        this.byteLength = init.data.byteLength;
      }
      copyTo(dest: BufferSource): void {
        const view =
          dest instanceof ArrayBuffer
            ? new Uint8Array(dest)
            : new Uint8Array(dest.buffer, dest.byteOffset, dest.byteLength);
        view.set(this.payload);
      }
    }

    class MockVideoEncoder {
      static async isConfigSupported(cfg: VideoEncoderConfig) {
        return { supported: cfg.codec === 'avc1.64002a', config: cfg };
      }

      state: 'unconfigured' | 'configured' | 'closed' = 'unconfigured';
      encodeQueueSize = 0;
      private readonly outputCb: (chunk: unknown, meta?: unknown) => void;
      private readonly listeners = new Map<string, Set<() => void>>();
      private sentMeta = false;

      constructor(init: { output: (chunk: unknown, meta?: unknown) => void }) {
        this.outputCb = init.output;
      }

      configure(): void {
        this.state = 'configured';
      }

      addEventListener(type: string, fn: () => void): void {
        if (!this.listeners.has(type)) this.listeners.set(type, new Set());
        this.listeners.get(type)!.add(fn);
      }

      removeEventListener(type: string, fn: () => void): void {
        this.listeners.get(type)?.delete(fn);
      }

      encode(frame: MockVideoFrame, opts?: { keyFrame?: boolean }): void {
        encodedVideoFrames.push({
          timestamp: frame.timestamp,
          duration: frame.duration,
          keyFrame: opts?.keyFrame,
        });

        const payload = new Uint8Array([0x00, 0x00, 0x00, 0x04, 0x65, 0x88, 0x84, 0x21]);
        const chunk = new MockEncodedVideoChunk({
          type: opts?.keyFrame ? 'key' : 'delta',
          timestamp: frame.timestamp,
          duration: frame.duration,
          data: payload,
        });

        const meta = !this.sentMeta
          ? {
              decoderConfig: {
                codec: 'avc1.64002a',
                codedWidth: 1280,
                codedHeight: 720,
                description: avccDesc,
              },
            }
          : undefined;
        this.sentMeta = true;

        if (options.simulateBackpressure) {
          this.encodeQueueSize = 18;
          setTimeout(() => {
            this.encodeQueueSize = 0;
            this.outputCb(chunk, meta);
            for (const fn of this.listeners.get('dequeue') ?? []) {
              fn();
            }
          }, 2);
        } else {
          this.outputCb(chunk, meta);
        }
      }

      async flush(): Promise<void> {
        // Wait for any pending backpressure timers
        await new Promise((r) => setTimeout(r, 10));
      }

      close(): void {
        this.state = 'closed';
      }
    }

    class MockAudioEncoder {
      static async isConfigSupported(cfg: AudioEncoderConfig) {
        return { supported: cfg.codec === 'mp4a.40.2', config: cfg };
      }

      state: 'unconfigured' | 'configured' | 'closed' = 'unconfigured';
      encodeQueueSize = 0;
      private readonly outputCb: (chunk: unknown, meta?: unknown) => void;
      private sentMeta = false;

      constructor(init: { output: (chunk: unknown, meta?: unknown) => void }) {
        this.outputCb = init.output;
      }

      configure(): void {
        this.state = 'configured';
      }

      encode(data: MockAudioData): void {
        encodedAudioChunks.push({
          timestamp: data.timestamp,
          frames: data.numberOfFrames,
          channels: data.numberOfChannels,
        });
        const payload = new Uint8Array([0x21, 0x10, 0x04, 0x60, 0x8c, 0x1c]);
        const chunk = new MockEncodedAudioChunk({
          type: 'key',
          timestamp: data.timestamp,
          duration: Math.round((data.numberOfFrames * 1_000_000) / 48_000),
          data: payload,
        });
        const meta = !this.sentMeta
          ? {
              decoderConfig: {
                codec: 'mp4a.40.2',
                sampleRate: 48_000,
                numberOfChannels: 2,
                description: aacDesc,
              },
            }
          : undefined;
        this.sentMeta = true;
        this.outputCb(chunk, meta);
      }

      async flush(): Promise<void> {}

      close(): void {
        this.state = 'closed';
      }
    }

    class MockOffscreenCanvas {
      width: number;
      height: number;
      constructor(width: number, height: number) {
        this.width = width;
        this.height = height;
      }
      getContext() {
        return { fillRect: vi.fn() };
      }
    }

    const g = globalThis as Record<string, unknown>;
    g.VideoEncoder = MockVideoEncoder;
    g.AudioEncoder = MockAudioEncoder;
    g.VideoFrame = MockVideoFrame;
    g.AudioData = MockAudioData;
    g.EncodedVideoChunk = MockEncodedVideoChunk;
    g.EncodedAudioChunk = MockEncodedAudioChunk;
    g.OffscreenCanvas = MockOffscreenCanvas;

    return {
      encodedVideoFrames,
      encodedAudioChunks,
      getClosedVideoFrames: () => closedVideoFrames,
      getClosedAudioData: () => closedAudioData,
    };
  }

  it('encodes video + offline audio through mp4-muxer into a valid fast-start MP4 and uploads', async () => {
    const mocks = installWebCodecsMocks({ simulateBackpressure: true });

    const left = new Float32Array(12_000).fill(0.25);
    const right = new Float32Array(12_000).fill(-0.25);
    const mockAudioBuffer = {
      sampleRate: 48_000,
      numberOfChannels: 2,
      length: 12_000,
      duration: 0.25,
      getChannelData: (c: number) => (c === 0 ? left : right),
    } as unknown as AudioBuffer;

    const mockMixer = {
      renderOfflineAudioBuffer: vi.fn().mockResolvedValue(mockAudioBuffer),
    } as unknown as StudioAudioMixer;

    const uploadCalls: Array<{ url: string; size: number }> = [];
    globalThis.fetch = vi.fn(async (input: RequestInfo | URL, init?: RequestInit) => {
      const blob = init?.body as Blob;
      uploadCalls.push({ url: String(input), size: blob.size });
      return new Response(
        JSON.stringify({
          ok: true,
          savedPath: 'd:/frame_gen_project/exports/demo-out.mp4',
          sizeBytes: blob.size,
        }),
        { status: 200, headers: { 'Content-Type': 'application/json' } },
      );
    }) as typeof fetch;

    const progressEvents: ExportProgressInfo[] = [];
    const renderCalls: number[] = [];

    const result = await exportProjectToMp4({
      manifest: makeSampleManifest(),
      renderFrame: (_ctx, _w, _h, timeSec) => {
        renderCalls.push(timeSec);
      },
      audioMixer: mockMixer,
      resolution: '720p',
      fps: 20,
      upload: true,
      uploadName: 'demo-out.mp4',
      onProgress: (info) => progressEvents.push(info),
    });

    // 0.25s * 20 FPS = 5 frames
    expect(result.width).toBe(1280);
    expect(result.height).toBe(720);
    expect(result.fps).toBe(20);
    expect(result.frameCount).toBe(5);
    expect(result.mimeType).toBe('video/mp4');
    expect(result.filename).toBe('demo-out.mp4');
    expect(result.savedPath).toBe('d:/frame_gen_project/exports/demo-out.mp4');
    expect(result.sizeBytes).toBeGreaterThan(100);

    expect(renderCalls).toEqual([0, 0.05, 0.1, 0.15, 0.2]);
    expect(mocks.encodedVideoFrames).toHaveLength(5);
    expect(mocks.encodedVideoFrames[0].keyFrame).toBe(true);
    expect(mocks.getClosedVideoFrames()).toBe(5);
    expect(mocks.encodedAudioChunks.length).toBe(3); // ceil(12000 / 4096) = 3
    expect(mocks.getClosedAudioData()).toBe(3);
    expect(uploadCalls).toHaveLength(1);
    expect(uploadCalls[0].url).toBe('/api/save-export?name=demo-out.mp4');

    // Verify phase progression
    const phases = progressEvents.map((e) => e.phase);
    expect(phases[0]).toBe('preparing');
    expect(phases).toContain('audio');
    expect(phases).toContain('encoding');
    expect(phases).toContain('finalizing');
    expect(phases).toContain('uploading');
    expect(phases[phases.length - 1]).toBe('completed');

    // Verify real mp4-muxer binary bytes via pure ISO BMFF inspector!
    const bytes = new Uint8Array(await result.blob.arrayBuffer());
    const container = inspectMp4Container(bytes);
    expect(container.valid).toBe(true);
    expect(container.hasFtyp).toBe(true);
    expect(container.hasMoov).toBe(true);
    expect(container.hasMdat).toBe(true);
    expect(container.fastStart).toBe(true);
    expect(container.trackCount).toBe(2); // video + audio tracks
  });

  it('aborts cleanly on AbortSignal and emits error phase', async () => {
    installWebCodecsMocks();
    const controller = new AbortController();
    const phases: string[] = [];

    await expect(
      exportProjectToMp4({
        manifest: makeSampleManifest(),
        renderFrame: (_ctx, _w, _h, t) => {
          if (t >= 0.05) {
            controller.abort();
          }
        },
        resolution: '720p',
        fps: 20,
        signal: controller.signal,
        onProgress: (e) => phases.push(e.phase),
      }),
    ).rejects.toThrow(/cancelled|abort/i);

    expect(phases[phases.length - 1]).toBe('error');
  });

  it('handles uploadExportToServer failures and reportExportErrorToServer safely', async () => {
    globalThis.fetch = vi.fn(async (input: RequestInfo | URL) => {
      if (String(input).includes('/api/save-export')) {
        return new Response(JSON.stringify({ ok: false, error: 'Disk full' }), { status: 500 });
      }
      throw new Error('Network down');
    }) as typeof fetch;

    await expect(
      uploadExportToServer(new Blob([new Uint8Array([1, 2, 3])], { type: 'video/mp4' }), 'a.mp4'),
    ).rejects.toThrow(/Disk full/);

    // reportExportErrorToServer swallows network failures cleanly
    await expect(reportExportErrorToServer('boom')).resolves.toBeUndefined();
  });
});

/* -------------------------------------------------------------------------- */
/* Pure ISO BMFF MP4 Container Inspector Tests                                */
/* -------------------------------------------------------------------------- */

describe('inspectMp4Container ISO BMFF validator', () => {
  it('validates a fast-start MP4 (ftyp -> moov -> mdat) with child tracks', () => {
    const mvhd = makeAtom('mvhd', new Uint8Array(16));
    const trak1 = makeAtom('trak', new Uint8Array(12));
    const trak2 = makeAtom('trak', new Uint8Array(12));
    const moov = makeAtom('moov', concatBytes(mvhd, trak1, trak2));
    const mdat = makeAtom('mdat', new Uint8Array(64));
    const mp4 = concatBytes(makeFtypAtom('isom', 512, ['isom', 'mp41']), moov, mdat);

    const res = inspectMp4Container(mp4);
    expect(res.valid).toBe(true);
    expect(res.hasFtyp).toBe(true);
    expect(res.hasMoov).toBe(true);
    expect(res.hasMdat).toBe(true);
    expect(res.fastStart).toBe(true);
    expect(res.majorBrand).toBe('isom');
    expect(res.minorVersion).toBe(512);
    expect(res.compatibleBrands).toEqual(['isom', 'mp41']);
    expect(res.trackCount).toBe(2);
    expect(res.moovChildTypes).toEqual(['mvhd', 'trak', 'trak']);
    expect(res.errors).toEqual([]);
  });

  it('detects non-fast-start MP4 (ftyp -> mdat -> moov) as valid with fastStart=false', () => {
    const mp4 = concatBytes(
      makeFtypAtom(),
      makeAtom('mdat', new Uint8Array(32)),
      makeAtom('moov', makeAtom('mvhd', new Uint8Array(8))),
    );
    const res = inspectMp4Container(mp4);
    expect(res.valid).toBe(true);
    expect(res.fastStart).toBe(false);
  });

  it('rejects empty, truncated, missing-atom, and corrupt containers', () => {
    expect(inspectMp4Container(new Uint8Array(0)).valid).toBe(false);
    expect(inspectMp4Container(new Uint8Array([0, 0, 0, 4])).valid).toBe(false);

    // Missing moov
    const noMoov = concatBytes(makeFtypAtom(), makeAtom('mdat', new Uint8Array(16)));
    const noMoovRes = inspectMp4Container(noMoov);
    expect(noMoovRes.valid).toBe(false);
    expect(noMoovRes.hasFtyp).toBe(true);
    expect(noMoovRes.hasMoov).toBe(false);

    // Missing ftyp
    const noFtyp = concatBytes(makeAtom('moov', new Uint8Array(16)));
    expect(inspectMp4Container(noFtyp).valid).toBe(false);

    // Truncated box declaring larger size than buffer
    const good = concatBytes(makeFtypAtom(), makeAtom('moov', new Uint8Array(24)));
    const truncated = good.subarray(0, good.byteLength - 5);
    const truncRes = inspectMp4Container(truncated);
    expect(truncRes.valid).toBe(false);
    expect(truncRes.errors.some((e) => /truncated/i.test(e))).toBe(true);

    // Random non-MP4 garbage bytes
    const garbage = new Uint8Array([0xff, 0xd8, 0xff, 0xe0, 0x00, 0x10, 0x4a, 0x46, 0x49, 0x46]);
    expect(inspectMp4Container(garbage).valid).toBe(false);
  });
});

/* -------------------------------------------------------------------------- */
/* Optional FFmpeg & FFprobe Helper Tests                                     */
/* -------------------------------------------------------------------------- */

describe('Optional FFmpeg & FFprobe helpers', () => {
  it('never throws when ffmpeg/ffprobe are absent from PATH', async () => {
    const missingRunner: ExecRunner = async () => {
      throw new Error('ENOENT');
    };
    const detected = await detectFfmpegTools({ execRunner: missingRunner, env: {} });
    expect(detected.ffmpegAvailable).toBe(false);
    expect(detected.ffprobeAvailable).toBe(false);

    const probe = await probeMediaWithFfprobe('missing.mp4', { execRunner: missingRunner, env: {} });
    expect(probe.available).toBe(false);
    expect(probe.valid).toBe(false);
  });

  it('detects installed ffmpeg/ffprobe, encodes PNG sequences, and parses ffprobe JSON', async () => {
    const tmpDir = await mkdtemp(path.join(os.tmpdir(), 'frame-gen-ffmpeg-test-'));
    try {
      await writeFile(path.join(tmpDir, '0001.png'), new Uint8Array([137, 80, 78, 71]));
      await writeFile(path.join(tmpDir, '0002.png'), new Uint8Array([137, 80, 78, 71]));
      const outMp4 = path.join(tmpDir, 'out.mp4');

      const capturedArgs: string[][] = [];
      const mockRunner: ExecRunner = async (cmd, args) => {
        capturedArgs.push([cmd, ...args]);
        if (args[0] === '-version') {
          return { exitCode: 0, stdout: `${cmd} version 7.1-essentials\n`, stderr: '', durationMs: 5 };
        }
        if (cmd === 'where' || cmd === 'which') {
          return { exitCode: 0, stdout: `C:\\Tools\\${args[0]}.exe\n`, stderr: '', durationMs: 2 };
        }
        if (cmd.includes('ffprobe')) {
          return {
            exitCode: 0,
            stdout: JSON.stringify({
              format: { format_name: 'mov,mp4', duration: '1.600', size: '123456', bit_rate: '600000' },
              streams: [
                {
                  codec_type: 'video',
                  codec_name: 'h264',
                  profile: 'High',
                  width: 1280,
                  height: 720,
                  avg_frame_rate: '20/1',
                  nb_frames: '32',
                  pix_fmt: 'yuv420p',
                },
                {
                  codec_type: 'audio',
                  codec_name: 'aac',
                  sample_rate: '48000',
                  channels: 2,
                  bit_rate: '192000',
                },
              ],
            }),
            stderr: '',
            durationMs: 10,
          };
        }
        // Mock ffmpeg writing a valid fast-start MP4 file
        const target = args[args.length - 1];
        const validMp4 = concatBytes(
          makeFtypAtom(),
          makeAtom('moov', makeAtom('mvhd', new Uint8Array(8))),
          makeAtom('mdat', new Uint8Array(32)),
        );
        await writeFile(target, validMp4);
        return { exitCode: 0, stdout: '', stderr: '', durationMs: 42 };
      };

      const detected = await detectFfmpegTools({ execRunner: mockRunner, env: {}, platform: 'win32' });
      expect(detected.ffmpegAvailable).toBe(true);
      expect(detected.ffprobeAvailable).toBe(true);
      expect(detected.ffmpegPath).toBe('C:\\Tools\\ffmpeg.exe');
      expect(detected.ffmpegVersion).toContain('7.1');

      const encoded = await encodePngSequenceWithFfmpeg({
        inputDir: tmpDir,
        outputPath: outMp4,
        fps: 20,
        width: 1280,
        height: 720,
        loopCount: 2,
        execRunner: mockRunner,
        env: {},
        platform: 'win32',
      });
      expect(encoded.frameCount).toBe(4);
      expect(encoded.container.valid).toBe(true);
      expect(encoded.container.fastStart).toBe(true);

      const ffmpegCall = capturedArgs.find((c) => c.includes('libx264'));
      expect(ffmpegCall).toBeDefined();
      expect(ffmpegCall).toContain('+faststart');
      expect(ffmpegCall).toContain('yuv420p');

      const probed = await probeMediaWithFfprobe(outMp4, { execRunner: mockRunner, env: {}, platform: 'win32' });
      expect(probed.available).toBe(true);
      expect(probed.valid).toBe(true);
      expect(probed.video).toMatchObject({
        codecName: 'h264',
        width: 1280,
        height: 720,
        fps: 20,
        frameCount: 32,
      });
      expect(probed.audio).toMatchObject({
        codecName: 'aac',
        sampleRate: 48_000,
        channels: 2,
      });
    } finally {
      await rm(tmpDir, { recursive: true, force: true });
    }
  });
});
