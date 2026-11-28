import { ArrayBufferTarget, Muxer } from 'mp4-muxer';
import type { StudioAudioMixer } from '../audio/index.js';
import {
  computeProjectDurationSec,
  EXPORT_RESOLUTION_DIMENSIONS,
  SUPPORTED_EXPORT_FPS,
} from '../core/schema.js';
import type {
  ExportFps,
  ExportResolution,
  ProjectManifest,
} from '../core/types.js';

/* -------------------------------------------------------------------------- */
/* Frozen Public Contracts                                                    */
/* -------------------------------------------------------------------------- */

export interface ExportResolutionSpec {
  width: number;
  height: number;
  videoBitsPerSecond: number;
  label: string;
}

export const EXPORT_RESOLUTION_SPECS: Record<ExportResolution, ExportResolutionSpec> = {
  '720p': {
    width: EXPORT_RESOLUTION_DIMENSIONS['720p'].width,
    height: EXPORT_RESOLUTION_DIMENSIONS['720p'].height,
    videoBitsPerSecond: 8_000_000,
    label: '720p HD (1280x720)',
  },
  '1080p': {
    width: EXPORT_RESOLUTION_DIMENSIONS['1080p'].width,
    height: EXPORT_RESOLUTION_DIMENSIONS['1080p'].height,
    videoBitsPerSecond: 14_000_000,
    label: '1080p Full HD (1920x1080)',
  },
};

export type ExportPhase =
  | 'preparing'
  | 'audio'
  | 'encoding'
  | 'finalizing'
  | 'uploading'
  | 'completed'
  | 'error';

export interface ExportProgressInfo {
  phase: ExportPhase;
  progress: number;
  percent: number;
  frameIndex: number;
  totalFrames: number;
  message: string;
}

export interface ProjectExportOptions {
  manifest: ProjectManifest;
  renderFrame: (
    ctx: CanvasRenderingContext2D,
    width: number,
    height: number,
    timeSec: number,
  ) => void | Promise<void>;
  audioMixer?: StudioAudioMixer;
  durationSec?: number;
  resolution?: ExportResolution;
  fps?: ExportFps;
  autoDownload?: boolean;
  upload?: boolean;
  uploadName?: string;
  onProgress?: (info: ExportProgressInfo) => void;
  signal?: AbortSignal;
}

export interface ProjectExportResult {
  blob: Blob;
  url: string;
  filename: string;
  mimeType: string;
  width: number;
  height: number;
  fps: number;
  durationSec: number;
  frameCount: number;
  sizeBytes: number;
  savedPath?: string;
}

export interface ProbedAudioCodec {
  muxerCodec: 'aac' | 'opus';
  config: AudioEncoderConfig;
}

/* -------------------------------------------------------------------------- */
/* Validation & Normalization Helpers                                         */
/* -------------------------------------------------------------------------- */

const MAX_ENCODE_QUEUE_SIZE = 16;
const DEFAULT_AUDIO_SAMPLE_RATE = 48_000;
const AUDIO_CHUNK_FRAMES = 4096;

/**
 * H.264 AVC codec strings ordered from highest quality (High@L4.2 / L4.0)
 * down to universally supported Baseline profiles.
 */
export const AVC_VIDEO_CODEC_CANDIDATES: readonly string[] = [
  'avc1.64002a', // High Profile Level 4.2 (1080p60)
  'avc1.640028', // High Profile Level 4.0 (1080p30 / 720p60)
  'avc1.4d402a', // Main Profile Level 4.2
  'avc1.4d4028', // Main Profile Level 4.0
  'avc1.42e02a', // Constrained Baseline Level 4.2
  'avc1.42001f', // Baseline Level 3.1
];

/**
 * Audio codec candidates for MP4 muxing: AAC-LC first for universal player
 * compatibility, with Opus as a WebCodecs fallback.
 */
export const MP4_AUDIO_CODEC_CANDIDATES: ReadonlyArray<{
  muxerCodec: 'aac' | 'opus';
  codec: string;
  bitrate: number;
}> = [
  { muxerCodec: 'aac', codec: 'mp4a.40.2', bitrate: 192_000 },
  { muxerCodec: 'aac', codec: 'mp4a.40.2', bitrate: 128_000 },
  { muxerCodec: 'opus', codec: 'opus', bitrate: 128_000 },
];

export function isSupportedExportResolution(value: string): value is ExportResolution {
  return value === '720p' || value === '1080p';
}

export function isSupportedExportFps(value: number): value is ExportFps {
  return (SUPPORTED_EXPORT_FPS as readonly number[]).includes(value);
}

/**
 * Resolve an export resolution, defaulting to `'1080p'` if omitted or validating strictly.
 */
export function resolveExportResolution(resolution?: string): ExportResolution {
  if (resolution === undefined || resolution === '') {
    return '1080p';
  }
  const normalized = resolution.trim().toLowerCase();
  if (isSupportedExportResolution(normalized)) {
    return normalized;
  }
  throw new RangeError(
    `Unsupported export resolution "${resolution}". Expected one of: 720p, 1080p.`,
  );
}

/**
 * Clamp and snap any numeric FPS value to the nearest supported export frame rate
 * (`20 | 24 | 30 | 60`). Falls back to `fallback` when non-finite or non-positive.
 */
export function clampExportFps(fps?: number, fallback: ExportFps = 30): ExportFps {
  if (fps === undefined || !Number.isFinite(fps) || fps <= 0) {
    return fallback;
  }
  if (isSupportedExportFps(fps)) {
    return fps;
  }
  let closest: ExportFps = SUPPORTED_EXPORT_FPS[0];
  let bestDist = Math.abs(fps - closest);
  for (const candidate of SUPPORTED_EXPORT_FPS) {
    const dist = Math.abs(fps - candidate);
    if (dist < bestDist) {
      bestDist = dist;
      closest = candidate;
    }
  }
  return closest;
}

/**
 * Strictly validate an export FPS value against `20 | 24 | 30 | 60`.
 */
export function validateExportFps(fps: number): ExportFps {
  if (isSupportedExportFps(fps)) {
    return fps;
  }
  throw new RangeError(
    `Unsupported export FPS "${String(fps)}". Supported values: ${SUPPORTED_EXPORT_FPS.join(', ')}.`,
  );
}

export function sanitizeExportFilename(name: string, extension: '.mp4' | '.webm' = '.mp4'): string {
  const base = name.replace(/^.*[\\/]/, '').trim();
  const stripped = base.replace(/\.(mp4|webm)$/i, '');
  const safeStem = stripped.replace(/[^a-zA-Z0-9._-]+/g, '-').replace(/^-+|-+$/g, '') || 'studio-export';
  return `${safeStem}${extension}`;
}

function createAbortError(message = 'Export aborted'): Error {
  const err = new Error(message);
  err.name = 'AbortError';
  return err;
}

function checkAborted(signal?: AbortSignal): void {
  if (signal?.aborted) {
    throw createAbortError('Export cancelled by caller.');
  }
}

function emitProgress(
  onProgress: ((info: ExportProgressInfo) => void) | undefined,
  phase: ExportPhase,
  progress: number,
  frameIndex: number,
  totalFrames: number,
  message: string,
): void {
  if (!onProgress) {
    return;
  }
  const clamped = Number.isFinite(progress) ? Math.max(0, Math.min(1, progress)) : 0;
  onProgress({
    phase,
    progress: clamped,
    percent: Math.round(clamped * 100),
    frameIndex,
    totalFrames,
    message,
  });
}

/* -------------------------------------------------------------------------- */
/* Codec Probing                                                              */
/* -------------------------------------------------------------------------- */

/**
 * Probe WebCodecs `VideoEncoder` for the best supported H.264 AVC configuration
 * at the target dimensions, frame rate, and bitrate.
 */
export async function probeSupportedVideoCodec(
  width: number,
  height: number,
  fps: number,
  bitrate: number,
): Promise<VideoEncoderConfig | null> {
  if (typeof VideoEncoder === 'undefined' || typeof VideoEncoder.isConfigSupported !== 'function') {
    return null;
  }

  const accelModes: ReadonlyArray<HardwareAcceleration> = [
    'no-preference',
    'prefer-hardware',
    'prefer-software',
  ];

  for (const hardwareAcceleration of accelModes) {
    for (const codec of AVC_VIDEO_CODEC_CANDIDATES) {
      const candidate: VideoEncoderConfig = {
        codec,
        width,
        height,
        bitrate,
        framerate: fps,
        hardwareAcceleration,
        avc: { format: 'avc' },
      };
      try {
        const support = await VideoEncoder.isConfigSupported(candidate);
        if (support.supported) {
          return support.config ? { ...candidate, ...support.config } : candidate;
        }
      } catch {
        // Try next codec / acceleration mode
      }
    }
  }

  return null;
}

/**
 * Probe WebCodecs `AudioEncoder` for AAC-LC (preferred) or Opus support.
 */
export async function probeSupportedAudioCodec(
  sampleRate: number,
  numberOfChannels: number,
): Promise<ProbedAudioCodec | null> {
  if (typeof AudioEncoder === 'undefined' || typeof AudioEncoder.isConfigSupported !== 'function') {
    return null;
  }

  for (const candidate of MP4_AUDIO_CODEC_CANDIDATES) {
    const config: AudioEncoderConfig = {
      codec: candidate.codec,
      sampleRate,
      numberOfChannels,
      bitrate: candidate.bitrate,
    };
    try {
      const support = await AudioEncoder.isConfigSupported(config);
      if (support.supported) {
        return {
          muxerCodec: candidate.muxerCodec,
          config: support.config ? { ...config, ...support.config } : config,
        };
      }
    } catch {
      // Try next audio codec candidate
    }
  }

  return null;
}

/* -------------------------------------------------------------------------- */
/* Encoder Queue Backpressure & Canvas Helpers                                */
/* -------------------------------------------------------------------------- */

async function waitForQueueDrain(
  encoder: {
    readonly encodeQueueSize: number;
    addEventListener?: (type: string, listener: () => void, options?: { once?: boolean }) => void;
    removeEventListener?: (type: string, listener: () => void) => void;
  },
  getError: () => Error | null,
  signal?: AbortSignal,
): Promise<void> {
  while (encoder.encodeQueueSize > MAX_ENCODE_QUEUE_SIZE) {
    const err = getError();
    if (err) {
      throw err;
    }
    checkAborted(signal);

    await new Promise<void>((resolve) => {
      let settled = false;
      const done = () => {
        if (settled) return;
        settled = true;
        clearTimeout(timer);
        encoder.removeEventListener?.('dequeue', done);
        resolve();
      };
      const timer = setTimeout(done, 10);
      encoder.addEventListener?.('dequeue', done, { once: true });
    });
  }
}

interface ExportCanvasSurface {
  canvas: HTMLCanvasElement | OffscreenCanvas;
  ctx: CanvasRenderingContext2D;
}

function createExportCanvas(width: number, height: number): ExportCanvasSurface {
  if (typeof document !== 'undefined' && typeof document.createElement === 'function') {
    const canvas = document.createElement('canvas');
    canvas.width = width;
    canvas.height = height;
    const ctx = canvas.getContext('2d', { alpha: false }) ?? canvas.getContext('2d');
    if (!ctx) {
      throw new Error('Unable to acquire 2D canvas context for MP4 export.');
    }
    return { canvas, ctx };
  }

  if (typeof OffscreenCanvas !== 'undefined') {
    const canvas = new OffscreenCanvas(width, height);
    const ctx = canvas.getContext('2d');
    if (!ctx) {
      throw new Error('Unable to acquire OffscreenCanvas 2D context for MP4 export.');
    }
    return { canvas, ctx: ctx as unknown as CanvasRenderingContext2D };
  }

  throw new Error('Neither HTMLCanvasElement nor OffscreenCanvas is available in this runtime.');
}

function createObjectUrlSafe(blob: Blob): string {
  if (typeof URL !== 'undefined' && typeof URL.createObjectURL === 'function') {
    return URL.createObjectURL(blob);
  }
  return '';
}

/* -------------------------------------------------------------------------- */
/* Server Upload, Error Reporting & Download Helpers                          */
/* -------------------------------------------------------------------------- */

/**
 * Upload an exported video blob to the local Studio API server (`POST /api/save-export`).
 */
export async function uploadExportToServer(
  blob: Blob,
  name: string,
): Promise<{ ok: boolean; savedPath?: string; sizeBytes?: number }> {
  if (typeof fetch !== 'function') {
    throw new Error('fetch is unavailable; cannot upload export to Studio API server.');
  }

  const endpoint = `/api/save-export?name=${encodeURIComponent(name)}`;
  const response = await fetch(endpoint, {
    method: 'POST',
    headers: {
      'Content-Type': blob.type || 'video/mp4',
    },
    body: blob,
  });

  let payload: { ok?: boolean; savedPath?: string; sizeBytes?: number; error?: string } = {};
  try {
    payload = (await response.json()) as typeof payload;
  } catch {
    // Non-JSON response fallback handled below
  }

  if (!response.ok || payload.ok === false) {
    const detail = payload.error ?? `HTTP ${response.status} ${response.statusText}`;
    throw new Error(`Failed to upload export "${name}": ${detail}`);
  }

  return {
    ok: true,
    savedPath: payload.savedPath,
    sizeBytes: payload.sizeBytes ?? blob.size,
  };
}

/**
 * Notify the local Studio API server that a headless browser export failed.
 */
export async function reportExportErrorToServer(message: string): Promise<void> {
  if (typeof fetch !== 'function') {
    return;
  }
  try {
    await fetch('/api/export-error', {
      method: 'POST',
      headers: {
        'Content-Type': 'application/json',
      },
      body: JSON.stringify({ message }),
    });
  } catch {
    // Never mask the original export error if the server is already closed
  }
}

/**
 * Trigger a browser file download for an object URL.
 */
export function triggerBlobDownload(url: string, filename: string): void {
  if (typeof document === 'undefined' || !url) {
    return;
  }
  const anchor = document.createElement('a');
  anchor.href = url;
  anchor.download = filename;
  anchor.rel = 'noopener';
  anchor.style.display = 'none';
  document.body?.appendChild(anchor);
  anchor.click();
  anchor.remove();
}

/* -------------------------------------------------------------------------- */
/* Offline Audio Encoding Helper                                              */
/* -------------------------------------------------------------------------- */

async function encodeAudioBufferToMuxer(
  audioBuffer: AudioBuffer,
  audioCodec: ProbedAudioCodec,
  muxer: Muxer<ArrayBufferTarget>,
  signal?: AbortSignal,
): Promise<void> {
  if (typeof AudioEncoder === 'undefined' || typeof AudioData === 'undefined') {
    return;
  }

  let encoderError: Error | null = null;
  const audioEncoder = new AudioEncoder({
    output: (chunk, meta) => {
      try {
        muxer.addAudioChunk(chunk, meta);
      } catch (err) {
        encoderError = err instanceof Error ? err : new Error(String(err));
      }
    },
    error: (err) => {
      encoderError = err instanceof Error ? err : new Error(String(err));
    },
  });

  try {
    audioEncoder.configure(audioCodec.config);

    const numChannels = audioBuffer.numberOfChannels;
    const sampleRate = audioBuffer.sampleRate;
    const totalSamples = audioBuffer.length;
    const channels: Float32Array[] = [];
    for (let c = 0; c < numChannels; c++) {
      channels.push(audioBuffer.getChannelData(c));
    }

    for (let offset = 0; offset < totalSamples; offset += AUDIO_CHUNK_FRAMES) {
      if (encoderError) {
        throw encoderError;
      }
      checkAborted(signal);

      const frameCount = Math.min(AUDIO_CHUNK_FRAMES, totalSamples - offset);
      const planar = new Float32Array(frameCount * numChannels);
      for (let c = 0; c < numChannels; c++) {
        planar.set(channels[c].subarray(offset, offset + frameCount), c * frameCount);
      }

      const timestampUs = Math.round((offset * 1_000_000) / sampleRate);
      const audioData = new AudioData({
        format: 'f32-planar',
        sampleRate,
        numberOfFrames: frameCount,
        numberOfChannels: numChannels,
        timestamp: timestampUs,
        data: planar,
      });

      try {
        audioEncoder.encode(audioData);
      } finally {
        audioData.close();
      }

      if (audioEncoder.encodeQueueSize > MAX_ENCODE_QUEUE_SIZE) {
        await waitForQueueDrain(audioEncoder, () => encoderError, signal);
      }
    }

    await audioEncoder.flush();
    if (encoderError) {
      throw encoderError;
    }
  } finally {
    try {
      if (audioEncoder.state !== 'closed') {
        audioEncoder.close();
      }
    } catch {
      // Ignore cleanup errors
    }
  }
}

/* -------------------------------------------------------------------------- */
/* MediaRecorder WebM Fallback                                                */
/* -------------------------------------------------------------------------- */

function pickWebmMimeType(): string {
  const candidates = [
    'video/webm;codecs=vp9,opus',
    'video/webm;codecs=vp8,opus',
    'video/webm;codecs=vp9',
    'video/webm;codecs=vp8',
    'video/webm',
  ];
  if (typeof MediaRecorder !== 'undefined' && typeof MediaRecorder.isTypeSupported === 'function') {
    for (const mime of candidates) {
      if (MediaRecorder.isTypeSupported(mime)) {
        return mime;
      }
    }
  }
  return 'video/webm';
}

async function exportWithMediaRecorderFallback(params: {
  canvas: HTMLCanvasElement;
  ctx: CanvasRenderingContext2D;
  width: number;
  height: number;
  fps: ExportFps;
  bitrate: number;
  durationSec: number;
  totalFrames: number;
  renderFrame: ProjectExportOptions['renderFrame'];
  audioBuffer: AudioBuffer | null;
  onProgress?: (info: ExportProgressInfo) => void;
  signal?: AbortSignal;
}): Promise<{ blob: Blob; mimeType: string }> {
  const {
    canvas,
    ctx,
    width,
    height,
    fps,
    bitrate,
    totalFrames,
    renderFrame,
    audioBuffer,
    onProgress,
    signal,
  } = params;

  if (typeof MediaRecorder === 'undefined' || typeof canvas.captureStream !== 'function') {
    throw new Error(
      'WebCodecs VideoEncoder is unavailable and MediaRecorder fallback is not supported in this environment.',
    );
  }

  const mimeType = pickWebmMimeType();
  const videoStream = canvas.captureStream(fps);
  const tracks: MediaStreamTrack[] = [...videoStream.getVideoTracks()];

  let audioCtx: AudioContext | null = null;
  let audioSource: AudioBufferSourceNode | null = null;

  if (audioBuffer && typeof AudioContext !== 'undefined') {
    try {
      audioCtx = new AudioContext({ sampleRate: audioBuffer.sampleRate });
      const dest = audioCtx.createMediaStreamDestination();
      audioSource = audioCtx.createBufferSource();
      audioSource.buffer = audioBuffer;
      audioSource.connect(dest);
      tracks.push(...dest.stream.getAudioTracks());
    } catch {
      audioCtx = null;
      audioSource = null;
    }
  }

  const combinedStream = new MediaStream(tracks);
  const chunks: BlobPart[] = [];
  const recorder = new MediaRecorder(combinedStream, {
    mimeType,
    videoBitsPerSecond: bitrate,
  });

  const stoppedPromise = new Promise<Blob>((resolve, reject) => {
    recorder.ondataavailable = (ev) => {
      if (ev.data && ev.data.size > 0) {
        chunks.push(ev.data);
      }
    };
    recorder.onerror = () => {
      reject(new Error('MediaRecorder encountered an encoding error during WebM fallback export.'));
    };
    recorder.onstop = () => {
      resolve(new Blob(chunks, { type: mimeType }));
    };
  });

  const frameDelayMs = 1000 / fps;
  recorder.start(Math.max(100, Math.round(frameDelayMs * 4)));
  audioSource?.start(0);

  try {
    for (let i = 0; i < totalFrames; i++) {
      checkAborted(signal);
      const timeSec = i / fps;
      await renderFrame(ctx, width, height, timeSec);
      emitProgress(
        onProgress,
        'encoding',
        0.15 + 0.7 * ((i + 1) / totalFrames),
        i + 1,
        totalFrames,
        `Recording fallback WebM frame ${i + 1}/${totalFrames}...`,
      );
      await new Promise<void>((resolve) => setTimeout(resolve, frameDelayMs));
    }
  } finally {
    try {
      audioSource?.stop();
    } catch {
      // Ignore stop errors
    }
    if (recorder.state !== 'inactive') {
      recorder.stop();
    }
    for (const track of combinedStream.getTracks()) {
      track.stop();
    }
    if (audioCtx) {
      await audioCtx.close().catch(() => {});
    }
  }

  const blob = await stoppedPromise;
  return { blob, mimeType };
}

/* -------------------------------------------------------------------------- */
/* Primary WebCodecs Fast-Start MP4 Exporter                                  */
/* -------------------------------------------------------------------------- */

/**
 * Render and encode a full project timeline to a fast-start MP4 (`H.264 AVC` + `AAC/Opus`)
 * via WebCodecs + `mp4-muxer`, with graceful `MediaRecorder` WebM fallback.
 */
export async function exportProjectToMp4(
  options: ProjectExportOptions,
): Promise<ProjectExportResult> {
  const {
    manifest,
    renderFrame,
    audioMixer,
    autoDownload = false,
    upload = false,
    uploadName,
    onProgress,
    signal,
  } = options;

  const resolution = resolveExportResolution(options.resolution ?? '1080p');
  const spec = EXPORT_RESOLUTION_SPECS[resolution];
  const fps = clampExportFps(options.fps ?? manifest.fps, 30);
  const durationSec =
    options.durationSec !== undefined ? options.durationSec : computeProjectDurationSec(manifest);

  if (!Number.isFinite(durationSec) || durationSec <= 0) {
    throw new RangeError(
      `Export durationSec must be a positive finite number, received ${String(durationSec)}.`,
    );
  }

  const totalFrames = Math.max(1, Math.round(durationSec * fps));

  try {
    checkAborted(signal);
    emitProgress(
      onProgress,
      'preparing',
      0.02,
      0,
      totalFrames,
      `Preparing ${spec.width}x${spec.height} @ ${fps} FPS (${totalFrames} frames)...`,
    );

    // 1. Render sample-accurate offline stereo audio mix (if tracks & mixer provided).
    let audioBuffer: AudioBuffer | null = null;
    const tracks = manifest.audioTracks ?? [];
    if (audioMixer && tracks.length > 0) {
      emitProgress(
        onProgress,
        'audio',
        0.06,
        0,
        totalFrames,
        'Rendering offline stereo audio mix...',
      );
      try {
        audioBuffer = await audioMixer.renderOfflineAudioBuffer(
          tracks,
          durationSec,
          DEFAULT_AUDIO_SAMPLE_RATE,
          { ignoreMissingExternal: true },
        );
      } catch {
        // Proceed with video-only export if offline audio context is unavailable
        audioBuffer = null;
      }
      checkAborted(signal);
    }

    // 2. Probe WebCodecs H.264 AVC + AAC/Opus support.
    const videoConfig =
      typeof VideoFrame !== 'undefined'
        ? await probeSupportedVideoCodec(spec.width, spec.height, fps, spec.videoBitsPerSecond)
        : null;

    const { canvas, ctx } = createExportCanvas(spec.width, spec.height);

    let blob: Blob;
    let mimeType = 'video/mp4';
    let extension: '.mp4' | '.webm' = '.mp4';

    if (videoConfig && typeof VideoEncoder !== 'undefined' && typeof VideoFrame !== 'undefined') {
      const validAudioBuffer =
        audioBuffer !== null && audioBuffer.numberOfChannels > 0 && audioBuffer.length > 0
          ? audioBuffer
          : null;
      const audioCodec = validAudioBuffer
        ? await probeSupportedAudioCodec(
            validAudioBuffer.sampleRate,
            validAudioBuffer.numberOfChannels,
          )
        : null;

      const target = new ArrayBufferTarget();
      const muxer = new Muxer({
        target,
        fastStart: 'in-memory',
        firstTimestampBehavior: 'offset',
        video: {
          codec: 'avc',
          width: spec.width,
          height: spec.height,
          frameRate: fps,
        },
        ...(audioCodec && validAudioBuffer
          ? {
              audio: {
                codec: audioCodec.muxerCodec,
                numberOfChannels: validAudioBuffer.numberOfChannels,
                sampleRate: validAudioBuffer.sampleRate,
              },
            }
          : {}),
      });

      // Encode offline audio first so audio packets are ready before finalization
      if (audioCodec && validAudioBuffer) {
        emitProgress(
          onProgress,
          'audio',
          0.12,
          0,
          totalFrames,
          `Encoding ${audioCodec.muxerCodec.toUpperCase()} audio track...`,
        );
        await encodeAudioBufferToMuxer(validAudioBuffer, audioCodec, muxer, signal);
      }

      let videoError: Error | null = null;
      const videoEncoder = new VideoEncoder({
        output: (chunk, meta) => {
          try {
            muxer.addVideoChunk(chunk, meta);
          } catch (err) {
            videoError = err instanceof Error ? err : new Error(String(err));
          }
        },
        error: (err) => {
          videoError = err instanceof Error ? err : new Error(String(err));
        },
      });

      const keyFrameInterval = Math.max(1, Math.round(fps * 2));

      try {
        videoEncoder.configure(videoConfig);

        for (let i = 0; i < totalFrames; i++) {
          if (videoError) {
            throw videoError;
          }
          checkAborted(signal);

          const timeSec = i / fps;
          await renderFrame(ctx, spec.width, spec.height, timeSec);

          const timestampUs = Math.round((i * 1_000_000) / fps);
          const nextTimestampUs = Math.round(((i + 1) * 1_000_000) / fps);
          const frameDurationUs = Math.max(1, nextTimestampUs - timestampUs);

          const frame = new VideoFrame(canvas, {
            timestamp: timestampUs,
            duration: frameDurationUs,
          });
          try {
            const keyFrame = i === 0 || i % keyFrameInterval === 0;
            videoEncoder.encode(frame, { keyFrame });
          } finally {
            frame.close();
          }

          if (videoEncoder.encodeQueueSize > MAX_ENCODE_QUEUE_SIZE) {
            await waitForQueueDrain(videoEncoder, () => videoError, signal);
          }

          emitProgress(
            onProgress,
            'encoding',
            0.15 + 0.72 * ((i + 1) / totalFrames),
            i + 1,
            totalFrames,
            `Encoding video frame ${i + 1}/${totalFrames}...`,
          );
        }

        emitProgress(
          onProgress,
          'finalizing',
          0.9,
          totalFrames,
          totalFrames,
          'Flushing H.264 encoder and finalizing fast-start MP4...',
        );
        await videoEncoder.flush();
        if (videoError) {
          throw videoError;
        }
      } finally {
        try {
          if (videoEncoder.state !== 'closed') {
            videoEncoder.close();
          }
        } catch {
          // Ignore close errors
        }
      }

      muxer.finalize();
      blob = new Blob([target.buffer], { type: 'video/mp4' });
      mimeType = 'video/mp4';
      extension = '.mp4';
    } else {
      // Graceful MediaRecorder WebM fallback when WebCodecs AVC is unavailable
      if (!(typeof HTMLCanvasElement !== 'undefined' && canvas instanceof HTMLCanvasElement)) {
        throw new Error(
          'WebCodecs H.264 VideoEncoder is unavailable and MediaRecorder fallback requires a DOM HTMLCanvasElement.',
        );
      }
      const fallback = await exportWithMediaRecorderFallback({
        canvas,
        ctx,
        width: spec.width,
        height: spec.height,
        fps,
        bitrate: spec.videoBitsPerSecond,
        durationSec,
        totalFrames,
        renderFrame,
        audioBuffer,
        onProgress,
        signal,
      });
      blob = fallback.blob;
      mimeType = fallback.mimeType;
      extension = '.webm';
    }

    const defaultName = `${manifest.id}-${resolution}-${fps}fps${extension}`;
    const filename = sanitizeExportFilename(uploadName ?? defaultName, extension);
    const url = createObjectUrlSafe(blob);

    let savedPath: string | undefined;
    if (upload) {
      checkAborted(signal);
      emitProgress(
        onProgress,
        'uploading',
        0.95,
        totalFrames,
        totalFrames,
        `Uploading ${filename} (${(blob.size / (1024 * 1024)).toFixed(2)} MB)...`,
      );
      const uploadRes = await uploadExportToServer(blob, filename);
      savedPath = uploadRes.savedPath;
    }

    if (autoDownload) {
      triggerBlobDownload(url, filename);
    }

    emitProgress(
      onProgress,
      'completed',
      1,
      totalFrames,
      totalFrames,
      `Export complete: ${filename}`,
    );

    return {
      blob,
      url,
      filename,
      mimeType,
      width: spec.width,
      height: spec.height,
      fps,
      durationSec,
      frameCount: totalFrames,
      sizeBytes: blob.size,
      ...(savedPath ? { savedPath } : {}),
    };
  } catch (err) {
    const message = err instanceof Error ? err.message : String(err);
    emitProgress(onProgress, 'error', 0, 0, totalFrames, message);
    throw err;
  }
}
