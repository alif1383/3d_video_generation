import { existsSync } from 'node:fs';
import { mkdir, readdir, readFile, rm, stat, writeFile } from 'node:fs/promises';
import os from 'node:os';
import path from 'node:path';
import {
  defaultExecRunner,
  type ExecRunner,
} from '../framegen/toolManager.js';

/* -------------------------------------------------------------------------- */
/* Pure ISO BMFF MP4 Container Validator (Zero External Dependencies)         */
/* -------------------------------------------------------------------------- */

export interface Mp4AtomInfo {
  type: string;
  offset: number;
  size: number;
}

export interface Mp4ContainerInspection {
  valid: boolean;
  sizeBytes: number;
  hasFtyp: boolean;
  hasMoov: boolean;
  hasMdat: boolean;
  /** True when `moov` appears before `mdat` (fast-start progressive playback). */
  fastStart: boolean;
  majorBrand?: string;
  minorVersion?: number;
  compatibleBrands: string[];
  atoms: Mp4AtomInfo[];
  moovChildTypes: string[];
  trackCount: number;
  errors: string[];
}

function isPrintableFourCC(buf: Uint8Array, offset: number): boolean {
  for (let i = 0; i < 4; i++) {
    const byte = buf[offset + i];
    if (byte < 0x20 || byte > 0x7e) {
      return false;
    }
  }
  return true;
}

function readAscii4(buf: Uint8Array, offset: number): string {
  return String.fromCharCode(
    buf[offset],
    buf[offset + 1],
    buf[offset + 2],
    buf[offset + 3],
  );
}

function readUint32BE(buf: Uint8Array, offset: number): number {
  return (
    ((buf[offset] << 24) >>> 0) +
    ((buf[offset + 1] << 16) >>> 0) +
    ((buf[offset + 2] << 8) >>> 0) +
    (buf[offset + 3] >>> 0)
  );
}

function readUint64BE(buf: Uint8Array, offset: number): number {
  const hi = readUint32BE(buf, offset);
  const lo = readUint32BE(buf, offset + 4);
  return hi * 0x1_0000_0000 + lo;
}

function parseChildBoxes(buf: Uint8Array, start: number, end: number): string[] {
  const types: string[] = [];
  let offset = start;
  while (offset + 8 <= end) {
    const rawSize = readUint32BE(buf, offset);
    if (!isPrintableFourCC(buf, offset + 4)) {
      break;
    }
    const type = readAscii4(buf, offset + 4);
    let boxSize = rawSize;
    let headerSize = 8;
    if (rawSize === 1) {
      if (offset + 16 > end) {
        break;
      }
      boxSize = readUint64BE(buf, offset + 8);
      headerSize = 16;
    } else if (rawSize === 0) {
      boxSize = end - offset;
    }
    if (!Number.isSafeInteger(boxSize) || boxSize < headerSize || offset + boxSize > end) {
      break;
    }
    types.push(type);
    offset += boxSize;
  }
  return types;
}

/**
 * Inspect raw bytes of an MP4/ISO BMFF container in pure TypeScript without
 * requiring FFmpeg or ffprobe. Verifies box framing, `ftyp` header brand metadata,
 * `moov` presence, and `fastStart` (`moov` before `mdat`) layout.
 */
export function inspectMp4Container(buf: Uint8Array): Mp4ContainerInspection {
  const errors: string[] = [];
  const atoms: Mp4AtomInfo[] = [];
  const compatibleBrands: string[] = [];
  let moovChildTypes: string[] = [];
  let trackCount = 0;

  let hasFtyp = false;
  let hasMoov = false;
  let hasMdat = false;
  let ftypOffset = -1;
  let moovOffset = -1;
  let mdatOffset = -1;
  let majorBrand: string | undefined;
  let minorVersion: number | undefined;

  if (buf.byteLength === 0) {
    errors.push('Buffer is empty (0 bytes).');
    return {
      valid: false,
      sizeBytes: 0,
      hasFtyp: false,
      hasMoov: false,
      hasMdat: false,
      fastStart: false,
      compatibleBrands,
      atoms,
      moovChildTypes,
      trackCount,
      errors,
    };
  }

  if (buf.byteLength < 8) {
    errors.push(`Buffer too small (${buf.byteLength} bytes) to hold an ISO BMFF atom header.`);
    return {
      valid: false,
      sizeBytes: buf.byteLength,
      hasFtyp: false,
      hasMoov: false,
      hasMdat: false,
      fastStart: false,
      compatibleBrands,
      atoms,
      moovChildTypes,
      trackCount,
      errors,
    };
  }

  let offset = 0;
  while (offset < buf.byteLength) {
    const remaining = buf.byteLength - offset;
    if (remaining < 8) {
      errors.push(`Trailing truncated atom header at byte offset ${offset} (${remaining} bytes left).`);
      break;
    }

    const rawSize = readUint32BE(buf, offset);
    if (!isPrintableFourCC(buf, offset + 4)) {
      errors.push(`Non-printable ISO BMFF FourCC at byte offset ${offset}.`);
      break;
    }

    const type = readAscii4(buf, offset + 4);
    let boxSize = rawSize;
    let headerSize = 8;

    if (rawSize === 1) {
      if (remaining < 16) {
        errors.push(`Truncated 64-bit extended size header for "${type}" at byte offset ${offset}.`);
        break;
      }
      boxSize = readUint64BE(buf, offset + 8);
      headerSize = 16;
    } else if (rawSize === 0) {
      boxSize = remaining;
    }

    if (!Number.isSafeInteger(boxSize) || boxSize < headerSize) {
      errors.push(
        `Invalid box size ${boxSize} (< ${headerSize}) for "${type}" at byte offset ${offset}.`,
      );
      break;
    }

    if (offset + boxSize > buf.byteLength) {
      errors.push(
        `Truncated box "${type}" at byte offset ${offset}: declares ${boxSize} bytes, only ${remaining} bytes available.`,
      );
      break;
    }

    atoms.push({ type, offset, size: boxSize });

    if (type === 'ftyp') {
      hasFtyp = true;
      if (ftypOffset === -1) {
        ftypOffset = offset;
      }
      const payloadStart = offset + headerSize;
      const payloadLen = boxSize - headerSize;
      if (payloadLen < 8) {
        errors.push(`Invalid "ftyp" atom: payload is ${payloadLen} bytes (expected >= 8).`);
      } else {
        if (!isPrintableFourCC(buf, payloadStart)) {
          errors.push('Invalid "ftyp" major brand (non-printable ASCII).');
        } else {
          majorBrand = readAscii4(buf, payloadStart);
        }
        minorVersion = readUint32BE(buf, payloadStart + 4);
        for (let b = payloadStart + 8; b + 4 <= offset + boxSize; b += 4) {
          if (isPrintableFourCC(buf, b)) {
            compatibleBrands.push(readAscii4(buf, b));
          }
        }
      }
    } else if (type === 'moov') {
      hasMoov = true;
      if (moovOffset === -1) {
        moovOffset = offset;
      }
      const children = parseChildBoxes(buf, offset + headerSize, offset + boxSize);
      moovChildTypes = children;
      trackCount = children.filter((child) => child === 'trak').length;
    } else if (type === 'mdat') {
      hasMdat = true;
      if (mdatOffset === -1) {
        mdatOffset = offset;
      }
    }

    offset += boxSize;
  }

  if (!hasFtyp) {
    errors.push('Missing required "ftyp" file-type box.');
  } else if (atoms.length > 0 && atoms[0].type !== 'ftyp') {
    errors.push(`First top-level box is "${atoms[0].type}" instead of "ftyp".`);
  }

  if (!hasMoov) {
    errors.push('Missing required "moov" movie metadata box.');
  }

  const fastStart = hasMoov && (!hasMdat || moovOffset < mdatOffset);

  return {
    valid: errors.length === 0 && hasFtyp && hasMoov,
    sizeBytes: buf.byteLength,
    hasFtyp,
    hasMoov,
    hasMdat,
    fastStart,
    ...(majorBrand !== undefined ? { majorBrand } : {}),
    ...(minorVersion !== undefined ? { minorVersion } : {}),
    compatibleBrands,
    atoms,
    moovChildTypes,
    trackCount,
    errors,
  };
}

/**
 * Convenience helper to inspect an MP4 file on disk via `inspectMp4Container`.
 */
export async function inspectMp4File(filePath: string): Promise<Mp4ContainerInspection> {
  const bytes = await readFile(filePath);
  return inspectMp4Container(new Uint8Array(bytes.buffer, bytes.byteOffset, bytes.byteLength));
}

/* -------------------------------------------------------------------------- */
/* Optional FFmpeg & FFprobe Auto-Detection                                   */
/* -------------------------------------------------------------------------- */

export interface DetectFfmpegOptions {
  execRunner?: ExecRunner;
  env?: NodeJS.ProcessEnv;
  platform?: NodeJS.Platform;
}

export interface FfmpegToolsDetection {
  ffmpegAvailable: boolean;
  ffprobeAvailable: boolean;
  ffmpegPath?: string;
  ffprobePath?: string;
  ffmpegVersion?: string;
  ffprobeVersion?: string;
}

function parseFirstVersionLine(stdout: string, stderr: string): string | undefined {
  const combined = `${stdout}\n${stderr}`;
  const firstLine = combined
    .split(/\r?\n/)
    .map((l) => l.trim())
    .find((l) => l.length > 0);
  return firstLine || undefined;
}

async function resolveExecutableOnPath(
  binaryName: string,
  execRunner: ExecRunner,
  env: NodeJS.ProcessEnv,
  platform: NodeJS.Platform,
): Promise<string | undefined> {
  const lookupCmd = platform === 'win32' ? 'where' : 'which';
  try {
    const res = await execRunner(lookupCmd, [binaryName], { env, timeoutMs: 5000 });
    if (res.exitCode === 0) {
      const candidate = res.stdout
        .split(/\r?\n/)
        .map((l) => l.trim())
        .find((l) => l.length > 0);
      if (candidate) {
        return candidate;
      }
    }
  } catch {
    // Ignore lookup failure; direct version probe will still run
  }
  return undefined;
}

async function probeBinary(
  envVarName: 'FFMPEG_BIN' | 'FFPROBE_BIN',
  defaultName: 'ffmpeg' | 'ffprobe',
  execRunner: ExecRunner,
  env: NodeJS.ProcessEnv,
  platform: NodeJS.Platform,
): Promise<{ available: boolean; resolvedPath?: string; version?: string }> {
  const envOverride = env[envVarName]?.trim();
  const cmd = envOverride && envOverride.length > 0 ? envOverride : defaultName;

  try {
    const res = await execRunner(cmd, ['-version'], { env, timeoutMs: 5000 });
    if (res.exitCode !== 0) {
      return { available: false };
    }
    const resolvedPath =
      envOverride ||
      (await resolveExecutableOnPath(defaultName, execRunner, env, platform)) ||
      defaultName;
    return {
      available: true,
      resolvedPath,
      version: parseFirstVersionLine(res.stdout, res.stderr),
    };
  } catch {
    return { available: false };
  }
}

/**
 * Auto-detect optional `ffmpeg` and `ffprobe` binaries on `PATH` (or via
 * `FFMPEG_BIN` / `FFPROBE_BIN`). Never throws if absent.
 */
export async function detectFfmpegTools(
  options: DetectFfmpegOptions = {},
): Promise<FfmpegToolsDetection> {
  const execRunner = options.execRunner ?? defaultExecRunner;
  const env = options.env ?? process.env;
  const platform = options.platform ?? process.platform;

  const [ffmpeg, ffprobe] = await Promise.all([
    probeBinary('FFMPEG_BIN', 'ffmpeg', execRunner, env, platform),
    probeBinary('FFPROBE_BIN', 'ffprobe', execRunner, env, platform),
  ]);

  return {
    ffmpegAvailable: ffmpeg.available,
    ffprobeAvailable: ffprobe.available,
    ...(ffmpeg.resolvedPath ? { ffmpegPath: ffmpeg.resolvedPath } : {}),
    ...(ffprobe.resolvedPath ? { ffprobePath: ffprobe.resolvedPath } : {}),
    ...(ffmpeg.version ? { ffmpegVersion: ffmpeg.version } : {}),
    ...(ffprobe.version ? { ffprobeVersion: ffprobe.version } : {}),
  };
}

/* -------------------------------------------------------------------------- */
/* Optional FFmpeg PNG Sequence Encoder (`--encoder ffmpeg`)                  */
/* -------------------------------------------------------------------------- */

export interface FfmpegEncodeSequenceOptions {
  /** Directory containing sequential PNG frames. */
  inputDir: string;
  /** Optional explicit ordered frame filenames inside `inputDir`. */
  frameFiles?: readonly string[];
  /** Target MP4 output path. */
  outputPath: string;
  /** Target video frame rate (e.g. 20, 24, 30, 60). */
  fps: number;
  /** Optional target output width (preserves aspect ratio with letterbox/pillarbox). */
  width?: number;
  /** Optional target output height. */
  height?: number;
  /** Number of times to loop the sequence (default: 1). */
  loopCount?: number;
  /** H.264 CRF quality (0..51, lower = sharper, default: 18). */
  crf?: number;
  /** x264 encoding preset (default: 'medium'). */
  preset?: string;
  /** Optional external audio file path (WAV/MP3/AAC) to mux alongside video. */
  audioPath?: string;
  /** Explicit ffmpeg binary path override. */
  ffmpegBin?: string;
  /** Injectable process runner for testing. */
  execRunner?: ExecRunner;
  env?: NodeJS.ProcessEnv;
  platform?: NodeJS.Platform;
  signal?: AbortSignal;
}

export interface FfmpegEncodeSequenceResult {
  outputPath: string;
  frameCount: number;
  fps: number;
  sizeBytes: number;
  durationMs: number;
  container: Mp4ContainerInspection;
}

function escapeConcatPath(absPath: string): string {
  const posix = absPath.replace(/\\/g, '/');
  return `'${posix.replace(/'/g, "'\\''")}'`;
}

/**
 * Encode a folder of sequential PNGs directly to a fast-start H.264 MP4 using
 * locally installed `ffmpeg` (`--encoder ffmpeg`).
 */
export async function encodePngSequenceWithFfmpeg(
  options: FfmpegEncodeSequenceOptions,
): Promise<FfmpegEncodeSequenceResult> {
  const execRunner = options.execRunner ?? defaultExecRunner;
  const env = options.env ?? process.env;
  const platform = options.platform ?? process.platform;

  if (!Number.isFinite(options.fps) || options.fps <= 0) {
    throw new RangeError(`fps must be a positive finite number, received ${String(options.fps)}`);
  }

  let ffmpegBin = options.ffmpegBin;
  if (!ffmpegBin) {
    const detected = await detectFfmpegTools({ execRunner, env, platform });
    if (!detected.ffmpegAvailable || !detected.ffmpegPath) {
      throw new Error(
        'FFmpeg is not installed or not found on PATH. Install it via `winget install Gyan.FFmpeg` ' +
          'or use the default zero-dependency WebCodecs exporter (`--encoder webcodecs`).',
      );
    }
    ffmpegBin = detected.ffmpegPath;
  }

  const absInputDir = path.resolve(options.inputDir);
  const absOutputPath = path.resolve(options.outputPath);

  let orderedFrames: string[];
  if (options.frameFiles && options.frameFiles.length > 0) {
    orderedFrames = [...options.frameFiles];
  } else {
    const entries = await readdir(absInputDir);
    orderedFrames = entries
      .filter((name) => /\.(png|jpg|jpeg|webp)$/i.test(name))
      .sort((a, b) => a.localeCompare(b, undefined, { numeric: true }));
  }

  if (orderedFrames.length === 0) {
    throw new Error(`No image frames found in "${absInputDir}" for FFmpeg encoding.`);
  }

  const loopCount = Math.max(1, Math.round(options.loopCount ?? 1));
  const crf = options.crf ?? 18;
  const preset = options.preset ?? 'medium';
  const frameDurationSec = 1 / options.fps;

  await mkdir(path.dirname(absOutputPath), { recursive: true });

  const tempDir = path.join(os.tmpdir(), `frame-gen-ffmpeg-${Date.now()}-${Math.random().toString(16).slice(2)}`);
  await mkdir(tempDir, { recursive: true });
  const concatListPath = path.join(tempDir, 'frames.ffconcat');

  const lines: string[] = ['ffconcat version 1.0'];
  let totalFrameEntries = 0;
  for (let loop = 0; loop < loopCount; loop++) {
    for (const file of orderedFrames) {
      const absFrame = path.resolve(absInputDir, file);
      lines.push(`file ${escapeConcatPath(absFrame)}`);
      lines.push(`duration ${frameDurationSec.toFixed(6)}`);
      totalFrameEntries += 1;
    }
  }
  // FFmpeg concat demuxer requires repeating the final file entry so its duration is honored
  const lastFrameAbs = path.resolve(absInputDir, orderedFrames[orderedFrames.length - 1]);
  lines.push(`file ${escapeConcatPath(lastFrameAbs)}`);
  await writeFile(concatListPath, `${lines.join('\n')}\n`, 'utf8');

  const videoFilter =
    options.width && options.height
      ? `scale=${options.width}:${options.height}:force_original_aspect_ratio=decrease,pad=${options.width}:${options.height}:(ow-iw)/2:(oh-ih)/2:black,format=yuv420p`
      : 'scale=trunc(iw/2)*2:trunc(ih/2)*2,format=yuv420p';

  const args: string[] = [
    '-y',
    '-f',
    'concat',
    '-safe',
    '0',
    '-i',
    concatListPath,
  ];

  if (options.audioPath) {
    args.push('-i', path.resolve(options.audioPath));
  }

  args.push(
    '-vf',
    videoFilter,
    '-r',
    String(options.fps),
    '-c:v',
    'libx264',
    '-preset',
    preset,
    '-crf',
    String(crf),
    '-pix_fmt',
    'yuv420p',
    '-movflags',
    '+faststart',
  );

  if (options.audioPath) {
    args.push('-c:a', 'aac', '-b:a', '192k', '-shortest');
  } else {
    args.push('-an');
  }

  args.push(absOutputPath);

  try {
    const res = await execRunner(ffmpegBin, args, {
      env,
      signal: options.signal,
    });
    if (res.exitCode !== 0) {
      throw new Error(
        `FFmpeg exited with code ${res.exitCode}: ${(res.stderr || res.stdout).trim()}`,
      );
    }

    if (!existsSync(absOutputPath)) {
      throw new Error(`FFmpeg completed without writing expected output "${absOutputPath}".`);
    }

    const fileStats = await stat(absOutputPath);
    const container = await inspectMp4File(absOutputPath);

    return {
      outputPath: absOutputPath,
      frameCount: totalFrameEntries,
      fps: options.fps,
      sizeBytes: fileStats.size,
      durationMs: res.durationMs,
      container,
    };
  } finally {
    await rm(tempDir, { recursive: true, force: true }).catch(() => {});
  }
}

/* -------------------------------------------------------------------------- */
/* Optional FFprobe Deep Stream Verification                                  */
/* -------------------------------------------------------------------------- */

export interface FfprobeVideoStreamInfo {
  codecName: string;
  profile?: string;
  width: number;
  height: number;
  fps?: number;
  frameCount?: number;
  pixFmt?: string;
}

export interface FfprobeAudioStreamInfo {
  codecName: string;
  sampleRate?: number;
  channels?: number;
  bitRate?: number;
}

export interface FfprobeMediaResult {
  available: boolean;
  valid: boolean;
  filePath: string;
  formatName?: string;
  durationSec?: number;
  sizeBytes?: number;
  bitRate?: number;
  video?: FfprobeVideoStreamInfo;
  audio?: FfprobeAudioStreamInfo;
  error?: string;
}

function parseRationalFps(raw?: string): number | undefined {
  if (!raw || typeof raw !== 'string') {
    return undefined;
  }
  const parts = raw.split('/');
  if (parts.length === 2) {
    const num = Number(parts[0]);
    const den = Number(parts[1]);
    if (Number.isFinite(num) && Number.isFinite(den) && den > 0) {
      return num / den;
    }
    return undefined;
  }
  const parsed = Number(raw);
  return Number.isFinite(parsed) && parsed > 0 ? parsed : undefined;
}

/**
 * Run optional `ffprobe` on a media file to inspect exact codecs, dimensions,
 * frame rate, frame count, and audio streams. Never throws if `ffprobe` is absent.
 */
export async function probeMediaWithFfprobe(
  filePath: string,
  options: {
    ffprobeBin?: string;
    execRunner?: ExecRunner;
    env?: NodeJS.ProcessEnv;
    platform?: NodeJS.Platform;
  } = {},
): Promise<FfprobeMediaResult> {
  const execRunner = options.execRunner ?? defaultExecRunner;
  const env = options.env ?? process.env;
  const platform = options.platform ?? process.platform;
  const absPath = path.resolve(filePath);

  let ffprobeBin = options.ffprobeBin;
  if (!ffprobeBin) {
    const detected = await detectFfmpegTools({ execRunner, env, platform });
    if (!detected.ffprobeAvailable || !detected.ffprobePath) {
      return {
        available: false,
        valid: false,
        filePath: absPath,
        error: 'ffprobe is not installed on PATH.',
      };
    }
    ffprobeBin = detected.ffprobePath;
  }

  try {
    const res = await execRunner(
      ffprobeBin,
      ['-v', 'quiet', '-print_format', 'json', '-show_format', '-show_streams', absPath],
      { env, timeoutMs: 15_000 },
    );
    if (res.exitCode !== 0) {
      return {
        available: true,
        valid: false,
        filePath: absPath,
        error: (res.stderr || res.stdout || `ffprobe exited with code ${res.exitCode}`).trim(),
      };
    }

    const parsed = JSON.parse(res.stdout) as {
      format?: {
        format_name?: string;
        duration?: string;
        size?: string;
        bit_rate?: string;
      };
      streams?: Array<{
        codec_type?: string;
        codec_name?: string;
        profile?: string;
        width?: number;
        height?: number;
        avg_frame_rate?: string;
        r_frame_rate?: string;
        nb_frames?: string;
        pix_fmt?: string;
        sample_rate?: string;
        channels?: number;
        bit_rate?: string;
      }>;
    };

    const streams = Array.isArray(parsed.streams) ? parsed.streams : [];
    const rawVideo = streams.find((s) => s.codec_type === 'video');
    const rawAudio = streams.find((s) => s.codec_type === 'audio');

    const video: FfprobeVideoStreamInfo | undefined = rawVideo
      ? {
          codecName: rawVideo.codec_name ?? 'unknown',
          ...(rawVideo.profile ? { profile: rawVideo.profile } : {}),
          width: rawVideo.width ?? 0,
          height: rawVideo.height ?? 0,
          fps: parseRationalFps(rawVideo.avg_frame_rate) ?? parseRationalFps(rawVideo.r_frame_rate),
          frameCount:
            rawVideo.nb_frames && Number.isFinite(Number(rawVideo.nb_frames))
              ? Number(rawVideo.nb_frames)
              : undefined,
          ...(rawVideo.pix_fmt ? { pixFmt: rawVideo.pix_fmt } : {}),
        }
      : undefined;

    const audio: FfprobeAudioStreamInfo | undefined = rawAudio
      ? {
          codecName: rawAudio.codec_name ?? 'unknown',
          sampleRate:
            rawAudio.sample_rate && Number.isFinite(Number(rawAudio.sample_rate))
              ? Number(rawAudio.sample_rate)
              : undefined,
          channels: rawAudio.channels,
          bitRate:
            rawAudio.bit_rate && Number.isFinite(Number(rawAudio.bit_rate))
              ? Number(rawAudio.bit_rate)
              : undefined,
        }
      : undefined;

    const durationSec =
      parsed.format?.duration && Number.isFinite(Number(parsed.format.duration))
        ? Number(parsed.format.duration)
        : undefined;
    const sizeBytes =
      parsed.format?.size && Number.isFinite(Number(parsed.format.size))
        ? Number(parsed.format.size)
        : undefined;
    const bitRate =
      parsed.format?.bit_rate && Number.isFinite(Number(parsed.format.bit_rate))
        ? Number(parsed.format.bit_rate)
        : undefined;

    return {
      available: true,
      valid: Boolean(video && video.width > 0 && video.height > 0),
      filePath: absPath,
      formatName: parsed.format?.format_name,
      durationSec,
      sizeBytes,
      bitRate,
      ...(video ? { video } : {}),
      ...(audio ? { audio } : {}),
    };
  } catch (err) {
    return {
      available: true,
      valid: false,
      filePath: absPath,
      error: err instanceof Error ? err.message : String(err),
    };
  }
}
