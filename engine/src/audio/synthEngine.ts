import type {
  AudioTrackRole,
  ProceduralAudioTrack,
  ProceduralCueName,
} from '../core/types.js';
import { PROCEDURAL_CUE_NAMES } from '../core/schema.js';

/* -------------------------------------------------------------------------- */
/* Structural WebAudio Interfaces (Browser + Offline + Lightweight Mocks)     */
/* -------------------------------------------------------------------------- */

export interface AudioParamLike {
  value: number;
  setValueAtTime(value: number, startTime: number): unknown;
  linearRampToValueAtTime(value: number, endTime: number): unknown;
  exponentialRampToValueAtTime(value: number, endTime: number): unknown;
  setTargetAtTime?(target: number, startTime: number, timeConstant: number): unknown;
  cancelScheduledValues?(cancelTime: number): unknown;
}

export interface AudioNodeLike {
  connect(destinationNode: AudioNodeLike, output?: number, input?: number): unknown;
  connect(destinationParam: AudioParamLike, output?: number): void;
  disconnect?(): void;
}

export interface GainNodeLike extends AudioNodeLike {
  readonly gain: AudioParamLike;
}

export interface OscillatorNodeLike extends AudioNodeLike {
  type: OscillatorType;
  readonly frequency: AudioParamLike;
  readonly detune?: AudioParamLike;
  start(when?: number): void;
  stop(when?: number): void;
}

export interface BiquadFilterNodeLike extends AudioNodeLike {
  type: BiquadFilterType;
  readonly frequency: AudioParamLike;
  readonly Q: AudioParamLike;
  readonly gain?: AudioParamLike;
}

export interface AudioBufferLike {
  readonly sampleRate: number;
  readonly length: number;
  readonly duration: number;
  readonly numberOfChannels: number;
  getChannelData(channel: number): Float32Array;
}

export interface AudioBufferSourceNodeLike extends AudioNodeLike {
  buffer: AudioBufferLike | null;
  loop: boolean;
  loopStart?: number;
  loopEnd?: number;
  readonly playbackRate?: AudioParamLike;
  start(when?: number, offset?: number, duration?: number): void;
  stop(when?: number): void;
}

export interface WaveShaperNodeLike extends AudioNodeLike {
  curve: Float32Array<ArrayBuffer> | null;
  oversample?: OverSampleType;
}

export interface DynamicsCompressorNodeLike extends AudioNodeLike {
  readonly threshold?: AudioParamLike;
  readonly knee?: AudioParamLike;
  readonly ratio?: AudioParamLike;
  readonly attack?: AudioParamLike;
  readonly release?: AudioParamLike;
}

export interface WebAudioContextLike {
  readonly sampleRate: number;
  readonly currentTime: number;
  readonly destination: AudioNodeLike;
  createGain(): GainNodeLike;
  createOscillator(): OscillatorNodeLike;
  createBiquadFilter(): BiquadFilterNodeLike;
  createBuffer(
    numberOfChannels: number,
    length: number,
    sampleRate: number,
  ): AudioBufferLike;
  createBufferSource(): AudioBufferSourceNodeLike;
  createWaveShaper?(): WaveShaperNodeLike;
  createDynamicsCompressor?(): DynamicsCompressorNodeLike;
  decodeAudioData?(audioData: ArrayBuffer): Promise<AudioBufferLike>;
}

/* -------------------------------------------------------------------------- */
/* Public Types & Metadata                                                    */
/* -------------------------------------------------------------------------- */

export interface ClampedFadeDurations {
  fadeInSec: number;
  fadeOutSec: number;
  clamped: boolean;
}

export interface ProceduralCueScheduleOptions {
  cue: ProceduralCueName;
  /** AudioContext-local start timestamp in seconds (>= 0). */
  startSec: number;
  /** Synthesis duration in seconds (> 0). */
  durationSec: number;
  /** Linear gain multiplier (>= 0, default: cue defaultGain or 1.0). */
  gain?: number;
  /** Cue energy / brightness intensity in [0, 1] (default: 0.8). */
  intensity?: number;
  /** Fade-in duration in seconds (default: 0). */
  fadeInSec?: number;
  /** Fade-out duration in seconds (default: 0). */
  fadeOutSec?: number;
  /** Optional deterministic PRNG seed override. */
  seed?: number;
  /** Optional track id used to derive a stable per-track seed when `seed` is omitted. */
  trackId?: string;
}

export interface ScheduledAudioHandle {
  readonly cue?: ProceduralCueName;
  readonly trackId?: string;
  readonly startSec: number;
  readonly endSec: number;
  readonly durationSec: number;
  readonly fadeInSec: number;
  readonly fadeOutSec: number;
  readonly outputNode: GainNodeLike;
  readonly nodes: readonly AudioNodeLike[];
  stop(atTime?: number): void;
}

interface CueBuildContext {
  readonly audioCtx: WebAudioContextLike;
  readonly output: GainNodeLike;
  readonly startSec: number;
  readonly endSec: number;
  readonly durationSec: number;
  readonly intensity: number;
  readonly seed: number;
  readonly registerNode: <T extends AudioNodeLike>(node: T) => T;
  readonly registerStoppable: (node: { stop(when?: number): void }) => void;
  readonly getNoiseBuffer: (durationSec: number, salt: number, color?: 'white' | 'pink') => AudioBufferLike;
}

export interface ProceduralCueDefinition {
  readonly name: ProceduralCueName;
  readonly label: string;
  readonly defaultRole: AudioTrackRole;
  readonly defaultGain: number;
  readonly description: string;
  readonly build: (ctx: CueBuildContext) => void;
}

/* -------------------------------------------------------------------------- */
/* Deterministic PRNG, Noise Buffers & Envelope Math                          */
/* -------------------------------------------------------------------------- */

const EPSILON = 1e-6;
const MIN_EXP_GAIN = 1e-4;
const MIN_FREQ_HZ = 20;

/**
 * Deterministic 32-bit FNV-1a string hash for stable procedural seeds.
 */
export function hashCueSeed(input: string, salt = 0): number {
  let hash = (0x811c9dc5 ^ (salt >>> 0)) >>> 0;
  for (let i = 0; i < input.length; i++) {
    hash ^= input.charCodeAt(i);
    hash = Math.imul(hash, 0x01000193) >>> 0;
  }
  return hash >>> 0;
}

/**
 * Mulberry32 deterministic PRNG returning uniform floats in [0, 1).
 */
export function createSeededRandom(seed: number): () => number {
  let state = seed >>> 0;
  return () => {
    state = (state + 0x6d2b79f5) >>> 0;
    let t = Math.imul(state ^ (state >>> 15), 1 | state);
    t = (t + Math.imul(t ^ (t >>> 7), 61 | t)) ^ t;
    return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
  };
}

/**
 * Create a deterministic stereo (or mono) white or pink noise AudioBuffer.
 * Never uses `Math.random()` so offline renders and unit tests are 100% reproducible.
 */
export function createDeterministicNoiseBuffer(
  context: WebAudioContextLike,
  durationSec: number,
  seed = 1337,
  color: 'white' | 'pink' = 'white',
  channels = 2,
): AudioBufferLike {
  const sampleRate = Number.isFinite(context.sampleRate) && context.sampleRate > 0
    ? context.sampleRate
    : 48000;
  const safeDuration = Number.isFinite(durationSec) && durationSec > 0 ? durationSec : 0.1;
  const numChannels = Math.max(1, Math.floor(channels));
  const frameCount = Math.max(1, Math.ceil(safeDuration * sampleRate));
  const buffer = context.createBuffer(numChannels, frameCount, sampleRate);

  for (let ch = 0; ch < numChannels; ch++) {
    const channelData = buffer.getChannelData(ch);
    const rand = createSeededRandom((seed >>> 0) + ch * 0x9e3779b9);

    if (color === 'white') {
      for (let i = 0; i < frameCount; i++) {
        channelData[i] = rand() * 2 - 1;
      }
    } else {
      // Paul Kellet's pink noise filter approximation
      let b0 = 0;
      let b1 = 0;
      let b2 = 0;
      let b3 = 0;
      let b4 = 0;
      let b5 = 0;
      let b6 = 0;
      for (let i = 0; i < frameCount; i++) {
        const white = rand() * 2 - 1;
        b0 = 0.99886 * b0 + white * 0.0555179;
        b1 = 0.99332 * b1 + white * 0.0750759;
        b2 = 0.96900 * b2 + white * 0.1538520;
        b3 = 0.86650 * b3 + white * 0.3104856;
        b4 = 0.55000 * b4 + white * 0.5329522;
        b5 = -0.7616 * b5 - white * 0.0168980;
        const sample = (b0 + b1 + b2 + b3 + b4 + b5 + b6 + white * 0.5362) * 0.11;
        b6 = white * 0.115926;
        channelData[i] = Math.max(-1, Math.min(1, sample));
      }
    }
  }

  return buffer;
}

/**
 * Clamp `fadeInSec` and `fadeOutSec` so they are non-negative and their sum
 * never exceeds `durationSec`. When `fadeInSec + fadeOutSec > durationSec`,
 * both fades scale proportionally so their ratio is preserved and
 * `clampedFadeIn + clampedFadeOut <= durationSec`.
 */
export function clampFadeDurations(
  durationSec: number,
  fadeInSec = 0,
  fadeOutSec = 0,
): ClampedFadeDurations {
  const safeDur = Number.isFinite(durationSec) && durationSec > 0 ? durationSec : 0;
  const rawIn = Number.isFinite(fadeInSec) && fadeInSec > 0 ? fadeInSec : 0;
  const rawOut = Number.isFinite(fadeOutSec) && fadeOutSec > 0 ? fadeOutSec : 0;

  if (safeDur <= 0) {
    return {
      fadeInSec: 0,
      fadeOutSec: 0,
      clamped: rawIn > 0 || rawOut > 0,
    };
  }

  const totalFade = rawIn + rawOut;
  if (totalFade <= safeDur) {
    return {
      fadeInSec: rawIn,
      fadeOutSec: rawOut,
      clamped: false,
    };
  }

  const scale = safeDur / totalFade;
  const clampedIn = rawIn * scale;
  const clampedOut = Math.max(0, safeDur - clampedIn);
  return {
    fadeInSec: clampedIn,
    fadeOutSec: clampedOut,
    clamped: true,
  };
}

/**
 * Program a clean, monotonically ordered fade-in / sustain / fade-out envelope
 * onto an AudioParam. Automatically clamps overlapping fades via `clampFadeDurations`.
 */
export function applyFadeEnvelope(
  gainParam: AudioParamLike,
  startSec: number,
  durationSec: number,
  baseGain: number,
  fadeInSec = 0,
  fadeOutSec = 0,
): ClampedFadeDurations {
  const safeStart = Number.isFinite(startSec) ? Math.max(0, startSec) : 0;
  const safeDur = Number.isFinite(durationSec) && durationSec > 0 ? durationSec : 0;
  const safeGain = Number.isFinite(baseGain) && baseGain > 0 ? baseGain : 0;
  const clamped = clampFadeDurations(safeDur, fadeInSec, fadeOutSec);

  if (safeDur <= 0 || safeGain <= 0) {
    gainParam.setValueAtTime(0, safeStart);
    return clamped;
  }

  const endSec = safeStart + safeDur;
  const fadeInEnd = safeStart + clamped.fadeInSec;
  const fadeOutStart = Math.max(fadeInEnd, endSec - clamped.fadeOutSec);

  if (clamped.fadeInSec > 0) {
    gainParam.setValueAtTime(0, safeStart);
    gainParam.linearRampToValueAtTime(safeGain, fadeInEnd);
  } else {
    gainParam.setValueAtTime(safeGain, safeStart);
  }

  if (clamped.fadeOutSec > 0) {
    if (fadeOutStart > fadeInEnd + EPSILON) {
      gainParam.setValueAtTime(safeGain, fadeOutStart);
    }
    gainParam.linearRampToValueAtTime(0, endSec);
  }

  return clamped;
}

/* -------------------------------------------------------------------------- */
/* Internal Synthesis Helpers                                                 */
/* -------------------------------------------------------------------------- */

function clampUnit(value: number | undefined, fallback: number): number {
  if (typeof value !== 'number' || !Number.isFinite(value)) {
    return fallback;
  }
  return Math.max(0, Math.min(1, value));
}

function safeExpRamp(param: AudioParamLike, targetValue: number, endTime: number, minVal = MIN_EXP_GAIN): void {
  param.exponentialRampToValueAtTime(Math.max(minVal, targetValue), endTime);
}

function createSoftClipCurve(drive = 2.5, samples = 256): Float32Array<ArrayBuffer> {
  const curve = new Float32Array(samples);
  const k = Math.max(0.5, drive);
  for (let i = 0; i < samples; i++) {
    const x = (i * 2) / (samples - 1) - 1;
    curve[i] = Math.tanh(k * x) / Math.tanh(k);
  }
  return curve;
}

function connectWithOptionalShaper(
  ctx: CueBuildContext,
  source: AudioNodeLike,
  destination: AudioNodeLike,
  drive: number,
): void {
  if (typeof ctx.audioCtx.createWaveShaper === 'function') {
    const shaper = ctx.registerNode(ctx.audioCtx.createWaveShaper());
    shaper.curve = createSoftClipCurve(drive);
    if ('oversample' in shaper) {
      shaper.oversample = '2x';
    }
    source.connect(shaper);
    shaper.connect(destination);
  } else {
    source.connect(destination);
  }
}

function scheduleKick(
  ctx: CueBuildContext,
  destination: AudioNodeLike,
  time: number,
  level: number,
  startFreq = 135,
  endFreq = 42,
  decaySec = 0.19,
): void {
  const stopAt = Math.min(ctx.endSec, time + decaySec);
  if (stopAt <= time + 0.005) {
    return;
  }
  const osc = ctx.registerNode(ctx.audioCtx.createOscillator());
  const gain = ctx.registerNode(ctx.audioCtx.createGain());
  osc.type = 'sine';
  osc.frequency.setValueAtTime(Math.max(MIN_FREQ_HZ, startFreq), time);
  safeExpRamp(osc.frequency, Math.max(MIN_FREQ_HZ, endFreq), stopAt, MIN_FREQ_HZ);

  gain.gain.setValueAtTime(Math.max(MIN_EXP_GAIN, level), time);
  safeExpRamp(gain.gain, MIN_EXP_GAIN, stopAt);

  osc.connect(gain);
  gain.connect(destination);
  osc.start(time);
  osc.stop(stopAt);
  ctx.registerStoppable(osc);
}

function scheduleSnare(
  ctx: CueBuildContext,
  destination: AudioNodeLike,
  noiseBuffer: AudioBufferLike,
  time: number,
  level: number,
  decaySec = 0.22,
): void {
  const stopAt = Math.min(ctx.endSec, time + decaySec);
  if (stopAt <= time + 0.005) {
    return;
  }
  // Filtered noise burst (gated-80s snare character)
  const noise = ctx.registerNode(ctx.audioCtx.createBufferSource());
  noise.buffer = noiseBuffer;
  noise.loop = true;

  const filter = ctx.registerNode(ctx.audioCtx.createBiquadFilter());
  filter.type = 'bandpass';
  filter.frequency.setValueAtTime(1650, time);
  filter.Q.setValueAtTime(0.85, time);

  const noiseGain = ctx.registerNode(ctx.audioCtx.createGain());
  noiseGain.gain.setValueAtTime(Math.max(MIN_EXP_GAIN, level * 0.78), time);
  safeExpRamp(noiseGain.gain, MIN_EXP_GAIN, stopAt);

  noise.connect(filter);
  filter.connect(noiseGain);
  noiseGain.connect(destination);
  noise.start(time, 0, stopAt - time);
  ctx.registerStoppable(noise);

  // Snare body tone
  const bodyStop = Math.min(stopAt, time + 0.09);
  const body = ctx.registerNode(ctx.audioCtx.createOscillator());
  const bodyGain = ctx.registerNode(ctx.audioCtx.createGain());
  body.type = 'triangle';
  body.frequency.setValueAtTime(215, time);
  safeExpRamp(body.frequency, 118, bodyStop, MIN_FREQ_HZ);
  bodyGain.gain.setValueAtTime(Math.max(MIN_EXP_GAIN, level * 0.45), time);
  safeExpRamp(bodyGain.gain, MIN_EXP_GAIN, bodyStop);

  body.connect(bodyGain);
  bodyGain.connect(destination);
  body.start(time);
  body.stop(bodyStop);
  ctx.registerStoppable(body);
}

function scheduleHiHat(
  ctx: CueBuildContext,
  destination: AudioNodeLike,
  noiseBuffer: AudioBufferLike,
  time: number,
  level: number,
  decaySec = 0.055,
): void {
  const stopAt = Math.min(ctx.endSec, time + decaySec);
  if (stopAt <= time + 0.005) {
    return;
  }
  const src = ctx.registerNode(ctx.audioCtx.createBufferSource());
  src.buffer = noiseBuffer;
  src.loop = true;

  const hp = ctx.registerNode(ctx.audioCtx.createBiquadFilter());
  hp.type = 'highpass';
  hp.frequency.setValueAtTime(7200, time);
  hp.Q.setValueAtTime(0.7, time);

  const gain = ctx.registerNode(ctx.audioCtx.createGain());
  gain.gain.setValueAtTime(Math.max(MIN_EXP_GAIN, level), time);
  safeExpRamp(gain.gain, MIN_EXP_GAIN, stopAt);

  src.connect(hp);
  hp.connect(gain);
  gain.connect(destination);
  src.start(time, 0, stopAt - time);
  ctx.registerStoppable(src);
}

/* -------------------------------------------------------------------------- */
/* Procedural Cue Builders (All 9 Frozen ProceduralCueName Entries)           */
/* -------------------------------------------------------------------------- */

function buildMiamiSynthwaveBgm(ctx: CueBuildContext): void {
  const { audioCtx, output, startSec, endSec, durationSec, intensity } = ctx;
  const bpm = 112;
  const beatSec = 60 / bpm;
  const eighthSec = beatSec / 2;
  const barSec = beatSec * 4;

  // Classic Vice City progression: Am -> F -> C -> G
  const bassRootsHz = [55.0, 43.65, 65.41, 49.0]; // A1, F1, C2, G1
  const padChordsHz: readonly (readonly number[])[] = [
    [220.0, 261.63, 329.63], // Am
    [174.61, 220.0, 261.63], // F
    [196.0, 261.63, 329.63], // C (2nd inv for smooth voice leading)
    [196.0, 246.94, 293.66], // G
  ];
  const arpPatternsHz: readonly (readonly number[])[] = [
    [440.0, 523.25, 659.25, 523.25, 783.99, 659.25, 523.25, 440.0],
    [349.23, 440.0, 523.25, 440.0, 659.25, 523.25, 440.0, 349.23],
    [392.0, 523.25, 659.25, 523.25, 783.99, 659.25, 523.25, 392.0],
    [392.0, 493.88, 587.33, 493.88, 783.99, 587.33, 493.88, 392.0],
  ];

  // 1. Driving 8th-note retro analog bassline (single continuous osc + filter automation)
  const bassOsc = ctx.registerNode(audioCtx.createOscillator());
  const bassSub = ctx.registerNode(audioCtx.createOscillator());
  const bassFilter = ctx.registerNode(audioCtx.createBiquadFilter());
  const bassGain = ctx.registerNode(audioCtx.createGain());

  bassOsc.type = 'sawtooth';
  bassSub.type = 'sine';
  bassOsc.frequency.setValueAtTime(bassRootsHz[0], startSec);
  bassSub.frequency.setValueAtTime(bassRootsHz[0], startSec);
  bassFilter.type = 'lowpass';
  bassFilter.Q.setValueAtTime(3.2, startSec);
  bassFilter.frequency.setValueAtTime(220, startSec);
  bassGain.gain.setValueAtTime(0.28 + intensity * 0.08, startSec);

  const totalEighths = Math.ceil(durationSec / eighthSec);
  for (let step = 0; step < totalEighths; step++) {
    const t = startSec + step * eighthSec;
    if (t >= endSec - 0.005) {
      break;
    }
    const barIdx = Math.floor(step / 8) % bassRootsHz.length;
    const root = bassRootsHz[barIdx];
    const noteHz = step % 2 === 1 ? root * 2 : root;
    bassOsc.frequency.setValueAtTime(noteHz, t);
    bassSub.frequency.setValueAtTime(root, t);

    const pulseEnd = Math.min(endSec, t + eighthSec * 0.85);
    const peakCutoff = 480 + intensity * 720;
    bassFilter.frequency.setValueAtTime(peakCutoff, t);
    safeExpRamp(bassFilter.frequency, 150, pulseEnd, MIN_FREQ_HZ);
  }

  bassOsc.connect(bassFilter);
  bassSub.connect(bassFilter);
  bassFilter.connect(bassGain);
  bassGain.connect(output);
  bassOsc.start(startSec);
  bassSub.start(startSec);
  bassOsc.stop(endSec);
  bassSub.stop(endSec);
  ctx.registerStoppable(bassOsc);
  ctx.registerStoppable(bassSub);

  // 2. Warm detuned synthwave sunset pad (3 chord voices + soft LPF)
  const padFilter = ctx.registerNode(audioCtx.createBiquadFilter());
  const padGain = ctx.registerNode(audioCtx.createGain());
  padFilter.type = 'lowpass';
  padFilter.frequency.setValueAtTime(900 + intensity * 750, startSec);
  padFilter.Q.setValueAtTime(1.1, startSec);
  padGain.gain.setValueAtTime(0.085 + intensity * 0.04, startSec);
  padFilter.connect(padGain);
  padGain.connect(output);

  const totalBars = Math.ceil(durationSec / barSec);
  for (let voiceIdx = 0; voiceIdx < 3; voiceIdx++) {
    const oscA = ctx.registerNode(audioCtx.createOscillator());
    const oscB = ctx.registerNode(audioCtx.createOscillator());
    oscA.type = 'sawtooth';
    oscB.type = 'triangle';
    oscA.frequency.setValueAtTime(padChordsHz[0][voiceIdx], startSec);
    oscB.frequency.setValueAtTime(padChordsHz[0][voiceIdx] * 0.5, startSec);
    if (oscA.detune) {
      oscA.detune.setValueAtTime(-7 + voiceIdx * 3, startSec);
    }
    if (oscB.detune) {
      oscB.detune.setValueAtTime(7 - voiceIdx * 2, startSec);
    }

    for (let bar = 0; bar < totalBars; bar++) {
      const t = startSec + bar * barSec;
      if (t >= endSec - 0.005) {
        break;
      }
      const freq = padChordsHz[bar % padChordsHz.length][voiceIdx];
      oscA.frequency.setValueAtTime(freq, t);
      oscB.frequency.setValueAtTime(freq * 0.5, t);
    }

    oscA.connect(padFilter);
    oscB.connect(padFilter);
    oscA.start(startSec);
    oscB.start(startSec);
    oscA.stop(endSec);
    oscB.stop(endSec);
    ctx.registerStoppable(oscA);
    ctx.registerStoppable(oscB);
  }

  // 3. Shimmering 8th-note lead arpeggio
  const arpOsc = ctx.registerNode(audioCtx.createOscillator());
  const arpFilter = ctx.registerNode(audioCtx.createBiquadFilter());
  const arpGain = ctx.registerNode(audioCtx.createGain());
  arpOsc.type = 'square';
  arpOsc.frequency.setValueAtTime(arpPatternsHz[0][0], startSec);
  arpFilter.type = 'lowpass';
  arpFilter.frequency.setValueAtTime(1400 + intensity * 1200, startSec);
  arpFilter.Q.setValueAtTime(2.0, startSec);
  arpGain.gain.setValueAtTime(MIN_EXP_GAIN, startSec);

  for (let step = 0; step < totalEighths; step++) {
    const t = startSec + step * eighthSec;
    if (t >= endSec - 0.005) {
      break;
    }
    const barIdx = Math.floor(step / 8) % arpPatternsHz.length;
    const noteHz = arpPatternsHz[barIdx][step % 8];
    const decayEnd = Math.min(endSec, t + eighthSec * 0.78);
    arpOsc.frequency.setValueAtTime(noteHz, t);
    arpGain.gain.setValueAtTime(0.05 + intensity * 0.055, t);
    safeExpRamp(arpGain.gain, MIN_EXP_GAIN, decayEnd);
  }

  arpOsc.connect(arpFilter);
  arpFilter.connect(arpGain);
  arpGain.connect(output);
  arpOsc.start(startSec);
  arpOsc.stop(endSec);
  ctx.registerStoppable(arpOsc);

  // 4. 80s drum groove (kick on 1/3, gated snare on 2/4, 8th hats)
  const drumNoise = ctx.getNoiseBuffer(0.35, 101, 'white');
  const totalBeats = Math.ceil(durationSec / beatSec);
  for (let beat = 0; beat < totalBeats; beat++) {
    const t = startSec + beat * beatSec;
    if (t >= endSec - 0.01) {
      break;
    }
    if (beat % 2 === 0) {
      scheduleKick(ctx, output, t, 0.32 + intensity * 0.14);
    } else {
      scheduleSnare(ctx, output, drumNoise, t, 0.18 + intensity * 0.12);
    }
    scheduleHiHat(ctx, output, drumNoise, t, 0.04 + intensity * 0.035);
    const offbeat = t + eighthSec;
    if (offbeat < endSec - 0.01) {
      scheduleHiHat(ctx, output, drumNoise, offbeat, 0.055 + intensity * 0.04);
    }
  }
}

function buildChaseTensionBgm(ctx: CueBuildContext): void {
  const { audioCtx, output, startSec, endSec, durationSec, intensity } = ctx;
  const bpm = 136;
  const beatSec = 60 / bpm;
  const sixteenthSec = beatSec / 4;

  // Relentless D-Phrygian ostinato (D1, D1, Eb1, D1, F1, D1, C1, D1)
  const patternHz = [36.71, 36.71, 38.89, 36.71, 43.65, 36.71, 32.70, 36.71];

  const bassOsc = ctx.registerNode(audioCtx.createOscillator());
  const bassSub = ctx.registerNode(audioCtx.createOscillator());
  const bassFilter = ctx.registerNode(audioCtx.createBiquadFilter());
  const bassGain = ctx.registerNode(audioCtx.createGain());

  bassOsc.type = 'sawtooth';
  bassSub.type = 'triangle';
  bassOsc.frequency.setValueAtTime(patternHz[0] * 2, startSec);
  bassSub.frequency.setValueAtTime(patternHz[0], startSec);
  bassFilter.type = 'lowpass';
  bassFilter.Q.setValueAtTime(4.5, startSec);
  bassFilter.frequency.setValueAtTime(240, startSec);
  bassGain.gain.setValueAtTime(0.3 + intensity * 0.1, startSec);

  const totalSixteenths = Math.ceil(durationSec / sixteenthSec);
  for (let i = 0; i < totalSixteenths; i++) {
    const t = startSec + i * sixteenthSec;
    if (t >= endSec - 0.005) {
      break;
    }
    const noteHz = patternHz[Math.floor(i / 2) % patternHz.length];
    const accented = i % 4 === 0 || i % 4 === 3;
    bassOsc.frequency.setValueAtTime(noteHz * 2, t);
    bassSub.frequency.setValueAtTime(noteHz, t);

    const stepEnd = Math.min(endSec, t + sixteenthSec * 0.88);
    const cutoff = accented ? 780 + intensity * 900 : 380 + intensity * 420;
    bassFilter.frequency.setValueAtTime(cutoff, t);
    safeExpRamp(bassFilter.frequency, 130, stepEnd, MIN_FREQ_HZ);
  }

  bassOsc.connect(bassFilter);
  bassSub.connect(bassFilter);
  connectWithOptionalShaper(ctx, bassFilter, bassGain, 1.8 + intensity * 1.4);
  bassGain.connect(output);

  bassOsc.start(startSec);
  bassSub.start(startSec);
  bassOsc.stop(endSec);
  bassSub.stop(endSec);
  ctx.registerStoppable(bassOsc);
  ctx.registerStoppable(bassSub);

  // Tense minor-second high string cluster with pulsing LFO
  const tensionOsc1 = ctx.registerNode(audioCtx.createOscillator());
  const tensionOsc2 = ctx.registerNode(audioCtx.createOscillator());
  const tensionFilter = ctx.registerNode(audioCtx.createBiquadFilter());
  const tensionGain = ctx.registerNode(audioCtx.createGain());
  const lfo = ctx.registerNode(audioCtx.createOscillator());
  const lfoDepth = ctx.registerNode(audioCtx.createGain());

  tensionOsc1.type = 'sawtooth';
  tensionOsc2.type = 'sawtooth';
  tensionOsc1.frequency.setValueAtTime(293.66, startSec); // D4
  tensionOsc2.frequency.setValueAtTime(311.13, startSec); // Eb4 (Phrygian tension)
  tensionFilter.type = 'bandpass';
  tensionFilter.frequency.setValueAtTime(1100 + intensity * 700, startSec);
  tensionFilter.Q.setValueAtTime(2.4, startSec);

  const baseTensionLevel = 0.055 + intensity * 0.045;
  tensionGain.gain.setValueAtTime(baseTensionLevel, startSec);

  lfo.type = 'sine';
  lfo.frequency.setValueAtTime(bpm / 30, startSec); // 8th-note tremolo
  lfoDepth.gain.setValueAtTime(baseTensionLevel * 0.5, startSec);
  lfo.connect(lfoDepth);
  lfoDepth.connect(tensionGain.gain);

  tensionOsc1.connect(tensionFilter);
  tensionOsc2.connect(tensionFilter);
  tensionFilter.connect(tensionGain);
  tensionGain.connect(output);

  tensionOsc1.start(startSec);
  tensionOsc2.start(startSec);
  lfo.start(startSec);
  tensionOsc1.stop(endSec);
  tensionOsc2.stop(endSec);
  lfo.stop(endSec);
  ctx.registerStoppable(tensionOsc1);
  ctx.registerStoppable(tensionOsc2);
  ctx.registerStoppable(lfo);

  // Urgent pursuit drums
  const drumNoise = ctx.getNoiseBuffer(0.3, 202, 'white');
  const totalBeats = Math.ceil(durationSec / beatSec);
  for (let beat = 0; beat < totalBeats; beat++) {
    const t = startSec + beat * beatSec;
    if (t >= endSec - 0.01) {
      break;
    }
    scheduleKick(ctx, output, t, 0.34 + intensity * 0.14, 150, 38, 0.16);
    if (beat % 2 === 1) {
      scheduleSnare(ctx, output, drumNoise, t, 0.2 + intensity * 0.12, 0.18);
    }
    for (let sub = 0; sub < 4; sub++) {
      const ht = t + sub * sixteenthSec;
      if (ht < endSec - 0.01) {
        scheduleHiHat(ctx, output, drumNoise, ht, sub % 2 === 0 ? 0.045 : 0.025, 0.04);
      }
    }
  }
}

function buildV8EngineRev(ctx: CueBuildContext): void {
  const { audioCtx, output, startSec, endSec, durationSec, intensity } = ctx;

  // Cross-plane V8 harmonic stack (1x fundamental, 1.5x signature rumble, 2x exhaust roar)
  const ratios = [1.0, 1.5, 2.0];
  const types: OscillatorType[] = ['sawtooth', 'triangle', 'sawtooth'];
  const weights = [0.46, 0.32, 0.22];

  const engineBus = ctx.registerNode(audioCtx.createGain());
  const engineFilter = ctx.registerNode(audioCtx.createBiquadFilter());
  const engineOut = ctx.registerNode(audioCtx.createGain());

  engineBus.gain.setValueAtTime(0.65, startSec);
  engineFilter.type = 'lowpass';
  engineFilter.Q.setValueAtTime(2.6, startSec);
  engineOut.gain.setValueAtTime(0.45 + intensity * 0.2, startSec);

  // RPM trajectory: idle -> 1st gear rev -> shift dip -> 2nd gear pull -> coast
  const t1 = startSec + durationSec * 0.42;
  const tShift = startSec + durationSec * 0.5;
  const tPeak = startSec + durationSec * 0.82;

  const baseIdleHz = 48;
  const rev1Hz = 118 + intensity * 38;
  const shiftHz = 86 + intensity * 20;
  const rev2Hz = 148 + intensity * 52;
  const coastHz = 68 + intensity * 14;

  engineFilter.frequency.setValueAtTime(240, startSec);
  engineFilter.frequency.linearRampToValueAtTime(950 + intensity * 650, t1);
  engineFilter.frequency.linearRampToValueAtTime(620 + intensity * 350, tShift);
  engineFilter.frequency.linearRampToValueAtTime(1350 + intensity * 900, tPeak);
  engineFilter.frequency.linearRampToValueAtTime(340, endSec);

  for (let i = 0; i < ratios.length; i++) {
    const osc = ctx.registerNode(audioCtx.createOscillator());
    const voiceGain = ctx.registerNode(audioCtx.createGain());
    osc.type = types[i];
    voiceGain.gain.setValueAtTime(weights[i], startSec);

    const r = ratios[i];
    osc.frequency.setValueAtTime(baseIdleHz * r, startSec);
    osc.frequency.linearRampToValueAtTime(rev1Hz * r, t1);
    osc.frequency.linearRampToValueAtTime(shiftHz * r, tShift);
    osc.frequency.linearRampToValueAtTime(rev2Hz * r, tPeak);
    osc.frequency.linearRampToValueAtTime(coastHz * r, endSec);

    osc.connect(voiceGain);
    voiceGain.connect(engineBus);
    osc.start(startSec);
    osc.stop(endSec);
    ctx.registerStoppable(osc);
  }

  // Cylinder firing flutter LFO on filter for authentic muscular rumble
  const rumbleLfo = ctx.registerNode(audioCtx.createOscillator());
  const rumbleDepth = ctx.registerNode(audioCtx.createGain());
  rumbleLfo.type = 'sine';
  rumbleLfo.frequency.setValueAtTime(18, startSec);
  rumbleLfo.frequency.linearRampToValueAtTime(38, tPeak);
  rumbleLfo.frequency.linearRampToValueAtTime(20, endSec);
  rumbleDepth.gain.setValueAtTime(90 + intensity * 70, startSec);
  rumbleLfo.connect(rumbleDepth);
  rumbleDepth.connect(engineFilter.frequency);
  rumbleLfo.start(startSec);
  rumbleLfo.stop(endSec);
  ctx.registerStoppable(rumbleLfo);

  connectWithOptionalShaper(ctx, engineBus, engineFilter, 2.6 + intensity * 1.8);
  engineFilter.connect(engineOut);
  engineOut.connect(output);

  // Exhaust air / intake growl noise layer
  const exhaustNoise = ctx.registerNode(ctx.audioCtx.createBufferSource());
  exhaustNoise.buffer = ctx.getNoiseBuffer(Math.min(2.0, Math.max(0.5, durationSec)), 303, 'pink');
  exhaustNoise.loop = true;

  const exhaustBp = ctx.registerNode(audioCtx.createBiquadFilter());
  exhaustBp.type = 'bandpass';
  exhaustBp.Q.setValueAtTime(1.4, startSec);
  exhaustBp.frequency.setValueAtTime(320, startSec);
  exhaustBp.frequency.linearRampToValueAtTime(980, tPeak);
  exhaustBp.frequency.linearRampToValueAtTime(380, endSec);

  const exhaustGain = ctx.registerNode(audioCtx.createGain());
  exhaustGain.gain.setValueAtTime(0.08 + intensity * 0.08, startSec);
  exhaustGain.gain.linearRampToValueAtTime(0.2 + intensity * 0.14, tPeak);
  exhaustGain.gain.linearRampToValueAtTime(0.06, endSec);

  exhaustNoise.connect(exhaustBp);
  exhaustBp.connect(exhaustGain);
  exhaustGain.connect(output);
  exhaustNoise.start(startSec, 0, durationSec);
  ctx.registerStoppable(exhaustNoise);
}

function buildPoliceSiren(ctx: CueBuildContext): void {
  const { audioCtx, output, startSec, endSec, durationSec, intensity } = ctx;

  // Twin slightly detuned patrol siren horns through megaphone bandpass
  const hornA = ctx.registerNode(audioCtx.createOscillator());
  const hornB = ctx.registerNode(audioCtx.createOscillator());
  const hornFilter = ctx.registerNode(audioCtx.createBiquadFilter());
  const hornGain = ctx.registerNode(audioCtx.createGain());

  hornA.type = 'sawtooth';
  hornB.type = 'triangle';
  if (hornB.detune) {
    hornB.detune.setValueAtTime(9, startSec);
  }

  hornFilter.type = 'bandpass';
  hornFilter.frequency.setValueAtTime(1080, startSec);
  hornFilter.Q.setValueAtTime(1.8, startSec);
  hornGain.gain.setValueAtTime(0.24 + intensity * 0.14, startSec);

  const lowHz = 620;
  const highHz = 1380 + intensity * 160;

  // Switch between slow wail and urgent yelp cycles across cue duration
  hornA.frequency.setValueAtTime(lowHz, startSec);
  hornB.frequency.setValueAtTime(lowHz * 1.004, startSec);

  let cursor = startSec;
  let goingUp = true;
  while (cursor < endSec - 0.01) {
    const progress = (cursor - startSec) / Math.max(EPSILON, durationSec);
    const inYelpSection = intensity >= 0.6 && progress > 0.55 && durationSec >= 1.5;
    const halfCycleSec = inYelpSection ? 0.19 : 0.68;
    const nextTime = Math.min(endSec, cursor + halfCycleSec);
    const ratio = (nextTime - cursor) / halfCycleSec;
    const targetHz = goingUp
      ? lowHz + (highHz - lowHz) * ratio
      : highHz - (highHz - lowHz) * ratio;

    hornA.frequency.linearRampToValueAtTime(targetHz, nextTime);
    hornB.frequency.linearRampToValueAtTime(targetHz * 1.004, nextTime);
    cursor = nextTime;
    goingUp = !goingUp;
  }

  hornA.connect(hornFilter);
  hornB.connect(hornFilter);
  hornFilter.connect(hornGain);
  hornGain.connect(output);

  hornA.start(startSec);
  hornB.start(startSec);
  hornA.stop(endSec);
  hornB.stop(endSec);
  ctx.registerStoppable(hornA);
  ctx.registerStoppable(hornB);
}

function buildTireScreech(ctx: CueBuildContext): void {
  const { audioCtx, output, startSec, endSec, durationSec, intensity } = ctx;
  const noiseBuffer = ctx.getNoiseBuffer(Math.min(2.0, Math.max(0.4, durationSec)), 404, 'white');

  // Three narrow resonant tire-squeal formants driven by noise
  const formants = [
    { startHz: 2150, midHz: 2420, endHz: 1850, q: 12, gain: 0.26 },
    { startHz: 2880, midHz: 3180, endHz: 2520, q: 15, gain: 0.2 },
    { startHz: 3620, midHz: 3890, endHz: 3100, q: 16, gain: 0.12 },
  ];

  const tPeak = startSec + durationSec * 0.35;
  const tDrop = startSec + durationSec * 0.78;

  for (const formant of formants) {
    const src = ctx.registerNode(audioCtx.createBufferSource());
    src.buffer = noiseBuffer;
    src.loop = true;

    const bp = ctx.registerNode(audioCtx.createBiquadFilter());
    bp.type = 'bandpass';
    bp.Q.setValueAtTime(formant.q, startSec);
    bp.frequency.setValueAtTime(formant.startHz, startSec);
    bp.frequency.linearRampToValueAtTime(formant.midHz, tPeak);
    bp.frequency.linearRampToValueAtTime(formant.endHz, endSec);

    const g = ctx.registerNode(audioCtx.createGain());
    const peak = formant.gain * (0.65 + intensity * 0.5);
    g.gain.setValueAtTime(MIN_EXP_GAIN, startSec);
    g.gain.linearRampToValueAtTime(peak, Math.min(endSec, startSec + Math.min(0.06, durationSec * 0.2)));
    g.gain.setValueAtTime(peak * 0.85, Math.min(endSec, tDrop));
    g.gain.linearRampToValueAtTime(MIN_EXP_GAIN, endSec);

    src.connect(bp);
    bp.connect(g);
    g.connect(output);
    src.start(startSec, 0, durationSec);
    ctx.registerStoppable(src);
  }

  // FM-modulated rubber bite tone for gritty realism
  const carrier = ctx.registerNode(audioCtx.createOscillator());
  const mod = ctx.registerNode(audioCtx.createOscillator());
  const modDepth = ctx.registerNode(audioCtx.createGain());
  const toneGain = ctx.registerNode(audioCtx.createGain());

  carrier.type = 'triangle';
  carrier.frequency.setValueAtTime(2460, startSec);
  carrier.frequency.linearRampToValueAtTime(2680, tPeak);
  carrier.frequency.linearRampToValueAtTime(1920, endSec);

  mod.type = 'sine';
  mod.frequency.setValueAtTime(29, startSec);
  modDepth.gain.setValueAtTime(95 + intensity * 65, startSec);

  toneGain.gain.setValueAtTime(0.07 + intensity * 0.06, startSec);
  toneGain.gain.linearRampToValueAtTime(MIN_EXP_GAIN, endSec);

  mod.connect(modDepth);
  modDepth.connect(carrier.frequency);
  carrier.connect(toneGain);
  toneGain.connect(output);

  carrier.start(startSec);
  mod.start(startSec);
  carrier.stop(endSec);
  mod.stop(endSec);
  ctx.registerStoppable(carrier);
  ctx.registerStoppable(mod);
}

function buildWhooshCut(ctx: CueBuildContext): void {
  const { audioCtx, output, startSec, endSec, durationSec, intensity } = ctx;
  const tApex = startSec + durationSec * 0.45;

  // Swept bandpass air rush
  const noiseSrc = ctx.registerNode(audioCtx.createBufferSource());
  noiseSrc.buffer = ctx.getNoiseBuffer(Math.max(0.2, durationSec), 505, 'white');
  noiseSrc.loop = true;

  const bp = ctx.registerNode(audioCtx.createBiquadFilter());
  bp.type = 'bandpass';
  bp.Q.setValueAtTime(1.6, startSec);
  bp.frequency.setValueAtTime(190, startSec);
  safeExpRamp(bp.frequency, 2600 + intensity * 1400, tApex, MIN_FREQ_HZ);
  safeExpRamp(bp.frequency, 240, endSec, MIN_FREQ_HZ);

  const noiseGain = ctx.registerNode(audioCtx.createGain());
  noiseGain.gain.setValueAtTime(MIN_EXP_GAIN, startSec);
  noiseGain.gain.linearRampToValueAtTime(0.38 + intensity * 0.24, tApex);
  safeExpRamp(noiseGain.gain, MIN_EXP_GAIN, endSec);

  noiseSrc.connect(bp);
  bp.connect(noiseGain);
  noiseGain.connect(output);
  noiseSrc.start(startSec, 0, durationSec);
  ctx.registerStoppable(noiseSrc);

  // Low air-displacement chest thump
  const sub = ctx.registerNode(audioCtx.createOscillator());
  const subGain = ctx.registerNode(audioCtx.createGain());
  sub.type = 'sine';
  sub.frequency.setValueAtTime(155, startSec);
  safeExpRamp(sub.frequency, 48, endSec, MIN_FREQ_HZ);
  subGain.gain.setValueAtTime(MIN_EXP_GAIN, startSec);
  subGain.gain.linearRampToValueAtTime(0.22 + intensity * 0.12, tApex);
  safeExpRamp(subGain.gain, MIN_EXP_GAIN, endSec);

  sub.connect(subGain);
  subGain.connect(output);
  sub.start(startSec);
  sub.stop(endSec);
  ctx.registerStoppable(sub);
}

function buildBassDrop(ctx: CueBuildContext): void {
  const { audioCtx, output, startSec, endSec, durationSec, intensity } = ctx;
  const punchEnd = Math.min(endSec, startSec + Math.min(0.12, durationSec * 0.25));

  // Massive sub sine pitch dive
  const subOsc = ctx.registerNode(audioCtx.createOscillator());
  const subGain = ctx.registerNode(audioCtx.createGain());
  subOsc.type = 'sine';
  subOsc.frequency.setValueAtTime(125, startSec);
  safeExpRamp(subOsc.frequency, 52, punchEnd, MIN_FREQ_HZ);
  safeExpRamp(subOsc.frequency, 29, endSec, MIN_FREQ_HZ);

  subGain.gain.setValueAtTime(0.62 + intensity * 0.2, startSec);
  safeExpRamp(subGain.gain, MIN_EXP_GAIN, endSec);

  subOsc.connect(subGain);
  subGain.connect(output);
  subOsc.start(startSec);
  subOsc.stop(endSec);
  ctx.registerStoppable(subOsc);

  // Trailer braaam harmonic fifth through closing lowpass
  const brassA = ctx.registerNode(audioCtx.createOscillator());
  const brassB = ctx.registerNode(audioCtx.createOscillator());
  const brassFilter = ctx.registerNode(audioCtx.createBiquadFilter());
  const brassGain = ctx.registerNode(audioCtx.createGain());

  brassA.type = 'sawtooth';
  brassB.type = 'sawtooth';
  brassA.frequency.setValueAtTime(55.0, startSec);
  brassB.frequency.setValueAtTime(82.41, startSec);

  brassFilter.type = 'lowpass';
  brassFilter.Q.setValueAtTime(2.5, startSec);
  brassFilter.frequency.setValueAtTime(750 + intensity * 750, startSec);
  safeExpRamp(brassFilter.frequency, 110, endSec, MIN_FREQ_HZ);

  brassGain.gain.setValueAtTime(0.24 + intensity * 0.14, startSec);
  safeExpRamp(brassGain.gain, MIN_EXP_GAIN, endSec);

  brassA.connect(brassFilter);
  brassB.connect(brassFilter);
  connectWithOptionalShaper(ctx, brassFilter, brassGain, 2.2);
  brassGain.connect(output);

  brassA.start(startSec);
  brassB.start(startSec);
  brassA.stop(endSec);
  brassB.stop(endSec);
  ctx.registerStoppable(brassA);
  ctx.registerStoppable(brassB);

  // Brief impact transient crack
  const crackStop = Math.min(endSec, startSec + Math.min(0.15, durationSec));
  const crackSrc = ctx.registerNode(audioCtx.createBufferSource());
  crackSrc.buffer = ctx.getNoiseBuffer(0.2, 606, 'white');
  const crackLp = ctx.registerNode(audioCtx.createBiquadFilter());
  crackLp.type = 'lowpass';
  crackLp.frequency.setValueAtTime(1800, startSec);
  const crackGain = ctx.registerNode(audioCtx.createGain());
  crackGain.gain.setValueAtTime(0.28 + intensity * 0.15, startSec);
  safeExpRamp(crackGain.gain, MIN_EXP_GAIN, crackStop);

  crackSrc.connect(crackLp);
  crackLp.connect(crackGain);
  crackGain.connect(output);
  crackSrc.start(startSec, 0, crackStop - startSec);
  ctx.registerStoppable(crackSrc);
}

function buildCinematicDrone(ctx: CueBuildContext): void {
  const { audioCtx, output, startSec, endSec, durationSec, intensity } = ctx;

  // Deep atmospheric fifths drone (A1 + E2 + A2) with slow breathing filter
  const droneFilter = ctx.registerNode(audioCtx.createBiquadFilter());
  const droneGain = ctx.registerNode(audioCtx.createGain());
  droneFilter.type = 'lowpass';
  droneFilter.frequency.setValueAtTime(280 + intensity * 240, startSec);
  droneFilter.Q.setValueAtTime(1.5, startSec);
  droneGain.gain.setValueAtTime(0.28 + intensity * 0.12, startSec);

  const lfo = ctx.registerNode(audioCtx.createOscillator());
  const lfoDepth = ctx.registerNode(audioCtx.createGain());
  lfo.type = 'sine';
  lfo.frequency.setValueAtTime(0.22, startSec);
  lfoDepth.gain.setValueAtTime(110 + intensity * 120, startSec);
  lfo.connect(lfoDepth);
  lfoDepth.connect(droneFilter.frequency);
  lfo.start(startSec);
  lfo.stop(endSec);
  ctx.registerStoppable(lfo);

  const voices: ReadonlyArray<{ hz: number; type: OscillatorType; detune: number; level: number }> = [
    { hz: 55.0, type: 'sine', detune: 0, level: 0.45 },
    { hz: 55.0, type: 'sawtooth', detune: -6, level: 0.2 },
    { hz: 82.41, type: 'triangle', detune: 5, level: 0.22 },
    { hz: 110.0, type: 'sawtooth', detune: 9, level: 0.13 },
  ];

  for (const voice of voices) {
    const osc = ctx.registerNode(audioCtx.createOscillator());
    const vGain = ctx.registerNode(audioCtx.createGain());
    osc.type = voice.type;
    osc.frequency.setValueAtTime(voice.hz, startSec);
    if (osc.detune) {
      osc.detune.setValueAtTime(voice.detune, startSec);
    }
    vGain.gain.setValueAtTime(voice.level, startSec);
    osc.connect(vGain);
    vGain.connect(droneFilter);
    osc.start(startSec);
    osc.stop(endSec);
    ctx.registerStoppable(osc);
  }

  droneFilter.connect(droneGain);
  droneGain.connect(output);

  // Subtle pink-noise room air bed
  const airSrc = ctx.registerNode(audioCtx.createBufferSource());
  airSrc.buffer = ctx.getNoiseBuffer(Math.min(3.0, Math.max(0.5, durationSec)), 707, 'pink');
  airSrc.loop = true;

  const airLp = ctx.registerNode(audioCtx.createBiquadFilter());
  airLp.type = 'lowpass';
  airLp.frequency.setValueAtTime(420 + intensity * 260, startSec);
  const airGain = ctx.registerNode(audioCtx.createGain());
  airGain.gain.setValueAtTime(0.06 + intensity * 0.05, startSec);

  airSrc.connect(airLp);
  airLp.connect(airGain);
  airGain.connect(output);
  airSrc.start(startSec, 0, durationSec);
  ctx.registerStoppable(airSrc);
}

function buildAnimeImpact(ctx: CueBuildContext): void {
  const { audioCtx, output, startSec, endSec, durationSec, intensity } = ctx;

  // 1. Sub-bass impact punch
  const subOsc = ctx.registerNode(audioCtx.createOscillator());
  const subGain = ctx.registerNode(audioCtx.createGain());
  subOsc.type = 'sine';
  subOsc.frequency.setValueAtTime(240, startSec);
  safeExpRamp(subOsc.frequency, 36, Math.min(endSec, startSec + Math.min(0.28, durationSec)), MIN_FREQ_HZ);
  subGain.gain.setValueAtTime(0.58 + intensity * 0.22, startSec);
  safeExpRamp(subGain.gain, MIN_EXP_GAIN, endSec);

  subOsc.connect(subGain);
  subGain.connect(output);
  subOsc.start(startSec);
  subOsc.stop(endSec);
  ctx.registerStoppable(subOsc);

  // 2. Stylized FM metallic clash ring
  const clashEnd = Math.min(endSec, startSec + Math.min(0.45, durationSec));
  const carrier = ctx.registerNode(audioCtx.createOscillator());
  const mod = ctx.registerNode(audioCtx.createOscillator());
  const modGain = ctx.registerNode(audioCtx.createGain());
  const clashGain = ctx.registerNode(audioCtx.createGain());

  carrier.type = 'square';
  carrier.frequency.setValueAtTime(1680 + intensity * 420, startSec);
  safeExpRamp(carrier.frequency, 460, clashEnd, MIN_FREQ_HZ);

  mod.type = 'sine';
  mod.frequency.setValueAtTime(530, startSec);
  modGain.gain.setValueAtTime(840 + intensity * 360, startSec);
  safeExpRamp(modGain.gain, 20, clashEnd, 1);

  clashGain.gain.setValueAtTime(0.22 + intensity * 0.14, startSec);
  safeExpRamp(clashGain.gain, MIN_EXP_GAIN, clashEnd);

  mod.connect(modGain);
  modGain.connect(carrier.frequency);
  carrier.connect(clashGain);
  clashGain.connect(output);

  carrier.start(startSec);
  mod.start(startSec);
  carrier.stop(clashEnd);
  mod.stop(clashEnd);
  ctx.registerStoppable(carrier);
  ctx.registerStoppable(mod);

  // 3. Shockwave air-slash tail
  const slashSrc = ctx.registerNode(audioCtx.createBufferSource());
  slashSrc.buffer = ctx.getNoiseBuffer(Math.max(0.25, durationSec), 808, 'white');
  slashSrc.loop = true;

  const slashBp = ctx.registerNode(audioCtx.createBiquadFilter());
  slashBp.type = 'bandpass';
  slashBp.Q.setValueAtTime(2.2, startSec);
  slashBp.frequency.setValueAtTime(4200, startSec);
  safeExpRamp(slashBp.frequency, 320, endSec, MIN_FREQ_HZ);

  const slashGain = ctx.registerNode(audioCtx.createGain());
  slashGain.gain.setValueAtTime(0.32 + intensity * 0.18, startSec);
  safeExpRamp(slashGain.gain, MIN_EXP_GAIN, endSec);

  slashSrc.connect(slashBp);
  slashBp.connect(slashGain);
  slashGain.connect(output);
  slashSrc.start(startSec, 0, durationSec);
  ctx.registerStoppable(slashSrc);
}

/* -------------------------------------------------------------------------- */
/* Exhaustive Procedural Cue Registry                                         */
/* -------------------------------------------------------------------------- */

export const PROCEDURAL_CUE_REGISTRY: Readonly<Record<ProceduralCueName, ProceduralCueDefinition>> = {
  'miami-synthwave-bgm': {
    name: 'miami-synthwave-bgm',
    label: 'Miami Synthwave BGM',
    defaultRole: 'bgm',
    defaultGain: 0.7,
    description: '80s Vice City outrun bassline, lush analog pads, lead arpeggio, and gated drums.',
    build: buildMiamiSynthwaveBgm,
  },
  'chase-tension-bgm': {
    name: 'chase-tension-bgm',
    label: 'Chase Tension BGM',
    defaultRole: 'bgm',
    defaultGain: 0.72,
    description: 'High-tempo 136 BPM Phrygian pursuit ostinato, tremolo strings, and urgent percussion.',
    build: buildChaseTensionBgm,
  },
  'v8-engine-rev': {
    name: 'v8-engine-rev',
    label: 'V8 Engine Rev',
    defaultRole: 'sfx',
    defaultGain: 0.65,
    description: 'Cross-plane V8 muscle-car harmonic stack with gear-shift rev sweep and exhaust growl.',
    build: buildV8EngineRev,
  },
  'police-siren': {
    name: 'police-siren',
    label: 'Police Siren',
    defaultRole: 'sfx',
    defaultGain: 0.45,
    description: 'Dual-horn patrol wail and yelp siren filtered through a megaphone bandpass.',
    build: buildPoliceSiren,
  },
  'tire-screech': {
    name: 'tire-screech',
    label: 'Tire Screech',
    defaultRole: 'sfx',
    defaultGain: 0.5,
    description: 'Multi-formant resonant drift screech with FM rubber bite.',
    build: buildTireScreech,
  },
  'whoosh-cut': {
    name: 'whoosh-cut',
    label: 'Whoosh Cut',
    defaultRole: 'sfx',
    defaultGain: 0.6,
    description: 'Swept bandpass transition air swoosh with low-end displacement punch.',
    build: buildWhooshCut,
  },
  'bass-drop': {
    name: 'bass-drop',
    label: 'Bass Drop',
    defaultRole: 'sfx',
    defaultGain: 0.75,
    description: 'Sub-bass pitch dive layered with a cinematic brass fifth and transient crack.',
    build: buildBassDrop,
  },
  'cinematic-drone': {
    name: 'cinematic-drone',
    label: 'Cinematic Drone',
    defaultRole: 'bgm',
    defaultGain: 0.6,
    description: 'Slow-breathing atmospheric minor/fifth drone over lowpassed pink-noise air.',
    build: buildCinematicDrone,
  },
  'anime-impact': {
    name: 'anime-impact',
    label: 'Anime Impact',
    defaultRole: 'sfx',
    defaultGain: 0.7,
    description: 'High-energy stylized sub-kick, metallic FM ring clash, and shockwave air tail.',
    build: buildAnimeImpact,
  },
};

export function listProceduralCues(): readonly ProceduralCueName[] {
  return PROCEDURAL_CUE_NAMES;
}

export function isProceduralCueName(value: string): value is ProceduralCueName {
  return Object.prototype.hasOwnProperty.call(PROCEDURAL_CUE_REGISTRY, value);
}

export function getProceduralCueDefinition(cue: ProceduralCueName): ProceduralCueDefinition {
  if (!isProceduralCueName(cue)) {
    throw new Error(`Unknown procedural cue "${String(cue)}". Expected one of: ${PROCEDURAL_CUE_NAMES.join(', ')}`);
  }
  return PROCEDURAL_CUE_REGISTRY[cue];
}

/* -------------------------------------------------------------------------- */
/* Public Procedural Cue Scheduling Entry Points                              */
/* -------------------------------------------------------------------------- */

/**
 * Schedule any registered procedural WebAudio cue onto either a live `AudioContext`
 * or an `OfflineAudioContext` with deterministic noise and clean fade envelopes.
 */
export function scheduleProceduralCue(
  context: WebAudioContextLike,
  destination: AudioNodeLike,
  options: ProceduralCueScheduleOptions,
): ScheduledAudioHandle {
  const def = getProceduralCueDefinition(options.cue);
  const startSec = Number.isFinite(options.startSec) ? Math.max(0, options.startSec) : 0;
  const durationSec = Number.isFinite(options.durationSec) && options.durationSec > 0
    ? options.durationSec
    : 0;
  const endSec = startSec + durationSec;
  const gain = options.gain !== undefined && Number.isFinite(options.gain)
    ? Math.max(0, options.gain)
    : def.defaultGain;
  const intensity = clampUnit(options.intensity, 0.8);

  const outputNode = context.createGain();
  outputNode.connect(destination);

  const nodes: AudioNodeLike[] = [outputNode];
  const stoppables: Array<{ stop(when?: number): void }> = [];

  if (durationSec <= 0 || gain <= 0) {
    outputNode.gain.setValueAtTime(0, startSec);
    return {
      cue: options.cue,
      trackId: options.trackId,
      startSec,
      endSec: startSec,
      durationSec: 0,
      fadeInSec: 0,
      fadeOutSec: 0,
      outputNode,
      nodes,
      stop: () => {
        try {
          outputNode.disconnect?.();
        } catch {
          // ignore disconnect errors during teardown
        }
      },
    };
  }

  const clampedFades = applyFadeEnvelope(
    outputNode.gain,
    startSec,
    durationSec,
    gain,
    options.fadeInSec ?? 0,
    options.fadeOutSec ?? 0,
  );

  const baseSeed = options.seed !== undefined && Number.isFinite(options.seed)
    ? options.seed >>> 0
    : hashCueSeed(`${options.cue}:${options.trackId ?? ''}`, Math.round(startSec * 1000));

  const noiseCache = new Map<string, AudioBufferLike>();
  const buildCtx: CueBuildContext = {
    audioCtx: context,
    output: outputNode,
    startSec,
    endSec,
    durationSec,
    intensity,
    seed: baseSeed,
    registerNode: <T extends AudioNodeLike>(node: T): T => {
      nodes.push(node);
      return node;
    },
    registerStoppable: (node) => {
      stoppables.push(node);
    },
    getNoiseBuffer: (bufDurSec, salt, color = 'white') => {
      const key = `${color}:${salt}:${Math.ceil(bufDurSec * 100)}`;
      const existing = noiseCache.get(key);
      if (existing) {
        return existing;
      }
      const created = createDeterministicNoiseBuffer(
        context,
        bufDurSec,
        (baseSeed + salt) >>> 0,
        color,
      );
      noiseCache.set(key, created);
      return created;
    },
  };

  def.build(buildCtx);

  let stopped = false;
  return {
    cue: options.cue,
    trackId: options.trackId,
    startSec,
    endSec,
    durationSec,
    fadeInSec: clampedFades.fadeInSec,
    fadeOutSec: clampedFades.fadeOutSec,
    outputNode,
    nodes,
    stop: (atTime?: number) => {
      if (stopped) {
        return;
      }
      stopped = true;
      for (const s of stoppables) {
        try {
          s.stop(atTime);
        } catch {
          // WebAudio throws InvalidStateError if already stopped or finished
        }
      }
      for (const n of nodes) {
        try {
          n.disconnect?.();
        } catch {
          // ignore already-disconnected nodes
        }
      }
    },
  };
}

/**
 * Convenience helper to schedule a `ProceduralAudioTrack` from a `ProjectManifest`.
 */
export function scheduleProceduralTrack(
  context: WebAudioContextLike,
  destination: AudioNodeLike,
  track: ProceduralAudioTrack,
  timeOffsetSec = 0,
): ScheduledAudioHandle {
  return scheduleProceduralCue(context, destination, {
    cue: track.cue,
    startSec: Math.max(0, track.startSec + timeOffsetSec),
    durationSec: track.durationSec,
    gain: track.gain,
    intensity: track.intensity,
    fadeInSec: track.fadeInSec,
    fadeOutSec: track.fadeOutSec,
    trackId: track.id,
  });
}
