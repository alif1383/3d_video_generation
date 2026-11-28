import { describe, expect, it, vi } from 'vitest';
import { PROCEDURAL_CUE_NAMES, computeShotTimeline } from '../../src/core/schema.js';
import type {
  AudioTrack,
  ExternalAudioTrack,
  ProceduralAudioTrack,
  ProceduralCueName,
  ProjectManifest,
} from '../../src/core/types.js';
import {
  DEFAULT_DUCK_ATTACK_SEC,
  DEFAULT_DUCK_GAIN,
  DEFAULT_DUCK_RELEASE_SEC,
  PROCEDURAL_CUE_REGISTRY,
  StudioAudioMixer,
  applyDuckingEnvelope,
  applyFadeEnvelope,
  clampFadeDurations,
  computeDuckingEnvelopes,
  createDeterministicNoiseBuffer,
  evaluateDuckingEnvelopeAt,
  getProceduralCueDefinition,
  isProceduralCueName,
  listProceduralCues,
  scheduleProceduralCue,
  scheduleProceduralTrack,
  validateVoiceoverTiming,
  type AudioNodeLike,
  type AudioParamLike,
  type BiquadFilterNodeLike,
  type DynamicsCompressorNodeLike,
  type GainNodeLike,
  type LiveAudioContextLike,
  type OfflineAudioContextLike,
  type OscillatorNodeLike,
  type WaveShaperNodeLike,
  type WebAudioContextLike,
} from '../../src/audio/index.js';

/* -------------------------------------------------------------------------- */
/* Lightweight Strict WebAudio Mocks                                          */
/* -------------------------------------------------------------------------- */

interface ParamEvent {
  type: 'set' | 'linear' | 'exp' | 'target' | 'cancel';
  value: number;
  time: number;
  timeConstant?: number;
}

class MockAudioParam implements AudioParamLike {
  value: number;
  readonly events: ParamEvent[] = [];

  constructor(initialValue = 1) {
    this.value = initialValue;
  }

  setValueAtTime(value: number, startTime: number): this {
    if (!Number.isFinite(value) || !Number.isFinite(startTime) || startTime < 0) {
      throw new RangeError(`Invalid setValueAtTime(${value}, ${startTime})`);
    }
    this.events.push({ type: 'set', value, time: startTime });
    return this;
  }

  linearRampToValueAtTime(value: number, endTime: number): this {
    if (!Number.isFinite(value) || !Number.isFinite(endTime) || endTime < 0) {
      throw new RangeError(`Invalid linearRampToValueAtTime(${value}, ${endTime})`);
    }
    this.events.push({ type: 'linear', value, time: endTime });
    return this;
  }

  exponentialRampToValueAtTime(value: number, endTime: number): this {
    // Enforce WebAudio spec: exponential ramps MUST target strictly positive values
    if (!Number.isFinite(value) || value <= 0 || !Number.isFinite(endTime) || endTime < 0) {
      throw new RangeError(`Invalid exponentialRampToValueAtTime(${value}, ${endTime})`);
    }
    this.events.push({ type: 'exp', value, time: endTime });
    return this;
  }

  setTargetAtTime(target: number, startTime: number, timeConstant: number): this {
    this.events.push({ type: 'target', value: target, time: startTime, timeConstant });
    return this;
  }

  cancelScheduledValues(cancelTime: number): this {
    this.events.push({ type: 'cancel', value: 0, time: cancelTime });
    return this;
  }
}

class MockAudioNode implements AudioNodeLike {
  readonly connections: Array<AudioNodeLike | AudioParamLike> = [];
  disconnected = false;

  connect(destinationNode: AudioNodeLike, output?: number, input?: number): AudioNodeLike;
  connect(destinationParam: AudioParamLike, output?: number): void;
  connect(destination: AudioNodeLike | AudioParamLike): AudioNodeLike | void {
    this.connections.push(destination);
    if ('connect' in destination) {
      return destination;
    }
  }

  disconnect(): void {
    this.disconnected = true;
  }
}

class MockGainNode extends MockAudioNode implements GainNodeLike {
  readonly gain = new MockAudioParam(1);
}

class MockOscillatorNode extends MockAudioNode implements OscillatorNodeLike {
  type: OscillatorType = 'sine';
  readonly frequency = new MockAudioParam(440);
  readonly detune = new MockAudioParam(0);
  startedAt: number | undefined;
  stoppedAt: number | undefined;
  stopCallCount = 0;

  start(when = 0): void {
    if (!Number.isFinite(when) || when < 0) {
      throw new RangeError(`Invalid oscillator.start(${when})`);
    }
    this.startedAt = when;
  }

  stop(when = 0): void {
    if (when !== undefined && (!Number.isFinite(when) || when < 0)) {
      throw new RangeError(`Invalid oscillator.stop(${when})`);
    }
    this.stopCallCount += 1;
    this.stoppedAt = when;
  }
}

class MockBiquadFilterNode extends MockAudioNode implements BiquadFilterNodeLike {
  type: BiquadFilterType = 'lowpass';
  readonly frequency = new MockAudioParam(350);
  readonly Q = new MockAudioParam(1);
  readonly gain = new MockAudioParam(0);
}

class MockWaveShaperNode extends MockAudioNode implements WaveShaperNodeLike {
  curve: Float32Array<ArrayBuffer> | null = null;
  oversample: OverSampleType = 'none';
}

class MockDynamicsCompressorNode extends MockAudioNode implements DynamicsCompressorNodeLike {
  readonly threshold = new MockAudioParam(-24);
  readonly knee = new MockAudioParam(30);
  readonly ratio = new MockAudioParam(12);
  readonly attack = new MockAudioParam(0.003);
  readonly release = new MockAudioParam(0.25);
}

class MockAudioBuffer implements AudioBuffer {
  readonly sampleRate: number;
  readonly length: number;
  readonly duration: number;
  readonly numberOfChannels: number;
  private readonly channels: Float32Array<ArrayBuffer>[];

  constructor(numberOfChannels: number, length: number, sampleRate: number) {
    this.numberOfChannels = numberOfChannels;
    this.length = length;
    this.sampleRate = sampleRate;
    this.duration = length / sampleRate;
    this.channels = Array.from({ length: numberOfChannels }, () => new Float32Array(length));
  }

  getChannelData(channel: number): Float32Array<ArrayBuffer> {
    if (channel < 0 || channel >= this.numberOfChannels) {
      throw new RangeError(`Channel ${channel} out of range`);
    }
    return this.channels[channel];
  }

  copyFromChannel(destination: Float32Array, channelNumber: number, bufferOffset = 0): void {
    const src = this.getChannelData(channelNumber);
    destination.set(src.subarray(bufferOffset, bufferOffset + destination.length));
  }

  copyToChannel(source: Float32Array, channelNumber: number, bufferOffset = 0): void {
    const dst = this.getChannelData(channelNumber);
    dst.set(source, bufferOffset);
  }
}

class MockAudioBufferSourceNode extends MockAudioNode {
  buffer: AudioBuffer | null = null;
  loop = false;
  loopStart = 0;
  loopEnd = 0;
  readonly playbackRate = new MockAudioParam(1);
  startCall: { when: number; offset?: number; duration?: number } | undefined;
  stopCallCount = 0;

  start(when = 0, offset?: number, duration?: number): void {
    if (!Number.isFinite(when) || when < 0) {
      throw new RangeError(`Invalid bufferSource.start(${when})`);
    }
    if (offset !== undefined && (!Number.isFinite(offset) || offset < 0)) {
      throw new RangeError(`Invalid bufferSource.start offset=${offset}`);
    }
    if (duration !== undefined && (!Number.isFinite(duration) || duration <= 0)) {
      throw new RangeError(`Invalid bufferSource.start duration=${duration}`);
    }
    this.startCall = { when, offset, duration };
  }

  stop(): void {
    this.stopCallCount += 1;
  }
}

class MockAudioContext implements LiveAudioContextLike {
  readonly sampleRate: number;
  currentTime = 0;
  state: AudioContextState = 'suspended';
  readonly destination = new MockAudioNode();

  readonly gains: MockGainNode[] = [];
  readonly oscillators: MockOscillatorNode[] = [];
  readonly filters: MockBiquadFilterNode[] = [];
  readonly bufferSources: MockAudioBufferSourceNode[] = [];
  readonly waveShapers: MockWaveShaperNode[] = [];
  readonly compressors: MockDynamicsCompressorNode[] = [];
  readonly buffers: MockAudioBuffer[] = [];

  resumeCount = 0;
  closeCount = 0;
  decodeCallCount = 0;
  decodedDurationSec = 1.5;

  constructor(sampleRate = 48000) {
    this.sampleRate = sampleRate;
  }

  createGain(): MockGainNode {
    const node = new MockGainNode();
    this.gains.push(node);
    return node;
  }

  createOscillator(): MockOscillatorNode {
    const node = new MockOscillatorNode();
    this.oscillators.push(node);
    return node;
  }

  createBiquadFilter(): MockBiquadFilterNode {
    const node = new MockBiquadFilterNode();
    this.filters.push(node);
    return node;
  }

  createBuffer(numberOfChannels: number, length: number, sampleRate: number): MockAudioBuffer {
    const buf = new MockAudioBuffer(numberOfChannels, length, sampleRate);
    this.buffers.push(buf);
    return buf;
  }

  createBufferSource(): MockAudioBufferSourceNode {
    const node = new MockAudioBufferSourceNode();
    this.bufferSources.push(node);
    return node;
  }

  createWaveShaper(): MockWaveShaperNode {
    const node = new MockWaveShaperNode();
    this.waveShapers.push(node);
    return node;
  }

  createDynamicsCompressor(): MockDynamicsCompressorNode {
    const node = new MockDynamicsCompressorNode();
    this.compressors.push(node);
    return node;
  }

  async decodeAudioData(audioData: ArrayBuffer): Promise<MockAudioBuffer> {
    this.decodeCallCount += 1;
    // Allow tests to encode custom duration in first Float32 or fall back to decodedDurationSec
    let duration = this.decodedDurationSec;
    if (audioData.byteLength >= 4) {
      const candidate = new DataView(audioData).getFloat32(0, true);
      if (Number.isFinite(candidate) && candidate > 0 && candidate < 3600) {
        duration = candidate;
      }
    }
    const frames = Math.max(1, Math.round(duration * this.sampleRate));
    return new MockAudioBuffer(2, frames, this.sampleRate);
  }

  async resume(): Promise<void> {
    this.resumeCount += 1;
    this.state = 'running';
  }

  async close(): Promise<void> {
    this.closeCount += 1;
    this.state = 'closed';
  }
}

class MockOfflineAudioContext extends MockAudioContext implements OfflineAudioContextLike {
  readonly numberOfChannels: number;
  readonly length: number;
  renderCallCount = 0;

  constructor(numberOfChannels: number, length: number, sampleRate: number) {
    super(sampleRate);
    this.numberOfChannels = numberOfChannels;
    this.length = length;
    this.state = 'running';
  }

  async startRendering(): Promise<AudioBuffer> {
    this.renderCallCount += 1;
    return new MockAudioBuffer(this.numberOfChannels, this.length, this.sampleRate);
  }
}

function encodeDurationBytes(durationSec: number): ArrayBuffer {
  const buf = new ArrayBuffer(8);
  new DataView(buf).setFloat32(0, durationSec, true);
  return buf;
}

function makeSampleManifest(): ProjectManifest {
  return {
    version: 1,
    id: 'vice-sunset-chase',
    title: 'Vice Sunset Chase',
    width: 1280,
    height: 720,
    fps: 30,
    shots: [
      {
        id: 'intro_card',
        type: 'title_card',
        durationSec: 2.0,
        title: 'VICE SUNSET CHASE',
        transitionOut: { type: 'crossfade', durationSec: 0.4 },
      },
      {
        id: 'duo_establish',
        type: 'parallax_still',
        src: 'assets/duo.jpg',
        durationSec: 4.0,
      },
      {
        id: 'bridge_chase',
        type: 'contact_sheet',
        src: 'assets/bridge.jpg',
        grid: { cols: 3, rows: 3 },
        sourceFps: 2,
        durationSec: 4.0,
      },
    ],
  };
}

/* -------------------------------------------------------------------------- */
/* Compile-Time Assignability Guard for Real Browser WebAudio Types           */
/* -------------------------------------------------------------------------- */

function _assertBrowserWebAudioCompatibility(
  liveCtx: AudioContext,
  offlineCtx: OfflineAudioContext,
  baseCtx: BaseAudioContext,
): void {
  const _asWeb1: WebAudioContextLike = liveCtx;
  const _asWeb2: WebAudioContextLike = offlineCtx;
  const _asWeb3: WebAudioContextLike = baseCtx;
  const _asLive: LiveAudioContextLike = liveCtx;
  const _asOffline: OfflineAudioContextLike = offlineCtx;
  void _asWeb1;
  void _asWeb2;
  void _asWeb3;
  void _asLive;
  void _asOffline;
}
void _assertBrowserWebAudioCompatibility;

/* -------------------------------------------------------------------------- */
/* 1. Procedural Cue Registry & Synth Engine Tests                            */
/* -------------------------------------------------------------------------- */

describe('synthEngine — procedural cue registry & deterministic synthesis', () => {
  it('registers every ProceduralCueName from src/core/schema.ts', () => {
    const listed = listProceduralCues();
    expect(listed).toEqual(PROCEDURAL_CUE_NAMES);
    expect(Object.keys(PROCEDURAL_CUE_REGISTRY).sort()).toEqual([...PROCEDURAL_CUE_NAMES].sort());

    for (const cueName of PROCEDURAL_CUE_NAMES) {
      expect(isProceduralCueName(cueName)).toBe(true);
      const def = getProceduralCueDefinition(cueName);
      expect(def.name).toBe(cueName);
      expect(def.label.length).toBeGreaterThan(0);
      expect(def.defaultGain).toBeGreaterThan(0);
      expect(typeof def.build).toBe('function');
    }
    expect(isProceduralCueName('non-existent-cue')).toBe(false);
  });

  it('schedules every ProceduralCueName cleanly on both live AudioContext and OfflineAudioContext', () => {
    for (const cue of PROCEDURAL_CUE_NAMES) {
      const liveCtx = new MockAudioContext(48000);
      const offlineCtx = new MockOfflineAudioContext(2, 48000 * 4, 48000);

      for (const ctx of [liveCtx, offlineCtx]) {
        const startSec = 0.5;
        const durationSec = 2.5;
        const endSec = startSec + durationSec;

        const handle = scheduleProceduralCue(ctx, ctx.destination, {
          cue,
          startSec,
          durationSec,
          gain: 0.75,
          intensity: 0.85,
          fadeInSec: 0.15,
          fadeOutSec: 0.25,
          trackId: `test_${cue}`,
        });

        expect(handle.cue).toBe(cue);
        expect(handle.startSec).toBeCloseTo(startSec, 6);
        expect(handle.endSec).toBeCloseTo(endSec, 6);
        expect(handle.durationSec).toBeCloseTo(durationSec, 6);
        expect(handle.nodes.length).toBeGreaterThan(1);
        expect(ctx.oscillators.length + ctx.bufferSources.length).toBeGreaterThan(0);

        // Every oscillator must start >= startSec and stop <= endSec with start < stop
        for (const osc of ctx.oscillators) {
          expect(osc.startedAt).toBeDefined();
          expect(osc.stoppedAt).toBeDefined();
          expect(osc.startedAt!).toBeGreaterThanOrEqual(startSec - 1e-6);
          expect(osc.stoppedAt!).toBeLessThanOrEqual(endSec + 1e-6);
          expect(osc.stoppedAt!).toBeGreaterThan(osc.startedAt!);
        }

        // Every noise/buffer source must start within [startSec, endSec) and not exceed endSec
        for (const src of ctx.bufferSources) {
          expect(src.buffer).not.toBeNull();
          expect(src.startCall).toBeDefined();
          expect(src.startCall!.when).toBeGreaterThanOrEqual(startSec - 1e-6);
          expect(src.startCall!.when).toBeLessThan(endSec);
          if (src.startCall!.duration !== undefined) {
            expect(src.startCall!.when + src.startCall!.duration).toBeLessThanOrEqual(endSec + 1e-5);
          }
        }

        // Stop handle is safe and idempotent
        handle.stop();
        handle.stop();
        expect((handle.outputNode as MockGainNode).disconnected).toBe(true);
      }
    }
  });

  it('handles very short durations and zero-duration cues without throwing', () => {
    for (const cue of PROCEDURAL_CUE_NAMES) {
      const ctx = new MockAudioContext(44100);
      const shortHandle = scheduleProceduralCue(ctx, ctx.destination, {
        cue,
        startSec: 0.1,
        durationSec: 0.04,
        intensity: 1,
      });
      expect(shortHandle.durationSec).toBeCloseTo(0.04, 6);

      const zeroHandle = scheduleProceduralCue(ctx, ctx.destination, {
        cue,
        startSec: 1.0,
        durationSec: 0,
      });
      expect(zeroHandle.durationSec).toBe(0);
      zeroHandle.stop();
    }
  });

  it('throws a clear error on unknown procedural cue names', () => {
    const ctx = new MockAudioContext();
    expect(() =>
      scheduleProceduralCue(ctx, ctx.destination, {
        cue: 'invalid-cue' as ProceduralCueName,
        startSec: 0,
        durationSec: 1,
      }),
    ).toThrow(/Unknown procedural cue/);
  });

  it('generates deterministic, stereo-decorrelated, bounded white and pink noise buffers', () => {
    const ctxA = new MockAudioContext(48000);
    const ctxB = new MockAudioContext(48000);

    const whiteA = createDeterministicNoiseBuffer(ctxA, 0.05, 4242, 'white', 2);
    const whiteB = createDeterministicNoiseBuffer(ctxB, 0.05, 4242, 'white', 2);
    const whiteC = createDeterministicNoiseBuffer(ctxB, 0.05, 9999, 'white', 2);

    expect(whiteA.numberOfChannels).toBe(2);
    expect(whiteA.length).toBe(Math.ceil(0.05 * 48000));
    expect(Array.from(whiteA.getChannelData(0))).toEqual(Array.from(whiteB.getChannelData(0)));
    expect(Array.from(whiteA.getChannelData(1))).toEqual(Array.from(whiteB.getChannelData(1)));
    // L and R channels should be decorrelated
    expect(Array.from(whiteA.getChannelData(0))).not.toEqual(Array.from(whiteA.getChannelData(1)));
    // Different seeds produce different audio
    expect(Array.from(whiteA.getChannelData(0))).not.toEqual(Array.from(whiteC.getChannelData(0)));

    const pink = createDeterministicNoiseBuffer(ctxA, 0.05, 4242, 'pink', 2);
    for (let ch = 0; ch < 2; ch++) {
      const data = pink.getChannelData(ch);
      for (let i = 0; i < data.length; i++) {
        expect(data[i]).toBeGreaterThanOrEqual(-1);
        expect(data[i]).toBeLessThanOrEqual(1);
      }
    }
  });

  it('schedules a ProceduralAudioTrack via scheduleProceduralTrack with time offset', () => {
    const ctx = new MockAudioContext();
    const track: ProceduralAudioTrack = {
      id: 'sfx_whoosh',
      type: 'procedural',
      role: 'sfx',
      cue: 'whoosh-cut',
      startSec: 2.0,
      durationSec: 0.6,
      gain: 0.5,
      intensity: 0.9,
      fadeInSec: 0.05,
      fadeOutSec: 0.1,
    };

    const handle = scheduleProceduralTrack(ctx, ctx.destination, track, 1.5);
    expect(handle.trackId).toBe('sfx_whoosh');
    expect(handle.startSec).toBeCloseTo(3.5, 6);
    expect(handle.endSec).toBeCloseTo(4.1, 6);
  });
});

/* -------------------------------------------------------------------------- */
/* 2. Fade-In / Fade-Out Clamping Tests                                       */
/* -------------------------------------------------------------------------- */

describe('clampFadeDurations & applyFadeEnvelope', () => {
  it('preserves fades when fadeInSec + fadeOutSec <= durationSec', () => {
    const res = clampFadeDurations(4.0, 0.5, 1.0);
    expect(res).toEqual({ fadeInSec: 0.5, fadeOutSec: 1.0, clamped: false });

    const exact = clampFadeDurations(2.0, 0.75, 1.25);
    expect(exact).toEqual({ fadeInSec: 0.75, fadeOutSec: 1.25, clamped: false });
  });

  it('proportionally clamps fades when fadeInSec + fadeOutSec > durationSec', () => {
    const sym = clampFadeDurations(2.0, 1.5, 1.5);
    expect(sym.clamped).toBe(true);
    expect(sym.fadeInSec).toBeCloseTo(1.0, 6);
    expect(sym.fadeOutSec).toBeCloseTo(1.0, 6);
    expect(sym.fadeInSec + sym.fadeOutSec).toBeLessThanOrEqual(2.0 + 1e-12);

    const asym = clampFadeDurations(2.0, 3.0, 1.0);
    expect(asym.clamped).toBe(true);
    expect(asym.fadeInSec).toBeCloseTo(1.5, 6);
    expect(asym.fadeOutSec).toBeCloseTo(0.5, 6);
    expect(asym.fadeInSec + asym.fadeOutSec).toBeCloseTo(2.0, 6);

    const single = clampFadeDurations(1.0, 5.0, 0);
    expect(single.clamped).toBe(true);
    expect(single.fadeInSec).toBeCloseTo(1.0, 6);
    expect(single.fadeOutSec).toBe(0);
  });

  it('handles zero/negative durations and invalid fade inputs safely', () => {
    expect(clampFadeDurations(0, 0.5, 0.5)).toEqual({ fadeInSec: 0, fadeOutSec: 0, clamped: true });
    expect(clampFadeDurations(-2, 0, 0)).toEqual({ fadeInSec: 0, fadeOutSec: 0, clamped: false });
    expect(clampFadeDurations(3, -1, Number.NaN)).toEqual({ fadeInSec: 0, fadeOutSec: 0, clamped: false });
  });

  it('programs monotonically ordered fade automation on AudioParam when clamped', () => {
    const param = new MockAudioParam(1);
    const result = applyFadeEnvelope(param, 1.0, 2.0, 0.8, 3.0, 1.0);
    expect(result.clamped).toBe(true);
    expect(result.fadeInSec).toBeCloseTo(1.5, 6);
    expect(result.fadeOutSec).toBeCloseTo(0.5, 6);

    expect(param.events).toEqual([
      { type: 'set', value: 0, time: 1.0 },
      { type: 'linear', value: 0.8, time: 2.5 },
      { type: 'linear', value: 0, time: 3.0 },
    ]);

    for (let i = 1; i < param.events.length; i++) {
      expect(param.events[i].time).toBeGreaterThanOrEqual(param.events[i - 1].time);
    }
  });

  it('emits flat setValueAtTime when both fades are zero and sustain anchor when fades do not meet', () => {
    const flatParam = new MockAudioParam(1);
    applyFadeEnvelope(flatParam, 0.5, 3.0, 0.6, 0, 0);
    expect(flatParam.events).toEqual([{ type: 'set', value: 0.6, time: 0.5 }]);

    const fullParam = new MockAudioParam(1);
    applyFadeEnvelope(fullParam, 0, 4.0, 0.9, 0.5, 1.0);
    expect(fullParam.events).toEqual([
      { type: 'set', value: 0, time: 0 },
      { type: 'linear', value: 0.9, time: 0.5 },
      { type: 'set', value: 0.9, time: 3.0 },
      { type: 'linear', value: 0, time: 4.0 },
    ]);
  });
});

/* -------------------------------------------------------------------------- */
/* 3. BGM Ducking Envelope Math Tests                                         */
/* -------------------------------------------------------------------------- */

describe('computeDuckingEnvelopes & applyDuckingEnvelope', () => {
  const bgmTrack: ProceduralAudioTrack = {
    id: 'bgm_main',
    type: 'procedural',
    role: 'bgm',
    cue: 'miami-synthwave-bgm',
    startSec: 0,
    durationSec: 10,
    gain: 0.7,
  };

  it('produces a flat 1.0 gain envelope when there are no voiceovers', () => {
    const [env] = computeDuckingEnvelopes([bgmTrack], [], DEFAULT_DUCK_GAIN);
    expect(env.trackId).toBe('bgm_main');
    expect(env.ducked).toBe(false);
    expect(env.windows).toEqual([]);
    expect(env.segments).toEqual([
      { startSec: 0, endSec: 10, startGain: 1, endGain: 1, kind: 'hold' },
    ]);
    expect(evaluateDuckingEnvelopeAt(env, 0)).toBe(1);
    expect(evaluateDuckingEnvelopeAt(env, 5)).toBe(1);
    expect(evaluateDuckingEnvelopeAt(env, 10)).toBe(1);
  });

  it('respects duckOnVoiceover: false and per-track duckGain overrides', () => {
    const noDuckTrack: ProceduralAudioTrack = { ...bgmTrack, id: 'bgm_noduck', duckOnVoiceover: false };
    const customDuckTrack: ProceduralAudioTrack = { ...bgmTrack, id: 'bgm_deep', duckGain: 0.15 };
    const vo = [{ id: 'vo_1', role: 'voiceover' as const, startSec: 2, durationSec: 3 }];

    const [envNoDuck, envCustom] = computeDuckingEnvelopes([noDuckTrack, customDuckTrack], vo, 0.28, 0.1, 0.2);
    expect(envNoDuck.ducked).toBe(false);
    expect(envNoDuck.segments).toHaveLength(1);

    expect(envCustom.ducked).toBe(true);
    expect(envCustom.duckMultiplier).toBeCloseTo(0.15, 6);
    expect(evaluateDuckingEnvelopeAt(envCustom, 3.5)).toBeCloseTo(0.15, 6);
  });

  it('computes smooth attack, ducked hold, and release segments for a single voiceover', () => {
    const vo = [{ id: 'vo_1', role: 'voiceover' as const, startSec: 2.0, durationSec: 3.0 }];
    const [env] = computeDuckingEnvelopes([bgmTrack], vo, 0.28, 0.15, 0.35);

    expect(env.ducked).toBe(true);
    expect(env.windows).toEqual([
      { startSec: 2.0, endSec: 5.0, attackStartSec: 1.85, releaseEndSec: 5.35 },
    ]);
    expect(env.segments).toHaveLength(5);
    expect(env.segments[0]).toMatchObject({ kind: 'hold', startSec: 0, endSec: 1.85, startGain: 1, endGain: 1 });
    expect(env.segments[1]).toMatchObject({ kind: 'attack', startSec: 1.85, endSec: 2.0, startGain: 1, endGain: 0.28 });
    expect(env.segments[2]).toMatchObject({ kind: 'ducked', startSec: 2.0, endSec: 5.0, startGain: 0.28, endGain: 0.28 });
    expect(env.segments[3]).toMatchObject({ kind: 'release', startSec: 5.0, endSec: 5.35, startGain: 0.28, endGain: 1 });
    expect(env.segments[4]).toMatchObject({ kind: 'hold', startSec: 5.35, endSec: 10.0, startGain: 1, endGain: 1 });

    // Check smooth midpoint interpolation
    expect(evaluateDuckingEnvelopeAt(env, 1.925)).toBeCloseTo(0.64, 6);
    expect(evaluateDuckingEnvelopeAt(env, 3.5)).toBeCloseTo(0.28, 6);
    expect(evaluateDuckingEnvelopeAt(env, 5.175)).toBeCloseTo(0.64, 6);
    expect(evaluateDuckingEnvelopeAt(env, 6.0)).toBeCloseTo(1.0, 6);
  });

  it('merges back-to-back voiceovers closer than attackSec + releaseSec into one continuous ducking window', () => {
    const voiceovers = [
      { id: 'vo_1', role: 'voiceover' as const, startSec: 2.0, durationSec: 2.0 }, // [2.0, 4.0]
      { id: 'vo_2', role: 'voiceover' as const, startSec: 4.25, durationSec: 1.75 }, // [4.25, 6.0], gap 0.25 <= 0.15 + 0.35
    ];

    const [env] = computeDuckingEnvelopes([bgmTrack], voiceovers, 0.28, 0.15, 0.35);
    expect(env.windows).toHaveLength(1);
    expect(env.windows[0]).toMatchObject({
      startSec: 2.0,
      endSec: 6.0,
      attackStartSec: 1.85,
      releaseEndSec: 6.35,
    });
    // Must stay continuously ducked across the 0.25s gap (no volume pumping)
    expect(evaluateDuckingEnvelopeAt(env, 4.1)).toBeCloseTo(0.28, 6);
  });

  it('keeps widely separated voiceovers as distinct ducking windows with full swell in between', () => {
    const voiceovers = [
      { id: 'vo_1', role: 'voiceover' as const, startSec: 1.0, durationSec: 1.5 }, // [1.0, 2.5]
      { id: 'vo_2', role: 'voiceover' as const, startSec: 6.0, durationSec: 1.5 }, // [6.0, 7.5]
    ];

    const [env] = computeDuckingEnvelopes([bgmTrack], voiceovers, 0.25, 0.1, 0.3);
    expect(env.windows).toHaveLength(2);
    expect(evaluateDuckingEnvelopeAt(env, 1.5)).toBeCloseTo(0.25, 6);
    expect(evaluateDuckingEnvelopeAt(env, 4.0)).toBeCloseTo(1.0, 6);
    expect(evaluateDuckingEnvelopeAt(env, 6.5)).toBeCloseTo(0.25, 6);
  });

  it('clamps attack and release ramps strictly within BGM track boundaries', () => {
    // Case A: VO starts near t=0 (smaller than attack) and ends near t=10 (smaller than release)
    const [envNearEdges] = computeDuckingEnvelopes(
      [bgmTrack],
      [
        { id: 'vo_start', startSec: 0.05, durationSec: 1.0 },
        { id: 'vo_end', startSec: 8.9, durationSec: 1.0 },
      ],
      0.28,
      0.5,
      0.5,
    );
    expect(envNearEdges.windows[0].attackStartSec).toBe(0);
    expect(envNearEdges.windows[1].releaseEndSec).toBe(10);
    for (const seg of envNearEdges.segments) {
      expect(seg.startSec).toBeGreaterThanOrEqual(0);
      expect(seg.endSec).toBeLessThanOrEqual(10);
      expect(seg.endSec).toBeGreaterThan(seg.startSec);
    }

    // Case B: VO starts before BGM and extends past BGM -> track is ducked start-to-end with zero ramps
    const midBgm: ProceduralAudioTrack = { ...bgmTrack, startSec: 2, durationSec: 4 }; // [2, 6]
    const [envCovered] = computeDuckingEnvelopes(
      [midBgm],
      [{ id: 'vo_long', startSec: 1, durationSec: 8 }],
      0.3,
      DEFAULT_DUCK_ATTACK_SEC,
      DEFAULT_DUCK_RELEASE_SEC,
    );
    expect(envCovered.segments).toEqual([
      { startSec: 2, endSec: 6, startGain: 0.3, endGain: 0.3, kind: 'ducked' },
    ]);

    // Case C: VO completely outside BGM span -> unaffected flat 1.0
    const [envOutside] = computeDuckingEnvelopes(
      [midBgm],
      [{ id: 'vo_later', startSec: 7, durationSec: 2 }],
      0.3,
      0.2,
      0.4,
    );
    expect(envOutside.ducked).toBe(false);
    expect(envOutside.segments).toEqual([
      { startSec: 2, endSec: 6, startGain: 1, endGain: 1, kind: 'hold' },
    ]);
  });

  it('schedules ducking AudioParam events accurately from t=0 and from mid-ramp seek offsets', () => {
    const vo = [{ id: 'vo_1', startSec: 2.0, durationSec: 3.0 }];
    const [env] = computeDuckingEnvelopes([bgmTrack], vo, 0.28, 0.2, 0.4);

    // Full playback from t=0
    const paramFull = new MockAudioParam(1);
    applyDuckingEnvelope(paramFull, env, 0, 0);
    expect(paramFull.events).toEqual([
      { type: 'set', value: 1, time: 0 },
      { type: 'set', value: 1, time: 1.8 },
      { type: 'linear', value: 0.28, time: 2.0 },
      { type: 'set', value: 0.28, time: 5.0 },
      { type: 'linear', value: 1, time: 5.4 },
    ]);

    // Mid-attack seek at timeline t=1.9 mapped to audioOrigin=10.0
    const paramSeek = new MockAudioParam(1);
    applyDuckingEnvelope(paramSeek, env, 1.9, 10.0);
    expect(paramSeek.events[0].type).toBe('set');
    expect(paramSeek.events[0].time).toBeCloseTo(10.0, 6);
    expect(paramSeek.events[0].value).toBeCloseTo(0.64, 6);
    expect(paramSeek.events[1].type).toBe('linear');
    expect(paramSeek.events[1].time).toBeCloseTo(10.1, 6);
    expect(paramSeek.events[1].value).toBeCloseTo(0.28, 6);

    // Zero attack/release step ducking
    const [stepEnv] = computeDuckingEnvelopes([bgmTrack], vo, 0.25, 0, 0);
    const paramStep = new MockAudioParam(1);
    applyDuckingEnvelope(paramStep, stepEnv, 0, 0);
    expect(paramStep.events).toEqual([
      { type: 'set', value: 1, time: 0 },
      { type: 'set', value: 0.25, time: 2.0 },
      { type: 'set', value: 1, time: 5.0 },
    ]);
  });
});

/* -------------------------------------------------------------------------- */
/* 4. Voiceover Overlap & Scene-Cut Bleed Validation Tests                    */
/* -------------------------------------------------------------------------- */

describe('validateVoiceoverTiming', () => {
  const timeline = computeShotTimeline(makeSampleManifest());
  // Shots:
  // intro_card:    [0.0, 2.0] (transitionOut crossfade 0.4s -> [1.6, 2.0])
  // duo_establish: [2.0, 6.0]
  // bridge_chase:  [6.0, 10.0]

  it('passes cleanly when voiceovers do not overlap and stay within shot boundaries', () => {
    const tracks: ExternalAudioTrack[] = [
      {
        id: 'vo_intro',
        type: 'external',
        role: 'voiceover',
        src: 'audio/vo_intro.wav',
        startSec: 0.2,
        durationSec: 1.2, // ends at 1.4 <= 1.6 (before crossfade)
        shotId: 'intro_card',
      },
      {
        id: 'vo_duo',
        type: 'external',
        role: 'voiceover',
        src: 'audio/vo_duo.wav',
        startSec: 2.1,
        durationSec: 3.4, // ends at 5.5 <= 6.0
        shotId: 'duo_establish',
      },
      {
        id: 'vo_chase',
        type: 'external',
        role: 'voiceover',
        src: 'audio/vo_chase.wav',
        startSec: 6.2,
        durationSec: 3.5, // ends at 9.7 <= 10.0
        shotId: 'bridge_chase',
      },
    ];

    const result = validateVoiceoverTiming(tracks, timeline);
    expect(result.valid).toBe(true);
    expect(result.errors).toEqual([]);
    expect(result.warnings).toEqual([]);
  });

  it('detects accidental overlapping voiceover clips with exact overlap duration', () => {
    const result = validateVoiceoverTiming(
      [
        { id: 'vo_1', role: 'voiceover', startSec: 2.0, durationSec: 2.0, shotId: 'duo_establish' },
        { id: 'vo_2', role: 'voiceover', startSec: 3.5, durationSec: 1.5, shotId: 'duo_establish' },
        { id: 'vo_3', role: 'voiceover', startSec: 3.8, durationSec: 1.0, shotId: 'duo_establish' },
      ],
      timeline,
    );

    expect(result.valid).toBe(false);
    const overlaps = result.errors.filter((e) => e.code === 'VOICEOVER_OVERLAP');
    expect(overlaps.length).toBe(3); // (vo_1, vo_2), (vo_1, vo_3), (vo_2, vo_3)
    const first = overlaps.find((e) => e.otherTrackId === 'vo_1' && e.trackId === 'vo_2');
    expect(first?.overlapSec).toBeCloseTo(0.5, 4);
  });

  it('allows exact back-to-back touching voiceovers without false overlap errors', () => {
    const result = validateVoiceoverTiming(
      [
        { id: 'vo_a', role: 'voiceover', startSec: 2.0, durationSec: 2.0, shotId: 'duo_establish' },
        { id: 'vo_b', role: 'voiceover', startSec: 4.0, durationSec: 2.0, shotId: 'duo_establish' },
      ],
      timeline,
    );
    expect(result.valid).toBe(true);
    expect(result.errors).toEqual([]);
  });

  it('detects scene-cut bleed both with explicit shotId and inferred from shotTimeline', () => {
    const result = validateVoiceoverTiming(
      [
        // Explicitly linked to duo_establish [2, 6], bleeds 0.45s past 6.0
        { id: 'vo_explicit_bleed', role: 'voiceover', startSec: 4.0, durationSec: 2.45, shotId: 'duo_establish' },
        // Unlinked clip starting inside bridge_chase [6, 10], bleeds 0.5s past 10.0
        { id: 'vo_inferred_bleed', role: 'voiceover', startSec: 8.5, durationSec: 2.0 },
      ],
      timeline,
    );

    expect(result.valid).toBe(false);
    const bleeds = result.errors.filter((e) => e.code === 'SCENE_CUT_BLEED');
    expect(bleeds).toHaveLength(2);

    const explicitBleed = bleeds.find((e) => e.trackId === 'vo_explicit_bleed');
    expect(explicitBleed?.shotId).toBe('duo_establish');
    expect(explicitBleed?.shotEndSec).toBeCloseTo(6.0, 4);
    expect(explicitBleed?.bleedSec).toBeCloseTo(0.45, 4);

    const inferredBleed = bleeds.find((e) => e.trackId === 'vo_inferred_bleed');
    expect(inferredBleed?.shotId).toBe('bridge_chase');
    expect(inferredBleed?.shotEndSec).toBeCloseTo(10.0, 4);
    expect(inferredBleed?.bleedSec).toBeCloseTo(0.5, 4);
  });

  it('detects pre-shot start, unknown shotId, maxEndSec overrun, and timeline overflow', () => {
    const result = validateVoiceoverTiming(
      [
        { id: 'vo_early', role: 'voiceover', startSec: 1.5, durationSec: 1.0, shotId: 'duo_establish' },
        { id: 'vo_ghost', role: 'voiceover', startSec: 3.0, durationSec: 1.0, shotId: 'missing_shot' },
        { id: 'vo_maxend', role: 'voiceover', startSec: 6.1, durationSec: 2.0, maxEndSec: 7.5, shotId: 'bridge_chase' },
        { id: 'vo_past_end', role: 'voiceover', startSec: 10.5, durationSec: 1.0 },
      ],
      timeline,
    );

    expect(result.valid).toBe(false);
    const codes = new Set(result.errors.map((e) => e.code));
    expect(codes.has('PRE_SHOT_START')).toBe(true);
    expect(codes.has('SHOT_NOT_FOUND')).toBe(true);
    expect(codes.has('MAX_END_EXCEEDED')).toBe(true);
    expect(codes.has('TIMELINE_OVERFLOW')).toBe(true);
  });

  it('emits a non-fatal TRANSITION_OVERLAP warning when clip runs into a shot crossfade window', () => {
    const result = validateVoiceoverTiming(
      [
        // intro_card is [0, 2] with crossfade 0.4s ([1.6, 2.0]); ends at 1.85 (no cut bleed, inside transition)
        { id: 'vo_fade', role: 'voiceover', startSec: 0.5, durationSec: 1.35, shotId: 'intro_card' },
      ],
      timeline,
    );

    expect(result.valid).toBe(true);
    expect(result.errors).toEqual([]);
    expect(result.warnings).toHaveLength(1);
    expect(result.warnings[0].code).toBe('TRANSITION_OVERLAP');
    expect(result.warnings[0].overlapSec).toBeCloseTo(0.25, 4);
  });

  it('reports MISSING_DURATION warning, INVALID_TIMING errors, and ignores non-voiceover tracks', () => {
    const result = validateVoiceoverTiming(
      [
        { id: 'bgm_ignored', role: 'bgm', startSec: 0, durationSec: 10 },
        { id: 'sfx_ignored', role: 'sfx', startSec: 1, durationSec: 2 },
        { id: 'vo_nodur', role: 'voiceover', startSec: 2.5 },
        { id: 'vo_neg', role: 'voiceover', startSec: -1, durationSec: 1 },
        { id: 'vo_zero', role: 'voiceover', startSec: 3, durationSec: 0 },
      ],
      timeline,
    );

    expect(result.valid).toBe(false);
    expect(result.warnings.map((w) => w.code)).toEqual(['MISSING_DURATION']);
    expect(result.errors.map((e) => e.code)).toEqual(['INVALID_TIMING', 'INVALID_TIMING']);
  });
});

/* -------------------------------------------------------------------------- */
/* 5. StudioAudioMixer Live Playback, Caching & Offline Rendering Tests       */
/* -------------------------------------------------------------------------- */

describe('StudioAudioMixer — live playback, external caching & offline stereo render', () => {
  it('supports live playback lifecycle, resume, mute, master gain, and clean teardown', async () => {
    const liveCtx = new MockAudioContext(48000);
    const mixer = new StudioAudioMixer({
      masterGain: 0.8,
      muted: false,
      liveContextFactory: () => liveCtx,
    });

    const tracks: AudioTrack[] = [
      {
        id: 'bgm_1',
        type: 'procedural',
        role: 'bgm',
        cue: 'miami-synthwave-bgm',
        startSec: 0,
        durationSec: 4,
        gain: 0.7,
        fadeInSec: 0.2,
        fadeOutSec: 0.4,
      },
      {
        id: 'sfx_v8',
        type: 'procedural',
        role: 'sfx',
        cue: 'v8-engine-rev',
        startSec: 0.5,
        durationSec: 2.0,
        gain: 0.6,
      },
    ];

    await mixer.startPlayback(tracks, 0, { lookaheadSec: 0 });
    expect(liveCtx.resumeCount).toBe(1);
    expect(mixer.isPlaying()).toBe(true);
    expect(liveCtx.oscillators.length).toBeGreaterThan(0);

    // Master gain node is the first GainNode created in createMasterChain
    const masterGainNode = liveCtx.gains[0];
    expect(masterGainNode.gain.value).toBeCloseTo(0.8, 6);

    // Mute immediately silences master gain node
    mixer.setMuted(true);
    expect(mixer.isMuted()).toBe(true);
    expect(masterGainNode.gain.value).toBe(0);

    // Changing master gain while muted stores value without unmuting
    mixer.setMasterGain(0.55);
    expect(mixer.getMasterGain()).toBeCloseTo(0.55, 6);
    expect(masterGainNode.gain.value).toBe(0);

    // Unmuting restores updated master gain
    mixer.setMuted(false);
    expect(masterGainNode.gain.value).toBeCloseTo(0.55, 6);

    // Time tracking advances with liveContext.currentTime
    liveCtx.currentTime = 1.25;
    expect(mixer.getCurrentTimeSec()).toBeCloseTo(1.25, 6);

    // Stop tears down every scheduled oscillator and disconnects master node
    mixer.stopPlayback();
    expect(mixer.isPlaying()).toBe(false);
    expect(masterGainNode.disconnected).toBe(true);
    for (const osc of liveCtx.oscillators) {
      expect(osc.stopCallCount).toBeGreaterThanOrEqual(2); // initial scheduled stop + teardown stop
    }

    await mixer.dispose();
    expect(liveCtx.closeCount).toBe(1);
  });

  it('decodes, caches, deduplicates concurrent fetches, and resolves URLs for external voiceover assets', async () => {
    const liveCtx = new MockAudioContext(48000);
    const fetchSpy = vi.fn(async (_url: string) => encodeDurationBytes(2.25));

    const mixer = new StudioAudioMixer({
      liveContextFactory: () => liveCtx,
      resolveAssetUrl: (src) => `/projects/vice/${src}`,
      fetchAsset: fetchSpy,
    });

    // Concurrent loads for the same src must deduplicate into one fetch & decode
    const [buf1, buf2] = await Promise.all([
      mixer.loadExternalTrack('audio/vo_01.wav'),
      mixer.loadExternalTrack('audio/vo_01.wav'),
    ]);

    expect(buf1).toBe(buf2);
    expect(buf1.duration).toBeCloseTo(2.25, 3);
    expect(fetchSpy).toHaveBeenCalledTimes(1);
    expect(fetchSpy).toHaveBeenCalledWith('/projects/vice/audio/vo_01.wav');
    expect(liveCtx.decodeCallCount).toBe(1);

    // Subsequent load hits cache
    const buf3 = await mixer.loadExternalTrack('audio/vo_01.wav');
    expect(buf3).toBe(buf1);
    expect(fetchSpy).toHaveBeenCalledTimes(1);

    // Duration lookup uses decoded buffer duration when track.durationSec is omitted
    const voTrack: ExternalAudioTrack = {
      id: 'vo_01',
      type: 'external',
      role: 'voiceover',
      src: 'audio/vo_01.wav',
      startSec: 1.0,
      offsetSec: 0.25,
    };
    expect(mixer.getExternalTrackDuration(voTrack)).toBeCloseTo(2.0, 3);

    mixer.clearCache();
    expect(mixer.getCachedBuffer('audio/vo_01.wav')).toBeUndefined();
  });

  it('renders a sample-accurate stereo AudioBuffer offline with automatic BGM ducking around external voiceovers', async () => {
    const createdOfflineContexts: MockOfflineAudioContext[] = [];
    const fetchSpy = vi.fn(async () => encodeDurationBytes(2.5));

    const mixer = new StudioAudioMixer({
      masterGain: 0.9,
      duckGain: 0.28,
      duckAttackSec: 0.15,
      duckReleaseSec: 0.35,
      fetchAsset: fetchSpy,
      offlineContextFactory: (channels, length, sampleRate) => {
        const ctx = new MockOfflineAudioContext(channels, length, sampleRate);
        createdOfflineContexts.push(ctx);
        return ctx;
      },
    });

    const tracks: AudioTrack[] = [
      {
        id: 'bgm_vice',
        type: 'procedural',
        role: 'bgm',
        cue: 'miami-synthwave-bgm',
        startSec: 0,
        durationSec: 12, // extends past 8s offline render -> should be clipped cleanly
        gain: 0.7,
        fadeInSec: 0.5,
        fadeOutSec: 1.0,
      },
      {
        id: 'vo_dispatch',
        type: 'external',
        role: 'voiceover',
        src: 'audio/voiceovers/vo_01.wav', // decoded duration = 2.5s -> [2.0, 4.5]
        startSec: 2.0,
        gain: 1.0,
        fadeInSec: 0.02,
        fadeOutSec: 0.05,
      },
      {
        id: 'sfx_after_end',
        type: 'procedural',
        role: 'sfx',
        cue: 'bass-drop',
        startSec: 9.0, // starts after 8s render window -> skipped
        durationSec: 1.0,
      },
    ];

    const rendered = await mixer.renderOfflineAudioBuffer(tracks, 8.0, 48000);

    expect(createdOfflineContexts).toHaveLength(1);
    const offlineCtx = createdOfflineContexts[0];
    expect(offlineCtx.renderCallCount).toBe(1);
    expect(rendered.numberOfChannels).toBe(2);
    expect(rendered.sampleRate).toBe(48000);
    expect(rendered.length).toBe(8 * 48000);
    expect(rendered.duration).toBeCloseTo(8.0, 6);

    // Verify external VO buffer source was scheduled at exact t=2.0 for 2.5s
    const voSources = offlineCtx.bufferSources.filter((s) => s.buffer?.duration === 2.5);
    expect(voSources).toHaveLength(1);
    expect(voSources[0].startCall).toEqual({ when: 2.0, offset: 0, duration: 2.5 });

    // Verify BGM ducking GainNode received exact ducking automation around [2.0, 4.5]
    const duckGainNode = offlineCtx.gains.find((g) =>
      g.gain.events.some((ev) => ev.type === 'linear' && Math.abs(ev.value - 0.28) < 1e-5),
    );
    expect(duckGainNode).toBeDefined();
    expect(duckGainNode!.gain.events).toEqual([
      { type: 'set', value: 1, time: 0 },
      { type: 'set', value: 1, time: 1.85 },
      { type: 'linear', value: 0.28, time: 2.0 },
      { type: 'set', value: 0.28, time: 4.5 },
      { type: 'linear', value: 1, time: 4.85 },
    ]);

    // No oscillator should be scheduled past the 8.0s render horizon
    for (const osc of offlineCtx.oscillators) {
      expect(osc.stoppedAt!).toBeLessThanOrEqual(8.0 + 1e-5);
    }
  });

  it('supports mid-timeline seek playback for procedural, non-looped, buffer-clamped, and looped external tracks', async () => {
    const liveCtx = new MockAudioContext(48000);
    const mixer = new StudioAudioMixer({ liveContextFactory: () => liveCtx });
    mixer.registerExternalBuffer('audio/vo_5s.wav', new MockAudioBuffer(2, 48000 * 5, 48000));
    mixer.registerExternalBuffer('audio/vo_4s.wav', new MockAudioBuffer(2, 48000 * 4, 48000));
    mixer.registerExternalBuffer('audio/loop_2s.wav', new MockAudioBuffer(2, 48000 * 2, 48000));

    const tracks: AudioTrack[] = [
      {
        id: 'past_sfx',
        type: 'procedural',
        role: 'sfx',
        cue: 'whoosh-cut',
        startSec: 0,
        durationSec: 1.0, // ends before seek at 2.0 -> skipped
      },
      {
        id: 'active_proc',
        type: 'procedural',
        role: 'sfx',
        cue: 'police-siren',
        startSec: 1.0,
        durationSec: 4.0,
        fadeInSec: 2.0, // seek at 2.0 is halfway through fade-in (gain should start at 50%)
        gain: 0.6,
      },
      {
        id: 'active_vo_full',
        type: 'external',
        role: 'voiceover',
        src: 'audio/vo_5s.wav', // 5s buffer; [1.0, 5.0], offset 0.5 -> seek 1.0s in => offset 1.5, 3.0s left
        startSec: 1.0,
        durationSec: 4.0,
        offsetSec: 0.5,
      },
      {
        id: 'active_vo_clamped',
        type: 'external',
        role: 'voiceover',
        src: 'audio/vo_4s.wav', // 4s buffer; offset 1.5 leaves only 2.5s before EOF
        startSec: 1.0,
        durationSec: 4.0,
        offsetSec: 0.5,
      },
      {
        id: 'active_loop',
        type: 'external',
        role: 'bgm',
        src: 'audio/loop_2s.wav', // 2s looped buffer; offset (0.5 + 1.0) % 2.0 = 1.5, full 3.0s left
        startSec: 1.0,
        durationSec: 4.0,
        offsetSec: 0.5,
        loop: true,
      },
    ];

    await mixer.startPlayback(tracks, 2.0, { lookaheadSec: 0 });
    expect(liveCtx.bufferSources).toHaveLength(3);
    expect(liveCtx.bufferSources[0].startCall).toEqual({ when: 0, offset: 1.5, duration: 3.0 });
    expect(liveCtx.bufferSources[1].startCall).toEqual({ when: 0, offset: 1.5, duration: 2.5 });
    expect(liveCtx.bufferSources[2].startCall).toEqual({ when: 0, offset: 1.5, duration: 3.0 });
    expect(liveCtx.bufferSources[2].loop).toBe(true);

    // Mid-fade procedural track should begin at 50% of 0.6 (= 0.3) and ramp to 0.6 at t=1.0
    const sliceFadeGain = liveCtx.gains.find(
      (g) =>
        g.gain.events.length >= 2 &&
        g.gain.events[0].type === 'set' &&
        Math.abs(g.gain.events[0].value - 0.3) < 1e-5 &&
        g.gain.events[1].type === 'linear' &&
        Math.abs(g.gain.events[1].value - 0.6) < 1e-5,
    );
    expect(sliceFadeGain).toBeDefined();
  });

  it('respects muted state and offline render option overrides (respectMute, masterGain, ignoreMissingExternal)', async () => {
    const contexts: MockOfflineAudioContext[] = [];
    const mixer = new StudioAudioMixer({
      masterGain: 0.85,
      muted: true,
      fetchAsset: async () => {
        throw new Error('404 Not Found');
      },
      offlineContextFactory: (ch, len, sr) => {
        const ctx = new MockOfflineAudioContext(ch, len, sr);
        contexts.push(ctx);
        return ctx;
      },
    });

    const tracks: AudioTrack[] = [
      { id: 'bgm', type: 'procedural', role: 'bgm', cue: 'cinematic-drone', startSec: 0, durationSec: 2 },
      { id: 'missing', type: 'external', role: 'voiceover', src: 'missing.wav', startSec: 0.5 },
    ];

    // Without ignoreMissingExternal, missing external asset rejects clearly
    await expect(mixer.renderOfflineAudioBuffer(tracks, 2, 48000)).rejects.toThrow(/404 Not Found/);

    // With ignoreMissingExternal and default respectMute=true -> master gain is 0 while muted
    await mixer.renderOfflineAudioBuffer(tracks, 2, 48000, { ignoreMissingExternal: true });
    expect(contexts[contexts.length - 1].gains[0].gain.value).toBe(0);

    // With respectMute=false -> restores mixer masterGain (0.85)
    await mixer.renderOfflineAudioBuffer(tracks, 2, 48000, {
      ignoreMissingExternal: true,
      respectMute: false,
    });
    expect(contexts[contexts.length - 1].gains[0].gain.value).toBeCloseTo(0.85, 6);

    // Explicit masterGain override takes precedence
    await mixer.renderOfflineAudioBuffer(tracks, 2, 48000, {
      ignoreMissingExternal: true,
      masterGain: 0.5,
    });
    expect(contexts[contexts.length - 1].gains[0].gain.value).toBeCloseTo(0.5, 6);
  });

  it('rejects invalid offline render arguments cleanly', async () => {
    const mixer = new StudioAudioMixer({
      offlineContextFactory: (ch, len, sr) => new MockOfflineAudioContext(ch, len, sr),
    });

    await expect(mixer.renderOfflineAudioBuffer([], 0, 48000)).rejects.toThrow(RangeError);
    await expect(mixer.renderOfflineAudioBuffer([], -5, 48000)).rejects.toThrow(RangeError);
    await expect(mixer.renderOfflineAudioBuffer([], 2, 0)).rejects.toThrow(RangeError);
  });
});
