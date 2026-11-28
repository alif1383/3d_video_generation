#!/usr/bin/env node
/**
 * Frame-Gen Studio — Zero-Dependency Procedural Foley & Cinema SFX WAV Generator
 *
 * Generates realistic multi-layered 44.1 kHz 16-bit PCM WAV Foley & cinematic SFX
 * using state-variable resonant filters, modal wood/metal transients, stochastic
 * friction envelopes, and indoor early-reflection room acoustics (no Python/FFmpeg needed).
 *
 * Usage:
 *   node .agents/skills/frame-gen-sfx/scripts/generate_sfx.mjs list
 *   node .agents/skills/frame-gen-sfx/scripts/generate_sfx.mjs generate <preset> --out <path.wav> [options]
 *   node .agents/skills/frame-gen-sfx/scripts/generate_sfx.mjs info <path.wav> [--start-sec 8.2]
 */

import { mkdirSync, readFileSync, writeFileSync } from 'node:fs';
import path from 'node:path';

const SAMPLE_RATE = 44100;

/* -------------------------------------------------------------------------- */
/* Deterministic PRNG & Core DSP Primitives                                   */
/* -------------------------------------------------------------------------- */

function mulberry32(seed) {
  let a = (seed >>> 0) || 1;
  return () => {
    a |= 0;
    a = (a + 0x6d2b79f5) | 0;
    let t = Math.imul(a ^ (a >>> 15), 1 | a);
    t = (t + Math.imul(t ^ (t >>> 7), 61 | t)) ^ t;
    return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
  };
}

function gaussianNoise(rng) {
  const u1 = Math.max(1e-7, rng());
  const u2 = rng();
  return Math.sqrt(-2 * Math.log(u1)) * Math.cos(2 * Math.PI * u2);
}

/**
 * Chamberlin state-variable filter (stable for cutoff < fs/4) returning LP, BP, HP outputs.
 */
function createSVF() {
  let low = 0;
  let band = 0;
  return {
    step(input, freqHz, q = 1.0) {
      const clampedFreq = Math.max(20, Math.min(SAMPLE_RATE * 0.24, freqHz));
      const f = 2 * Math.sin((Math.PI * clampedFreq) / SAMPLE_RATE);
      const damp = 1 / Math.max(0.5, q);
      const high = input - low - damp * band;
      band += f * high;
      low += f * band;
      return { low, band, high };
    },
  };
}

/**
 * Add subtle natural living-room early reflections (tap delays + mild LP damping)
 * so indoor Foley sounds seated inside a real room rather than dry/electronic.
 */
function applyRoomAcoustics(buf, wetMix = 0.22) {
  const n = buf.length;
  const out = new Float64Array(n);
  const taps = [
    { delayMs: 8.4, gain: 0.36 },
    { delayMs: 14.9, gain: 0.28 },
    { delayMs: 23.1, gain: 0.21 },
    { delayMs: 34.7, gain: 0.14 },
    { delayMs: 49.2, gain: 0.09 },
    { delayMs: 68.5, gain: 0.05 },
  ];

  const wet = new Float64Array(n);
  for (const tap of taps) {
    const d = Math.round((tap.delayMs / 1000) * SAMPLE_RATE);
    for (let i = d; i < n; i++) {
      wet[i] += buf[i - d] * tap.gain;
    }
  }

  // Gentle 1-pole lowpass (~3.2 kHz) on reflections to emulate warm wood/carpet absorption
  let lp = 0;
  const alpha = 0.32;
  for (let i = 0; i < n; i++) {
    lp += alpha * (wet[i] - lp);
    out[i] = buf[i] * (1 - wetMix * 0.35) + lp * wetMix;
  }
  return out;
}

/**
 * High-pass DC blocker + edge anti-click fades + target peak normalization.
 */
function masterBuffer(buf, targetPeak = 0.84, fadeInMs = 3, fadeOutMs = 18) {
  const n = buf.length;
  const out = new Float64Array(n);

  // DC blocker (~20 Hz HPF)
  let prevIn = 0;
  let prevOut = 0;
  const r = 0.996;
  for (let i = 0; i < n; i++) {
    const y = buf[i] - prevIn + r * prevOut;
    prevIn = buf[i];
    prevOut = y;
    out[i] = y;
  }

  // Soft-clip extreme peaks gently with tanh before final normalization
  let peak = 0;
  for (let i = 0; i < n; i++) {
    const a = Math.abs(out[i]);
    if (a > peak) peak = a;
  }
  if (peak > 1e-6) {
    const scale = targetPeak / peak;
    for (let i = 0; i < n; i++) {
      out[i] *= scale;
    }
  }

  const fi = Math.min(Math.floor(n / 4), Math.round((fadeInMs / 1000) * SAMPLE_RATE));
  const fo = Math.min(Math.floor(n / 3), Math.round((fadeOutMs / 1000) * SAMPLE_RATE));
  for (let i = 0; i < fi; i++) {
    out[i] *= i / Math.max(1, fi);
  }
  for (let i = 0; i < fo; i++) {
    out[n - 1 - i] *= i / Math.max(1, fo);
  }

  return out;
}

/**
 * Add a damped wooden/metallic transient hit into `buf` at `startSec`.
 */
function addModalImpact(buf, startSec, rng, spec) {
  const startIdx = Math.round(startSec * SAMPLE_RATE);
  const durSamples = Math.round((spec.durationSec ?? 0.25) * SAMPLE_RATE);
  const svfNoise = createSVF();

  for (let k = 0; k < durSamples; k++) {
    const idx = startIdx + k;
    if (idx < 0 || idx >= buf.length) continue;
    const t = k / SAMPLE_RATE;

    // Sharp contact noise burst shaped by bandpass filter
    const noiseEnv = Math.exp(-t * (spec.noiseDecay ?? 140));
    const nRaw = gaussianNoise(rng) * noiseEnv;
    const nFilt = svfNoise.step(nRaw, spec.noiseFreq ?? 1800, spec.noiseQ ?? 1.8).band;

    let sample = nFilt * (spec.noiseGain ?? 0.5);

    // Sum damped structural vibration modes (wood body / brass bolt)
    for (const m of spec.modes ?? []) {
      const f = m.freqEnd
        ? m.freqEnd + (m.freq - m.freqEnd) * Math.exp(-t * (m.pitchDrop ?? 25))
        : m.freq;
      const env = Math.exp(-t * m.decay);
      sample += m.gain * env * Math.sin(2 * Math.PI * f * t + (m.phase ?? 0));
    }

    buf[idx] += sample * (spec.gain ?? 1.0);
  }
}

/* -------------------------------------------------------------------------- */
/* Realistic Foley & Cinematic SFX Presets                                    */
/* -------------------------------------------------------------------------- */

function synthesizeDoorLatch(opts) {
  const dur = opts.duration ?? 0.42;
  const rng = mulberry32(opts.seed ?? 4101);
  const buf = new Float64Array(Math.round(dur * SAMPLE_RATE));

  // 1. Hand grabbing brass knob (soft muffled bump)
  addModalImpact(buf, 0.015, rng, {
    durationSec: 0.09,
    gain: 0.45,
    noiseFreq: 900,
    noiseQ: 1.4,
    noiseDecay: 120,
    noiseGain: 0.45,
    modes: [
      { freq: 165, decay: 55, gain: 0.42 },
      { freq: 340, decay: 80, gain: 0.22 },
    ],
  });

  // 2. Knob turn / metallic spring click
  addModalImpact(buf, 0.095, rng, {
    durationSec: 0.14,
    gain: 0.85,
    noiseFreq: 3100,
    noiseQ: 2.8,
    noiseDecay: 210,
    noiseGain: 0.65,
    modes: [
      { freq: 2480, decay: 115, gain: 0.34 },
      { freq: 4120, decay: 160, gain: 0.22 },
      { freq: 220, decay: 48, gain: 0.38 },
    ],
  });

  // 3. Latch bolt retracting & door pulling free of weatherstrip
  addModalImpact(buf, 0.185, rng, {
    durationSec: 0.2,
    gain: 1.0,
    noiseFreq: 2100,
    noiseQ: 2.1,
    noiseDecay: 160,
    noiseGain: 0.72,
    modes: [
      { freq: 1780, decay: 95, gain: 0.32 },
      { freq: 3340, decay: 135, gain: 0.18 },
      { freq: 132, freqEnd: 88, pitchDrop: 22, decay: 34, gain: 0.58 },
      { freq: 290, decay: 52, gain: 0.26 },
    ],
  });

  return masterBuffer(applyRoomAcoustics(buf, 0.24), opts.peak ?? 0.84);
}

function synthesizeDoorOpenCreak(opts) {
  const dur = opts.duration ?? 1.45;
  const rng = mulberry32(opts.seed ?? 4202);
  const n = Math.round(dur * SAMPLE_RATE);
  const buf = new Float64Array(n);

  // Stage 1: Brass latch release + wooden door unsealing (0.00 -> 0.22s)
  addModalImpact(buf, 0.015, rng, {
    durationSec: 0.12,
    gain: 0.65,
    noiseFreq: 2900,
    noiseQ: 2.5,
    noiseDecay: 190,
    noiseGain: 0.6,
    modes: [
      { freq: 2350, decay: 110, gain: 0.28 },
      { freq: 185, decay: 46, gain: 0.44 },
    ],
  });
  addModalImpact(buf, 0.11, rng, {
    durationSec: 0.18,
    gain: 0.85,
    noiseFreq: 1650,
    noiseQ: 1.9,
    noiseDecay: 130,
    noiseGain: 0.68,
    modes: [
      { freq: 1620, decay: 92, gain: 0.25 },
      { freq: 118, freqEnd: 78, pitchDrop: 18, decay: 28, gain: 0.52 },
    ],
  });

  // Stage 2: Organic wooden hinge creak + door swing air rumble (0.16s -> dur*0.86)
  // Real wood hinges don't buzz steadily — they stick-slip in irregular wood-filtered
  // friction micro-grains modulated by door angular velocity.
  const creakStart = 0.16;
  const creakEnd = Math.max(creakStart + 0.4, dur * 0.85);
  const creakSpan = creakEnd - creakStart;

  const svfWood1 = createSVF();
  const svfWood2 = createSVF();
  const svfWood3 = createSVF();
  const svfAir = createSVF();
  let pinkState = 0;

  // Two natural hinge micro-creak phrases (initial push + wider swing)
  let stickPhase = 0;
  for (let i = 0; i < n; i++) {
    const t = i / SAMPLE_RATE;
    if (t < creakStart || t > creakEnd) continue;
    const u = (t - creakStart) / creakSpan; // 0..1

    // Smooth door swing velocity: accelerates, dips briefly mid-swing, opens wide
    const vel =
      Math.sin(Math.PI * u) *
      (0.68 + 0.32 * Math.sin(2 * Math.PI * (u * 1.45 - 0.15))) *
      (1 - 0.22 * Math.exp(-Math.pow((u - 0.52) / 0.12, 2)));

    // Low hollow wooden air-pressure whoosh as the heavy door slab swings inward
    const white = gaussianNoise(rng);
    pinkState = 0.96 * pinkState + 0.04 * white;
    const airBody = svfAir.step(pinkState, 115 + 65 * vel, 0.85).low * vel * 0.62;

    // Irregular stochastic stick-slip micro-impulses (38..105 Hz with jitter, NOT a sawtooth!)
    const slipRate = 34 + 62 * vel + 14 * Math.sin(2 * Math.PI * 3.1 * t) + 12 * pinkState;
    stickPhase += Math.max(12, slipRate) / SAMPLE_RATE;
    let grain = 0;
    if (stickPhase >= 1.0) {
      stickPhase -= 1.0;
      grain = (0.45 + 0.55 * rng()) * (0.7 + 0.3 * vel);
    }
    // Add continuous textured friction excitation
    const exc = grain * 4.2 + white * 0.055 * vel;

    // Pass friction through 3 resonant wooden door-panel & brass-pin formants (shifting with angle)
    const f1 = 410 + 135 * vel + 35 * Math.sin(2 * Math.PI * 1.7 * u);
    const f2 = 790 + 210 * vel - 60 * u;
    const f3 = 1480 + 320 * vel;
    const w1 = svfWood1.step(exc, f1, 8.5).band;
    const w2 = svfWood2.step(exc, f2, 10.5).band;
    const w3 = svfWood3.step(exc, f3, 7.0).band;

    // Sculpt creak loudness so it breathes organically (present in 2 phrases, never harsh)
    const phraseEnv =
      Math.exp(-Math.pow((u - 0.24) / 0.18, 2)) * 0.95 +
      Math.exp(-Math.pow((u - 0.72) / 0.20, 2)) * 0.78;
    const woodCreak = (0.48 * w1 + 0.36 * w2 + 0.16 * w3) * phraseEnv * 0.52;

    buf[i] += airBody + woodCreak;
  }

  // Stage 3: Soft muffled door settle / gentle wood stop bump near the end
  addModalImpact(buf, dur * 0.86, rng, {
    durationSec: 0.19,
    gain: 0.42,
    noiseFreq: 480,
    noiseQ: 1.2,
    noiseDecay: 55,
    noiseGain: 0.4,
    modes: [
      { freq: 92, freqEnd: 58, pitchDrop: 14, decay: 22, gain: 0.62 },
      { freq: 185, decay: 36, gain: 0.22 },
    ],
  });

  return masterBuffer(applyRoomAcoustics(buf, 0.28), opts.peak ?? 0.82);
}

function synthesizeWoodFootsteps(opts) {
  const stepTimes = opts.stepTimes?.length
    ? opts.stepTimes
    : (() => {
        const count = opts.steps ?? 3;
        const interval = opts.interval ?? 0.62;
        return Array.from({ length: count }, (_, idx) => 0.04 + idx * interval);
      })();

  const lastStep = stepTimes[stepTimes.length - 1] ?? 0;
  const dur = Math.max(opts.duration ?? lastStep + 0.48, lastStep + 0.42);
  const rng = mulberry32(opts.seed ?? 4303);
  const buf = new Float64Array(Math.round(dur * SAMPLE_RATE));

  stepTimes.forEach((tStep, idx) => {
    // Alternate slight left/right weight and board pitch for natural human/boot cadence
    const isRight = idx % 2 === 0;
    const weight = (isRight ? 1.0 : 0.86) * (0.94 + 0.12 * rng());
    const boardPitch = isRight ? 88 : 97;

    // 1. Heel strike on hollow hardwood floorboard
    addModalImpact(buf, tStep, rng, {
      durationSec: 0.22,
      gain: 0.95 * weight,
      noiseFreq: 1350 + (isRight ? 0 : 180),
      noiseQ: 1.5,
      noiseDecay: 135,
      noiseGain: 0.62,
      modes: [
        { freq: boardPitch, freqEnd: boardPitch * 0.62, pitchDrop: 18, decay: 26, gain: 0.78 },
        { freq: boardPitch * 2.15, decay: 48, gain: 0.34 },
        { freq: 410 + idx * 18, decay: 72, gain: 0.16 },
      ],
    });

    // 2. Forefoot / sole roll ~70ms after heel strike
    addModalImpact(buf, tStep + 0.068 + rng() * 0.014, rng, {
      durationSec: 0.18,
      gain: 0.58 * weight,
      noiseFreq: 1950,
      noiseQ: 1.3,
      noiseDecay: 95,
      noiseGain: 0.55,
      modes: [
        { freq: boardPitch * 1.18, freqEnd: boardPitch * 0.78, pitchDrop: 20, decay: 32, gain: 0.52 },
        { freq: 295, decay: 58, gain: 0.2 },
      ],
    });

    // 3. Subtle floorboard wood-settle micro-creak on heavy steps (very soft, realistic)
    if (idx === 0 || idx === 2) {
      const svf = createSVF();
      const cStart = Math.round((tStep + 0.05) * SAMPLE_RATE);
      const cLen = Math.round(0.16 * SAMPLE_RATE);
      for (let k = 0; k < cLen; k++) {
        const bi = cStart + k;
        if (bi < 0 || bi >= buf.length) continue;
        const u = k / cLen;
        const env = Math.sin(Math.PI * u) * 0.12 * weight;
        const nSample = gaussianNoise(rng);
        const f = 520 - 110 * u;
        buf[bi] += svf.step(nSample, f, 9.0).band * env;
      }
    }
  });

  return masterBuffer(applyRoomAcoustics(buf, 0.26), opts.peak ?? 0.78);
}

function synthesizeImpactThud(opts) {
  const dur = opts.duration ?? 0.65;
  const rng = mulberry32(opts.seed ?? 4404);
  const buf = new Float64Array(Math.round(dur * SAMPLE_RATE));
  addModalImpact(buf, 0.01, rng, {
    durationSec: dur - 0.02,
    gain: 1.0,
    noiseFreq: 680,
    noiseQ: 1.1,
    noiseDecay: 42,
    noiseGain: 0.55,
    modes: [
      { freq: 95, freqEnd: 38, pitchDrop: 12, decay: 11, gain: 0.95 },
      { freq: 180, freqEnd: 85, pitchDrop: 18, decay: 22, gain: 0.42 },
    ],
  });
  return masterBuffer(applyRoomAcoustics(buf, 0.3), opts.peak ?? 0.88);
}

function synthesizeWhooshCinematic(opts) {
  const dur = opts.duration ?? 0.9;
  const rng = mulberry32(opts.seed ?? 4505);
  const n = Math.round(dur * SAMPLE_RATE);
  const buf = new Float64Array(n);
  const svf1 = createSVF();
  const svf2 = createSVF();
  for (let i = 0; i < n; i++) {
    const u = i / n;
    const env = Math.pow(Math.sin(Math.PI * u), 1.4);
    const white = gaussianNoise(rng);
    const fSweep = 160 + 1350 * Math.pow(Math.sin(Math.PI * u), 1.8);
    const body = svf1.step(white, fSweep, 2.2).band;
    const sub = svf2.step(white, 95 + 60 * env, 0.9).low;
    buf[i] = (body * 0.72 + sub * 0.55) * env;
  }
  return masterBuffer(applyRoomAcoustics(buf, 0.25), opts.peak ?? 0.84);
}

function synthesizeRoomTone(opts) {
  const dur = opts.duration ?? 5.0;
  const rng = mulberry32(opts.seed ?? 4606);
  const n = Math.round(dur * SAMPLE_RATE);
  const buf = new Float64Array(n);
  const svf = createSVF();
  let brown = 0;
  for (let i = 0; i < n; i++) {
    brown = 0.985 * brown + 0.015 * gaussianNoise(rng);
    buf[i] = svf.step(brown, 260, 0.7).low;
  }
  return masterBuffer(buf, opts.peak ?? 0.14, 150, 150);
}

const PRESETS = {
  door_latch: {
    description: 'Crisp indoor brass door knob turn + latch bolt click-clack (0.42s default)',
    defaultDuration: 0.42,
    fn: synthesizeDoorLatch,
  },
  door_open_creak: {
    description: 'Multi-stage wooden door opening: brass latch click + organic wood-filtered hinge creak + air whoosh + soft settle (1.45s default)',
    defaultDuration: 1.45,
    fn: synthesizeDoorOpenCreak,
  },
  wood_footsteps: {
    description: 'Realistic indoor hardwood-floor boot footsteps with heel-toe roll & subtle board resonance (--steps, --interval, --step-times)',
    defaultDuration: 1.8,
    fn: synthesizeWoodFootsteps,
  },
  impact_thud: {
    description: 'Heavy cinematic low-end wooden/body impact thud (0.65s default)',
    defaultDuration: 0.65,
    fn: synthesizeImpactThud,
  },
  whoosh_cinematic: {
    description: 'Sweeping bandpass camera whip / transition air whoosh (0.90s default)',
    defaultDuration: 0.9,
    fn: synthesizeWhooshCinematic,
  },
  room_tone: {
    description: 'Warm indoor living-room ambient air bed for subtle natural continuity (5.0s default)',
    defaultDuration: 5.0,
    fn: synthesizeRoomTone,
  },
};

/* -------------------------------------------------------------------------- */
/* WAV Encoder & RIFF Inspector                                               */
/* -------------------------------------------------------------------------- */

function writeWav16Mono(filePath, samples, sampleRate = SAMPLE_RATE) {
  const numSamples = samples.length;
  const dataBytes = numSamples * 2;
  const header = Buffer.alloc(44);
  header.write('RIFF', 0);
  header.writeUInt32LE(36 + dataBytes, 4);
  header.write('WAVE', 8);
  header.write('fmt ', 12);
  header.writeUInt32LE(16, 16); // PCM
  header.writeUInt16LE(1, 20); // format = PCM
  header.writeUInt16LE(1, 22); // mono
  header.writeUInt32LE(sampleRate, 24);
  header.writeUInt32LE(sampleRate * 2, 28);
  header.writeUInt16LE(2, 32);
  header.writeUInt16LE(16, 34);
  header.write('data', 36);
  header.writeUInt32LE(dataBytes, 40);

  const pcm = Buffer.alloc(dataBytes);
  for (let i = 0; i < numSamples; i++) {
    const s = Math.max(-1, Math.min(1, samples[i]));
    pcm.writeInt16LE(Math.round(s * 32767), i * 2);
  }

  mkdirSync(path.dirname(path.resolve(filePath)), { recursive: true });
  writeFileSync(filePath, Buffer.concat([header, pcm]));
  return {
    path: path.resolve(filePath),
    sampleRate,
    channels: 1,
    samples: numSamples,
    durationSec: Number((numSamples / sampleRate).toFixed(3)),
    sizeBytes: 44 + dataBytes,
  };
}

function inspectWav(filePath) {
  const buf = readFileSync(filePath);
  if (buf.toString('ascii', 0, 4) !== 'RIFF' || buf.toString('ascii', 8, 12) !== 'WAVE') {
    throw new Error(`Not a valid RIFF WAVE file: ${filePath}`);
  }
  let channels = 1;
  let sampleRate = 44100;
  let bitsPerSample = 16;
  let dataBytes = 0;
  let offset = 12;
  while (offset + 8 <= buf.length) {
    const id = buf.toString('ascii', offset, offset + 4);
    const size = buf.readUInt32LE(offset + 4);
    if (id === 'fmt ') {
      channels = buf.readUInt16LE(offset + 10);
      sampleRate = buf.readUInt32LE(offset + 12);
      bitsPerSample = buf.readUInt16LE(offset + 22);
    } else if (id === 'data') {
      dataBytes = size;
    }
    offset += 8 + size + (size % 2);
  }
  const bytesPerFrame = Math.max(1, channels * (bitsPerSample / 8));
  const durationSec = Number((dataBytes / bytesPerFrame / sampleRate).toFixed(3));
  return {
    path: path.resolve(filePath),
    channels,
    sampleRate,
    bitsPerSample,
    durationSec,
    sizeBytes: buf.length,
  };
}

/* -------------------------------------------------------------------------- */
/* CLI                                                                        */
/* -------------------------------------------------------------------------- */

function parseFlags(args) {
  const out = { _: [] };
  for (let i = 0; i < args.length; i++) {
    const a = args[i];
    if (a.startsWith('--')) {
      const key = a.slice(2);
      const next = args[i + 1];
      if (next !== undefined && !next.startsWith('--')) {
        out[key] = next;
        i++;
      } else {
        out[key] = true;
      }
    } else {
      out._.push(a);
    }
  }
  return out;
}

const [, , cmd, ...rest] = process.argv;
const flags = parseFlags(rest);

if (!cmd || cmd === 'help' || cmd === '--help') {
  console.log('Frame-Gen Studio SFX Generator\n');
  console.log('Commands:');
  console.log('  list');
  console.log('  generate <preset> --out <path.wav> [--duration 1.4] [--steps 3] [--interval 0.62] [--step-times "0.1,0.72,1.35"] [--seed 42] [--peak 0.82]');
  console.log('  info <path.wav> [--start-sec 8.2] [--gain 0.85]');
  process.exit(0);
}

if (cmd === 'list') {
  for (const [name, p] of Object.entries(PRESETS)) {
    console.log(`${name.padEnd(18)} (${p.defaultDuration}s) — ${p.description}`);
  }
  process.exit(0);
}

if (cmd === 'generate') {
  const presetName = flags._[0];
  const preset = PRESETS[presetName];
  if (!preset) {
    console.error(`Unknown SFX preset "${presetName}". Available: ${Object.keys(PRESETS).join(', ')}`);
    process.exit(1);
  }
  const outPath = flags.out || `sfx-${presetName}.wav`;
  const stepTimes = typeof flags['step-times'] === 'string'
    ? flags['step-times'].split(',').map((s) => Number(s.trim())).filter((n) => Number.isFinite(n) && n >= 0)
    : undefined;
  const samples = preset.fn({
    duration: flags.duration !== undefined ? Number(flags.duration) : undefined,
    steps: flags.steps !== undefined ? Number(flags.steps) : undefined,
    interval: flags.interval !== undefined ? Number(flags.interval) : undefined,
    stepTimes,
    seed: flags.seed !== undefined ? Number(flags.seed) : undefined,
    peak: flags.peak !== undefined ? Number(flags.peak) : undefined,
  });
  const meta = writeWav16Mono(outPath, samples);
  console.log(JSON.stringify({ preset: presetName, ...meta }, null, 2));
  process.exit(0);
}

if (cmd === 'info') {
  const wavPath = flags._[0];
  if (!wavPath) {
    console.error('Usage: generate_sfx.mjs info <path.wav> [--start-sec 0] [--gain 0.85]');
    process.exit(1);
  }
  const meta = inspectWav(wavPath);
  const startSec = flags['start-sec'] !== undefined ? Number(flags['start-sec']) : 0;
  const gain = flags.gain !== undefined ? Number(flags.gain) : 0.85;
  const relSrc = wavPath.replace(/\\/g, '/');
  console.log(JSON.stringify({
    ...meta,
    audioTrackSnippet: {
      id: `sfx_${path.basename(wavPath, path.extname(wavPath)).replace(/[^a-zA-Z0-9_-]+/g, '_')}`,
      type: 'external',
      role: 'sfx',
      src: relSrc,
      startSec,
      durationSec: meta.durationSec,
      gain,
    },
  }, null, 2));
  process.exit(0);
}

console.error(`Unknown command: ${cmd}`);
process.exit(1);
