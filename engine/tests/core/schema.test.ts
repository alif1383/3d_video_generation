import { describe, expect, it } from 'vitest';
import {
  WAN_DEFAULT_FPS,
  WAN_DEFAULT_FRAMES,
  WAN_DEFAULT_HEIGHT,
  WAN_DEFAULT_WIDTH,
  WAN_LONG_FRAMES,
  computeEffectiveFrameGenFps,
  computeKeyframeSlotIndices,
  computePairTimesteps,
  computeProjectDurationSec,
  computeShotDurationSec,
  computeShotTimeline,
  computeTotalInterpolatedFrames,
  getShotKeyframeCount,
  isValidVideoGenDimension,
  isValidWanFrameCount,
  mapTimeToFrameIndex,
  normalizeWanFrameCount,
  resolveProjectThemeId,
  resolveShotAtTime,
  validateProjectManifest,
} from '../../src/core/schema.js';
import type {
  ContactSheetShot,
  FrameSequenceShot,
  ParallaxStillShot,
  ProjectManifest,
  TitleCardShot,
  VideoGenConfig,
} from '../../src/core/types.js';

function makeValidManifest(): ProjectManifest {
  return {
    version: 1,
    id: 'vice-sunset-chase',
    title: 'Vice Sunset Chase',
    theme: 'gta-vice',
    width: 1280,
    height: 720,
    fps: 30,
    defaultVfx: {
      bloom: 0.35,
      grain: 0.12,
      vignette: 0.25,
      casSharpen: 0.4,
      letterboxRatio: 0.08,
    },
    shots: [
      {
        id: 'intro_card',
        type: 'title_card',
        durationSec: 2.0,
        title: 'VICE SUNSET CHASE',
        subtitle: 'RX 9070 XT Neural Frame-Gen Demo',
        transitionOut: { type: 'crossfade', durationSec: 0.4 },
      },
      {
        id: 'duo_establish',
        type: 'parallax_still',
        src: 'assets/duo-establish.jpg',
        durationSec: 3.0,
        camera: {
          zoomStart: 1.0,
          zoomEnd: 1.12,
          panXStart: -0.02,
          panXEnd: 0.02,
          easing: 'easeInOut',
          speedRamp: [
            { t: 0, speed: 1.0 },
            { t: 0.5, speed: 0.5 },
            { t: 1, speed: 1.5 },
          ],
        },
        transitionIn: { type: 'crossfade', durationSec: 0.4 },
      },
      {
        id: 'bridge_chase_sheet',
        type: 'contact_sheet',
        src: 'assets/bridge-chase-3x3.jpg',
        grid: {
          cols: 3,
          rows: 3,
          readingOrder: 'row-major',
        },
        sourceFps: 5,
        loopCount: 2,
        pingPong: false,
        frameGen: {
          enabled: true,
          backend: 'rife-ncnn-vulkan',
          model: 'rife-v4.26',
          inbetweens: 3,
          gpuId: 0,
          upscale: {
            enabled: true,
            scale: 2,
            stage: 'pre',
            model: 'realesr-animevideov3',
          },
        },
        hud: {
          enabled: true,
          style: 'gta-gameplay',
          wantedStars: 3,
          speedStartMph: 98,
          speedEndMph: 142,
          health: 0.9,
          armor: 0.75,
        },
      },
      {
        id: 'ocean_drive_seq',
        type: 'frame_sequence',
        framesDir: 'assets/ocean-frames',
        frameCount: 12,
        sourceFps: 6,
        pingPong: true,
        loopCount: 1,
      },
    ],
    audioTracks: [
      {
        id: 'bgm_synthwave',
        type: 'procedural',
        role: 'bgm',
        cue: 'miami-synthwave-bgm',
        startSec: 0,
        durationSec: 11.8,
        gain: 0.6,
        fadeInSec: 0.5,
        fadeOutSec: 1.0,
        duckOnVoiceover: true,
        duckGain: 0.25,
      },
      {
        id: 'vo_dispatch_01',
        type: 'external',
        role: 'voiceover',
        src: 'audio/voiceovers/vo_dispatch_01.wav',
        startSec: 2.2,
        durationSec: 2.4,
        gain: 1.0,
        speaker: 'Dispatch',
      },
    ],
    subtitles: [
      {
        id: 'sub_01',
        startSec: 2.2,
        endSec: 4.6,
        speaker: 'Dispatch',
        text: 'All units, high-speed pursuit heading east on Vice Bridge.',
        speakerColor: '#ff5c8a',
        shotId: 'duo_establish',
      },
    ],
    voiceover: {
      model: 'gemini-3.8-flash-tts',
      speakers: [
        { name: 'Dispatch', voice: 'Kore', stylePrompt: 'tense police radio' },
        { name: 'Lucia', voice: 'Aoede' },
      ],
      lines: [
        {
          id: 'vo_dispatch_01',
          startSec: 2.2,
          maxEndSec: 4.9,
          shotId: 'duo_establish',
          speaker: 'Dispatch',
          gain: 1.0,
          text: 'All units, high-speed pursuit heading east on Vice Bridge.',
        },
        {
          id: 'vo_duo_banter_02',
          startSec: 5.2,
          maxEndSec: 8.0,
          shotId: 'bridge_chase_sheet',
          gain: 1.05,
          speakers: [
            { name: 'Lucia', voice: 'Aoede' },
            { name: 'Jason', voice: 'Fenrir' },
          ],
          text: 'Lucia: Hold on, bridge is hot!\nJason: Floor it!',
        },
      ],
    },
  };
}

describe('computeTotalInterpolatedFrames', () => {
  it('handles K <= 1 safely across all M values (including fractional K in (0, 1))', () => {
    for (const m of [0, 1, 2, 3, 5, 7]) {
      expect(computeTotalInterpolatedFrames(0, m)).toBe(0);
      expect(computeTotalInterpolatedFrames(0.5, m)).toBe(0);
      expect(computeTotalInterpolatedFrames(-3, m)).toBe(0);
      expect(computeTotalInterpolatedFrames(Number.NaN, m)).toBe(0);
      expect(computeTotalInterpolatedFrames(1, m)).toBe(1);
    }
  });

  it('computes (K - 1) * (M + 1) + 1 across K in {9, 12, 16} and M in {0, 1, 2, 3, 5, 7}', () => {
    const expectedByK: Record<number, Record<number, number>> = {
      9: { 0: 9, 1: 17, 2: 25, 3: 33, 5: 49, 7: 65 },
      12: { 0: 12, 1: 23, 2: 34, 3: 45, 5: 67, 7: 89 },
      16: { 0: 16, 1: 31, 2: 46, 3: 61, 5: 91, 7: 121 },
    };

    for (const [kStr, byM] of Object.entries(expectedByK)) {
      const k = Number(kStr);
      for (const [mStr, expected] of Object.entries(byM)) {
        const m = Number(mStr);
        expect(computeTotalInterpolatedFrames(k, m)).toBe(expected);
      }
    }
  });

  it('rejects negative or non-integer inbetweens', () => {
    expect(() => computeTotalInterpolatedFrames(9, -1)).toThrow(RangeError);
    expect(() => computeTotalInterpolatedFrames(9, 1.5)).toThrow(RangeError);
    expect(() => computeTotalInterpolatedFrames(9, Number.NaN)).toThrow(RangeError);
    expect(() => computeTotalInterpolatedFrames(9, Number.POSITIVE_INFINITY)).toThrow(RangeError);
  });
});

describe('computeEffectiveFrameGenFps', () => {
  it('computes sourceFps * (M + 1) accurately for benchmark and trailer rates', () => {
    expect(computeEffectiveFrameGenFps(5, 0)).toBe(5);
    expect(computeEffectiveFrameGenFps(5, 1)).toBe(10);
    expect(computeEffectiveFrameGenFps(5, 2)).toBe(15);
    expect(computeEffectiveFrameGenFps(5, 3)).toBe(20);
    expect(computeEffectiveFrameGenFps(5, 5)).toBe(30);
    expect(computeEffectiveFrameGenFps(5, 7)).toBe(40);
    expect(computeEffectiveFrameGenFps(1.8, 3)).toBeCloseTo(7.2, 10);
  });

  it('throws on invalid sourceFps or inbetweens', () => {
    expect(() => computeEffectiveFrameGenFps(0, 3)).toThrow(RangeError);
    expect(() => computeEffectiveFrameGenFps(-5, 3)).toThrow(RangeError);
    expect(() => computeEffectiveFrameGenFps(Number.NaN, 3)).toThrow(RangeError);
    expect(() => computeEffectiveFrameGenFps(5, -1)).toThrow(RangeError);
    expect(() => computeEffectiveFrameGenFps(5, 2.2)).toThrow(RangeError);
  });
});

describe('computeKeyframeSlotIndices', () => {
  it('handles K <= 0, fractional K in (0, 1), and K = 1 boundaries', () => {
    expect(computeKeyframeSlotIndices(0, 3)).toEqual([]);
    expect(computeKeyframeSlotIndices(0.5, 0)).toEqual([]);
    expect(computeKeyframeSlotIndices(-2, 0)).toEqual([]);
    expect(computeKeyframeSlotIndices(1, 0)).toEqual([0]);
    expect(computeKeyframeSlotIndices(1, 5)).toEqual([0]);
  });

  it('returns exact verbatim keyframe slots for K in {9, 12, 16} and M in {0, 1, 2, 3, 5, 7}', () => {
    expect(computeKeyframeSlotIndices(9, 0)).toEqual([0, 1, 2, 3, 4, 5, 6, 7, 8]);
    expect(computeKeyframeSlotIndices(9, 3)).toEqual([0, 4, 8, 12, 16, 20, 24, 28, 32]);
    expect(computeKeyframeSlotIndices(9, 5)).toEqual([0, 6, 12, 18, 24, 30, 36, 42, 48]);

    for (const k of [1, 9, 12, 16]) {
      for (const m of [0, 1, 2, 3, 5, 7]) {
        const slots = computeKeyframeSlotIndices(k, m);
        expect(slots).toHaveLength(k);
        expect(slots[0]).toBe(0);
        expect(slots[k - 1]).toBe(computeTotalInterpolatedFrames(k, m) - 1);
        for (let i = 1; i < slots.length; i++) {
          expect(slots[i] - slots[i - 1]).toBe(m + 1);
        }
      }
    }
  });

  it('rejects invalid inbetweens', () => {
    expect(() => computeKeyframeSlotIndices(9, -1)).toThrow(RangeError);
    expect(() => computeKeyframeSlotIndices(9, 0.5)).toThrow(RangeError);
  });
});

describe('computePairTimesteps', () => {
  it('returns exact evenly-spaced timesteps in (0, 1) for M in {0, 1, 2, 3, 5, 7}', () => {
    expect(computePairTimesteps(0)).toEqual([]);
    expect(computePairTimesteps(1)).toEqual([0.5]);
    expect(computePairTimesteps(3)).toEqual([0.25, 0.5, 0.75]);
    expect(computePairTimesteps(7)).toEqual([0.125, 0.25, 0.375, 0.5, 0.625, 0.75, 0.875]);

    for (const m of [2, 5]) {
      const steps = computePairTimesteps(m);
      expect(steps).toHaveLength(m);
      for (let i = 0; i < m; i++) {
        expect(steps[i]).toBeCloseTo((i + 1) / (m + 1), 12);
        expect(steps[i]).toBeGreaterThan(0);
        expect(steps[i]).toBeLessThan(1);
        expect(steps[i] + steps[m - 1 - i]).toBeCloseTo(1, 12);
        if (i > 0) {
          expect(steps[i]).toBeGreaterThan(steps[i - 1]);
        }
      }
    }
  });

  it('rejects negative or non-integer M', () => {
    expect(() => computePairTimesteps(-1)).toThrow(RangeError);
    expect(() => computePairTimesteps(2.5)).toThrow(RangeError);
  });
});

describe('computeShotDurationSec and fencepost invariance', () => {
  it('handles title_card and parallax_still durations', () => {
    const title: TitleCardShot = {
      id: 't1',
      type: 'title_card',
      durationSec: 2.5,
      title: 'Intro',
    };
    const still: ParallaxStillShot = {
      id: 'p1',
      type: 'parallax_still',
      src: 'a.jpg',
      durationSec: 4.0,
    };
    const zeroStill: ParallaxStillShot = {
      id: 'p0',
      type: 'parallax_still',
      src: 'a.jpg',
      durationSec: -1,
    };

    expect(computeShotDurationSec(title)).toBe(2.5);
    expect(computeShotDurationSec(still)).toBe(4.0);
    expect(computeShotDurationSec(zeroStill)).toBe(0);
  });

  it('computes exact fencepost durations for contact_sheet with standard, loopCount, pingPong, explicit override, and K<=1 guard', () => {
    const baseSheet: ContactSheetShot = {
      id: 's1',
      type: 'contact_sheet',
      src: 'sheet.jpg',
      grid: { cols: 3, rows: 3 },
      sourceFps: 5,
    };

    // Standard K=9 at 5 FPS -> (9-1)/5 = 1.6s
    expect(computeShotDurationSec(baseSheet)).toBeCloseTo(1.6, 10);
    // Looped 2x -> 3.2s
    expect(computeShotDurationSec({ ...baseSheet, loopCount: 2 })).toBeCloseTo(3.2, 10);
    // Ping-pong 1x -> 2*(9-1)/5 = 3.2s
    expect(computeShotDurationSec({ ...baseSheet, pingPong: true })).toBeCloseTo(3.2, 10);
    // Ping-pong 2x -> 6.4s
    expect(computeShotDurationSec({ ...baseSheet, pingPong: true, loopCount: 2 })).toBeCloseTo(
      6.4,
      10,
    );
    // Explicit durationSec overrides derived fencepost math
    expect(computeShotDurationSec({ ...baseSheet, durationSec: 5.25 })).toBe(5.25);

    // K=12 via 4x3 and K=16 via 4x4
    expect(computeShotDurationSec({ ...baseSheet, grid: { cols: 4, rows: 3 } })).toBeCloseTo(
      11 / 5,
      10,
    );
    expect(computeShotDurationSec({ ...baseSheet, grid: { cols: 4, rows: 4 } })).toBeCloseTo(
      15 / 5,
      10,
    );

    // cellIndices and frameCount overrides
    expect(
      getShotKeyframeCount({ ...baseSheet, grid: { cols: 4, rows: 4, frameCount: 10 } }),
    ).toBe(10);
    expect(
      getShotKeyframeCount({
        ...baseSheet,
        grid: { cols: 3, rows: 3, cellIndices: [0, 2, 4, 6, 8] },
      }),
    ).toBe(5);
    expect(
      computeShotDurationSec({
        ...baseSheet,
        grid: { cols: 3, rows: 3, cellIndices: [0, 2, 4, 6, 8] },
      }),
    ).toBeCloseTo(4 / 5, 10);

    // K = 1 guard: holds single frame for (1 / sourceFps) * loopCount instead of 0
    expect(
      computeShotDurationSec({ ...baseSheet, grid: { cols: 1, rows: 1 }, loopCount: 1 }),
    ).toBeCloseTo(0.2, 10);
    expect(
      computeShotDurationSec({ ...baseSheet, grid: { cols: 1, rows: 1 }, loopCount: 3 }),
    ).toBeCloseTo(0.6, 10);

    // K = 0 guard
    expect(computeShotDurationSec({ ...baseSheet, grid: { cols: 0, rows: 3 } })).toBe(0);
  });

  it('preserves strict duration invariance across all M values', () => {
    const sourceFps = 5;
    for (const k of [9, 12, 16]) {
      const shot: FrameSequenceShot = {
        id: `seq_${k}`,
        type: 'frame_sequence',
        framesDir: 'frames',
        frameCount: k,
        sourceFps,
      };
      const baseDuration = computeShotDurationSec(shot);
      for (const m of [0, 1, 2, 3, 5, 7]) {
        const totalN = computeTotalInterpolatedFrames(k, m);
        const effFps = computeEffectiveFrameGenFps(sourceFps, m);
        expect((totalN - 1) / effFps).toBeCloseTo(baseDuration, 12);
      }
    }
  });

  it('handles frame_sequence with frameFiles, pingPong, loopCount, explicit override, and K<=1', () => {
    const seq: FrameSequenceShot = {
      id: 'seq1',
      type: 'frame_sequence',
      framesDir: 'frames',
      frameCount: 12,
      sourceFps: 6,
      pingPong: true,
      loopCount: 1,
    };
    // 2*(12-1)/6 = 22/6
    expect(computeShotDurationSec(seq)).toBeCloseTo(22 / 6, 10);
    // frameFiles takes precedence over frameCount
    expect(
      computeShotDurationSec({
        ...seq,
        pingPong: false,
        frameFiles: ['01.png', '02.png', '03.png', '04.png'],
      }),
    ).toBeCloseTo(3 / 6, 10);
    // K = 1 guard
    expect(computeShotDurationSec({ ...seq, frameCount: 1, loopCount: 2 })).toBeCloseTo(2 / 6, 10);
    // K = 0 guard
    expect(computeShotDurationSec({ ...seq, frameCount: 0 })).toBe(0);
    // Explicit override
    expect(computeShotDurationSec({ ...seq, durationSec: 4.5 })).toBe(4.5);
  });
});

describe('computeProjectDurationSec, computeShotTimeline, and resolveShotAtTime', () => {
  it('sums sequential shot durations and resolves exact boundaries cleanly', () => {
    const manifest = makeValidManifest();
    // Shot 0: 2.0s [0, 2.0)
    // Shot 1: 3.0s [2.0, 5.0)
    // Shot 2: 3x3 @ 5fps, loopCount 2 -> 3.2s [5.0, 8.2)
    // Shot 3: 12 frames @ 6fps, pingPong -> 22/6 = 3.666666...s [8.2, 11.866666...)
    const expectedTotal = 2.0 + 3.0 + 3.2 + 22 / 6;
    expect(computeProjectDurationSec(manifest)).toBeCloseTo(expectedTotal, 10);

    const timeline = computeShotTimeline(manifest);
    expect(timeline).toHaveLength(4);
    expect(timeline[2].startSec).toBeCloseTo(5.0, 10);
    expect(timeline[2].endSec).toBeCloseTo(8.2, 10);

    // Negative time clamps to first shot at 0
    const beforeStart = resolveShotAtTime(manifest, -5);
    expect(beforeStart?.shot.id).toBe('intro_card');
    expect(beforeStart?.localTimeSec).toBe(0);
    expect(beforeStart?.progress).toBe(0);

    // Mid shot 0
    const mid0 = resolveShotAtTime(manifest, 1.0);
    expect(mid0?.shot.id).toBe('intro_card');
    expect(mid0?.shotIndex).toBe(0);
    expect(mid0?.localTimeSec).toBeCloseTo(1.0, 10);
    expect(mid0?.progress).toBeCloseTo(0.5, 10);

    // Exact boundary between shot 0 and shot 1 enters shot 1 cleanly
    const boundary01 = resolveShotAtTime(manifest, 2.0);
    expect(boundary01?.shot.id).toBe('duo_establish');
    expect(boundary01?.shotIndex).toBe(1);
    expect(boundary01?.localTimeSec).toBeCloseTo(0, 10);
    expect(boundary01?.progress).toBeCloseTo(0, 10);

    // Mid contact_sheet shot
    const mid2 = resolveShotAtTime(manifest, 6.6);
    expect(mid2?.shot.id).toBe('bridge_chase_sheet');
    expect(mid2?.localTimeSec).toBeCloseTo(1.6, 10);
    expect(mid2?.progress).toBeCloseTo(0.5, 10);

    // Exact end and past end clamp to last shot at progress 1
    const atEnd = resolveShotAtTime(manifest, expectedTotal);
    expect(atEnd?.shot.id).toBe('ocean_drive_seq');
    expect(atEnd?.progress).toBe(1);

    const pastEnd = resolveShotAtTime(manifest, expectedTotal + 100);
    expect(pastEnd?.shot.id).toBe('ocean_drive_seq');
    expect(pastEnd?.progress).toBe(1);
    expect(pastEnd?.localTimeSec).toBeCloseTo(22 / 6, 10);

    // Non-finite time clamps safely to start
    const nanTime = resolveShotAtTime(manifest, Number.NaN);
    expect(nanTime?.shot.id).toBe('intro_card');
    expect(nanTime?.localTimeSec).toBe(0);
    expect(nanTime?.progress).toBe(0);
  });

  it('skips zero-duration shots and returns null when there are no positive-duration shots', () => {
    const empty: ProjectManifest = {
      id: 'empty',
      title: 'Empty',
      width: 1280,
      height: 720,
      fps: 30,
      shots: [],
    };
    expect(computeProjectDurationSec(empty)).toBe(0);
    expect(resolveShotAtTime(empty, 0)).toBeNull();

    const withZero: ProjectManifest = {
      id: 'with-zero',
      title: 'With Zero',
      width: 1280,
      height: 720,
      fps: 30,
      shots: [
        { id: 'zero', type: 'title_card', durationSec: 0, title: 'Zero' },
        { id: 'real', type: 'title_card', durationSec: 2.0, title: 'Real' },
      ],
    };
    const resolved = resolveShotAtTime(withZero, 0);
    expect(resolved?.shot.id).toBe('real');
    expect(resolved?.shotIndex).toBe(1);
    expect(resolved?.localTimeSec).toBe(0);
  });
});

describe('mapTimeToFrameIndex', () => {
  it('handles degenerate boundaries safely', () => {
    expect(mapTimeToFrameIndex(0.5, 1.6, 0)).toBe(0);
    expect(mapTimeToFrameIndex(0.5, 1.6, 1)).toBe(0);
    expect(mapTimeToFrameIndex(0.5, 0, 9)).toBe(0);
    expect(mapTimeToFrameIndex(Number.NaN, 1.6, 9)).toBe(0);
    expect(mapTimeToFrameIndex(-1.0, 1.6, 9)).toBe(0);
    expect(mapTimeToFrameIndex(5.0, 1.6, 9)).toBe(8);
  });

  it('maps every frame 1-to-1 with zero skips or duplicates at exact RIFE rates', () => {
    // K=9, M=3 -> 33 frames over 1.6s sampled at 20 FPS
    const seq20: number[] = [];
    for (let i = 0; i <= 32; i++) {
      seq20.push(mapTimeToFrameIndex(i / 20, 1.6, 33, false, 1));
    }
    expect(seq20).toEqual(Array.from({ length: 33 }, (_, i) => i));

    // K=9, M=5 -> 49 frames over 1.6s sampled at 30 FPS
    const seq30: number[] = [];
    for (let i = 0; i <= 48; i++) {
      seq30.push(mapTimeToFrameIndex(i / 30, 1.6, 49, false, 1));
    }
    expect(seq30).toEqual(Array.from({ length: 49 }, (_, i) => i));
  });

  it('handles standard looping accurately across loop boundaries (including IEEE-754 wrap cases for loops = 4, 6, 7)', () => {
    // N=9, duration=3.2s, loopCount=2 (1.6s per loop)
    expect(mapTimeToFrameIndex(0.0, 3.2, 9, false, 2)).toBe(0);
    expect(mapTimeToFrameIndex(0.8, 3.2, 9, false, 2)).toBe(4);
    expect(mapTimeToFrameIndex(1.59, 3.2, 9, false, 2)).toBe(8);
    expect(mapTimeToFrameIndex(1.6, 3.2, 9, false, 2)).toBe(0);
    expect(mapTimeToFrameIndex(2.4, 3.2, 9, false, 2)).toBe(4);
    expect(mapTimeToFrameIndex(3.2, 3.2, 9, false, 2)).toBe(8);

    // Explicit IEEE-754 interior boundary regressions (loops = 4, 6, 7)
    expect(mapTimeToFrameIndex(4.8, 6.4, 49, false, 4)).toBe(0);
    for (const loops of [4, 6, 7]) {
      const loopDur = 1.6;
      const totalDur = loops * loopDur;
      for (let k = 1; k < loops; k++) {
        expect(mapTimeToFrameIndex(k * loopDur, totalDur, 49, false, loops)).toBe(0);
      }
      expect(mapTimeToFrameIndex(totalDur, totalDur, 49, false, loops)).toBe(48);
    }
  });

  it('handles pingPong turnaround smoothly for 1 loop and 2 loops', () => {
    // N=9, duration=3.2s, pingPong=true, loopCount=1
    expect(mapTimeToFrameIndex(0.0, 3.2, 9, true, 1)).toBe(0);
    expect(mapTimeToFrameIndex(0.8, 3.2, 9, true, 1)).toBe(4);
    expect(mapTimeToFrameIndex(1.6, 3.2, 9, true, 1)).toBe(8);
    expect(mapTimeToFrameIndex(2.4, 3.2, 9, true, 1)).toBe(4);
    expect(mapTimeToFrameIndex(3.2, 3.2, 9, true, 1)).toBe(0);

    // N=9, duration=6.4s, pingPong=true, loopCount=2
    expect(mapTimeToFrameIndex(0.0, 6.4, 9, true, 2)).toBe(0);
    expect(mapTimeToFrameIndex(1.6, 6.4, 9, true, 2)).toBe(8);
    expect(mapTimeToFrameIndex(3.2, 6.4, 9, true, 2)).toBe(0);
    expect(mapTimeToFrameIndex(4.8, 6.4, 9, true, 2)).toBe(8);
    expect(mapTimeToFrameIndex(6.4, 6.4, 9, true, 2)).toBe(0);
  });

  it('handles fractional loopCount cleanly at end of shot', () => {
    // loopCount = 1.5 -> at u=1, cycleU=0.5 -> middle frame for standard, N-1 for pingPong
    expect(mapTimeToFrameIndex(2.4, 2.4, 9, false, 1.5)).toBe(4);
    expect(mapTimeToFrameIndex(2.4, 2.4, 9, true, 1.5)).toBe(8);
  });
});

describe('resolveProjectThemeId', () => {
  it('prefers theme, falls back to stylePreset, and defaults to gta-vice', () => {
    expect(resolveProjectThemeId({ theme: 'anime-action', stylePreset: 'gta-vice' })).toBe(
      'anime-action',
    );
    expect(resolveProjectThemeId({ stylePreset: 'cyberpunk-hud' })).toBe('cyberpunk-hud');
    expect(resolveProjectThemeId({})).toBe('gta-vice');
  });
});

describe('validateProjectManifest', () => {
  it('accepts a complete valid manifest with all 4 shot types, frameGen, upscale, audio, subtitles, and voiceover', () => {
    const manifest = makeValidManifest();
    const res = validateProjectManifest(manifest);
    expect(res.valid).toBe(true);
    expect(res.errors).toEqual([]);
    expect(res.manifest?.id).toBe('vice-sunset-chase');
  });

  it('accepts backward-compatible stylePreset without theme', () => {
    const manifest = makeValidManifest();
    delete manifest.theme;
    manifest.stylePreset = 'cinema-clean';
    const res = validateProjectManifest(manifest);
    expect(res.valid).toBe(true);
    expect(res.errors).toEqual([]);
  });

  it('rejects non-object inputs and missing required top-level fields', () => {
    expect(validateProjectManifest(null).valid).toBe(false);
    expect(validateProjectManifest([]).valid).toBe(false);
    expect(validateProjectManifest('nope').valid).toBe(false);

    const res = validateProjectManifest({
      version: 2,
      id: '',
      title: '   ',
      width: 10,
      height: 0,
      fps: 0,
      shots: [],
    });
    expect(res.valid).toBe(false);
    expect(res.manifest).toBeUndefined();
    expect(res.errors.some((e) => e.startsWith('version:'))).toBe(true);
    expect(res.errors.some((e) => e.startsWith('id:'))).toBe(true);
    expect(res.errors.some((e) => e.startsWith('title:'))).toBe(true);
    expect(res.errors.some((e) => e.startsWith('width:'))).toBe(true);
    expect(res.errors.some((e) => e.startsWith('height:'))).toBe(true);
    expect(res.errors.some((e) => e.startsWith('fps:'))).toBe(true);
    expect(res.errors.some((e) => e.startsWith('shots:'))).toBe(true);
  });

  it('rejects duplicate shot IDs and unknown shot types', () => {
    const manifest = makeValidManifest();
    manifest.shots = [
      { id: 'dup', type: 'title_card', durationSec: 2, title: 'A' },
      { id: 'dup', type: 'title_card', durationSec: 2, title: 'B' },
      { id: 'bad', type: 'video_clip' } as unknown as TitleCardShot,
    ];
    const res = validateProjectManifest(manifest);
    expect(res.valid).toBe(false);
    expect(res.errors.some((e) => e.includes('duplicate shot id "dup"'))).toBe(true);
    expect(res.errors.some((e) => e.includes('shots[2].type'))).toBe(true);
  });

  it('validates contact_sheet grid, frameGen, upscale, camera speedRamp, vfx, and hud errors', () => {
    const manifest = makeValidManifest();
    const badSheet: ContactSheetShot = {
      id: 'bad_sheet',
      type: 'contact_sheet',
      src: '',
      grid: {
        cols: 3,
        rows: 3,
        frameCount: 12, // exceeds 3*3
        cellIndices: [0, 9], // 9 out of bounds
        marginLeft: -4,
      },
      sourceFps: 0,
      frameGen: {
        model: '',
        inbetweens: -1,
        upscale: {
          enabled: true,
          scale: 3 as 2,
          stage: 'mid' as 'pre',
        },
      },
      camera: {
        zoomStart: 0,
        easing: 'bounce' as 'linear',
        speedRamp: [
          { t: 0.6, speed: 1.0 },
          { t: 0.4, speed: 0 }, // non-monotonic t & speed <= 0
        ],
      },
      vfx: {
        bloom: 1.5,
        letterboxRatio: 0.6,
      },
      hud: {
        enabled: true,
        wantedStars: 9,
        health: -0.2,
      },
    };
    manifest.shots = [badSheet];

    const res = validateProjectManifest(manifest);
    expect(res.valid).toBe(false);
    expect(res.errors.some((e) => e.includes('shots[0].src'))).toBe(true);
    expect(res.errors.some((e) => e.includes('shots[0].grid.frameCount'))).toBe(true);
    expect(res.errors.some((e) => e.includes('shots[0].grid.cellIndices[1]'))).toBe(true);
    expect(res.errors.some((e) => e.includes('shots[0].grid.marginLeft'))).toBe(true);
    expect(res.errors.some((e) => e.includes('shots[0].sourceFps'))).toBe(true);
    expect(res.errors.some((e) => e.includes('shots[0].frameGen.model'))).toBe(true);
    expect(res.errors.some((e) => e.includes('shots[0].frameGen.inbetweens'))).toBe(true);
    expect(res.errors.some((e) => e.includes('shots[0].frameGen.upscale.scale'))).toBe(true);
    expect(res.errors.some((e) => e.includes('shots[0].frameGen.upscale.stage'))).toBe(true);
    expect(res.errors.some((e) => e.includes('shots[0].camera.zoomStart'))).toBe(true);
    expect(res.errors.some((e) => e.includes('shots[0].camera.easing'))).toBe(true);
    expect(res.errors.some((e) => e.includes('shots[0].camera.speedRamp[1].t'))).toBe(true);
    expect(res.errors.some((e) => e.includes('shots[0].camera.speedRamp[1].speed'))).toBe(true);
    expect(res.errors.some((e) => e.includes('shots[0].vfx.bloom'))).toBe(true);
    expect(res.errors.some((e) => e.includes('shots[0].vfx.letterboxRatio'))).toBe(true);
    expect(res.errors.some((e) => e.includes('shots[0].hud.wantedStars'))).toBe(true);
    expect(res.errors.some((e) => e.includes('shots[0].hud.health'))).toBe(true);
  });

  it('validates audioTracks, subtitles, and voiceover sections strictly', () => {
    const manifest = makeValidManifest();
    manifest.audioTracks = [
      {
        id: 'a1',
        type: 'procedural',
        role: 'bgm',
        cue: 'unknown-cue' as 'bass-drop',
        startSec: -1,
        durationSec: 0,
      },
      {
        id: 'a1',
        type: 'external',
        role: 'voiceover',
        src: '',
        startSec: 1,
        duckGain: 2,
      },
    ];
    manifest.subtitles = [
      { id: 's1', startSec: 3.0, endSec: 2.5, text: 'Invalid end <= start' },
    ];
    manifest.voiceover = {
      lines: [
        {
          id: 'v1',
          startSec: 2.0,
          maxEndSec: 2.0,
          text: '',
          gain: -0.5,
          speakers: [{ name: '', voice: 'Kore' }],
        },
        {
          id: 'v1',
          startSec: 3.0,
          text: 'Duplicate ID',
          speakers: [],
        },
      ],
    };

    const res = validateProjectManifest(manifest);
    expect(res.valid).toBe(false);
    expect(res.errors.some((e) => e.includes('audioTracks[0].cue'))).toBe(true);
    expect(res.errors.some((e) => e.includes('audioTracks[0].startSec'))).toBe(true);
    expect(res.errors.some((e) => e.includes('audioTracks[0].durationSec'))).toBe(true);
    expect(res.errors.some((e) => e.includes('duplicate audio track id "a1"'))).toBe(true);
    expect(res.errors.some((e) => e.includes('audioTracks[1].src'))).toBe(true);
    expect(res.errors.some((e) => e.includes('audioTracks[1].duckGain'))).toBe(true);
    expect(res.errors.some((e) => e.includes('subtitles[0].endSec'))).toBe(true);
    expect(res.errors.some((e) => e.includes('voiceover.lines[0].maxEndSec'))).toBe(true);
    expect(res.errors.some((e) => e.includes('voiceover.lines[0].text'))).toBe(true);
    expect(res.errors.some((e) => e.includes('voiceover.lines[0].gain'))).toBe(true);
    expect(res.errors.some((e) => e.includes('voiceover.lines[0].speakers[0]'))).toBe(true);
    expect(res.errors.some((e) => e.includes('duplicate voiceover line id "v1"'))).toBe(true);
    expect(res.errors.some((e) => e.includes('voiceover.lines[1].speakers'))).toBe(true);
  });

  it('validates title_card, parallax_still, frame_sequence, and transition error cases', () => {
    const manifest = makeValidManifest();
    manifest.shots = [
      {
        id: 't_bad',
        type: 'title_card',
        durationSec: 0,
        title: '',
        transitionIn: { type: 'wipe' as 'cut', durationSec: -0.5 },
      },
      {
        id: 'p_bad',
        type: 'parallax_still',
        src: '',
        durationSec: -2,
      },
      {
        id: 'f_bad',
        type: 'frame_sequence',
        framesDir: '',
        frameCount: 0,
        frameFiles: [],
        sourceFps: -1,
        loopCount: 0,
      },
    ];

    const res = validateProjectManifest(manifest);
    expect(res.valid).toBe(false);
    expect(res.errors.some((e) => e.includes('shots[0].durationSec'))).toBe(true);
    expect(res.errors.some((e) => e.includes('shots[0].title'))).toBe(true);
    expect(res.errors.some((e) => e.includes('shots[0].transitionIn.type'))).toBe(true);
    expect(res.errors.some((e) => e.includes('shots[0].transitionIn.durationSec'))).toBe(true);
    expect(res.errors.some((e) => e.includes('shots[1].src'))).toBe(true);
    expect(res.errors.some((e) => e.includes('shots[1].durationSec'))).toBe(true);
    expect(res.errors.some((e) => e.includes('shots[2].framesDir'))).toBe(true);
    expect(res.errors.some((e) => e.includes('shots[2].frameCount'))).toBe(true);
    expect(res.errors.some((e) => e.includes('shots[2].frameFiles'))).toBe(true);
    expect(res.errors.some((e) => e.includes('shots[2].sourceFps'))).toBe(true);
    expect(res.errors.some((e) => e.includes('shots[2].loopCount'))).toBe(true);
  });

  it('accepts valid T2V and I2V videoGen configs on frame_sequence shots', () => {
    const manifest = makeValidManifest();
    const t2vShot: FrameSequenceShot = {
      id: 'ocean_drive_t2v',
      type: 'frame_sequence',
      framesDir: '.videogen/ocean_drive_t2v/frames',
      frameCount: WAN_DEFAULT_FRAMES,
      sourceFps: WAN_DEFAULT_FPS,
      videoGen: {
        enabled: true,
        backend: 'comfyui-wan22',
        mode: 't2v',
        model: 'wan2.2-t2v-14b-fp8',
        prompt: 'High-speed third-person muscle car chase along neon Ocean Drive at sunset',
        negativePrompt: 'static camera, blurry, watermark',
        width: WAN_DEFAULT_WIDTH,
        height: WAN_DEFAULT_HEIGHT,
        frames: WAN_DEFAULT_FRAMES,
        fps: WAN_DEFAULT_FPS,
        steps: 4,
        cfg: 1.0,
        shift: 5.0,
        seed: 42,
        useLightningLora: true,
        tiledVae: true,
        outputDir: '.videogen/ocean_drive_t2v',
      },
    };
    const i2vShot: FrameSequenceShot = {
      id: 'duo_hero_i2v',
      type: 'frame_sequence',
      framesDir: '.videogen/duo_hero_i2v/frames',
      frameCount: WAN_LONG_FRAMES,
      sourceFps: WAN_DEFAULT_FPS,
      videoGen: {
        mode: 'i2v',
        prompt: 'Camera pushes forward as palm trees sway in Miami dusk breeze',
        inputImage: 'assets/duo-establish.jpg',
        width: WAN_DEFAULT_WIDTH,
        height: WAN_DEFAULT_HEIGHT,
        frames: WAN_LONG_FRAMES,
        cfg: 0,
        shift: 0,
        seed: -1,
      },
    };
    manifest.shots = [t2vShot, i2vShot];

    const res = validateProjectManifest(manifest);
    expect(res.valid).toBe(true);
    expect(res.errors).toEqual([]);
  });

  it('rejects missing inputImage on i2v, non-4k+1 frames, non-multiple-of-16 dimensions, empty prompt, and invalid videoGen fields', () => {
    const manifest = makeValidManifest();
    manifest.shots = [
      {
        id: 'bad_i2v',
        type: 'frame_sequence',
        framesDir: 'frames/a',
        frameCount: 49,
        sourceFps: 16,
        videoGen: {
          mode: 'i2v',
          prompt: '   ',
          width: 830,
          height: 1080,
          frames: 50,
          fps: 0,
          steps: 2.5,
          cfg: Number.NaN,
          shift: -1,
          seed: Number.POSITIVE_INFINITY,
          enabled: 'yes' as unknown as boolean,
          backend: '',
          model: '  ',
          negativePrompt: 123 as unknown as string,
          useLightningLora: 1 as unknown as boolean,
          tiledVae: 'true' as unknown as boolean,
          outputDir: '',
        },
      },
      {
        id: 'bad_mode_and_bounds',
        type: 'frame_sequence',
        framesDir: 'frames/b',
        frameCount: 49,
        sourceFps: 16,
        videoGen: {
          mode: 'v2v' as unknown as VideoGenConfig['mode'],
          prompt: 'Valid prompt',
          inputImage: '   ',
          width: 240,
          height: 2064,
          frames: 4,
          fps: -16,
          steps: 0,
          cfg: -0.5,
          shift: Number.NaN,
        },
      },
      {
        id: 'bad_non_object',
        type: 'frame_sequence',
        framesDir: 'frames/c',
        frameCount: 49,
        sourceFps: 16,
        videoGen: null as unknown as VideoGenConfig,
      },
    ];

    const res = validateProjectManifest(manifest);
    expect(res.valid).toBe(false);
    expect(res.errors.some((e) => e.includes('shots[0].videoGen.prompt'))).toBe(true);
    expect(res.errors.some((e) => e.includes('shots[0].videoGen.inputImage'))).toBe(true);
    expect(res.errors.some((e) => e.includes('shots[0].videoGen.width'))).toBe(true);
    expect(res.errors.some((e) => e.includes('shots[0].videoGen.height'))).toBe(true);
    expect(res.errors.some((e) => e.includes('shots[0].videoGen.frames'))).toBe(true);
    expect(res.errors.some((e) => e.includes('shots[0].videoGen.fps'))).toBe(true);
    expect(res.errors.some((e) => e.includes('shots[0].videoGen.steps'))).toBe(true);
    expect(res.errors.some((e) => e.includes('shots[0].videoGen.cfg'))).toBe(true);
    expect(res.errors.some((e) => e.includes('shots[0].videoGen.shift'))).toBe(true);
    expect(res.errors.some((e) => e.includes('shots[0].videoGen.seed'))).toBe(true);
    expect(res.errors.some((e) => e.includes('shots[0].videoGen.enabled'))).toBe(true);
    expect(res.errors.some((e) => e.includes('shots[0].videoGen.backend'))).toBe(true);
    expect(res.errors.some((e) => e.includes('shots[0].videoGen.model'))).toBe(true);
    expect(res.errors.some((e) => e.includes('shots[0].videoGen.negativePrompt'))).toBe(true);
    expect(res.errors.some((e) => e.includes('shots[0].videoGen.useLightningLora'))).toBe(true);
    expect(res.errors.some((e) => e.includes('shots[0].videoGen.tiledVae'))).toBe(true);
    expect(res.errors.some((e) => e.includes('shots[0].videoGen.outputDir'))).toBe(true);

    expect(res.errors.some((e) => e.includes('shots[1].videoGen.mode'))).toBe(true);
    expect(res.errors.some((e) => e.includes('shots[1].videoGen.inputImage'))).toBe(true);
    expect(res.errors.some((e) => e.includes('shots[1].videoGen.width'))).toBe(true);
    expect(res.errors.some((e) => e.includes('shots[1].videoGen.height'))).toBe(true);
    expect(res.errors.some((e) => e.includes('shots[1].videoGen.frames'))).toBe(true);
    expect(res.errors.some((e) => e.includes('shots[1].videoGen.fps'))).toBe(true);
    expect(res.errors.some((e) => e.includes('shots[1].videoGen.steps'))).toBe(true);
    expect(res.errors.some((e) => e.includes('shots[1].videoGen.cfg'))).toBe(true);
    expect(res.errors.some((e) => e.includes('shots[1].videoGen.shift'))).toBe(true);

    expect(res.errors.some((e) => e.includes('shots[2].videoGen: must be an object'))).toBe(true);
  });
});

describe('Wan 2.2 VideoGen helpers', () => {
  it('exports valid Wan 2.2 default geometry, fps, and frame count constants', () => {
    expect(WAN_DEFAULT_WIDTH).toBe(832);
    expect(WAN_DEFAULT_HEIGHT).toBe(480);
    expect(WAN_DEFAULT_FPS).toBe(16);
    expect(WAN_DEFAULT_FRAMES).toBe(49);
    expect(WAN_LONG_FRAMES).toBe(81);

    expect(isValidVideoGenDimension(WAN_DEFAULT_WIDTH)).toBe(true);
    expect(isValidVideoGenDimension(WAN_DEFAULT_HEIGHT)).toBe(true);
    expect(isValidWanFrameCount(WAN_DEFAULT_FRAMES)).toBe(true);
    expect(isValidWanFrameCount(WAN_LONG_FRAMES)).toBe(true);
  });

  it('validates Wan 2.2 4k + 1 frame counts strictly', () => {
    for (const valid of [5, 9, 13, 17, 25, 33, 49, 65, 81, 121]) {
      expect(isValidWanFrameCount(valid)).toBe(true);
    }
    for (const invalid of [
      -5,
      0,
      1,
      2,
      3,
      4,
      6,
      7,
      8,
      48,
      50,
      51,
      52,
      80,
      82,
      5.5,
      49.1,
      Number.NaN,
      Number.POSITIVE_INFINITY,
      Number.NEGATIVE_INFINITY,
    ]) {
      expect(isValidWanFrameCount(invalid)).toBe(false);
    }
  });

  it('snaps any numeric input to the nearest valid Wan 2.2 4k + 1 frame count (>= 5)', () => {
    expect(normalizeWanFrameCount(5)).toBe(5);
    expect(normalizeWanFrameCount(9)).toBe(9);
    expect(normalizeWanFrameCount(49)).toBe(49);
    expect(normalizeWanFrameCount(81)).toBe(81);

    expect(normalizeWanFrameCount(1)).toBe(5);
    expect(normalizeWanFrameCount(4)).toBe(5);
    expect(normalizeWanFrameCount(6)).toBe(5);
    expect(normalizeWanFrameCount(7)).toBe(9);
    expect(normalizeWanFrameCount(8)).toBe(9);
    expect(normalizeWanFrameCount(48)).toBe(49);
    expect(normalizeWanFrameCount(50)).toBe(49);
    expect(normalizeWanFrameCount(51)).toBe(53);
    expect(normalizeWanFrameCount(80)).toBe(81);
    expect(normalizeWanFrameCount(82)).toBe(81);

    expect(normalizeWanFrameCount(0)).toBe(5);
    expect(normalizeWanFrameCount(-10)).toBe(5);
    expect(normalizeWanFrameCount(Number.NaN)).toBe(5);
    expect(normalizeWanFrameCount(Number.POSITIVE_INFINITY)).toBe(5);
    expect(normalizeWanFrameCount(Number.NEGATIVE_INFINITY)).toBe(5);

    for (let n = -5; n <= 100; n++) {
      const normalized = normalizeWanFrameCount(n);
      expect(isValidWanFrameCount(normalized)).toBe(true);
      if (n >= 5) {
        expect(Math.abs(normalized - n)).toBeLessThanOrEqual(2);
      } else {
        expect(normalized).toBe(5);
      }
    }
  });

  it('validates video diffusion dimensions as integer multiples of 16 in [256, 2048]', () => {
    for (const valid of [256, 272, 480, 512, 720, 832, 1024, 1280, 1920, 2048]) {
      expect(isValidVideoGenDimension(valid)).toBe(true);
    }
    for (const invalid of [
      -256,
      0,
      16,
      240,
      255,
      257,
      488,
      830,
      1080,
      2047,
      2064,
      4096,
      832.5,
      Number.NaN,
      Number.POSITIVE_INFINITY,
    ]) {
      expect(isValidVideoGenDimension(invalid)).toBe(false);
    }
  });
});
