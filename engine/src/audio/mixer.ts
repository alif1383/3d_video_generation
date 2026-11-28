import type {
  AudioTrack,
  AudioTrackRole,
  ExternalAudioTrack,
  ProceduralAudioTrack,
  ShotTimelineEntry,
} from '../core/types.js';
import {
  applyFadeEnvelope,
  clampFadeDurations,
  getProceduralCueDefinition,
  scheduleProceduralCue,
  type AudioNodeLike,
  type AudioParamLike,
  type ClampedFadeDurations,
  type GainNodeLike,
  type ScheduledAudioHandle,
  type WebAudioContextLike,
} from './synthEngine.js';

export { applyFadeEnvelope, clampFadeDurations };
export type { ClampedFadeDurations };

/* -------------------------------------------------------------------------- */
/* Defaults & Constants                                                       */
/* -------------------------------------------------------------------------- */

export const DEFAULT_DUCK_GAIN = 0.28;
export const DEFAULT_DUCK_ATTACK_SEC = 0.12;
export const DEFAULT_DUCK_RELEASE_SEC = 0.35;
export const DEFAULT_SAMPLE_RATE = 48000;
export const DEFAULT_TIMING_TOLERANCE_SEC = 1e-4;

const EPSILON = 1e-9;

/* -------------------------------------------------------------------------- */
/* Ducking Envelope Types & Pure Math                                         */
/* -------------------------------------------------------------------------- */

export interface DuckableTrackInput {
  id: string;
  role?: AudioTrackRole;
  startSec: number;
  durationSec?: number;
  endSec?: number;
  gain?: number;
  duckOnVoiceover?: boolean;
  duckGain?: number;
}

export interface VoiceoverWindowInput {
  id?: string;
  role?: AudioTrackRole;
  startSec: number;
  durationSec?: number;
  endSec?: number;
}

export interface DuckingWindow {
  /** Merged voiceover start timestamp clamped to the BGM track span. */
  startSec: number;
  /** Merged voiceover end timestamp clamped to the BGM track span. */
  endSec: number;
  /** Timestamp where gain begins ramping down from 1.0 -> duckMultiplier. */
  attackStartSec: number;
  /** Timestamp where gain finishes ramping back up from duckMultiplier -> 1.0. */
  releaseEndSec: number;
}

export type DuckingSegmentKind = 'hold' | 'attack' | 'ducked' | 'release';

export interface DuckingEnvelopeSegment {
  startSec: number;
  endSec: number;
  /** Relative ducking gain multiplier in [0, 1] at `startSec`. */
  startGain: number;
  /** Relative ducking gain multiplier in [0, 1] at `endSec`. */
  endGain: number;
  kind: DuckingSegmentKind;
}

export interface DuckingEnvelope {
  trackId: string;
  startSec: number;
  endSec: number;
  /** Track's own linear base gain (before ducking multiplier). */
  baseGain: number;
  /** Effective clamped duck multiplier in [0, 1] applied while a voiceover is active. */
  duckMultiplier: number;
  /** True when at least one voiceover window actively ducks this track. */
  ducked: boolean;
  /** Merged voiceover ducking windows clipped to this track's span. */
  windows: DuckingWindow[];
  /** Contiguous, piecewise-linear gain automation segments partitioning `[startSec, endSec]`. */
  segments: DuckingEnvelopeSegment[];
}

interface TimeInterval {
  startSec: number;
  endSec: number;
}

function resolveSpan(input: { startSec: number; durationSec?: number; endSec?: number }): TimeInterval | null {
  if (!Number.isFinite(input.startSec)) {
    return null;
  }
  const startSec = Math.max(0, input.startSec);
  let endSec: number;
  if (input.endSec !== undefined && Number.isFinite(input.endSec)) {
    endSec = input.endSec;
  } else if (input.durationSec !== undefined && Number.isFinite(input.durationSec)) {
    endSec = startSec + input.durationSec;
  } else {
    return null;
  }
  if (!Number.isFinite(endSec) || endSec <= startSec + EPSILON) {
    return null;
  }
  return { startSec, endSec };
}

function clampDuckGain(value: number, fallback: number): number {
  const raw = Number.isFinite(value) ? value : fallback;
  return Math.max(0, Math.min(1, raw));
}

function sanitizeRampSec(value: number, fallback: number): number {
  if (!Number.isFinite(value)) {
    return fallback;
  }
  return Math.max(0, value);
}

/**
 * Merge sorted voiceover intervals that overlap or sit closer than `mergeGapSec`
 * (typically `attackSec + releaseSec`) so back-to-back voiceover lines produce
 * one smooth continuous ducking window without awkward volume pumping.
 */
export function mergeVoiceoverIntervals(
  voiceoverTracks: readonly VoiceoverWindowInput[],
  mergeGapSec = 0,
): TimeInterval[] {
  const safeGap = Number.isFinite(mergeGapSec) ? Math.max(0, mergeGapSec) : 0;
  const intervals: TimeInterval[] = [];

  for (const vo of voiceoverTracks) {
    if (vo.role !== undefined && vo.role !== 'voiceover') {
      continue;
    }
    const span = resolveSpan(vo);
    if (span) {
      intervals.push(span);
    }
  }

  if (intervals.length === 0) {
    return [];
  }

  intervals.sort((a, b) => a.startSec - b.startSec || a.endSec - b.endSec);

  const merged: TimeInterval[] = [{ ...intervals[0] }];
  for (let i = 1; i < intervals.length; i++) {
    const next = intervals[i];
    const current = merged[merged.length - 1];
    if (next.startSec <= current.endSec + safeGap + EPSILON) {
      current.endSec = Math.max(current.endSec, next.endSec);
    } else {
      merged.push({ ...next });
    }
  }
  return merged;
}

/**
 * Compute smooth, non-overlapping gain automation envelopes for background-music
 * tracks around voiceover lines.
 *
 * - No active voiceovers (or `duckOnVoiceover === false` or `duckGain >= 1`):
 *   produces a single flat `hold` segment at multiplier `1.0`.
 * - Single voiceover: smooth lookahead attack ramp (`1.0 -> duckGain`), steady
 *   `ducked` hold across the speech window, and smooth release swell (`duckGain -> 1.0`).
 * - Back-to-back voiceovers closer than `attackSec + releaseSec`: merged into a
 *   single continuous ducking window so BGM never pumps awkwardly between lines.
 * - Boundary clamping: attack/release ramps are strictly clamped inside each
 *   BGM track's `[startSec, endSec]` span (zero negative timestamps or out-of-order ramps).
 */
export function computeDuckingEnvelopes(
  bgmTracks: readonly DuckableTrackInput[],
  voiceoverTracks: readonly VoiceoverWindowInput[],
  duckGain: number = DEFAULT_DUCK_GAIN,
  attackSec: number = DEFAULT_DUCK_ATTACK_SEC,
  releaseSec: number = DEFAULT_DUCK_RELEASE_SEC,
): DuckingEnvelope[] {
  const defaultDuck = clampDuckGain(duckGain, DEFAULT_DUCK_GAIN);
  const safeAttack = sanitizeRampSec(attackSec, DEFAULT_DUCK_ATTACK_SEC);
  const safeRelease = sanitizeRampSec(releaseSec, DEFAULT_DUCK_RELEASE_SEC);
  const mergedVo = mergeVoiceoverIntervals(voiceoverTracks, safeAttack + safeRelease);

  const envelopes: DuckingEnvelope[] = [];

  for (const track of bgmTracks) {
    const baseGain = track.gain !== undefined && Number.isFinite(track.gain)
      ? Math.max(0, track.gain)
      : 1;
    const effectiveDuck = track.duckGain !== undefined
      ? clampDuckGain(track.duckGain, defaultDuck)
      : defaultDuck;
    const span = resolveSpan(track);

    if (!span) {
      const start = Number.isFinite(track.startSec) ? Math.max(0, track.startSec) : 0;
      envelopes.push({
        trackId: track.id,
        startSec: start,
        endSec: start,
        baseGain,
        duckMultiplier: effectiveDuck,
        ducked: false,
        windows: [],
        segments: [],
      });
      continue;
    }

    const shouldDuck =
      track.duckOnVoiceover !== undefined
        ? track.duckOnVoiceover
        : track.role === undefined || track.role === 'bgm';

    const makeFlat = (): DuckingEnvelope => ({
      trackId: track.id,
      startSec: span.startSec,
      endSec: span.endSec,
      baseGain,
      duckMultiplier: effectiveDuck,
      ducked: false,
      windows: [],
      segments: [
        {
          startSec: span.startSec,
          endSec: span.endSec,
          startGain: 1,
          endGain: 1,
          kind: 'hold',
        },
      ],
    });

    if (!shouldDuck || effectiveDuck >= 1 - EPSILON || mergedVo.length === 0) {
      envelopes.push(makeFlat());
      continue;
    }

    // Collect merged VO intervals that actually intersect this track's [startSec, endSec]
    const activeWindows: DuckingWindow[] = [];
    for (const vo of mergedVo) {
      if (vo.endSec <= span.startSec + EPSILON || vo.startSec >= span.endSec - EPSILON) {
        continue;
      }
      const voStart = Math.max(span.startSec, vo.startSec);
      const voEnd = Math.min(span.endSec, vo.endSec);

      // If voiceover started before trackStart, BGM enters already ducked (no lead-in attack)
      const attackStartSec = vo.startSec <= span.startSec + EPSILON
        ? span.startSec
        : Math.max(span.startSec, voStart - safeAttack);

      // If voiceover extends past trackEnd, BGM ends while still ducked (no tail release)
      const releaseEndSec = vo.endSec >= span.endSec - EPSILON
        ? span.endSec
        : Math.min(span.endSec, voEnd + safeRelease);

      activeWindows.push({
        startSec: voStart,
        endSec: voEnd,
        attackStartSec,
        releaseEndSec,
      });
    }

    if (activeWindows.length === 0) {
      envelopes.push(makeFlat());
      continue;
    }

    // Build contiguous piecewise-linear segments covering [span.startSec, span.endSec]
    const segments: DuckingEnvelopeSegment[] = [];
    let cursor = span.startSec;

    for (const win of activeWindows) {
      const attackStart = Math.max(cursor, win.attackStartSec);
      const duckStart = Math.max(attackStart, win.startSec);
      const duckEnd = Math.max(duckStart, win.endSec);
      const releaseEnd = Math.max(duckEnd, win.releaseEndSec);

      if (attackStart > cursor + EPSILON) {
        segments.push({
          startSec: cursor,
          endSec: attackStart,
          startGain: 1,
          endGain: 1,
          kind: 'hold',
        });
      }

      if (duckStart > attackStart + EPSILON) {
        segments.push({
          startSec: attackStart,
          endSec: duckStart,
          startGain: 1,
          endGain: effectiveDuck,
          kind: 'attack',
        });
      }

      if (duckEnd > duckStart + EPSILON) {
        segments.push({
          startSec: duckStart,
          endSec: duckEnd,
          startGain: effectiveDuck,
          endGain: effectiveDuck,
          kind: 'ducked',
        });
      }

      if (releaseEnd > duckEnd + EPSILON) {
        segments.push({
          startSec: duckEnd,
          endSec: releaseEnd,
          startGain: effectiveDuck,
          endGain: 1,
          kind: 'release',
        });
      }

      cursor = releaseEnd;
    }

    if (span.endSec > cursor + EPSILON) {
      segments.push({
        startSec: cursor,
        endSec: span.endSec,
        startGain: 1,
        endGain: 1,
        kind: 'hold',
      });
    }

    envelopes.push({
      trackId: track.id,
      startSec: span.startSec,
      endSec: span.endSec,
      baseGain,
      duckMultiplier: effectiveDuck,
      ducked: true,
      windows: activeWindows,
      segments,
    });
  }

  return envelopes;
}

/**
 * Evaluate the exact ducking multiplier of a computed `DuckingEnvelope` at global timestamp `timeSec`.
 */
export function evaluateDuckingEnvelopeAt(envelope: DuckingEnvelope, timeSec: number): number {
  if (envelope.segments.length === 0) {
    return 1;
  }
  if (timeSec <= envelope.segments[0].startSec) {
    return envelope.segments[0].startGain;
  }
  const last = envelope.segments[envelope.segments.length - 1];
  if (timeSec >= last.endSec) {
    return last.endGain;
  }

  for (const seg of envelope.segments) {
    if (timeSec >= seg.startSec - EPSILON && timeSec <= seg.endSec + EPSILON) {
      const span = seg.endSec - seg.startSec;
      if (span <= EPSILON) {
        return seg.endGain;
      }
      const t = Math.max(0, Math.min(1, (timeSec - seg.startSec) / span));
      return seg.startGain + (seg.endGain - seg.startGain) * t;
    }
  }
  return 1;
}

/**
 * Schedule a `DuckingEnvelope` onto a WebAudio `GainNode.gain` AudioParam.
 * Supports both offline rendering (`timelineOffsetSec = 0, audioOriginTime = 0`)
 * and mid-timeline live playback seeking (`timelineOffsetSec > 0`).
 */
export function applyDuckingEnvelope(
  gainParam: AudioParamLike,
  envelope: DuckingEnvelope,
  timelineOffsetSec = 0,
  audioOriginTime = 0,
): void {
  const effectiveStart = Math.max(envelope.startSec, timelineOffsetSec);
  if (effectiveStart >= envelope.endSec - EPSILON || envelope.segments.length === 0) {
    gainParam.setValueAtTime(1, Math.max(0, audioOriginTime));
    return;
  }

  const toAudioTime = (timelineTimeSec: number): number =>
    Math.max(0, audioOriginTime + (timelineTimeSec - timelineOffsetSec));

  const initialGain = evaluateDuckingEnvelopeAt(envelope, effectiveStart);
  gainParam.setValueAtTime(initialGain, toAudioTime(effectiveStart));
  let lastVal = initialGain;

  const activeSegments = envelope.segments.filter((seg) => seg.endSec > effectiveStart + EPSILON);

  for (let i = 0; i < activeSegments.length; i++) {
    const seg = activeSegments[i];
    const nextSeg = activeSegments[i + 1];
    const isRamp = Math.abs(seg.endGain - seg.startGain) > EPSILON;
    const startsMidSegment = seg.startSec < effectiveStart - EPSILON;

    if (!startsMidSegment && Math.abs(seg.startGain - lastVal) > EPSILON) {
      gainParam.setValueAtTime(seg.startGain, toAudioTime(seg.startSec));
      lastVal = seg.startGain;
    }

    if (isRamp) {
      gainParam.linearRampToValueAtTime(seg.endGain, toAudioTime(seg.endSec));
      lastVal = seg.endGain;
    } else if (nextSeg && Math.abs(nextSeg.endGain - nextSeg.startGain) > EPSILON) {
      // Anchor the end of a flat segment right before a ramp begins
      gainParam.setValueAtTime(seg.endGain, toAudioTime(seg.endSec));
      lastVal = seg.endGain;
    }
  }
}

/* -------------------------------------------------------------------------- */
/* Voiceover Timing Validator (Overlap & Scene-Cut Bleed Detection)           */
/* -------------------------------------------------------------------------- */

export interface VoiceoverTimingInput {
  id: string;
  role?: AudioTrackRole;
  startSec: number;
  durationSec?: number;
  endSec?: number;
  shotId?: string;
  maxEndSec?: number;
  speaker?: string;
}

export interface VoiceoverValidationOptions {
  /** Floating-point boundary tolerance in seconds (default: 1e-4 = 0.1ms). */
  toleranceSec?: number;
  /** Optional minimum gap between consecutive voiceovers below which a warning is emitted (default: 0 = disabled). */
  minGapWarningSec?: number;
}

export type VoiceoverIssueCode =
  | 'INVALID_TIMING'
  | 'MISSING_DURATION'
  | 'VOICEOVER_OVERLAP'
  | 'TIGHT_GAP'
  | 'SHOT_NOT_FOUND'
  | 'PRE_SHOT_START'
  | 'SCENE_CUT_BLEED'
  | 'TIMELINE_OVERFLOW'
  | 'MAX_END_EXCEEDED'
  | 'TRANSITION_OVERLAP';

export type VoiceoverIssueSeverity = 'error' | 'warning';

export interface VoiceoverTimingIssue {
  code: VoiceoverIssueCode;
  severity: VoiceoverIssueSeverity;
  trackId: string;
  otherTrackId?: string;
  shotId?: string;
  startSec: number;
  endSec?: number;
  shotStartSec?: number;
  shotEndSec?: number;
  overlapSec?: number;
  bleedSec?: number;
  message: string;
}

export interface VoiceoverTimingValidationResult {
  /** True when zero error-severity issues were detected. */
  valid: boolean;
  errors: VoiceoverTimingIssue[];
  warnings: VoiceoverTimingIssue[];
  issues: VoiceoverTimingIssue[];
}

interface NormalizedVoiceoverClip {
  id: string;
  startSec: number;
  endSec: number;
  shotId?: string;
  maxEndSec?: number;
}

/**
 * Validate voiceover clip placement for:
 * 1. Accidental overlapping voiceover lines (`VOICEOVER_OVERLAP` error).
 * 2. Scene-cut bleed where a voiceover extends past its shot's `endSec` (`SCENE_CUT_BLEED` error),
 *    whether explicitly linked via `shotId` or inferred from the shot containing `startSec`.
 * 3. Pre-shot start (`PRE_SHOT_START` error), unknown `shotId` (`SHOT_NOT_FOUND` error),
 *    `maxEndSec` overrun (`MAX_END_EXCEEDED` error), or project timeline overflow (`TIMELINE_OVERFLOW` error).
 * 4. Outgoing transition overlap advisory (`TRANSITION_OVERLAP` warning) when a clip finishes cleanly
 *    before `shotEndSec` but runs into a non-cut `transitionOut` window.
 */
export function validateVoiceoverTiming(
  voiceoverTracks: readonly VoiceoverTimingInput[],
  shotTimeline: readonly ShotTimelineEntry[],
  options?: VoiceoverValidationOptions,
): VoiceoverTimingValidationResult {
  const tolerance = options?.toleranceSec !== undefined && Number.isFinite(options.toleranceSec)
    ? Math.max(0, options.toleranceSec)
    : DEFAULT_TIMING_TOLERANCE_SEC;
  const minGapWarning = options?.minGapWarningSec !== undefined && Number.isFinite(options.minGapWarningSec)
    ? Math.max(0, options.minGapWarningSec)
    : 0;

  const issues: VoiceoverTimingIssue[] = [];
  const clips: NormalizedVoiceoverClip[] = [];

  for (const track of voiceoverTracks) {
    if (track.role !== undefined && track.role !== 'voiceover') {
      continue;
    }

    if (!Number.isFinite(track.startSec) || track.startSec < 0) {
      issues.push({
        code: 'INVALID_TIMING',
        severity: 'error',
        trackId: track.id,
        shotId: track.shotId,
        startSec: track.startSec,
        message: `Voiceover "${track.id}" has invalid startSec (${String(track.startSec)}).`,
      });
      continue;
    }

    let endSec: number | undefined;
    if (track.endSec !== undefined) {
      endSec = track.endSec;
    } else if (track.durationSec !== undefined) {
      endSec = track.startSec + track.durationSec;
    }

    if (endSec === undefined) {
      issues.push({
        code: 'MISSING_DURATION',
        severity: 'warning',
        trackId: track.id,
        shotId: track.shotId,
        startSec: track.startSec,
        message: `Voiceover "${track.id}" has no durationSec/endSec; cannot verify overlap or scene-cut bleed.`,
      });
      continue;
    }

    if (!Number.isFinite(endSec) || endSec <= track.startSec) {
      issues.push({
        code: 'INVALID_TIMING',
        severity: 'error',
        trackId: track.id,
        shotId: track.shotId,
        startSec: track.startSec,
        endSec,
        message: `Voiceover "${track.id}" has invalid endSec (${String(endSec)}) <= startSec (${track.startSec}).`,
      });
      continue;
    }

    clips.push({
      id: track.id,
      startSec: track.startSec,
      endSec,
      shotId: track.shotId,
      maxEndSec: track.maxEndSec,
    });
  }

  // 1. Overlap & tight-gap detection across all voiceover clips
  const sortedClips = [...clips].sort(
    (a, b) => a.startSec - b.startSec || a.endSec - b.endSec || a.id.localeCompare(b.id),
  );

  for (let i = 0; i < sortedClips.length; i++) {
    const a = sortedClips[i];
    for (let j = i + 1; j < sortedClips.length; j++) {
      const b = sortedClips[j];
      const overlapSec = Math.min(a.endSec, b.endSec) - Math.max(a.startSec, b.startSec);
      if (overlapSec > tolerance) {
        issues.push({
          code: 'VOICEOVER_OVERLAP',
          severity: 'error',
          trackId: b.id,
          otherTrackId: a.id,
          shotId: b.shotId,
          startSec: b.startSec,
          endSec: b.endSec,
          overlapSec,
          message: `Voiceover "${b.id}" [${b.startSec.toFixed(3)}s, ${b.endSec.toFixed(3)}s] overlaps "${a.id}" [${a.startSec.toFixed(3)}s, ${a.endSec.toFixed(3)}s] by ${overlapSec.toFixed(3)}s.`,
        });
      } else {
        // Because sortedClips is ordered by startSec, no later clip can overlap `a`
        if (j === i + 1 && minGapWarning > 0) {
          const gapSec = b.startSec - a.endSec;
          if (gapSec >= -tolerance && gapSec < minGapWarning - tolerance) {
            issues.push({
              code: 'TIGHT_GAP',
              severity: 'warning',
              trackId: b.id,
              otherTrackId: a.id,
              shotId: b.shotId,
              startSec: b.startSec,
              endSec: b.endSec,
              message: `Gap between "${a.id}" and "${b.id}" is ${Math.max(0, gapSec).toFixed(3)}s (< ${minGapWarning.toFixed(3)}s recommended).`,
            });
          }
        }
        break;
      }
    }
  }

  // 2. Shot boundary, scene-cut bleed, transition overlap, and maxEndSec checks
  const shotById = new Map<string, ShotTimelineEntry>();
  for (const entry of shotTimeline) {
    shotById.set(entry.shot.id, entry);
  }
  const totalTimelineDuration = shotTimeline.length > 0
    ? shotTimeline[shotTimeline.length - 1].endSec
    : undefined;

  const findContainingShot = (timeSec: number): ShotTimelineEntry | undefined => {
    for (let i = 0; i < shotTimeline.length; i++) {
      const entry = shotTimeline[i];
      if (entry.durationSec <= 0) {
        continue;
      }
      if (timeSec >= entry.startSec - tolerance && timeSec < entry.endSec - tolerance) {
        return entry;
      }
    }
    return undefined;
  };

  for (const clip of clips) {
    if (clip.maxEndSec !== undefined && Number.isFinite(clip.maxEndSec) && clip.endSec > clip.maxEndSec + tolerance) {
      const bleedSec = clip.endSec - clip.maxEndSec;
      issues.push({
        code: 'MAX_END_EXCEEDED',
        severity: 'error',
        trackId: clip.id,
        shotId: clip.shotId,
        startSec: clip.startSec,
        endSec: clip.endSec,
        shotEndSec: clip.maxEndSec,
        bleedSec,
        message: `Voiceover "${clip.id}" ends at ${clip.endSec.toFixed(3)}s, exceeding maxEndSec ${clip.maxEndSec.toFixed(3)}s by ${bleedSec.toFixed(3)}s.`,
      });
    }

    if (shotTimeline.length === 0) {
      continue;
    }

    let targetShot: ShotTimelineEntry | undefined;

    if (clip.shotId !== undefined) {
      targetShot = shotById.get(clip.shotId);
      if (!targetShot) {
        issues.push({
          code: 'SHOT_NOT_FOUND',
          severity: 'error',
          trackId: clip.id,
          shotId: clip.shotId,
          startSec: clip.startSec,
          endSec: clip.endSec,
          message: `Voiceover "${clip.id}" references unknown shotId "${clip.shotId}".`,
        });
        continue;
      }

      if (clip.startSec < targetShot.startSec - tolerance) {
        const bleedSec = targetShot.startSec - clip.startSec;
        issues.push({
          code: 'PRE_SHOT_START',
          severity: 'error',
          trackId: clip.id,
          shotId: targetShot.shot.id,
          startSec: clip.startSec,
          endSec: clip.endSec,
          shotStartSec: targetShot.startSec,
          shotEndSec: targetShot.endSec,
          bleedSec,
          message: `Voiceover "${clip.id}" starts at ${clip.startSec.toFixed(3)}s, ${bleedSec.toFixed(3)}s before shot "${targetShot.shot.id}" starts at ${targetShot.startSec.toFixed(3)}s.`,
        });
      }
    } else {
      if (totalTimelineDuration !== undefined && clip.startSec >= totalTimelineDuration - tolerance) {
        const bleedSec = clip.endSec - totalTimelineDuration;
        issues.push({
          code: 'TIMELINE_OVERFLOW',
          severity: 'error',
          trackId: clip.id,
          startSec: clip.startSec,
          endSec: clip.endSec,
          shotEndSec: totalTimelineDuration,
          bleedSec,
          message: `Voiceover "${clip.id}" starts at ${clip.startSec.toFixed(3)}s past the end of the timeline (${totalTimelineDuration.toFixed(3)}s).`,
        });
        continue;
      }
      targetShot = findContainingShot(clip.startSec);
    }

    if (!targetShot) {
      continue;
    }

    if (clip.endSec > targetShot.endSec + tolerance) {
      const bleedSec = clip.endSec - targetShot.endSec;
      issues.push({
        code: 'SCENE_CUT_BLEED',
        severity: 'error',
        trackId: clip.id,
        shotId: targetShot.shot.id,
        startSec: clip.startSec,
        endSec: clip.endSec,
        shotStartSec: targetShot.startSec,
        shotEndSec: targetShot.endSec,
        bleedSec,
        message: `Voiceover "${clip.id}" ends at ${clip.endSec.toFixed(3)}s, bleeding ${bleedSec.toFixed(3)}s past shot "${targetShot.shot.id}" cut at ${targetShot.endSec.toFixed(3)}s.`,
      });
    } else if (
      targetShot.shot.transitionOut &&
      targetShot.shot.transitionOut.type !== 'cut' &&
      targetShot.shot.transitionOut.durationSec > 0
    ) {
      const transitionStart = Math.max(
        targetShot.startSec,
        targetShot.endSec - targetShot.shot.transitionOut.durationSec,
      );
      if (clip.endSec > transitionStart + tolerance) {
        const overlapSec = clip.endSec - transitionStart;
        issues.push({
          code: 'TRANSITION_OVERLAP',
          severity: 'warning',
          trackId: clip.id,
          shotId: targetShot.shot.id,
          startSec: clip.startSec,
          endSec: clip.endSec,
          shotStartSec: targetShot.startSec,
          shotEndSec: targetShot.endSec,
          overlapSec,
          message: `Voiceover "${clip.id}" finishes during "${targetShot.shot.id}" outgoing ${targetShot.shot.transitionOut.type} transition (${overlapSec.toFixed(3)}s inside transition window).`,
        });
      }
    }
  }

  const errors = issues.filter((issue) => issue.severity === 'error');
  const warnings = issues.filter((issue) => issue.severity === 'warning');

  return {
    valid: errors.length === 0,
    errors,
    warnings,
    issues,
  };
}

/* -------------------------------------------------------------------------- */
/* StudioAudioMixer (Live Playback + Caching + Stereo Offline Renderer)       */
/* -------------------------------------------------------------------------- */

export interface LiveAudioContextLike extends WebAudioContextLike {
  readonly state?: AudioContextState | string;
  resume?(): Promise<void>;
  close?(): Promise<void>;
}

export interface OfflineAudioContextLike extends WebAudioContextLike {
  startRendering(): Promise<AudioBuffer>;
}

export interface StudioAudioMixerOptions {
  /** Initial master linear gain multiplier (>= 0, default: 1.0). */
  masterGain?: number;
  /** Initial mute flag (default: false). */
  muted?: boolean;
  /** Default BGM ducking multiplier in [0, 1] (default: 0.28). */
  duckGain?: number;
  /** Default BGM ducking lookahead attack in seconds (default: 0.12). */
  duckAttackSec?: number;
  /** Default BGM ducking release swell in seconds (default: 0.35). */
  duckReleaseSec?: number;
  /** Default sample rate for offline rendering (default: 48000). */
  sampleRate?: number;
  /** Enable gentle bus peak limiter before master gain (default: true). */
  enableLimiter?: boolean;
  /** Optional asset URL resolver (e.g. prepending `/projects/<id>/`). */
  resolveAssetUrl?: (src: string) => string;
  /** Optional custom fetcher for external WAV/MP3/OGG assets (defaults to `globalThis.fetch`). */
  fetchAsset?: (url: string) => Promise<ArrayBuffer>;
  /** Optional factory for live AudioContext (injectable for unit tests). */
  liveContextFactory?: () => LiveAudioContextLike;
  /** Optional factory for OfflineAudioContext (injectable for unit tests). */
  offlineContextFactory?: (
    numberOfChannels: number,
    length: number,
    sampleRate: number,
  ) => OfflineAudioContextLike;
}

export interface LivePlaybackOptions {
  /** Lookahead buffer before scheduling live audio in seconds (default: 0.02). */
  lookaheadSec?: number;
  /** Skip external assets that fail to fetch/decode instead of rejecting (default: false). */
  ignoreMissingExternal?: boolean;
  /** Optional override for total playback window duration in seconds. */
  totalDurationSec?: number;
}

export interface OfflineRenderOptions {
  /** Override master gain for offline export (defaults to mixer's masterGain). */
  masterGain?: number;
  /** Respect mixer `muted` flag during offline render (default: true). */
  respectMute?: boolean;
  /** Skip external assets that fail to fetch/decode instead of rejecting (default: false). */
  ignoreMissingExternal?: boolean;
}

function defaultLiveContextFactory(): LiveAudioContextLike {
  const g = globalThis as unknown as {
    AudioContext?: new () => AudioContext;
    webkitAudioContext?: new () => AudioContext;
  };
  const Ctor = g.AudioContext ?? g.webkitAudioContext;
  if (!Ctor) {
    throw new Error('WebAudio AudioContext is not available in this environment.');
  }
  return new Ctor();
}

function defaultOfflineContextFactory(
  numberOfChannels: number,
  length: number,
  sampleRate: number,
): OfflineAudioContextLike {
  const g = globalThis as unknown as {
    OfflineAudioContext?: new (channels: number, length: number, sampleRate: number) => OfflineAudioContext;
    webkitOfflineAudioContext?: new (channels: number, length: number, sampleRate: number) => OfflineAudioContext;
  };
  const Ctor = g.OfflineAudioContext ?? g.webkitOfflineAudioContext;
  if (!Ctor) {
    throw new Error('WebAudio OfflineAudioContext is not available in this environment.');
  }
  return new Ctor(numberOfChannels, length, sampleRate);
}

async function defaultFetchAsset(url: string): Promise<ArrayBuffer> {
  if (typeof globalThis.fetch !== 'function') {
    throw new Error(`globalThis.fetch is unavailable; provide a custom fetchAsset loader to load "${url}".`);
  }
  const response = await globalThis.fetch(url);
  if (!response.ok) {
    throw new Error(`Failed to fetch audio asset "${url}": HTTP ${response.status} ${response.statusText}`);
  }
  return response.arrayBuffer();
}

function evaluateFadeAt(
  localTimeSec: number,
  durationSec: number,
  baseGain: number,
  fadeInSec: number,
  fadeOutSec: number,
): number {
  if (durationSec <= 0 || baseGain <= 0) {
    return 0;
  }
  const t = Math.max(0, Math.min(durationSec, localTimeSec));
  let mult = 1;
  if (fadeInSec > 0 && t < fadeInSec) {
    mult = Math.min(mult, t / fadeInSec);
  }
  if (fadeOutSec > 0 && t > durationSec - fadeOutSec) {
    mult = Math.min(mult, Math.max(0, (durationSec - t) / fadeOutSec));
  }
  return baseGain * Math.max(0, Math.min(1, mult));
}

function applySlicedFadeEnvelope(
  gainParam: AudioParamLike,
  trackDurationSec: number,
  baseGain: number,
  fadeInSec: number,
  fadeOutSec: number,
  sliceStartLocalSec: number,
  sliceEndLocalSec: number,
  audioStartTime: number,
): ClampedFadeDurations {
  const clamped = clampFadeDurations(trackDurationSec, fadeInSec, fadeOutSec);
  const safeSliceStart = Math.max(0, Math.min(trackDurationSec, sliceStartLocalSec));
  const safeSliceEnd = Math.max(safeSliceStart, Math.min(trackDurationSec, sliceEndLocalSec));
  const sliceDur = safeSliceEnd - safeSliceStart;

  if (sliceDur <= EPSILON || baseGain <= 0) {
    gainParam.setValueAtTime(0, Math.max(0, audioStartTime));
    return clamped;
  }

  // Exact un-sliced path delegates directly to applyFadeEnvelope for minimal events
  if (safeSliceStart <= EPSILON && Math.abs(safeSliceEnd - trackDurationSec) <= EPSILON) {
    return applyFadeEnvelope(
      gainParam,
      audioStartTime,
      trackDurationSec,
      baseGain,
      clamped.fadeInSec,
      clamped.fadeOutSec,
    );
  }

  const fadeInEnd = clamped.fadeInSec;
  const fadeOutStart = Math.max(fadeInEnd, trackDurationSec - clamped.fadeOutSec);
  const toAudio = (localSec: number): number => Math.max(0, audioStartTime + (localSec - safeSliceStart));

  const startGain = evaluateFadeAt(
    safeSliceStart,
    trackDurationSec,
    baseGain,
    clamped.fadeInSec,
    clamped.fadeOutSec,
  );
  gainParam.setValueAtTime(startGain, toAudio(safeSliceStart));

  if (clamped.fadeInSec > 0 && safeSliceStart < fadeInEnd - EPSILON) {
    const targetT = Math.min(safeSliceEnd, fadeInEnd);
    const targetGain = evaluateFadeAt(targetT, trackDurationSec, baseGain, clamped.fadeInSec, clamped.fadeOutSec);
    gainParam.linearRampToValueAtTime(targetGain, toAudio(targetT));
  }

  if (clamped.fadeOutSec > 0 && safeSliceEnd > fadeOutStart + EPSILON) {
    if (fadeOutStart > safeSliceStart + EPSILON && fadeOutStart > fadeInEnd + EPSILON) {
      gainParam.setValueAtTime(baseGain, toAudio(fadeOutStart));
    }
    const endGain = evaluateFadeAt(safeSliceEnd, trackDurationSec, baseGain, clamped.fadeInSec, clamped.fadeOutSec);
    gainParam.linearRampToValueAtTime(endGain, toAudio(safeSliceEnd));
  }

  return clamped;
}

export class StudioAudioMixer {
  private masterGain: number;
  private muted: boolean;
  private readonly duckGain: number;
  private readonly duckAttackSec: number;
  private readonly duckReleaseSec: number;
  private readonly sampleRate: number;
  private readonly enableLimiter: boolean;
  private readonly resolveAssetUrl: (src: string) => string;
  private readonly fetchAsset: (url: string) => Promise<ArrayBuffer>;
  private readonly liveContextFactory: () => LiveAudioContextLike;
  private readonly offlineContextFactory: (
    numberOfChannels: number,
    length: number,
    sampleRate: number,
  ) => OfflineAudioContextLike;

  private liveContext: LiveAudioContextLike | null = null;
  private liveMasterGainNode: GainNodeLike | null = null;
  private activeHandles: ScheduledAudioHandle[] = [];
  private activeNodes: AudioNodeLike[] = [];
  private playing = false;
  private playbackOriginAudioTime = 0;
  private playbackStartOffsetSec = 0;
  private lastStoppedTimeSec = 0;

  private readonly decodedCache = new Map<string, AudioBuffer>();
  private readonly rawBytesCache = new Map<string, ArrayBuffer>();
  private readonly inFlightLoads = new Map<string, Promise<AudioBuffer>>();

  constructor(options: StudioAudioMixerOptions = {}) {
    this.masterGain = options.masterGain !== undefined && Number.isFinite(options.masterGain)
      ? Math.max(0, options.masterGain)
      : 1.0;
    this.muted = Boolean(options.muted);
    this.duckGain = clampDuckGain(options.duckGain ?? DEFAULT_DUCK_GAIN, DEFAULT_DUCK_GAIN);
    this.duckAttackSec = sanitizeRampSec(options.duckAttackSec ?? DEFAULT_DUCK_ATTACK_SEC, DEFAULT_DUCK_ATTACK_SEC);
    this.duckReleaseSec = sanitizeRampSec(options.duckReleaseSec ?? DEFAULT_DUCK_RELEASE_SEC, DEFAULT_DUCK_RELEASE_SEC);
    this.sampleRate = options.sampleRate !== undefined && Number.isFinite(options.sampleRate) && options.sampleRate > 0
      ? options.sampleRate
      : DEFAULT_SAMPLE_RATE;
    this.enableLimiter = options.enableLimiter ?? true;
    this.resolveAssetUrl = options.resolveAssetUrl ?? ((src) => src);
    this.fetchAsset = options.fetchAsset ?? defaultFetchAsset;
    this.liveContextFactory = options.liveContextFactory ?? defaultLiveContextFactory;
    this.offlineContextFactory = options.offlineContextFactory ?? defaultOfflineContextFactory;
  }

  /* ---------------------------- Mixer Controls ---------------------------- */

  getMasterGain(): number {
    return this.masterGain;
  }

  setMasterGain(gain: number): void {
    const safeGain = Number.isFinite(gain) ? Math.max(0, gain) : 0;
    this.masterGain = safeGain;
    this.syncLiveMasterGain();
  }

  isMuted(): boolean {
    return this.muted;
  }

  setMuted(muted: boolean): void {
    this.muted = Boolean(muted);
    this.syncLiveMasterGain();
  }

  isPlaying(): boolean {
    return this.playing;
  }

  getCurrentTimeSec(): number {
    if (!this.playing || !this.liveContext) {
      return this.lastStoppedTimeSec;
    }
    const elapsed = Math.max(0, this.liveContext.currentTime - this.playbackOriginAudioTime);
    return this.playbackStartOffsetSec + elapsed;
  }

  private syncLiveMasterGain(): void {
    if (!this.liveMasterGainNode || !this.liveContext) {
      return;
    }
    const effective = this.muted ? 0 : this.masterGain;
    const now = Math.max(0, this.liveContext.currentTime);
    this.liveMasterGainNode.gain.setValueAtTime(effective, now);
    this.liveMasterGainNode.gain.value = effective;
  }

  /* ----------------------- External Audio Caching ------------------------- */

  registerExternalBuffer(src: string, buffer: AudioBuffer): void {
    this.decodedCache.set(src, buffer);
  }

  getCachedBuffer(src: string): AudioBuffer | undefined {
    return this.decodedCache.get(src);
  }

  getExternalTrackDuration(track: ExternalAudioTrack): number | undefined {
    if (track.durationSec !== undefined && Number.isFinite(track.durationSec) && track.durationSec > 0) {
      return track.durationSec;
    }
    const buffer = this.decodedCache.get(track.src);
    if (!buffer) {
      return undefined;
    }
    const offset = track.offsetSec !== undefined && Number.isFinite(track.offsetSec)
      ? Math.max(0, track.offsetSec)
      : 0;
    return Math.max(0, buffer.duration - offset);
  }

  clearCache(): void {
    this.decodedCache.clear();
    this.rawBytesCache.clear();
    this.inFlightLoads.clear();
  }

  async loadExternalTrack(src: string, context?: WebAudioContextLike): Promise<AudioBuffer> {
    const cached = this.decodedCache.get(src);
    if (cached) {
      return cached;
    }

    const inFlight = this.inFlightLoads.get(src);
    if (inFlight) {
      return inFlight;
    }

    const loadPromise = (async () => {
      let rawBytes = this.rawBytesCache.get(src);
      if (!rawBytes) {
        const url = this.resolveAssetUrl(src);
        rawBytes = await this.fetchAsset(url);
        this.rawBytesCache.set(src, rawBytes);
      }

      const decodeCtx = context ?? this.ensureLiveContext();
      if (typeof decodeCtx.decodeAudioData !== 'function') {
        throw new Error(`Audio context does not implement decodeAudioData for asset "${src}".`);
      }

      // Always slice before decodeAudioData so the cached ArrayBuffer is never detached
      const decoded = (await decodeCtx.decodeAudioData(rawBytes.slice(0))) as AudioBuffer;
      this.decodedCache.set(src, decoded);
      return decoded;
    })();

    this.inFlightLoads.set(src, loadPromise);
    try {
      return await loadPromise;
    } finally {
      this.inFlightLoads.delete(src);
    }
  }

  async preloadExternalTracks(
    tracks: readonly AudioTrack[],
    context?: WebAudioContextLike,
    ignoreMissing = false,
  ): Promise<Map<string, AudioBuffer>> {
    const result = new Map<string, AudioBuffer>();
    const uniqueSrcs = new Set<string>();
    for (const track of tracks) {
      if (track.type === 'external') {
        uniqueSrcs.add(track.src);
      }
    }

    await Promise.all(
      Array.from(uniqueSrcs).map(async (src) => {
        try {
          const buf = await this.loadExternalTrack(src, context);
          result.set(src, buf);
        } catch (err) {
          if (!ignoreMissing) {
            throw err;
          }
        }
      }),
    );
    return result;
  }

  /* ---------------------------- Live Playback ----------------------------- */

  private ensureLiveContext(): LiveAudioContextLike {
    if (!this.liveContext) {
      this.liveContext = this.liveContextFactory();
    }
    return this.liveContext;
  }

  async startPlayback(
    tracks: readonly AudioTrack[],
    startOffsetSec = 0,
    options: LivePlaybackOptions = {},
  ): Promise<void> {
    this.stopPlayback();

    const safeOffset = Number.isFinite(startOffsetSec) ? Math.max(0, startOffsetSec) : 0;
    const lookaheadSec = options.lookaheadSec !== undefined && Number.isFinite(options.lookaheadSec)
      ? Math.max(0, options.lookaheadSec)
      : 0.02;

    const ctx = this.ensureLiveContext();
    if (ctx.state === 'suspended' && typeof ctx.resume === 'function') {
      await ctx.resume();
    }

    await this.preloadExternalTracks(tracks, ctx, Boolean(options.ignoreMissingExternal));

    const { busInput, masterGainNode, busNodes } = this.createMasterChain(
      ctx,
      this.muted ? 0 : this.masterGain,
    );
    this.liveMasterGainNode = masterGainNode;
    this.activeNodes.push(...busNodes);

    const audioOriginTime = Math.max(0, ctx.currentTime) + lookaheadSec;
    this.playbackOriginAudioTime = audioOriginTime;
    this.playbackStartOffsetSec = safeOffset;
    this.lastStoppedTimeSec = safeOffset;

    const scheduled = this.scheduleTracksOnContext(
      ctx,
      busInput,
      tracks,
      safeOffset,
      audioOriginTime,
      options.totalDurationSec,
    );
    this.activeHandles.push(...scheduled.handles);
    this.activeNodes.push(...scheduled.nodes);
    this.playing = true;
  }

  stopPlayback(): void {
    if (this.playing && this.liveContext) {
      this.lastStoppedTimeSec = this.getCurrentTimeSec();
    }
    this.playing = false;

    for (const handle of this.activeHandles) {
      try {
        handle.stop();
      } catch {
        // ignore WebAudio teardown errors
      }
    }
    this.activeHandles = [];

    for (const node of this.activeNodes) {
      try {
        node.disconnect?.();
      } catch {
        // ignore already-disconnected nodes
      }
    }
    this.activeNodes = [];
    this.liveMasterGainNode = null;
  }

  async dispose(): Promise<void> {
    this.stopPlayback();
    if (this.liveContext && typeof this.liveContext.close === 'function') {
      try {
        await this.liveContext.close();
      } catch {
        // ignore close errors on already-closed context
      }
    }
    this.liveContext = null;
    this.clearCache();
  }

  /* ----------------------- Sample-Accurate Offline Mix -------------------- */

  /**
   * Render all procedural and external audio tracks with sample-accurate BGM
   * ducking and fade envelopes into a stereo `AudioBuffer` ready for WebCodecs MP4 export.
   */
  async renderOfflineAudioBuffer(
    tracks: readonly AudioTrack[],
    durationSec: number,
    sampleRate: number = this.sampleRate,
    options: OfflineRenderOptions = {},
  ): Promise<AudioBuffer> {
    if (!Number.isFinite(durationSec) || durationSec <= 0) {
      throw new RangeError(`durationSec must be a positive finite number, received ${String(durationSec)}`);
    }
    if (!Number.isFinite(sampleRate) || sampleRate <= 0) {
      throw new RangeError(`sampleRate must be a positive finite number, received ${String(sampleRate)}`);
    }

    const frameCount = Math.max(1, Math.round(durationSec * sampleRate));
    const offlineCtx = this.offlineContextFactory(2, frameCount, sampleRate);

    await this.preloadExternalTracks(tracks, offlineCtx, Boolean(options.ignoreMissingExternal));

    const respectMute = options.respectMute ?? true;
    const effectiveMasterGain =
      options.masterGain !== undefined && Number.isFinite(options.masterGain)
        ? Math.max(0, options.masterGain)
        : respectMute && this.muted
          ? 0
          : this.masterGain;

    const { busInput } = this.createMasterChain(offlineCtx, effectiveMasterGain);
    this.scheduleTracksOnContext(offlineCtx, busInput, tracks, 0, 0, durationSec);

    return offlineCtx.startRendering();
  }

  /* -------------------------- Shared Scheduling --------------------------- */

  private createMasterChain(
    ctx: WebAudioContextLike,
    masterGainValue: number,
  ): {
    busInput: AudioNodeLike;
    masterGainNode: GainNodeLike;
    busNodes: AudioNodeLike[];
  } {
    const masterGainNode = ctx.createGain();
    masterGainNode.gain.setValueAtTime(masterGainValue, Math.max(0, ctx.currentTime));
    masterGainNode.gain.value = masterGainValue;
    masterGainNode.connect(ctx.destination);

    const busNodes: AudioNodeLike[] = [masterGainNode];

    if (this.enableLimiter && typeof ctx.createDynamicsCompressor === 'function') {
      const limiter = ctx.createDynamicsCompressor();
      limiter.threshold?.setValueAtTime(-1.5, Math.max(0, ctx.currentTime));
      limiter.knee?.setValueAtTime(6, Math.max(0, ctx.currentTime));
      limiter.ratio?.setValueAtTime(4, Math.max(0, ctx.currentTime));
      limiter.attack?.setValueAtTime(0.003, Math.max(0, ctx.currentTime));
      limiter.release?.setValueAtTime(0.12, Math.max(0, ctx.currentTime));
      limiter.connect(masterGainNode);
      busNodes.push(limiter);
      return { busInput: limiter, masterGainNode, busNodes };
    }

    return { busInput: masterGainNode, masterGainNode, busNodes };
  }

  private resolveTrackDurationSec(track: AudioTrack): number {
    if (track.type === 'procedural') {
      return Number.isFinite(track.durationSec) && track.durationSec > 0 ? track.durationSec : 0;
    }
    return this.getExternalTrackDuration(track) ?? 0;
  }

  private scheduleTracksOnContext(
    ctx: WebAudioContextLike,
    busInput: AudioNodeLike,
    tracks: readonly AudioTrack[],
    timelineOffsetSec: number,
    audioOriginTime: number,
    maxTimelineEndSec?: number,
  ): { handles: ScheduledAudioHandle[]; nodes: AudioNodeLike[] } {
    const handles: ScheduledAudioHandle[] = [];
    const nodes: AudioNodeLike[] = [];

    // Resolve concrete spans for all tracks first so ducking envelopes know exact VO durations
    const duckableInputs: DuckableTrackInput[] = [];
    const voiceoverInputs: VoiceoverWindowInput[] = [];

    for (const track of tracks) {
      const durationSec = this.resolveTrackDurationSec(track);
      if (durationSec <= EPSILON) {
        continue;
      }
      if (track.role === 'voiceover') {
        voiceoverInputs.push({
          id: track.id,
          role: track.role,
          startSec: track.startSec,
          durationSec,
        });
      }
      const wantsDuck = track.duckOnVoiceover ?? track.role === 'bgm';
      if (wantsDuck) {
        const trackEnd = track.startSec + durationSec;
        const effectiveEnd = maxTimelineEndSec !== undefined
          ? Math.min(trackEnd, maxTimelineEndSec)
          : trackEnd;
        if (effectiveEnd > track.startSec + EPSILON) {
          duckableInputs.push({
            id: track.id,
            role: track.role,
            startSec: track.startSec,
            durationSec: effectiveEnd - track.startSec,
            gain: track.gain,
            duckOnVoiceover: track.duckOnVoiceover,
            duckGain: track.duckGain,
          });
        }
      }
    }

    const envelopes = computeDuckingEnvelopes(
      duckableInputs,
      voiceoverInputs,
      this.duckGain,
      this.duckAttackSec,
      this.duckReleaseSec,
    );
    const envelopeByTrackId = new Map<string, DuckingEnvelope>();
    for (const env of envelopes) {
      envelopeByTrackId.set(env.trackId, env);
    }

    for (const track of tracks) {
      const trackDuration = this.resolveTrackDurationSec(track);
      if (trackDuration <= EPSILON) {
        continue;
      }

      const trackStart = Math.max(0, track.startSec);
      const rawTrackEnd = trackStart + trackDuration;
      const clippedEnd = maxTimelineEndSec !== undefined
        ? Math.min(rawTrackEnd, maxTimelineEndSec)
        : rawTrackEnd;
      const clippedStart = Math.max(trackStart, timelineOffsetSec);

      if (clippedEnd <= clippedStart + EPSILON) {
        continue;
      }

      const duckGainNode = ctx.createGain();
      duckGainNode.connect(busInput);
      nodes.push(duckGainNode);

      const envelope = envelopeByTrackId.get(track.id);
      if (envelope) {
        applyDuckingEnvelope(duckGainNode.gain, envelope, timelineOffsetSec, audioOriginTime);
      } else {
        duckGainNode.gain.setValueAtTime(1, Math.max(0, audioOriginTime));
      }

      if (track.type === 'procedural') {
        const handle = this.scheduleProceduralSegment(
          ctx,
          duckGainNode,
          track,
          trackStart,
          trackDuration,
          clippedStart,
          clippedEnd,
          timelineOffsetSec,
          audioOriginTime,
        );
        handles.push(handle);
      } else {
        const handle = this.scheduleExternalSegment(
          ctx,
          duckGainNode,
          track,
          trackStart,
          trackDuration,
          clippedStart,
          clippedEnd,
          timelineOffsetSec,
          audioOriginTime,
        );
        if (handle) {
          handles.push(handle);
        }
      }
    }

    return { handles, nodes };
  }

  private scheduleProceduralSegment(
    ctx: WebAudioContextLike,
    destination: AudioNodeLike,
    track: ProceduralAudioTrack,
    trackStart: number,
    trackDuration: number,
    clippedStart: number,
    clippedEnd: number,
    timelineOffsetSec: number,
    audioOriginTime: number,
  ): ScheduledAudioHandle {
    const audioStart = Math.max(0, audioOriginTime + (clippedStart - timelineOffsetSec));
    const sliceDuration = clippedEnd - clippedStart;
    const elapsedInTrack = clippedStart - trackStart;
    const isFullSpan =
      elapsedInTrack <= EPSILON && Math.abs(clippedEnd - (trackStart + trackDuration)) <= EPSILON;

    if (isFullSpan) {
      return scheduleProceduralCue(ctx, destination, {
        cue: track.cue,
        startSec: audioStart,
        durationSec: trackDuration,
        gain: track.gain,
        intensity: track.intensity,
        fadeInSec: track.fadeInSec,
        fadeOutSec: track.fadeOutSec,
        trackId: track.id,
      });
    }

    const def = getProceduralCueDefinition(track.cue);
    const effectiveGain = track.gain !== undefined && Number.isFinite(track.gain)
      ? Math.max(0, track.gain)
      : def.defaultGain;

    const sliceFadeGain = ctx.createGain();
    sliceFadeGain.connect(destination);
    const clamped = applySlicedFadeEnvelope(
      sliceFadeGain.gain,
      trackDuration,
      effectiveGain,
      track.fadeInSec ?? 0,
      track.fadeOutSec ?? 0,
      elapsedInTrack,
      elapsedInTrack + sliceDuration,
      audioStart,
    );

    const innerHandle = scheduleProceduralCue(ctx, sliceFadeGain, {
      cue: track.cue,
      startSec: audioStart,
      durationSec: sliceDuration,
      gain: effectiveGain > 0 ? 1 : 0,
      intensity: track.intensity,
      fadeInSec: 0,
      fadeOutSec: 0,
      trackId: track.id,
    });

    return {
      cue: track.cue,
      trackId: track.id,
      startSec: audioStart,
      endSec: audioStart + sliceDuration,
      durationSec: sliceDuration,
      fadeInSec: clamped.fadeInSec,
      fadeOutSec: clamped.fadeOutSec,
      outputNode: sliceFadeGain,
      nodes: [...innerHandle.nodes, sliceFadeGain],
      stop: (atTime?: number) => {
        innerHandle.stop(atTime);
        try {
          sliceFadeGain.disconnect?.();
        } catch {
          // ignore disconnect errors
        }
      },
    };
  }

  private scheduleExternalSegment(
    ctx: WebAudioContextLike,
    destination: AudioNodeLike,
    track: ExternalAudioTrack,
    trackStart: number,
    trackDuration: number,
    clippedStart: number,
    clippedEnd: number,
    timelineOffsetSec: number,
    audioOriginTime: number,
  ): ScheduledAudioHandle | null {
    const buffer = this.decodedCache.get(track.src);
    if (!buffer || buffer.duration <= EPSILON) {
      return null;
    }

    const baseOffset = track.offsetSec !== undefined && Number.isFinite(track.offsetSec)
      ? Math.max(0, track.offsetSec)
      : 0;
    const seekDelta = clippedStart - trackStart;
    let bufferOffset = baseOffset + seekDelta;
    let playDuration = clippedEnd - clippedStart;

    if (track.loop) {
      bufferOffset = bufferOffset % buffer.duration;
    } else {
      if (bufferOffset >= buffer.duration - EPSILON) {
        return null;
      }
      playDuration = Math.min(playDuration, buffer.duration - bufferOffset);
    }

    if (playDuration <= EPSILON) {
      return null;
    }

    const audioStart = Math.max(0, audioOriginTime + (clippedStart - timelineOffsetSec));
    const gainValue = track.gain !== undefined && Number.isFinite(track.gain)
      ? Math.max(0, track.gain)
      : 1;

    const source = ctx.createBufferSource();
    source.buffer = buffer;
    source.loop = Boolean(track.loop);

    const trackGain = ctx.createGain();
    const sliceStartLocal = seekDelta;
    const sliceEndLocal = seekDelta + playDuration;
    const clampedFades = applySlicedFadeEnvelope(
      trackGain.gain,
      trackDuration,
      gainValue,
      track.fadeInSec ?? 0,
      track.fadeOutSec ?? 0,
      sliceStartLocal,
      sliceEndLocal,
      audioStart,
    );

    source.connect(trackGain);
    trackGain.connect(destination);
    source.start(audioStart, bufferOffset, playDuration);

    const handleNodes: AudioNodeLike[] = [source, trackGain];
    let stopped = false;

    return {
      trackId: track.id,
      startSec: audioStart,
      endSec: audioStart + playDuration,
      durationSec: playDuration,
      fadeInSec: clampedFades.fadeInSec,
      fadeOutSec: clampedFades.fadeOutSec,
      outputNode: trackGain,
      nodes: handleNodes,
      stop: (atTime?: number) => {
        if (stopped) {
          return;
        }
        stopped = true;
        try {
          source.stop(atTime);
        } catch {
          // ignore if source already ended
        }
        for (const node of handleNodes) {
          try {
            node.disconnect?.();
          } catch {
            // ignore disconnect errors
          }
        }
      },
    };
  }
}
