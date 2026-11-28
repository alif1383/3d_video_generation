import { describe, expect, it } from 'vitest';
import {
  getActiveSubtitles,
  renderSubtitles,
  resolveSpeakerColor,
  wrapSubtitleText,
} from '../../src/compositor/subtitles.js';
import type { SubtitleCue } from '../../src/core/types.js';
import { createMockCanvasContext } from './mockCanvas.js';

const SAMPLE_CUES: SubtitleCue[] = [
  {
    id: 'cue_1',
    startSec: 1.0,
    endSec: 3.5,
    speaker: 'Dispatch',
    text: 'All units, be advised: stolen convertible southbound on Ocean Drive.',
    shotId: 'bridge_chase',
  },
  {
    id: 'cue_2',
    startSec: 3.5,
    endSec: 6.0,
    speaker: 'Lucia',
    speakerColor: '#ff3399',
    text: 'Hold on, Jason—taking the bridge ramp now!',
    shotId: 'ocean_drive',
  },
  {
    id: 'cue_3',
    startSec: 4.5,
    endSec: 5.5,
    speaker: 'Jason',
    text: 'Floor it!',
    shotId: 'ocean_drive',
  },
];

describe('subtitles: getActiveSubtitles (strict [startSec, endSec) zero-bleed)', () => {
  it('activates strictly on startSec and deactivates strictly at and past endSec', () => {
    expect(getActiveSubtitles(SAMPLE_CUES, 0.999)).toEqual([]);
    expect(getActiveSubtitles(SAMPLE_CUES, 1.0).map((c) => c.id)).toEqual(['cue_1']);
    expect(getActiveSubtitles(SAMPLE_CUES, 2.25).map((c) => c.id)).toEqual(['cue_1']);
    expect(getActiveSubtitles(SAMPLE_CUES, 3.4999).map((c) => c.id)).toEqual(['cue_1']);

    // Exact boundary at 3.5: cue_1 MUST NOT bleed; cue_2 begins cleanly
    expect(getActiveSubtitles(SAMPLE_CUES, 3.5).map((c) => c.id)).toEqual(['cue_2']);

    // Overlap between cue_2 and cue_3 preserves startSec ordering
    expect(getActiveSubtitles(SAMPLE_CUES, 5.0).map((c) => c.id)).toEqual(['cue_2', 'cue_3']);

    // Exact endSec of cue_3 (5.5) and cue_2 (6.0): strict zero-bleed
    expect(getActiveSubtitles(SAMPLE_CUES, 5.5).map((c) => c.id)).toEqual(['cue_2']);
    expect(getActiveSubtitles(SAMPLE_CUES, 6.0)).toEqual([]);
    expect(getActiveSubtitles(SAMPLE_CUES, 6.001)).toEqual([]);
  });

  it('enforces shotId scoping to prevent bleed across shot boundaries', () => {
    expect(getActiveSubtitles(SAMPLE_CUES, 2.0, 'bridge_chase').map((c) => c.id)).toEqual(['cue_1']);
    expect(getActiveSubtitles(SAMPLE_CUES, 2.0, 'intro_card')).toEqual([]);
    expect(getActiveSubtitles(SAMPLE_CUES, 4.8, 'ocean_drive').map((c) => c.id)).toEqual([
      'cue_2',
      'cue_3',
    ]);
  });

  it('filters malformed, zero-duration, blank, and NaN timestamps safely', () => {
    const malformed: SubtitleCue[] = [
      { id: 'zero', startSec: 2, endSec: 2, text: 'Zero length' },
      { id: 'rev', startSec: 5, endSec: 3, text: 'Reversed' },
      { id: 'blank', startSec: 0, endSec: 5, text: '   ' },
      { id: 'nan', startSec: Number.NaN, endSec: 5, text: 'Invalid' },
      { id: 'ok', startSec: 1, endSec: 4, text: 'Valid line' },
    ];
    expect(getActiveSubtitles(malformed, 2).map((c) => c.id)).toEqual(['ok']);
    expect(getActiveSubtitles(malformed, Number.NaN)).toEqual([]);
    expect(getActiveSubtitles(undefined, 2)).toEqual([]);
  });
});

describe('subtitles: resolveSpeakerColor', () => {
  it('follows priority: cue.speakerColor -> options.speakerColors -> builtin -> default', () => {
    expect(
      resolveSpeakerColor(
        { speaker: 'Lucia', speakerColor: '#123456' },
        { speakerColors: { Lucia: '#abcdef' }, defaultSpeakerColor: '#ffffff' },
      ),
    ).toBe('#123456');

    expect(
      resolveSpeakerColor(
        { speaker: 'lucia' },
        { speakerColors: { Lucia: '#abcdef' }, defaultSpeakerColor: '#ffffff' },
      ),
    ).toBe('#abcdef');

    expect(resolveSpeakerColor({ speaker: 'Dispatch' })).toBe('#38bdf8');
    expect(resolveSpeakerColor({ speaker: 'Jason' })).toBe('#fbbf24');
    expect(resolveSpeakerColor({ speaker: 'Unknown' }, { defaultSpeakerColor: '#cccccc' })).toBe(
      '#cccccc',
    );
  });
});

describe('subtitles: wrapSubtitleText', () => {
  const fixedMeasure = (s: string) => s.length * 10;

  it('wraps cleanly at word boundaries and respects explicit newlines', () => {
    const lines = wrapSubtitleText('All units pursue suspect on Ocean Drive', 160, fixedMeasure);
    expect(lines.length).toBeGreaterThan(1);
    for (const line of lines) {
      expect(fixedMeasure(line)).toBeLessThanOrEqual(160);
    }

    const withNewline = wrapSubtitleText('Line one\nLine two', 500, fixedMeasure);
    expect(withNewline).toEqual(['Line one', 'Line two']);
  });

  it('splits excessively long unbroken words and enforces maxLines with ellipsis', () => {
    const broken = wrapSubtitleText('SUPERCALIFRAGILISTIC', 60, fixedMeasure);
    expect(broken.length).toBeGreaterThan(2);
    for (const part of broken) {
      expect(fixedMeasure(part)).toBeLessThanOrEqual(60);
    }

    const capped = wrapSubtitleText(
      'One two three four five six seven eight nine ten',
      100,
      fixedMeasure,
      2,
    );
    expect(capped).toHaveLength(2);
    expect(capped[1].endsWith('…')).toBe(true);
    expect(fixedMeasure(capped[1])).toBeLessThanOrEqual(100);
  });

  it('returns empty array for blank strings', () => {
    expect(wrapSubtitleText('   \n  ', 200, fixedMeasure)).toEqual([]);
  });
});

describe('subtitles: renderSubtitles on mock Canvas2D', () => {
  it('draws nothing and returns empty when no cues are active', () => {
    const { ctx, calls, saveDepth } = createMockCanvasContext();
    const active = renderSubtitles(ctx, 1280, 720, SAMPLE_CUES, 6.0);
    expect(active).toEqual([]);
    expect(calls.length).toBe(0);
    expect(saveDepth()).toBe(0);
  });

  it('renders crisp speaker-colored text and backdrop pill with balanced save/restore', () => {
    const { ctx, calls, saveDepth } = createMockCanvasContext({ charWidthPx: 10 });
    const active = renderSubtitles(ctx, 1280, 720, SAMPLE_CUES, 4.0, {
      activeShotId: 'ocean_drive',
      letterboxRatio: 0.08,
    });

    expect(active.map((c) => c.id)).toEqual(['cue_2']);
    expect(saveDepth()).toBe(0);

    const textCalls = calls.filter((c) => c.method === 'fillText');
    expect(textCalls.length).toBeGreaterThanOrEqual(2);

    // Speaker tag uses cue.speakerColor '#ff3399'
    const speakerDraw = textCalls.find((c) => c.args[0] === 'LUCIA: ');
    expect(speakerDraw).toBeDefined();
    expect(speakerDraw!.args[3]).toBe('#ff3399');

    // Subtitle renders safely above the bottom letterbox bar
    const bottomBarTop = 720 - Math.round(720 * 0.08);
    for (const draw of textCalls) {
      expect(draw.args[2] as number).toBeLessThan(bottomBarTop);
    }
  });

  it('preserves explicit newlines when rendering speaker-prefixed cues', () => {
    const { ctx, calls, saveDepth } = createMockCanvasContext({ charWidthPx: 8 });
    const newlineCues: SubtitleCue[] = [
      {
        id: 'nl_1',
        startSec: 0,
        endSec: 2,
        speaker: 'Dispatch',
        text: 'First line\nSecond line',
      },
    ];
    renderSubtitles(ctx, 1280, 720, newlineCues, 0.5);
    expect(saveDepth()).toBe(0);
    const drawnTexts = calls.filter((c) => c.method === 'fillText').map((c) => c.args[0]);
    expect(drawnTexts).toContain('DISPATCH: ');
    expect(drawnTexts).toContain('First line');
    expect(drawnTexts).toContain('Second line');
  });
});
