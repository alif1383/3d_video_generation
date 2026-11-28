import { describe, expect, it, vi } from 'vitest';
import {
  clampWipeRatio,
  computeQuadViewports,
  formatQuadBadge,
  renderAbWipeFrame,
  renderQuadCompareFrame,
  type QuadCompareSlot,
} from '../../src/compositor/quadCompare.js';
import {
  normalizeTransitionType,
  renderProjectFrame,
  type FrameSourceImage,
  type RenderProjectFrameOptions,
  type ShotAssetMap,
} from '../../src/compositor/renderer.js';
import type {
  HudRenderContext,
  ProjectManifest,
  ThemeId,
  ThemePlugin,
  TitleCardRenderContext,
} from '../../src/core/types.js';
import { createMockCanvasContext } from './mockCanvas.js';

function makeMockImage(id: string, width = 1280, height = 720): FrameSourceImage {
  return { id, width, height } as unknown as FrameSourceImage;
}

function makeMockTheme(
  onTitleCard?: (c: TitleCardRenderContext) => void,
  onHud?: (c: HudRenderContext) => void,
): ThemePlugin {
  return {
    id: 'gta-vice',
    name: 'Mock Vice Theme',
    description: 'Unit test theme plugin injected via DI',
    palette: {
      primary: '#ff4da6',
      secondary: '#38bdf8',
      accent: '#fbbf24',
      background: '#090b12',
      text: '#ffffff',
      subtitleText: '#f8fafc',
    },
    defaultVfx: {
      bloom: 0.2,
      vignette: 0.25,
    },
    colorFilterCss: 'contrast(1.06) saturate(1.12)',
    renderTitleCard(context) {
      onTitleCard?.(context);
      context.ctx.fillStyle = '#111827';
      context.ctx.fillRect(0, 0, context.width, context.height);
      context.ctx.fillStyle = '#ffffff';
      context.ctx.fillText(context.shot.title, context.width * 0.5, context.height * 0.5);
    },
    renderHud(context) {
      onHud?.(context);
      context.ctx.fillStyle = '#fbbf24';
      context.ctx.fillText(`HUD:${context.shotId}`, 24, 24);
    },
  };
}

describe('quadCompare: computeQuadViewports', () => {
  it('computes exact non-overlapping 2x2 quadrants and divider lines for 1080p and 720p', () => {
    const layout1080 = computeQuadViewports(1920, 1080, 2);
    const [tl, tr, bl, br] = layout1080.rects;

    expect(tl).toEqual({ x: 0, y: 0, width: 959, height: 539 });
    expect(tr).toEqual({ x: 961, y: 0, width: 959, height: 539 });
    expect(bl).toEqual({ x: 0, y: 541, width: 959, height: 539 });
    expect(br).toEqual({ x: 961, y: 541, width: 959, height: 539 });

    expect(layout1080.verticalDivider.rect).toEqual({ x: 959, y: 0, width: 2, height: 1080 });
    expect(layout1080.horizontalDivider.rect).toEqual({ x: 0, y: 539, width: 1920, height: 2 });
    expect(tl.width + layout1080.dividerThickness + tr.width).toBe(1920);
    expect(tl.height + layout1080.dividerThickness + bl.height).toBe(1080);
  });

  it('accounts for every pixel on odd dimensions and supports dividerThickness=0', () => {
    const odd = computeQuadViewports(1281, 721, 3);
    const [tl, tr, bl] = odd.rects;
    expect(tl.width + 3 + tr.width).toBe(1281);
    expect(tl.height + 3 + bl.height).toBe(721);
    expect(tr.x).toBe(tl.width + 3);
    expect(bl.y).toBe(tl.height + 3);

    const seamless = computeQuadViewports(1280, 720, 0);
    expect(seamless.dividerThickness).toBe(0);
    expect(seamless.rects[0]).toEqual({ x: 0, y: 0, width: 640, height: 360 });
    expect(seamless.rects[3]).toEqual({ x: 640, y: 360, width: 640, height: 360 });
  });

  it('handles degenerate zero/negative dimensions cleanly', () => {
    const zero = computeQuadViewports(0, 720);
    expect(zero.width).toBe(0);
    expect(zero.rects.every((r) => r.width === 0)).toBe(true);
  });
});

describe('quadCompare: formatQuadBadge & clampWipeRatio', () => {
  it('formats concise corner pills (Model • +M GPU • FPS • ms/f) and handles minimal QuadSlotSpec', () => {
    expect(
      formatQuadBadge({
        label: 'v4.26',
        model: 'rife-v4.26',
        inbetweens: 3,
        effectiveFps: 20,
        msPerFrame: 14.26,
      }),
    ).toBe('rife-v4.26 • +3 GPU • 20 FPS • 14.3 ms/f');

    expect(
      formatQuadBadge({
        label: 'v4.6',
        effectiveFps: 30,
        telemetry: {
          model: 'rife-v4.6',
          inbetweens: 5,
          msPerSynthesizedFrame: 9.4,
        },
      }),
    ).toBe('rife-v4.6 • +5 GPU • 30 FPS • 9.4 ms/f');

    expect(
      formatQuadBadge({
        label: 'Raw Baseline',
        inbetweens: 0,
        effectiveFps: 5,
      }),
    ).toBe('Raw Baseline • +0 Raw • 5 FPS');

    // Plain QuadSlotSpec without duplicate FPS
    expect(
      formatQuadBadge({
        label: 'RIFE v4.26 (+3 | 20 FPS)',
        effectiveFps: 20,
        sublabel: '33 frames · 0.62s',
      }),
    ).toBe('RIFE v4.26 (+3 | 20 FPS) • 33 frames · 0.62s');

    expect(
      formatQuadBadge({
        label: 'RIFE v4.26',
        effectiveFps: 12.5,
        totalFrames: 33,
      }),
    ).toBe('RIFE v4.26 • 12.5 FPS • 33f');
  });

  it('clamps A/B wipe ratio safely to [0, 1]', () => {
    expect(clampWipeRatio(-1.5)).toBe(0);
    expect(clampWipeRatio(0)).toBe(0);
    expect(clampWipeRatio(0.35)).toBe(0.35);
    expect(clampWipeRatio(1)).toBe(1);
    expect(clampWipeRatio(2.8)).toBe(1);
    expect(clampWipeRatio(Number.NEGATIVE_INFINITY)).toBe(0);
    expect(clampWipeRatio(Number.POSITIVE_INFINITY)).toBe(1);
    expect(clampWipeRatio(Number.NaN)).toBe(0.5);
  });
});

describe('quadCompare: renderQuadCompareFrame & renderAbWipeFrame', () => {
  it('renders 4 synchronized slots at the exact same timeSec with corner badges and single-audio invariant', () => {
    const { ctx, calls, saveDepth } = createMockCanvasContext();
    const seenTimes: number[] = [];
    const seenDims: Array<[number, number]> = [];

    const makeSlot = (model: string, m: number, fps: number, ms: number): QuadCompareSlot => ({
      spec: {
        label: model,
        model,
        inbetweens: m,
        effectiveFps: fps,
        msPerFrame: ms,
        accentColor: '#38bdf8',
      },
      render(slotCtx, sw, sh, t) {
        seenTimes.push(t);
        seenDims.push([sw, sh]);
        slotCtx.fillStyle = '#1e293b';
        slotCtx.fillRect(0, 0, sw, sh);
      },
    });

    const result = renderQuadCompareFrame(ctx, 1280, 720, 1.45, {
      slots: [
        makeSlot('raw', 0, 5, 0),
        makeSlot('rife-v4.6', 1, 10, 8.2),
        makeSlot('rife-v4.26', 3, 20, 14.5),
        makeSlot('rife-v4.26', 5, 30, 15.1),
      ],
      dividerThickness: 2,
    });

    expect(saveDepth()).toBe(0);
    expect(result.renderedSlots).toBe(4);
    expect(result.audioSourceCount).toBe(1);
    expect(seenTimes).toEqual([1.45, 1.45, 1.45, 1.45]);
    expect(seenDims).toEqual([
      [639, 359],
      [639, 359],
      [639, 359],
      [639, 359],
    ]);
    expect(result.badges[2]).toBe('rife-v4.26 • +3 GPU • 20 FPS • 14.5 ms/f');

    // Confirm clip & badge fillText occurred for all 4 quadrants
    expect(calls.filter((c) => c.method === 'clip').length).toBe(4);
    const badgeTexts = calls.filter((c) => c.method === 'fillText').map((c) => c.args[0]);
    expect(badgeTexts).toEqual(result.badges);
  });

  it('renders A/B split-wipe with clamped ratio, crisp side labels, and boundary 0/1 shortcuts', () => {
    const leftSpy = vi.fn();
    const rightSpy = vi.fn();
    const { ctx, calls, saveDepth } = createMockCanvasContext();

    const mid = renderAbWipeFrame(ctx, 1000, 500, 0.8, {
      splitRatio: 0.4,
      left: {
        spec: { label: 'v4.6', model: 'rife-v4.6', inbetweens: 3, effectiveFps: 20, msPerFrame: 9.5 },
        render: leftSpy,
      },
      right: {
        spec: { label: 'v4.26', model: 'rife-v4.26', inbetweens: 3, effectiveFps: 20, msPerFrame: 14.1 },
        render: rightSpy,
      },
    });

    expect(saveDepth()).toBe(0);
    expect(mid.splitRatio).toBe(0.4);
    expect(mid.splitX).toBe(400);
    expect(mid.audioSourceCount).toBe(1);
    expect(leftSpy).toHaveBeenCalledTimes(1);
    expect(rightSpy).toHaveBeenCalledTimes(1);
    expect(leftSpy.mock.calls[0][3]).toBe(0.8);
    expect(rightSpy.mock.calls[0][3]).toBe(0.8);

    const clipRects = calls.filter((c) => c.method === 'rect').map((c) => c.args);
    expect(clipRects).toContainEqual([0, 0, 400, 500]);
    expect(clipRects).toContainEqual([400, 0, 600, 500]);

    // Boundary splitRatio = -2 clamps to 0 (only right side draws)
    leftSpy.mockClear();
    rightSpy.mockClear();
    const clampedZero = renderAbWipeFrame(ctx, 1000, 500, 1.0, {
      splitRatio: -2,
      left: { spec: { label: 'A' }, render: leftSpy },
      right: { spec: { label: 'B' }, render: rightSpy },
    });
    expect(clampedZero.splitRatio).toBe(0);
    expect(clampedZero.splitX).toBe(0);
    expect(leftSpy).not.toHaveBeenCalled();
    expect(rightSpy).toHaveBeenCalledTimes(1);

    // Boundary splitRatio = 5 clamps to 1 (only left side draws)
    leftSpy.mockClear();
    rightSpy.mockClear();
    const clampedOne = renderAbWipeFrame(ctx, 1000, 500, 1.0, {
      splitRatio: 5,
      left: { spec: { label: 'A' }, render: leftSpy },
      right: { spec: { label: 'B' }, render: rightSpy },
    });
    expect(clampedOne.splitRatio).toBe(1);
    expect(clampedOne.splitX).toBe(1000);
    expect(leftSpy).toHaveBeenCalledTimes(1);
    expect(rightSpy).not.toHaveBeenCalled();
  });
});

describe('renderer: renderProjectFrame unified pipeline (all 4 shot types, transitions, DI theme)', () => {
  const manifest: ProjectManifest = {
    version: 1,
    id: 'compositor-test',
    title: 'Compositor Test',
    theme: 'gta-vice',
    width: 1280,
    height: 720,
    fps: 30,
    defaultVfx: {
      casSharpen: 0.4,
      vignette: 0.2,
    },
    shots: [
      {
        id: 'shot_title',
        type: 'title_card',
        durationSec: 1.0,
        title: 'VICE SUNSET',
        transitionOut: { type: 'fade-black', durationSec: 0.2 },
      },
      {
        id: 'shot_still',
        type: 'parallax_still',
        src: 'assets/still.jpg',
        durationSec: 1.0,
        transitionIn: { type: 'crossfade', durationSec: 0.25 },
        camera: { zoomStart: 1.0, zoomEnd: 1.15, easing: 'easeInOut' },
      },
      {
        id: 'shot_sheet',
        type: 'contact_sheet',
        src: 'assets/chase-3x3.jpg',
        grid: { cols: 3, rows: 3 },
        sourceFps: 4, // (9 - 1) / 4 = 2.0s
        transitionIn: { type: 'whip-pan', durationSec: 0.2 },
        transitionOut: { type: 'flash-white', durationSec: 0.2 },
        camera: {
          zoomStart: 1.0,
          zoomEnd: 1.1,
          speedRamp: [
            { t: 0, speed: 0.5 },
            { t: 1, speed: 1.5 },
          ],
        },
        hud: {
          enabled: true,
          style: 'gta-gameplay',
          wantedStars: 3,
        },
      },
      {
        id: 'shot_seq',
        type: 'frame_sequence',
        framesDir: 'frames/seq',
        frameCount: 5,
        sourceFps: 4, // (5 - 1) / 4 = 1.0s
        transitionIn: { type: 'glitch-cut', durationSec: 0.2 },
        transitionOut: { type: 'iris', durationSec: 0.2 },
      },
    ],
    subtitles: [
      {
        id: 'sub_chase',
        startSec: 2.2,
        endSec: 3.5,
        speaker: 'Lucia',
        text: 'Watch the bridge!',
        shotId: 'shot_sheet',
      },
    ],
  };

  const neuralFrames = Array.from({ length: 33 }, (_, i) => makeMockImage(`neural_${i}`));
  const rawKeyframes = Array.from({ length: 9 }, (_, i) => makeMockImage(`raw_${i}`));
  const seqFrames = Array.from({ length: 5 }, (_, i) => makeMockImage(`seq_${i}`));
  const stillImage = makeMockImage('still_bg');

  const assets: ShotAssetMap = {
    shot_still: { stillImage },
    shot_sheet: {
      neuralFrames,
      rawKeyframes,
      variants: {
        'rife-v4.26_m3': neuralFrames,
        raw: rawKeyframes,
      },
    },
    shot_seq: {
      rawKeyframes: seqFrames,
    },
  };

  it('normalizes official transition types and aliases cleanly', () => {
    expect(normalizeTransitionType('dip-black')).toBe('fade-black');
    expect(normalizeTransitionType('fade-black')).toBe('fade-black');
    expect(normalizeTransitionType('flash')).toBe('flash-white');
    expect(normalizeTransitionType('flash-white')).toBe('flash-white');
    expect(normalizeTransitionType('cross-dissolve')).toBe('crossfade');
    expect(normalizeTransitionType('crossfade')).toBe('crossfade');
    expect(normalizeTransitionType('whip-pan')).toBe('whip-pan');
    expect(normalizeTransitionType('none')).toBe('cut');
    expect(normalizeTransitionType('cut')).toBe('cut');
  });

  it('renders title_card, parallax_still, contact_sheet (crisp single nearest frame), and frame_sequence', () => {
    const titleSpy = vi.fn();
    const hudSpy = vi.fn();
    const theme = makeMockTheme(titleSpy, hudSpy);
    const resolveTheme = (_id: ThemeId) => theme;

    const baseOpts: RenderProjectFrameOptions = {
      manifest,
      resolveTheme,
      assets,
    };

    // 1. Title card at t = 0.5
    const mockTitle = createMockCanvasContext();
    const infoTitle = renderProjectFrame(mockTitle.ctx, 1280, 720, 0.5, baseOpts);
    expect(mockTitle.saveDepth()).toBe(0);
    expect(infoTitle.shotId).toBe('shot_title');
    expect(infoTitle.shotType).toBe('title_card');
    expect(titleSpy).toHaveBeenCalledTimes(1);
    expect(hudSpy).not.toHaveBeenCalled();

    // 2. Parallax still during crossfade transitionIn (t = 1.1)
    const mockStill = createMockCanvasContext();
    const infoStill = renderProjectFrame(mockStill.ctx, 1280, 720, 1.1, baseOpts);
    expect(mockStill.saveDepth()).toBe(0);
    expect(infoStill.shotId).toBe('shot_still');
    expect(infoStill.shotType).toBe('parallax_still');
    expect(titleSpy).toHaveBeenCalledTimes(2); // previous shot outgoing title card blended under crossfade

    // 3. Contact sheet at t = 3.0 (midpoint of [2.0, 4.0]) with speedRamp + GPU neural frames + HUD + subtitle
    const mockSheet = createMockCanvasContext();
    const infoSheet = renderProjectFrame(mockSheet.ctx, 1280, 720, 3.0, baseOpts);
    expect(mockSheet.saveDepth()).toBe(0);
    expect(infoSheet.shotId).toBe('shot_sheet');
    expect(infoSheet.usedNeuralFrames).toBe(true);
    expect(infoSheet.totalFrames).toBe(33);
    // Linear speedRamp [0.5 -> 1.5] at progress 0.5 remaps to 0.375 -> frame round(0.375 * 32) = 12
    expect(infoSheet.remappedProgress).toBeCloseTo(0.375, 10);
    expect(infoSheet.frameIndex).toBe(12);
    expect(hudSpy).toHaveBeenCalledTimes(1);
    expect(infoSheet.activeSubtitles.map((c) => c.id)).toEqual(['sub_chase']);

    // Crisp nearest-frame invariant: drawImage called ONCE (never double-blending two frames!)
    const sheetDrawCalls = mockSheet.calls.filter((c) => c.method === 'drawImage');
    expect(sheetDrawCalls).toHaveLength(1);
    expect(sheetDrawCalls[0].args[0]).toBe(neuralFrames[12]);

    // Force raw keyframes fallback selects rawKeyframes (9 frames)
    const mockRaw = createMockCanvasContext();
    const infoRaw = renderProjectFrame(mockRaw.ctx, 1280, 720, 3.0, {
      ...baseOpts,
      forceRawKeyframes: true,
    });
    expect(infoRaw.usedNeuralFrames).toBe(false);
    expect(infoRaw.totalFrames).toBe(9);
    expect(infoRaw.frameIndex).toBe(3); // round(0.375 * 8) = 3

    // 4. Frame sequence at t = 4.9 (inside iris transitionOut)
    const mockSeq = createMockCanvasContext();
    const infoSeq = renderProjectFrame(mockSeq.ctx, 1280, 720, 4.9, baseOpts);
    expect(mockSeq.saveDepth()).toBe(0);
    expect(infoSeq.shotId).toBe('shot_seq');
    expect(infoSeq.shotType).toBe('frame_sequence');
    expect(infoSeq.activeSubtitles).toEqual([]); // zero subtitle bleed into next shot!
  });

  it('delegates renderQuadCompareFrame slots directly through renderProjectFrame with exact per-quadrant CAS regions', () => {
    const theme = makeMockTheme();
    const { ctx, calls, saveDepth } = createMockCanvasContext();

    const quad = renderQuadCompareFrame(ctx, 1280, 720, 2.5, {
      baseRenderOptions: {
        manifest,
        resolveTheme: () => theme,
        assets,
        disableSubtitles: true,
      },
      slots: [
        { spec: { label: 'Raw', inbetweens: 0, effectiveFps: 4 }, forceRawKeyframes: true, vfxOverride: { casSharpen: 0 } },
        { spec: { label: 'RIFE v4.26', model: 'rife-v4.26', inbetweens: 3, effectiveFps: 16 }, variantId: 'rife-v4.26_m3', vfxOverride: { casSharpen: 0 } },
        { spec: { label: 'CAS Off', inbetweens: 3, effectiveFps: 16 }, vfxOverride: { casSharpen: 0 } },
        { spec: { label: 'CAS 0.8', inbetweens: 3, effectiveFps: 16 }, vfxOverride: { casSharpen: 0.8 } },
      ],
    });

    expect(saveDepth()).toBe(0);
    expect(quad.renderedSlots).toBe(4);
    expect(quad.audioSourceCount).toBe(1);

    // Bottom-right quadrant (slot 3: rect {x: 641, y: 361, width: 639, height: 359})
    // MUST pass its exact backing-store coordinates to getImageData/putImageData (never 0, 0).
    const getCalls = calls.filter((c) => c.method === 'getImageData');
    const putCalls = calls.filter((c) => c.method === 'putImageData');
    expect(getCalls).toHaveLength(1);
    expect(putCalls).toHaveLength(1);
    expect(getCalls[0].args).toEqual([641, 361, 639, 359]);
    expect(putCalls[0].args).toEqual([639, 359, 641, 361]);
  });

  it('passes exact left/right backing-store CAS regions in renderAbWipeFrame without cross-seam overwrite', () => {
    const theme = makeMockTheme();
    const { ctx, calls, saveDepth } = createMockCanvasContext();

    const wipe = renderAbWipeFrame(ctx, 1000, 500, 2.5, {
      splitRatio: 0.4,
      baseRenderOptions: {
        manifest,
        resolveTheme: () => theme,
        assets,
        disableSubtitles: true,
      },
      left: {
        spec: { label: 'CAS Left', inbetweens: 3, effectiveFps: 16 },
        vfxOverride: { casSharpen: 0.6 },
      },
      right: {
        spec: { label: 'CAS Right', inbetweens: 3, effectiveFps: 16 },
        vfxOverride: { casSharpen: 0.9 },
      },
    });

    expect(saveDepth()).toBe(0);
    expect(wipe.splitX).toBe(400);

    const getCalls = calls.filter((c) => c.method === 'getImageData').map((c) => c.args);
    const putCalls = calls.filter((c) => c.method === 'putImageData').map((c) => c.args);
    expect(getCalls).toEqual([
      [0, 0, 400, 500],
      [400, 0, 600, 500],
    ]);
    expect(putCalls).toEqual([
      [400, 500, 0, 0],
      [600, 500, 400, 0],
    ]);
  });

  it('skips dark backdrop fill during in-place fallback crossfade to avoid mid-dissolve brightness dip', () => {
    const theme = makeMockTheme();
    const crossfadeManifest: ProjectManifest = {
      version: 1,
      id: 'fallback-crossfade',
      title: 'Fallback Crossfade',
      theme: 'gta-vice',
      width: 640,
      height: 360,
      fps: 30,
      shots: [
        { id: 'prev_shot', type: 'title_card', durationSec: 1.0, title: 'PREV' },
        {
          id: 'next_shot',
          type: 'parallax_still',
          src: 'assets/still.jpg',
          durationSec: 1.0,
          transitionIn: { type: 'crossfade', durationSec: 0.4 },
        },
      ],
    };

    // Mid-crossfade (t = 1.2 -> u = 0.5 -> alpha = 0.5), explicitly forcing fallback (no offscreen canvas)
    const fallbackMock = createMockCanvasContext();
    renderProjectFrame(fallbackMock.ctx, 640, 360, 1.2, {
      manifest: crossfadeManifest,
      resolveTheme: () => theme,
      assets: { next_shot: { stillImage } },
      createOffscreenCanvas: () => null,
      disableCas: true,
    });

    expect(fallbackMock.saveDepth()).toBe(0);
    // No dark theme backdrop fillRect should occur at fractional crossfade alpha (0 < alpha < 1)
    const fractionalBackdropFills = fallbackMock.calls.filter(
      (c) =>
        c.method === 'fillRect' &&
        c.args[4] === theme.palette!.background &&
        typeof c.args[5] === 'number' &&
        (c.args[5] as number) > 0 &&
        (c.args[5] as number) < 1,
    );
    expect(fractionalBackdropFills).toHaveLength(0);
    // Incoming still image IS still drawn
    expect(fallbackMock.calls.some((c) => c.method === 'drawImage' && c.args[0] === stillImage)).toBe(true);
  });

  it('keeps transitionOut fade-black at full opacity on exact final timestamp and supports offscreen crossfade', () => {
    const theme = makeMockTheme();
    const fadeOutManifest: ProjectManifest = {
      version: 1,
      id: 'fade-end-test',
      title: 'Fade End',
      theme: 'gta-vice',
      width: 640,
      height: 360,
      fps: 30,
      shots: [
        {
          id: 's1',
          type: 'title_card',
          durationSec: 1.0,
          title: 'ONE',
        },
        {
          id: 's2',
          type: 'parallax_still',
          src: 'missing.jpg',
          durationSec: 1.0,
          transitionIn: { type: 'crossfade', durationSec: 0.4 },
          transitionOut: { type: 'fade-black', durationSec: 0.5 },
        },
      ],
    };

    // Exact end of final shot (t = 2.0): fade-black transitionOut stays at alpha 1.0000
    const mockEnd = createMockCanvasContext();
    renderProjectFrame(mockEnd.ctx, 640, 360, 2.0, {
      manifest: fadeOutManifest,
      resolveTheme: () => theme,
      assets: {},
    });
    expect(mockEnd.saveDepth()).toBe(0);
    const fullBlackOverlay = mockEnd.calls.find(
      (c) =>
        c.method === 'fillRect' &&
        c.args[0] === 0 &&
        c.args[1] === 0 &&
        c.args[2] === 640 &&
        c.args[3] === 360 &&
        c.args[4] === 'rgba(0, 0, 0, 1.0000)',
    );
    expect(fullBlackOverlay).toBeDefined();

    // Crossfade using injected createOffscreenCanvas draws offscreen buffer onto main ctx
    const offMock = createMockCanvasContext();
    const mainMock = createMockCanvasContext();
    renderProjectFrame(mainMock.ctx, 640, 360, 1.2, {
      manifest: fadeOutManifest,
      resolveTheme: () => theme,
      assets: { s2: { stillImage } },
      createOffscreenCanvas: (w, h) => ({
        width: w,
        height: h,
        getContext: () => offMock.ctx,
      }),
    });
    expect(mainMock.saveDepth()).toBe(0);
    expect(offMock.saveDepth()).toBe(0);
    expect(mainMock.calls.some((c) => c.method === 'drawImage')).toBe(true);
    expect(offMock.calls.some((c) => c.method === 'drawImage')).toBe(true);
  });
});
