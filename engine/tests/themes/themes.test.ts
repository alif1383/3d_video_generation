import { afterEach, describe, expect, it } from 'vitest';
import { validateProjectManifest } from '../../src/core/schema.js';
import type {
  Canvas2DContext,
  HudConfig,
  HudRenderContext,
  ProjectManifest,
  ThemePlugin,
  TitleCardRenderContext,
  TitleCardShot,
} from '../../src/core/types.js';
import {
  ANIME_ACTION_PALETTE,
  ANIME_SPEEDLINES_DEFAULT_INTENSITY,
  BUILTIN_THEMES,
  CINEMA_CLEAN_PALETTE,
  CYBERPUNK_HUD_PALETTE,
  DEFAULT_THEME_ID,
  GTA_PHOTOREAL_PALETTE,
  GTA_VICE_PALETTE,
  animeActionTheme,
  cinemaCleanTheme,
  cyberpunkHudTheme,
  formatTimecode,
  getTheme,
  gtaPhotorealTheme,
  gtaViceTheme,
  hasTheme,
  listThemes,
  registerTheme,
  resetThemesToBuiltin,
  resolveTheme,
  unregisterTheme,
  type GtaHudConfig,
  type NavDirection,
} from '../../src/themes/index.js';

interface RecordedCall {
  method: string;
  args: unknown[];
  fillStyle?: unknown;
  strokeStyle?: unknown;
  shadowColor?: string;
}

interface MockCanvasHarness {
  ctx: Canvas2DContext;
  calls: RecordedCall[];
  texts: string[];
  saveCount: () => number;
  restoreCount: () => number;
  countMethod: (method: string) => number;
}

function assertAllFiniteNumbers(method: string, values: number[]): void {
  for (const val of values) {
    if (typeof val !== 'number' || !Number.isFinite(val)) {
      throw new Error(`Non-finite numeric argument (${String(val)}) passed to ctx.${method}`);
    }
  }
}

function createMockCanvasContext(options?: {
  omitSetLineDash?: boolean;
  zeroMeasureWidth?: boolean;
}): MockCanvasHarness {
  const calls: RecordedCall[] = [];
  const texts: string[] = [];
  let saves = 0;
  let restores = 0;

  const state: Record<string, unknown> = {
    fillStyle: '#000000',
    strokeStyle: '#000000',
    lineWidth: 1,
    lineCap: 'butt',
    lineJoin: 'miter',
    globalAlpha: 1,
    globalCompositeOperation: 'source-over',
    font: '12px sans-serif',
    textAlign: 'start',
    textBaseline: 'alphabetic',
    shadowColor: 'rgba(0,0,0,0)',
    shadowBlur: 0,
    shadowOffsetX: 0,
    shadowOffsetY: 0,
  };

  const record = (method: string, args: unknown[] = []): void => {
    calls.push({
      method,
      args,
      fillStyle: state.fillStyle,
      strokeStyle: state.strokeStyle,
      shadowColor: String(state.shadowColor ?? ''),
    });
  };

  const makeGradient = (kind: string, coords: number[]) => {
    assertAllFiniteNumbers(kind, coords);
    const stops: Array<{ offset: number; color: string }> = [];
    return {
      kind,
      coords,
      stops,
      addColorStop(offset: number, color: string) {
        if (!Number.isFinite(offset) || offset < 0 || offset > 1) {
          throw new RangeError(`Gradient stop offset out of range [0, 1]: ${String(offset)}`);
        }
        stops.push({ offset, color });
      },
    };
  };

  const mock: Record<string, unknown> = {
    get fillStyle() {
      return state.fillStyle;
    },
    set fillStyle(v: unknown) {
      state.fillStyle = v;
    },
    get strokeStyle() {
      return state.strokeStyle;
    },
    set strokeStyle(v: unknown) {
      state.strokeStyle = v;
    },
    get lineWidth() {
      return state.lineWidth;
    },
    set lineWidth(v: unknown) {
      state.lineWidth = v;
    },
    get lineCap() {
      return state.lineCap;
    },
    set lineCap(v: unknown) {
      state.lineCap = v;
    },
    get lineJoin() {
      return state.lineJoin;
    },
    set lineJoin(v: unknown) {
      state.lineJoin = v;
    },
    get globalAlpha() {
      return state.globalAlpha;
    },
    set globalAlpha(v: unknown) {
      state.globalAlpha = v;
    },
    get globalCompositeOperation() {
      return state.globalCompositeOperation;
    },
    set globalCompositeOperation(v: unknown) {
      state.globalCompositeOperation = v;
    },
    get font() {
      return state.font;
    },
    set font(v: unknown) {
      state.font = v;
    },
    get textAlign() {
      return state.textAlign;
    },
    set textAlign(v: unknown) {
      state.textAlign = v;
    },
    get textBaseline() {
      return state.textBaseline;
    },
    set textBaseline(v: unknown) {
      state.textBaseline = v;
    },
    get shadowColor() {
      return state.shadowColor;
    },
    set shadowColor(v: unknown) {
      state.shadowColor = v;
    },
    get shadowBlur() {
      return state.shadowBlur;
    },
    set shadowBlur(v: unknown) {
      state.shadowBlur = v;
    },
    get shadowOffsetX() {
      return state.shadowOffsetX;
    },
    set shadowOffsetX(v: unknown) {
      state.shadowOffsetX = v;
    },
    get shadowOffsetY() {
      return state.shadowOffsetY;
    },
    set shadowOffsetY(v: unknown) {
      state.shadowOffsetY = v;
    },

    save() {
      saves += 1;
      record('save');
    },
    restore() {
      restores += 1;
      record('restore');
    },
    beginPath() {
      record('beginPath');
    },
    closePath() {
      record('closePath');
    },
    moveTo(x: number, y: number) {
      assertAllFiniteNumbers('moveTo', [x, y]);
      record('moveTo', [x, y]);
    },
    lineTo(x: number, y: number) {
      assertAllFiniteNumbers('lineTo', [x, y]);
      record('lineTo', [x, y]);
    },
    quadraticCurveTo(cpx: number, cpy: number, x: number, y: number) {
      assertAllFiniteNumbers('quadraticCurveTo', [cpx, cpy, x, y]);
      record('quadraticCurveTo', [cpx, cpy, x, y]);
    },
    bezierCurveTo(cp1x: number, cp1y: number, cp2x: number, cp2y: number, x: number, y: number) {
      assertAllFiniteNumbers('bezierCurveTo', [cp1x, cp1y, cp2x, cp2y, x, y]);
      record('bezierCurveTo', [cp1x, cp1y, cp2x, cp2y, x, y]);
    },
    arc(x: number, y: number, r: number, startAngle: number, endAngle: number, ccw?: boolean) {
      assertAllFiniteNumbers('arc', [x, y, r, startAngle, endAngle]);
      if (r < 0) {
        throw new RangeError(`Negative arc radius: ${r}`);
      }
      record('arc', [x, y, r, startAngle, endAngle, Boolean(ccw)]);
    },
    rect(x: number, y: number, w: number, h: number) {
      assertAllFiniteNumbers('rect', [x, y, w, h]);
      record('rect', [x, y, w, h]);
    },
    clip() {
      record('clip');
    },
    fill() {
      record('fill');
    },
    stroke() {
      record('stroke');
    },
    fillRect(x: number, y: number, w: number, h: number) {
      assertAllFiniteNumbers('fillRect', [x, y, w, h]);
      record('fillRect', [x, y, w, h]);
    },
    strokeRect(x: number, y: number, w: number, h: number) {
      assertAllFiniteNumbers('strokeRect', [x, y, w, h]);
      record('strokeRect', [x, y, w, h]);
    },
    clearRect(x: number, y: number, w: number, h: number) {
      assertAllFiniteNumbers('clearRect', [x, y, w, h]);
      record('clearRect', [x, y, w, h]);
    },
    fillText(text: string, x: number, y: number) {
      assertAllFiniteNumbers('fillText', [x, y]);
      texts.push(text);
      record('fillText', [text, x, y]);
    },
    strokeText(text: string, x: number, y: number) {
      assertAllFiniteNumbers('strokeText', [x, y]);
      record('strokeText', [text, x, y]);
    },
    measureText(text: string) {
      record('measureText', [text]);
      return { width: options?.zeroMeasureWidth ? 0 : text.length * 9 };
    },
    translate(x: number, y: number) {
      assertAllFiniteNumbers('translate', [x, y]);
      record('translate', [x, y]);
    },
    rotate(angle: number) {
      assertAllFiniteNumbers('rotate', [angle]);
      record('rotate', [angle]);
    },
    scale(x: number, y: number) {
      assertAllFiniteNumbers('scale', [x, y]);
      record('scale', [x, y]);
    },
    drawImage(image: unknown, ...nums: number[]) {
      assertAllFiniteNumbers('drawImage', nums);
      record('drawImage', [image, ...nums]);
    },
    createLinearGradient(x0: number, y0: number, x1: number, y1: number) {
      record('createLinearGradient', [x0, y0, x1, y1]);
      return makeGradient('linear', [x0, y0, x1, y1]);
    },
    createRadialGradient(
      x0: number,
      y0: number,
      r0: number,
      x1: number,
      y1: number,
      r1: number,
    ) {
      if (r0 < 0 || r1 < 0) {
        throw new RangeError(`Negative radial gradient radius: r0=${r0}, r1=${r1}`);
      }
      record('createRadialGradient', [x0, y0, r0, x1, y1, r1]);
      return makeGradient('radial', [x0, y0, r0, x1, y1, r1]);
    },
  };

  if (!options?.omitSetLineDash) {
    mock.setLineDash = (segments: number[]) => {
      assertAllFiniteNumbers('setLineDash', segments);
      record('setLineDash', [segments]);
    };
  }

  return {
    ctx: mock as unknown as Canvas2DContext,
    calls,
    texts,
    saveCount: () => saves,
    restoreCount: () => restores,
    countMethod: (method: string) => calls.filter((c) => c.method === method).length,
  };
}

function makeSampleTitleShot(overrides: Partial<TitleCardShot> = {}): TitleCardShot {
  return {
    id: 'intro_card',
    type: 'title_card',
    durationSec: 2.5,
    title: 'VICE SUNSET CHASE',
    subtitle: 'RX 9070 XT Neural Frame-Gen',
    eyebrow: 'LEONIDA // VICE CITY',
    badge: 'RIFE v4.26 · 60 FPS',
    ...overrides,
  };
}

function makeHudContext(
  ctx: Canvas2DContext,
  hud: HudConfig | GtaHudConfig,
  overrides: Partial<Omit<HudRenderContext, 'ctx' | 'hud'>> = {},
): HudRenderContext {
  return {
    ctx,
    width: 1280,
    height: 720,
    hud,
    globalTimeSec: 1.25,
    localTimeSec: 0.75,
    shotProgress: 0.5,
    shotDurationSec: 1.5,
    shotId: 'bridge_chase_sheet',
    ...overrides,
  };
}

afterEach(() => {
  resetThemesToBuiltin();
});

describe('Theme registry', () => {
  it('auto-registers all 5 built-in themes and returns defensive snapshots from listThemes', () => {
    const listed = listThemes();
    expect(listed.map((t) => t.id)).toEqual([
      'gta-vice',
      'gta-photoreal',
      'cinema-clean',
      'anime-action',
      'cyberpunk-hud',
    ]);
    expect(BUILTIN_THEMES).toHaveLength(5);
    expect(DEFAULT_THEME_ID).toBe('gta-vice');

    // Mutating returned array must not mutate internal registry
    listed.pop();
    expect(listThemes()).toHaveLength(5);
  });

  it('supports getTheme and hasTheme lookups including whitespace trimming', () => {
    expect(getTheme('gta-vice')).toBe(gtaViceTheme);
    expect(getTheme('gta-photoreal')).toBe(gtaPhotorealTheme);
    expect(getTheme('  gta-photoreal  ')).toBe(gtaPhotorealTheme);
    expect(getTheme('  cinema-clean  ')).toBe(cinemaCleanTheme);
    expect(getTheme('anime-action')).toBe(animeActionTheme);
    expect(getTheme('cyberpunk-hud')).toBe(cyberpunkHudTheme);

    expect(hasTheme('gta-vice')).toBe(true);
    expect(hasTheme('gta-photoreal')).toBe(true);
    expect(hasTheme('nonexistent')).toBe(false);
    expect(getTheme('nonexistent')).toBeUndefined();
    expect(getTheme('   ')).toBeUndefined();
  });

  it('resolves known themes, falls back gracefully to gta-vice by default, and throws in strict mode', () => {
    expect(resolveTheme()).toBe(gtaViceTheme);
    expect(resolveTheme(undefined, { strict: true })).toBe(gtaViceTheme);
    expect(resolveTheme('gta-photoreal')).toBe(gtaPhotorealTheme);
    expect(resolveTheme('gta-photoreal', { strict: true })).toBe(gtaPhotorealTheme);
    expect(resolveTheme('cinema-clean')).toBe(cinemaCleanTheme);
    expect(resolveTheme('anime-action', { strict: true })).toBe(animeActionTheme);
    expect(resolveTheme('cyberpunk-hud', true)).toBe(cyberpunkHudTheme);

    // Graceful fallback when non-strict
    expect(resolveTheme('unknown-theme')).toBe(gtaViceTheme);
    expect(resolveTheme('   ')).toBe(gtaViceTheme);

    // Strict mode rejects unknown or blank ids
    expect(() => resolveTheme('unknown-theme', { strict: true })).toThrow(/Unknown theme "unknown-theme"/);
    expect(() => resolveTheme('unknown-theme', true)).toThrow(/gta-vice/);
    expect(() => resolveTheme('   ', { strict: true })).toThrow(/cannot be empty/i);
  });

  it('registers, replaces, and unregisters custom themes safely', () => {
    const customTheme: ThemePlugin = {
      id: 'noir-detective',
      name: 'Noir Detective',
      description: 'High-contrast monochrome film noir.',
      palette: {
        primary: '#ffffff',
        secondary: '#999999',
        accent: '#cc0000',
        background: '#050505',
        text: '#f2f2f2',
        subtitleText: '#dddddd',
      },
      defaultVfx: {
        grain: 0.28,
        vignette: 0.5,
        letterboxRatio: 0.1,
      },
      colorFilterCss: 'grayscale(1) contrast(1.3)',
      renderTitleCard: () => {},
      renderHud: () => {},
    };

    registerTheme(customTheme);
    expect(hasTheme('noir-detective')).toBe(true);
    expect(getTheme('noir-detective')).toBe(customTheme);
    expect(resolveTheme('noir-detective', { strict: true })).toBe(customTheme);
    expect(listThemes()).toHaveLength(6);

    // Unregister removes custom plugin cleanly
    expect(unregisterTheme('noir-detective')).toBe(true);
    expect(unregisterTheme('noir-detective')).toBe(false);
    expect(getTheme('noir-detective')).toBeUndefined();
  });

  it('rejects malformed ThemePlugin definitions during registerTheme', () => {
    expect(() =>
      registerTheme({
        ...gtaViceTheme,
        id: '   ',
      }),
    ).toThrow(/non-empty string/);

    expect(() =>
      registerTheme({
        ...gtaViceTheme,
        id: 'broken',
        renderHud: undefined as unknown as ThemePlugin['renderHud'],
      }),
    ).toThrow(/renderTitleCard and renderHud/);
  });
});

describe('Theme palettes, color filters, and default VFX contracts', () => {
  it('provides schema-valid defaultVfx, complete palettes, and colorFilterCss for all 5 themes', () => {
    for (const theme of listThemes()) {
      expect(theme.name.length).toBeGreaterThan(0);
      expect(theme.description.length).toBeGreaterThan(0);
      expect(theme.colorFilterCss.length).toBeGreaterThan(0);
      expect(theme.palette).toBeDefined();
      expect(theme.palette?.primary).toMatch(/^#/);
      expect(theme.palette?.secondary).toMatch(/^#/);
      expect(theme.palette?.accent).toMatch(/^#/);
      expect(theme.palette?.background).toMatch(/^#/);
      expect(theme.palette?.text).toMatch(/^#/);
      expect(theme.palette?.subtitleText).toMatch(/^#/);

      // Verify each theme's defaultVfx passes the frozen ProjectManifest validator
      const probeManifest: ProjectManifest = {
        version: 1,
        id: `probe-${theme.id}`,
        title: theme.name,
        theme: theme.id,
        width: 1280,
        height: 720,
        fps: 30,
        defaultVfx: { ...theme.defaultVfx },
        shots: [makeSampleTitleShot()],
      };
      const validation = validateProjectManifest(probeManifest);
      expect(validation.valid).toBe(true);
      expect(validation.errors).toEqual([]);
    }
  });

  it('exposes theme-specific visual and VFX defaults', () => {
    // GTA Vice: sunset palette + bloom + subtle grain + siren leak support
    expect(gtaViceTheme.palette).toEqual(GTA_VICE_PALETTE);
    expect(gtaViceTheme.defaultVfx.bloom).toBeGreaterThan(0.2);
    expect(gtaViceTheme.defaultVfx.grain).toBeGreaterThan(0);
    expect(gtaViceTheme.defaultVfx.sirenLightLeak).toBeGreaterThan(0);
    expect(gtaViceTheme.defaultVfx.sirenFreqHz).toBeGreaterThan(0);

    // GTA Photoreal: raw RAGE 9 daylight pass-through (zero color filter, zero bloom, subtle CAS)
    expect(gtaPhotorealTheme.id).toBe('gta-photoreal');
    expect(gtaPhotorealTheme.name).toBe('GTA VI — Raw RAGE 9 Photoreal');
    expect(gtaPhotorealTheme.palette).toEqual(GTA_PHOTOREAL_PALETTE);
    expect(gtaPhotorealTheme.colorFilterCss).toBe('none');
    expect(gtaPhotorealTheme.defaultVfx.colorFilterCss).toBe('none');
    expect(gtaPhotorealTheme.defaultVfx.bloom).toBe(0);
    expect(gtaPhotorealTheme.defaultVfx.grain).toBeCloseTo(0.02, 5);
    expect(gtaPhotorealTheme.defaultVfx.vignette).toBeCloseTo(0.06, 5);
    expect(gtaPhotorealTheme.defaultVfx.chromaticAberrationPx).toBe(0);
    expect(gtaPhotorealTheme.defaultVfx.sirenLightLeak).toBe(0);
    expect(gtaPhotorealTheme.defaultVfx.letterboxRatio).toBe(0);
    expect(gtaPhotorealTheme.defaultVfx.casSharpen).toBeCloseTo(0.25, 5);

    // Cinema Clean: 2.39:1 anamorphic letterbox + subtle vignette/grain
    expect(cinemaCleanTheme.palette).toEqual(CINEMA_CLEAN_PALETTE);
    expect(cinemaCleanTheme.defaultVfx.letterboxRatio).toBeCloseTo(0.125, 3);
    expect(cinemaCleanTheme.defaultVfx.vignette).toBeGreaterThan(0.2);
    expect(cinemaCleanTheme.defaultVfx.grain).toBeGreaterThan(0);
    expect(cinemaCleanTheme.defaultVfx.sirenLightLeak).toBe(0);

    // Anime Action: punchy cel contrast + high CAS sharpen + speed-lines intensity
    expect(animeActionTheme.palette).toEqual(ANIME_ACTION_PALETTE);
    expect(animeActionTheme.colorFilterCss).toContain('contrast(');
    expect(animeActionTheme.colorFilterCss).toContain('saturate(');
    expect(animeActionTheme.defaultVfx.casSharpen).toBeGreaterThanOrEqual(0.5);
    expect(ANIME_SPEEDLINES_DEFAULT_INTENSITY).toBeGreaterThan(0.5);

    // Cyberpunk HUD: neon cyan/magenta palette + chromatic aberration default
    expect(cyberpunkHudTheme.palette).toEqual(CYBERPUNK_HUD_PALETTE);
    expect(cyberpunkHudTheme.defaultVfx.chromaticAberrationPx).toBeGreaterThanOrEqual(1.5);
    expect(cyberpunkHudTheme.defaultVfx.bloom).toBeGreaterThan(0.2);
  });
});

describe('renderTitleCard across all 5 built-in themes', () => {
  it('renders cleanly without backgroundImage across all 5 themes with balanced save/restore and expected typography', () => {
    const shot = makeSampleTitleShot();

    for (const theme of listThemes()) {
      const harness = createMockCanvasContext();
      const context: TitleCardRenderContext = {
        ctx: harness.ctx,
        width: 1280,
        height: 720,
        shot,
        localTimeSec: 1.0,
        progress: 0.5,
        backgroundImage: null,
      };

      expect(() => theme.renderTitleCard(context)).not.toThrow();
      expect(harness.saveCount()).toBeGreaterThan(0);
      expect(harness.saveCount()).toBe(harness.restoreCount());
      expect(harness.countMethod('fillRect')).toBeGreaterThan(0);
      expect(harness.countMethod('drawImage')).toBe(0);
      expect(harness.texts.some((t) => t.includes('VICE SUNSET CHASE'))).toBe(true);
      expect(harness.texts.some((t) => t.toUpperCase().includes('NEURAL FRAME-GEN'))).toBe(true);
      expect(harness.texts.some((t) => t.includes('RIFE V4.26'))).toBe(true);
    }
  });

  it('blends backgroundImage cleanly for landscape, portrait, and dimensionless image sources across all 5 themes', () => {
    const shot = makeSampleTitleShot({
      title: 'VICE\nSUNSET',
      backgroundColor: '#100820',
      accentColor: '#ff3399',
      secondaryAccentColor: '#ffaa33',
    });

    const imageVariants = [
      { naturalWidth: 1920, naturalHeight: 1080 } as unknown as CanvasImageSource, // wider than 16:9 or matching
      { naturalWidth: 2560, naturalHeight: 1080 } as unknown as CanvasImageSource, // ultra-wide cover crop
      { naturalWidth: 720, naturalHeight: 1280 } as unknown as CanvasImageSource, // portrait cover crop
      {} as unknown as CanvasImageSource, // mock without dimensions
    ];

    for (const theme of listThemes()) {
      for (const backgroundImage of imageVariants) {
        const harness = createMockCanvasContext();
        expect(() =>
          theme.renderTitleCard({
            ctx: harness.ctx,
            width: 1280,
            height: 720,
            shot,
            localTimeSec: 0.8,
            progress: 0.35,
            backgroundImage,
          }),
        ).not.toThrow();

        expect(harness.countMethod('drawImage')).toBe(1);
        expect(harness.saveCount()).toBe(harness.restoreCount());
        expect(harness.texts.some((t) => t.includes('VICE'))).toBe(true);
        expect(harness.texts.some((t) => t.includes('SUNSET'))).toBe(true);
      }
    }
  });

  it('draws theme-distinct title card geometry (GTA palms/sun, Cinema bars, Anime diagonal slashes, Cyberpunk RGB glitch)', () => {
    const shot = makeSampleTitleShot();

    // GTA Vice: palms (quadraticCurveTo), sun disc (arc + clip), linear & radial gradients
    const gta = createMockCanvasContext();
    gtaViceTheme.renderTitleCard({
      ctx: gta.ctx,
      width: 1920,
      height: 1080,
      shot,
      localTimeSec: 0.5,
      progress: 0.4,
    });
    expect(gta.countMethod('quadraticCurveTo')).toBeGreaterThan(20);
    expect(gta.countMethod('arc')).toBeGreaterThanOrEqual(1);
    expect(gta.countMethod('clip')).toBeGreaterThanOrEqual(1);
    expect(gta.countMethod('createLinearGradient')).toBeGreaterThanOrEqual(3);
    expect(gta.countMethod('createRadialGradient')).toBeGreaterThanOrEqual(2);

    // GTA Photoreal: minimalist dark-glass centerpiece card with zero synthwave sun or neon pink wash
    const photoreal = createMockCanvasContext();
    gtaPhotorealTheme.renderTitleCard({
      ctx: photoreal.ctx,
      width: 1920,
      height: 1080,
      shot,
      localTimeSec: 0.5,
      progress: 0.5,
    });
    expect(photoreal.saveCount()).toBe(photoreal.restoreCount());
    expect(photoreal.countMethod('quadraticCurveTo')).toBeGreaterThanOrEqual(8); // glass card + badge pill
    expect(photoreal.countMethod('strokeRect')).toBeGreaterThanOrEqual(1); // architectural hairline frame
    expect(photoreal.countMethod('arc')).toBe(0); // no synthwave sun disc
    expect(
      photoreal.calls.some(
        (c) =>
          c.fillStyle === '#ff4fa3' ||
          c.strokeStyle === '#ff4fa3' ||
          c.shadowColor === '#ff4fa3',
      ),
    ).toBe(false);

    // Cinema Clean: 2.39:1 top & bottom black letterbox bars
    const cinema = createMockCanvasContext();
    cinemaCleanTheme.renderTitleCard({
      ctx: cinema.ctx,
      width: 1280,
      height: 720,
      shot,
      localTimeSec: 0.5,
      progress: 0.5,
    });
    const blackBars = cinema.calls.filter(
      (c) => c.method === 'fillRect' && c.fillStyle === '#000000',
    );
    expect(blackBars.length).toBeGreaterThanOrEqual(2);

    // Anime Action: diagonal slash polygons + speed-lines + rotated chapter text
    const anime = createMockCanvasContext();
    animeActionTheme.renderTitleCard({
      ctx: anime.ctx,
      width: 1280,
      height: 720,
      shot,
      localTimeSec: 0.6,
      progress: 0.5,
    });
    expect(anime.countMethod('rotate')).toBeGreaterThanOrEqual(1);
    expect(anime.countMethod('lineTo')).toBeGreaterThan(80);
    expect(anime.countMethod('strokeText')).toBeGreaterThanOrEqual(1);

    // Cyberpunk HUD: RGB-split glitch text passes (title drawn 3x: cyan, magenta, ice-white) + grid/scanlines
    const cyber = createMockCanvasContext();
    cyberpunkHudTheme.renderTitleCard({
      ctx: cyber.ctx,
      width: 1280,
      height: 720,
      shot,
      localTimeSec: 0.7,
      progress: 0.5,
    });
    const titleFillCount = cyber.texts.filter((t) => t === 'VICE SUNSET CHASE').length;
    expect(titleFillCount).toBe(3);
    expect(cyber.countMethod('fillRect')).toBeGreaterThan(100);
  });

  it('guards degenerate dimensions and non-finite progress/time cleanly', () => {
    const shot = makeSampleTitleShot({ subtitle: undefined, eyebrow: undefined, badge: undefined });
    for (const theme of listThemes()) {
      const zero = createMockCanvasContext();
      expect(() =>
        theme.renderTitleCard({
          ctx: zero.ctx,
          width: 0,
          height: 720,
          shot,
          localTimeSec: Number.NaN,
          progress: Number.NaN,
        }),
      ).not.toThrow();
      expect(zero.calls).toHaveLength(0);

      const nanTime = createMockCanvasContext();
      expect(() =>
        theme.renderTitleCard({
          ctx: nanTime.ctx,
          width: 1280,
          height: 720,
          shot,
          localTimeSec: Number.NaN,
          progress: Number.POSITIVE_INFINITY,
        }),
      ).not.toThrow();
      expect(nanTime.saveCount()).toBe(nanTime.restoreCount());
    }
  });
});

describe('renderHud across all 5 themes and HUD states', () => {
  it('renders zero draw calls when HUD is disabled, style is "none", or canvas is degenerate', () => {
    for (const theme of listThemes()) {
      for (const hud of [
        { enabled: false } as HudConfig,
        { enabled: true, style: 'none' } as HudConfig,
      ]) {
        const harness = createMockCanvasContext();
        theme.renderHud(makeHudContext(harness.ctx, hud));
        expect(harness.calls).toHaveLength(0);
      }

      const zeroSize = createMockCanvasContext();
      theme.renderHud(
        makeHudContext(zeroSize.ctx, { enabled: true }, { width: 1280, height: 0 }),
      );
      expect(zeroSize.calls).toHaveLength(0);
    }
  });

  describe('GTA 6 / Vice City 3rd-person HUD (gta-vice)', () => {
    it('renders scrolling minimap, player arrow, and health/armor bars and animates over time', () => {
      const hud: GtaHudConfig = {
        enabled: true,
        style: 'gta-gameplay',
        health: 0.85,
        armor: 0.6,
      };

      const frameA = createMockCanvasContext();
      const frameB = createMockCanvasContext();
      gtaViceTheme.renderHud(makeHudContext(frameA.ctx, hud, { globalTimeSec: 0.0 }));
      gtaViceTheme.renderHud(makeHudContext(frameB.ctx, hud, { globalTimeSec: 1.35 }));

      expect(frameA.saveCount()).toBe(frameA.restoreCount());
      expect(frameB.saveCount()).toBe(frameB.restoreCount());
      expect(frameA.countMethod('clip')).toBeGreaterThanOrEqual(1);
      expect(frameA.texts).toContain('N');

      // Verify scrolling street grid coordinates change between timestamps
      const rectsA = frameA.calls.filter((c) => c.method === 'fillRect').map((c) => c.args);
      const rectsB = frameB.calls.filter((c) => c.method === 'fillRect').map((c) => c.args);
      expect(rectsA).not.toEqual(rectsB);
    });

    it('renders 0 through 5 (and 6) wanted stars with red/blue flashing alternation and non-flashing mode', () => {
      // 0 stars: no wanted star pursuit banner
      const zeroStars = createMockCanvasContext();
      gtaViceTheme.renderHud(
        makeHudContext(zeroStars.ctx, { enabled: true, style: 'gta-gameplay', wantedStars: 0 }),
      );
      expect(zeroStars.texts).not.toContain('VCPD PURSUIT');

      // 1..5 stars (and 6-star max)
      for (const stars of [1, 2, 3, 4, 5, 6]) {
        const redPhase = createMockCanvasContext();
        const bluePhase = createMockCanvasContext();

        // sin(t * PI * 5.2): at t=0.05 -> sin(0.26*PI) > 0 (red); at t=0.25 -> sin(1.3*PI) < 0 (blue)
        const hud: GtaHudConfig = {
          enabled: true,
          style: 'gta-gameplay',
          wantedStars: stars,
          wantedFlashing: true,
        };
        gtaViceTheme.renderHud(makeHudContext(redPhase.ctx, hud, { globalTimeSec: 0.05 }));
        gtaViceTheme.renderHud(makeHudContext(bluePhase.ctx, hud, { globalTimeSec: 0.25 }));

        expect(redPhase.saveCount()).toBe(redPhase.restoreCount());
        expect(bluePhase.saveCount()).toBe(bluePhase.restoreCount());
        expect(redPhase.texts).toContain('VCPD PURSUIT');
        expect(bluePhase.texts).toContain('VCPD PURSUIT');

        // Confirm red/blue alternation occurs in stroke/shadow styling
        expect(redPhase.calls.some((c) => c.strokeStyle === '#ff2a55')).toBe(true);
        expect(bluePhase.calls.some((c) => c.strokeStyle === '#00b4ff')).toBe(true);
        // Police blips drawn via arc calls inside minimap
        expect(redPhase.countMethod('arc')).toBeGreaterThanOrEqual(stars > 4 ? 8 : stars * 2);
      }

      // Non-flashing wanted stars suppress VCPD PURSUIT strobe
      const steady = createMockCanvasContext();
      gtaViceTheme.renderHud(
        makeHudContext(steady.ctx, {
          enabled: true,
          style: 'gta-gameplay',
          wantedStars: 3,
          wantedFlashing: false,
        } as GtaHudConfig),
      );
      expect(steady.texts).not.toContain('VCPD PURSUIT');
      expect(steady.calls.some((c) => c.fillStyle === '#ffffff')).toBe(true);
    });

    it('renders directional navigation banner across all 4 nav directions', () => {
      const directions: NavDirection[] = ['left', 'right', 'straight', 'uturn'];
      for (const navDirection of directions) {
        const harness = createMockCanvasContext();
        const hud: GtaHudConfig = {
          enabled: true,
          style: 'gta-gameplay',
          navDirection,
          navDistance: '250m',
          navInstruction: 'Ocean Drive',
        };

        expect(() => gtaViceTheme.renderHud(makeHudContext(harness.ctx, hud))).not.toThrow();
        expect(harness.saveCount()).toBe(harness.restoreCount());
        expect(harness.texts).toContain('250M');
        expect(harness.texts).toContain('OCEAN DRIVE');

        if (navDirection === 'uturn') {
          expect(harness.countMethod('arc')).toBeGreaterThanOrEqual(1);
        }
      }
    });

    it('renders corner badge (cornerBadge & badgeText), interpolated/explicit speedometer, locationLabel, and objectiveText', () => {
      // Interpolated speedStartMph -> speedEndMph across shotProgress = 0, 0.5, 1
      for (const [progress, expectedMph] of [
        [0, '80'],
        [0.5, '110'],
        [1, '140'],
      ] as const) {
        const harness = createMockCanvasContext();
        const hud: GtaHudConfig = {
          enabled: true,
          style: 'gta-gameplay',
          speedStartMph: 80,
          speedEndMph: 140,
          cornerBadge: 'RIFE v4.26 +3',
          locationLabel: 'Ocean Drive — Vice Beach',
          objectiveText: 'Lose the VCPD',
        };
        gtaViceTheme.renderHud(makeHudContext(harness.ctx, hud, { shotProgress: progress }));
        expect(harness.saveCount()).toBe(harness.restoreCount());
        expect(harness.texts).toContain(expectedMph);
        expect(harness.texts).toContain('MPH');
        expect(harness.texts.some((t) => /^G[1-6]$/.test(t))).toBe(true);
        expect(harness.texts).toContain('RIFE V4.26 +3');
        expect(harness.texts).toContain('OCEAN DRIVE — VICE BEACH');
        expect(harness.texts).toContain('LOSE THE VCPD');
      }

      // Explicit speedMph override + standard badgeText fallback
      const explicit = createMockCanvasContext();
      const hudOverride: GtaHudConfig = {
        enabled: true,
        style: 'gta-gameplay',
        speedStartMph: 50,
        speedEndMph: 120,
        speedMph: 164,
        badgeText: '60 FPS LIVE',
      };
      gtaViceTheme.renderHud(makeHudContext(explicit.ctx, hudOverride, { shotProgress: 0.25 }));
      expect(explicit.texts).toContain('164');
      expect(explicit.texts).toContain('60 FPS LIVE');
    });
  });

  describe('GTA VI Raw RAGE 9 Photoreal 3rd-person HUD (gta-photoreal)', () => {
    it('renders on-foot gameplay HUD with scrolling minimap, location & badge while cleanly hiding wanted stars and speedometer', () => {
      const onFootHud: GtaHudConfig = {
        enabled: true,
        style: 'gta-gameplay',
        wantedStars: 0,
        locationLabel: 'Downtown Vice',
        cornerBadge: 'PS5 PRO · RAW RAGE 9',
        health: 0.95,
        armor: 0.8,
      };

      const frameA = createMockCanvasContext();
      const frameB = createMockCanvasContext();
      gtaPhotorealTheme.renderHud(makeHudContext(frameA.ctx, onFootHud, { globalTimeSec: 0.0 }));
      gtaPhotorealTheme.renderHud(makeHudContext(frameB.ctx, onFootHud, { globalTimeSec: 1.5 }));

      expect(frameA.saveCount()).toBeGreaterThan(0);
      expect(frameA.saveCount()).toBe(frameA.restoreCount());
      expect(frameB.saveCount()).toBe(frameB.restoreCount());
      expect(frameA.countMethod('clip')).toBeGreaterThanOrEqual(1);
      expect(frameA.texts).toContain('N');
      expect(frameA.texts).toContain('DOWNTOWN VICE');
      expect(frameA.texts).toContain('PS5 PRO · RAW RAGE 9');

      // On-foot gameplay: wanted stars, police blips, and speedometer must be completely absent
      expect(frameA.texts).not.toContain('VCPD PURSUIT');
      expect(frameA.texts).not.toContain('MPH');
      expect(frameA.texts.some((t) => /^G[1-6]$/.test(t))).toBe(false);
      expect(frameA.countMethod('arc')).toBe(0);

      // Zero artificial magenta or neon cyan accent wash
      expect(
        frameA.calls.some(
          (c) =>
            c.fillStyle === '#ff4fa3' ||
            c.strokeStyle === '#ff4fa3' ||
            c.fillStyle === '#00e5ff' ||
            c.strokeStyle === '#00e5ff',
        ),
      ).toBe(false);

      // Minimap street grid still scrolls smoothly over time during walking
      const rectsA = frameA.calls.filter((c) => c.method === 'fillRect').map((c) => c.args);
      const rectsB = frameB.calls.filter((c) => c.method === 'fillRect').map((c) => c.args);
      expect(rectsA).not.toEqual(rectsB);
    });

    it('renders driving & pursuit HUD with speedometer, interpolated/explicit MPH, nav directions, wanted stars, and balanced save/restore', () => {
      // Interpolated speedStartMph -> speedEndMph + pursuit stars flashing red/blue
      const redPhase = createMockCanvasContext();
      const bluePhase = createMockCanvasContext();
      const drivingHud: GtaHudConfig = {
        enabled: true,
        style: 'gta-gameplay',
        wantedStars: 3,
        wantedFlashing: true,
        speedStartMph: 60,
        speedEndMph: 140,
        navDirection: 'right',
        navDistance: '180m',
        navInstruction: 'Vice Boulevard',
        locationLabel: 'Vice Beach',
        objectiveText: 'Lose the VCPD',
        badgeText: 'RAW RAGE 9 · 32 FPS',
      };

      gtaPhotorealTheme.renderHud(
        makeHudContext(redPhase.ctx, drivingHud, { globalTimeSec: 0.05, shotProgress: 0.5 }),
      );
      gtaPhotorealTheme.renderHud(
        makeHudContext(bluePhase.ctx, drivingHud, { globalTimeSec: 0.25, shotProgress: 1.0 }),
      );

      expect(redPhase.saveCount()).toBe(redPhase.restoreCount());
      expect(bluePhase.saveCount()).toBe(bluePhase.restoreCount());
      expect(redPhase.texts).toContain('100');
      expect(redPhase.texts).toContain('MPH');
      expect(redPhase.texts.some((t) => /^G[1-6]$/.test(t))).toBe(true);
      expect(bluePhase.texts).toContain('140');
      expect(redPhase.texts).toContain('180M');
      expect(redPhase.texts).toContain('VICE BOULEVARD');
      expect(redPhase.texts).toContain('VICE BEACH');
      expect(redPhase.texts).toContain('LOSE THE VCPD');
      expect(redPhase.texts).toContain('RAW RAGE 9 · 32 FPS');
      expect(redPhase.texts).toContain('VCPD PURSUIT');

      // Tactical red/blue pursuit alternation
      expect(redPhase.calls.some((c) => c.strokeStyle === '#ef4444')).toBe(true);
      expect(bluePhase.calls.some((c) => c.strokeStyle === '#3b82f6')).toBe(true);

      // Explicit speedMph override + steady non-flashing wanted stars + all nav directions
      const directions: NavDirection[] = ['left', 'right', 'straight', 'uturn'];
      for (const navDirection of directions) {
        const harness = createMockCanvasContext();
        const overrideHud: GtaHudConfig = {
          enabled: true,
          style: 'gta-gameplay',
          wantedStars: 6,
          wantedFlashing: false,
          speedMph: 152,
          navDirection,
          navInstruction: 'Cross Causeway',
        };
        expect(() =>
          gtaPhotorealTheme.renderHud(makeHudContext(harness.ctx, overrideHud)),
        ).not.toThrow();
        expect(harness.saveCount()).toBe(harness.restoreCount());
        expect(harness.texts).toContain('152');
        expect(harness.texts).toContain('MPH');
        expect(harness.texts).toContain('CROSS CAUSEWAY');
        expect(harness.texts).not.toContain('VCPD PURSUIT');
      }
    });
  });

  describe('Cinema Clean HUD (cinema-clean)', () => {
    it('renders minimal timecode HUD for both cinema-minimal and cinema-timecode styles', () => {
      for (const style of ['cinema-minimal', 'cinema-timecode', undefined] as const) {
        const harness = createMockCanvasContext();
        cinemaCleanTheme.renderHud(
          makeHudContext(
            harness.ctx,
            {
              enabled: true,
              style,
              badgeText: 'REEL 01 // 2.39:1',
              locationLabel: 'VICE HARBOR',
            },
            { globalTimeSec: 12.5 },
          ),
        );
        expect(harness.saveCount()).toBe(harness.restoreCount());
        expect(harness.texts).toContain('REEL 01 // 2.39:1');
        expect(harness.texts).toContain('VICE HARBOR');
        expect(harness.texts).toContain('TC 00:00:12:12');
        expect(harness.countMethod('arc')).toBeGreaterThanOrEqual(1);
      }
    });
  });

  describe('Anime Action HUD (anime-action)', () => {
    it('renders radial speed-lines and optional kinetic action overlays', () => {
      const harness = createMockCanvasContext();
      animeActionTheme.renderHud(
        makeHudContext(harness.ctx, {
          enabled: true,
          style: 'anime-speedlines',
          badgeText: 'ACT II // BRIDGE',
          speedStartMph: 90,
          speedEndMph: 150,
          health: 0.8,
          armor: 0.5,
          objectiveText: 'BREAK THE BLOCKADE',
        }),
      );
      expect(harness.saveCount()).toBe(harness.restoreCount());
      expect(harness.countMethod('lineTo')).toBeGreaterThan(80);
      expect(harness.texts).toContain('ACT II // BRIDGE');
      expect(harness.texts).toContain('120');
      expect(harness.texts).toContain('MPH // OVERDRIVE');
      expect(harness.texts).toContain('BREAK THE BLOCKADE');
    });
  });

  describe('Cyberpunk Tactical Visor HUD (cyberpunk-hud)', () => {
    it('renders compass strip, target brackets, frame telemetry, vitals, and threat alert', () => {
      const harness = createMockCanvasContext();
      cyberpunkHudTheme.renderHud(
        makeHudContext(
          harness.ctx,
          {
            enabled: true,
            style: 'cyberpunk-visor',
            wantedStars: 4,
            speedStartMph: 100,
            speedEndMph: 160,
            health: 0.72,
            armor: 0.65,
            locationLabel: 'NEON DISTRICT',
            objectiveText: 'EVADE DRONE LOCK',
            badgeText: 'K-OPTICS 4.26',
          },
          { globalTimeSec: 5.5, shotProgress: 0.5, shotId: 'chase_03' },
        ),
      );
      expect(harness.saveCount()).toBe(harness.restoreCount());
      expect(harness.countMethod('clip')).toBeGreaterThanOrEqual(1);
      expect(harness.countMethod('setLineDash')).toBeGreaterThanOrEqual(1);
      expect(harness.texts).toContain('K-OPTICS 4.26');
      expect(harness.texts).toContain('THREAT LVL 4');
      expect(harness.texts).toContain('TC 00:00:05:15');
      expect(harness.texts).toContain('ID CHASE_03');
      expect(harness.texts).toContain('SYNC 72%');
      expect(harness.texts).toContain('SEC // NEON DISTRICT');
      expect(harness.texts).toContain('130 MPH');
      expect(harness.texts).toContain('OBJ > EVADE DRONE LOCK');
      expect(harness.texts.some((t) => /^\d{3}°$/.test(t))).toBe(true);
    });
  });

  it('handles minimal Canvas2D mocks lacking setLineDash or measureText width across all 5 themes', () => {
    const shot = makeSampleTitleShot();
    const hud: GtaHudConfig = {
      enabled: true,
      wantedStars: 2,
      speedMph: 105,
      navDirection: 'left',
      navDistance: '100m',
      navInstruction: 'TURN LEFT',
      cornerBadge: 'TEST',
      locationLabel: 'DOWNTOWN',
      objectiveText: 'ESCAPE',
    };

    for (const theme of listThemes()) {
      const minimalTitle = createMockCanvasContext({
        omitSetLineDash: true,
        zeroMeasureWidth: true,
      });
      expect(() =>
        theme.renderTitleCard({
          ctx: minimalTitle.ctx,
          width: 1280,
          height: 720,
          shot,
          localTimeSec: 1.0,
          progress: 0.5,
        }),
      ).not.toThrow();
      expect(minimalTitle.saveCount()).toBe(minimalTitle.restoreCount());

      const minimalHud = createMockCanvasContext({
        omitSetLineDash: true,
        zeroMeasureWidth: true,
      });
      expect(() => theme.renderHud(makeHudContext(minimalHud.ctx, hud))).not.toThrow();
      expect(minimalHud.saveCount()).toBe(minimalHud.restoreCount());
    }
  });
});

describe('formatTimecode utility', () => {
  it('formats standard, multi-hour, negative, and non-finite timestamps cleanly', () => {
    expect(formatTimecode(0, 24)).toBe('00:00:00:00');
    expect(formatTimecode(1.5, 24)).toBe('00:00:01:12');
    expect(formatTimecode(3661.5, 30)).toBe('01:01:01:15');
    expect(formatTimecode(-5, 24)).toBe('00:00:00:00');
    expect(formatTimecode(Number.NaN, 24)).toBe('00:00:00:00');
  });
});
