import type {
  Canvas2DContext,
  HudRenderContext,
  ThemePalette,
  ThemePlugin,
  TitleCardRenderContext,
  VfxConfig,
} from '../core/types.js';
import {
  clamp01,
  computeTitleOpacity,
  drawCoverBackgroundImage,
  easeOutCubic,
  finiteOr,
  lerp,
  measureTextWidthSafe,
  splitTitleLines,
} from './canvasUtils.js';

export const ANIME_ACTION_PALETTE: Readonly<ThemePalette> = {
  primary: '#ff2e63',
  secondary: '#ffd500',
  accent: '#08d9d6',
  background: '#0f1021',
  text: '#ffffff',
  subtitleText: '#ffd500',
};

/** Default intensity of radial manga speed-lines rendered by this theme. */
export const ANIME_SPEEDLINES_DEFAULT_INTENSITY = 0.65;

const ANIME_ACTION_COLOR_FILTER_CSS =
  'contrast(1.22) saturate(1.38) brightness(1.04)';

const ANIME_ACTION_DEFAULT_VFX: Readonly<VfxConfig> = {
  bloom: 0.28,
  grain: 0.05,
  vignette: 0.22,
  chromaticAberrationPx: 1.4,
  sirenLightLeak: 0,
  letterboxRatio: 0.04,
  casSharpen: 0.55,
  colorFilterCss: ANIME_ACTION_COLOR_FILTER_CSS,
};

/**
 * Draw deterministic radial anime/manga action speed-lines converging toward (focusX, focusY)
 * while leaving an unobstructed inner safe radius for the main action.
 */
function drawAnimeSpeedLines(
  ctx: Canvas2DContext,
  width: number,
  height: number,
  timeSec: number,
  intensity: number,
  lineColor = 'rgba(255, 255, 255, 0.42)',
  accentColor = 'rgba(255, 46, 99, 0.34)',
): void {
  const safeIntensity = clamp01(intensity);
  if (safeIntensity <= 0) {
    return;
  }

  // Step at 12fps anime "on-twos" cadence for authentic cel animation energy
  const stepTick = Math.floor(Math.max(0, timeSec) * 12);
  const focusX = width * 0.5;
  const focusY = height * 0.5;
  const maxR = Math.hypot(width, height) * 0.62;
  const rayCount = Math.round(36 + safeIntensity * 28);

  ctx.save();
  for (let i = 0; i < rayCount; i++) {
    const seed = Math.sin(i * 12.9898 + stepTick * 78.233) * 43758.5453;
    const rand = seed - Math.floor(seed);
    const angle = (i / rayCount) * Math.PI * 2 + (rand - 0.5) * 0.09;
    const innerR = maxR * (0.48 + rand * 0.24);
    const outerR = maxR * (1.02 + rand * 0.08);
    const spread = (0.004 + rand * 0.011) * (0.6 + safeIntensity * 0.6);

    const x0 = focusX + Math.cos(angle) * innerR;
    const y0 = focusY + Math.sin(angle) * innerR;
    const x1 = focusX + Math.cos(angle - spread) * outerR;
    const y1 = focusY + Math.sin(angle - spread) * outerR;
    const x2 = focusX + Math.cos(angle + spread) * outerR;
    const y2 = focusY + Math.sin(angle + spread) * outerR;

    ctx.beginPath();
    ctx.moveTo(x0, y0);
    ctx.lineTo(x1, y1);
    ctx.lineTo(x2, y2);
    ctx.closePath();
    ctx.fillStyle = i % 5 === 0 ? accentColor : lineColor;
    ctx.fill();
  }
  ctx.restore();
}

function renderAnimeTitleCard(context: TitleCardRenderContext): void {
  const { ctx, width, height, shot, backgroundImage } = context;
  if (width <= 0 || height <= 0) {
    return;
  }

  const localTimeSec = finiteOr(context.localTimeSec, 0);
  const progress = clamp01(finiteOr(context.progress, 0.5));
  const s = height / 720;

  const bgColor = shot.backgroundColor ?? ANIME_ACTION_PALETTE.background;
  const primary = shot.accentColor ?? ANIME_ACTION_PALETTE.primary;
  const secondary = shot.secondaryAccentColor ?? ANIME_ACTION_PALETTE.secondary;
  const cyan = ANIME_ACTION_PALETTE.accent;

  ctx.save();

  // 1. Deep ink backdrop
  ctx.fillStyle = bgColor;
  ctx.fillRect(0, 0, width, height);

  // 2. Optional background image with high-contrast cel ink overlay
  if (backgroundImage) {
    drawCoverBackgroundImage(ctx, backgroundImage, width, height, 0.44);
    ctx.fillStyle = 'rgba(15, 16, 33, 0.56)';
    ctx.fillRect(0, 0, width, height);
  }

  // 3. Bold diagonal anime/manga chapter slash panels
  const slideIn = easeOutCubic(clamp01(progress * 3.8));
  const offsetX = lerp(-width * 0.14, 0, slideIn);

  ctx.save();
  ctx.translate(offsetX, 0);

  // Primary crimson diagonal slash
  ctx.beginPath();
  ctx.moveTo(-width * 0.08, height * 0.22);
  ctx.lineTo(width * 1.08, height * 0.08);
  ctx.lineTo(width * 1.08, height * 0.78);
  ctx.lineTo(-width * 0.08, height * 0.92);
  ctx.closePath();
  ctx.fillStyle = primary;
  ctx.fill();

  // Inner dark ink ribbon for razor-sharp typography legibility
  ctx.beginPath();
  ctx.moveTo(-width * 0.08, height * 0.29);
  ctx.lineTo(width * 1.08, height * 0.16);
  ctx.lineTo(width * 1.08, height * 0.71);
  ctx.lineTo(-width * 0.08, height * 0.84);
  ctx.closePath();
  ctx.fillStyle = '#111226';
  ctx.fill();

  // Impact yellow & electric cyan accent diagonal blades
  ctx.beginPath();
  ctx.moveTo(-width * 0.08, height * 0.27);
  ctx.lineTo(width * 1.08, height * 0.14);
  ctx.lineTo(width * 1.08, height * 0.165);
  ctx.lineTo(-width * 0.08, height * 0.295);
  ctx.closePath();
  ctx.fillStyle = secondary;
  ctx.fill();

  ctx.beginPath();
  ctx.moveTo(-width * 0.08, height * 0.84);
  ctx.lineTo(width * 1.08, height * 0.71);
  ctx.lineTo(width * 1.08, height * 0.728);
  ctx.lineTo(-width * 0.08, height * 0.858);
  ctx.closePath();
  ctx.fillStyle = cyan;
  ctx.fill();

  ctx.restore();

  // 4. Radial manga speed-lines bursting from the edges
  drawAnimeSpeedLines(
    ctx,
    width,
    height,
    localTimeSec,
    ANIME_SPEEDLINES_DEFAULT_INTENSITY,
    'rgba(255, 255, 255, 0.24)',
    'rgba(255, 213, 0, 0.22)',
  );

  // 5. Bold diagonal chapter typography with hard cel offset shadow
  const textAlpha = Math.max(0.2, computeTitleOpacity(progress, 0.1, 0.92));
  ctx.save();
  ctx.globalAlpha = textAlpha;
  ctx.translate(width * 0.5, height * 0.5);
  ctx.rotate(-0.085); // bold dynamic manga tilt

  // Optional Eyebrow tag (skewed crimson chapter pill)
  if (shot.eyebrow && shot.eyebrow.trim().length > 0) {
    const eyebrow = shot.eyebrow.trim().toUpperCase();
    const fontPx = Math.round(16 * s);
    ctx.font = `900 italic ${fontPx}px "Segoe UI", "Arial Black", sans-serif`;
    const tagW = measureTextWidthSafe(ctx, eyebrow, fontPx) + 30 * s;
    const tagH = 28 * s;
    ctx.fillStyle = primary;
    ctx.fillRect(-tagW / 2, -96 * s, tagW, tagH);
    ctx.textAlign = 'center';
    ctx.textBaseline = 'middle';
    ctx.fillStyle = '#ffffff';
    ctx.fillText(eyebrow, 0, -96 * s + tagH / 2);
  }

  // Main Manga Chapter Title
  const titleLines = splitTitleLines(shot.title);
  const titlePx = Math.round((titleLines.length > 1 ? 64 : 82) * s);
  const lineGap = titlePx * 1.04;
  const startY = -((titleLines.length - 1) * lineGap) / 2;

  ctx.font = `italic 900 ${titlePx}px "Impact", "Arial Black", sans-serif`;
  ctx.textAlign = 'center';
  ctx.textBaseline = 'middle';

  for (let i = 0; i < titleLines.length; i++) {
    const line = titleLines[i].toUpperCase();
    const ly = startY + i * lineGap;

    // Hard cel-style secondary drop shadow
    ctx.fillStyle = primary;
    ctx.fillText(line, 6 * s, ly + 6 * s);

    // Crisp black ink outline
    ctx.lineWidth = Math.max(3, 6 * s);
    ctx.lineJoin = 'miter';
    ctx.strokeStyle = '#090a14';
    ctx.strokeText(line, 0, ly);

    // Punchy white face
    ctx.fillStyle = ANIME_ACTION_PALETTE.text;
    ctx.fillText(line, 0, ly);
  }

  // Optional Subtitle in impact yellow
  if (shot.subtitle && shot.subtitle.trim().length > 0) {
    const subY = startY + titleLines.length * lineGap * 0.56 + 26 * s;
    ctx.font = `800 italic ${Math.round(22 * s)}px "Segoe UI", sans-serif`;
    ctx.fillStyle = '#090a14';
    ctx.fillText(shot.subtitle.trim().toUpperCase(), 3 * s, subY + 3 * s);
    ctx.fillStyle = secondary;
    ctx.fillText(shot.subtitle.trim().toUpperCase(), 0, subY);
  }

  ctx.restore();

  // 6. Optional angled impact badge (top-right)
  if (shot.badge && shot.badge.trim().length > 0) {
    const badge = shot.badge.trim().toUpperCase();
    const fontPx = Math.round(14 * s);
    ctx.save();
    ctx.globalAlpha = textAlpha;
    ctx.font = `900 italic ${fontPx}px "Segoe UI", sans-serif`;
    const bw = measureTextWidthSafe(ctx, badge, fontPx) + 28 * s;
    const bh = 28 * s;
    const bx = width - bw - 28 * s;
    const by = 26 * s;

    ctx.fillStyle = secondary;
    ctx.fillRect(bx, by, bw, bh);
    ctx.lineWidth = Math.max(1.5, 2 * s);
    ctx.strokeStyle = '#090a14';
    ctx.strokeRect(bx, by, bw, bh);

    ctx.textAlign = 'center';
    ctx.textBaseline = 'middle';
    ctx.fillStyle = '#090a14';
    ctx.fillText(badge, bx + bw / 2, by + bh / 2 + 0.5 * s);
    ctx.restore();
  }

  ctx.restore();
}

function renderAnimeHud(context: HudRenderContext): void {
  const { ctx, width, height, hud } = context;
  if (width <= 0 || height <= 0 || !hud.enabled || hud.style === 'none') {
    return;
  }

  const globalTimeSec = finiteOr(context.globalTimeSec, 0);
  const shotProgress = clamp01(finiteOr(context.shotProgress, 0));
  const s = height / 720;
  const pad = 26 * s;

  ctx.save();

  // 1. Dynamic perimeter speed-lines VFX overlay
  drawAnimeSpeedLines(
    ctx,
    width,
    height,
    globalTimeSec,
    ANIME_SPEEDLINES_DEFAULT_INTENSITY,
    'rgba(255, 255, 255, 0.34)',
    'rgba(255, 46, 99, 0.28)',
  );

  // 2. Top-left slanted action tag if badgeText or locationLabel provided
  const topTag = hud.badgeText?.trim() || hud.locationLabel?.trim();
  if (topTag) {
    const label = topTag.toUpperCase();
    const fontPx = Math.round(15 * s);
    ctx.save();
    ctx.font = `900 italic ${fontPx}px "Segoe UI", sans-serif`;
    const tw = measureTextWidthSafe(ctx, label, fontPx);
    const boxW = tw + 34 * s;
    const boxH = 30 * s;

    ctx.beginPath();
    ctx.moveTo(pad + 8 * s, pad);
    ctx.lineTo(pad + boxW + 8 * s, pad);
    ctx.lineTo(pad + boxW, pad + boxH);
    ctx.lineTo(pad, pad + boxH);
    ctx.closePath();
    ctx.fillStyle = 'rgba(15, 16, 33, 0.88)';
    ctx.fill();
    ctx.lineWidth = Math.max(1.5, 2 * s);
    ctx.strokeStyle = ANIME_ACTION_PALETTE.primary;
    ctx.stroke();

    ctx.textAlign = 'left';
    ctx.textBaseline = 'middle';
    ctx.fillStyle = ANIME_ACTION_PALETTE.secondary;
    ctx.fillText(label, pad + 18 * s, pad + boxH / 2);
    ctx.restore();
  }

  // 3. Optional bottom-right kinetic speed callout when speedStartMph/speedEndMph set
  if (hud.speedStartMph !== undefined || hud.speedEndMph !== undefined) {
    const startSpeed = finiteOr(hud.speedStartMph, finiteOr(hud.speedEndMph, 0));
    const endSpeed = finiteOr(hud.speedEndMph, startSpeed);
    const speed = Math.max(0, Math.round(lerp(startSpeed, endSpeed, shotProgress)));

    ctx.save();
    ctx.textAlign = 'right';
    ctx.textBaseline = 'bottom';
    ctx.font = `italic 900 ${Math.round(38 * s)}px "Impact", "Arial Black", sans-serif`;
    ctx.fillStyle = ANIME_ACTION_PALETTE.primary;
    ctx.fillText(`${speed}`, width - pad + 3 * s, height - pad - 14 * s + 3 * s);
    ctx.fillStyle = '#ffffff';
    ctx.fillText(`${speed}`, width - pad, height - pad - 14 * s);

    ctx.font = `800 italic ${Math.round(12 * s)}px "Segoe UI", sans-serif`;
    ctx.fillStyle = ANIME_ACTION_PALETTE.accent;
    ctx.fillText('MPH // OVERDRIVE', width - pad, height - pad);
    ctx.restore();
  }

  // 4. Optional bottom-left skewed health/boost gauge when health or armor set
  if (hud.health !== undefined || hud.armor !== undefined) {
    const barW = 160 * s;
    const barH = 10 * s;
    const x = pad;
    const y = height - pad - 24 * s;
    const hp = clamp01(finiteOr(hud.health, 1));
    const sp = clamp01(finiteOr(hud.armor, 0.75));

    ctx.fillStyle = 'rgba(15, 16, 33, 0.8)';
    ctx.fillRect(x, y, barW, barH);
    ctx.fillStyle = ANIME_ACTION_PALETTE.primary;
    ctx.fillRect(x, y, barW * hp, barH);

    ctx.fillStyle = 'rgba(15, 16, 33, 0.8)';
    ctx.fillRect(x, y + barH + 5 * s, barW * 0.82, barH * 0.75);
    ctx.fillStyle = ANIME_ACTION_PALETTE.accent;
    ctx.fillRect(x, y + barH + 5 * s, barW * 0.82 * sp, barH * 0.75);
  }

  // 5. Optional bottom-center action objective callout
  if (hud.objectiveText && hud.objectiveText.trim().length > 0) {
    const text = hud.objectiveText.trim().toUpperCase();
    ctx.font = `900 italic ${Math.round(16 * s)}px "Segoe UI", sans-serif`;
    ctx.textAlign = 'center';
    ctx.textBaseline = 'bottom';
    ctx.fillStyle = '#090a14';
    ctx.fillText(text, width / 2 + 2 * s, height - pad + 2 * s);
    ctx.fillStyle = ANIME_ACTION_PALETTE.secondary;
    ctx.fillText(text, width / 2, height - pad);
  }

  ctx.restore();
}

export const animeActionTheme: ThemePlugin = {
  id: 'anime-action',
  name: 'Anime Action — Cel Impact',
  description:
    'Punchy cel-shaded contrast, kinetic radial speed-lines VFX/HUD, and bold diagonal anime/manga chapter title cards.',
  palette: ANIME_ACTION_PALETTE,
  defaultVfx: ANIME_ACTION_DEFAULT_VFX,
  colorFilterCss: ANIME_ACTION_COLOR_FILTER_CSS,
  renderTitleCard: renderAnimeTitleCard,
  renderHud: renderAnimeHud,
};
