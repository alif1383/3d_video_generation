import type {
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
  formatTimecode,
  lerp,
  splitTitleLines,
} from './canvasUtils.js';

export const CINEMA_CLEAN_PALETTE: Readonly<ThemePalette> = {
  primary: '#f4f1ea',
  secondary: '#b8b2a6',
  accent: '#d4a359',
  background: '#0a0b0e',
  text: '#f5f2ec',
  subtitleText: '#e6dfd3',
};

const CINEMA_CLEAN_COLOR_FILTER_CSS =
  'contrast(1.06) saturate(0.92) brightness(0.99)';

/**
 * 2.39:1 anamorphic aspect inside a 16:9 canvas leaves ~12.5% top/bottom matte bars.
 */
const CINEMA_CLEAN_DEFAULT_VFX: Readonly<VfxConfig> = {
  bloom: 0.12,
  grain: 0.14,
  vignette: 0.34,
  chromaticAberrationPx: 0.25,
  sirenLightLeak: 0,
  letterboxRatio: 0.125,
  casSharpen: 0.24,
  colorFilterCss: CINEMA_CLEAN_COLOR_FILTER_CSS,
};

function renderCinemaTitleCard(context: TitleCardRenderContext): void {
  const { ctx, width, height, shot, backgroundImage } = context;
  if (width <= 0 || height <= 0) {
    return;
  }

  const progress = clamp01(finiteOr(context.progress, 0.5));
  const s = height / 720;
  const bgColor = shot.backgroundColor ?? CINEMA_CLEAN_PALETTE.background;
  const accentColor = shot.accentColor ?? CINEMA_CLEAN_PALETTE.accent;

  ctx.save();

  // 1. Deep theatrical matte canvas
  ctx.fillStyle = bgColor;
  ctx.fillRect(0, 0, width, height);

  // 2. Optional background image with restrained filmic dark scrim
  if (backgroundImage) {
    drawCoverBackgroundImage(ctx, backgroundImage, width, height, 0.34);
    const scrim = ctx.createRadialGradient(
      width * 0.5,
      height * 0.5,
      Math.min(width, height) * 0.12,
      width * 0.5,
      height * 0.5,
      Math.max(width, height) * 0.72,
    );
    scrim.addColorStop(0, 'rgba(10, 11, 14, 0.52)');
    scrim.addColorStop(1, 'rgba(5, 6, 8, 0.88)');
    ctx.fillStyle = scrim;
    ctx.fillRect(0, 0, width, height);
  } else {
    // Subtle theatrical spotlight falloff
    const glow = ctx.createRadialGradient(
      width * 0.5,
      height * 0.5,
      0,
      width * 0.5,
      height * 0.5,
      Math.max(width, height) * 0.6,
    );
    glow.addColorStop(0, 'rgba(244, 241, 234, 0.06)');
    glow.addColorStop(1, 'rgba(0, 0, 0, 0.42)');
    ctx.fillStyle = glow;
    ctx.fillRect(0, 0, width, height);
  }

  // 3. Clean 2.39:1 anamorphic letterbox bars
  const barH = Math.round(height * 0.125);
  ctx.fillStyle = '#000000';
  ctx.fillRect(0, 0, width, barH);
  ctx.fillRect(0, height - barH, width, barH);

  // Subtle brass edge hairlines along letterbox boundary
  ctx.fillStyle = 'rgba(212, 163, 89, 0.22)';
  ctx.fillRect(0, barH, width, Math.max(1, 1 * s));
  ctx.fillRect(0, height - barH - Math.max(1, 1 * s), width, Math.max(1, 1 * s));

  // 4. Minimalist centered theatrical typography
  const opacity = Math.max(0.15, computeTitleOpacity(progress, 0.2, 0.85));
  const reveal = easeOutCubic(clamp01(progress * 2.5));
  const driftY = lerp(6 * s, -4 * s, progress);

  ctx.save();
  ctx.globalAlpha = opacity;
  ctx.translate(width * 0.5, height * 0.5 + driftY);

  // Optional wide-tracked eyebrow
  if (shot.eyebrow && shot.eyebrow.trim().length > 0) {
    const eyebrow = shot.eyebrow.trim().toUpperCase().split('').join(' ');
    ctx.font = `500 ${Math.round(13 * s)}px "Georgia", "Times New Roman", serif`;
    ctx.textAlign = 'center';
    ctx.textBaseline = 'middle';
    ctx.fillStyle = accentColor;
    ctx.fillText(eyebrow, 0, -68 * s);
  }

  // Editorial film title
  const titleLines = splitTitleLines(shot.title);
  const titlePx = Math.round((titleLines.length > 1 ? 46 : 56) * s);
  const lineGap = titlePx * 1.18;
  const startY = -((titleLines.length - 1) * lineGap) / 2;

  ctx.font = `300 ${titlePx}px "Georgia", "Segoe UI Light", "Helvetica Neue", serif`;
  ctx.textAlign = 'center';
  ctx.textBaseline = 'middle';
  ctx.fillStyle = CINEMA_CLEAN_PALETTE.text;

  for (let i = 0; i < titleLines.length; i++) {
    ctx.fillText(titleLines[i].toUpperCase(), 0, startY + i * lineGap);
  }

  // Minimalist horizontal hairline divider
  const ruleY = startY + titleLines.length * lineGap * 0.56 + 18 * s;
  const ruleW = 140 * s * Math.max(0.25, reveal);
  ctx.fillStyle = accentColor;
  ctx.fillRect(-ruleW / 2, ruleY, ruleW, Math.max(1, 1.4 * s));

  // Optional understated subtitle
  if (shot.subtitle && shot.subtitle.trim().length > 0) {
    ctx.font = `400 ${Math.round(18 * s)}px "Segoe UI", "Helvetica Neue", sans-serif`;
    ctx.fillStyle = CINEMA_CLEAN_PALETTE.secondary;
    ctx.fillText(shot.subtitle.trim(), 0, ruleY + 28 * s);
  }

  ctx.restore();

  // 5. Optional discreet cinema badge inside bottom-right safe area
  if (shot.badge && shot.badge.trim().length > 0) {
    ctx.save();
    ctx.globalAlpha = opacity * 0.78;
    ctx.font = `500 ${Math.round(12 * s)}px "Consolas", monospace`;
    ctx.textAlign = 'right';
    ctx.textBaseline = 'bottom';
    ctx.fillStyle = CINEMA_CLEAN_PALETTE.secondary;
    ctx.fillText(shot.badge.trim().toUpperCase(), width - 32 * s, height - barH - 14 * s);
    ctx.restore();
  }

  ctx.restore();
}

function renderCinemaHud(context: HudRenderContext): void {
  const { ctx, width, height, hud } = context;
  if (width <= 0 || height <= 0 || !hud.enabled || hud.style === 'none') {
    return;
  }

  // Supports 'cinema-minimal', 'cinema-timecode', or default minimal monitor HUD when enabled
  const globalTimeSec = finiteOr(context.globalTimeSec, 0);
  const s = height / 720;
  const barH = Math.round(height * 0.125);
  const padX = 28 * s;
  const topY = barH + 14 * s;
  const bottomY = height - barH - 14 * s;

  ctx.save();

  // Subtle corner framing crop ticks inside the 2.39:1 safe area
  const tick = 12 * s;
  ctx.strokeStyle = 'rgba(244, 241, 234, 0.28)';
  ctx.lineWidth = Math.max(1, 1.2 * s);
  const corners: Array<[number, number, number, number]> = [
    [padX, topY, 1, 1],
    [width - padX, topY, -1, 1],
    [padX, bottomY, 1, -1],
    [width - padX, bottomY, -1, -1],
  ];
  for (const [cx, cy, dx, dy] of corners) {
    ctx.beginPath();
    ctx.moveTo(cx, cy + dy * tick);
    ctx.lineTo(cx, cy);
    ctx.lineTo(cx + dx * tick, cy);
    ctx.stroke();
  }

  // Top-left discreet aspect / badge label
  const topLeftLabel = (hud.badgeText?.trim() || '2.39:1 // 24P').toUpperCase();
  ctx.font = `500 ${Math.round(12 * s)}px "Consolas", monospace`;
  ctx.textAlign = 'left';
  ctx.textBaseline = 'top';
  ctx.fillStyle = 'rgba(244, 241, 234, 0.72)';
  ctx.fillText(topLeftLabel, padX + 16 * s, topY + 2 * s);

  // Bottom-left optional location or objective caption
  const leftMeta = hud.locationLabel?.trim() || hud.objectiveText?.trim();
  if (leftMeta) {
    ctx.textAlign = 'left';
    ctx.textBaseline = 'bottom';
    ctx.fillStyle = 'rgba(212, 163, 89, 0.82)';
    ctx.fillText(leftMeta.toUpperCase(), padX + 16 * s, bottomY - 2 * s);
  }

  // Bottom-right minimal SMPTE timecode readout with slow REC indicator
  const tc = `TC ${formatTimecode(globalTimeSec, 24)}`;
  ctx.textAlign = 'right';
  ctx.textBaseline = 'bottom';
  ctx.fillStyle = 'rgba(244, 241, 234, 0.84)';
  ctx.fillText(tc, width - padX - 16 * s, bottomY - 2 * s);

  const recAlpha = 0.35 + 0.55 * (0.5 + 0.5 * Math.sin(globalTimeSec * Math.PI * 2));
  ctx.beginPath();
  ctx.arc(width - padX - 108 * s, bottomY - 8 * s, 3.2 * s, 0, Math.PI * 2);
  ctx.fillStyle = `rgba(220, 62, 62, ${recAlpha.toFixed(2)})`;
  ctx.fill();

  ctx.restore();
}

export const cinemaCleanTheme: ThemePlugin = {
  id: 'cinema-clean',
  name: 'Cinema Clean — Anamorphic 2.39:1',
  description:
    'Clean anamorphic 2.39:1 theatrical film grade, subtle vignette and fine grain, minimalist cinema title cards, and optional minimal timecode HUD.',
  palette: CINEMA_CLEAN_PALETTE,
  defaultVfx: CINEMA_CLEAN_DEFAULT_VFX,
  colorFilterCss: CINEMA_CLEAN_COLOR_FILTER_CSS,
  renderTitleCard: renderCinemaTitleCard,
  renderHud: renderCinemaHud,
};
