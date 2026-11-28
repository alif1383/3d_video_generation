import type {
  Canvas2DContext,
  HudConfig,
  HudRenderContext,
  ThemePalette,
  ThemePlugin,
  TitleCardRenderContext,
  VfxConfig,
} from '../core/types.js';
import {
  clamp,
  clamp01,
  computeTitleOpacity,
  drawCoverBackgroundImage,
  drawRoundedRectPath,
  drawStarPath,
  easeOutCubic,
  finiteOr,
  lerp,
  measureTextWidthSafe,
  setLineDashSafe,
  splitTitleLines,
} from './canvasUtils.js';

export type NavDirection = 'left' | 'right' | 'straight' | 'uturn';

/**
 * Extended GTA 6 / Vice City gameplay HUD configuration.
 * Fully compatible with the frozen `HudConfig` contract while supporting optional
 * navigation banners, instantaneous speedometer overrides, corner badge alias,
 * and explicit wanted-star flash control.
 */
export interface GtaHudConfig extends HudConfig {
  /** Directional turn instruction displayed above the minimap (e.g. 'TURN RIGHT ON OCEAN DR'). */
  navInstruction?: string;
  /** Distance readout alongside the navigation arrow (e.g. '250m', '0.3 MI'). */
  navDistance?: string;
  /** Navigation turn arrow direction. */
  navDirection?: NavDirection;
  /** Sleek top-left corner badge alias (falls back to `badgeText`). */
  cornerBadge?: string;
  /** Explicit instantaneous speed in MPH (overrides `speedStartMph` / `speedEndMph` interpolation). */
  speedMph?: number;
  /** Toggle red/blue pursuit flashing on active wanted stars (defaults to true when wantedStars > 0). */
  wantedFlashing?: boolean;
}

export const GTA_VICE_PALETTE: Readonly<ThemePalette> = {
  primary: '#ff4fa3',
  secondary: '#ff9e44',
  accent: '#00e5ff',
  background: '#160a24',
  text: '#fff8f0',
  subtitleText: '#ffe07d',
};

const GTA_VICE_COLOR_FILTER_CSS =
  'contrast(1.12) saturate(1.28) sepia(0.14) hue-rotate(-6deg) brightness(1.03)';

const GTA_VICE_DEFAULT_VFX: Readonly<VfxConfig> = {
  bloom: 0.34,
  grain: 0.12,
  vignette: 0.28,
  chromaticAberrationPx: 0.8,
  sirenLightLeak: 0.22,
  sirenFreqHz: 2.6,
  letterboxRatio: 0,
  casSharpen: 0.42,
  colorFilterCss: GTA_VICE_COLOR_FILTER_CSS,
};

function drawPalmSilhouette(
  ctx: Canvas2DContext,
  baseX: number,
  baseY: number,
  trunkHeight: number,
  leanSign: -1 | 1,
  swayRad: number,
  fillStyle: string,
): void {
  const crownX = baseX + leanSign * trunkHeight * 0.22 + Math.sin(swayRad) * trunkHeight * 0.03;
  const crownY = baseY - trunkHeight;
  const ctrlX = baseX + leanSign * trunkHeight * 0.05;
  const ctrlY = baseY - trunkHeight * 0.55;
  const baseHalfW = Math.max(3, trunkHeight * 0.042);
  const topHalfW = Math.max(1.5, trunkHeight * 0.015);

  ctx.save();
  ctx.fillStyle = fillStyle;

  // Curved tapered trunk
  ctx.beginPath();
  ctx.moveTo(baseX - baseHalfW, baseY);
  ctx.quadraticCurveTo(ctrlX - baseHalfW * 0.45, ctrlY, crownX - topHalfW, crownY);
  ctx.lineTo(crownX + topHalfW, crownY);
  ctx.quadraticCurveTo(ctrlX + baseHalfW * 0.45, ctrlY, baseX + baseHalfW, baseY);
  ctx.closePath();
  ctx.fill();

  // Seven sweeping palm fronds radiating from the crown
  const frondSpecs = [
    { angle: -2.65, len: 0.44, droop: 0.22 },
    { angle: -2.15, len: 0.48, droop: 0.16 },
    { angle: -1.65, len: 0.4, droop: 0.1 },
    { angle: -1.1, len: 0.42, droop: 0.12 },
    { angle: -0.58, len: 0.48, droop: 0.18 },
    { angle: -0.1, len: 0.45, droop: 0.25 },
    { angle: 0.32, len: 0.36, droop: 0.28 },
  ];

  for (let i = 0; i < frondSpecs.length; i++) {
    const spec = frondSpecs[i];
    const angle = spec.angle + swayRad * (0.45 + (i % 3) * 0.12);
    const frondLen = trunkHeight * spec.len;
    const tipX = crownX + Math.cos(angle) * frondLen;
    const tipY = crownY + Math.sin(angle) * frondLen + frondLen * spec.droop;
    const midX = crownX + Math.cos(angle) * frondLen * 0.52;
    const midY = crownY + Math.sin(angle) * frondLen * 0.42 - frondLen * 0.08;
    const thickness = Math.max(2, trunkHeight * 0.024);

    ctx.beginPath();
    ctx.moveTo(crownX, crownY);
    ctx.quadraticCurveTo(midX, midY - thickness, tipX, tipY);
    ctx.quadraticCurveTo(midX, midY + thickness * 0.85, crownX, crownY + thickness * 0.35);
    ctx.closePath();
    ctx.fill();
  }

  ctx.restore();
}

function renderViceTitleCard(context: TitleCardRenderContext): void {
  const { ctx, width, height, shot, backgroundImage } = context;
  if (width <= 0 || height <= 0) {
    return;
  }

  const localTimeSec = finiteOr(context.localTimeSec, 0);
  const progress = clamp01(finiteOr(context.progress, 0.5));
  const s = height / 720;

  const bgColor = shot.backgroundColor ?? GTA_VICE_PALETTE.background;
  const primaryAccent = shot.accentColor ?? GTA_VICE_PALETTE.primary;
  const secondaryAccent = shot.secondaryAccentColor ?? GTA_VICE_PALETTE.secondary;
  const cyanAccent = GTA_VICE_PALETTE.accent;

  ctx.save();

  // 1. Golden-hour Vice sunset sky gradient
  const skyGrad = ctx.createLinearGradient(0, 0, 0, height);
  skyGrad.addColorStop(0, bgColor);
  skyGrad.addColorStop(0.32, '#3d1254');
  skyGrad.addColorStop(0.62, primaryAccent);
  skyGrad.addColorStop(0.84, secondaryAccent);
  skyGrad.addColorStop(1, '#260b2e');
  ctx.fillStyle = skyGrad;
  ctx.fillRect(0, 0, width, height);

  // 2. Optional background image blended smoothly beneath twilight scrim
  if (backgroundImage) {
    drawCoverBackgroundImage(ctx, backgroundImage, width, height, 0.52);
    const scrimGrad = ctx.createLinearGradient(0, 0, 0, height);
    scrimGrad.addColorStop(0, 'rgba(18, 6, 34, 0.72)');
    scrimGrad.addColorStop(0.48, 'rgba(92, 18, 86, 0.45)');
    scrimGrad.addColorStop(0.82, 'rgba(255, 110, 88, 0.32)');
    scrimGrad.addColorStop(1, 'rgba(16, 6, 28, 0.84)');
    ctx.fillStyle = scrimGrad;
    ctx.fillRect(0, 0, width, height);
  }

  // 3. Glowing synthwave Vice sunset sun disc with horizontal heat-haze slices
  const sunRadius = Math.min(width, height) * 0.23;
  const sunCx = width * 0.5;
  const sunCy = height * 0.49;

  const haloGrad = ctx.createRadialGradient(
    sunCx,
    sunCy,
    sunRadius * 0.25,
    sunCx,
    sunCy,
    sunRadius * 2.1,
  );
  haloGrad.addColorStop(0, 'rgba(255, 224, 125, 0.55)');
  haloGrad.addColorStop(0.45, 'rgba(255, 79, 163, 0.26)');
  haloGrad.addColorStop(1, 'rgba(255, 79, 163, 0)');
  ctx.fillStyle = haloGrad;
  ctx.fillRect(0, 0, width, height);

  ctx.save();
  ctx.beginPath();
  ctx.arc(sunCx, sunCy, sunRadius, 0, Math.PI * 2);
  ctx.closePath();
  ctx.clip();

  const sunGrad = ctx.createLinearGradient(sunCx, sunCy - sunRadius, sunCx, sunCy + sunRadius);
  sunGrad.addColorStop(0, '#fff29c');
  sunGrad.addColorStop(0.42, secondaryAccent);
  sunGrad.addColorStop(0.82, primaryAccent);
  sunGrad.addColorStop(1, '#7c196e');
  ctx.fillStyle = sunGrad;
  ctx.fillRect(sunCx - sunRadius, sunCy - sunRadius, sunRadius * 2, sunRadius * 2);

  // Horizontal scan slices across lower half of sun
  ctx.fillStyle = 'rgba(28, 9, 44, 0.72)';
  for (let i = 0; i < 6; i++) {
    const sliceY = sunCy + sunRadius * (0.08 + i * 0.145);
    const sliceH = Math.max(1.5, (2.2 + i * 1.45) * s);
    ctx.fillRect(sunCx - sunRadius, sliceY, sunRadius * 2, sliceH);
  }
  ctx.restore();

  // 4. Coastal horizon reflection band
  const horizonY = height * 0.74;
  const waterGrad = ctx.createLinearGradient(0, horizonY, 0, height);
  waterGrad.addColorStop(0, 'rgba(20, 7, 36, 0.76)');
  waterGrad.addColorStop(0.5, 'rgba(34, 11, 56, 0.88)');
  waterGrad.addColorStop(1, 'rgba(12, 4, 22, 0.96)');
  ctx.fillStyle = waterGrad;
  ctx.fillRect(0, horizonY, width, height - horizonY);

  // Horizon shimmer lines
  ctx.fillStyle = 'rgba(255, 198, 108, 0.34)';
  for (let i = 0; i < 6; i++) {
    const shimmerW = sunRadius * (1.5 - i * 0.2) * (0.95 + 0.05 * Math.sin(localTimeSec * 2 + i));
    const shimmerY = horizonY + (8 + i * 18) * s;
    ctx.fillRect(sunCx - shimmerW / 2, shimmerY, shimmerW, Math.max(1.5, 2.4 * s));
  }

  // 5. Swaying Palm Silhouettes framing left & right edges
  const sway = Math.sin(localTimeSec * 1.35) * 0.055;
  drawPalmSilhouette(ctx, width * 0.075, height * 1.02, height * 0.64, 1, sway, '#11051d');
  drawPalmSilhouette(
    ctx,
    width * 0.145,
    height * 1.03,
    height * 0.42,
    1,
    sway * 0.8 + 0.03,
    'rgba(22, 8, 36, 0.82)',
  );
  drawPalmSilhouette(ctx, width * 0.925, height * 1.02, height * 0.66, -1, -sway, '#11051d');
  drawPalmSilhouette(
    ctx,
    width * 0.855,
    height * 1.03,
    height * 0.44,
    -1,
    -sway * 0.8 - 0.03,
    'rgba(22, 8, 36, 0.82)',
  );

  // 6. Typography block with kinetic intro reveal
  const textAlpha = Math.max(0.18, computeTitleOpacity(progress, 0.14, 0.9));
  const reveal = easeOutCubic(clamp01(progress * 3.2));
  const scaleBump = lerp(0.95, 1.02, progress);
  const centerY = height * 0.47;

  ctx.save();
  ctx.globalAlpha = textAlpha;
  ctx.translate(width * 0.5, centerY);
  ctx.scale(scaleBump, scaleBump);

  // Optional Eyebrow
  if (shot.eyebrow && shot.eyebrow.trim().length > 0) {
    const eyebrowText = shot.eyebrow.trim().toUpperCase();
    const eyebrowFontPx = Math.round(18 * s);
    ctx.font = `700 ${eyebrowFontPx}px "Segoe UI", "Montserrat", sans-serif`;
    ctx.textAlign = 'center';
    ctx.textBaseline = 'middle';
    ctx.shadowColor = cyanAccent;
    ctx.shadowBlur = 14 * s;
    ctx.fillStyle = cyanAccent;
    ctx.fillText(eyebrowText, 0, -82 * s);
    ctx.shadowBlur = 0;
  }

  // Bold Vice Display Title (multi-line safe)
  const titleLines = splitTitleLines(shot.title);
  const baseTitlePx = Math.round((titleLines.length > 1 ? 64 : 80) * s);
  const lineGap = baseTitlePx * 1.08;
  const startY = -((titleLines.length - 1) * lineGap) / 2;

  ctx.font = `italic 900 ${baseTitlePx}px "Impact", "Arial Black", "Segoe UI", sans-serif`;
  ctx.textAlign = 'center';
  ctx.textBaseline = 'middle';

  for (let i = 0; i < titleLines.length; i++) {
    const line = titleLines[i].toUpperCase();
    const ly = startY + i * lineGap;

    // Warm dark drop shadow + neon pink glow
    ctx.save();
    ctx.shadowColor = 'rgba(12, 2, 24, 0.88)';
    ctx.shadowBlur = 22 * s;
    ctx.shadowOffsetX = 4 * s;
    ctx.shadowOffsetY = 6 * s;
    ctx.lineWidth = Math.max(3, 6 * s);
    ctx.lineJoin = 'round';
    ctx.strokeStyle = '#1a0626';
    ctx.strokeText(line, 0, ly);
    ctx.restore();

    const titleGrad = ctx.createLinearGradient(0, ly - baseTitlePx * 0.5, 0, ly + baseTitlePx * 0.5);
    titleGrad.addColorStop(0, '#ffffff');
    titleGrad.addColorStop(0.45, '#ffe596');
    titleGrad.addColorStop(0.75, primaryAccent);
    titleGrad.addColorStop(1, '#ff77c4');

    ctx.save();
    ctx.shadowColor = primaryAccent;
    ctx.shadowBlur = 18 * s;
    ctx.fillStyle = titleGrad;
    ctx.fillText(line, 0, ly);
    ctx.restore();
  }

  // Animated neon divider bar
  const ruleW = width * 0.34 * Math.max(0.2, reveal);
  const ruleY = startY + titleLines.length * lineGap * 0.55 + 24 * s;
  const ruleGrad = ctx.createLinearGradient(-ruleW / 2, ruleY, ruleW / 2, ruleY);
  ruleGrad.addColorStop(0, 'rgba(0, 229, 255, 0)');
  ruleGrad.addColorStop(0.25, cyanAccent);
  ruleGrad.addColorStop(0.5, '#ffe07d');
  ruleGrad.addColorStop(0.75, primaryAccent);
  ruleGrad.addColorStop(1, 'rgba(255, 79, 163, 0)');
  ctx.fillStyle = ruleGrad;
  ctx.fillRect(-ruleW / 2, ruleY, ruleW, Math.max(2, 3.5 * s));

  // Optional Subtitle
  if (shot.subtitle && shot.subtitle.trim().length > 0) {
    const subPx = Math.round(23 * s);
    ctx.font = `700 ${subPx}px "Segoe UI", "Helvetica Neue", sans-serif`;
    ctx.textAlign = 'center';
    ctx.textBaseline = 'middle';
    ctx.shadowColor = 'rgba(0, 0, 0, 0.85)';
    ctx.shadowBlur = 10 * s;
    ctx.fillStyle = GTA_VICE_PALETTE.text;
    ctx.fillText(shot.subtitle.trim().toUpperCase(), 0, ruleY + 34 * s);
    ctx.shadowBlur = 0;
  }

  ctx.restore();

  // 7. Optional Badge pill (bottom-center)
  if (shot.badge && shot.badge.trim().length > 0) {
    const badgeText = shot.badge.trim().toUpperCase();
    const badgeFontPx = Math.round(15 * s);
    ctx.save();
    ctx.globalAlpha = textAlpha;
    ctx.font = `700 ${badgeFontPx}px "Consolas", "Segoe UI", monospace`;
    const textW = measureTextWidthSafe(ctx, badgeText, badgeFontPx);
    const pillW = textW + 34 * s;
    const pillH = 30 * s;
    const pillX = (width - pillW) / 2;
    const pillY = height * 0.84;

    drawRoundedRectPath(ctx, pillX, pillY, pillW, pillH, 6 * s);
    ctx.fillStyle = 'rgba(18, 6, 34, 0.78)';
    ctx.fill();
    ctx.lineWidth = Math.max(1.5, 2 * s);
    ctx.strokeStyle = primaryAccent;
    ctx.stroke();

    ctx.textAlign = 'center';
    ctx.textBaseline = 'middle';
    ctx.fillStyle = '#ffe07d';
    ctx.fillText(badgeText, width / 2, pillY + pillH / 2 + 0.5 * s);
    ctx.restore();
  }

  // 8. Subtle edge vignette
  const vigGrad = ctx.createRadialGradient(
    width * 0.5,
    height * 0.5,
    Math.min(width, height) * 0.34,
    width * 0.5,
    height * 0.5,
    Math.max(width, height) * 0.72,
  );
  vigGrad.addColorStop(0, 'rgba(0, 0, 0, 0)');
  vigGrad.addColorStop(1, 'rgba(8, 2, 16, 0.52)');
  ctx.fillStyle = vigGrad;
  ctx.fillRect(0, 0, width, height);

  ctx.restore();
}

function drawNavigationArrowIcon(
  ctx: Canvas2DContext,
  cx: number,
  cy: number,
  size: number,
  direction: NavDirection,
): void {
  const half = size * 0.42;
  ctx.save();
  ctx.strokeStyle = '#00e5ff';
  ctx.fillStyle = '#00e5ff';
  ctx.lineWidth = Math.max(2, size * 0.14);
  ctx.lineCap = 'round';
  ctx.lineJoin = 'round';

  ctx.beginPath();
  switch (direction) {
    case 'left': {
      ctx.moveTo(cx + half * 0.35, cy + half);
      ctx.lineTo(cx + half * 0.35, cy - half * 0.1);
      ctx.quadraticCurveTo(cx + half * 0.35, cy - half * 0.45, cx - half * 0.05, cy - half * 0.45);
      ctx.lineTo(cx - half * 0.65, cy - half * 0.45);
      ctx.stroke();

      ctx.beginPath();
      ctx.moveTo(cx - half * 0.95, cy - half * 0.45);
      ctx.lineTo(cx - half * 0.35, cy - half * 0.85);
      ctx.lineTo(cx - half * 0.35, cy - half * 0.05);
      ctx.closePath();
      ctx.fill();
      break;
    }
    case 'right': {
      ctx.moveTo(cx - half * 0.35, cy + half);
      ctx.lineTo(cx - half * 0.35, cy - half * 0.1);
      ctx.quadraticCurveTo(cx - half * 0.35, cy - half * 0.45, cx + half * 0.05, cy - half * 0.45);
      ctx.lineTo(cx + half * 0.65, cy - half * 0.45);
      ctx.stroke();

      ctx.beginPath();
      ctx.moveTo(cx + half * 0.95, cy - half * 0.45);
      ctx.lineTo(cx + half * 0.35, cy - half * 0.85);
      ctx.lineTo(cx + half * 0.35, cy - half * 0.05);
      ctx.closePath();
      ctx.fill();
      break;
    }
    case 'uturn': {
      const arcR = half * 0.42;
      ctx.moveTo(cx + arcR, cy + half * 0.9);
      ctx.lineTo(cx + arcR, cy - half * 0.15);
      ctx.arc(cx, cy - half * 0.15, arcR, 0, Math.PI, true);
      ctx.lineTo(cx - arcR, cy + half * 0.48);
      ctx.stroke();

      ctx.beginPath();
      ctx.moveTo(cx - arcR, cy + half * 0.92);
      ctx.lineTo(cx - arcR - half * 0.38, cy + half * 0.32);
      ctx.lineTo(cx - arcR + half * 0.38, cy + half * 0.32);
      ctx.closePath();
      ctx.fill();
      break;
    }
    case 'straight':
    default: {
      ctx.moveTo(cx, cy + half);
      ctx.lineTo(cx, cy - half * 0.42);
      ctx.stroke();

      ctx.beginPath();
      ctx.moveTo(cx, cy - half * 0.95);
      ctx.lineTo(cx - half * 0.46, cy - half * 0.28);
      ctx.lineTo(cx + half * 0.46, cy - half * 0.28);
      ctx.closePath();
      ctx.fill();
      break;
    }
  }
  ctx.restore();
}

function renderGtaMinimap(
  ctx: Canvas2DContext,
  x: number,
  y: number,
  mapW: number,
  mapH: number,
  s: number,
  globalTimeSec: number,
  speedMph: number | undefined,
  wantedStars: number,
  flashing: boolean,
  health: number,
  armor: number,
): void {
  const cornerR = 6 * s;
  const sirenWave = Math.sin(globalTimeSec * Math.PI * 5.2);

  ctx.save();

  // Outer frame + pursuit red/blue alert border when wanted
  drawRoundedRectPath(ctx, x - 3 * s, y - 3 * s, mapW + 6 * s, mapH + 6 * s, cornerR + 2 * s);
  ctx.fillStyle = 'rgba(8, 10, 18, 0.86)';
  ctx.fill();
  ctx.lineWidth = Math.max(1.5, 2 * s);
  if (wantedStars > 0 && flashing) {
    ctx.strokeStyle = sirenWave >= 0 ? 'rgba(255, 42, 85, 0.92)' : 'rgba(0, 180, 255, 0.92)';
  } else {
    ctx.strokeStyle = 'rgba(255, 255, 255, 0.26)';
  }
  ctx.stroke();

  // Clipped map interior
  ctx.save();
  drawRoundedRectPath(ctx, x, y, mapW, mapH, cornerR);
  ctx.clip();

  // Base dark asphalt + Vice coastal water strip on right edge
  ctx.fillStyle = '#181e2b';
  ctx.fillRect(x, y, mapW, mapH);

  const coastGrad = ctx.createLinearGradient(x + mapW * 0.72, y, x + mapW, y);
  coastGrad.addColorStop(0, 'rgba(11, 56, 92, 0)');
  coastGrad.addColorStop(0.35, 'rgba(12, 74, 118, 0.72)');
  coastGrad.addColorStop(1, 'rgba(0, 165, 207, 0.42)');
  ctx.fillStyle = coastGrad;
  ctx.fillRect(x + mapW * 0.72, y, mapW * 0.28, mapH);

  // Scrolling Vice City street grid & city blocks
  const scrollRate = speedMph !== undefined ? 26 + speedMph * 0.42 : 48;
  const gridStepY = 28 * s;
  const gridStepX = 36 * s;
  const scrollOffset = ((globalTimeSec * scrollRate * s) % gridStepY + gridStepY) % gridStepY;

  // City blocks
  ctx.fillStyle = '#252e40';
  for (let row = -1; row <= Math.ceil(mapH / gridStepY) + 1; row++) {
    const by = y + row * gridStepY + scrollOffset;
    for (let col = 0; col < Math.ceil((mapW * 0.78) / gridStepX); col++) {
      const bx = x + col * gridStepX + 6 * s;
      ctx.fillRect(bx, by + 5 * s, gridStepX - 10 * s, gridStepY - 9 * s);
    }
  }

  // Secondary streets
  ctx.strokeStyle = '#38465f';
  ctx.lineWidth = Math.max(1.5, 3 * s);
  for (let row = -1; row <= Math.ceil(mapH / gridStepY) + 1; row++) {
    const sy = y + row * gridStepY + scrollOffset;
    ctx.beginPath();
    ctx.moveTo(x, sy);
    ctx.lineTo(x + mapW * 0.82, sy);
    ctx.stroke();
  }
  for (let col = 0; col <= Math.ceil((mapW * 0.8) / gridStepX); col++) {
    const sx = x + col * gridStepX;
    ctx.beginPath();
    ctx.moveTo(sx, y);
    ctx.lineTo(sx, y + mapH);
    ctx.stroke();
  }

  // Vice Highway / Ocean Drive highlighted GPS magenta route
  const routeX = x + mapW * 0.48;
  ctx.strokeStyle = '#ff4fa3';
  ctx.lineWidth = Math.max(2.5, 4.5 * s);
  ctx.beginPath();
  ctx.moveTo(routeX, y + mapH);
  ctx.lineTo(routeX, y + mapH * 0.44);
  ctx.quadraticCurveTo(routeX, y + mapH * 0.25, routeX + 26 * s, y + mapH * 0.2);
  ctx.lineTo(x + mapW * 0.78, y + mapH * 0.16);
  ctx.stroke();

  // Pulsing police pursuit blips + radar flash wash when wanted
  if (wantedStars > 0) {
    if (flashing) {
      ctx.fillStyle =
        sirenWave >= 0 ? 'rgba(255, 42, 85, 0.16)' : 'rgba(0, 180, 255, 0.16)';
      ctx.fillRect(x, y, mapW, mapH);
    }

    const blipCount = Math.min(4, Math.max(1, wantedStars));
    for (let i = 0; i < blipCount; i++) {
      const orbitAngle = globalTimeSec * (1.2 + i * 0.35) + i * 1.9;
      const bx = x + mapW * (0.28 + ((i * 0.19) % 0.48)) + Math.cos(orbitAngle) * 14 * s;
      const by = y + mapH * (0.24 + ((i * 0.23) % 0.54)) + Math.sin(orbitAngle) * 10 * s;
      const isRedPhase = Math.sin(globalTimeSec * Math.PI * 6 + i * Math.PI) >= 0;
      const blipColor = isRedPhase ? '#ff2a55' : '#00b4ff';
      const pulseRadius = (6.5 + 3.5 * Math.abs(Math.sin(globalTimeSec * 5 + i))) * s;

      // Radar pulse halo
      ctx.beginPath();
      ctx.arc(bx, by, pulseRadius, 0, Math.PI * 2);
      ctx.fillStyle = isRedPhase ? 'rgba(255, 42, 85, 0.28)' : 'rgba(0, 180, 255, 0.28)';
      ctx.fill();

      // Core cruiser dot
      ctx.beginPath();
      ctx.arc(bx, by, Math.max(2.5, 3.6 * s), 0, Math.PI * 2);
      ctx.fillStyle = blipColor;
      ctx.fill();
      ctx.lineWidth = Math.max(1, 1.2 * s);
      ctx.strokeStyle = '#ffffff';
      ctx.stroke();
    }
  }

  // Player directional chevron arrow
  const playerX = routeX;
  const playerY = y + mapH * 0.72;
  const steerYaw = Math.sin(globalTimeSec * 2.1) * 0.08;
  ctx.save();
  ctx.translate(playerX, playerY);
  ctx.rotate(steerYaw);
  ctx.beginPath();
  ctx.moveTo(0, -10 * s);
  ctx.lineTo(7.5 * s, 8 * s);
  ctx.lineTo(0, 4 * s);
  ctx.lineTo(-7.5 * s, 8 * s);
  ctx.closePath();
  ctx.fillStyle = '#ffffff';
  ctx.fill();
  ctx.lineWidth = Math.max(1.2, 1.8 * s);
  ctx.strokeStyle = '#090b12';
  ctx.stroke();
  ctx.restore();

  // North indicator pill at top edge of minimap
  ctx.font = `700 ${Math.round(10 * s)}px "Segoe UI", sans-serif`;
  ctx.textAlign = 'center';
  ctx.textBaseline = 'middle';
  ctx.fillStyle = 'rgba(10, 12, 20, 0.85)';
  ctx.fillRect(x + mapW / 2 - 9 * s, y + 2 * s, 18 * s, 13 * s);
  ctx.fillStyle = '#ffe07d';
  ctx.fillText('N', x + mapW / 2, y + 8.5 * s);

  ctx.restore(); // end map clip

  // Health, Armor & Special bars docked cleanly beneath minimap
  const barY = y + mapH + 6 * s;
  const barH = 7.5 * s;
  const gap = 4 * s;
  const healthW = mapW * 0.49;
  const armorW = mapW * 0.25;
  const specialW = mapW - healthW - armorW - gap * 2;

  const drawStatBar = (bx: number, bw: number, ratio: number, fill: string, track: string): void => {
    ctx.fillStyle = track;
    ctx.fillRect(bx, barY, bw, barH);
    ctx.fillStyle = fill;
    ctx.fillRect(bx, barY, bw * clamp01(ratio), barH);
  };

  drawStatBar(x, healthW, health, '#38d97c', 'rgba(56, 217, 124, 0.24)');
  drawStatBar(x + healthW + gap, armorW, armor, '#38bdf8', 'rgba(56, 189, 248, 0.24)');
  drawStatBar(
    x + healthW + armorW + gap * 2,
    specialW,
    0.72 + 0.12 * Math.sin(globalTimeSec * 1.4),
    '#fbbf24',
    'rgba(251, 191, 36, 0.24)',
  );

  ctx.restore();
}

function renderGtaNavigationBanner(
  ctx: Canvas2DContext,
  x: number,
  minimapY: number,
  mapW: number,
  s: number,
  direction: NavDirection,
  distance: string | undefined,
  instruction: string | undefined,
): void {
  const bannerH = 44 * s;
  const bannerY = minimapY - bannerH - 8 * s;

  ctx.save();
  drawRoundedRectPath(ctx, x, bannerY, mapW, bannerH, 6 * s);
  ctx.fillStyle = 'rgba(11, 13, 24, 0.84)';
  ctx.fill();
  ctx.lineWidth = Math.max(1, 1.4 * s);
  ctx.strokeStyle = 'rgba(255, 79, 163, 0.65)';
  ctx.stroke();

  // Magenta left accent stripe
  ctx.fillStyle = '#ff4fa3';
  ctx.fillRect(x, bannerY + 4 * s, 3.5 * s, bannerH - 8 * s);

  // Direction arrow icon
  const iconBoxW = 38 * s;
  drawNavigationArrowIcon(ctx, x + iconBoxW * 0.56, bannerY + bannerH * 0.5, 24 * s, direction);

  // Distance + Instruction text
  const textX = x + iconBoxW + 8 * s;
  ctx.textAlign = 'left';
  ctx.textBaseline = 'middle';

  if (distance && instruction) {
    ctx.font = `800 ${Math.round(13 * s)}px "Segoe UI", sans-serif`;
    ctx.fillStyle = '#00e5ff';
    ctx.fillText(distance.trim().toUpperCase(), textX, bannerY + bannerH * 0.33);

    ctx.font = `700 ${Math.round(12 * s)}px "Segoe UI", sans-serif`;
    ctx.fillStyle = '#fff8f0';
    ctx.fillText(instruction.trim().toUpperCase(), textX, bannerY + bannerH * 0.7);
  } else {
    const singleLabel = (instruction ?? distance ?? direction).trim().toUpperCase();
    ctx.font = `700 ${Math.round(13 * s)}px "Segoe UI", sans-serif`;
    ctx.fillStyle = '#fff8f0';
    ctx.fillText(singleLabel, textX, bannerY + bannerH * 0.5);
  }

  ctx.restore();
}

function renderGtaWantedStars(
  ctx: Canvas2DContext,
  width: number,
  pad: number,
  s: number,
  wantedStars: number,
  flashing: boolean,
  globalTimeSec: number,
): void {
  if (wantedStars <= 0) {
    return;
  }

  const slotCount = wantedStars > 5 ? 6 : 5;
  const starR = 13.5 * s;
  const innerR = starR * 0.45;
  const spacing = 32 * s;
  const totalW = (slotCount - 1) * spacing + starR * 2;
  const startX = width - pad - totalW + starR;
  const cy = pad + starR + 4 * s;

  const flashWave = Math.sin(globalTimeSec * Math.PI * 5.2);
  const isRed = flashWave >= 0;
  const pulseAlpha = flashing ? 0.72 + 0.28 * Math.abs(flashWave) : 1;

  ctx.save();

  for (let i = 0; i < slotCount; i++) {
    const cx = startX + i * spacing;
    const isActive = i < wantedStars;

    drawStarPath(ctx, cx, cy, starR, innerR, 5);
    if (isActive) {
      ctx.save();
      ctx.globalAlpha = pulseAlpha;
      ctx.shadowColor = flashing ? (isRed ? '#ff2a55' : '#00b4ff') : 'rgba(0, 0, 0, 0.8)';
      ctx.shadowBlur = flashing ? 16 * s : 6 * s;
      ctx.fillStyle = flashing
        ? isRed
          ? '#fff1f4'
          : '#ecfaff'
        : '#ffffff';
      ctx.fill();
      ctx.lineWidth = Math.max(1.2, 1.8 * s);
      ctx.strokeStyle = flashing ? (isRed ? '#ff2a55' : '#00b4ff') : '#14141c';
      ctx.stroke();
      ctx.restore();
    } else {
      ctx.fillStyle = 'rgba(15, 18, 28, 0.45)';
      ctx.fill();
      ctx.lineWidth = Math.max(1, 1.3 * s);
      ctx.strokeStyle = 'rgba(255, 255, 255, 0.28)';
      ctx.stroke();
    }
  }

  // Subtle pursuit status sub-label beneath stars
  if (flashing) {
    const tagY = cy + starR + 13 * s;
    ctx.font = `800 ${Math.round(10.5 * s)}px "Consolas", "Segoe UI", monospace`;
    ctx.textAlign = 'right';
    ctx.textBaseline = 'middle';
    ctx.fillStyle = isRed ? '#ff4d6d' : '#38d2ff';
    ctx.fillText('VCPD PURSUIT', width - pad, tagY);
  }

  ctx.restore();
}

function renderGtaCornerBadge(
  ctx: Canvas2DContext,
  pad: number,
  s: number,
  badgeText: string,
  globalTimeSec: number,
): void {
  const label = badgeText.trim().toUpperCase();
  if (label.length === 0) {
    return;
  }

  const fontPx = Math.round(13 * s);
  ctx.save();
  ctx.font = `700 ${fontPx}px "Consolas", "Segoe UI", monospace`;
  const textW = measureTextWidthSafe(ctx, label, fontPx);
  const pillW = textW + 36 * s;
  const pillH = 28 * s;

  drawRoundedRectPath(ctx, pad, pad, pillW, pillH, 6 * s);
  ctx.fillStyle = 'rgba(14, 10, 26, 0.78)';
  ctx.fill();

  const borderGrad = ctx.createLinearGradient(pad, pad, pad + pillW, pad);
  borderGrad.addColorStop(0, '#ff4fa3');
  borderGrad.addColorStop(1, '#00e5ff');
  ctx.lineWidth = Math.max(1.2, 1.8 * s);
  ctx.strokeStyle = borderGrad;
  ctx.stroke();

  // Pulsing live dot
  const dotPulse = 0.55 + 0.45 * Math.sin(globalTimeSec * 4.2);
  ctx.beginPath();
  ctx.arc(pad + 13 * s, pad + pillH / 2, 3.6 * s, 0, Math.PI * 2);
  ctx.fillStyle = `rgba(255, 79, 163, ${dotPulse.toFixed(2)})`;
  ctx.fill();

  ctx.textAlign = 'left';
  ctx.textBaseline = 'middle';
  ctx.fillStyle = '#fff8f0';
  ctx.fillText(label, pad + 24 * s, pad + pillH / 2 + 0.5 * s);
  ctx.restore();
}

function renderGtaSpeedometer(
  ctx: Canvas2DContext,
  width: number,
  height: number,
  pad: number,
  s: number,
  speedMph: number,
): number {
  const safeSpeed = Math.max(0, finiteOr(speedMph, 0));
  const roundedSpeed = Math.round(safeSpeed);
  const ratio = clamp01(safeSpeed / 180);
  const gear = Math.min(6, Math.max(1, Math.floor(safeSpeed / 28) + 1));

  const clusterW = 148 * s;
  const clusterH = 74 * s;
  const x = width - pad - clusterW;
  const y = height - pad - clusterH;

  ctx.save();
  drawRoundedRectPath(ctx, x, y, clusterW, clusterH, 8 * s);
  ctx.fillStyle = 'rgba(12, 11, 22, 0.76)';
  ctx.fill();
  ctx.lineWidth = Math.max(1, 1.4 * s);
  ctx.strokeStyle = 'rgba(255, 255, 255, 0.16)';
  ctx.stroke();

  // Swept RPM / speed gauge arc on left side of cluster
  const arcCx = x + 36 * s;
  const arcCy = y + 42 * s;
  const arcR = 23 * s;
  const startAngle = Math.PI * 0.78;
  const endAngle = Math.PI * 2.22;

  ctx.beginPath();
  ctx.arc(arcCx, arcCy, arcR, startAngle, endAngle);
  ctx.lineWidth = Math.max(3, 5 * s);
  ctx.lineCap = 'round';
  ctx.strokeStyle = 'rgba(255, 255, 255, 0.18)';
  ctx.stroke();

  if (ratio > 0) {
    const activeEnd = lerp(startAngle, endAngle, ratio);
    const arcGrad = ctx.createLinearGradient(arcCx - arcR, arcCy, arcCx + arcR, arcCy);
    arcGrad.addColorStop(0, '#00e5ff');
    arcGrad.addColorStop(0.6, '#ffe07d');
    arcGrad.addColorStop(1, '#ff2a55');
    ctx.beginPath();
    ctx.arc(arcCx, arcCy, arcR, startAngle, activeEnd);
    ctx.strokeStyle = arcGrad;
    ctx.stroke();
  }

  // Gear indicator inside arc
  ctx.font = `800 ${Math.round(13 * s)}px "Consolas", monospace`;
  ctx.textAlign = 'center';
  ctx.textBaseline = 'middle';
  ctx.fillStyle = '#ffe07d';
  ctx.fillText(`G${gear}`, arcCx, arcCy + 1 * s);

  // Digital MPH readout
  ctx.font = `italic 900 ${Math.round(34 * s)}px "Segoe UI", "Arial Black", sans-serif`;
  ctx.textAlign = 'right';
  ctx.textBaseline = 'middle';
  ctx.fillStyle = safeSpeed >= 125 ? '#ff7ab8' : '#fff8f0';
  ctx.fillText(String(roundedSpeed), x + clusterW - 14 * s, y + 32 * s);

  ctx.font = `700 ${Math.round(11 * s)}px "Consolas", sans-serif`;
  ctx.fillStyle = '#00e5ff';
  ctx.fillText('MPH', x + clusterW - 14 * s, y + 57 * s);

  ctx.restore();
  return y;
}

function renderGtaLocationBanner(
  ctx: Canvas2DContext,
  width: number,
  bottomAnchorY: number,
  pad: number,
  s: number,
  locationLabel: string,
): void {
  const label = locationLabel.trim().toUpperCase();
  if (label.length === 0) {
    return;
  }

  const fontPx = Math.round(18 * s);
  const y = bottomAnchorY - 22 * s;
  ctx.save();
  ctx.font = `italic 800 ${fontPx}px "Segoe UI", "Impact", sans-serif`;
  const textW = measureTextWidthSafe(ctx, label, fontPx);
  ctx.textAlign = 'right';
  ctx.textBaseline = 'bottom';
  ctx.shadowColor = 'rgba(0, 0, 0, 0.9)';
  ctx.shadowBlur = 10 * s;
  ctx.fillStyle = '#fff8f0';
  ctx.fillText(label, width - pad, y);
  ctx.shadowBlur = 0;

  // Vice sunset accent underline
  const barW = Math.min(width * 0.34, Math.max(96 * s, textW));
  const barGrad = ctx.createLinearGradient(width - pad - barW, y, width - pad, y);
  barGrad.addColorStop(0, 'rgba(255, 79, 163, 0)');
  barGrad.addColorStop(0.4, '#ff4fa3');
  barGrad.addColorStop(1, '#ffe07d');
  ctx.fillStyle = barGrad;
  ctx.fillRect(width - pad - barW, y + 4 * s, barW, Math.max(2, 2.5 * s));
  ctx.restore();
}

function renderGtaObjectiveBar(
  ctx: Canvas2DContext,
  width: number,
  height: number,
  pad: number,
  s: number,
  objectiveText: string,
): void {
  const text = objectiveText.trim().toUpperCase();
  if (text.length === 0) {
    return;
  }

  const fontPx = Math.round(15 * s);
  ctx.save();
  ctx.font = `700 ${fontPx}px "Segoe UI", sans-serif`;
  const textW = measureTextWidthSafe(ctx, text, fontPx);
  const boxW = Math.min(width * 0.46, textW + 34 * s);
  const boxH = 28 * s;
  const x = (width - boxW) / 2;
  const y = height - pad - boxH - 4 * s;

  drawRoundedRectPath(ctx, x, y, boxW, boxH, 4 * s);
  ctx.fillStyle = 'rgba(10, 10, 18, 0.72)';
  ctx.fill();

  setLineDashSafe(ctx, []);
  ctx.textAlign = 'center';
  ctx.textBaseline = 'middle';
  ctx.fillStyle = '#ffe07d';
  ctx.fillText(text, width / 2, y + boxH / 2 + 0.5 * s);
  ctx.restore();
}

function renderViceHud(context: HudRenderContext): void {
  const { ctx, width, height, hud } = context;
  if (width <= 0 || height <= 0 || !hud.enabled || hud.style === 'none') {
    return;
  }

  const gtaHud = hud as GtaHudConfig;
  const globalTimeSec = finiteOr(context.globalTimeSec, 0);
  const shotProgress = clamp01(finiteOr(context.shotProgress, 0));
  const s = height / 720;
  const pad = 26 * s;

  const wantedStars = clamp(Math.round(finiteOr(hud.wantedStars, 0)), 0, 6);
  const wantedFlashing = gtaHud.wantedFlashing ?? wantedStars > 0;
  const health = clamp01(finiteOr(hud.health, 0.92));
  const armor = clamp01(finiteOr(hud.armor, 0.78));

  let resolvedSpeedMph: number | undefined;
  if (gtaHud.speedMph !== undefined && Number.isFinite(gtaHud.speedMph)) {
    resolvedSpeedMph = gtaHud.speedMph;
  } else if (hud.speedStartMph !== undefined || hud.speedEndMph !== undefined) {
    const startSpeed = finiteOr(hud.speedStartMph, finiteOr(hud.speedEndMph, 0));
    const endSpeed = finiteOr(hud.speedEndMph, startSpeed);
    resolvedSpeedMph = lerp(startSpeed, endSpeed, shotProgress);
  }

  ctx.save();

  // 1. Animated scrolling street minimap + health/armor bars (bottom-left)
  const mapW = 228 * s;
  const mapH = 128 * s;
  const barsBlockH = 14 * s;
  const mapY = height - pad - mapH - barsBlockH;
  renderGtaMinimap(
    ctx,
    pad,
    mapY,
    mapW,
    mapH,
    s,
    globalTimeSec,
    resolvedSpeedMph,
    wantedStars,
    wantedFlashing,
    health,
    armor,
  );

  // 2. Directional navigation banner (attached above minimap when configured)
  if (
    (gtaHud.navInstruction && gtaHud.navInstruction.trim().length > 0) ||
    (gtaHud.navDistance && gtaHud.navDistance.trim().length > 0) ||
    gtaHud.navDirection !== undefined
  ) {
    renderGtaNavigationBanner(
      ctx,
      pad,
      mapY,
      mapW,
      s,
      gtaHud.navDirection ?? 'straight',
      gtaHud.navDistance,
      gtaHud.navInstruction,
    );
  }

  // 3. Top-right 1..5 (up to 6) flashing wanted stars
  renderGtaWantedStars(ctx, width, pad, s, wantedStars, wantedFlashing, globalTimeSec);

  // 4. Top-left sleek corner badge
  const cornerBadgeText = gtaHud.cornerBadge ?? hud.badgeText;
  if (cornerBadgeText && cornerBadgeText.trim().length > 0) {
    renderGtaCornerBadge(ctx, pad, s, cornerBadgeText, globalTimeSec);
  }

  // 5. Bottom-right speedometer cluster
  let locationAnchorY = height - pad;
  if (resolvedSpeedMph !== undefined) {
    locationAnchorY = renderGtaSpeedometer(ctx, width, height, pad, s, resolvedSpeedMph);
  }

  // 6. Bottom-right street / district banner
  if (hud.locationLabel && hud.locationLabel.trim().length > 0) {
    renderGtaLocationBanner(ctx, width, locationAnchorY, pad, s, hud.locationLabel);
  }

  // 7. Bottom-center mission objective text
  if (hud.objectiveText && hud.objectiveText.trim().length > 0) {
    renderGtaObjectiveBar(ctx, width, height, pad, s, hud.objectiveText);
  }

  ctx.restore();
}

export const gtaViceTheme: ThemePlugin = {
  id: 'gta-vice',
  name: 'GTA VI — Vice Sunset',
  description:
    'Flagship golden-hour Vice City palette, neon sunset palm title cards, siren light-leak defaults, and crisp 3rd-person gameplay HUD.',
  palette: GTA_VICE_PALETTE,
  defaultVfx: GTA_VICE_DEFAULT_VFX,
  colorFilterCss: GTA_VICE_COLOR_FILTER_CSS,
  renderTitleCard: renderViceTitleCard,
  renderHud: renderViceHud,
};
