import type {
  Canvas2DContext,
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
import type { GtaHudConfig, NavDirection } from './gtaVice.js';

export const GTA_PHOTOREAL_PALETTE: Readonly<ThemePalette> = {
  primary: '#f4f6f8',
  secondary: '#9aa4b2',
  accent: '#e2b857',
  background: '#0b0d10',
  text: '#f5f7fa',
  subtitleText: '#f4f6f8',
};

const GTA_PHOTOREAL_COLOR_FILTER_CSS = 'none';

const GTA_PHOTOREAL_DEFAULT_VFX: Readonly<VfxConfig> = {
  bloom: 0,
  grain: 0.02,
  vignette: 0.06,
  chromaticAberrationPx: 0,
  sirenLightLeak: 0,
  letterboxRatio: 0,
  casSharpen: 0.25,
  colorFilterCss: GTA_PHOTOREAL_COLOR_FILTER_CSS,
};

function renderPhotorealTitleCard(context: TitleCardRenderContext): void {
  const { ctx, width, height, shot, backgroundImage } = context;
  if (width <= 0 || height <= 0) {
    return;
  }

  const progress = clamp01(finiteOr(context.progress, 0.5));
  const s = height / 720;

  const bgColor = shot.backgroundColor ?? GTA_PHOTOREAL_PALETTE.background;
  const accentColor = shot.accentColor ?? GTA_PHOTOREAL_PALETTE.accent;

  ctx.save();

  // 1. Neutral matte obsidian backdrop (zero synthetic color cast)
  const bgGrad = ctx.createLinearGradient(0, 0, 0, height);
  bgGrad.addColorStop(0, bgColor);
  bgGrad.addColorStop(0.52, '#13171d');
  bgGrad.addColorStop(1, '#090b0e');
  ctx.fillStyle = bgGrad;
  ctx.fillRect(0, 0, width, height);

  // 2. Optional photorealistic still/footage backdrop under clean neutral dark scrim
  if (backgroundImage) {
    drawCoverBackgroundImage(ctx, backgroundImage, width, height, 0.68);
    const scrimGrad = ctx.createLinearGradient(0, 0, 0, height);
    scrimGrad.addColorStop(0, 'rgba(8, 10, 14, 0.48)');
    scrimGrad.addColorStop(0.5, 'rgba(8, 10, 14, 0.34)');
    scrimGrad.addColorStop(1, 'rgba(8, 10, 14, 0.68)');
    ctx.fillStyle = scrimGrad;
    ctx.fillRect(0, 0, width, height);
  } else {
    const radialGrad = ctx.createRadialGradient(
      width * 0.5,
      height * 0.48,
      Math.min(width, height) * 0.08,
      width * 0.5,
      height * 0.48,
      Math.max(width, height) * 0.68,
    );
    radialGrad.addColorStop(0, 'rgba(244, 246, 248, 0.05)');
    radialGrad.addColorStop(1, 'rgba(4, 6, 9, 0.46)');
    ctx.fillStyle = radialGrad;
    ctx.fillRect(0, 0, width, height);
  }

  // Subtle architectural framing hairlines
  const framePad = 28 * s;
  ctx.strokeStyle = 'rgba(255, 255, 255, 0.09)';
  ctx.lineWidth = Math.max(1, 1 * s);
  ctx.strokeRect(framePad, framePad, width - framePad * 2, height - framePad * 2);

  // 3. Minimalist dark-glass floating centerpiece card
  const textAlpha = Math.max(0.16, computeTitleOpacity(progress, 0.14, 0.88));
  const reveal = easeOutCubic(clamp01(progress * 2.8));
  const driftY = lerp(8 * s, -3 * s, progress);

  const titleLines = splitTitleLines(shot.title);
  const baseTitlePx = Math.round((titleLines.length > 1 ? 52 : 64) * s);
  const lineGap = baseTitlePx * 1.14;
  const hasEyebrow = Boolean(shot.eyebrow && shot.eyebrow.trim().length > 0);
  const hasSubtitle = Boolean(shot.subtitle && shot.subtitle.trim().length > 0);

  ctx.save();
  ctx.globalAlpha = textAlpha;
  ctx.translate(width * 0.5, height * 0.48 + driftY);

  // Measure widest title line to proportion the dark-glass card cleanly
  ctx.font = `800 ${baseTitlePx}px "Segoe UI", "Helvetica Neue", "Arial", sans-serif`;
  let maxTextW = 0;
  for (const line of titleLines) {
    maxTextW = Math.max(maxTextW, measureTextWidthSafe(ctx, line.toUpperCase(), baseTitlePx));
  }
  if (hasSubtitle && shot.subtitle) {
    const subPx = Math.round(20 * s);
    ctx.font = `500 ${subPx}px "Segoe UI", "Helvetica Neue", sans-serif`;
    maxTextW = Math.max(maxTextW, measureTextWidthSafe(ctx, shot.subtitle.trim(), subPx));
  }

  const cardW = Math.min(width * 0.82, Math.max(460 * s, maxTextW + 108 * s));
  const contentBlockH =
    titleLines.length * lineGap +
    (hasEyebrow ? 38 * s : 0) +
    (hasSubtitle ? 44 * s : 0) +
    52 * s;
  const cardH = Math.min(height * 0.62, Math.max(196 * s, contentBlockH));
  const cardX = -cardW / 2;
  const cardY = -cardH / 2;

  // Frosted matte dark-glass surface
  ctx.save();
  ctx.shadowColor = 'rgba(0, 0, 0, 0.55)';
  ctx.shadowBlur = 28 * s;
  ctx.shadowOffsetY = 12 * s;
  drawRoundedRectPath(ctx, cardX, cardY, cardW, cardH, 10 * s);
  ctx.fillStyle = 'rgba(10, 12, 16, 0.74)';
  ctx.fill();
  ctx.restore();

  // Crisp neutral glass border & subtle top specular hairline
  drawRoundedRectPath(ctx, cardX, cardY, cardW, cardH, 10 * s);
  ctx.lineWidth = Math.max(1, 1.25 * s);
  ctx.strokeStyle = 'rgba(255, 255, 255, 0.16)';
  ctx.stroke();

  ctx.fillStyle = 'rgba(255, 255, 255, 0.14)';
  ctx.fillRect(cardX + 18 * s, cardY + 1 * s, cardW - 36 * s, Math.max(1, 1 * s));

  const titleStartY =
    -((titleLines.length - 1) * lineGap) / 2 - (hasSubtitle ? 12 * s : 0) + (hasEyebrow ? 10 * s : 0);

  // Optional Eyebrow
  if (hasEyebrow && shot.eyebrow) {
    const eyebrowText = shot.eyebrow.trim().toUpperCase();
    const eyebrowPx = Math.round(13 * s);
    ctx.font = `700 ${eyebrowPx}px "Consolas", "Segoe UI", monospace`;
    ctx.textAlign = 'center';
    ctx.textBaseline = 'middle';
    ctx.fillStyle = accentColor;
    ctx.fillText(eyebrowText, 0, titleStartY - baseTitlePx * 0.72 - 12 * s);
  }

  // Crisp Daylight-White Display Title (zero neon bloom)
  ctx.font = `800 ${baseTitlePx}px "Segoe UI", "Helvetica Neue", "Arial", sans-serif`;
  ctx.textAlign = 'center';
  ctx.textBaseline = 'middle';

  for (let i = 0; i < titleLines.length; i++) {
    const line = titleLines[i].toUpperCase();
    const ly = titleStartY + i * lineGap;
    ctx.save();
    ctx.shadowColor = 'rgba(0, 0, 0, 0.65)';
    ctx.shadowBlur = 10 * s;
    ctx.shadowOffsetY = 3 * s;
    ctx.fillStyle = GTA_PHOTOREAL_PALETTE.text;
    ctx.fillText(line, 0, ly);
    ctx.restore();
  }

  // Minimalist hairline divider rule
  const ruleY = titleStartY + (titleLines.length - 0.5) * lineGap + 12 * s;
  const ruleW = Math.min(cardW * 0.44, 220 * s) * Math.max(0.2, reveal);
  const ruleGrad = ctx.createLinearGradient(-ruleW / 2, ruleY, ruleW / 2, ruleY);
  ruleGrad.addColorStop(0, 'rgba(255, 255, 255, 0)');
  ruleGrad.addColorStop(0.25, 'rgba(255, 255, 255, 0.55)');
  ruleGrad.addColorStop(0.5, accentColor);
  ruleGrad.addColorStop(0.75, 'rgba(255, 255, 255, 0.55)');
  ruleGrad.addColorStop(1, 'rgba(255, 255, 255, 0)');
  ctx.fillStyle = ruleGrad;
  ctx.fillRect(-ruleW / 2, ruleY, ruleW, Math.max(1.5, 2 * s));

  // Optional Subtitle
  if (hasSubtitle && shot.subtitle) {
    const subPx = Math.round(20 * s);
    ctx.font = `500 ${subPx}px "Segoe UI", "Helvetica Neue", sans-serif`;
    ctx.textAlign = 'center';
    ctx.textBaseline = 'middle';
    ctx.fillStyle = '#d5dce4';
    ctx.fillText(shot.subtitle.trim(), 0, ruleY + 28 * s);
  }

  ctx.restore();

  // 4. Optional minimalist dark-glass badge pill (bottom-center)
  if (shot.badge && shot.badge.trim().length > 0) {
    const badgeText = shot.badge.trim().toUpperCase();
    const badgeFontPx = Math.round(13.5 * s);
    ctx.save();
    ctx.globalAlpha = textAlpha;
    ctx.font = `700 ${badgeFontPx}px "Consolas", "Segoe UI", monospace`;
    const textW = measureTextWidthSafe(ctx, badgeText, badgeFontPx);
    const pillW = textW + 34 * s;
    const pillH = 28 * s;
    const pillX = (width - pillW) / 2;
    const pillY = height * 0.84;

    drawRoundedRectPath(ctx, pillX, pillY, pillW, pillH, 6 * s);
    ctx.fillStyle = 'rgba(10, 12, 16, 0.8)';
    ctx.fill();
    ctx.lineWidth = Math.max(1, 1.25 * s);
    ctx.strokeStyle = 'rgba(255, 255, 255, 0.22)';
    ctx.stroke();

    ctx.textAlign = 'center';
    ctx.textBaseline = 'middle';
    ctx.fillStyle = GTA_PHOTOREAL_PALETTE.primary;
    ctx.fillText(badgeText, width / 2, pillY + pillH / 2 + 0.5 * s);
    ctx.restore();
  }

  // 5. Minimal optical edge vignette
  const vigGrad = ctx.createRadialGradient(
    width * 0.5,
    height * 0.5,
    Math.min(width, height) * 0.38,
    width * 0.5,
    height * 0.5,
    Math.max(width, height) * 0.74,
  );
  vigGrad.addColorStop(0, 'rgba(0, 0, 0, 0)');
  vigGrad.addColorStop(1, 'rgba(4, 6, 9, 0.34)');
  ctx.fillStyle = vigGrad;
  ctx.fillRect(0, 0, width, height);

  ctx.restore();
}

function drawPhotorealNavArrowIcon(
  ctx: Canvas2DContext,
  cx: number,
  cy: number,
  size: number,
  direction: NavDirection,
): void {
  const half = size * 0.42;
  ctx.save();
  ctx.strokeStyle = '#f4f6f8';
  ctx.fillStyle = '#f4f6f8';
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

function renderPhotorealMinimap(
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

  // Outer matte dark-glass frame + pursuit alert border only when wanted
  drawRoundedRectPath(ctx, x - 3 * s, y - 3 * s, mapW + 6 * s, mapH + 6 * s, cornerR + 2 * s);
  ctx.fillStyle = 'rgba(10, 12, 16, 0.84)';
  ctx.fill();
  ctx.lineWidth = Math.max(1.2, 1.6 * s);
  if (wantedStars > 0 && flashing) {
    ctx.strokeStyle = sirenWave >= 0 ? 'rgba(239, 68, 68, 0.88)' : 'rgba(59, 130, 246, 0.88)';
  } else {
    ctx.strokeStyle = 'rgba(255, 255, 255, 0.22)';
  }
  ctx.stroke();

  // Clipped map interior
  ctx.save();
  drawRoundedRectPath(ctx, x, y, mapW, mapH, cornerR);
  ctx.clip();

  // Neutral dark charcoal asphalt + muted Atlantic coastal strip on right edge
  ctx.fillStyle = '#181c22';
  ctx.fillRect(x, y, mapW, mapH);

  const coastGrad = ctx.createLinearGradient(x + mapW * 0.72, y, x + mapW, y);
  coastGrad.addColorStop(0, 'rgba(24, 48, 68, 0)');
  coastGrad.addColorStop(0.4, 'rgba(24, 52, 74, 0.62)');
  coastGrad.addColorStop(1, 'rgba(38, 78, 106, 0.48)');
  ctx.fillStyle = coastGrad;
  ctx.fillRect(x + mapW * 0.72, y, mapW * 0.28, mapH);

  // Scrolling city street grid (natural walking cadence when on-foot, faster when driving)
  const scrollRate = speedMph !== undefined ? 26 + speedMph * 0.42 : 14;
  const gridStepY = 28 * s;
  const gridStepX = 36 * s;
  const scrollOffset = ((globalTimeSec * scrollRate * s) % gridStepY + gridStepY) % gridStepY;

  // Muted matte city blocks
  ctx.fillStyle = '#252b34';
  for (let row = -1; row <= Math.ceil(mapH / gridStepY) + 1; row++) {
    const by = y + row * gridStepY + scrollOffset;
    for (let col = 0; col < Math.ceil((mapW * 0.78) / gridStepX); col++) {
      const bx = x + col * gridStepX + 6 * s;
      ctx.fillRect(bx, by + 5 * s, gridStepX - 10 * s, gridStepY - 9 * s);
    }
  }

  // Secondary streets
  ctx.strokeStyle = '#3a424f';
  ctx.lineWidth = Math.max(1.5, 2.8 * s);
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

  // Highlighted GPS waypoint route in understated matte gold
  const routeX = x + mapW * 0.48;
  ctx.strokeStyle = '#e2b857';
  ctx.lineWidth = Math.max(2.2, 4 * s);
  ctx.beginPath();
  ctx.moveTo(routeX, y + mapH);
  ctx.lineTo(routeX, y + mapH * 0.44);
  ctx.quadraticCurveTo(routeX, y + mapH * 0.25, routeX + 26 * s, y + mapH * 0.2);
  ctx.lineTo(x + mapW * 0.78, y + mapH * 0.16);
  ctx.stroke();

  // Police pursuit blips + subtle radar wash strictly when wantedStars > 0
  if (wantedStars > 0) {
    if (flashing) {
      ctx.fillStyle =
        sirenWave >= 0 ? 'rgba(239, 68, 68, 0.14)' : 'rgba(59, 130, 246, 0.14)';
      ctx.fillRect(x, y, mapW, mapH);
    }

    const blipCount = Math.min(4, Math.max(1, wantedStars));
    for (let i = 0; i < blipCount; i++) {
      const orbitAngle = globalTimeSec * (1.2 + i * 0.35) + i * 1.9;
      const bx = x + mapW * (0.28 + ((i * 0.19) % 0.48)) + Math.cos(orbitAngle) * 14 * s;
      const by = y + mapH * (0.24 + ((i * 0.23) % 0.54)) + Math.sin(orbitAngle) * 10 * s;
      const isRedPhase = Math.sin(globalTimeSec * Math.PI * 6 + i * Math.PI) >= 0;
      const blipColor = isRedPhase ? '#ef4444' : '#3b82f6';
      const pulseRadius = (6.2 + 3.2 * Math.abs(Math.sin(globalTimeSec * 5 + i))) * s;

      ctx.beginPath();
      ctx.arc(bx, by, pulseRadius, 0, Math.PI * 2);
      ctx.fillStyle = isRedPhase ? 'rgba(239, 68, 68, 0.26)' : 'rgba(59, 130, 246, 0.26)';
      ctx.fill();

      ctx.beginPath();
      ctx.arc(bx, by, Math.max(2.5, 3.5 * s), 0, Math.PI * 2);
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
  const steerYaw = Math.sin(globalTimeSec * (speedMph !== undefined ? 2.1 : 1.1)) * 0.05;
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
  ctx.strokeStyle = '#0b0d10';
  ctx.stroke();
  ctx.restore();

  // North indicator pill at top edge of minimap
  ctx.font = `700 ${Math.round(10 * s)}px "Segoe UI", sans-serif`;
  ctx.textAlign = 'center';
  ctx.textBaseline = 'middle';
  ctx.fillStyle = 'rgba(10, 12, 16, 0.88)';
  ctx.fillRect(x + mapW / 2 - 9 * s, y + 2 * s, 18 * s, 13 * s);
  ctx.fillStyle = '#f4f6f8';
  ctx.fillText('N', x + mapW / 2, y + 8.5 * s);

  ctx.restore(); // end map clip

  // Health, Armor & Special bars docked cleanly in a matte dark-glass tray beneath minimap
  const barY = y + mapH + 6 * s;
  const barH = 7.5 * s;
  const gap = 4 * s;
  const healthW = mapW * 0.49;
  const armorW = mapW * 0.25;
  const specialW = mapW - healthW - armorW - gap * 2;

  ctx.fillStyle = 'rgba(10, 12, 16, 0.72)';
  ctx.fillRect(x - 2 * s, barY - 2 * s, mapW + 4 * s, barH + 4 * s);

  const drawStatBar = (bx: number, bw: number, ratio: number, fill: string, track: string): void => {
    ctx.fillStyle = track;
    ctx.fillRect(bx, barY, bw, barH);
    ctx.fillStyle = fill;
    ctx.fillRect(bx, barY, bw * clamp01(ratio), barH);
  };

  drawStatBar(x, healthW, health, '#4ade80', 'rgba(74, 222, 128, 0.22)');
  drawStatBar(x + healthW + gap, armorW, armor, '#60a5fa', 'rgba(96, 165, 250, 0.22)');
  drawStatBar(
    x + healthW + armorW + gap * 2,
    specialW,
    0.76 + 0.08 * Math.sin(globalTimeSec * 1.2),
    '#e2b857',
    'rgba(226, 184, 87, 0.22)',
  );

  ctx.restore();
}

function renderPhotorealNavigationBanner(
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
  ctx.fillStyle = 'rgba(10, 12, 16, 0.82)';
  ctx.fill();
  ctx.lineWidth = Math.max(1, 1.25 * s);
  ctx.strokeStyle = 'rgba(255, 255, 255, 0.2)';
  ctx.stroke();

  // Matte gold left accent stripe
  ctx.fillStyle = '#e2b857';
  ctx.fillRect(x, bannerY + 5 * s, 3 * s, bannerH - 10 * s);

  // Direction arrow icon
  const iconBoxW = 38 * s;
  drawPhotorealNavArrowIcon(ctx, x + iconBoxW * 0.56, bannerY + bannerH * 0.5, 24 * s, direction);

  // Distance + Instruction text
  const textX = x + iconBoxW + 8 * s;
  ctx.textAlign = 'left';
  ctx.textBaseline = 'middle';

  if (distance && instruction) {
    ctx.font = `800 ${Math.round(13 * s)}px "Segoe UI", sans-serif`;
    ctx.fillStyle = '#e2b857';
    ctx.fillText(distance.trim().toUpperCase(), textX, bannerY + bannerH * 0.33);

    ctx.font = `700 ${Math.round(12 * s)}px "Segoe UI", sans-serif`;
    ctx.fillStyle = '#f4f6f8';
    ctx.fillText(instruction.trim().toUpperCase(), textX, bannerY + bannerH * 0.7);
  } else {
    const singleLabel = (instruction ?? distance ?? direction).trim().toUpperCase();
    ctx.font = `700 ${Math.round(13 * s)}px "Segoe UI", sans-serif`;
    ctx.fillStyle = '#f4f6f8';
    ctx.fillText(singleLabel, textX, bannerY + bannerH * 0.5);
  }

  ctx.restore();
}

function renderPhotorealWantedStars(
  ctx: Canvas2DContext,
  width: number,
  pad: number,
  s: number,
  wantedStars: number,
  flashing: boolean,
  globalTimeSec: number,
): void {
  // Cleanly hide wanted stars completely when wantedStars === 0 (on-foot / non-pursuit gameplay)
  if (wantedStars <= 0) {
    return;
  }

  const slotCount = wantedStars > 5 ? 6 : 5;
  const starR = 13 * s;
  const innerR = starR * 0.45;
  const spacing = 31 * s;
  const totalW = (slotCount - 1) * spacing + starR * 2;
  const startX = width - pad - totalW + starR;
  const cy = pad + starR + 4 * s;

  const flashWave = Math.sin(globalTimeSec * Math.PI * 5.2);
  const isRed = flashWave >= 0;
  const pulseAlpha = flashing ? 0.78 + 0.22 * Math.abs(flashWave) : 1;

  ctx.save();

  for (let i = 0; i < slotCount; i++) {
    const cx = startX + i * spacing;
    const isActive = i < wantedStars;

    drawStarPath(ctx, cx, cy, starR, innerR, 5);
    if (isActive) {
      ctx.save();
      ctx.globalAlpha = pulseAlpha;
      ctx.shadowColor = flashing ? (isRed ? '#ef4444' : '#3b82f6') : 'rgba(0, 0, 0, 0.78)';
      ctx.shadowBlur = flashing ? 10 * s : 5 * s;
      ctx.fillStyle = '#ffffff';
      ctx.fill();
      ctx.lineWidth = Math.max(1.2, 1.7 * s);
      ctx.strokeStyle = flashing ? (isRed ? '#ef4444' : '#3b82f6') : '#12151c';
      ctx.stroke();
      ctx.restore();
    } else {
      ctx.fillStyle = 'rgba(10, 12, 16, 0.48)';
      ctx.fill();
      ctx.lineWidth = Math.max(1, 1.2 * s);
      ctx.strokeStyle = 'rgba(255, 255, 255, 0.26)';
      ctx.stroke();
    }
  }

  if (flashing) {
    const tagY = cy + starR + 13 * s;
    ctx.font = `800 ${Math.round(10.5 * s)}px "Consolas", "Segoe UI", monospace`;
    ctx.textAlign = 'right';
    ctx.textBaseline = 'middle';
    ctx.fillStyle = isRed ? '#f87171' : '#60a5fa';
    ctx.fillText('VCPD PURSUIT', width - pad, tagY);
  }

  ctx.restore();
}

function renderPhotorealCornerBadge(
  ctx: Canvas2DContext,
  pad: number,
  s: number,
  badgeText: string,
): void {
  const label = badgeText.trim().toUpperCase();
  if (label.length === 0) {
    return;
  }

  const fontPx = Math.round(12.5 * s);
  ctx.save();
  ctx.font = `700 ${fontPx}px "Consolas", "Segoe UI", monospace`;
  const textW = measureTextWidthSafe(ctx, label, fontPx);
  const pillW = textW + 28 * s;
  const pillH = 26 * s;

  drawRoundedRectPath(ctx, pad, pad, pillW, pillH, 5 * s);
  ctx.fillStyle = 'rgba(10, 12, 16, 0.76)';
  ctx.fill();
  ctx.lineWidth = Math.max(1, 1.2 * s);
  ctx.strokeStyle = 'rgba(255, 255, 255, 0.2)';
  ctx.stroke();

  // Subtle vertical matte accent bar inside left edge
  ctx.fillStyle = '#e2b857';
  ctx.fillRect(pad + 6 * s, pad + 6 * s, 2.5 * s, pillH - 12 * s);

  ctx.textAlign = 'left';
  ctx.textBaseline = 'middle';
  ctx.fillStyle = '#f4f6f8';
  ctx.fillText(label, pad + 15 * s, pad + pillH / 2 + 0.5 * s);
  ctx.restore();
}

function renderPhotorealSpeedometer(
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
  drawRoundedRectPath(ctx, x, y, clusterW, clusterH, 7 * s);
  ctx.fillStyle = 'rgba(10, 12, 16, 0.78)';
  ctx.fill();
  ctx.lineWidth = Math.max(1, 1.25 * s);
  ctx.strokeStyle = 'rgba(255, 255, 255, 0.18)';
  ctx.stroke();

  // Swept RPM / speed gauge arc on left side of cluster
  const arcCx = x + 36 * s;
  const arcCy = y + 42 * s;
  const arcR = 23 * s;
  const startAngle = Math.PI * 0.78;
  const endAngle = Math.PI * 2.22;

  ctx.beginPath();
  ctx.arc(arcCx, arcCy, arcR, startAngle, endAngle);
  ctx.lineWidth = Math.max(3, 4.5 * s);
  ctx.lineCap = 'round';
  ctx.strokeStyle = 'rgba(255, 255, 255, 0.16)';
  ctx.stroke();

  if (ratio > 0) {
    const activeEnd = lerp(startAngle, endAngle, ratio);
    const arcGrad = ctx.createLinearGradient(arcCx - arcR, arcCy, arcCx + arcR, arcCy);
    arcGrad.addColorStop(0, '#f4f6f8');
    arcGrad.addColorStop(0.65, '#e2b857');
    arcGrad.addColorStop(1, '#ef4444');
    ctx.beginPath();
    ctx.arc(arcCx, arcCy, arcR, startAngle, activeEnd);
    ctx.strokeStyle = arcGrad;
    ctx.stroke();
  }

  // Gear indicator inside arc
  ctx.font = `800 ${Math.round(13 * s)}px "Consolas", monospace`;
  ctx.textAlign = 'center';
  ctx.textBaseline = 'middle';
  ctx.fillStyle = '#e2b857';
  ctx.fillText(`G${gear}`, arcCx, arcCy + 1 * s);

  // Crisp digital MPH readout
  ctx.font = `800 ${Math.round(33 * s)}px "Segoe UI", "Helvetica Neue", sans-serif`;
  ctx.textAlign = 'right';
  ctx.textBaseline = 'middle';
  ctx.fillStyle = safeSpeed >= 135 ? '#fca5a5' : '#f8fafc';
  ctx.fillText(String(roundedSpeed), x + clusterW - 14 * s, y + 32 * s);

  ctx.font = `700 ${Math.round(11 * s)}px "Consolas", sans-serif`;
  ctx.fillStyle = '#9aa4b2';
  ctx.fillText('MPH', x + clusterW - 14 * s, y + 57 * s);

  ctx.restore();
  return y;
}

function renderPhotorealLocationBanner(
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

  const fontPx = Math.round(17 * s);
  const y = bottomAnchorY - 18 * s;
  ctx.save();
  ctx.font = `800 ${fontPx}px "Segoe UI", "Helvetica Neue", sans-serif`;
  const textW = measureTextWidthSafe(ctx, label, fontPx);
  ctx.textAlign = 'right';
  ctx.textBaseline = 'bottom';
  ctx.shadowColor = 'rgba(0, 0, 0, 0.88)';
  ctx.shadowBlur = 8 * s;
  ctx.shadowOffsetY = 2 * s;
  ctx.fillStyle = '#f8fafc';
  ctx.fillText(label, width - pad, y);
  ctx.shadowBlur = 0;
  ctx.shadowOffsetY = 0;

  // Understated neutral daylight hairline underline
  const barW = Math.min(width * 0.34, Math.max(92 * s, textW));
  const barGrad = ctx.createLinearGradient(width - pad - barW, y, width - pad, y);
  barGrad.addColorStop(0, 'rgba(255, 255, 255, 0)');
  barGrad.addColorStop(0.5, 'rgba(244, 246, 248, 0.68)');
  barGrad.addColorStop(1, '#e2b857');
  ctx.fillStyle = barGrad;
  ctx.fillRect(width - pad - barW, y + 4 * s, barW, Math.max(1.5, 2 * s));
  ctx.restore();
}

function renderPhotorealObjectiveBar(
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

  const fontPx = Math.round(14.5 * s);
  ctx.save();
  ctx.font = `700 ${fontPx}px "Segoe UI", sans-serif`;
  const textW = measureTextWidthSafe(ctx, text, fontPx);
  const boxW = Math.min(width * 0.46, textW + 34 * s);
  const boxH = 28 * s;
  const x = (width - boxW) / 2;
  const y = height - pad - boxH - 4 * s;

  drawRoundedRectPath(ctx, x, y, boxW, boxH, 5 * s);
  ctx.fillStyle = 'rgba(10, 12, 16, 0.78)';
  ctx.fill();
  ctx.lineWidth = Math.max(1, 1 * s);
  ctx.strokeStyle = 'rgba(255, 255, 255, 0.16)';
  ctx.stroke();

  setLineDashSafe(ctx, []);
  ctx.textAlign = 'center';
  ctx.textBaseline = 'middle';
  ctx.fillStyle = '#f4f6f8';
  ctx.fillText(text, width / 2, y + boxH / 2 + 0.5 * s);
  ctx.restore();
}

function renderPhotorealHud(context: HudRenderContext): void {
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
  const health = clamp01(finiteOr(hud.health, 0.94));
  const armor = clamp01(finiteOr(hud.armor, 0.8));

  let resolvedSpeedMph: number | undefined;
  if (gtaHud.speedMph !== undefined && Number.isFinite(gtaHud.speedMph)) {
    resolvedSpeedMph = gtaHud.speedMph;
  } else if (hud.speedStartMph !== undefined || hud.speedEndMph !== undefined) {
    const startSpeed = finiteOr(hud.speedStartMph, finiteOr(hud.speedEndMph, 0));
    const endSpeed = finiteOr(hud.speedEndMph, startSpeed);
    resolvedSpeedMph = lerp(startSpeed, endSpeed, shotProgress);
  }

  ctx.save();

  // 1. Matte dark-glass street minimap + health/armor/special bars (bottom-left)
  const mapW = 228 * s;
  const mapH = 128 * s;
  const barsBlockH = 14 * s;
  const mapY = height - pad - mapH - barsBlockH;
  renderPhotorealMinimap(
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
    renderPhotorealNavigationBanner(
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

  // 3. Top-right wanted stars (cleanly hidden when wantedStars === 0)
  renderPhotorealWantedStars(ctx, width, pad, s, wantedStars, wantedFlashing, globalTimeSec);

  // 4. Top-left minimalist matte dark-glass corner badge
  const cornerBadgeText = gtaHud.cornerBadge ?? hud.badgeText;
  if (cornerBadgeText && cornerBadgeText.trim().length > 0) {
    renderPhotorealCornerBadge(ctx, pad, s, cornerBadgeText);
  }

  // 5. Bottom-right speedometer cluster (cleanly hidden when speedMph is undefined for on-foot gameplay)
  let locationAnchorY = height - pad;
  if (resolvedSpeedMph !== undefined) {
    locationAnchorY = renderPhotorealSpeedometer(ctx, width, height, pad, s, resolvedSpeedMph);
  }

  // 6. Bottom-right street / district banner
  if (hud.locationLabel && hud.locationLabel.trim().length > 0) {
    renderPhotorealLocationBanner(ctx, width, locationAnchorY, pad, s, hud.locationLabel);
  }

  // 7. Bottom-center mission objective bar
  if (hud.objectiveText && hud.objectiveText.trim().length > 0) {
    renderPhotorealObjectiveBar(ctx, width, height, pad, s, hud.objectiveText);
  }

  ctx.restore();
}

export const gtaPhotorealTheme: ThemePlugin = {
  id: 'gta-photoreal',
  name: 'GTA VI — Raw RAGE 9 Photoreal',
  description:
    'Raw photorealistic Florida daylight pass-through with zero artificial neon wash, zero bloom, subtle CAS detail, minimalist dark-glass title cards, and crisp neutral PS5 Pro 3rd-person gameplay HUD.',
  palette: GTA_PHOTOREAL_PALETTE,
  defaultVfx: GTA_PHOTOREAL_DEFAULT_VFX,
  colorFilterCss: GTA_PHOTOREAL_COLOR_FILTER_CSS,
  renderTitleCard: renderPhotorealTitleCard,
  renderHud: renderPhotorealHud,
};
