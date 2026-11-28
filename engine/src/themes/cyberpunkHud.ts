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
  finiteOr,
  formatTimecode,
  lerp,
  measureTextWidthSafe,
  setLineDashSafe,
  splitTitleLines,
} from './canvasUtils.js';

export const CYBERPUNK_HUD_PALETTE: Readonly<ThemePalette> = {
  primary: '#00f0ff',
  secondary: '#ff00aa',
  accent: '#fcee0a',
  background: '#050814',
  text: '#e6fbff',
  subtitleText: '#00f0ff',
};

const CYBERPUNK_COLOR_FILTER_CSS =
  'contrast(1.18) saturate(1.32) hue-rotate(8deg) brightness(0.98)';

const CYBERPUNK_DEFAULT_VFX: Readonly<VfxConfig> = {
  bloom: 0.36,
  grain: 0.16,
  vignette: 0.38,
  chromaticAberrationPx: 2.2,
  sirenLightLeak: 0,
  letterboxRatio: 0.05,
  casSharpen: 0.5,
  colorFilterCss: CYBERPUNK_COLOR_FILTER_CSS,
};

function drawScanlines(
  ctx: Canvas2DContext,
  width: number,
  height: number,
  spacingPx: number,
  alpha: number,
): void {
  const step = Math.max(3, Math.round(spacingPx));
  ctx.save();
  ctx.fillStyle = `rgba(0, 240, 255, ${clamp01(alpha).toFixed(3)})`;
  for (let y = 0; y < height; y += step) {
    ctx.fillRect(0, y, width, 1);
  }
  ctx.restore();
}

function drawTargetBracket(
  ctx: Canvas2DContext,
  x: number,
  y: number,
  w: number,
  h: number,
  arm: number,
  color: string,
  lineWidth: number,
): void {
  ctx.save();
  ctx.strokeStyle = color;
  ctx.lineWidth = lineWidth;

  // Top-left
  ctx.beginPath();
  ctx.moveTo(x, y + arm);
  ctx.lineTo(x, y);
  ctx.lineTo(x + arm, y);
  ctx.stroke();

  // Top-right
  ctx.beginPath();
  ctx.moveTo(x + w - arm, y);
  ctx.lineTo(x + w, y);
  ctx.lineTo(x + w, y + arm);
  ctx.stroke();

  // Bottom-left
  ctx.beginPath();
  ctx.moveTo(x, y + h - arm);
  ctx.lineTo(x, y + h);
  ctx.lineTo(x + arm, y + h);
  ctx.stroke();

  // Bottom-right
  ctx.beginPath();
  ctx.moveTo(x + w - arm, y + h);
  ctx.lineTo(x + w, y + h);
  ctx.lineTo(x + w, y + h - arm);
  ctx.stroke();

  ctx.restore();
}

function renderCyberpunkTitleCard(context: TitleCardRenderContext): void {
  const { ctx, width, height, shot, backgroundImage } = context;
  if (width <= 0 || height <= 0) {
    return;
  }

  const localTimeSec = finiteOr(context.localTimeSec, 0);
  const progress = clamp01(finiteOr(context.progress, 0.5));
  const s = height / 720;

  const bgColor = shot.backgroundColor ?? CYBERPUNK_HUD_PALETTE.background;
  const cyan = shot.accentColor ?? CYBERPUNK_HUD_PALETTE.primary;
  const magenta = shot.secondaryAccentColor ?? CYBERPUNK_HUD_PALETTE.secondary;
  const yellow = CYBERPUNK_HUD_PALETTE.accent;

  ctx.save();

  // 1. Cyber-night gradient backdrop
  const bgGrad = ctx.createLinearGradient(0, 0, width, height);
  bgGrad.addColorStop(0, bgColor);
  bgGrad.addColorStop(0.5, '#0b1026');
  bgGrad.addColorStop(1, '#190724');
  ctx.fillStyle = bgGrad;
  ctx.fillRect(0, 0, width, height);

  // 2. Optional background image with neon duotone scrim
  if (backgroundImage) {
    drawCoverBackgroundImage(ctx, backgroundImage, width, height, 0.42);
    const duoGrad = ctx.createLinearGradient(0, 0, width, height);
    duoGrad.addColorStop(0, 'rgba(0, 45, 72, 0.68)');
    duoGrad.addColorStop(0.5, 'rgba(8, 12, 28, 0.56)');
    duoGrad.addColorStop(1, 'rgba(92, 0, 68, 0.68)');
    ctx.fillStyle = duoGrad;
    ctx.fillRect(0, 0, width, height);
  }

  // 3. Tactical wireframe grid + subtle scanlines
  ctx.strokeStyle = 'rgba(0, 240, 255, 0.08)';
  ctx.lineWidth = Math.max(1, 1 * s);
  const cell = Math.max(24, Math.round(48 * s));
  for (let gx = 0; gx <= width; gx += cell) {
    ctx.beginPath();
    ctx.moveTo(gx, 0);
    ctx.lineTo(gx, height);
    ctx.stroke();
  }
  for (let gy = 0; gy <= height; gy += cell) {
    ctx.beginPath();
    ctx.moveTo(0, gy);
    ctx.lineTo(width, gy);
    ctx.stroke();
  }
  drawScanlines(ctx, width, height, 4 * s, 0.045);

  // 4. Deterministic horizontal glitch accent bars
  const glitchTick = Math.floor(localTimeSec * 15);
  const glitchPulse = Math.abs(Math.sin(glitchTick * 3.17));
  const glitchShiftPx = (glitchPulse > 0.62 ? 5.5 : 2.2) * s;

  for (let i = 0; i < 4; i++) {
    const hash = Math.sin(glitchTick * 19.3 + i * 7.13) * 43758.5453;
    const f = hash - Math.floor(hash);
    const barY = height * (0.2 + f * 0.6);
    const barH = (2 + (i % 3) * 2.5) * s;
    const barW = width * (0.14 + f * 0.28);
    const barX = width * ((f * 1.7) % 0.72);
    ctx.fillStyle = i % 2 === 0 ? 'rgba(0, 240, 255, 0.24)' : 'rgba(255, 0, 170, 0.24)';
    ctx.fillRect(barX, barY, barW, barH);
  }

  // 5. Central visor framing brackets around typography
  const frameW = width * 0.72;
  const frameH = height * 0.44;
  drawTargetBracket(
    ctx,
    (width - frameW) / 2,
    (height - frameH) / 2,
    frameW,
    frameH,
    24 * s,
    cyan,
    Math.max(1.5, 2 * s),
  );

  // 6. Chromatic-aberration glitch typography
  const opacity = Math.max(0.18, computeTitleOpacity(progress, 0.12, 0.9));
  ctx.save();
  ctx.globalAlpha = opacity;

  // Optional Eyebrow (monospace system header)
  if (shot.eyebrow && shot.eyebrow.trim().length > 0) {
    ctx.font = `700 ${Math.round(14 * s)}px "Consolas", "Courier New", monospace`;
    ctx.textAlign = 'center';
    ctx.textBaseline = 'middle';
    ctx.fillStyle = yellow;
    ctx.fillText(`// ${shot.eyebrow.trim().toUpperCase()}`, width * 0.5, height * 0.36);
  }

  const titleLines = splitTitleLines(shot.title);
  const titlePx = Math.round((titleLines.length > 1 ? 56 : 70) * s);
  const lineGap = titlePx * 1.1;
  const startY = height * 0.5 - ((titleLines.length - 1) * lineGap) / 2;

  ctx.font = `900 ${titlePx}px "Consolas", "Segoe UI", "Arial Black", monospace`;
  ctx.textAlign = 'center';
  ctx.textBaseline = 'middle';

  for (let i = 0; i < titleLines.length; i++) {
    const line = titleLines[i].toUpperCase();
    const ly = startY + i * lineGap;

    // Cyan chromatic ghost
    ctx.fillStyle = 'rgba(0, 240, 255, 0.72)';
    ctx.fillText(line, width * 0.5 - glitchShiftPx, ly - 1 * s);

    // Magenta chromatic ghost
    ctx.fillStyle = 'rgba(255, 0, 170, 0.72)';
    ctx.fillText(line, width * 0.5 + glitchShiftPx, ly + 1 * s);

    // Crisp foreground text
    ctx.fillStyle = CYBERPUNK_HUD_PALETTE.text;
    ctx.fillText(line, width * 0.5, ly);
  }

  // Optional Subtitle
  if (shot.subtitle && shot.subtitle.trim().length > 0) {
    const subY = startY + titleLines.length * lineGap * 0.56 + 24 * s;
    ctx.font = `600 ${Math.round(18 * s)}px "Consolas", monospace`;
    ctx.fillStyle = cyan;
    ctx.fillText(shot.subtitle.trim().toUpperCase(), width * 0.5, subY);
  }

  // Optional Badge
  if (shot.badge && shot.badge.trim().length > 0) {
    const label = shot.badge.trim().toUpperCase();
    const fontPx = Math.round(13 * s);
    ctx.font = `700 ${fontPx}px "Consolas", monospace`;
    const bw = measureTextWidthSafe(ctx, label, fontPx) + 28 * s;
    const bh = 26 * s;
    const bx = width * 0.5 - bw / 2;
    const by = height * 0.79;

    drawRoundedRectPath(ctx, bx, by, bw, bh, 3 * s);
    ctx.fillStyle = 'rgba(5, 8, 20, 0.85)';
    ctx.fill();
    ctx.lineWidth = Math.max(1, 1.5 * s);
    ctx.strokeStyle = magenta;
    ctx.stroke();

    ctx.fillStyle = yellow;
    ctx.fillText(label, width * 0.5, by + bh / 2);
  }

  ctx.restore();
  ctx.restore();
}

function renderCyberCompassStrip(
  ctx: Canvas2DContext,
  width: number,
  pad: number,
  s: number,
  globalTimeSec: number,
): void {
  const stripW = Math.min(width * 0.42, 420 * s);
  const stripH = 28 * s;
  const x = (width - stripW) / 2;
  const y = pad;

  // Smoothly oscillating heading angle in [0, 360)
  const headingDeg = ((120 + globalTimeSec * 14 + Math.sin(globalTimeSec * 0.7) * 18) % 360 + 360) % 360;
  const cardinals: Record<number, string> = {
    0: 'N',
    45: 'NE',
    90: 'E',
    135: 'SE',
    180: 'S',
    225: 'SW',
    270: 'W',
    315: 'NW',
  };

  ctx.save();
  drawRoundedRectPath(ctx, x, y, stripW, stripH, 4 * s);
  ctx.fillStyle = 'rgba(5, 10, 24, 0.72)';
  ctx.fill();
  ctx.lineWidth = Math.max(1, 1.2 * s);
  ctx.strokeStyle = 'rgba(0, 240, 255, 0.45)';
  ctx.stroke();

  ctx.save();
  drawRoundedRectPath(ctx, x, y, stripW, stripH, 4 * s);
  ctx.clip();

  const pxPerDeg = 3.2 * s;
  const centerX = x + stripW / 2;
  const startDeg = Math.floor((headingDeg - stripW / (2 * pxPerDeg)) / 15) * 15;
  const endDeg = headingDeg + stripW / (2 * pxPerDeg) + 15;

  ctx.font = `700 ${Math.round(10.5 * s)}px "Consolas", monospace`;
  ctx.textAlign = 'center';
  ctx.textBaseline = 'middle';

  for (let deg = startDeg; deg <= endDeg; deg += 15) {
    const normDeg = ((deg % 360) + 360) % 360;
    const tx = centerX + (deg - headingDeg) * pxPerDeg;
    const isMajor = normDeg % 45 === 0;

    ctx.beginPath();
    ctx.moveTo(tx, y + (isMajor ? 4 * s : 7 * s));
    ctx.lineTo(tx, y + (isMajor ? 11 * s : 11 * s));
    ctx.strokeStyle = isMajor ? '#00f0ff' : 'rgba(0, 240, 255, 0.4)';
    ctx.lineWidth = Math.max(1, 1.2 * s);
    ctx.stroke();

    const label = cardinals[normDeg] ?? String(normDeg).padStart(3, '0');
    ctx.fillStyle = isMajor ? '#fcee0a' : 'rgba(230, 251, 255, 0.72)';
    ctx.fillText(label, tx, y + 20 * s);
  }

  ctx.restore();

  // Center heading indicator triangle & bearing tag
  ctx.beginPath();
  ctx.moveTo(centerX, y + stripH + 2 * s);
  ctx.lineTo(centerX - 5 * s, y + stripH + 9 * s);
  ctx.lineTo(centerX + 5 * s, y + stripH + 9 * s);
  ctx.closePath();
  ctx.fillStyle = '#ff00aa';
  ctx.fill();

  ctx.font = `700 ${Math.round(10 * s)}px "Consolas", monospace`;
  ctx.textAlign = 'center';
  ctx.textBaseline = 'top';
  ctx.fillStyle = '#00f0ff';
  ctx.fillText(`${String(Math.round(headingDeg)).padStart(3, '0')}°`, centerX, y + stripH + 11 * s);

  ctx.restore();
}

function renderCyberpunkHud(context: HudRenderContext): void {
  const { ctx, width, height, hud, shotId } = context;
  if (width <= 0 || height <= 0 || !hud.enabled || hud.style === 'none') {
    return;
  }

  const globalTimeSec = finiteOr(context.globalTimeSec, 0);
  const shotProgress = clamp01(finiteOr(context.shotProgress, 0));
  const s = height / 720;
  const pad = 24 * s;
  const wantedStars = clamp(Math.round(finiteOr(hud.wantedStars, 0)), 0, 6);
  const alertActive = wantedStars > 0;

  ctx.save();

  // 1. Subtle visor scanlines & outer visor brackets
  drawScanlines(ctx, width, height, 6 * s, 0.025);
  drawTargetBracket(
    ctx,
    pad * 0.75,
    pad * 0.75,
    width - pad * 1.5,
    height - pad * 1.5,
    26 * s,
    alertActive ? 'rgba(255, 0, 170, 0.72)' : 'rgba(0, 240, 255, 0.55)',
    Math.max(1.5, 2 * s),
  );

  // 2. Top tactical compass strip
  renderCyberCompassStrip(ctx, width, pad, s, globalTimeSec);

  // 3. Dynamic target-lock brackets around center-screen tracking point
  const lockW = 112 * s;
  const lockH = 74 * s;
  const lockCx = width * 0.5 + Math.sin(globalTimeSec * 1.6) * 28 * s;
  const lockCy = height * 0.46 + Math.cos(globalTimeSec * 1.1) * 14 * s;
  const lockColor = alertActive ? '#ff00aa' : '#00f0ff';

  drawTargetBracket(
    ctx,
    lockCx - lockW / 2,
    lockCy - lockH / 2,
    lockW,
    lockH,
    14 * s,
    lockColor,
    Math.max(1.2, 1.8 * s),
  );

  // Fine dashed crosshair center pip
  ctx.save();
  setLineDashSafe(ctx, [3 * s, 3 * s]);
  ctx.strokeStyle = alertActive ? 'rgba(255, 0, 170, 0.65)' : 'rgba(252, 238, 10, 0.65)';
  ctx.lineWidth = Math.max(1, 1.1 * s);
  ctx.beginPath();
  ctx.moveTo(lockCx - 12 * s, lockCy);
  ctx.lineTo(lockCx + 12 * s, lockCy);
  ctx.moveTo(lockCx, lockCy - 12 * s);
  ctx.lineTo(lockCx, lockCy + 12 * s);
  ctx.stroke();
  ctx.restore();

  // 4. Top-left visor identity & badge telemetry
  const badge = (hud.badgeText?.trim() || 'OPTICS // MK-IV').toUpperCase();
  ctx.font = `700 ${Math.round(11.5 * s)}px "Consolas", monospace`;
  ctx.textAlign = 'left';
  ctx.textBaseline = 'top';
  ctx.fillStyle = '#00f0ff';
  ctx.fillText(badge, pad + 12 * s, pad + 6 * s);

  if (alertActive) {
    const threatText = `THREAT LVL ${wantedStars}`;
    ctx.fillStyle = '#ff00aa';
    ctx.fillText(threatText, pad + 12 * s, pad + 24 * s);
  }

  // 5. Top-right frame telemetry block (timecode, shot id, progress bar)
  const panelW = 178 * s;
  const panelH = 56 * s;
  const panelX = width - pad - panelW - 8 * s;
  const panelY = pad + 4 * s;

  drawRoundedRectPath(ctx, panelX, panelY, panelW, panelH, 4 * s);
  ctx.fillStyle = 'rgba(5, 10, 24, 0.74)';
  ctx.fill();
  ctx.lineWidth = Math.max(1, 1.2 * s);
  ctx.strokeStyle = 'rgba(0, 240, 255, 0.45)';
  ctx.stroke();

  ctx.textAlign = 'left';
  ctx.textBaseline = 'top';
  ctx.font = `700 ${Math.round(10.5 * s)}px "Consolas", monospace`;
  ctx.fillStyle = '#fcee0a';
  ctx.fillText(`TC ${formatTimecode(globalTimeSec, 30)}`, panelX + 10 * s, panelY + 8 * s);

  const safeShotId = (shotId || 'SHOT').slice(0, 18).toUpperCase();
  ctx.fillStyle = '#e6fbff';
  ctx.fillText(`ID ${safeShotId}`, panelX + 10 * s, panelY + 24 * s);

  // Telemetry progress bar
  const barX = panelX + 10 * s;
  const barY = panelY + 42 * s;
  const barW = panelW - 20 * s;
  const barH = 5 * s;
  ctx.fillStyle = 'rgba(0, 240, 255, 0.2)';
  ctx.fillRect(barX, barY, barW, barH);
  ctx.fillStyle = '#00f0ff';
  ctx.fillRect(barX, barY, barW * shotProgress, barH);

  // 6. Bottom-left vitals (health/armor) + sector tag
  const vitalsX = pad + 12 * s;
  const vitalsY = height - pad - 44 * s;
  const health = clamp01(finiteOr(hud.health, 0.94));
  const armor = clamp01(finiteOr(hud.armor, 0.8));

  ctx.font = `700 ${Math.round(10.5 * s)}px "Consolas", monospace`;
  ctx.textAlign = 'left';
  ctx.textBaseline = 'bottom';
  ctx.fillStyle = '#00f0ff';
  ctx.fillText(`SYNC ${Math.round(health * 100)}%`, vitalsX, vitalsY - 4 * s);
  ctx.fillStyle = 'rgba(0, 240, 255, 0.2)';
  ctx.fillRect(vitalsX, vitalsY, 136 * s, 6 * s);
  ctx.fillStyle = '#00f0ff';
  ctx.fillRect(vitalsX, vitalsY, 136 * s * health, 6 * s);

  ctx.fillStyle = 'rgba(255, 0, 170, 0.2)';
  ctx.fillRect(vitalsX, vitalsY + 10 * s, 112 * s, 5 * s);
  ctx.fillStyle = '#ff00aa';
  ctx.fillRect(vitalsX, vitalsY + 10 * s, 112 * s * armor, 5 * s);

  if (hud.locationLabel && hud.locationLabel.trim().length > 0) {
    ctx.fillStyle = '#e6fbff';
    ctx.textBaseline = 'top';
    ctx.fillText(`SEC // ${hud.locationLabel.trim().toUpperCase()}`, vitalsX, vitalsY + 20 * s);
  }

  // 7. Bottom-right speed & mission directive
  const rightX = width - pad - 12 * s;
  let rightY = height - pad - 10 * s;

  if (hud.speedStartMph !== undefined || hud.speedEndMph !== undefined) {
    const startSpeed = finiteOr(hud.speedStartMph, finiteOr(hud.speedEndMph, 0));
    const endSpeed = finiteOr(hud.speedEndMph, startSpeed);
    const speed = Math.max(0, Math.round(lerp(startSpeed, endSpeed, shotProgress)));

    ctx.textAlign = 'right';
    ctx.textBaseline = 'bottom';
    ctx.font = `900 ${Math.round(28 * s)}px "Consolas", monospace`;
    ctx.fillStyle = '#00f0ff';
    ctx.fillText(`${speed} MPH`, rightX, rightY);
    rightY -= 32 * s;
  }

  if (hud.objectiveText && hud.objectiveText.trim().length > 0) {
    ctx.textAlign = 'right';
    ctx.textBaseline = 'bottom';
    ctx.font = `700 ${Math.round(12 * s)}px "Consolas", monospace`;
    ctx.fillStyle = '#fcee0a';
    ctx.fillText(`OBJ > ${hud.objectiveText.trim().toUpperCase()}`, rightX, rightY);
  }

  ctx.restore();
}

export const cyberpunkHudTheme: ThemePlugin = {
  id: 'cyberpunk-hud',
  name: 'Cyberpunk HUD — Tactical Visor',
  description:
    'Neon cyan/magenta neural grade, subtle scanlines and chromatic aberration defaults, glitch title cards, and tactical AR visor HUD.',
  palette: CYBERPUNK_HUD_PALETTE,
  defaultVfx: CYBERPUNK_DEFAULT_VFX,
  colorFilterCss: CYBERPUNK_COLOR_FILTER_CSS,
  renderTitleCard: renderCyberpunkTitleCard,
  renderHud: renderCyberpunkHud,
};
