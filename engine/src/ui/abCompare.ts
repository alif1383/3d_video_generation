import {
  clampWipeRatio,
  type AbWipeSide,
  type QuadCompareSlot,
  type QuadSlotInput,
} from '../compositor/index.js';

export type ViewMode = 'single' | 'quad' | 'ab';

export interface VariantOption {
  /** Stable variant identifier (e.g. 'raw', 'rife-v4.26_m3', 'rife-v4.26_m3_up2x-pre'). */
  id: string;
  /** Full human-readable label for dropdowns. */
  label: string;
  /** Concise label for quick-switch pills and corner badges. */
  shortLabel: string;
  /** Model identifier (e.g. 'Raw Keyframes', 'rife-v4.6', 'rife-v4.26'). */
  model: string;
  /** Backend identifier (e.g. 'raw', 'rife-ncnn-vulkan'). */
  backend: string;
  /** Number of interpolated frames M inserted per adjacent keyframe pair. */
  inbetweens: number;
  /** Effective playback FPS from manifest/telemetry (recomputed if sourceFps is overridden). */
  effectiveFps?: number;
  /** Total frame count N = (K - 1) * (M + 1) + 1. */
  totalFrames?: number;
  /** Source keyframe count K. */
  keyframeCount?: number;
  /** Average inference time per synthesized frame in milliseconds. */
  msPerFrame?: number;
  /** End-to-end generation wall time in milliseconds. */
  totalWallTimeMs?: number;
  /** Effective generation throughput in frames/second. */
  throughputFps?: number;
  /** Optional upscaler wall time in milliseconds. */
  upscaleTimeMs?: number;
  /** Optional upscale summary (e.g. '2x pre'). */
  upscaleLabel?: string;
  /** True when integer keyframe slots passed exact SHA-256 verification. */
  keyframeIntegrityVerified?: boolean;
  /** Optional short SHA-256 digest preview of keyframe slot 0. */
  keyframeSha256Preview?: string;
  /** GPU device name recorded during frame generation. */
  gpuName?: string;
  /** Frame pixel width. */
  width?: number;
  /** Frame pixel height. */
  height?: number;
  /** Accent color used in corner badges and pills. */
  accentColor: string;
  /** True for raw uninterpolated baseline (M = 0 / in-browser sliced fallback). */
  isRaw: boolean;
}

export interface CompareState {
  mode: ViewMode;
  singleVariantId: string;
  abVariantA: string;
  abVariantB: string;
  wipeRatio: number;
  quadSlots: [string, string, string, string];
}

export interface CompareStatePreferences {
  mode?: ViewMode;
  singleVariantId?: string;
  abVariantA?: string;
  abVariantB?: string;
  wipeRatio?: number;
  quadSlots?: readonly string[];
  /** Ignore prior controller state and pick fresh smart defaults (e.g. on project load). */
  resetSelections?: boolean;
}

export interface AbCompareElements {
  canvas: HTMLCanvasElement;
  wipeSlider: HTMLInputElement;
  wipeValueOutput: HTMLElement;
  abSelectA: HTMLSelectElement;
  abSelectB: HTMLSelectElement;
  quadSelects: readonly [
    HTMLSelectElement,
    HTMLSelectElement,
    HTMLSelectElement,
    HTMLSelectElement,
  ];
  modeButtons: Readonly<Record<ViewMode, HTMLButtonElement>>;
  abControlsPanel: HTMLElement;
  quadControlsPanel: HTMLElement;
}

export interface AbCompareControllerOptions {
  elements: AbCompareElements;
  initialWipeRatio?: number;
  onChange?: (state: Readonly<CompareState>, reason: CompareChangeReason) => void;
}

export type CompareChangeReason =
  | 'mode'
  | 'single-variant'
  | 'ab-variant'
  | 'wipe'
  | 'quad-slot'
  | 'variants-loaded';

const SLOT_ACCENT_FALLBACKS = ['#38bdf8', '#ff4fa3', '#ffb347', '#34d399'] as const;

/**
 * Format an effective FPS figure cleanly for badges and UI pills.
 */
export function formatVariantFps(fps: number | undefined): string | undefined {
  if (fps === undefined || !Number.isFinite(fps) || fps <= 0) {
    return undefined;
  }
  const rounded = Math.round(fps * 10) / 10;
  return Number.isInteger(rounded) ? `${rounded} FPS` : `${rounded.toFixed(1)} FPS`;
}

/**
 * Pick up to 4 visually informative default quad slots from a list of discovered variants.
 * Prefers a clean M-progression (e.g. Raw +0, +1, +3, +5) when available, otherwise spreads
 * across the available variants cleanly.
 */
export function pickDefaultQuadSlots(
  variants: readonly VariantOption[],
): [string, string, string, string] {
  if (variants.length === 0) {
    return ['raw', 'raw', 'raw', 'raw'];
  }

  const ids = variants.map((v) => v.id);
  if (ids.length <= 4) {
    const padded = [...ids];
    while (padded.length < 4) {
      padded.push(padded[padded.length - 1]);
    }
    return [padded[0], padded[1], padded[2], padded[3]];
  }

  // Prefer Raw (+0), then +1, +3, +5 (or highest available) for crisp side-by-side sweeps.
  const chosen: string[] = [];
  const pushUnique = (v: VariantOption | undefined): void => {
    if (v && !chosen.includes(v.id)) {
      chosen.push(v.id);
    }
  };

  pushUnique(variants.find((v) => v.inbetweens === 0 || v.isRaw));
  const preferredM = [1, 3, 5, 2];
  for (const targetM of preferredM) {
    if (chosen.length >= 4) break;
    // Prefer newest model (e.g. v4.26 over v4.6) when multiple match the same M.
    const matches = variants.filter((v) => v.inbetweens === targetM && !v.upscaleLabel);
    pushUnique(matches[matches.length - 1] ?? variants.find((v) => v.inbetweens === targetM));
  }

  for (const v of variants) {
    if (chosen.length >= 4) break;
    pushUnique(v);
  }

  while (chosen.length < 4) {
    chosen.push(chosen[chosen.length - 1]);
  }

  return [chosen[0], chosen[1], chosen[2], chosen[3]];
}

/**
 * Resolve a requested variant ID against discovered variants using exact match first,
 * then case-insensitive match, then suffix/prefix match.
 */
export function resolveVariantId(
  requested: string | undefined,
  variants: readonly VariantOption[],
): string | undefined {
  if (!requested) {
    return undefined;
  }
  const trimmed = requested.trim();
  if (!trimmed) {
    return undefined;
  }

  const exact = variants.find((v) => v.id === trimmed);
  if (exact) {
    return exact.id;
  }

  const lower = trimmed.toLowerCase();
  if (lower === 'raw' || lower === 'm0' || lower === '+0') {
    const rawMatch =
      variants.find((v) => v.id === 'raw' || v.isRaw) ??
      variants.find((v) => v.inbetweens === 0);
    if (rawMatch) {
      return rawMatch.id;
    }
  }

  const ciExact = variants.find((v) => v.id.toLowerCase() === lower);
  if (ciExact) {
    return ciExact.id;
  }

  const partial = variants.find(
    (v) => v.id.toLowerCase().includes(lower) || v.shortLabel.toLowerCase().includes(lower),
  );
  return partial?.id;
}

/**
 * Interactive A/B Split-Wipe & 2x2 Quad slot comparison controller.
 *
 * Handles:
 * - Pointer-captured horizontal dragging directly on the preview `<canvas>` in A/B mode
 * - Accessible synchronized `<input type="range">` slider + keyboard arrow/Home/End support
 * - Strictly clamped wipe ratio in `[0, 1]` via `clampWipeRatio`
 * - Synchronized Variant A / Variant B and 4 Quad Slot dropdowns
 * - Direct slot descriptor generation for `renderAbWipeFrame` and `renderQuadCompareFrame`
 */
export class AbCompareController {
  private readonly elements: AbCompareElements;
  private readonly onChange?: (state: Readonly<CompareState>, reason: CompareChangeReason) => void;
  private variants: VariantOption[] = [];
  private variantById = new Map<string, VariantOption>();
  private hasLoadedVariants = false;
  private draggingPointerId: number | null = null;
  private readonly needsRangeFallback: boolean;
  private readonly abortController = new AbortController();

  private state: CompareState;

  constructor(options: AbCompareControllerOptions) {
    this.elements = options.elements;
    this.onChange = options.onChange;
    this.needsRangeFallback =
      typeof CSS !== 'undefined' && typeof CSS.supports === 'function'
        ? !CSS.supports('accent-color', 'auto')
        : false;

    this.state = {
      mode: 'single',
      singleVariantId: 'raw',
      abVariantA: 'raw',
      abVariantB: 'raw',
      wipeRatio: clampWipeRatio(options.initialWipeRatio ?? 0.5),
      quadSlots: ['raw', 'raw', 'raw', 'raw'],
    };

    this.bindEvents();
    this.syncModeUi();
    this.syncWipeSliderUi();
  }

  getState(): Readonly<CompareState> {
    return {
      ...this.state,
      quadSlots: [...this.state.quadSlots] as [string, string, string, string],
    };
  }

  getVariants(): readonly VariantOption[] {
    return this.variants;
  }

  getVariantById(id: string): VariantOption | undefined {
    return this.variantById.get(id);
  }

  /**
   * Populate available variants and reconcile active Single / A/B / Quad selections.
   */
  setVariants(
    variants: readonly VariantOption[],
    preferences?: CompareStatePreferences,
  ): void {
    this.variants = [...variants];
    this.variantById.clear();
    for (const v of this.variants) {
      this.variantById.set(v.id, v);
    }

    const fallbackId = this.variants[0]?.id ?? 'raw';
    const rawVariant =
      this.variants.find((v) => v.isRaw) ??
      this.variants.find((v) => v.inbetweens === 0) ??
      this.variants[0];
    const bestGpuVariant =
      [...this.variants].reverse().find((v) => !v.isRaw && v.inbetweens > 0) ??
      this.variants[this.variants.length - 1] ??
      rawVariant;

    const preservePrevious = this.hasLoadedVariants && !preferences?.resetSelections;

    const preferredSingle =
      resolveVariantId(preferences?.singleVariantId, this.variants) ??
      (preservePrevious ? resolveVariantId(this.state.singleVariantId, this.variants) : undefined) ??
      bestGpuVariant?.id ??
      fallbackId;

    const preferredA =
      resolveVariantId(preferences?.abVariantA, this.variants) ??
      (preservePrevious && this.variantById.has(this.state.abVariantA)
        ? this.state.abVariantA
        : undefined) ??
      rawVariant?.id ??
      fallbackId;

    const preferredB =
      resolveVariantId(preferences?.abVariantB, this.variants) ??
      (preservePrevious &&
      this.variantById.has(this.state.abVariantB) &&
      this.state.abVariantB !== preferredA
        ? this.state.abVariantB
        : undefined) ??
      bestGpuVariant?.id ??
      fallbackId;

    const defaultQuad = pickDefaultQuadSlots(this.variants);
    const nextQuad: [string, string, string, string] = [...defaultQuad];
    if (preferences?.quadSlots && preferences.quadSlots.length > 0) {
      for (let i = 0; i < 4; i++) {
        const req = preferences.quadSlots[i] ?? preferences.quadSlots[preferences.quadSlots.length - 1];
        const resolved = resolveVariantId(req, this.variants);
        if (resolved) {
          nextQuad[i] = resolved;
        }
      }
    } else if (preservePrevious) {
      for (let i = 0; i < 4; i++) {
        if (this.variantById.has(this.state.quadSlots[i]) && this.state.quadSlots[i] !== 'raw') {
          nextQuad[i] = this.state.quadSlots[i];
        }
      }
    }

    this.hasLoadedVariants = true;

    this.state.singleVariantId = preferredSingle;
    this.state.abVariantA = preferredA;
    this.state.abVariantB = preferredB;
    this.state.quadSlots = nextQuad;

    if (preferences?.wipeRatio !== undefined) {
      this.state.wipeRatio = clampWipeRatio(preferences.wipeRatio);
    }
    if (preferences?.mode) {
      this.state.mode = preferences.mode;
    }

    this.populateSelectElements();
    this.syncModeUi();
    this.syncWipeSliderUi();
    this.emit('variants-loaded');
  }

  setMode(mode: ViewMode): void {
    if (this.state.mode === mode) {
      return;
    }
    this.state.mode = mode;
    this.draggingPointerId = null;
    this.syncModeUi();
    this.emit('mode');
  }

  setSingleVariant(variantId: string): void {
    const resolved = resolveVariantId(variantId, this.variants);
    if (!resolved || this.state.singleVariantId === resolved) {
      return;
    }
    this.state.singleVariantId = resolved;
    this.emit('single-variant');
  }

  setAbVariants(variantA: string, variantB: string): void {
    const resolvedA = resolveVariantId(variantA, this.variants) ?? this.state.abVariantA;
    const resolvedB = resolveVariantId(variantB, this.variants) ?? this.state.abVariantB;
    this.state.abVariantA = resolvedA;
    this.state.abVariantB = resolvedB;
    this.elements.abSelectA.value = resolvedA;
    this.elements.abSelectB.value = resolvedB;
    this.syncWipeSliderUi();
    this.emit('ab-variant');
  }

  setQuadSlot(slotIndex: 0 | 1 | 2 | 3, variantId: string): void {
    const resolved = resolveVariantId(variantId, this.variants);
    if (!resolved) {
      return;
    }
    this.state.quadSlots[slotIndex] = resolved;
    this.elements.quadSelects[slotIndex].value = resolved;
    this.emit('quad-slot');
  }

  setQuadSlots(slots: readonly string[]): void {
    for (let i = 0; i < 4; i++) {
      const req = slots[i] ?? slots[slots.length - 1];
      const resolved = resolveVariantId(req, this.variants);
      if (resolved) {
        this.state.quadSlots[i] = resolved;
        this.elements.quadSelects[i].value = resolved;
      }
    }
    this.emit('quad-slot');
  }

  setWipeRatio(ratio: number): void {
    const clamped = clampWipeRatio(ratio);
    if (Math.abs(clamped - this.state.wipeRatio) < 1e-6) {
      return;
    }
    this.state.wipeRatio = clamped;
    this.syncWipeSliderUi();
    this.emit('wipe');
  }

  /**
   * Build A/B left & right slot descriptors ready for `renderAbWipeFrame`.
   */
  buildAbWipeSides(sourceFpsOverride?: number): { left: AbWipeSide; right: AbWipeSide } {
    const leftVar = this.variantById.get(this.state.abVariantA);
    const rightVar = this.variantById.get(this.state.abVariantB);
    return {
      left: this.toAbWipeSide(leftVar, this.state.abVariantA, '#38bdf8', sourceFpsOverride),
      right: this.toAbWipeSide(rightVar, this.state.abVariantB, '#ff4fa3', sourceFpsOverride),
    };
  }

  /**
   * Build 4 synchronized quadrant descriptors ready for `renderQuadCompareFrame`.
   */
  buildQuadCompareSlots(sourceFpsOverride?: number): QuadCompareSlot[] {
    return this.state.quadSlots.map((slotId, index) => {
      const variant = this.variantById.get(slotId);
      const fallbackAccent = SLOT_ACCENT_FALLBACKS[index] ?? '#38bdf8';
      const spec = this.toQuadSlotSpec(variant, slotId, fallbackAccent, sourceFpsOverride);
      return {
        spec,
        variantId: variant?.isRaw && slotId === 'raw' ? undefined : slotId,
        forceRawKeyframes: variant ? variant.isRaw && slotId === 'raw' : slotId === 'raw',
      };
    });
  }

  dispose(): void {
    this.abortController.abort();
  }

  /* ---------------------------------------------------------------------- */
  /* Internals                                                              */
  /* ---------------------------------------------------------------------- */

  private toQuadSlotSpec(
    variant: VariantOption | undefined,
    fallbackId: string,
    fallbackAccent: string,
    sourceFpsOverride?: number,
  ): QuadSlotInput {
    if (!variant) {
      return {
        label: fallbackId === 'raw' ? 'Raw Keyframes' : fallbackId,
        variantId: fallbackId,
        inbetweens: fallbackId === 'raw' ? 0 : undefined,
        accentColor: fallbackAccent,
      };
    }

    const effectiveFps =
      sourceFpsOverride !== undefined && Number.isFinite(sourceFpsOverride) && sourceFpsOverride > 0
        ? sourceFpsOverride * (variant.inbetweens + 1)
        : variant.effectiveFps;

    const modelLabel = variant.isRaw ? 'Raw Keyframes' : variant.model;
    return {
      label: variant.shortLabel,
      model: modelLabel,
      variantId: variant.id,
      inbetweens: variant.inbetweens,
      effectiveFps,
      totalFrames: variant.totalFrames,
      msPerFrame: variant.inbetweens > 0 ? variant.msPerFrame : undefined,
      sublabel: variant.upscaleLabel,
      accentColor: variant.accentColor || fallbackAccent,
    };
  }

  private toAbWipeSide(
    variant: VariantOption | undefined,
    fallbackId: string,
    fallbackAccent: string,
    sourceFpsOverride?: number,
  ): AbWipeSide {
    return {
      spec: this.toQuadSlotSpec(variant, fallbackId, fallbackAccent, sourceFpsOverride),
      variantId: variant?.isRaw && fallbackId === 'raw' ? undefined : fallbackId,
      forceRawKeyframes: variant ? variant.isRaw && fallbackId === 'raw' : fallbackId === 'raw',
    };
  }

  private populateSelectElements(): void {
    const buildOptions = (select: HTMLSelectElement, selectedValue: string): void => {
      select.textContent = '';
      for (const variant of this.variants) {
        const opt = document.createElement('option');
        opt.value = variant.id;
        opt.textContent = variant.label;
        select.appendChild(opt);
      }
      select.value = selectedValue;
    };

    buildOptions(this.elements.abSelectA, this.state.abVariantA);
    buildOptions(this.elements.abSelectB, this.state.abVariantB);
    for (let i = 0; i < 4; i++) {
      buildOptions(this.elements.quadSelects[i], this.state.quadSlots[i]);
    }
  }

  private syncModeUi(): void {
    const { mode } = this.state;
    const { modeButtons, abControlsPanel, quadControlsPanel, canvas } = this.elements;

    for (const key of ['single', 'quad', 'ab'] as const) {
      const btn = modeButtons[key];
      const active = key === mode;
      btn.setAttribute('aria-pressed', active ? 'true' : 'false');
      btn.classList.toggle('is-active', active);
    }

    abControlsPanel.hidden = mode !== 'ab';
    quadControlsPanel.hidden = mode !== 'quad';

    canvas.dataset.viewMode = mode;
    if (mode === 'ab') {
      canvas.tabIndex = 0;
      canvas.setAttribute('role', 'slider');
      canvas.setAttribute('aria-label', 'A/B Split Wipe position — drag horizontally or use Left and Right arrow keys');
      canvas.setAttribute('aria-valuemin', '0');
      canvas.setAttribute('aria-valuemax', '100');
      canvas.setAttribute('aria-valuenow', String(Math.round(this.state.wipeRatio * 100)));
    } else {
      canvas.removeAttribute('tabindex');
      canvas.removeAttribute('role');
      canvas.removeAttribute('aria-valuemin');
      canvas.removeAttribute('aria-valuemax');
      canvas.removeAttribute('aria-valuenow');
      canvas.removeAttribute('aria-valuetext');
      canvas.setAttribute('aria-label', 'Frame-Gen Studio live video preview canvas');
    }
  }

  private syncWipeSliderUi(): void {
    const pct = Math.round(this.state.wipeRatio * 1000) / 10;
    const roundedPct = Math.round(pct);
    this.elements.wipeSlider.value = String(pct);
    this.elements.wipeValueOutput.textContent = `${roundedPct}%`;

    const nameA = this.variantById.get(this.state.abVariantA)?.shortLabel ?? 'Variant A';
    const nameB = this.variantById.get(this.state.abVariantB)?.shortLabel ?? 'Variant B';
    const valueText = `${roundedPct}% — ${nameA} left, ${nameB} right`;
    this.elements.wipeSlider.setAttribute('aria-valuetext', valueText);

    if (this.state.mode === 'ab') {
      this.elements.canvas.setAttribute('aria-valuenow', String(roundedPct));
      this.elements.canvas.setAttribute('aria-valuetext', valueText);
    }

    if (this.needsRangeFallback) {
      this.elements.wipeSlider.style.setProperty('--progress', `${pct}%`);
    }
  }

  private computeRatioFromPointer(event: PointerEvent): number {
    const rect = this.elements.canvas.getBoundingClientRect();
    if (rect.width <= 0) {
      return this.state.wipeRatio;
    }
    return clampWipeRatio((event.clientX - rect.left) / rect.width);
  }

  private bindEvents(): void {
    const { signal } = this.abortController;
    const { canvas, wipeSlider, abSelectA, abSelectB, quadSelects, modeButtons } = this.elements;

    for (const mode of ['single', 'quad', 'ab'] as const) {
      modeButtons[mode].addEventListener(
        'click',
        () => {
          this.setMode(mode);
        },
        { signal },
      );
    }

    wipeSlider.addEventListener(
      'input',
      () => {
        const numeric = Number.parseFloat(wipeSlider.value);
        if (Number.isFinite(numeric)) {
          this.setWipeRatio(numeric / 100);
        }
      },
      { signal },
    );

    abSelectA.addEventListener(
      'change',
      () => {
        this.setAbVariants(abSelectA.value, this.state.abVariantB);
      },
      { signal },
    );

    abSelectB.addEventListener(
      'change',
      () => {
        this.setAbVariants(this.state.abVariantA, abSelectB.value);
      },
      { signal },
    );

    for (let i = 0; i < 4; i++) {
      const slotIndex = i as 0 | 1 | 2 | 3;
      quadSelects[slotIndex].addEventListener(
        'change',
        () => {
          this.setQuadSlot(slotIndex, quadSelects[slotIndex].value);
        },
        { signal },
      );
    }

    // Pointer-captured horizontal drag directly on canvas when in A/B wipe mode
    canvas.addEventListener(
      'pointerdown',
      (event: PointerEvent) => {
        if (this.state.mode !== 'ab' || event.button !== 0) {
          return;
        }
        this.draggingPointerId = event.pointerId;
        canvas.classList.add('is-dragging-wipe');
        try {
          canvas.setPointerCapture(event.pointerId);
        } catch {
          // Ignore synthetic pointer events without active capture
        }
        this.setWipeRatio(this.computeRatioFromPointer(event));
      },
      { signal },
    );

    canvas.addEventListener(
      'pointermove',
      (event: PointerEvent) => {
        if (this.state.mode !== 'ab' || this.draggingPointerId !== event.pointerId) {
          return;
        }
        this.setWipeRatio(this.computeRatioFromPointer(event));
      },
      { signal },
    );

    const endDrag = (event: PointerEvent): void => {
      if (this.draggingPointerId !== event.pointerId) {
        return;
      }
      this.draggingPointerId = null;
      canvas.classList.remove('is-dragging-wipe');
      try {
        if (canvas.hasPointerCapture(event.pointerId)) {
          canvas.releasePointerCapture(event.pointerId);
        }
      } catch {
        // Ignore capture release errors
      }
    };

    canvas.addEventListener('pointerup', endDrag, { signal });
    canvas.addEventListener('pointercancel', endDrag, { signal });

    // Accessible keyboard support when the A/B canvas slider itself has keyboard focus
    canvas.addEventListener(
      'keydown',
      (event: KeyboardEvent) => {
        if (this.state.mode !== 'ab') {
          return;
        }
        const step = event.shiftKey ? 0.1 : 0.02;
        if (event.key === 'ArrowLeft') {
          event.preventDefault();
          this.setWipeRatio(this.state.wipeRatio - step);
        } else if (event.key === 'ArrowRight') {
          event.preventDefault();
          this.setWipeRatio(this.state.wipeRatio + step);
        } else if (event.key === 'Home') {
          event.preventDefault();
          this.setWipeRatio(0);
        } else if (event.key === 'End') {
          event.preventDefault();
          this.setWipeRatio(1);
        }
      },
      { signal },
    );
  }

  private emit(reason: CompareChangeReason): void {
    this.onChange?.(this.getState(), reason);
  }
}
