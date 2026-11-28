import { describe, expect, it } from 'vitest';
import {
  DEFAULT_MAX_S2V_FRAMES,
  DRAFT_RENDER_PRESET,
  FINAL_RENDER_PRESET,
  RENDER_PRESETS,
  applyRenderPresetToManifest,
  computeS2VFrameCount,
  getRenderPreset,
  parseRenderStage,
} from '../../src/core/renderPresets.js';
import { isValidWanFrameCount, validateProjectManifest } from '../../src/core/schema.js';
import type { FrameSequenceShot, ProjectManifest } from '../../src/core/types.js';

function makeDialogueManifest(): ProjectManifest {
  return {
    version: 1,
    id: 'cinema-dialogue-demo',
    title: 'Cinema Dialogue Demo',
    theme: 'cinema-clean',
    width: 1920,
    height: 1080,
    fps: 30,
    defaultVfx: {
      bloom: 0,
      vignette: 0.12,
      grain: 0.08,
      casSharpen: 0.25,
    },
    shots: [
      {
        id: 'shot_intro',
        type: 'title_card',
        durationSec: 2.0,
        title: 'ACT I',
      },
      {
        id: 'shot_dialogue_01',
        type: 'frame_sequence',
        framesDir: '.videogen/shot_dialogue_01/frames',
        frameCount: 81,
        sourceFps: 16,
        durationSec: 5.0,
        vfx: {
          casSharpen: 0.35,
          filmicToneMap: 0.5,
          halation: 0.3,
        },
        videoGen: {
          enabled: true,
          backend: 'comfyui-wan22',
          mode: 'i2v',
          model: 'wan2.2-14b-fp8',
          prompt: 'Subtle natural dialogue performance in warm golden hour window light.',
          inputImage: 'assets/hero_01.png',
          width: 1024,
          height: 576,
          frames: 81,
          fps: 16,
          steps: 4,
          cfg: 1.0,
          shift: 5.0,
          useLightningLora: true,
          tiledVae: true,
        },
        frameGen: {
          enabled: true,
          backend: 'rife-ncnn-vulkan',
          model: 'rife-v4.26',
          inbetweens: 1,
        },
      },
      {
        id: 'shot_action_sheet',
        type: 'contact_sheet',
        src: 'assets/chase_3x3.png',
        grid: { cols: 3, rows: 3 },
        sourceFps: 5,
        frameGen: {
          enabled: true,
          model: 'rife-v4.6',
          inbetweens: 3,
        },
      },
    ],
  };
}

describe('renderPresets: constants & getRenderPreset', () => {
  it('defines DRAFT_RENDER_PRESET with fast 832x480 4-step LoRA and post passes disabled', () => {
    expect(DRAFT_RENDER_PRESET.stage).toBe('draft');
    expect(DRAFT_RENDER_PRESET.videoGen).toEqual({
      width: 832,
      height: 480,
      maxFrames: 49,
      maxS2VFrames: DEFAULT_MAX_S2V_FRAMES,
      useLightningLora: true,
      steps: 4,
      cfg: 1.0,
      shift: 5.0,
      tiledVae: true,
    });
    expect(DRAFT_RENDER_PRESET.lipSync.enabled).toBe(false);
    expect(DRAFT_RENDER_PRESET.upscale.enabled).toBe(false);
    expect(DRAFT_RENDER_PRESET.frameGen.enabled).toBe(false);
    expect(DRAFT_RENDER_PRESET.vfxOverrides).toEqual({
      filmicToneMap: 0,
      halation: 0,
      casSharpen: 0,
    });
    expect(DRAFT_RENDER_PRESET.export).toEqual({ resolution: '720p', fps: 30 });
  });

  it('defines FINAL_RENDER_PRESET with 1024x576 20-step un-distilled Wan 2.2, lip-sync, 2x upscale, RIFE, and filmic VFX', () => {
    expect(FINAL_RENDER_PRESET.stage).toBe('final');
    expect(FINAL_RENDER_PRESET.videoGen).toEqual({
      width: 1024,
      height: 576,
      maxFrames: 81,
      maxS2VFrames: DEFAULT_MAX_S2V_FRAMES,
      useLightningLora: false,
      steps: 20,
      cfg: 3.5,
      shift: 8.0,
      tiledVae: true,
    });
    expect(FINAL_RENDER_PRESET.lipSync).toEqual({ enabled: true, backend: 'latentsync' });
    expect(FINAL_RENDER_PRESET.upscale).toEqual({
      enabled: true,
      scale: 2,
      stage: 'post',
      model: 'realesr-animevideov3',
    });
    expect(FINAL_RENDER_PRESET.frameGen).toEqual({
      enabled: true,
      model: 'rife-v4.26',
      inbetweens: 1,
    });
    expect(FINAL_RENDER_PRESET.vfxOverrides).toEqual({
      filmicToneMap: 0.45,
      halation: 0.22,
      casSharpen: 0.15,
    });
    expect(FINAL_RENDER_PRESET.export).toEqual({ resolution: '1080p', fps: 30 });
  });

  it('exposes RENDER_PRESETS map and returns defensive clones from getRenderPreset', () => {
    expect(RENDER_PRESETS.draft.stage).toBe('draft');
    expect(RENDER_PRESETS.final.stage).toBe('final');

    const copy = getRenderPreset('final');
    copy.videoGen.steps = 99;
    copy.vfxOverrides.filmicToneMap = 0.99;

    expect(FINAL_RENDER_PRESET.videoGen.steps).toBe(20);
    expect(FINAL_RENDER_PRESET.vfxOverrides.filmicToneMap).toBe(0.45);
  });
});

describe('renderPresets: parseRenderStage', () => {
  it('defaults undefined or blank input to draft and normalizes case/whitespace', () => {
    expect(parseRenderStage(undefined)).toBe('draft');
    expect(parseRenderStage('')).toBe('draft');
    expect(parseRenderStage('   ')).toBe('draft');
    expect(parseRenderStage('draft')).toBe('draft');
    expect(parseRenderStage('DRAFT')).toBe('draft');
    expect(parseRenderStage('  Final  ')).toBe('final');
  });

  it('throws a descriptive error for unknown render stage names', () => {
    expect(() => parseRenderStage('ultra')).toThrow(/Invalid render stage/i);
    expect(() => parseRenderStage('preview')).toThrow(/draft, final/i);
  });
});

describe('renderPresets: applyRenderPresetToManifest', () => {
  it('is strictly non-mutating and leaves the original manifest untouched', () => {
    const original = makeDialogueManifest();
    const snapshot = JSON.stringify(original);

    const drafted = applyRenderPresetToManifest(original, 'draft');
    const finalized = applyRenderPresetToManifest(original, 'final');

    expect(JSON.stringify(original)).toBe(snapshot);
    expect(drafted).not.toBe(original);
    expect(finalized).not.toBe(original);
    expect(drafted.shots[1]).not.toBe(original.shots[1]);
  });

  it('applies DRAFT_RENDER_PRESET cleanly (832x480, 49f cap, 4-step LoRA, 720p, post passes off)', () => {
    const manifest = makeDialogueManifest();
    const result = applyRenderPresetToManifest(manifest, 'draft');

    expect(result.width).toBe(1280);
    expect(result.height).toBe(720);
    expect(result.fps).toBe(30);
    expect(result.defaultVfx?.filmicToneMap).toBe(0);
    expect(result.defaultVfx?.halation).toBe(0);
    expect(result.defaultVfx?.casSharpen).toBe(0);
    expect(result.defaultVfx?.vignette).toBe(0.12);
    expect(result.defaultLipSync).toEqual({ enabled: false, backend: 'latentsync' });
    expect(result.defaultFrameGen?.enabled).toBe(false);
    expect(result.defaultFrameGen?.inbetweens).toBe(0);
    expect(result.defaultFrameGen?.upscale?.enabled).toBe(false);

    const shot = result.shots[1] as FrameSequenceShot;
    expect(shot.videoGen?.width).toBe(832);
    expect(shot.videoGen?.height).toBe(480);
    expect(shot.videoGen?.frames).toBe(49);
    expect(shot.frameCount).toBe(49);
    expect(shot.videoGen?.useLightningLora).toBe(true);
    expect(shot.videoGen?.steps).toBe(4);
    expect(shot.videoGen?.cfg).toBe(1.0);
    expect(shot.videoGen?.shift).toBe(5.0);
    expect(shot.lipSync?.enabled).toBe(false);
    expect(shot.frameGen?.enabled).toBe(false);
    expect(shot.frameGen?.upscale?.enabled).toBe(false);
    // Shot-level VFX keys that existed are also zeroed for fast draft export
    expect(shot.vfx?.casSharpen).toBe(0);
    expect(shot.vfx?.filmicToneMap).toBe(0);
    expect(shot.vfx?.halation).toBe(0);

    expect(validateProjectManifest(result).valid).toBe(true);
  });

  it('applies FINAL_RENDER_PRESET cleanly (1024x576, 81f, 20-step un-distilled, lip-sync, 2x upscale, RIFE, filmic VFX)', () => {
    const manifest = makeDialogueManifest();
    const result = applyRenderPresetToManifest(manifest, 'final');

    expect(result.width).toBe(1920);
    expect(result.height).toBe(1080);
    expect(result.fps).toBe(30);
    expect(result.defaultVfx?.filmicToneMap).toBe(0.45);
    expect(result.defaultVfx?.halation).toBe(0.22);
    expect(result.defaultVfx?.casSharpen).toBe(0.15);
    expect(result.defaultLipSync).toEqual({ enabled: true, backend: 'latentsync' });
    expect(result.defaultFrameGen?.enabled).toBe(true);
    expect(result.defaultFrameGen?.model).toBe('rife-v4.26');
    expect(result.defaultFrameGen?.inbetweens).toBe(1);
    expect(result.defaultFrameGen?.upscale).toEqual({
      enabled: true,
      scale: 2,
      stage: 'post',
      model: 'realesr-animevideov3',
    });

    const shot = result.shots[1] as FrameSequenceShot;
    expect(shot.videoGen?.width).toBe(1024);
    expect(shot.videoGen?.height).toBe(576);
    expect(shot.videoGen?.frames).toBe(81);
    expect(shot.videoGen?.useLightningLora).toBe(false);
    expect(shot.videoGen?.steps).toBe(20);
    expect(shot.videoGen?.cfg).toBe(3.5);
    expect(shot.videoGen?.shift).toBe(8.0);
    expect(shot.videoGen?.tiledVae).toBe(true);
    expect(shot.lipSync).toEqual({ enabled: true, backend: 'latentsync' });
    expect(shot.frameGen?.enabled).toBe(true);
    expect(shot.frameGen?.inbetweens).toBe(1);
    expect(shot.frameGen?.upscale?.enabled).toBe(true);
    expect(shot.frameGen?.upscale?.scale).toBe(2);
    expect(shot.frameGen?.upscale?.stage).toBe('post');

    expect(validateProjectManifest(result).valid).toBe(true);
  });

  it('snaps non-4k+1 shot frame counts and custom maxFrames caps to valid Wan 2.2 4k+1 counts', () => {
    const manifest = makeDialogueManifest();
    const shot = manifest.shots[1] as FrameSequenceShot;
    shot.videoGen!.frames = 62; // non-4k+1

    const finalSnapped = applyRenderPresetToManifest(manifest, 'final');
    const finalShot = finalSnapped.shots[1] as FrameSequenceShot;
    expect(isValidWanFrameCount(finalShot.videoGen!.frames)).toBe(true);
    expect(finalShot.videoGen!.frames).toBe(61);
    expect(finalShot.frameCount).toBe(61);

    const capped = applyRenderPresetToManifest(manifest, 'final', { maxFrames: 36 });
    const cappedShot = capped.shots[1] as FrameSequenceShot;
    expect(isValidWanFrameCount(cappedShot.videoGen!.frames)).toBe(true);
    expect(cappedShot.videoGen!.frames).toBe(37);
    expect(validateProjectManifest(capped).valid).toBe(true);
  });

  it('supports fastLora override on final stage (switches cleanly back to 4-step LoRA while keeping 1024x576 & post passes)', () => {
    const manifest = makeDialogueManifest();
    const result = applyRenderPresetToManifest(manifest, 'final', { fastLora: true });
    const shot = result.shots[1] as FrameSequenceShot;

    expect(shot.videoGen?.width).toBe(1024);
    expect(shot.videoGen?.height).toBe(576);
    expect(shot.videoGen?.useLightningLora).toBe(true);
    expect(shot.videoGen?.steps).toBe(4);
    expect(shot.videoGen?.cfg).toBe(1.0);
    expect(shot.videoGen?.shift).toBe(5.0);
    expect(shot.lipSync?.enabled).toBe(true);
    expect(shot.frameGen?.enabled).toBe(true);
  });

  it('supports skipLipSync, lipSyncBackend, skipUpscale, and withRife overrides cleanly', () => {
    const manifest = makeDialogueManifest();

    const finalNoLipNoUp = applyRenderPresetToManifest(manifest, 'final', {
      skipLipSync: true,
      skipUpscale: true,
      lipSyncBackend: 'musetalk',
    });
    const finalShot = finalNoLipNoUp.shots[1] as FrameSequenceShot;
    expect(finalShot.lipSync).toEqual({ enabled: false, backend: 'musetalk' });
    expect(finalShot.frameGen?.upscale?.enabled).toBe(false);
    expect(finalShot.frameGen?.enabled).toBe(true);

    const draftWithRife = applyRenderPresetToManifest(manifest, 'draft', { withRife: true });
    const draftShot = draftWithRife.shots[1] as FrameSequenceShot;
    expect(draftShot.frameGen?.enabled).toBe(true);
    expect(draftShot.frameGen?.inbetweens).toBe(1);
    expect(draftShot.videoGen?.width).toBe(832);
    expect(validateProjectManifest(draftWithRife).valid).toBe(true);
  });

  it('supports skipVfx and custom partial vfxOverrides', () => {
    const manifest = makeDialogueManifest();

    const kept = applyRenderPresetToManifest(manifest, 'draft', { skipVfx: true });
    expect(kept.defaultVfx?.casSharpen).toBe(0.25);
    expect((kept.shots[1] as FrameSequenceShot).vfx?.filmicToneMap).toBe(0.5);

    const customVfx = applyRenderPresetToManifest(manifest, 'final', {
      vfxOverrides: { filmicToneMap: 0.6, halation: 0.1 },
    });
    expect(customVfx.defaultVfx?.filmicToneMap).toBe(0.6);
    expect(customVfx.defaultVfx?.halation).toBe(0.1);
    expect(customVfx.defaultVfx?.casSharpen).toBe(0.15);
  });

  it('updates contact_sheet frameGen settings alongside frame_sequence shots', () => {
    const manifest = makeDialogueManifest();
    const draft = applyRenderPresetToManifest(manifest, 'draft');
    const final = applyRenderPresetToManifest(manifest, 'final');

    const draftSheet = draft.shots[2];
    const finalSheet = final.shots[2];
    if (draftSheet.type !== 'contact_sheet' || finalSheet.type !== 'contact_sheet') {
      throw new Error('Expected contact_sheet at index 2');
    }

    expect(draftSheet.frameGen?.enabled).toBe(false);
    expect(draftSheet.frameGen?.inbetweens).toBe(0);
    expect(finalSheet.frameGen?.enabled).toBe(true);
    expect(finalSheet.frameGen?.model).toBe('rife-v4.26');
    expect(finalSheet.frameGen?.inbetweens).toBe(1);
    expect(finalSheet.frameGen?.upscale?.enabled).toBe(true);
  });
});

describe('schema validation: filmicToneMap, halation, and lipSync', () => {
  it('accepts valid filmicToneMap, halation, defaultLipSync, and shot.lipSync fields', () => {
    const manifest = makeDialogueManifest();
    manifest.defaultVfx = {
      filmicToneMap: 0.45,
      halation: 0.22,
      casSharpen: 0.15,
    };
    manifest.defaultLipSync = {
      enabled: true,
      backend: 'latentsync',
      inferenceSteps: 20,
      guidanceScale: 1.5,
      padPx: 12,
    };
    (manifest.shots[1] as FrameSequenceShot).lipSync = {
      enabled: true,
      backend: 'musetalk',
      audioTrackId: 'vo_01',
      inferenceSteps: 16,
      guidanceScale: 2.0,
      padPx: 8,
    };

    const res = validateProjectManifest(manifest);
    expect(res.valid).toBe(true);
    expect(res.errors).toEqual([]);
  });

  it('rejects out-of-range filmicToneMap and halation values on defaultVfx and shot.vfx', () => {
    const manifest = makeDialogueManifest();
    manifest.defaultVfx = {
      filmicToneMap: 1.25,
      halation: -0.1,
    };
    manifest.shots[1].vfx = {
      filmicToneMap: Number.NaN,
      halation: 2.0,
    };

    const res = validateProjectManifest(manifest);
    expect(res.valid).toBe(false);
    expect(res.errors.some((e) => e.includes('defaultVfx.filmicToneMap'))).toBe(true);
    expect(res.errors.some((e) => e.includes('defaultVfx.halation'))).toBe(true);
    expect(res.errors.some((e) => e.includes('shots[1].vfx.filmicToneMap'))).toBe(true);
    expect(res.errors.some((e) => e.includes('shots[1].vfx.halation'))).toBe(true);
  });

  it('rejects invalid defaultLipSync and shot.lipSync configurations', () => {
    const manifest = makeDialogueManifest();
    manifest.defaultLipSync = {
      enabled: 'yes' as unknown as boolean,
      backend: '',
      audioTrackId: '   ',
      inferenceSteps: 0,
      guidanceScale: -1,
      padPx: -4,
    };
    (manifest.shots[1] as FrameSequenceShot).lipSync = {
      enabled: true,
      backend: 'latentsync',
      inferenceSteps: 12.5,
      guidanceScale: Number.POSITIVE_INFINITY,
    };

    const res = validateProjectManifest(manifest);
    expect(res.valid).toBe(false);
    expect(res.errors.some((e) => e.includes('defaultLipSync.enabled'))).toBe(true);
    expect(res.errors.some((e) => e.includes('defaultLipSync.backend'))).toBe(true);
    expect(res.errors.some((e) => e.includes('defaultLipSync.audioTrackId'))).toBe(true);
    expect(res.errors.some((e) => e.includes('defaultLipSync.inferenceSteps'))).toBe(true);
    expect(res.errors.some((e) => e.includes('defaultLipSync.guidanceScale'))).toBe(true);
    expect(res.errors.some((e) => e.includes('defaultLipSync.padPx'))).toBe(true);
    expect(res.errors.some((e) => e.includes('shots[1].lipSync.inferenceSteps'))).toBe(true);
    expect(res.errors.some((e) => e.includes('shots[1].lipSync.guidanceScale'))).toBe(true);
  });
});

describe('S2V frame math, renderPresets S2V handling, and schema validation', () => {
  it('computeS2VFrameCount computes real-time 4k+1 frames clamped to [5, maxFrames]', () => {
    expect(computeS2VFrameCount(0)).toBe(5);
    expect(computeS2VFrameCount(-2)).toBe(5);
    expect(computeS2VFrameCount(0.1)).toBe(5);
    expect(computeS2VFrameCount(3.0)).toBe(49);
    expect(computeS2VFrameCount(5.0)).toBe(81);
    expect(computeS2VFrameCount(5.5)).toBe(89);
    expect(computeS2VFrameCount(6.0)).toBe(97);
    expect(computeS2VFrameCount(10.0)).toBe(97);
    expect(computeS2VFrameCount(6.0, 16, 81)).toBe(81);
    expect(computeS2VFrameCount(6.0, 16, 80)).toBe(77);

    for (const dur of [0.25, 1.3, 2.7, 4.4, 5.8, 7.5]) {
      const f = computeS2VFrameCount(dur, 16, 97);
      expect(isValidWanFrameCount(f)).toBe(true);
      expect(f).toBeGreaterThanOrEqual(5);
      expect(f).toBeLessThanOrEqual(97);
    }
  });

  it('preserves real-time 4k+1 S2V frames with 4-step LoRA in draft while capping non-S2V shots at 49', () => {
    const manifest = makeDialogueManifest();
    manifest.shots.push({
      id: 'shot_s2v_close',
      type: 'frame_sequence',
      framesDir: '.videogen/shot_s2v_close/frames',
      frameCount: 81,
      sourceFps: 16,
      durationSec: 5.5,
      videoGen: {
        enabled: true,
        backend: 'comfyui-wan22',
        mode: 's2v',
        prompt: 'Close-up speaker delivering dialogue naturally.',
        inputImage: 'assets/hero_close.png',
        inputAudio: 'audio/voiceovers/line_close.wav',
        width: 1024,
        height: 576,
        frames: 81,
        fps: 16,
      },
    });
    manifest.audioTracks = [
      {
        id: 'vo_close',
        type: 'external',
        role: 'voiceover',
        src: 'audio/voiceovers/line_close.wav',
        startSec: 7.2,
        durationSec: 5.5,
        shotId: 'shot_s2v_close',
      },
    ];

    const draft = applyRenderPresetToManifest(manifest, 'draft');
    const i2vShot = draft.shots[1] as FrameSequenceShot;
    const s2vShot = draft.shots[3] as FrameSequenceShot;

    // Non-S2V shot capped at 49 frames
    expect(i2vShot.videoGen?.mode).toBe('i2v');
    expect(i2vShot.videoGen?.frames).toBe(49);
    expect(i2vShot.frameCount).toBe(49);

    // S2V shot runs at 832x480 with 4-step LoRA and preserves real-time 89f (5.5s @ 16 FPS)
    expect(s2vShot.videoGen?.mode).toBe('s2v');
    expect(s2vShot.videoGen?.width).toBe(832);
    expect(s2vShot.videoGen?.height).toBe(480);
    expect(s2vShot.videoGen?.frames).toBe(89);
    expect(s2vShot.frameCount).toBe(89);
    expect(s2vShot.videoGen?.useLightningLora).toBe(true);
    expect(s2vShot.videoGen?.steps).toBe(4);
    expect(s2vShot.videoGen?.cfg).toBe(1.0);
    expect(s2vShot.videoGen?.shift).toBe(5.0);
    expect(s2vShot.lipSync?.enabled).toBe(false);
    expect(validateProjectManifest(draft).valid).toBe(true);
  });

  it('runs S2V shots at 1024x576 un-distilled 20-step in final and disables redundant post-pass lipSync on S2V only', () => {
    const manifest = makeDialogueManifest();
    manifest.shots.push({
      id: 'shot_s2v_solo',
      type: 'frame_sequence',
      framesDir: '.videogen/shot_s2v_solo/frames',
      frameCount: 81,
      sourceFps: 16,
      durationSec: 5.5,
      videoGen: {
        enabled: true,
        backend: 'comfyui-wan22',
        mode: 's2v',
        prompt: 'Solo speaker portrait synced to audio.',
        inputImage: 'assets/hero_solo.png',
        inputAudio: 'audio/voiceovers/solo.wav',
        width: 832,
        height: 480,
        frames: 81,
        fps: 16,
      },
    });

    const finalManifest = applyRenderPresetToManifest(manifest, 'final');
    const i2vShot = finalManifest.shots[1] as FrameSequenceShot;
    const s2vShot = finalManifest.shots[3] as FrameSequenceShot;

    // I2V shot still gets post-pass lipSync enabled
    expect(i2vShot.lipSync?.enabled).toBe(true);
    expect(i2vShot.videoGen?.frames).toBe(81);

    // S2V shot gets 1024x576, real-time 89f, 20-step un-distilled, and lipSync disabled
    expect(s2vShot.videoGen?.width).toBe(1024);
    expect(s2vShot.videoGen?.height).toBe(576);
    expect(s2vShot.videoGen?.frames).toBe(89);
    expect(s2vShot.frameCount).toBe(89);
    expect(s2vShot.videoGen?.useLightningLora).toBe(false);
    expect(s2vShot.videoGen?.steps).toBe(20);
    expect(s2vShot.videoGen?.cfg).toBe(3.5);
    expect(s2vShot.videoGen?.shift).toBe(8.0);
    expect(s2vShot.lipSync?.enabled).toBe(false);
    expect(s2vShot.frameGen?.enabled).toBe(true);
    expect(s2vShot.frameGen?.upscale?.enabled).toBe(true);

    // fastLora override still switches S2V to 4-step while keeping lipSync disabled
    const finalFast = applyRenderPresetToManifest(manifest, 'final', { fastLora: true });
    const s2vFast = finalFast.shots[3] as FrameSequenceShot;
    expect(s2vFast.videoGen?.useLightningLora).toBe(true);
    expect(s2vFast.videoGen?.steps).toBe(4);
    expect(s2vFast.lipSync?.enabled).toBe(false);
    expect(validateProjectManifest(finalManifest).valid).toBe(true);
  });

  it('autoS2VForDialogue promotes I2V shots with matched voiceover tracks only when explicitly enabled', () => {
    const manifest = makeDialogueManifest();
    manifest.audioTracks = [
      {
        id: 'vo_01',
        type: 'external',
        role: 'voiceover',
        src: 'audio/voiceovers/dialogue_01.wav',
        startSec: 2.2,
        durationSec: 4.5,
        shotId: 'shot_dialogue_01',
      },
    ];

    // Default (autoS2VForDialogue omitted / false) preserves I2V unchanged
    const defaultDraft = applyRenderPresetToManifest(manifest, 'draft');
    expect((defaultDraft.shots[1] as FrameSequenceShot).videoGen?.mode).toBe('i2v');
    expect((defaultDraft.shots[1] as FrameSequenceShot).videoGen?.frames).toBe(49);

    // Explicit autoS2VForDialogue: true promotes matched I2V shot to S2V with audio-sized frames
    const autoDraft = applyRenderPresetToManifest(manifest, 'draft', {
      autoS2VForDialogue: true,
    });
    const promotedDraft = autoDraft.shots[1] as FrameSequenceShot;
    expect(promotedDraft.videoGen?.mode).toBe('s2v');
    expect(promotedDraft.videoGen?.inputAudio).toBe('audio/voiceovers/dialogue_01.wav');
    expect(promotedDraft.videoGen?.frames).toBe(73); // ceil(4.5 * 16) + 1 = 73 (4*18 + 1)
    expect(validateProjectManifest(autoDraft).valid).toBe(true);

    const autoFinal = applyRenderPresetToManifest(manifest, 'final', {
      autoS2VForDialogue: true,
    });
    const promotedFinal = autoFinal.shots[1] as FrameSequenceShot;
    expect(promotedFinal.videoGen?.mode).toBe('s2v');
    expect(promotedFinal.lipSync?.enabled).toBe(false);
    expect(validateProjectManifest(autoFinal).valid).toBe(true);
  });

  it('schema validation accepts valid mode="s2v" with inputImage and inputAudio', () => {
    const manifest = makeDialogueManifest();
    const shot = manifest.shots[1] as FrameSequenceShot;
    shot.videoGen = {
      ...shot.videoGen!,
      mode: 's2v',
      inputImage: 'assets/hero_01.png',
      inputAudio: 'audio/voiceovers/line_01.wav',
    };

    const res = validateProjectManifest(manifest);
    expect(res.valid).toBe(true);
    expect(res.errors).toEqual([]);
  });

  it('schema validation rejects mode="s2v" when inputImage or inputAudio is missing or empty', () => {
    const missingAudioManifest = makeDialogueManifest();
    (missingAudioManifest.shots[1] as FrameSequenceShot).videoGen = {
      ...(missingAudioManifest.shots[1] as FrameSequenceShot).videoGen!,
      mode: 's2v',
      inputImage: 'assets/hero_01.png',
      inputAudio: undefined,
    };
    const resNoAudio = validateProjectManifest(missingAudioManifest);
    expect(resNoAudio.valid).toBe(false);
    expect(resNoAudio.errors.some((e) => e.includes('videoGen.inputAudio'))).toBe(true);

    const missingImageManifest = makeDialogueManifest();
    (missingImageManifest.shots[1] as FrameSequenceShot).videoGen = {
      ...(missingImageManifest.shots[1] as FrameSequenceShot).videoGen!,
      mode: 's2v',
      inputImage: '   ',
      inputAudio: 'audio/voiceovers/line_01.wav',
    };
    const resNoImage = validateProjectManifest(missingImageManifest);
    expect(resNoImage.valid).toBe(false);
    expect(resNoImage.errors.some((e) => e.includes('videoGen.inputImage'))).toBe(true);
  });

  it('uses shot.durationSec when S2V specifies a custom padded driver inputAudio distinct from the voiceover track', () => {
    const manifest = makeDialogueManifest();
    const shot = manifest.shots[1] as FrameSequenceShot;
    shot.durationSec = 5.0;
    shot.videoGen = {
      ...shot.videoGen!,
      mode: 's2v',
      inputImage: 'assets/hero_cj.png',
      inputAudio: 'audio/voiceovers/cj-s2v-driver.wav',
      frames: 81,
    };
    manifest.audioTracks = [
      {
        id: 'vo_cj',
        type: 'external',
        role: 'voiceover',
        src: 'audio/voiceovers/cj-original.wav',
        startSec: 3.1,
        durationSec: 3.04,
        shotId: shot.id,
      },
    ];

    const draft = applyRenderPresetToManifest(manifest, 'draft');
    const draftShot = draft.shots[1] as FrameSequenceShot;
    // Must size to shot.durationSec (5.0s -> 81f), NOT truncate to unpadded voice clip (3.04s -> 53f)
    expect(draftShot.videoGen?.frames).toBe(81);
    expect(draftShot.frameCount).toBe(81);
  });
});
