import { existsSync } from 'node:fs';
import { mkdir, mkdtemp, readFile, rm, writeFile } from 'node:fs/promises';
import os from 'node:os';
import path from 'node:path';
import sharp from 'sharp';
import { afterEach, describe, expect, it } from 'vitest';
import type { ProjectManifest } from '../../src/core/types.js';
import { readPngColorType } from '../../src/framegen/rifeNcnn.js';
import type { ExecRunner } from '../../src/framegen/toolManager.js';
import {
  buildLatentSyncCommandArgs,
  buildLipSyncRuntimeEnv,
  buildMuseTalkCommandArgs,
  buildWan22S2VWorkflow,
  getLipSyncBackend,
  listLipSyncBackends,
  matchShotVoiceoverTrack,
  normalizeOutputFramesToRgb24,
  probeLipSyncBackends,
  registerLipSyncBackend,
  requireLipSyncBackend,
  resolveLipSyncPaths,
  runProjectLipSync,
  unregisterLipSyncBackend,
  WAN22_S2V_DEFAULT_AUDIO_ENCODER,
  WAN22_S2V_DEFAULT_UNET,
  type LipSyncBackend,
  type LipSyncShotMetadata,
} from '../../src/lipsync/index.js';
import { WAN22_MODEL_FILENAMES } from '../../src/videogen/runtimeManager.js';

const tempDirs: string[] = [];

async function makeTempDir(prefix: string): Promise<string> {
  const dir = await mkdtemp(path.join(os.tmpdir(), prefix));
  tempDirs.push(dir);
  return dir;
}

async function writeRgbaPng(filePath: string, width = 32, height = 24): Promise<void> {
  const buf = await sharp({
    create: {
      width,
      height,
      channels: 4,
      background: { r: 220, g: 80, b: 140, alpha: 0.75 },
    },
  })
    .png()
    .toBuffer();
  await writeFile(filePath, buf);
}

async function writeRgb24Png(filePath: string, width = 32, height = 24): Promise<void> {
  const buf = await sharp({
    create: {
      width,
      height,
      channels: 3,
      background: { r: 40, g: 160, b: 210 },
    },
  })
    .removeAlpha()
    .toColourspace('srgb')
    .png({ compressionLevel: 6, palette: false })
    .toBuffer();
  await writeFile(filePath, buf);
}

async function writeStubFile(filePath: string, contents = 'stub'): Promise<void> {
  await mkdir(path.dirname(filePath), { recursive: true });
  await writeFile(filePath, contents, 'utf8');
}

function makeSampleManifest(): ProjectManifest {
  return {
    version: 1,
    id: 'dialogue-test',
    title: 'Dialogue Cutscene Test',
    theme: 'cinema-clean',
    width: 1024,
    height: 576,
    fps: 30,
    shots: [
      {
        id: 'shot-title',
        type: 'title_card',
        durationSec: 2.0,
        title: 'ACT I',
      },
      {
        id: 'shot-dialogue-explicit',
        type: 'frame_sequence',
        framesDir: '.videogen/shot-dialogue-explicit',
        frameCount: 4,
        sourceFps: 16,
        durationSec: 5.0,
      },
      {
        id: 'shot-broll-silent',
        type: 'frame_sequence',
        framesDir: '.videogen/shot-broll-silent',
        frameCount: 4,
        sourceFps: 16,
        durationSec: 3.0,
      },
      {
        id: 'shot-dialogue-overlap',
        type: 'frame_sequence',
        framesDir: '.videogen/shot-dialogue-overlap',
        frameCount: 4,
        sourceFps: 16,
        durationSec: 4.0,
      },
    ],
    audioTracks: [
      {
        id: 'bgm-01',
        type: 'procedural',
        role: 'bgm',
        cue: 'cinematic-drone',
        startSec: 0,
        durationSec: 14,
      },
      {
        id: 'vo-01',
        type: 'external',
        role: 'voiceover',
        src: 'audio/voiceovers/vo_01.wav',
        shotId: 'shot-dialogue-explicit',
        startSec: 2.25,
        durationSec: 3.8,
        speaker: 'Alice',
      },
      {
        id: 'vo-02',
        type: 'external',
        role: 'voiceover',
        src: 'audio/voiceovers/vo_02.wav',
        // Deliberately omit shotId to exercise timeline overlap matching [10.0, 14.0)
        startSec: 10.4,
        durationSec: 2.9,
        speaker: 'Bob',
      },
    ],
  };
}

afterEach(async () => {
  while (tempDirs.length > 0) {
    const dir = tempDirs.pop();
    if (dir) {
      await rm(dir, { recursive: true, force: true });
    }
  }
});

describe('LipSync Backend Registry', () => {
  it('auto-registers latentsync, musetalk, and wan22-s2v built-in backends', () => {
    const ids = listLipSyncBackends().map((b) => b.id);
    expect(ids).toContain('latentsync');
    expect(ids).toContain('musetalk');
    expect(ids).toContain('wan22-s2v');
    expect(getLipSyncBackend('latentsync')?.id).toBe('latentsync');
    expect(getLipSyncBackend()?.id).toBe('latentsync');
    expect(getLipSyncBackend('musetalk')?.id).toBe('musetalk');
    expect(getLipSyncBackend('wan22-s2v')?.id).toBe('wan22-s2v');
  });

  it('supports registering, resolving, and unregistering a custom LipSyncBackend', async () => {
    const customId = 'custom-lipsync-test';
    const customBackend: LipSyncBackend = {
      id: customId,
      displayName: 'Custom Test Lip-Sync',
      async probe() {
        return {
          backend: customId,
          installed: true,
          repoDir: '/mock/custom',
          weightsReady: true,
          pythonPath: '/mock/python',
          notes: ['ready'],
        };
      },
      async run(req) {
        return {
          shotId: req.shotId,
          backend: customId,
          inputFramesDir: req.inputFramesDir,
          outputFramesDir: req.outputFramesDir,
          audioPath: req.audioPath,
          frameCount: 1,
          width: 32,
          height: 24,
          durationMs: 1,
          allRgb24: true,
          metadataPath: path.join(req.outputFramesDir, 'lipsync.json'),
        };
      },
    };

    try {
      registerLipSyncBackend(customBackend);
      expect(getLipSyncBackend(customId)).toBe(customBackend);
      expect(requireLipSyncBackend(customId)).toBe(customBackend);
      expect(listLipSyncBackends().some((b) => b.id === customId)).toBe(true);
    } finally {
      expect(unregisterLipSyncBackend(customId)).toBe(true);
    }

    expect(getLipSyncBackend(customId)).toBeUndefined();
    expect(() => requireLipSyncBackend(customId)).toThrow(/not registered/i);
  });

  it('rejects registering a backend with an empty id', () => {
    expect(() =>
      registerLipSyncBackend({
        id: '   ',
        displayName: 'Invalid',
        probe: async () => ({
          backend: 'invalid',
          installed: false,
          repoDir: '',
          weightsReady: false,
          pythonPath: '',
          notes: [],
        }),
        run: async () => {
          throw new Error('unused');
        },
      }),
    ).toThrow(/non-empty string id/i);
  });
});

describe('resolveLipSyncPaths & buildLipSyncRuntimeEnv', () => {
  it('places all lip-sync paths strictly inside <repoRoot>/.runtime/lipsync/', () => {
    const repoRoot = path.resolve('d:/frame_gen_project');
    const paths = resolveLipSyncPaths(repoRoot, undefined, {
      env: {},
      platform: 'win32',
    });

    expect(paths.runtimeDir).toBe(path.resolve(repoRoot, '.runtime'));
    expect(paths.lipsyncRoot).toBe(path.join(paths.runtimeDir, 'lipsync'));
    expect(paths.latentSyncDir).toBe(path.join(paths.lipsyncRoot, 'LatentSync'));
    expect(paths.museTalkDir).toBe(path.join(paths.lipsyncRoot, 'MuseTalk'));
    expect(paths.cacheDir).toBe(path.join(paths.lipsyncRoot, 'cache'));
    expect(paths.venvPython).toBe(path.join(paths.runtimeDir, 'venv', 'Scripts', 'python.exe'));
  });

  it('respects VIDEOGEN_RUNTIME_DIR env override and POSIX venv binary layout', () => {
    const customRuntime = path.resolve('/mnt/fast-nvme/studio-runtime');
    const paths = resolveLipSyncPaths('/workspace/repo', undefined, {
      env: { VIDEOGEN_RUNTIME_DIR: customRuntime },
      platform: 'linux',
    });

    expect(paths.runtimeDir).toBe(customRuntime);
    expect(paths.lipsyncRoot).toBe(path.join(customRuntime, 'lipsync'));
    expect(paths.latentSyncDir).toBe(path.join(customRuntime, 'lipsync', 'LatentSync'));
    expect(paths.museTalkDir).toBe(path.join(customRuntime, 'lipsync', 'MuseTalk'));
    expect(paths.venvPython).toBe(path.join(customRuntime, 'venv', 'bin', 'python'));
  });

  it('pins caches and temp directories strictly inside runtimeDir via buildLipSyncRuntimeEnv', () => {
    const runtimeDir = path.resolve('d:/frame_gen_project/.runtime');
    const env = buildLipSyncRuntimeEnv(runtimeDir, { TEMP: 'C:\\Temp', TMP: 'C:\\Temp' });

    expect(env.HF_HOME).toBe(path.join(runtimeDir, 'cache', 'hf'));
    expect(env.TEMP).toBe(path.join(runtimeDir, 'cache', 'tmp'));
    expect(env.TMP).toBe(path.join(runtimeDir, 'cache', 'tmp'));
    expect(env.LIPSYNC_CACHE_DIR).toBe(path.join(runtimeDir, 'lipsync', 'cache'));
    expect(env.GPU_RESOURCE_CACHE_SIZE).toBe('0');
  });
});

describe('matchShotVoiceoverTrack', () => {
  it('matches an explicit shotId voiceover track with exact offset and duration', () => {
    const manifest = makeSampleManifest();
    const projectDir = path.resolve('/projects/dialogue-test');
    const matched = matchShotVoiceoverTrack(manifest, 'shot-dialogue-explicit', projectDir);

    expect(matched).not.toBeNull();
    expect(matched?.track.id).toBe('vo-01');
    expect(matched?.audioPath).toBe(path.resolve(projectDir, 'audio/voiceovers/vo_01.wav'));
    // shot-dialogue-explicit starts at 2.0s; vo-01 starts at 2.25s -> offset 0.25s
    expect(matched?.offsetInShotSec).toBeCloseTo(0.25, 5);
    expect(matched?.durationSec).toBeCloseTo(3.8, 5);
  });

  it('falls back to timeline window overlap when track.shotId is omitted', () => {
    const manifest = makeSampleManifest();
    const projectDir = path.resolve('/projects/dialogue-test');
    const matched = matchShotVoiceoverTrack(manifest, 'shot-dialogue-overlap', projectDir);

    expect(matched).not.toBeNull();
    expect(matched?.track.id).toBe('vo-02');
    expect(matched?.audioPath).toBe(path.resolve(projectDir, 'audio/voiceovers/vo_02.wav'));
    // shot-dialogue-overlap spans [10.0, 14.0); vo-02 starts at 10.4 -> offset 0.4s
    expect(matched?.offsetInShotSec).toBeCloseTo(0.4, 5);
    expect(matched?.durationSec).toBeCloseTo(2.9, 5);
  });

  it('returns null cleanly for non-dialogue shots and unknown shot IDs', () => {
    const manifest = makeSampleManifest();
    const projectDir = path.resolve('/projects/dialogue-test');

    expect(matchShotVoiceoverTrack(manifest, 'shot-broll-silent', projectDir)).toBeNull();
    expect(matchShotVoiceoverTrack(manifest, 'shot-title', projectDir)).toBeNull();
    expect(matchShotVoiceoverTrack(manifest, 'does-not-exist', projectDir)).toBeNull();
  });
});

describe('Command & Workflow Builders', () => {
  it('builds exact LatentSync 1.6 CLI args with inference steps and guidance scale', () => {
    const repoDir = path.resolve('d:/frame_gen_project/.runtime/lipsync/LatentSync');
    const args = buildLatentSyncCommandArgs({
      repoDir,
      inputFramesDir: 'd:/proj/.videogen/shot1',
      audioPath: 'd:/proj/audio/voiceovers/vo1.wav',
      outputFramesDir: 'd:/proj/.lipsync/shot1',
      fps: 16,
      inferenceSteps: 25,
      guidanceScale: 2.0,
      seed: 123,
      audioOffsetSec: 0.25,
      audioDurationSec: 3.5,
    });

    expect(args[0]).toBe(path.join(repoDir, 'scripts', 'inference.py'));
    expect(args).toContain('--unet_config_path');
    expect(args).toContain('--inference_ckpt_path');
    expect(args).toContain('--video_path');
    expect(args).toContain('d:/proj/.videogen/shot1');
    expect(args).toContain('--audio_path');
    expect(args).toContain('d:/proj/audio/voiceovers/vo1.wav');
    expect(args).toContain('--video_out_path');
    expect(args).toContain('d:/proj/.lipsync/shot1');
    expect(args).toContain('--inference_steps');
    expect(args).toContain('25');
    expect(args).toContain('--guidance_scale');
    expect(args).toContain('2');
    expect(args).toContain('--fps');
    expect(args).toContain('16');
    expect(args).toContain('--seed');
    expect(args).toContain('123');
    expect(args).toContain('--audio_offset');
    expect(args).toContain('--audio_duration');
  });

  it('builds exact MuseTalk v1.5 CLI args with face-region bbox padding', () => {
    const repoDir = path.resolve('d:/frame_gen_project/.runtime/lipsync/MuseTalk');
    const args = buildMuseTalkCommandArgs({
      repoDir,
      inputFramesDir: 'd:/proj/.videogen/shot1',
      audioPath: 'd:/proj/audio/voiceovers/vo1.wav',
      outputFramesDir: 'd:/proj/.lipsync/shot1',
      fps: 16,
      padPx: 12,
      batchSize: 4,
    });

    expect(args[0]).toBe(path.join(repoDir, 'scripts', 'inference.py'));
    expect(args).toContain('--version');
    expect(args).toContain('v15');
    expect(args).toContain('--unet_model_path');
    expect(args).toContain(path.join(repoDir, 'models', 'musetalkV15', 'unet.pth'));
    expect(args).toContain('--video_path');
    expect(args).toContain('--audio_path');
    expect(args).toContain('--result_dir');
    expect(args).toContain('--bbox_shift');
    expect(args).toContain('12');
    expect(args).toContain('--batch_size');
    expect(args).toContain('4');
  });

  it('builds a valid stock ComfyUI 0.46.0 Wan 2.2 S2V workflow graph with VAEDecodeTiled and no invalid audio_scale', () => {
    const built = buildWan22S2VWorkflow({
      heroImageName: 'hero_shot1.png',
      audioName: 'vo_01.wav',
      prompt: 'Close-up character speaking calmly in warm daylight.',
      width: 1024,
      height: 576,
      frames: 50, // snaps to 4k + 1 = 49
      fps: 16,
      steps: 12,
      cfg: 3.0,
      audioScale: 1.15, // deprecated option must be omitted from WanSoundImageToVideo.inputs
      tiledVae: true,
    });

    expect(built.width).toBe(1024);
    expect(built.height).toBe(576);
    expect(built.frames).toBe(49);
    expect(built.useLightningLora).toBe(false);
    expect(built.loraName).toBeUndefined();
    expect(built.tiledVae).toBe(true);
    expect(built.saveNodeId).toBe('14');

    const nodes = Object.values(built.workflow);
    expect(nodes.some((n) => n.class_type === 'LoadImage' && n.inputs.image === 'hero_shot1.png')).toBe(true);
    expect(nodes.some((n) => n.class_type === 'LoadAudio' && n.inputs.audio === 'vo_01.wav')).toBe(true);
    expect(nodes.some((n) => n.class_type === 'AudioEncoderLoader')).toBe(true);
    expect(nodes.some((n) => n.class_type === 'AudioEncoderEncode')).toBe(true);
    expect(nodes.some((n) => n.class_type === 'LoraLoaderModelOnly')).toBe(false);
    expect(nodes.some((n) => n.class_type === 'VAEDecodeTiled')).toBe(true);
    expect(built.workflow[built.saveNodeId]?.class_type).toBe('SaveImage');

    const s2vNode = nodes.find((n) => n.class_type === 'WanSoundImageToVideo');
    expect(s2vNode).toBeDefined();
    expect(s2vNode?.inputs.length).toBe(49);
    expect(s2vNode?.inputs).not.toHaveProperty('audio_scale');
    expect(Object.keys(s2vNode?.inputs ?? {}).sort()).toEqual([
      'audio_encoder_output',
      'batch_size',
      'height',
      'length',
      'negative',
      'positive',
      'ref_image',
      'vae',
      'width',
    ]);
  });

  it('defaults Wan 2.2 S2V un-distilled mode to steps=20, cfg=3.5, shift=8.0 with UNETLoader wired directly to ModelSamplingSD3', () => {
    const built = buildWan22S2VWorkflow({
      heroImageName: 'hero_default.png',
      audioName: 'dialogue.wav',
      prompt: 'Medium close-up speaking naturally.',
    });

    expect(built.useLightningLora).toBe(false);
    expect(built.steps).toBe(20);
    expect(built.cfg).toBe(3.5);
    expect(built.shift).toBe(8.0);
    expect(Object.values(built.workflow).some((n) => n.class_type === 'LoraLoaderModelOnly')).toBe(false);
    expect(built.workflow['10']?.class_type).toBe('ModelSamplingSD3');
    expect(built.workflow['10']?.inputs.model).toEqual(['5', 0]);
    expect(built.workflow['10']?.inputs.shift).toBe(8.0);
    expect(built.workflow['12']?.inputs.steps).toBe(20);
    expect(built.workflow['12']?.inputs.cfg).toBe(3.5);
    expect(built.workflow['11']?.inputs).not.toHaveProperty('audio_scale');
  });

  it('inserts LoraLoaderModelOnly between UNETLoader and ModelSamplingSD3 when useLightningLora is true (defaults steps=4, cfg=1.0, shift=5.0)', () => {
    const built = buildWan22S2VWorkflow({
      heroImageName: 'hero_fast.png',
      audioName: 'dialogue_fast.wav',
      prompt: 'Close-up dialogue with 4-step LightX2V LoRA.',
      useLightningLora: true,
    });

    expect(built.useLightningLora).toBe(true);
    expect(built.loraName).toBe(WAN22_MODEL_FILENAMES.t2vLoraHighNoise);
    expect(built.steps).toBe(4);
    expect(built.cfg).toBe(1.0);
    expect(built.shift).toBe(5.0);
    expect(built.saveNodeId).toBe('14');

    const entries = Object.entries(built.workflow);
    const unetEntry = entries.find(([, node]) => node.class_type === 'UNETLoader');
    const loraEntry = entries.find(([, node]) => node.class_type === 'LoraLoaderModelOnly');
    const samplingEntry = entries.find(([, node]) => node.class_type === 'ModelSamplingSD3');
    const samplerEntry = entries.find(([, node]) => node.class_type === 'KSampler');
    const s2vEntry = entries.find(([, node]) => node.class_type === 'WanSoundImageToVideo');

    expect(unetEntry).toBeDefined();
    expect(loraEntry).toBeDefined();
    expect(samplingEntry).toBeDefined();
    expect(samplerEntry).toBeDefined();
    expect(s2vEntry).toBeDefined();

    expect(loraEntry?.[1].inputs.model).toEqual([unetEntry?.[0], 0]);
    expect(loraEntry?.[1].inputs.lora_name).toBe('wan2.2_t2v_lightx2v_4steps_lora_v1.1_high_noise.safetensors');
    expect(loraEntry?.[1].inputs.strength_model).toBe(1.0);
    expect(samplingEntry?.[1].inputs.model).toEqual([loraEntry?.[0], 0]);
    expect(samplingEntry?.[1].inputs.shift).toBe(5.0);
    expect(samplerEntry?.[1].inputs.steps).toBe(4);
    expect(samplerEntry?.[1].inputs.cfg).toBe(1.0);
    expect(s2vEntry?.[1].inputs).not.toHaveProperty('audio_scale');

    // Verify custom loraName override works cleanly
    const customLoraBuilt = buildWan22S2VWorkflow({
      heroImageName: 'hero_fast.png',
      audioName: 'dialogue_fast.wav',
      prompt: 'Custom LoRA test.',
      useLightningLora: true,
      loraName: 'custom_wan22_s2v_4step.safetensors',
    });
    const customLoraNode = Object.values(customLoraBuilt.workflow).find(
      (n) => n.class_type === 'LoraLoaderModelOnly',
    );
    expect(customLoraBuilt.loraName).toBe('custom_wan22_s2v_4step.safetensors');
    expect(customLoraNode?.inputs.lora_name).toBe('custom_wan22_s2v_4step.safetensors');
  });

  it('validates Wan 2.2 S2V dimensions (mod-16) and rejects invalid width/height', () => {
    expect(() =>
      buildWan22S2VWorkflow({
        heroImageName: 'hero.png',
        audioName: 'vo.wav',
        prompt: 'Speaking',
        width: 833,
        height: 480,
      }),
    ).toThrow(/divisible by 16/i);
  });
});

describe('probeLipSyncBackends', () => {
  it('detects missing directories and weights cleanly in an empty temp runtime', async () => {
    const tmpRuntime = await makeTempDir('lipsync-probe-empty-');
    const probes = await probeLipSyncBackends({ runtimeDir: tmpRuntime });

    expect(probes.length).toBeGreaterThanOrEqual(3);
    for (const id of ['latentsync', 'musetalk', 'wan22-s2v']) {
      const entry = probes.find((p) => p.backend === id);
      expect(entry).toBeDefined();
      expect(entry?.installed).toBe(false);
      expect(entry?.weightsReady).toBe(false);
      expect(entry?.notes.length).toBeGreaterThan(0);
    }
  });

  it('detects installed repos and weights across all three backends in a populated temp runtime', async () => {
    const tmpRuntime = await makeTempDir('lipsync-probe-full-');
    const paths = resolveLipSyncPaths(tmpRuntime, tmpRuntime);

    // Populate venv python + LatentSync + MuseTalk + ComfyUI Wan 2.2 S2V stubs
    await writeStubFile(paths.venvPython, 'python-stub');
    await writeStubFile(path.join(paths.latentSyncDir, 'scripts', 'inference.py'), '# inference');
    await writeStubFile(path.join(paths.latentSyncDir, 'checkpoints', 'latentsync_unet.pt'), 'weights');
    await writeStubFile(path.join(paths.museTalkDir, 'scripts', 'inference.py'), '# inference');
    await writeStubFile(path.join(paths.museTalkDir, 'models', 'musetalkV15', 'unet.pth'), 'weights');
    await writeStubFile(path.join(paths.museTalkDir, 'models', 'musetalkV15', 'musetalk.json'), '{}');
    await writeStubFile(path.join(paths.comfyDir, 'main.py'), '# comfy');
    await writeStubFile(path.join(paths.modelsDir, 'diffusion_models', WAN22_S2V_DEFAULT_UNET), 'weights');
    await writeStubFile(path.join(paths.modelsDir, 'audio_encoders', WAN22_S2V_DEFAULT_AUDIO_ENCODER), 'weights');
    await writeStubFile(path.join(paths.modelsDir, 'vae', WAN22_MODEL_FILENAMES.vae), 'weights');

    const probes = await probeLipSyncBackends({ runtimeDir: tmpRuntime });

    for (const id of ['latentsync', 'musetalk', 'wan22-s2v']) {
      const entry = probes.find((p) => p.backend === id);
      expect(entry?.installed).toBe(true);
      expect(entry?.weightsReady).toBe(true);
    }
  });
});

describe('normalizeOutputFramesToRgb24', () => {
  it('converts RGBA (colorType=6) PNGs to lossless 24-bit RGB (colorType=2) while preserving existing RGB24 frames', async () => {
    const outDir = await makeTempDir('lipsync-rgb24-');
    const frame1 = path.join(outDir, '0001.png');
    const frame2 = path.join(outDir, '0002.png');
    const frame3 = path.join(outDir, '0003.png');

    await writeRgbaPng(frame1, 48, 32);
    await writeRgb24Png(frame2, 48, 32);
    await writeRgbaPng(frame3, 48, 32);

    // Pre-check fixture color types
    expect(await readPngColorType(frame1)).toBe(6);
    expect(await readPngColorType(frame2)).toBe(2);
    expect(await readPngColorType(frame3)).toBe(6);

    const res = await normalizeOutputFramesToRgb24(outDir);

    expect(res.frameCount).toBe(3);
    expect(res.frameFiles).toEqual(['0001.png', '0002.png', '0003.png']);
    expect(res.normalizedCount).toBe(2);
    expect(res.alreadyRgb24Count).toBe(1);
    expect(res.allRgb24).toBe(true);
    expect(res.width).toBe(48);
    expect(res.height).toBe(32);

    // Post-check: every single PNG on disk must strictly have PNG IHDR colorType === 2
    expect(await readPngColorType(frame1)).toBe(2);
    expect(await readPngColorType(frame2)).toBe(2);
    expect(await readPngColorType(frame3)).toBe(2);
  });
});

describe('runProjectLipSync (End-to-End DI)', () => {
  it('runs LatentSync via DI mock ExecRunner on dialogue shots, skips non-dialogue shots, normalizes RGBA->RGB24, and writes .lipsync/<shotId>/lipsync.json', async () => {
    const projectDir = await makeTempDir('lipsync-proj-');
    const runtimeDir = await makeTempDir('lipsync-rt-');
    const paths = resolveLipSyncPaths(runtimeDir, runtimeDir);

    // Prepare installed LatentSync runtime stubs
    await writeStubFile(paths.venvPython, 'python-stub');
    await writeStubFile(path.join(paths.latentSyncDir, 'scripts', 'inference.py'), '# mock');
    await writeStubFile(path.join(paths.latentSyncDir, 'checkpoints', 'latentsync_unet.pt'), 'weights');

    // Prepare project manifest, voiceover WAV stubs, and 4 input PNG frames per dialogue shot
    const manifest = makeSampleManifest();
    await writeFile(path.join(projectDir, 'project.json'), JSON.stringify(manifest, null, 2), 'utf8');
    await writeStubFile(path.join(projectDir, 'audio', 'voiceovers', 'vo_01.wav'), 'RIFF-stub-1');
    await writeStubFile(path.join(projectDir, 'audio', 'voiceovers', 'vo_02.wav'), 'RIFF-stub-2');

    for (const shotId of ['shot-dialogue-explicit', 'shot-broll-silent', 'shot-dialogue-overlap']) {
      const framesDir = path.join(projectDir, '.videogen', shotId);
      await mkdir(framesDir, { recursive: true });
      for (let i = 1; i <= 4; i++) {
        await writeRgb24Png(path.join(framesDir, `${String(i).padStart(4, '0')}.png`), 64, 36);
      }
    }

    const recordedCalls: Array<{ command: string; args: readonly string[]; env?: NodeJS.ProcessEnv }> = [];

    // Mock ExecRunner: simulates LatentSync writing 4 RGBA (colorType=6) PNGs into --video_out_path
    const mockExec: ExecRunner = async (command, args, opts) => {
      recordedCalls.push({ command, args, env: opts?.env });
      const outIdx = args.indexOf('--video_out_path');
      expect(outIdx).toBeGreaterThan(-1);
      const outDir = args[outIdx + 1];
      await mkdir(outDir, { recursive: true });
      for (let i = 1; i <= 4; i++) {
        await writeRgbaPng(path.join(outDir, `${String(i).padStart(4, '0')}.png`), 64, 36);
      }
      return { exitCode: 0, stdout: 'LatentSync OK', stderr: '', durationMs: 12 };
    };

    const report = await runProjectLipSync({
      projectDir,
      backend: 'latentsync',
      runtimeDir,
      inferenceSteps: 20,
      guidanceScale: 1.5,
      execRunner: mockExec,
    });

    expect(report.backend).toBe('latentsync');
    expect(report.processed.map((r) => r.shotId)).toEqual([
      'shot-dialogue-explicit',
      'shot-dialogue-overlap',
    ]);
    expect(report.skipped.map((s) => s.shotId)).toEqual(['shot-title', 'shot-broll-silent']);
    expect(recordedCalls).toHaveLength(2);

    // Verify caches were pinned inside runtimeDir (never C:)
    expect(recordedCalls[0].env?.HF_HOME).toBe(path.join(runtimeDir, 'cache', 'hf'));
    expect(recordedCalls[0].env?.LIPSYNC_CACHE_DIR).toBe(path.join(runtimeDir, 'lipsync', 'cache'));

    // Verify metadata files, frame count parity, and strict 24-bit RGB colorType === 2 on disk
    for (const item of report.processed) {
      expect(item.frameCount).toBe(4);
      expect(item.width).toBe(64);
      expect(item.height).toBe(36);
      expect(item.allRgb24).toBe(true);
      expect(item.metadataPath).toBe(path.join(projectDir, '.lipsync', item.shotId, 'lipsync.json'));
      expect(existsSync(item.metadataPath)).toBe(true);

      const meta = JSON.parse(await readFile(item.metadataPath, 'utf8')) as LipSyncShotMetadata;
      expect(meta.shotId).toBe(item.shotId);
      expect(meta.backend).toBe('latentsync');
      expect(meta.inputFrameCount).toBe(4);
      expect(meta.frameCount).toBe(4);
      expect(meta.frameCountParity).toBe(true);
      expect(meta.allRgb24).toBe(true);
      expect(meta.normalizedRgb24Count).toBe(4);

      for (const file of meta.frameFiles) {
        expect(await readPngColorType(path.join(item.outputFramesDir, file))).toBe(2);
      }
    }
  });

  it('runs MuseTalk backend cleanly via DI mock ExecRunner with custom padPx', async () => {
    const projectDir = await makeTempDir('lipsync-musetalk-proj-');
    const runtimeDir = await makeTempDir('lipsync-musetalk-rt-');
    const paths = resolveLipSyncPaths(runtimeDir, runtimeDir);

    await writeStubFile(paths.venvPython, 'python-stub');
    await writeStubFile(path.join(paths.museTalkDir, 'scripts', 'inference.py'), '# mock');
    await writeStubFile(path.join(paths.museTalkDir, 'models', 'musetalkV15', 'unet.pth'), 'weights');
    await writeStubFile(path.join(paths.museTalkDir, 'models', 'musetalkV15', 'musetalk.json'), '{}');

    const manifest = makeSampleManifest();
    await writeStubFile(path.join(projectDir, 'audio', 'voiceovers', 'vo_01.wav'), 'RIFF-stub-1');
    const framesDir = path.join(projectDir, '.videogen', 'shot-dialogue-explicit');
    await mkdir(framesDir, { recursive: true });
    for (let i = 1; i <= 3; i++) {
      await writeRgb24Png(path.join(framesDir, `${String(i).padStart(4, '0')}.png`), 40, 30);
    }

    let capturedArgs: readonly string[] = [];
    const mockExec: ExecRunner = async (_cmd, args) => {
      capturedArgs = args;
      const outIdx = args.indexOf('--result_dir');
      const outDir = args[outIdx + 1];
      await mkdir(outDir, { recursive: true });
      for (let i = 1; i <= 3; i++) {
        await writeRgb24Png(path.join(outDir, `${String(i).padStart(4, '0')}.png`), 40, 30);
      }
      return { exitCode: 0, stdout: 'MuseTalk OK', stderr: '', durationMs: 9 };
    };

    const report = await runProjectLipSync({
      projectDir,
      manifest,
      shotIds: ['shot-dialogue-explicit'],
      backend: 'musetalk',
      padPx: 14,
      runtimeDir,
      execRunner: mockExec,
    });

    expect(report.processed).toHaveLength(1);
    expect(report.processed[0].frameCount).toBe(3);
    expect(report.processed[0].allRgb24).toBe(true);
    expect(capturedArgs).toContain('--bbox_shift');
    expect(capturedArgs).toContain('14');
  });

  it('throws actionable setup guidance when backend repo or weights are missing', async () => {
    const projectDir = await makeTempDir('lipsync-missing-proj-');
    const emptyRuntimeDir = await makeTempDir('lipsync-missing-rt-');

    const manifest = makeSampleManifest();
    await writeStubFile(path.join(projectDir, 'audio', 'voiceovers', 'vo_01.wav'), 'RIFF-stub-1');
    const framesDir = path.join(projectDir, '.videogen', 'shot-dialogue-explicit');
    await mkdir(framesDir, { recursive: true });
    await writeRgb24Png(path.join(framesDir, '0001.png'), 32, 24);

    await expect(
      runProjectLipSync({
        projectDir,
        manifest,
        shotIds: ['shot-dialogue-explicit'],
        backend: 'latentsync',
        runtimeDir: emptyRuntimeDir,
      }),
    ).rejects.toThrow(/LatentSync.*not ready|latentsync_unet\.pt|Clone ByteDance LatentSync/i);
  });

  it('auto-skips shots generated with videoGen.mode === "s2v" by default to prevent double lip-syncing', async () => {
    const projectDir = await makeTempDir('lipsync-skip-s2v-proj-');
    const runtimeDir = await makeTempDir('lipsync-skip-s2v-rt-');
    const paths = resolveLipSyncPaths(runtimeDir, runtimeDir);

    await writeStubFile(paths.venvPython, 'python-stub');
    await writeStubFile(path.join(paths.latentSyncDir, 'scripts', 'inference.py'), '# mock');
    await writeStubFile(path.join(paths.latentSyncDir, 'checkpoints', 'latentsync_unet.pt'), 'weights');

    const manifest = makeSampleManifest();
    // Mark first dialogue shot as already generated with audio-driven Wan 2.2 S2V
    const firstDialogue = manifest.shots[1];
    if (firstDialogue.type === 'frame_sequence') {
      firstDialogue.videoGen = {
        mode: 's2v' as 'i2v',
        prompt: 'Close-up character speaking naturally.',
        inputImage: 'assets/hero_alice.png',
        width: 1024,
        height: 576,
        frames: 81,
      };
    }
    // Mark second dialogue shot as standard I2V (still needs post-pass lip-sync)
    const secondDialogue = manifest.shots[3];
    if (secondDialogue.type === 'frame_sequence') {
      secondDialogue.videoGen = {
        mode: 'i2v',
        prompt: 'Medium two-shot in warm room.',
        inputImage: 'assets/hero_bob.png',
        width: 1024,
        height: 576,
        frames: 81,
      };
    }

    await writeStubFile(path.join(projectDir, 'audio', 'voiceovers', 'vo_01.wav'), 'RIFF-stub-1');
    await writeStubFile(path.join(projectDir, 'audio', 'voiceovers', 'vo_02.wav'), 'RIFF-stub-2');
    for (const shotId of ['shot-dialogue-explicit', 'shot-dialogue-overlap']) {
      const framesDir = path.join(projectDir, '.videogen', shotId);
      await mkdir(framesDir, { recursive: true });
      for (let i = 1; i <= 3; i++) {
        await writeRgb24Png(path.join(framesDir, `${String(i).padStart(4, '0')}.png`), 64, 36);
      }
    }

    const invokedOutDirs: string[] = [];
    const mockExec: ExecRunner = async (_cmd, args) => {
      const outIdx = args.indexOf('--video_out_path');
      const outDir = args[outIdx + 1];
      invokedOutDirs.push(outDir);
      await mkdir(outDir, { recursive: true });
      for (let i = 1; i <= 3; i++) {
        await writeRgb24Png(path.join(outDir, `${String(i).padStart(4, '0')}.png`), 64, 36);
      }
      return { exitCode: 0, stdout: 'OK', stderr: '', durationMs: 5 };
    };

    const report = await runProjectLipSync({
      projectDir,
      manifest,
      backend: 'latentsync',
      runtimeDir,
      execRunner: mockExec,
    });

    expect(report.processed.map((r) => r.shotId)).toEqual(['shot-dialogue-overlap']);
    expect(invokedOutDirs).toHaveLength(1);
    expect(report.skipped).toContainEqual({
      shotId: 'shot-dialogue-explicit',
      reason: 'Shot already generated with audio-driven Wan 2.2 S2V',
    });
  });

  it('runs lip-sync on videoGen.mode === "s2v" shots when forceS2VShots: true is passed', async () => {
    const projectDir = await makeTempDir('lipsync-force-s2v-proj-');
    const runtimeDir = await makeTempDir('lipsync-force-s2v-rt-');
    const paths = resolveLipSyncPaths(runtimeDir, runtimeDir);

    await writeStubFile(paths.venvPython, 'python-stub');
    await writeStubFile(path.join(paths.latentSyncDir, 'scripts', 'inference.py'), '# mock');
    await writeStubFile(path.join(paths.latentSyncDir, 'checkpoints', 'latentsync_unet.pt'), 'weights');

    const manifest = makeSampleManifest();
    const firstDialogue = manifest.shots[1];
    if (firstDialogue.type === 'frame_sequence') {
      firstDialogue.videoGen = {
        mode: 's2v' as 'i2v',
        prompt: 'Close-up character speaking naturally.',
        inputImage: 'assets/hero_alice.png',
        width: 1024,
        height: 576,
        frames: 81,
      };
    }

    await writeStubFile(path.join(projectDir, 'audio', 'voiceovers', 'vo_01.wav'), 'RIFF-stub-1');
    const framesDir = path.join(projectDir, '.videogen', 'shot-dialogue-explicit');
    await mkdir(framesDir, { recursive: true });
    for (let i = 1; i <= 2; i++) {
      await writeRgb24Png(path.join(framesDir, `${String(i).padStart(4, '0')}.png`), 48, 32);
    }

    let execCalls = 0;
    const mockExec: ExecRunner = async (_cmd, args) => {
      execCalls += 1;
      const outIdx = args.indexOf('--video_out_path');
      const outDir = args[outIdx + 1];
      await mkdir(outDir, { recursive: true });
      for (let i = 1; i <= 2; i++) {
        await writeRgb24Png(path.join(outDir, `${String(i).padStart(4, '0')}.png`), 48, 32);
      }
      return { exitCode: 0, stdout: 'OK', stderr: '', durationMs: 5 };
    };

    const report = await runProjectLipSync({
      projectDir,
      manifest,
      shotIds: ['shot-dialogue-explicit'],
      backend: 'latentsync',
      forceS2VShots: true,
      runtimeDir,
      execRunner: mockExec,
    });

    expect(execCalls).toBe(1);
    expect(report.processed.map((r) => r.shotId)).toEqual(['shot-dialogue-explicit']);
    expect(report.skipped).toHaveLength(0);
    expect(report.processed[0].allRgb24).toBe(true);
  });
});
