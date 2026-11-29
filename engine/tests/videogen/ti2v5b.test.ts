import { mkdir, mkdtemp, rm, writeFile } from 'node:fs/promises';
import os from 'node:os';
import path from 'node:path';
import { afterEach, describe, expect, it } from 'vitest';
import { parseCliArgs } from '../../src/cli/index.js';
import { applyRenderPresetToManifest } from '../../src/core/renderPresets.js';
import type { FrameSequenceShot, ProjectManifest } from '../../src/core/types.js';
import {
  buildWan22I2vWorkflow,
  buildWan22Ti2v5bWorkflow,
  buildWan22Workflow,
  ensureComfyServerRunning,
  getWan22SpecsForMode,
  inspectInstalledWan22Models,
  isWan22Ti2v5bModel,
  snapTi2v5bDimension,
  WAN22_MODEL_FILENAMES,
  WAN22_TI2V_5B_CATALOG,
  WAN22_TI2V_5B_MODEL_ID,
} from '../../src/videogen/index.js';

const tempDirs: string[] = [];

afterEach(async () => {
  while (tempDirs.length > 0) {
    const dir = tempDirs.pop()!;
    await rm(dir, { recursive: true, force: true });
  }
});

describe('Wan 2.2 TI2V-5B Low-VRAM Mode', () => {
  it('defines verified TI2V-5B catalog and resolves ti2v-5b setup specs', () => {
    expect(WAN22_TI2V_5B_CATALOG).toHaveLength(2);
    const specs = getWan22SpecsForMode('ti2v-5b');
    expect(specs.map((s) => s.id)).toEqual(['text_encoder', 'ti2v_5b_model', 'ti2v_5b_vae']);
    expect(specs.find((s) => s.id === 'ti2v_5b_model')?.filename).toBe(
      WAN22_MODEL_FILENAMES.ti2v5bModel,
    );
    expect(specs.find((s) => s.id === 'ti2v_5b_vae')?.filename).toBe(
      WAN22_MODEL_FILENAMES.ti2v5bVae,
    );
  });

  it('detects installed TI2V-5B models in inspectInstalledWan22Models without breaking 14B counts', async () => {
    const runtimeDir = await mkdtemp(path.join(os.tmpdir(), 'ti2v5b-inspect-'));
    tempDirs.push(runtimeDir);

    const empty = inspectInstalledWan22Models(runtimeDir);
    expect(empty.ti2v5bReady).toBe(false);
    expect(empty.ti2v5b?.missing).toHaveLength(2);

    const modelsDir = path.join(runtimeDir, 'ComfyUI', 'models');
    for (const spec of getWan22SpecsForMode('ti2v-5b')) {
      const fullPath = path.join(modelsDir, ...spec.relativePath.split('/'));
      await mkdir(path.dirname(fullPath), { recursive: true });
      await writeFile(fullPath, 'stub-bytes');
    }

    const ready = inspectInstalledWan22Models(runtimeDir);
    expect(ready.ti2v5bReady).toBe(true);
    expect(ready.ti2v5b?.complete).toBe(true);
    expect(ready.ti2v5b?.installed).toHaveLength(2);
    expect(ready.readyModes).toEqual([]);
  });

  it('matches TI2V-5B model aliases and snaps dimensions to mod-32', () => {
    expect(isWan22Ti2v5bModel(WAN22_TI2V_5B_MODEL_ID)).toBe(true);
    expect(isWan22Ti2v5bModel('ti2v-5b')).toBe(true);
    expect(isWan22Ti2v5bModel('5B')).toBe(true);
    expect(isWan22Ti2v5bModel('wan2.2-14b-fp8')).toBe(false);

    expect(snapTi2v5bDimension(832)).toBe(832);
    expect(snapTi2v5bDimension(480)).toBe(480);
    expect(snapTi2v5bDimension(1024)).toBe(1024);
    expect(snapTi2v5bDimension(576)).toBe(576);
    expect(snapTi2v5bDimension(720)).toBe(736);
  });

  it('builds a stock ComfyUI Wan22ImageToVideoLatent graph for both I2V and T2V with lowVram CPU CLIP offload', () => {
    const builtI2v = buildWan22Workflow({
      config: {
        mode: 'i2v',
        model: WAN22_TI2V_5B_MODEL_ID,
        prompt: 'Golden retriever puppy happily bounding through sunlit grass.',
        inputImage: 'assets/hero_01.png',
        width: 832,
        height: 480,
        frames: 49,
        seed: 101,
      },
      uploadedImageName: 'hero_01.png',
      lowVram: true,
    });

    expect(builtI2v.mode).toBe('i2v');
    expect(builtI2v.steps).toBe(20);
    expect(builtI2v.cfg).toBe(5.0);
    expect(builtI2v.shift).toBe(8.0);
    expect(builtI2v.useLightningLora).toBe(false);
    expect(builtI2v.saveNodeId).toBe('11');

    expect(builtI2v.workflow['1']?.inputs).toMatchObject({
      clip_name: WAN22_MODEL_FILENAMES.textEncoder,
      type: 'wan',
      device: 'cpu',
    });
    expect(builtI2v.workflow['4']?.inputs).toMatchObject({
      vae_name: WAN22_MODEL_FILENAMES.ti2v5bVae,
    });
    expect(builtI2v.workflow['5']?.inputs).toMatchObject({
      unet_name: WAN22_MODEL_FILENAMES.ti2v5bModel,
    });
    expect(builtI2v.workflow['7']?.class_type).toBe('LoadImage');
    expect(builtI2v.workflow['8']).toMatchObject({
      class_type: 'Wan22ImageToVideoLatent',
      inputs: {
        vae: ['4', 0],
        width: 832,
        height: 480,
        length: 49,
        batch_size: 1,
        start_image: ['7', 0],
      },
    });
    expect(builtI2v.workflow['9']).toMatchObject({
      class_type: 'KSampler',
      inputs: {
        sampler_name: 'uni_pc',
        scheduler: 'simple',
        steps: 20,
        cfg: 5.0,
      },
    });
    expect(builtI2v.workflow['10']).toMatchObject({
      class_type: 'VAEDecodeTiled',
      inputs: {
        tile_size: 128,
        overlap: 64,
        temporal_size: 32,
        temporal_overlap: 8,
      },
    });

    const builtT2v = buildWan22Ti2v5bWorkflow({
      config: {
        mode: 't2v',
        model: 'ti2v-5b',
        prompt: 'Sunlit park meadow swaying gently in the breeze.',
        width: 832,
        height: 480,
        frames: 49,
      },
    });
    expect(builtT2v.workflow['7']).toBeUndefined();
    expect(builtT2v.workflow['8']?.inputs.start_image).toBeUndefined();
    expect(builtT2v.workflow['1']?.inputs.device).toBe('default');

    // buildWan22I2vWorkflow auto-routes to TI2V-5B when config.model selects it
    const routed = buildWan22I2vWorkflow({
      config: {
        mode: 'i2v',
        model: 'wan2.2-ti2v-5b',
        prompt: 'Test auto-route',
        inputImage: 'hero.png',
        width: 832,
        height: 480,
        frames: 49,
      },
    });
    expect(routed.workflow['8']?.class_type).toBe('Wan22ImageToVideoLatent');
  });

  it('passes --lowvram to ComfyUI spawn args when lowVram is true', async () => {
    let spawnedArgs: readonly string[] = [];
    let probeCalls = 0;
    const fakeFetch: typeof fetch = (async () => {
      probeCalls += 1;
      if (probeCalls === 1) {
        return new Response('down', { status: 503 });
      }
      return new Response(JSON.stringify({ devices: [{ name: 'Mock 8GB GPU' }] }), {
        status: 200,
        headers: { 'Content-Type': 'application/json' },
      });
    }) as typeof fetch;

    const handle = await ensureComfyServerRunning({
      baseUrl: 'http://127.0.0.1:8199',
      lowVram: true,
      fetchFn: fakeFetch,
      pollIntervalMs: 5,
      readyTimeoutMs: 500,
      spawnServer: (params) => {
        spawnedArgs = params.args;
        return { stop: async () => {} };
      },
    });

    expect(handle.spawned).toBe(true);
    expect(spawnedArgs).toContain('--lowvram');
    expect(spawnedArgs).toContain('--cache-none');
    await handle.stop();
  });

  it('applies lowVram TI2V-5B preset overrides non-destructively and strips unsupported endImage', () => {
    const manifest: ProjectManifest = {
      version: 1,
      id: 'dog-test',
      title: 'Dog Test',
      theme: 'cinema-clean',
      width: 1920,
      height: 1080,
      fps: 30,
      shots: [
        {
          id: 'shot_01',
          type: 'frame_sequence',
          framesDir: '.videogen/shot_01/frames',
          frameCount: 61,
          sourceFps: 15,
          videoGen: {
            enabled: true,
            mode: 'i2v',
            model: 'wan2.2-14b-fp8',
            prompt: 'Puppy plays in sunny backyard.',
            inputImage: 'assets/hero_01a.png',
            endImage: 'assets/hero_01b.png',
            width: 1024,
            height: 576,
            frames: 61,
            fps: 15,
            steps: 4,
            cfg: 1.0,
            shift: 5.0,
            useLightningLora: true,
            tiledVae: true,
          },
        },
      ],
    };

    const lowVramDraft = applyRenderPresetToManifest(manifest, 'draft', { lowVram: true });
    const shot = lowVramDraft.shots[0] as FrameSequenceShot;
    expect(shot.videoGen?.model).toBe(WAN22_TI2V_5B_MODEL_ID);
    expect(shot.videoGen?.useLightningLora).toBe(false);
    expect(shot.videoGen?.steps).toBe(20);
    expect(shot.videoGen?.cfg).toBe(5.0);
    expect(shot.videoGen?.shift).toBe(8.0);
    expect(shot.videoGen?.width).toBe(832);
    expect(shot.videoGen?.height).toBe(480);
    expect(shot.videoGen?.endImage).toBeUndefined();
    // Original manifest untouched
    expect((manifest.shots[0] as FrameSequenceShot).videoGen?.endImage).toBe('assets/hero_01b.png');
  });

  it('parses ti2v-5b setup mode and --low-vram / --model CLI flags cleanly', () => {
    expect(parseCliArgs(['videogen', 'setup', '--mode', 'ti2v-5b'])).toMatchObject({
      command: 'videogen-setup',
      mode: 'ti2v-5b',
    });
    expect(
      parseCliArgs(['videogen', 'generate', '--project', 'demo', '--low-vram', '--model', 'wan2.2-ti2v-5b']),
    ).toMatchObject({
      command: 'videogen-generate',
      project: 'demo',
      lowVram: true,
      model: 'wan2.2-ti2v-5b',
    });
    expect(
      parseCliArgs(['render', '--project', 'demo', '--stage', 'draft', '--low-vram', '--with-rife']),
    ).toMatchObject({
      command: 'render',
      project: 'demo',
      stage: 'draft',
      lowVram: true,
      withRife: true,
    });
  });
});
