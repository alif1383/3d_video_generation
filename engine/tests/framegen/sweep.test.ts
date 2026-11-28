import { existsSync } from 'node:fs';
import { mkdir, mkdtemp, readFile, rm, writeFile } from 'node:fs/promises';
import os from 'node:os';
import path from 'node:path';
import sharp from 'sharp';
import { afterEach, describe, expect, it } from 'vitest';
import type { ProjectFrameGenIndex } from '../../src/core/types.js';
import { formatFrameFilename } from '../../src/framegen/rifeNcnn.js';
import {
  formatBenchmarkMarkdown,
  mergeProjectFrameGenIndex,
  readProjectFrameGenIndex,
  runFrameGenSweep,
} from '../../src/framegen/sweep.js';
import type { ExecRunner } from '../../src/framegen/toolManager.js';

const tempDirs: string[] = [];

async function makeTempDir(prefix: string): Promise<string> {
  const dir = await mkdtemp(path.join(os.tmpdir(), prefix));
  tempDirs.push(dir);
  return dir;
}

async function createSolidPng(
  filePath: string,
  width: number,
  height: number,
  r: number,
  g: number,
  b: number,
): Promise<void> {
  const buf = await sharp({
    create: { width, height, channels: 4, background: { r, g, b, alpha: 1 } },
  })
    .png()
    .toBuffer();
  await writeFile(filePath, buf);
}

async function createMockToolsAndKeyframes(root: string): Promise<{
  toolsRoot: string;
  projectDir: string;
  keyframes: string[];
  nihuiExe: string;
  tntwiseExe: string;
  esrganExe: string;
}> {
  const toolsRoot = path.join(root, 'tools');
  const nihuiDir = path.join(toolsRoot, 'nihui-rife', 'rife-ncnn-vulkan-20221029-windows');
  await mkdir(path.join(nihuiDir, 'rife-v4.6'), { recursive: true });
  const nihuiExe = path.join(nihuiDir, 'rife-ncnn-vulkan.exe');
  await writeFile(nihuiExe, 'nihui');
  await writeFile(path.join(nihuiDir, 'rife-v4.6', 'flownet.param'), 'p');
  await writeFile(path.join(nihuiDir, 'rife-v4.6', 'flownet.bin'), 'b');

  const tntDir = path.join(toolsRoot, 'tntwise-rife', 'rife-ncnn-vulkan-refs', 'heads', 'master-windows');
  await mkdir(path.join(tntDir, 'rife-v4.26'), { recursive: true });
  const tntwiseExe = path.join(tntDir, 'rife-ncnn-vulkan.exe');
  await writeFile(tntwiseExe, 'tnt');
  await writeFile(path.join(tntDir, 'rife-v4.26', 'flownet.param'), 'p');
  await writeFile(path.join(tntDir, 'rife-v4.26', 'flownet.bin'), 'b');

  const esrganDir = path.join(toolsRoot, 'realesrgan');
  await mkdir(path.join(esrganDir, 'models'), { recursive: true });
  const esrganExe = path.join(esrganDir, 'realesrgan-ncnn-vulkan.exe');
  await writeFile(esrganExe, 'esrgan');
  await writeFile(path.join(esrganDir, 'models', 'realesr-animevideov3-x2.param'), 'p');
  await writeFile(path.join(esrganDir, 'models', 'realesr-animevideov3-x2.bin'), 'b');

  const projectDir = path.join(root, 'projects', 'vice-sunset-chase');
  const kfDir = path.join(projectDir, '.sliced', 'bridge_chase_sheet');
  await mkdir(kfDir, { recursive: true });

  const keyframes: string[] = [];
  for (let i = 0; i < 4; i++) {
    const p = path.join(kfDir, formatFrameFilename(i));
    await createSolidPng(p, 64, 36, i * 60 + 10, 80, 190);
    keyframes.push(p);
  }

  return { toolsRoot, projectDir, keyframes, nihuiExe, tntwiseExe, esrganExe };
}

afterEach(async () => {
  while (tempDirs.length > 0) {
    const dir = tempDirs.pop()!;
    await rm(dir, { recursive: true, force: true });
  }
});

describe('runFrameGenSweep multi-model x multi-M matrix execution', () => {
  it('runs models x M matrix, routes v4.6 vs v4.26 correctly, writes .framegen/index.json and benchmark.md', async () => {
    const root = await makeTempDir('fg-sweep-matrix-');
    const envSetup = await createMockToolsAndKeyframes(root);

    const invokedBinaries = new Set<string>();
    let fakeClock = 0;

    const execRunner: ExecRunner = async (cmd, args) => {
      invokedBinaries.add(cmd);
      const outPath = args[args.indexOf('-o') + 1];
      const stepMs = cmd === envSetup.tntwiseExe ? 20 : 35;
      fakeClock += stepMs;
      await createSolidPng(outPath, 64, 36, 120, 120, 120);
      return { exitCode: 0, stdout: '', stderr: '', durationMs: stepMs };
    };

    const progressMarks: number[] = [];
    const result = await runFrameGenSweep({
      projectDir: envSetup.projectDir,
      projectId: 'vice-sunset-chase',
      shotId: 'bridge_chase_sheet',
      sourcePath: 'assets/bridge-chase-3x3.jpg',
      sourceFps: 5,
      keyframePaths: envSetup.keyframes,
      models: ['rife-v4.6', 'rife-v4.26'],
      inbetweensList: [0, 1, 3],
      toolsDir: envSetup.toolsRoot,
      env: {},
      platform: 'win32',
      execRunner,
      now: () => fakeClock,
      gpuName: 'AMD Radeon RX 9070 XT',
      onProgress: (p) => progressMarks.push(p),
    });

    // 2 models x 3 M values = 6 variants
    expect(result.variants).toHaveLength(6);
    expect(result.variants.map((v) => v.variantId)).toEqual([
      'rife-v4.6_m0',
      'rife-v4.6_m1',
      'rife-v4.6_m3',
      'rife-v4.26_m0',
      'rife-v4.26_m1',
      'rife-v4.26_m3',
    ]);

    // Both nihui (v4.6) and TNTwise (v4.26) binaries invoked
    expect(invokedBinaries.has(envSetup.nihuiExe)).toBe(true);
    expect(invokedBinaries.has(envSetup.tntwiseExe)).toBe(true);

    // K=4 -> M=0: 4 frames (5 FPS), M=1: 7 frames (10 FPS), M=3: 13 frames (20 FPS)
    expect(result.variants[0].totalFrames).toBe(4);
    expect(result.variants[0].effectiveFps).toBe(5);
    expect(result.variants[1].totalFrames).toBe(7);
    expect(result.variants[1].effectiveFps).toBe(10);
    expect(result.variants[2].totalFrames).toBe(13);
    expect(result.variants[2].effectiveFps).toBe(20);
    expect(result.variants.every((v) => v.telemetry.keyframeIntegrityVerified)).toBe(true);
    expect(progressMarks.length).toBeGreaterThan(0);

    // Portable POSIX relative framesDir persisted in index.json
    expect(result.variants[5].framesDir).toBe('.framegen/bridge_chase_sheet/rife-v4.26_m3');
    expect(existsSync(result.indexPath)).toBe(true);
    expect(result.reportPath && existsSync(result.reportPath)).toBe(true);

    const diskIndex = await readProjectFrameGenIndex(result.indexPath);
    expect(diskIndex?.version).toBe(1);
    expect(diskIndex?.projectId).toBe('vice-sunset-chase');
    expect(diskIndex?.gpuName).toBe('AMD Radeon RX 9070 XT');
    expect(diskIndex?.shots['bridge_chase_sheet'].variants).toHaveLength(6);

    // Verify Markdown report written to disk contains table, GPU name, and fastest synthesis summary
    const diskReport = await readFile(result.reportPath!, 'utf8');
    expect(diskReport).toBe(result.reportMarkdown);
    expect(diskReport).toContain('# Frame-Gen Benchmark Report — vice-sunset-chase');
    expect(diskReport).toContain('AMD Radeon RX 9070 XT');
    expect(diskReport).toContain('| `rife-v4.26_m3` | `rife-v4.26` | 3 | off | 13 | 64x36 | 20 |');
    expect(diskReport).toContain('Keyframe SHA-256 verification: **6/6 PASS**');
    expect(diskReport).toContain('Fastest synthesis: `rife-v4.26_m1` (**20.0 ms/frame**)');
  });

  it('merges subsequent sweeps into .framegen/index.json without clobbering existing variants or other shots', async () => {
    const root = await makeTempDir('fg-sweep-merge-');
    const envSetup = await createMockToolsAndKeyframes(root);

    let fakeClock = 0;
    const execRunner: ExecRunner = async (cmd, args) => {
      const outPath = args[args.indexOf('-o') + 1];
      fakeClock += 25;
      const isUpscale = cmd === envSetup.esrganExe;
      await createSolidPng(outPath, isUpscale ? 128 : 64, isUpscale ? 72 : 36, 111, 122, 133);
      return { exitCode: 0, stdout: '', stderr: '', durationMs: 25 };
    };

    // Sweep 1: rife-v4.26 with M=1
    await runFrameGenSweep({
      projectDir: envSetup.projectDir,
      projectId: 'vice-sunset-chase',
      shotId: 'bridge_chase_sheet',
      sourcePath: 'assets/bridge-chase-3x3.jpg',
      sourceFps: 5,
      keyframePaths: envSetup.keyframes,
      models: ['rife-v4.26'],
      inbetweensList: [1],
      toolsDir: envSetup.toolsRoot,
      env: {},
      platform: 'win32',
      execRunner,
      now: () => fakeClock,
      gpuName: 'AMD Radeon RX 9070 XT',
    });

    // Sweep 2: same shot, add M=1 with 2x pre-upscale AND re-run M=1 (should update in place + append upscaled)
    const sweep2 = await runFrameGenSweep({
      projectDir: envSetup.projectDir,
      projectId: 'vice-sunset-chase',
      shotId: 'bridge_chase_sheet',
      sourcePath: 'assets/bridge-chase-3x3.jpg',
      sourceFps: 5,
      keyframePaths: envSetup.keyframes,
      models: ['rife-v4.26'],
      inbetweensList: [1],
      upscaleVariants: [
        undefined,
        { enabled: true, scale: 2, stage: 'pre', model: 'realesr-animevideov3' },
      ],
      toolsDir: envSetup.toolsRoot,
      env: {},
      platform: 'win32',
      execRunner,
      now: () => fakeClock,
      gpuName: 'AMD Radeon RX 9070 XT',
    });

    expect(sweep2.shotManifest.variants.map((v) => v.variantId)).toEqual([
      'rife-v4.26_m1',
      'rife-v4.26_m1_up2x-pre',
    ]);
    expect(sweep2.reportMarkdown).toContain('2x pre (realesr-animevideov3)');

    // Sweep 3: different shot preserves bridge_chase_sheet completely
    const sweep3 = await runFrameGenSweep({
      projectDir: envSetup.projectDir,
      projectId: 'vice-sunset-chase',
      shotId: 'ocean_drive_gameplay',
      sourcePath: 'assets/ocean-drive-3x3.jpg',
      sourceFps: 5,
      keyframePaths: envSetup.keyframes,
      models: ['rife-v4.6'],
      inbetweensList: [0],
      toolsDir: envSetup.toolsRoot,
      env: {},
      platform: 'win32',
      execRunner,
      now: () => fakeClock,
    });

    expect(Object.keys(sweep3.index.shots).sort()).toEqual([
      'bridge_chase_sheet',
      'ocean_drive_gameplay',
    ]);
    expect(sweep3.index.shots['bridge_chase_sheet'].variants).toHaveLength(2);
    expect(sweep3.index.shots['ocean_drive_gameplay'].variants).toHaveLength(1);
    // Preserves real GPU name instead of overwriting with CPU/Raw Bypass from M=0 sweep
    expect(sweep3.index.gpuName).toBe('AMD Radeon RX 9070 XT');
  });

  it('formats empty ProjectFrameGenIndex cleanly and validates sweep inputs', async () => {
    const emptyIndex: ProjectFrameGenIndex = {
      version: 1,
      projectId: 'empty-proj',
      updatedAt: '2026-11-24T00:00:00.000Z',
      shots: {},
    };
    const md = formatBenchmarkMarkdown(emptyIndex, { title: 'Custom Title' });
    expect(md).toContain('# Custom Title');
    expect(md).toContain('No frame-generation variants recorded yet.');

    // Direct merge helper creates fresh index cleanly
    const merged = mergeProjectFrameGenIndex(undefined, {
      projectId: 'demo',
      shotManifest: {
        version: 1,
        shotId: 's1',
        sourcePath: 'a.jpg',
        sourceFps: 5,
        keyframeCount: 9,
        keyframesDir: '.sliced/s1',
        variants: [],
      },
      gpuName: 'AMD Radeon RX 9070 XT',
      updatedAt: '2026-11-24T00:00:00.000Z',
    });
    expect(merged.gpuName).toBe('AMD Radeon RX 9070 XT');
    expect(merged.shots['s1'].keyframeCount).toBe(9);

    const root = await makeTempDir('fg-sweep-invalid-');
    await expect(
      runFrameGenSweep({
        projectDir: root,
        projectId: 'bad',
        shotId: 's1',
        sourcePath: 'a.jpg',
        sourceFps: 5,
        keyframePaths: [],
        models: ['rife-v4.26'],
        inbetweensList: [1],
      }),
    ).rejects.toThrow(/at least one pre-cleaned keyframe path/i);

    await expect(
      runFrameGenSweep({
        projectDir: root,
        projectId: 'bad',
        shotId: 's1',
        sourcePath: 'a.jpg',
        sourceFps: 5,
        keyframePaths: ['a.png'],
        models: ['rife-v4.26'],
        inbetweensList: [-1],
      }),
    ).rejects.toThrow(RangeError);
  });

  it('supports writeReport: false, custom pluggable backend injection, and rejects malformed index.json', async () => {
    const root = await makeTempDir('fg-sweep-custom-');
    const projectDir = path.join(root, 'proj');
    const kfDir = path.join(projectDir, '.sliced', 's1');
    await mkdir(kfDir, { recursive: true });
    const kf1 = path.join(kfDir, '0001.png');
    await createSolidPng(kf1, 32, 32, 10, 20, 30);

    const customCalls: string[] = [];
    const customBackend = {
      id: 'mock-vfi' as const,
      name: 'Mock VFI',
      isAvailable: async () => ({ available: true, gpuName: 'Mock GPU' }),
      listModels: async () => ['mock-v1'],
      run: async (opts: { variantId?: string; config: { model: string; inbetweens: number }; sourceFps: number; framesDirLabel?: string }) => {
        const variantId = opts.variantId ?? `${opts.config.model}_m${opts.config.inbetweens}`;
        customCalls.push(variantId);
        return {
          variantId,
          backend: 'mock-vfi' as const,
          model: opts.config.model,
          inbetweens: opts.config.inbetweens,
          sourceFps: opts.sourceFps,
          effectiveFps: opts.sourceFps * (opts.config.inbetweens + 1),
          keyframeCount: 1,
          totalFrames: 1,
          width: 32,
          height: 32,
          framesDir: opts.framesDirLabel ?? '.framegen/s1',
          frameFiles: ['0001.png'],
          keyframeSlots: [0],
          keyframeSha256: ['abc'],
          telemetry: {
            backend: 'mock-vfi' as const,
            model: opts.config.model,
            gpuName: 'Mock GPU',
            gpuId: 0,
            keyframeCount: 1,
            inbetweens: opts.config.inbetweens,
            totalFrames: 1,
            synthesizedFrames: 0,
            inputWidth: 32,
            inputHeight: 32,
            outputWidth: 32,
            outputHeight: 32,
            totalWallTimeMs: 5,
            inferenceTimeMs: 0,
            msPerSynthesizedFrame: 0,
            effectiveFpsThroughput: 200,
            keyframeIntegrityVerified: true,
            generatedAt: '2026-11-24T00:00:00.000Z',
          },
        };
      },
    };

    const res = await runFrameGenSweep({
      projectDir,
      projectId: 'custom-proj',
      shotId: 's1',
      sourcePath: 'assets/s1.jpg',
      sourceFps: 5,
      keyframePaths: [kf1],
      models: ['mock-v1'],
      inbetweensList: [0, 2],
      backend: customBackend,
      writeReport: false,
    });

    expect(customCalls).toEqual(['mock-v1_m0', 'mock-v1_m2']);
    expect(res.reportPath).toBeUndefined();
    expect(res.reportMarkdown).toContain('Mock GPU');
    expect(existsSync(path.join(projectDir, '.framegen', 'benchmark.md'))).toBe(false);

    // Corrupt index.json is rejected cleanly
    const corruptPath = path.join(root, 'corrupt-index.json');
    await writeFile(corruptPath, JSON.stringify({ version: 999 }), 'utf8');
    await expect(readProjectFrameGenIndex(corruptPath)).rejects.toThrow(
      /Invalid ProjectFrameGenIndex/i,
    );
  });
});
