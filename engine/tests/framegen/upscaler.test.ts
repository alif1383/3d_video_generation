import { existsSync } from 'node:fs';
import { mkdir, mkdtemp, rm, writeFile } from 'node:fs/promises';
import os from 'node:os';
import path from 'node:path';
import sharp from 'sharp';
import { afterEach, describe, expect, it } from 'vitest';
import { formatFrameFilename, RifeNcnnBackend } from '../../src/framegen/rifeNcnn.js';
import type { ExecRunner } from '../../src/framegen/toolManager.js';
import {
  buildRealEsrganArgs,
  executeWithUpscaleStage,
  normalizeUpscaleConfig,
  upscaleFrameSequence,
} from '../../src/framegen/upscaler.js';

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

async function createMockTools(toolsRoot: string): Promise<{
  rifeExe: string;
  esrganExe: string;
  esrganModelsDir: string;
}> {
  const tntDir = path.join(toolsRoot, 'tntwise-rife', 'rife-ncnn-vulkan-refs', 'heads', 'master-windows');
  const v426Dir = path.join(tntDir, 'rife-v4.26');
  await mkdir(v426Dir, { recursive: true });
  const rifeExe = path.join(tntDir, 'rife-ncnn-vulkan.exe');
  await writeFile(rifeExe, 'rife');
  await writeFile(path.join(v426Dir, 'flownet.param'), 'p');
  await writeFile(path.join(v426Dir, 'flownet.bin'), 'b');

  const esrganDir = path.join(toolsRoot, 'realesrgan');
  const esrganModelsDir = path.join(esrganDir, 'models');
  await mkdir(esrganModelsDir, { recursive: true });
  const esrganExe = path.join(esrganDir, 'realesrgan-ncnn-vulkan.exe');
  await writeFile(esrganExe, 'esrgan');

  for (const stem of [
    'realesr-animevideov3-x2',
    'realesr-animevideov3-x3',
    'realesr-animevideov3-x4',
    'realesrgan-x4plus',
    'realesrgan-x4plus-anime',
  ]) {
    await writeFile(path.join(esrganModelsDir, `${stem}.param`), 'p');
    await writeFile(path.join(esrganModelsDir, `${stem}.bin`), 'b');
  }

  return { rifeExe, esrganExe, esrganModelsDir };
}

afterEach(async () => {
  while (tempDirs.length > 0) {
    const dir = tempDirs.pop()!;
    await rm(dir, { recursive: true, force: true });
  }
});

describe('normalizeUpscaleConfig and 2x vs 4x model validation', () => {
  it('defaults stage to "pre" and chooses scale-compatible default models', () => {
    expect(normalizeUpscaleConfig(undefined)).toBeUndefined();
    expect(normalizeUpscaleConfig({ enabled: false, scale: 2, stage: 'pre' })).toBeUndefined();

    const cfg2x = normalizeUpscaleConfig({ enabled: true, scale: 2 });
    expect(cfg2x).toEqual({
      enabled: true,
      scale: 2,
      stage: 'pre',
      model: 'realesr-animevideov3',
      tileSize: undefined,
      gpuId: undefined,
      tta: undefined,
    });

    const cfg4x = normalizeUpscaleConfig({ enabled: true, scale: 4, stage: 'post' });
    expect(cfg4x?.model).toBe('realesrgan-x4plus');
    expect(cfg4x?.stage).toBe('post');
  });

  it('rejects x4-only models for 2x upscaling and rejects unsupported scales', () => {
    expect(() =>
      normalizeUpscaleConfig({
        enabled: true,
        scale: 2,
        stage: 'pre',
        model: 'realesrgan-x4plus',
      }),
    ).toThrow(/realesr-animevideov3/i);

    expect(() =>
      normalizeUpscaleConfig({
        enabled: true,
        scale: 2,
        stage: 'pre',
        model: 'realesrgan-x4plus-anime',
      }),
    ).toThrow(/cannot be used with scale=2/i);

    expect(() =>
      normalizeUpscaleConfig({
        enabled: true,
        scale: 3 as 2,
        stage: 'pre',
      }),
    ).toThrow(RangeError);
  });
});

describe('buildRealEsrganArgs CLI builder', () => {
  it('builds exact realesrgan-ncnn-vulkan CLI arguments for 2x and 4x', () => {
    const args2x = buildRealEsrganArgs({
      inputPath: 'in/0001.png',
      outputPath: 'out/0001.png',
      scale: 2,
      modelsDir: 'tools/realesrgan/models',
      model: 'realesr-animevideov3',
      gpuId: 0,
    });
    expect(args2x).toEqual([
      '-i',
      'in/0001.png',
      '-o',
      'out/0001.png',
      '-s',
      '2',
      '-m',
      'tools/realesrgan/models',
      '-n',
      'realesr-animevideov3',
      '-g',
      '0',
      '-f',
      'png',
    ]);

    const args4x = buildRealEsrganArgs({
      inputPath: 'in/0001.png',
      outputPath: 'out/0001.png',
      scale: 4,
      modelsDir: 'tools/realesrgan/models',
      model: 'realesrgan-x4plus',
      gpuId: 1,
      tileSize: 256,
      tta: true,
      threads: '1:2:2',
      verbose: true,
    });
    expect(args4x).toEqual([
      '-i',
      'in/0001.png',
      '-o',
      'out/0001.png',
      '-s',
      '4',
      '-m',
      'tools/realesrgan/models',
      '-n',
      'realesrgan-x4plus',
      '-g',
      '1',
      '-f',
      'png',
      '-t',
      '256',
      '-x',
      '-j',
      '1:2:2',
      '-v',
    ]);
  });

  it('rejects incompatible model/scale in buildRealEsrganArgs', () => {
    expect(() =>
      buildRealEsrganArgs({
        inputPath: 'a.png',
        outputPath: 'b.png',
        scale: 2,
        modelsDir: 'models',
        model: 'realesrgan-x4plus',
      }),
    ).toThrow(/cannot be used with scale=2/i);
  });
});

describe('upscaleFrameSequence and timing telemetry', () => {
  it('upscales frames with exact CLI flags, computes upscaleTimeMs & msPerFrame, and reads scaled dimensions', async () => {
    const root = await makeTempDir('fg-up-seq-');
    const toolsRoot = path.join(root, 'tools');
    const { esrganExe, esrganModelsDir } = await createMockTools(toolsRoot);

    const inputDir = path.join(root, 'in');
    const outputDir = path.join(root, 'out');
    await mkdir(inputDir, { recursive: true });
    const inputs: string[] = [];
    for (let i = 0; i < 3; i++) {
      const p = path.join(inputDir, formatFrameFilename(i));
      await createSolidPng(p, 64, 36, i * 60, 100, 150);
      inputs.push(p);
    }

    const calls: Array<{ cmd: string; args: readonly string[] }> = [];
    let fakeTime = 100;
    const now = () => fakeTime;

    const execRunner: ExecRunner = async (cmd, args) => {
      calls.push({ cmd, args });
      const outPath = args[args.indexOf('-o') + 1];
      const scale = Number(args[args.indexOf('-s') + 1]);
      fakeTime += 120; // 120ms per upscaled frame
      await createSolidPng(outPath, 64 * scale, 36 * scale, 200, 100, 50);
      return { exitCode: 0, stdout: '', stderr: '', durationMs: 120 };
    };

    const res = await upscaleFrameSequence({
      inputPaths: inputs,
      outputDir,
      config: { enabled: true, scale: 2, stage: 'pre', model: 'realesr-animevideov3', gpuId: 0 },
      toolsDir: toolsRoot,
      env: {},
      platform: 'win32',
      execRunner,
      now,
    });

    expect(calls).toHaveLength(3);
    expect(calls[0].cmd).toBe(esrganExe);
    expect(calls[0].args).toEqual([
      '-i',
      inputs[0],
      '-o',
      path.join(outputDir, '0001.png'),
      '-s',
      '2',
      '-m',
      esrganModelsDir,
      '-n',
      'realesr-animevideov3',
      '-g',
      '0',
      '-f',
      'png',
    ]);

    expect(res.enabled).toBe(true);
    expect(res.stage).toBe('pre');
    expect(res.scale).toBe(2);
    expect(res.model).toBe('realesr-animevideov3');
    expect(res.frameCount).toBe(3);
    expect(res.inputWidth).toBe(64);
    expect(res.inputHeight).toBe(36);
    expect(res.outputWidth).toBe(128);
    expect(res.outputHeight).toBe(72);
    expect(res.upscaleTimeMs).toBe(360);
    expect(res.msPerFrame).toBe(120);
  });

  it('propagates non-zero Real-ESRGAN exit code cleanly', async () => {
    const root = await makeTempDir('fg-up-err-');
    const toolsRoot = path.join(root, 'tools');
    await createMockTools(toolsRoot);
    const inPath = path.join(root, '0001.png');
    await createSolidPng(inPath, 32, 32, 10, 20, 30);

    const execRunner: ExecRunner = async () => ({
      exitCode: 2,
      stdout: '',
      stderr: 'out of GPU memory',
      durationMs: 15,
    });

    await expect(
      upscaleFrameSequence({
        inputPaths: [inPath],
        outputDir: path.join(root, 'out'),
        config: { enabled: true, scale: 4, stage: 'pre', model: 'realesrgan-x4plus' },
        toolsDir: toolsRoot,
        env: {},
        platform: 'win32',
        execRunner,
      }),
    ).rejects.toThrow(/out of GPU memory/);
  });
});

describe('pre vs post upscale stage ordering', () => {
  it('executes pre-upscale on K keyframes BEFORE RIFE, and post-upscale on all N frames AFTER RIFE', async () => {
    const root = await makeTempDir('fg-up-stage-');
    const toolsRoot = path.join(root, 'tools');
    const { rifeExe, esrganExe } = await createMockTools(toolsRoot);

    const kfDir = path.join(root, 'keyframes');
    await mkdir(kfDir, { recursive: true });
    const keyframes: string[] = [];
    for (let i = 0; i < 3; i++) {
      const p = path.join(kfDir, formatFrameFilename(i));
      await createSolidPng(p, 64, 36, i * 80, 40, 200);
      keyframes.push(p);
    }

    // --- Test PRE stage (K=3, M=1 -> 3 upscale calls FIRST, then 2 RIFE calls) ---
    const preEvents: string[] = [];
    let preClock = 0;
    const preExec: ExecRunner = async (cmd, args) => {
      if (cmd === esrganExe) {
        preEvents.push(`upscale:${path.basename(args[args.indexOf('-i') + 1])}`);
        preClock += 80;
        await createSolidPng(args[args.indexOf('-o') + 1], 128, 72, 100, 150, 200);
        return { exitCode: 0, stdout: '', stderr: '', durationMs: 80 };
      }
      if (cmd === rifeExe) {
        preEvents.push(`rife:${path.basename(args[args.indexOf('-o') + 1])}`);
        preClock += 40;
        await createSolidPng(args[args.indexOf('-o') + 1], 128, 72, 120, 120, 120);
        return { exitCode: 0, stdout: '', stderr: '', durationMs: 40 };
      }
      throw new Error(`Unexpected command: ${cmd}`);
    };

    const preOutDir = path.join(root, 'out_pre');
    const preBackend = new RifeNcnnBackend({
      toolsDir: toolsRoot,
      env: {},
      platform: 'win32',
      execRunner: preExec,
      now: () => preClock,
      gpuName: 'AMD Radeon RX 9070 XT',
    });

    const preVariant = await preBackend.run({
      keyframePaths: keyframes,
      outputDir: preOutDir,
      config: {
        model: 'rife-v4.26',
        inbetweens: 1,
        upscale: { enabled: true, scale: 2, stage: 'pre', model: 'realesr-animevideov3' },
      },
      sourceFps: 5,
    });

    expect(preEvents).toEqual([
      'upscale:0001.png',
      'upscale:0002.png',
      'upscale:0003.png',
      'rife:0002.png',
      'rife:0004.png',
    ]);
    expect(preVariant.variantId).toBe('rife-v4.26_m1_up2x-pre');
    expect(preVariant.width).toBe(128);
    expect(preVariant.height).toBe(72);
    expect(preVariant.telemetry.inputWidth).toBe(64);
    expect(preVariant.telemetry.inputHeight).toBe(36);
    expect(preVariant.telemetry.outputWidth).toBe(128);
    expect(preVariant.telemetry.outputHeight).toBe(72);
    expect(preVariant.telemetry.upscaleTimeMs).toBe(240);
    expect(preVariant.telemetry.inferenceTimeMs).toBe(80);
    expect(preVariant.telemetry.keyframeIntegrityVerified).toBe(true);
    // Staging directory cleaned up
    expect(existsSync(path.join(preOutDir, '.upscale-pre-staging'))).toBe(false);

    // --- Test POST stage (K=3, M=1 -> 2 RIFE calls FIRST, then 5 upscale calls on all N=5 frames) ---
    const postEvents: string[] = [];
    let postClock = 0;
    const postExec: ExecRunner = async (cmd, args) => {
      if (cmd === rifeExe) {
        postEvents.push(`rife:${path.basename(args[args.indexOf('-o') + 1])}`);
        postClock += 30;
        await createSolidPng(args[args.indexOf('-o') + 1], 64, 36, 90, 90, 90);
        return { exitCode: 0, stdout: '', stderr: '', durationMs: 30 };
      }
      if (cmd === esrganExe) {
        postEvents.push(`upscale:${path.basename(args[args.indexOf('-i') + 1])}`);
        postClock += 70;
        await createSolidPng(args[args.indexOf('-o') + 1], 256, 144, 150, 90, 220);
        return { exitCode: 0, stdout: '', stderr: '', durationMs: 70 };
      }
      throw new Error(`Unexpected command: ${cmd}`);
    };

    const postOutDir = path.join(root, 'out_post');
    const postBackend = new RifeNcnnBackend({
      toolsDir: toolsRoot,
      env: {},
      platform: 'win32',
      execRunner: postExec,
      now: () => postClock,
      gpuName: 'AMD Radeon RX 9070 XT',
    });

    const postVariant = await postBackend.run({
      keyframePaths: keyframes,
      outputDir: postOutDir,
      config: {
        model: 'rife-v4.26',
        inbetweens: 1,
        upscale: { enabled: true, scale: 4, stage: 'post', model: 'realesrgan-x4plus' },
      },
      sourceFps: 5,
    });

    expect(postEvents).toEqual([
      'rife:0002.png',
      'rife:0004.png',
      'upscale:0001.png',
      'upscale:0002.png',
      'upscale:0003.png',
      'upscale:0004.png',
      'upscale:0005.png',
    ]);
    expect(postVariant.variantId).toBe('rife-v4.26_m1_up4x-post');
    expect(postVariant.telemetry.inputWidth).toBe(64);
    expect(postVariant.telemetry.inputHeight).toBe(36);
    expect(postVariant.telemetry.outputWidth).toBe(256);
    expect(postVariant.telemetry.outputHeight).toBe(144);
    expect(postVariant.telemetry.inferenceTimeMs).toBe(60);
    expect(postVariant.telemetry.upscaleTimeMs).toBe(350);
    expect(existsSync(path.join(postOutDir, '.upscale-post-staging'))).toBe(false);
  });

  it('executeWithUpscaleStage passes through directly when upscale is disabled', async () => {
    const root = await makeTempDir('fg-up-none-');
    const kf = path.join(root, '0001.png');
    await createSolidPng(kf, 32, 32, 10, 10, 10);

    let receivedTarget = '';
    const result = await executeWithUpscaleStage(
      {
        keyframePaths: [kf],
        outputDir: path.join(root, 'direct'),
        upscale: { enabled: false, scale: 2, stage: 'pre' },
      },
      async (inputs, targetDir) => {
        receivedTarget = targetDir;
        return { framePaths: inputs };
      },
    );

    expect(result.stage).toBe('none');
    expect(result.upscale).toBeUndefined();
    expect(receivedTarget).toBe(path.join(root, 'direct'));
  });

  it('resolves relative inputPaths and outputDir to absolute paths before spawning realesrgan under tools cwd', async () => {
    const toolsRoot = await makeTempDir('fg-up-rel-tools-');
    await createMockTools(toolsRoot);

    const cacheBase = path.join(process.cwd(), 'node_modules', '.cache');
    await mkdir(cacheBase, { recursive: true });
    const sameDriveRoot = await mkdtemp(path.join(cacheBase, 'fg-rel-up-'));
    tempDirs.push(sameDriveRoot);

    const absIn = path.join(sameDriveRoot, 'in', '0001.png');
    await mkdir(path.dirname(absIn), { recursive: true });
    await createSolidPng(absIn, 32, 32, 40, 80, 120);

    const relIn = path.relative(process.cwd(), absIn);
    const relOutDir = path.relative(process.cwd(), path.join(sameDriveRoot, 'out'));
    expect(path.isAbsolute(relIn)).toBe(false);
    expect(path.isAbsolute(relOutDir)).toBe(false);

    const capturedArgs: Array<readonly string[]> = [];
    const execRunner: ExecRunner = async (_cmd, args) => {
      capturedArgs.push(args);
      const outPath = args[args.indexOf('-o') + 1];
      await createSolidPng(outPath, 64, 64, 40, 80, 120);
      return { exitCode: 0, stdout: '', stderr: '', durationMs: 25 };
    };

    const res = await upscaleFrameSequence({
      inputPaths: [relIn],
      outputDir: relOutDir,
      config: { enabled: true, scale: 2, stage: 'pre', model: 'realesr-animevideov3' },
      toolsDir: toolsRoot,
      env: {},
      platform: 'win32',
      execRunner,
    });

    expect(capturedArgs).toHaveLength(1);
    const inArg = capturedArgs[0][capturedArgs[0].indexOf('-i') + 1];
    const outArg = capturedArgs[0][capturedArgs[0].indexOf('-o') + 1];
    expect(path.isAbsolute(inArg)).toBe(true);
    expect(path.isAbsolute(outArg)).toBe(true);
    expect(inArg).toBe(absIn);
    expect(outArg).toBe(path.join(path.resolve(relOutDir), '0001.png'));
    expect(res.outputWidth).toBe(64);
    expect(res.outputHeight).toBe(64);
  });
});
