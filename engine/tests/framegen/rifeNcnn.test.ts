import { existsSync } from 'node:fs';
import { mkdir, mkdtemp, readFile, rm, writeFile } from 'node:fs/promises';
import os from 'node:os';
import path from 'node:path';
import sharp from 'sharp';
import { afterEach, describe, expect, it } from 'vitest';
import type { FrameGenBackend, FrameGenShotManifest } from '../../src/core/types.js';
import {
  getFrameGenBackend,
  listFrameGenBackends,
  registerFrameGenBackend,
  requireFrameGenBackend,
  unregisterFrameGenBackend,
} from '../../src/framegen/backend.js';
import {
  buildRifeDirArgs,
  buildRifePairArgs,
  buildVariantId,
  formatFrameFilename,
  formatRifeTimestep,
  KeyframeIntegrityError,
  RawPassthroughBackend,
  readPngColorType,
  RifeNcnnBackend,
  sha256File,
  verifyKeyframeSlotsIntegrity,
} from '../../src/framegen/rifeNcnn.js';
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
    create: { width, height, channels: 3, background: { r, g, b } },
  })
    .png({ palette: false })
    .toBuffer();
  await writeFile(filePath, buf);
}

async function createSolidRgbaPng(
  filePath: string,
  width: number,
  height: number,
  r: number,
  g: number,
  b: number,
  alpha = 1,
): Promise<void> {
  const buf = await sharp({
    create: { width, height, channels: 4, background: { r, g, b, alpha } },
  })
    .png({ palette: false })
    .toBuffer();
  await writeFile(filePath, buf);
}

async function createGrayAlphaPng(
  filePath: string,
  width: number,
  height: number,
  luma: number,
): Promise<void> {
  const buf = await sharp({
    create: { width, height, channels: 4, background: { r: luma, g: luma, b: luma, alpha: 1 } },
  })
    .toColourspace('b-w')
    .ensureAlpha()
    .png({ palette: false })
    .toBuffer();
  await writeFile(filePath, buf);
}

async function createMockKeyframes(dir: string, count: number, width = 64, height = 36): Promise<string[]> {
  await mkdir(dir, { recursive: true });
  const paths: string[] = [];
  for (let i = 0; i < count; i++) {
    const filePath = path.join(dir, formatFrameFilename(i));
    await createSolidPng(filePath, width, height, (i * 40) % 255, (i * 70 + 30) % 255, 180);
    paths.push(filePath);
  }
  return paths;
}

async function createMockRifeTools(toolsRoot: string): Promise<{ tntExe: string; modelDir: string }> {
  const dir = path.join(toolsRoot, 'tntwise-rife', 'rife-ncnn-vulkan-refs', 'heads', 'master-windows');
  const modelDir = path.join(dir, 'rife-v4.26');
  await mkdir(modelDir, { recursive: true });
  const tntExe = path.join(dir, 'rife-ncnn-vulkan.exe');
  await writeFile(tntExe, 'tnt-exe');
  await writeFile(path.join(modelDir, 'flownet.param'), 'param');
  await writeFile(path.join(modelDir, 'flownet.bin'), 'bin');
  return { tntExe, modelDir };
}

afterEach(async () => {
  while (tempDirs.length > 0) {
    const dir = tempDirs.pop()!;
    await rm(dir, { recursive: true, force: true });
  }
});

describe('FrameGenBackend registry', () => {
  it('registers, retrieves, lists, and unregisters custom pluggable backends', () => {
    expect(getFrameGenBackend('rife-ncnn-vulkan')).toBeDefined();
    expect(getFrameGenBackend('raw')).toBeDefined();

    const custom: FrameGenBackend = {
      id: 'custom-test-vfi',
      name: 'Custom Test VFI',
      isAvailable: async () => ({ available: true }),
      listModels: async () => ['custom-v1'],
      run: async () => {
        throw new Error('not invoked');
      },
    };

    registerFrameGenBackend(custom);
    try {
      expect(getFrameGenBackend('custom-test-vfi')).toBe(custom);
      expect(requireFrameGenBackend('custom-test-vfi')).toBe(custom);
      expect(listFrameGenBackends().some((b) => b.id === 'custom-test-vfi')).toBe(true);
    } finally {
      expect(unregisterFrameGenBackend('custom-test-vfi')).toBe(true);
      expect(getFrameGenBackend('custom-test-vfi')).toBeUndefined();
    }

    expect(() => requireFrameGenBackend('does-not-exist')).toThrow(/not registered/i);
  });
});

describe('RIFE CLI argument builder and helpers', () => {
  it('builds exact -0/-1/-o/-s/-m/-g CLI args and optional UHD/TTA/thread/verbose flags', () => {
    const basic = buildRifePairArgs({
      frame0: 'in/0001.png',
      frame1: 'in/0002.png',
      output: 'out/0002.png',
      timestep: 0.25,
      modelDir: 'tools/rife-v4.26',
      gpuId: 0,
    });
    expect(basic).toEqual([
      '-0',
      'in/0001.png',
      '-1',
      'in/0002.png',
      '-o',
      'out/0002.png',
      '-s',
      '0.25',
      '-m',
      'tools/rife-v4.26',
      '-g',
      '0',
    ]);

    const full = buildRifePairArgs({
      frame0: 'a.png',
      frame1: 'b.png',
      output: 'c.png',
      timestep: 1 / 3,
      modelDir: 'm/rife-v4.6',
      gpuId: 1,
      uhd: true,
      ttaSpatial: true,
      ttaTemporal: true,
      threads: '1:2:2',
      verbose: true,
    });
    expect(full).toEqual([
      '-0',
      'a.png',
      '-1',
      'b.png',
      '-o',
      'c.png',
      '-s',
      '0.333333',
      '-m',
      'm/rife-v4.6',
      '-g',
      '1',
      '-u',
      '-x',
      '-z',
      '-j',
      '1:2:2',
      '-v',
    ]);
  });

  it('rejects out-of-range timesteps and invalid gpuId values', () => {
    expect(() => formatRifeTimestep(0)).toThrow(RangeError);
    expect(() => formatRifeTimestep(1)).toThrow(RangeError);
    expect(() => formatRifeTimestep(-0.25)).toThrow(RangeError);
    expect(() => formatRifeTimestep(Number.NaN)).toThrow(RangeError);
    expect(() =>
      buildRifePairArgs({
        frame0: 'a',
        frame1: 'b',
        output: 'c',
        timestep: 0.5,
        modelDir: 'm',
        gpuId: -2,
      }),
    ).toThrow(RangeError);
  });

  it('formats frame filenames and variantIds cleanly', () => {
    expect(formatFrameFilename(0)).toBe('0001.png');
    expect(formatFrameFilename(8)).toBe('0009.png');
    expect(formatFrameFilename(48)).toBe('0049.png');
    expect(buildVariantId('rife-v4.26', 3)).toBe('rife-v4.26_m3');
    expect(
      buildVariantId('rife-v4.26', 3, {
        enabled: true,
        scale: 2,
        stage: 'pre',
      }),
    ).toBe('rife-v4.26_m3_up2x-pre');
  });
});

describe('RifeNcnnBackend M=0 raw bypass and verbatim SHA-256 verification', () => {
  it('copies keyframes verbatim for M=0 without invoking RIFE, verifies SHA-256, and writes frames.json', async () => {
    const root = await makeTempDir('fg-rife-m0-');
    const keyframes = await createMockKeyframes(path.join(root, 'keyframes'), 5, 64, 36);
    const outputDir = path.join(root, 'out_m0');

    let execCalls = 0;
    const execRunner: ExecRunner = async () => {
      execCalls += 1;
      return { exitCode: 0, stdout: '', stderr: '', durationMs: 0 };
    };

    let clockMs = 1000;
    const now = () => {
      clockMs += 25;
      return clockMs;
    };

    const backend = new RifeNcnnBackend({ execRunner, now, gpuName: 'AMD Radeon RX 9070 XT' });
    const variant = await backend.run({
      keyframePaths: keyframes,
      outputDir,
      config: { model: 'rife-v4.26', inbetweens: 0, gpuId: 0 },
      sourceFps: 5,
      shotId: 'bridge_chase_sheet',
    });

    expect(execCalls).toBe(0);
    expect(variant.variantId).toBe('rife-v4.26_m0');
    expect(variant.totalFrames).toBe(5);
    expect(variant.effectiveFps).toBe(5);
    expect(variant.frameFiles).toEqual(['0001.png', '0002.png', '0003.png', '0004.png', '0005.png']);
    expect(variant.keyframeSlots).toEqual([0, 1, 2, 3, 4]);
    expect(variant.width).toBe(64);
    expect(variant.height).toBe(36);
    expect(variant.telemetry.synthesizedFrames).toBe(0);
    expect(variant.telemetry.inferenceTimeMs).toBe(0);
    expect(variant.telemetry.msPerSynthesizedFrame).toBe(0);
    expect(variant.telemetry.keyframeIntegrityVerified).toBe(true);
    expect(variant.telemetry.totalWallTimeMs).toBeGreaterThan(0);

    for (let i = 0; i < keyframes.length; i++) {
      const srcHash = await sha256File(keyframes[i]);
      const outHash = await sha256File(path.join(outputDir, variant.frameFiles[i]));
      expect(outHash).toBe(srcHash);
      expect(variant.keyframeSha256[i]).toBe(srcHash);
    }

    const framesManifest = JSON.parse(
      await readFile(path.join(outputDir, 'frames.json'), 'utf8'),
    ) as FrameGenShotManifest;
    expect(framesManifest.version).toBe(1);
    expect(framesManifest.shotId).toBe('bridge_chase_sheet');
    expect(framesManifest.variants).toHaveLength(1);
    expect(framesManifest.variants[0].variantId).toBe('rife-v4.26_m0');
  });

  it('supports RawPassthroughBackend (id="raw") for M=0', async () => {
    const root = await makeTempDir('fg-raw-');
    const keyframes = await createMockKeyframes(path.join(root, 'keyframes'), 3, 32, 32);
    const outputDir = path.join(root, 'out_raw');

    const rawBackend = new RawPassthroughBackend();
    expect((await rawBackend.isAvailable()).available).toBe(true);
    expect(await rawBackend.listModels()).toEqual(['raw']);

    const variant = await rawBackend.run({
      keyframePaths: keyframes,
      outputDir,
      config: { model: 'raw', inbetweens: 0 },
      sourceFps: 5,
    });
    expect(variant.backend).toBe('raw');
    expect(variant.totalFrames).toBe(3);
    expect(variant.telemetry.keyframeIntegrityVerified).toBe(true);
  });
});

describe('RifeNcnnBackend M>=1 interpolation, SHA-256 tamper detection, telemetry & errors', () => {
  it('copies keyframes to exact i*(M+1) slots, synthesizes intermediates with exact CLI flags, and computes exact telemetry', async () => {
    const root = await makeTempDir('fg-rife-m3-');
    const toolsRoot = path.join(root, 'tools');
    const { tntExe, modelDir } = await createMockRifeTools(toolsRoot);
    const keyframes = await createMockKeyframes(path.join(root, 'keyframes'), 4, 80, 48);
    const outputDir = path.join(root, 'out_m3');

    const recordedCalls: Array<{ cmd: string; args: readonly string[] }> = [];
    let fakeTime = 0;
    const now = () => fakeTime;

    const execRunner: ExecRunner = async (cmd, args) => {
      recordedCalls.push({ cmd, args });
      const outIdx = args.indexOf('-o');
      const outPath = args[outIdx + 1];
      fakeTime += 50; // exact 50ms per synthesized frame
      await createSolidPng(outPath, 80, 48, 128, 128, 128);
      return {
        exitCode: 0,
        stdout: '',
        stderr: '[0 AMD Radeon RX 9070 XT] queueC=1[8] subgroup=64\n',
        durationMs: 50,
      };
    };

    const backend = new RifeNcnnBackend({
      toolsDir: toolsRoot,
      env: {},
      platform: 'win32',
      execRunner,
      now,
      gpuName: 'AMD Radeon RX 9070 XT',
    });

    const variant = await backend.run({
      keyframePaths: keyframes,
      outputDir,
      config: {
        model: 'rife-v4.26',
        inbetweens: 3,
        gpuId: 0,
        uhd: true,
        ttaSpatial: true,
        ttaTemporal: false,
      },
      sourceFps: 5,
    });

    // K=4, M=3 -> N = (4-1)*(3+1)+1 = 13 frames, 9 synthesized
    expect(variant.totalFrames).toBe(13);
    expect(variant.effectiveFps).toBe(20);
    expect(variant.keyframeSlots).toEqual([0, 4, 8, 12]);
    expect(recordedCalls).toHaveLength(9);

    // Check first pair timesteps: 0.25, 0.5, 0.75 -> output 0002.png, 0003.png, 0004.png
    expect(recordedCalls[0].cmd).toBe(tntExe);
    expect(recordedCalls[0].args).toEqual([
      '-0',
      keyframes[0],
      '-1',
      keyframes[1],
      '-o',
      path.join(outputDir, '0002.png'),
      '-s',
      '0.25',
      '-m',
      modelDir,
      '-g',
      '0',
      '-u',
      '-x',
    ]);
    expect(recordedCalls[1].args[7]).toBe('0.5');
    expect(recordedCalls[2].args[7]).toBe('0.75');
    expect(recordedCalls[2].args[5]).toBe(path.join(outputDir, '0004.png'));

    // Check last pair last timestep -> output 0012.png
    expect(recordedCalls[8].args[1]).toBe(keyframes[2]);
    expect(recordedCalls[8].args[3]).toBe(keyframes[3]);
    expect(recordedCalls[8].args[5]).toBe(path.join(outputDir, '0012.png'));
    expect(recordedCalls[8].args[7]).toBe('0.75');

    // Exact telemetry math: 9 frames * 50ms = 450ms inference & wall time
    expect(variant.telemetry.synthesizedFrames).toBe(9);
    expect(variant.telemetry.inferenceTimeMs).toBe(450);
    expect(variant.telemetry.msPerSynthesizedFrame).toBe(50);
    expect(variant.telemetry.totalWallTimeMs).toBe(450);
    expect(variant.telemetry.effectiveFpsThroughput).toBeCloseTo(13 / 0.45, 5);
    expect(variant.telemetry.gpuName).toBe('AMD Radeon RX 9070 XT');
    expect(variant.telemetry.keyframeIntegrityVerified).toBe(true);
    expect(variant.telemetry.inputWidth).toBe(80);
    expect(variant.telemetry.inputHeight).toBe(48);
    expect(variant.telemetry.outputWidth).toBe(80);
    expect(variant.telemetry.outputHeight).toBe(48);

    // Every integer keyframe slot matches original keyframe bit-for-bit
    for (let i = 0; i < keyframes.length; i++) {
      const slotFile = variant.frameFiles[variant.keyframeSlots[i]];
      const expected = await sha256File(keyframes[i]);
      const actual = await sha256File(path.join(outputDir, slotFile));
      expect(actual).toBe(expected);
      expect(variant.keyframeSha256[i]).toBe(expected);
    }
  });

  it('detects tampered keyframe slots via SHA-256 verification and throws KeyframeIntegrityError', async () => {
    const root = await makeTempDir('fg-rife-tamper-');
    const toolsRoot = path.join(root, 'tools');
    await createMockRifeTools(toolsRoot);
    const keyframes = await createMockKeyframes(path.join(root, 'keyframes'), 3, 32, 32);
    const outputDir = path.join(root, 'out_tamper');

    // Malicious mock runner overwrites verbatim keyframe slot 0003.png (slot 2 for M=1)
    const execRunner: ExecRunner = async (_cmd, args) => {
      const outPath = args[args.indexOf('-o') + 1];
      await createSolidPng(outPath, 32, 32, 50, 50, 50);
      await writeFile(path.join(outputDir, '0003.png'), 'tampered-bytes');
      return { exitCode: 0, stdout: '', stderr: '', durationMs: 10 };
    };

    const backend = new RifeNcnnBackend({
      toolsDir: toolsRoot,
      env: {},
      platform: 'win32',
      execRunner,
      gpuName: 'AMD Radeon RX 9070 XT',
    });

    await expect(
      backend.run({
        keyframePaths: keyframes,
        outputDir,
        config: { model: 'rife-v4.26', inbetweens: 1 },
        sourceFps: 5,
      }),
    ).rejects.toThrow(KeyframeIntegrityError);

    // Direct helper catches missing files too
    await expect(
      verifyKeyframeSlotsIntegrity(['deadbeef'], [0], outputDir, ['9999.png']),
    ).rejects.toThrow(KeyframeIntegrityError);
  });

  it('propagates non-zero RIFE process exit codes and missing output file errors cleanly', async () => {
    const root = await makeTempDir('fg-rife-err-');
    const toolsRoot = path.join(root, 'tools');
    await createMockRifeTools(toolsRoot);
    const keyframes = await createMockKeyframes(path.join(root, 'keyframes'), 2, 32, 32);

    const failingRunner: ExecRunner = async () => ({
      exitCode: 1,
      stdout: '',
      stderr: 'vkQueueSubmit failed -4',
      durationMs: 10,
    });

    const failingBackend = new RifeNcnnBackend({
      toolsDir: toolsRoot,
      env: {},
      platform: 'win32',
      execRunner: failingRunner,
      gpuName: 'AMD Radeon RX 9070 XT',
    });

    await expect(
      failingBackend.run({
        keyframePaths: keyframes,
        outputDir: path.join(root, 'out_fail'),
        config: { model: 'rife-v4.26', inbetweens: 1 },
        sourceFps: 5,
      }),
    ).rejects.toThrow(/vkQueueSubmit failed -4/);

    // Exits 0 without producing expected file
    const silentDropRunner: ExecRunner = async () => ({
      exitCode: 0,
      stdout: '',
      stderr: '',
      durationMs: 5,
    });
    const dropBackend = new RifeNcnnBackend({
      toolsDir: toolsRoot,
      env: {},
      platform: 'win32',
      execRunner: silentDropRunner,
      gpuName: 'AMD Radeon RX 9070 XT',
    });

    await expect(
      dropBackend.run({
        keyframePaths: keyframes,
        outputDir: path.join(root, 'out_missing'),
        config: { model: 'rife-v4.26', inbetweens: 1 },
        sourceFps: 5,
      }),
    ).rejects.toThrow(/did not produce expected frame/i);
  });

  it('aborts cleanly when AbortSignal is triggered', async () => {
    const root = await makeTempDir('fg-rife-abort-');
    const keyframes = await createMockKeyframes(path.join(root, 'keyframes'), 2, 32, 32);
    const controller = new AbortController();
    controller.abort();

    const backend = new RifeNcnnBackend({ gpuName: 'AMD Radeon RX 9070 XT' });
    await expect(
      backend.run({
        keyframePaths: keyframes,
        outputDir: path.join(root, 'out_aborted'),
        config: { model: 'rife-v4.26', inbetweens: 1 },
        sourceFps: 5,
        signal: controller.signal,
      }),
    ).rejects.toThrow(/aborted/i);
  });

  it('handles K=1 single keyframe cleanly and reports isAvailable/listModels accurately', async () => {
    const root = await makeTempDir('fg-rife-k1-');
    const toolsRoot = path.join(root, 'tools');
    await createMockRifeTools(toolsRoot);
    const keyframes = await createMockKeyframes(path.join(root, 'keyframes'), 1, 48, 32);

    let execCalls = 0;
    const backend = new RifeNcnnBackend({
      toolsDir: toolsRoot,
      env: {},
      platform: 'win32',
      gpuName: 'AMD Radeon RX 9070 XT',
      execRunner: async () => {
        execCalls += 1;
        return { exitCode: 0, stdout: '', stderr: '', durationMs: 1 };
      },
    });

    expect(await backend.listModels()).toEqual(['rife-v4.26']);
    expect(await backend.isAvailable('rife-v4.26')).toEqual({
      available: true,
      gpuName: 'AMD Radeon RX 9070 XT',
    });
    const missing = await backend.isAvailable('rife-v4.99');
    expect(missing.available).toBe(false);
    expect(missing.reason).toMatch(/rife-v4\.99/);

    const variant = await backend.run({
      keyframePaths: keyframes,
      outputDir: path.join(root, 'out_k1'),
      config: { model: 'rife-v4.26', inbetweens: 3 },
      sourceFps: 5,
    });
    expect(execCalls).toBe(0);
    expect(variant.totalFrames).toBe(1);
    expect(variant.frameFiles).toEqual(['0001.png']);
    expect(variant.telemetry.synthesizedFrames).toBe(0);
    expect(variant.telemetry.keyframeIntegrityVerified).toBe(true);
  });

  it('normalizes relative keyframePaths and outputDir to absolute paths before spawning RIFE under tools cwd', async () => {
    const toolsRoot = await makeTempDir('fg-rife-rel-tools-');
    await createMockRifeTools(toolsRoot);

    // Create temp dir on the same drive as process.cwd() so relative paths are truly relative on Windows
    const cacheBase = path.join(process.cwd(), 'node_modules', '.cache');
    await mkdir(cacheBase, { recursive: true });
    const sameDriveRoot = await mkdtemp(path.join(cacheBase, 'fg-rel-rife-'));
    tempDirs.push(sameDriveRoot);

    const absKeyframes = await createMockKeyframes(path.join(sameDriveRoot, 'kf'), 2, 32, 32);
    const relKeyframes = absKeyframes.map((p) => path.relative(process.cwd(), p));
    const relOutputDir = path.relative(process.cwd(), path.join(sameDriveRoot, 'out'));

    expect(path.isAbsolute(relKeyframes[0])).toBe(false);
    expect(path.isAbsolute(relOutputDir)).toBe(false);

    const capturedArgs: Array<readonly string[]> = [];
    const execRunner: ExecRunner = async (_cmd, args) => {
      capturedArgs.push(args);
      const outPath = args[args.indexOf('-o') + 1];
      await createSolidPng(outPath, 32, 32, 100, 100, 100);
      return { exitCode: 0, stdout: '', stderr: '', durationMs: 10 };
    };

    const backend = new RifeNcnnBackend({
      toolsDir: toolsRoot,
      env: {},
      platform: 'win32',
      execRunner,
      gpuName: 'AMD Radeon RX 9070 XT',
    });

    const variant = await backend.run({
      keyframePaths: relKeyframes,
      outputDir: relOutputDir,
      config: { model: 'rife-v4.26', inbetweens: 1 },
      sourceFps: 5,
      framesDirLabel: '.framegen/shot/rife-v4.26_m1',
    });

    expect(capturedArgs).toHaveLength(1);
    const frame0Arg = capturedArgs[0][capturedArgs[0].indexOf('-0') + 1];
    const frame1Arg = capturedArgs[0][capturedArgs[0].indexOf('-1') + 1];
    const outArg = capturedArgs[0][capturedArgs[0].indexOf('-o') + 1];
    expect(path.isAbsolute(frame0Arg)).toBe(true);
    expect(path.isAbsolute(frame1Arg)).toBe(true);
    expect(path.isAbsolute(outArg)).toBe(true);
    expect(frame0Arg).toBe(absKeyframes[0]);
    expect(frame1Arg).toBe(absKeyframes[1]);
    expect(outArg).toBe(path.join(path.resolve(relOutputDir), '0002.png'));
    expect(variant.framesDir).toBe('.framegen/shot/rife-v4.26_m1');
  });

  it('probes Vulkan GPU before wall-clock start, selects matching gpuId, and caches across runs', async () => {
    const root = await makeTempDir('fg-rife-gpu-cache-');
    const toolsRoot = path.join(root, 'tools');
    await createMockRifeTools(toolsRoot);
    const keyframes = await createMockKeyframes(path.join(root, 'keyframes'), 2, 32, 32);

    let fakeClock = 0;
    let vulkanProbeCalls = 0;
    const multiGpuSummary = `Vulkan Instance Version: 1.4.341
GPU0:
\tdeviceName = AMD Radeon Integrated Graphics
GPU1:
\tdeviceName = AMD Radeon RX 9070 XT
`;

    const execRunner: ExecRunner = async (cmd, args) => {
      if (cmd === 'vulkaninfo') {
        vulkanProbeCalls += 1;
        fakeClock += 500; // heavy probe overhead must NOT leak into totalWallTimeMs
        return { exitCode: 0, stdout: multiGpuSummary, stderr: '', durationMs: 500 };
      }
      if (args[0] === '-l') {
        fakeClock += 200;
        return { exitCode: 0, stdout: '', stderr: '', durationMs: 200 };
      }
      const outPath = args[args.indexOf('-o') + 1];
      fakeClock += 40;
      await createSolidPng(outPath, 32, 32, 120, 120, 120);
      return { exitCode: 0, stdout: '', stderr: '', durationMs: 40 };
    };

    const backend = new RifeNcnnBackend({
      toolsDir: toolsRoot,
      env: {},
      platform: 'win32',
      execRunner,
      now: () => fakeClock,
    });

    const run1 = await backend.run({
      keyframePaths: keyframes,
      outputDir: path.join(root, 'run1'),
      config: { model: 'rife-v4.26', inbetweens: 1, gpuId: 1 },
      sourceFps: 5,
    });

    const run2 = await backend.run({
      keyframePaths: keyframes,
      outputDir: path.join(root, 'run2'),
      config: { model: 'rife-v4.26', inbetweens: 1, gpuId: 0 },
      sourceFps: 5,
    });

    expect(vulkanProbeCalls).toBe(1);
    expect(run1.telemetry.gpuName).toBe('AMD Radeon RX 9070 XT');
    expect(run1.telemetry.totalWallTimeMs).toBe(40);
    expect(run1.telemetry.inferenceTimeMs).toBe(40);

    expect(run2.telemetry.gpuName).toBe('AMD Radeon Integrated Graphics');
    expect(run2.telemetry.totalWallTimeMs).toBe(40);
    expect(run2.telemetry.inferenceTimeMs).toBe(40);
  });
});

describe('readPngColorType and defensive RGBA-to-RGB normalization for RIFE', () => {
  it('detects PNG IHDR color types accurately and returns null for non-PNG / missing files', async () => {
    const root = await makeTempDir('fg-png-ct-');
    const rgbPath = path.join(root, 'rgb.png');
    const rgbaPath = path.join(root, 'rgba.png');
    const grayAlphaPath = path.join(root, 'ga.png');
    const jpegPath = path.join(root, 'photo.jpg');
    const mockStubPath = path.join(root, 'stub.bin');

    await createSolidPng(rgbPath, 16, 16, 10, 20, 30);
    await createSolidRgbaPng(rgbaPath, 16, 16, 10, 20, 30, 1);
    await createGrayAlphaPng(grayAlphaPath, 16, 16, 120);
    const jpegBytes = await sharp({
      create: { width: 16, height: 16, channels: 3, background: { r: 10, g: 20, b: 30 } },
    })
      .jpeg({ quality: 90 })
      .toBuffer();
    await writeFile(jpegPath, jpegBytes);
    await writeFile(mockStubPath, 'tiny-mock-bytes');

    expect(await readPngColorType(rgbPath)).toBe(2);
    expect(await readPngColorType(rgbaPath)).toBe(6);
    expect(await readPngColorType(grayAlphaPath)).toBe(4);
    expect(await readPngColorType(jpegPath)).toBeNull();
    expect(await readPngColorType(mockStubPath)).toBeNull();
    expect(await readPngColorType(path.join(root, 'does-not-exist.png'))).toBeNull();
  });

  it('normalizes 32-bit RGBA (colorType=6) PNG keyframes to temp 24-bit RGB (colorType=2) for RIFE, cleans up temp files, and preserves verbatim SHA-256 slots', async () => {
    const root = await makeTempDir('fg-rife-rgba-norm-');
    const toolsRoot = path.join(root, 'tools');
    await createMockRifeTools(toolsRoot);

    const kfDir = path.join(root, 'rgba_keyframes');
    await mkdir(kfDir, { recursive: true });
    const palette: Array<[number, number, number]> = [
      [210, 40, 120],
      [35, 185, 230],
      [240, 175, 45],
    ];
    const rgbaKeyframes: string[] = [];
    const originalHashes: string[] = [];
    for (let i = 0; i < palette.length; i++) {
      const kfPath = path.join(kfDir, formatFrameFilename(i));
      const [r, g, b] = palette[i];
      await createSolidRgbaPng(kfPath, 64, 36, r, g, b, 1);
      expect(await readPngColorType(kfPath)).toBe(6);
      rgbaKeyframes.push(kfPath);
      originalHashes.push(await sha256File(kfPath));
    }

    const outputDir = path.join(root, 'out_rgba_m2');
    const observedTempInputPaths = new Set<string>();
    const observedTempDirs = new Set<string>();
    const inspectedPairs: Array<{
      frame0ColorType: number | null;
      frame1ColorType: number | null;
      frame0Channels: number | undefined;
      frame1Channels: number | undefined;
      frame0Rgb: [number, number, number];
      frame1Rgb: [number, number, number];
    }> = [];

    const execRunner: ExecRunner = async (_cmd, args) => {
      const frame0 = args[args.indexOf('-0') + 1];
      const frame1 = args[args.indexOf('-1') + 1];
      const outPath = args[args.indexOf('-o') + 1];

      // Both inputs passed to RIFE must be temporary normalized files, not the raw RGBA originals
      expect(rgbaKeyframes).not.toContain(frame0);
      expect(rgbaKeyframes).not.toContain(frame1);
      expect(existsSync(frame0)).toBe(true);
      expect(existsSync(frame1)).toBe(true);

      observedTempInputPaths.add(frame0);
      observedTempInputPaths.add(frame1);
      observedTempDirs.add(path.dirname(frame0));
      observedTempDirs.add(path.dirname(frame1));

      const f0Bytes = await readFile(frame0);
      const f1Bytes = await readFile(frame1);
      expect(f0Bytes[25]).toBe(2);
      expect(f1Bytes[25]).toBe(2);

      const f0Meta = await sharp(f0Bytes).metadata();
      const f1Meta = await sharp(f1Bytes).metadata();
      const f0Raw = await sharp(f0Bytes).raw().toBuffer();
      const f1Raw = await sharp(f1Bytes).raw().toBuffer();

      inspectedPairs.push({
        frame0ColorType: await readPngColorType(frame0),
        frame1ColorType: await readPngColorType(frame1),
        frame0Channels: f0Meta.channels,
        frame1Channels: f1Meta.channels,
        frame0Rgb: [f0Raw[0], f0Raw[1], f0Raw[2]],
        frame1Rgb: [f1Raw[0], f1Raw[1], f1Raw[2]],
      });

      await createSolidPng(outPath, 64, 36, 128, 128, 128);
      return { exitCode: 0, stdout: '', stderr: '', durationMs: 15 };
    };

    const backend = new RifeNcnnBackend({
      toolsDir: toolsRoot,
      env: {},
      platform: 'win32',
      execRunner,
      gpuName: 'AMD Radeon RX 9070 XT',
    });

    const variant = await backend.run({
      keyframePaths: rgbaKeyframes,
      outputDir,
      config: { model: 'rife-v4.26', inbetweens: 2, gpuId: 0 },
      sourceFps: 5,
    });

    // K=3, M=2 -> 2 pairs * 2 timesteps = 4 RIFE calls
    expect(inspectedPairs).toHaveLength(4);
    for (const pair of inspectedPairs) {
      expect(pair.frame0ColorType).toBe(2);
      expect(pair.frame1ColorType).toBe(2);
      expect(pair.frame0Channels).toBe(3);
      expect(pair.frame1Channels).toBe(3);
    }
    // Confirm RGB values were preserved accurately in temp normalized PNGs
    expect(inspectedPairs[0].frame0Rgb).toEqual(palette[0]);
    expect(inspectedPairs[0].frame1Rgb).toEqual(palette[1]);
    expect(inspectedPairs[2].frame0Rgb).toEqual(palette[1]);
    expect(inspectedPairs[2].frame1Rgb).toEqual(palette[2]);

    // Temp normalization files and temp directory must be cleaned up after run() completes
    expect(observedTempInputPaths.size).toBe(3);
    expect(observedTempDirs.size).toBe(1);
    for (const tempFile of observedTempInputPaths) {
      expect(existsSync(tempFile)).toBe(false);
    }
    for (const tempDir of observedTempDirs) {
      expect(existsSync(tempDir)).toBe(false);
    }

    // Original RGBA keyframes remain untouched and integer slots match SHA-256 bit-for-bit
    expect(variant.telemetry.keyframeIntegrityVerified).toBe(true);
    expect(variant.keyframeSlots).toEqual([0, 3, 6]);
    for (let i = 0; i < rgbaKeyframes.length; i++) {
      expect(await readPngColorType(rgbaKeyframes[i])).toBe(6);
      expect(await sha256File(rgbaKeyframes[i])).toBe(originalHashes[i]);
      const slotPath = path.join(outputDir, variant.frameFiles[variant.keyframeSlots[i]]);
      expect(await sha256File(slotPath)).toBe(originalHashes[i]);
      expect(variant.keyframeSha256[i]).toBe(originalHashes[i]);
    }
  });

  it('normalizes gray+alpha (colorType=4) PNGs and still cleans up temp dir when RIFE fails', async () => {
    const root = await makeTempDir('fg-rife-ga-fail-');
    const toolsRoot = path.join(root, 'tools');
    await createMockRifeTools(toolsRoot);

    const kf0 = path.join(root, '0001.png');
    const kf1 = path.join(root, '0002.png');
    await createGrayAlphaPng(kf0, 32, 32, 70);
    await createGrayAlphaPng(kf1, 32, 32, 180);
    expect(await readPngColorType(kf0)).toBe(4);
    expect(await readPngColorType(kf1)).toBe(4);

    let capturedTempDir = '';
    const execRunner: ExecRunner = async (_cmd, args) => {
      const frame0 = args[args.indexOf('-0') + 1];
      const frame1 = args[args.indexOf('-1') + 1];
      capturedTempDir = path.dirname(frame0);
      expect(await readPngColorType(frame0)).toBe(2);
      expect(await readPngColorType(frame1)).toBe(2);
      return { exitCode: 1, stdout: '', stderr: 'simulated RIFE failure', durationMs: 5 };
    };

    const backend = new RifeNcnnBackend({
      toolsDir: toolsRoot,
      env: {},
      platform: 'win32',
      execRunner,
      gpuName: 'AMD Radeon RX 9070 XT',
    });

    await expect(
      backend.run({
        keyframePaths: [kf0, kf1],
        outputDir: path.join(root, 'out_fail'),
        config: { model: 'rife-v4.26', inbetweens: 1 },
        sourceFps: 5,
      }),
    ).rejects.toThrow(/simulated RIFE failure/);

    expect(capturedTempDir.length).toBeGreaterThan(0);
    expect(existsSync(capturedTempDir)).toBe(false);
  });

  it('skips sharp normalization on non-PNG synthetic mock byte inputs (fast path)', async () => {
    const root = await makeTempDir('fg-rife-mock-bytes-');
    const toolsRoot = path.join(root, 'tools');
    await createMockRifeTools(toolsRoot);

    const kf0 = path.join(root, '0001.png');
    const kf1 = path.join(root, '0002.png');
    await writeFile(kf0, 'mock-bytes-frame-0');
    await writeFile(kf1, 'mock-bytes-frame-1');
    expect(await readPngColorType(kf0)).toBeNull();

    const receivedInputs: Array<[string, string]> = [];
    const execRunner: ExecRunner = async (_cmd, args) => {
      receivedInputs.push([args[args.indexOf('-0') + 1], args[args.indexOf('-1') + 1]]);
      await writeFile(args[args.indexOf('-o') + 1], 'mock-synthesized');
      return { exitCode: 0, stdout: '', stderr: '', durationMs: 2 };
    };

    const backend = new RifeNcnnBackend({
      toolsDir: toolsRoot,
      env: {},
      platform: 'win32',
      execRunner,
      gpuName: 'AMD Radeon RX 9070 XT',
    });

    const variant = await backend.run({
      keyframePaths: [kf0, kf1],
      outputDir: path.join(root, 'out_mock'),
      config: { model: 'rife-v4.26', inbetweens: 1 },
      sourceFps: 5,
    });

    expect(receivedInputs).toEqual([[kf0, kf1]]);
    expect(variant.telemetry.keyframeIntegrityVerified).toBe(true);
  });
});

describe('RifeNcnnBackend single-process directory-batch mode (-i/-o/-n)', () => {
  it('builds exact directory-batch CLI args (-i/-o/-n/-m/-g/-f) and validates inputs', () => {
    expect(
      buildRifeDirArgs({
        inputDir: 'in_dir',
        outputDir: 'out_dir',
        totalFrames: 19,
        modelDir: 'tools/rife-v4.26',
        gpuId: 0,
      }),
    ).toEqual([
      '-i',
      'in_dir',
      '-o',
      'out_dir',
      '-n',
      '19',
      '-m',
      'tools/rife-v4.26',
      '-g',
      '0',
      '-f',
      '%04d.png',
    ]);

    expect(
      buildRifeDirArgs({
        inputDir: 'in',
        outputDir: 'out',
        totalFrames: 97,
        modelDir: 'm',
        gpuId: 1,
        padDigits: 6,
        uhd: true,
        ttaSpatial: true,
        ttaTemporal: true,
        threads: '2:4:2',
        verbose: true,
      }),
    ).toEqual([
      '-i',
      'in',
      '-o',
      'out',
      '-n',
      '97',
      '-m',
      'm',
      '-g',
      '1',
      '-f',
      '%06d.png',
      '-u',
      '-x',
      '-z',
      '-j',
      '2:4:2',
      '-v',
    ]);

    expect(() =>
      buildRifeDirArgs({ inputDir: 'in', outputDir: 'out', totalFrames: 1, modelDir: 'm' }),
    ).toThrow(RangeError);
    expect(() =>
      buildRifeDirArgs({ inputDir: 'in', outputDir: 'out', totalFrames: 5, modelDir: 'm', gpuId: -2 }),
    ).toThrow(RangeError);
  });

  it('spawns rife-ncnn-vulkan ONCE in directory mode, restores verbatim SHA-256 keyframes, and cleans temp input dir', async () => {
    const root = await makeTempDir('fg-rife-dir-batch-');
    const toolsRoot = path.join(root, 'tools');
    const { tntExe, modelDir } = await createMockRifeTools(toolsRoot);
    const keyframes = await createMockKeyframes(path.join(root, 'keyframes'), 4, 80, 48);
    const outputDir = path.join(root, 'out_dir_m2');

    const calls: Array<{ cmd: string; args: readonly string[] }> = [];
    let stagedInDir = '';
    let fakeClock = 0;

    const execRunner: ExecRunner = async (cmd, args) => {
      calls.push({ cmd, args });
      stagedInDir = args[args.indexOf('-i') + 1];
      const outDir = args[args.indexOf('-o') + 1];
      const total = Number(args[args.indexOf('-n') + 1]);
      expect(existsSync(stagedInDir)).toBe(true);
      // Verify all 4 input frames were staged 0001..0004
      for (let i = 0; i < 4; i++) {
        expect(existsSync(path.join(stagedInDir, formatFrameFilename(i)))).toBe(true);
      }
      // Intentionally write slightly different pixels on ALL output slots (including interior keyframe slots)
      // to prove RifeNcnnBackend restores verbatim keyframe bytes for bit-exact SHA-256 parity!
      for (let idx = 0; idx < total; idx++) {
        await createSolidPng(path.join(outDir, formatFrameFilename(idx)), 80, 48, 99, 99, 99);
      }
      fakeClock += 120;
      return { exitCode: 0, stdout: '', stderr: '', durationMs: 120 };
    };

    const backend = new RifeNcnnBackend({
      toolsDir: toolsRoot,
      env: {},
      platform: 'win32',
      execRunner,
      now: () => fakeClock,
      gpuName: 'AMD Radeon RX 9070 XT',
      executionMode: 'directory',
    });

    const variant = await backend.run({
      keyframePaths: keyframes,
      outputDir,
      config: { model: 'rife-v4.26', inbetweens: 2, gpuId: 0 },
      sourceFps: 16,
    });

    // Single process spawn instead of 6!
    expect(calls).toHaveLength(1);
    expect(calls[0].cmd).toBe(tntExe);
    expect(calls[0].args).toContain('-i');
    expect(calls[0].args[calls[0].args.indexOf('-n') + 1]).toBe('10');
    expect(calls[0].args[calls[0].args.indexOf('-m') + 1]).toBe(modelDir);
    expect(calls[0].args[calls[0].args.indexOf('-f') + 1]).toBe('%04d.png');

    // Temp input directory inside outputDir must be cleaned up after batch
    expect(stagedInDir.startsWith(outputDir)).toBe(true);
    expect(existsSync(stagedInDir)).toBe(false);

    // K=4, M=2 -> N=10 frames (6 synthesized), bit-exact SHA-256 parity on slots [0, 3, 6, 9]
    expect(variant.totalFrames).toBe(10);
    expect(variant.keyframeSlots).toEqual([0, 3, 6, 9]);
    expect(variant.telemetry.synthesizedFrames).toBe(6);
    expect(variant.telemetry.inferenceTimeMs).toBe(120);
    expect(variant.telemetry.msPerSynthesizedFrame).toBe(20);
    expect(variant.telemetry.keyframeIntegrityVerified).toBe(true);

    for (let i = 0; i < keyframes.length; i++) {
      const expected = await sha256File(keyframes[i]);
      const actual = await sha256File(path.join(outputDir, variant.frameFiles[variant.keyframeSlots[i]]));
      expect(actual).toBe(expected);
    }
  });
});
