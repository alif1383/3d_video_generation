import { mkdir, mkdtemp, rm, writeFile } from 'node:fs/promises';
import os from 'node:os';
import path from 'node:path';
import { afterEach, describe, expect, it } from 'vitest';
import {
  discoverRealEsrganInstallation,
  discoverRifeInstallations,
  getDefaultRealEsrganModel,
  isTntwiseRequiredModel,
  isValidRifeModelDir,
  listAvailableRifeModels,
  parseNcnnGpuList,
  parseVulkanInfoSummary,
  probeVulkanGpu,
  resolveRealEsrganTool,
  resolveRifeTool,
  resolveToolsDir,
  setupTools,
  validateRealEsrganModelScale,
  type ExecRunner,
} from '../../src/framegen/toolManager.js';

const tempDirs: string[] = [];

async function makeTempDir(prefix: string): Promise<string> {
  const dir = await mkdtemp(path.join(os.tmpdir(), prefix));
  tempDirs.push(dir);
  return dir;
}

async function createRifeModelDir(parentDir: string, modelName: string, valid = true): Promise<string> {
  const dir = path.join(parentDir, modelName);
  await mkdir(dir, { recursive: true });
  await writeFile(path.join(dir, 'flownet.param'), 'param-stub');
  if (valid) {
    await writeFile(path.join(dir, 'flownet.bin'), 'bin-stub');
  }
  return dir;
}

async function createMockToolsLayout(toolsRoot: string): Promise<{
  nihuiExe: string;
  tntwiseExe: string;
  realesrganExe: string;
  realesrganModelsDir: string;
}> {
  // Exact nihui 20221029 layout
  const nihuiDir = path.join(toolsRoot, 'nihui-rife', 'rife-ncnn-vulkan-20221029-windows');
  await mkdir(nihuiDir, { recursive: true });
  const nihuiExe = path.join(nihuiDir, 'rife-ncnn-vulkan.exe');
  await writeFile(nihuiExe, 'nihui-exe');
  await createRifeModelDir(nihuiDir, 'rife-v4.6');
  await createRifeModelDir(nihuiDir, 'rife-anime');
  await createRifeModelDir(nihuiDir, 'rife-incomplete', false); // missing flownet.bin

  // Exact TNTwise 3-level archive nesting: rife-ncnn-vulkan-refs/heads/master-windows/
  const tntwiseDir = path.join(
    toolsRoot,
    'tntwise-rife',
    'rife-ncnn-vulkan-refs',
    'heads',
    'master-windows',
  );
  await mkdir(tntwiseDir, { recursive: true });
  const tntwiseExe = path.join(tntwiseDir, 'rife-ncnn-vulkan.exe');
  await writeFile(tntwiseExe, 'tntwise-exe');
  for (const model of [
    'rife-v4.6',
    'rife-v4.25',
    'rife-v4.25-lite',
    'rife-v4.25-heavy',
    'rife-v4.26',
    'rife-v4.26-large',
  ]) {
    await createRifeModelDir(tntwiseDir, model);
  }
  await createRifeModelDir(tntwiseDir, 'rife-broken-dir', false);

  // Exact Real-ESRGAN layout
  const esrganDir = path.join(toolsRoot, 'realesrgan');
  const realesrganModelsDir = path.join(esrganDir, 'models');
  await mkdir(realesrganModelsDir, { recursive: true });
  const realesrganExe = path.join(esrganDir, 'realesrgan-ncnn-vulkan.exe');
  await writeFile(realesrganExe, 'esrgan-exe');

  for (const stem of [
    'realesr-animevideov3-x2',
    'realesr-animevideov3-x3',
    'realesr-animevideov3-x4',
    'realesrgan-x4plus',
    'realesrgan-x4plus-anime',
  ]) {
    await writeFile(path.join(realesrganModelsDir, `${stem}.param`), 'p');
    await writeFile(path.join(realesrganModelsDir, `${stem}.bin`), 'b');
  }
  // Orphan .param without .bin must be ignored
  await writeFile(path.join(realesrganModelsDir, 'realesrnet-x4plus.param'), 'orphan');

  return { nihuiExe, tntwiseExe, realesrganExe, realesrganModelsDir };
}

afterEach(async () => {
  while (tempDirs.length > 0) {
    const dir = tempDirs.pop()!;
    await rm(dir, { recursive: true, force: true });
  }
});

describe('resolveToolsDir', () => {
  it('honors precedence: explicit toolsDir > FRAMEGEN_TOOLS_DIR > LOCALAPPDATA', () => {
    expect(
      resolveToolsDir({
        toolsDir: 'D:\\custom\\tools',
        env: { FRAMEGEN_TOOLS_DIR: 'D:\\env\\tools', LOCALAPPDATA: 'C:\\Users\\a\\AppData\\Local' },
        platform: 'win32',
      }),
    ).toBe(path.resolve('D:\\custom\\tools'));

    expect(
      resolveToolsDir({
        env: { FRAMEGEN_TOOLS_DIR: 'D:\\env\\tools', LOCALAPPDATA: 'C:\\Users\\a\\AppData\\Local' },
        platform: 'win32',
      }),
    ).toBe(path.resolve('D:\\env\\tools'));

    expect(
      resolveToolsDir({
        env: { LOCALAPPDATA: 'C:\\Users\\tester\\AppData\\Local' },
        platform: 'win32',
      }),
    ).toBe(path.join('C:\\Users\\tester\\AppData\\Local', 'frame-gen-studio', 'tools'));
  });
});

describe('recursive RIFE discovery and v4.6 vs v4.25/v4.26 routing', () => {
  it('discovers both nihui and 3-level nested TNTwise binaries and ignores incomplete model dirs', async () => {
    const toolsRoot = await makeTempDir('fg-tools-');
    const layout = await createMockToolsLayout(toolsRoot);

    const installs = discoverRifeInstallations({ toolsDir: toolsRoot, env: {}, platform: 'win32' });
    expect(installs).toHaveLength(2);

    const nihui = installs.find((i) => i.engine === 'nihui');
    const tntwise = installs.find((i) => i.engine === 'tntwise');
    expect(nihui?.binaryPath).toBe(layout.nihuiExe);
    expect(tntwise?.binaryPath).toBe(layout.tntwiseExe);

    expect(Object.keys(nihui!.models).sort()).toEqual(['rife-anime', 'rife-v4.6']);
    expect(nihui!.models['rife-incomplete']).toBeUndefined();
    expect(tntwise!.models['rife-broken-dir']).toBeUndefined();
    expect(isValidRifeModelDir(tntwise!.models['rife-v4.26'])).toBe(true);

    const models = listAvailableRifeModels({ toolsDir: toolsRoot, env: {}, platform: 'win32' });
    expect(models).toEqual([
      'rife-anime',
      'rife-v4.25',
      'rife-v4.25-heavy',
      'rife-v4.25-lite',
      'rife-v4.26',
      'rife-v4.26-large',
      'rife-v4.6',
    ]);
  });

  it('classifies v4.25*/v4.26* models as requiring TNTwise while v4.6 does not', () => {
    expect(isTntwiseRequiredModel('rife-v4.25')).toBe(true);
    expect(isTntwiseRequiredModel('rife-v4.25-lite')).toBe(true);
    expect(isTntwiseRequiredModel('rife-v4.25-heavy')).toBe(true);
    expect(isTntwiseRequiredModel('rife-v4.26')).toBe(true);
    expect(isTntwiseRequiredModel('rife-v4.26-large')).toBe(true);
    expect(isTntwiseRequiredModel('rife-v4.7')).toBe(true);
    expect(isTntwiseRequiredModel('rife-v4.6')).toBe(false);
    expect(isTntwiseRequiredModel('rife-v4')).toBe(false);
    expect(isTntwiseRequiredModel('rife-anime')).toBe(false);
  });

  it('routes v4.25*/v4.26* strictly to TNTwise and v4.6 to nihui (with fallback/preference to TNTwise)', async () => {
    const toolsRoot = await makeTempDir('fg-route-');
    const layout = await createMockToolsLayout(toolsRoot);

    // v4.25* and v4.26* route strictly to TNTwise
    for (const model of ['rife-v4.25', 'rife-v4.25-lite', 'rife-v4.26', 'rife-v4.26-large']) {
      const resolved = resolveRifeTool(model, { toolsDir: toolsRoot, env: {}, platform: 'win32' });
      expect(resolved.engine).toBe('tntwise');
      expect(resolved.binaryPath).toBe(layout.tntwiseExe);
      expect(resolved.modelDir).toBe(path.join(path.dirname(layout.tntwiseExe), model));
    }

    // v4.6 prefers nihui by default
    const v46Default = resolveRifeTool('rife-v4.6', {
      toolsDir: toolsRoot,
      env: {},
      platform: 'win32',
    });
    expect(v46Default.engine).toBe('nihui');
    expect(v46Default.binaryPath).toBe(layout.nihuiExe);

    // v4.6 can explicitly target TNTwise
    const v46Tnt = resolveRifeTool('rife-v4.6', {
      toolsDir: toolsRoot,
      env: {},
      platform: 'win32',
      preferredEngine: 'tntwise',
    });
    expect(v46Tnt.engine).toBe('tntwise');
    expect(v46Tnt.binaryPath).toBe(layout.tntwiseExe);
  });

  it('falls back to TNTwise for rife-v4.6 when only TNTwise is installed, and rejects v4.26 when only nihui is installed', async () => {
    const tntOnlyRoot = await makeTempDir('fg-tnt-only-');
    const tntDir = path.join(tntOnlyRoot, 'tntwise-rife', 'rife-ncnn-vulkan-refs', 'heads', 'master-windows');
    await mkdir(tntDir, { recursive: true });
    const tntExe = path.join(tntDir, 'rife-ncnn-vulkan.exe');
    await writeFile(tntExe, 'tnt');
    await createRifeModelDir(tntDir, 'rife-v4.6');
    await createRifeModelDir(tntDir, 'rife-v4.26');

    const v46FromTnt = resolveRifeTool('rife-v4.6', {
      toolsDir: tntOnlyRoot,
      env: {},
      platform: 'win32',
    });
    expect(v46FromTnt.engine).toBe('tntwise');
    expect(v46FromTnt.binaryPath).toBe(tntExe);

    // Even if someone drops a rife-v4.26 folder inside nihui, routing refuses nihui for v4.26
    const nihuiOnlyRoot = await makeTempDir('fg-nihui-only-');
    const nihuiDir = path.join(nihuiOnlyRoot, 'nihui-rife', 'rife-ncnn-vulkan-20221029-windows');
    await mkdir(nihuiDir, { recursive: true });
    await writeFile(path.join(nihuiDir, 'rife-ncnn-vulkan.exe'), 'nihui');
    await createRifeModelDir(nihuiDir, 'rife-v4.6');
    await createRifeModelDir(nihuiDir, 'rife-v4.26'); // incompatible with nihui binary

    expect(() =>
      resolveRifeTool('rife-v4.26', { toolsDir: nihuiOnlyRoot, env: {}, platform: 'win32' }),
    ).toThrow(/requires the TNTwise rife-ncnn-vulkan build/i);
  });

  it('honors FRAMEGEN_TOOLS_DIR and RIFE_NCNN_BIN overrides and produces clear missing-tool errors', async () => {
    const toolsRoot = await makeTempDir('fg-env-');
    const layout = await createMockToolsLayout(toolsRoot);

    const viaToolsEnv = resolveRifeTool('rife-v4.26', {
      env: { FRAMEGEN_TOOLS_DIR: toolsRoot },
      platform: 'win32',
    });
    expect(viaToolsEnv.binaryPath).toBe(layout.tntwiseExe);

    const viaBinEnv = resolveRifeTool('rife-v4.26', {
      env: { RIFE_NCNN_BIN: layout.tntwiseExe },
      platform: 'win32',
    });
    expect(viaBinEnv.binaryPath).toBe(layout.tntwiseExe);

    // RIFE_NCNN_BIN pointing to nihui rejects v4.26
    expect(() =>
      resolveRifeTool('rife-v4.26', {
        env: { RIFE_NCNN_BIN: layout.nihuiExe },
        platform: 'win32',
      }),
    ).toThrow(/requires the TNTwise/i);

    // Missing RIFE_NCNN_BIN
    expect(() =>
      resolveRifeTool('rife-v4.6', {
        env: { RIFE_NCNN_BIN: path.join(toolsRoot, 'does-not-exist.exe') },
        platform: 'win32',
      }),
    ).toThrow(/RIFE_NCNN_BIN points to a missing binary/i);

    // Empty tools directory
    const emptyDir = await makeTempDir('fg-empty-');
    expect(() =>
      resolveRifeTool('rife-v4.6', { toolsDir: emptyDir, env: {}, platform: 'win32' }),
    ).toThrow(/No rife-ncnn-vulkan binary found/i);

    // Missing model in valid tools directory lists available models
    expect(() =>
      resolveRifeTool('rife-v9.99', { toolsDir: toolsRoot, env: {}, platform: 'win32' }),
    ).toThrow(/Available models:.*rife-v4\.26/);
  });
});

describe('Real-ESRGAN discovery and model/scale compatibility validation', () => {
  it('discovers bundled models with exact scale sets and ignores orphan .param files', async () => {
    const toolsRoot = await makeTempDir('fg-esrgan-');
    const layout = await createMockToolsLayout(toolsRoot);

    const install = discoverRealEsrganInstallation({
      toolsDir: toolsRoot,
      env: {},
      platform: 'win32',
    });
    expect(install).toBeDefined();
    expect(install!.binaryPath).toBe(layout.realesrganExe);
    expect(install!.modelsDir).toBe(layout.realesrganModelsDir);
    expect(install!.models['realesr-animevideov3']?.supportedScales).toEqual([2, 3, 4]);
    expect(install!.models['realesrgan-x4plus']?.supportedScales).toEqual([4]);
    expect(install!.models['realesrgan-x4plus-anime']?.supportedScales).toEqual([4]);
    expect(install!.models['realesrnet-x4plus']).toBeUndefined();
  });

  it('selects scale-compatible default models and rejects x4-only models for scale=2', async () => {
    const toolsRoot = await makeTempDir('fg-esrgan-val-');
    await createMockToolsLayout(toolsRoot);

    expect(getDefaultRealEsrganModel(2)).toBe('realesr-animevideov3');
    expect(getDefaultRealEsrganModel(4)).toBe('realesrgan-x4plus');

    const resolved2x = resolveRealEsrganTool(2, undefined, {
      toolsDir: toolsRoot,
      env: {},
      platform: 'win32',
    });
    expect(resolved2x.modelName).toBe('realesr-animevideov3');
    expect(resolved2x.scale).toBe(2);

    const resolved4x = resolveRealEsrganTool(4, 'realesrgan-x4plus', {
      toolsDir: toolsRoot,
      env: {},
      platform: 'win32',
    });
    expect(resolved4x.modelName).toBe('realesrgan-x4plus');
    expect(resolved4x.scale).toBe(4);

    // Reject x4-only models at scale=2 (both via resolveRealEsrganTool and direct validation)
    expect(() =>
      resolveRealEsrganTool(2, 'realesrgan-x4plus', {
        toolsDir: toolsRoot,
        env: {},
        platform: 'win32',
      }),
    ).toThrow(/incompatible with scale=2/i);

    expect(() =>
      resolveRealEsrganTool(2, 'realesrgan-x4plus-anime', {
        toolsDir: toolsRoot,
        env: {},
        platform: 'win32',
      }),
    ).toThrow(/incompatible with scale=2/i);

    expect(() => validateRealEsrganModelScale('realesrgan-x4plus', 2)).toThrow(
      /realesr-animevideov3/i,
    );
    expect(() => validateRealEsrganModelScale('realesr-animevideov3', 3)).toThrow(RangeError);
  });

  it('honors REALESRGAN_BIN override and throws clear errors when missing', async () => {
    const toolsRoot = await makeTempDir('fg-esrgan-env-');
    const layout = await createMockToolsLayout(toolsRoot);

    const resolved = resolveRealEsrganTool(2, 'realesr-animevideov3', {
      env: { REALESRGAN_BIN: layout.realesrganExe },
      platform: 'win32',
    });
    expect(resolved.binaryPath).toBe(layout.realesrganExe);

    expect(() =>
      resolveRealEsrganTool(2, undefined, {
        env: { REALESRGAN_BIN: path.join(toolsRoot, 'missing-esrgan.exe') },
        platform: 'win32',
      }),
    ).toThrow(/REALESRGAN_BIN points to a missing binary/i);

    const emptyDir = await makeTempDir('fg-esrgan-empty-');
    expect(() =>
      resolveRealEsrganTool(2, undefined, { toolsDir: emptyDir, env: {}, platform: 'win32' }),
    ).toThrow(/No realesrgan-ncnn-vulkan binary found/i);

    // Binary present but models directory has no valid .param + .bin pairs
    const noModelsRoot = await makeTempDir('fg-esrgan-nomodels-');
    const esrDir = path.join(noModelsRoot, 'realesrgan');
    await mkdir(path.join(esrDir, 'models'), { recursive: true });
    await writeFile(path.join(esrDir, 'realesrgan-ncnn-vulkan.exe'), 'exe');
    expect(() =>
      resolveRealEsrganTool(2, undefined, { toolsDir: noModelsRoot, env: {}, platform: 'win32' }),
    ).toThrow(/no valid model pairs/i);
  });
});

describe('Vulkan GPU probing & RX 9070 XT parsing', () => {
  const sampleVulkanInfo = `==========
VULKANINFO
==========

Vulkan Instance Version: 1.4.341

Devices:
========
GPU0:
\tapiVersion         = 1.4.349
\tdriverVersion      = 2.0.395
\tvendorID           = 0x1002
\tdeviceID           = 0x7550
\tdeviceType         = PHYSICAL_DEVICE_TYPE_DISCRETE_GPU
\tdeviceName         = AMD Radeon RX 9070 XT
\tdriverID           = DRIVER_ID_AMD_PROPRIETARY
\tdriverInfo         = 26.10.44 (LLPC)
`;

  const sampleNcnnOutput =
    '[0 AMD Radeon RX 9070 XT]  queueC=1[8]  queueG=0[8]  queueT=2[1]  fp16-p/s/a=1/1/1  int8-p/s/a=1/1/1  subgroup=64\n';

  it('parses vulkaninfo --summary and ncnn -l RX 9070 XT output accurately', () => {
    const summary = parseVulkanInfoSummary(sampleVulkanInfo);
    expect(summary.available).toBe(true);
    expect(summary.vulkanInstanceVersion).toBe('1.4.341');
    expect(summary.primaryGpu).toMatchObject({
      index: 0,
      name: 'AMD Radeon RX 9070 XT',
      deviceType: 'PHYSICAL_DEVICE_TYPE_DISCRETE_GPU',
      vendorId: '0x1002',
      deviceId: '0x7550',
      apiVersion: '1.4.349',
      driverVersion: '2.0.395',
      driverInfo: '26.10.44 (LLPC)',
    });

    const ncnn = parseNcnnGpuList(sampleNcnnOutput);
    expect(ncnn).toHaveLength(1);
    expect(ncnn[0]).toMatchObject({
      index: 0,
      name: 'AMD Radeon RX 9070 XT',
      subgroupSize: 64,
      fp16Supported: true,
    });
  });

  it('merges vulkaninfo and TNTwise -l probe results via injectable execRunner', async () => {
    const toolsRoot = await makeTempDir('fg-probe-');
    await createMockToolsLayout(toolsRoot);

    const execRunner: ExecRunner = async (command, args) => {
      if (command === 'vulkaninfo' && args[0] === '--summary') {
        return { exitCode: 0, stdout: sampleVulkanInfo, stderr: '', durationMs: 12 };
      }
      if (command.endsWith('rife-ncnn-vulkan.exe') && args[0] === '-l') {
        return { exitCode: 0, stdout: '', stderr: sampleNcnnOutput, durationMs: 9 };
      }
      return { exitCode: 1, stdout: '', stderr: 'unexpected', durationMs: 1 };
    };

    const probe = await probeVulkanGpu({
      toolsDir: toolsRoot,
      env: {},
      platform: 'win32',
      execRunner,
    });
    expect(probe.available).toBe(true);
    expect(probe.primaryGpu?.name).toBe('AMD Radeon RX 9070 XT');
    expect(probe.primaryGpu?.subgroupSize).toBe(64);
    expect(probe.primaryGpu?.fp16Supported).toBe(true);
    expect(probe.primaryGpu?.vendorId).toBe('0x1002');
  });

  it('returns unavailable cleanly when neither vulkaninfo nor ncnn succeeds', async () => {
    const emptyDir = await makeTempDir('fg-probe-empty-');
    const execRunner: ExecRunner = async () => {
      throw new Error('ENOENT');
    };
    const probe = await probeVulkanGpu({
      toolsDir: emptyDir,
      env: {},
      platform: 'win32',
      execRunner,
    });
    expect(probe.available).toBe(false);
    expect(probe.devices).toEqual([]);
  });
});

describe('setupTools portable GitHub installer', () => {
  it('downloads and extracts nihui, tntwise, and realesrgan via mocked fetch/extractZip and skips on second run', async () => {
    const toolsRoot = await makeTempDir('fg-setup-');
    const fetchedUrls: string[] = [];

    const mockFetch = (async (input: string | URL) => {
      const url = String(input);
      fetchedUrls.push(url);
      if (url.includes('nihui/rife-ncnn-vulkan/releases/latest')) {
        return new Response(
          JSON.stringify({
            tag_name: '20221029',
            assets: [
              {
                name: 'rife-ncnn-vulkan-20221029-windows.zip',
                browser_download_url: 'https://example.invalid/nihui-windows.zip',
              },
            ],
          }),
          { status: 200 },
        );
      }
      if (url.includes('TNTwise/rife-ncnn-vulkan/releases/latest')) {
        return new Response(
          JSON.stringify({
            tag_name: '20250112',
            assets: [
              {
                name: 'windows.zip',
                browser_download_url: 'https://example.invalid/tntwise-windows.zip',
              },
            ],
          }),
          { status: 200 },
        );
      }
      if (url.includes('xinntao/Real-ESRGAN/releases/tags/v0.2.5.0')) {
        return new Response(
          JSON.stringify({
            tag_name: 'v0.2.5.0',
            assets: [
              {
                name: 'realesrgan-ncnn-vulkan-20220424-windows.zip',
                browser_download_url: 'https://example.invalid/realesrgan-windows.zip',
              },
            ],
          }),
          { status: 200 },
        );
      }
      return new Response(new Uint8Array([80, 75, 5, 6]), { status: 200 });
    }) as typeof fetch;

    const extractZip = async (_zipPath: string, destDir: string) => {
      const base = path.basename(destDir);
      if (base === 'nihui-rife') {
        const dir = path.join(destDir, 'rife-ncnn-vulkan-20221029-windows');
        await mkdir(dir, { recursive: true });
        await writeFile(path.join(dir, 'rife-ncnn-vulkan.exe'), 'nihui');
        await createRifeModelDir(dir, 'rife-v4.6');
      } else if (base === 'tntwise-rife') {
        const dir = path.join(destDir, 'rife-ncnn-vulkan-refs', 'heads', 'master-windows');
        await mkdir(dir, { recursive: true });
        await writeFile(path.join(dir, 'rife-ncnn-vulkan.exe'), 'tntwise');
        await createRifeModelDir(dir, 'rife-v4.26');
      } else if (base === 'realesrgan') {
        const modelsDir = path.join(destDir, 'models');
        await mkdir(modelsDir, { recursive: true });
        await writeFile(path.join(destDir, 'realesrgan-ncnn-vulkan.exe'), 'esrgan');
        await writeFile(path.join(modelsDir, 'realesr-animevideov3-x2.param'), 'p');
        await writeFile(path.join(modelsDir, 'realesr-animevideov3-x2.bin'), 'b');
      }
    };

    const execRunner: ExecRunner = async (command) => {
      if (command === 'vulkaninfo') {
        return {
          exitCode: 0,
          stdout: 'Vulkan Instance Version: 1.4.341\nGPU0:\n\tdeviceName = AMD Radeon RX 9070 XT\n',
          stderr: '',
          durationMs: 5,
        };
      }
      return { exitCode: 0, stdout: '', stderr: '', durationMs: 2 };
    };

    const first = await setupTools({
      engine: 'all',
      withUpscaler: true,
      toolsDir: toolsRoot,
      env: {},
      platform: 'win32',
      fetchFn: mockFetch,
      extractZip,
      execRunner,
    });

    expect(first.components.map((c) => c.component)).toEqual(['nihui', 'tntwise', 'realesrgan']);
    expect(first.components.every((c) => !c.skipped)).toBe(true);
    expect(first.gpu.primaryGpu?.name).toBe('AMD Radeon RX 9070 XT');
    expect(fetchedUrls).toHaveLength(6);

    // Second run without force skips all downloads
    fetchedUrls.length = 0;
    const second = await setupTools({
      engine: 'all',
      withUpscaler: true,
      toolsDir: toolsRoot,
      env: {},
      platform: 'win32',
      fetchFn: mockFetch,
      extractZip,
      execRunner,
    });
    expect(second.components.every((c) => c.skipped)).toBe(true);
    expect(fetchedUrls).toHaveLength(0);
  });

  it('falls back to /releases list when primary endpoint lacks a matching Windows zip asset', async () => {
    const toolsRoot = await makeTempDir('fg-setup-fallback-');
    const fetchedUrls: string[] = [];

    const mockFetch = (async (input: string | URL) => {
      const url = String(input);
      fetchedUrls.push(url);
      if (url.includes('xinntao/Real-ESRGAN/releases/tags/v0.2.5.0')) {
        // Simulate missing tag or asset-less release
        return new Response(JSON.stringify({ tag_name: 'v0.3.0', assets: [{ name: 'weights.pth', browser_download_url: 'https://example.invalid/w.pth' }] }), { status: 200 });
      }
      if (url.includes('xinntao/Real-ESRGAN/releases?per_page=20')) {
        return new Response(
          JSON.stringify([
            {
              tag_name: 'v0.3.0',
              assets: [{ name: 'realesr-general-x4v3.pth', browser_download_url: 'https://example.invalid/pth' }],
            },
            {
              tag_name: 'v0.2.5.0',
              assets: [
                {
                  name: 'realesrgan-ncnn-vulkan-20220424-windows.zip',
                  browser_download_url: 'https://example.invalid/realesrgan-v0250-windows.zip',
                },
              ],
            },
          ]),
          { status: 200 },
        );
      }
      if (url.includes('nihui/rife-ncnn-vulkan/releases/latest')) {
        return new Response(
          JSON.stringify({
            tag_name: '20221029',
            assets: [
              {
                name: 'rife-ncnn-vulkan-20221029-windows.zip',
                browser_download_url: 'https://example.invalid/nihui.zip',
              },
            ],
          }),
          { status: 200 },
        );
      }
      return new Response(new Uint8Array([80, 75, 5, 6]), { status: 200 });
    }) as typeof fetch;

    const extractZip = async (_zipPath: string, destDir: string) => {
      const base = path.basename(destDir);
      if (base === 'nihui-rife') {
        const dir = path.join(destDir, 'rife-ncnn-vulkan-20221029-windows');
        await mkdir(dir, { recursive: true });
        await writeFile(path.join(dir, 'rife-ncnn-vulkan.exe'), 'nihui');
        await createRifeModelDir(dir, 'rife-v4.6');
      } else if (base === 'realesrgan') {
        const modelsDir = path.join(destDir, 'models');
        await mkdir(modelsDir, { recursive: true });
        await writeFile(path.join(destDir, 'realesrgan-ncnn-vulkan.exe'), 'esrgan');
        await writeFile(path.join(modelsDir, 'realesr-animevideov3-x2.param'), 'p');
        await writeFile(path.join(modelsDir, 'realesr-animevideov3-x2.bin'), 'b');
      }
    };

    const res = await setupTools({
      engine: 'nihui',
      withUpscaler: true,
      toolsDir: toolsRoot,
      env: {},
      platform: 'win32',
      fetchFn: mockFetch,
      extractZip,
      execRunner: async () => ({ exitCode: 1, stdout: '', stderr: '', durationMs: 1 }),
    });

    const esrganComp = res.components.find((c) => c.component === 'realesrgan');
    expect(esrganComp?.releaseTag).toBe('v0.2.5.0');
    expect(esrganComp?.assetName).toBe('realesrgan-ncnn-vulkan-20220424-windows.zip');
    expect(fetchedUrls.some((u) => u.includes('Real-ESRGAN/releases?per_page=20'))).toBe(true);
  });
});
