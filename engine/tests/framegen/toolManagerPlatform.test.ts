import { mkdir, mkdtemp, rm, writeFile } from 'node:fs/promises';
import os from 'node:os';
import path from 'node:path';
import { afterEach, describe, expect, it } from 'vitest';
import {
  discoverRealEsrganInstallation,
  discoverRifeInstallations,
  getPlatformToolDownloads,
  normalizeToolPlatform,
  resolveRealEsrganTool,
  resolveRifeTool,
  resolveToolsDir,
  setupTools,
  type ExecRunner,
} from '../../src/framegen/index.js';

const tempDirs: string[] = [];

async function makeTempDir(prefix: string): Promise<string> {
  const dir = await mkdtemp(path.join(os.tmpdir(), prefix));
  tempDirs.push(dir);
  return dir;
}

async function createRifeModelDir(parentDir: string, modelName: string): Promise<string> {
  const dir = path.join(parentDir, modelName);
  await mkdir(dir, { recursive: true });
  await writeFile(path.join(dir, 'flownet.param'), 'param-stub');
  await writeFile(path.join(dir, 'flownet.bin'), 'bin-stub');
  return dir;
}

async function createUnixToolsLayout(
  toolsRoot: string,
  suffix: 'macos' | 'ubuntu',
): Promise<{
  nihuiBin: string;
  tntwiseBin: string;
  realesrganBin: string;
  realesrganModelsDir: string;
}> {
  const nihuiDir = path.join(toolsRoot, 'nihui-rife', `rife-ncnn-vulkan-20221029-${suffix}`);
  await mkdir(nihuiDir, { recursive: true });
  const nihuiBin = path.join(nihuiDir, 'rife-ncnn-vulkan');
  await writeFile(nihuiBin, '#!/bin/sh\n');
  // Stray Windows binary should be ignored on darwin/linux
  await writeFile(path.join(nihuiDir, 'rife-ncnn-vulkan.exe'), 'stray-win32');
  await createRifeModelDir(nihuiDir, 'rife-v4.6');

  const tntwiseDir = path.join(
    toolsRoot,
    'tntwise-rife',
    'rife-ncnn-vulkan-refs',
    'heads',
    `master-${suffix}`,
  );
  await mkdir(tntwiseDir, { recursive: true });
  const tntwiseBin = path.join(tntwiseDir, 'rife-ncnn-vulkan');
  await writeFile(tntwiseBin, '#!/bin/sh\n');
  await createRifeModelDir(tntwiseDir, 'rife-v4.6');
  await createRifeModelDir(tntwiseDir, 'rife-v4.26');

  const esrganDir = path.join(toolsRoot, 'realesrgan', `realesrgan-ncnn-vulkan-20220424-${suffix}`);
  const realesrganModelsDir = path.join(esrganDir, 'models');
  await mkdir(realesrganModelsDir, { recursive: true });
  const realesrganBin = path.join(esrganDir, 'realesrgan-ncnn-vulkan');
  await writeFile(realesrganBin, '#!/bin/sh\n');
  await writeFile(path.join(realesrganModelsDir, 'realesr-animevideov3-x2.param'), 'p');
  await writeFile(path.join(realesrganModelsDir, 'realesr-animevideov3-x2.bin'), 'b');
  await writeFile(path.join(realesrganModelsDir, 'realesrgan-x4plus.param'), 'p');
  await writeFile(path.join(realesrganModelsDir, 'realesrgan-x4plus.bin'), 'b');

  return { nihuiBin, tntwiseBin, realesrganBin, realesrganModelsDir };
}

afterEach(async () => {
  while (tempDirs.length > 0) {
    const dir = tempDirs.pop()!;
    await rm(dir, { recursive: true, force: true });
  }
});

describe('normalizeToolPlatform', () => {
  it('accepts win32, darwin, and linux platforms', () => {
    expect(normalizeToolPlatform('win32')).toBe('win32');
    expect(normalizeToolPlatform('darwin')).toBe('darwin');
    expect(normalizeToolPlatform('linux')).toBe('linux');
  });

  it('throws an actionable error for unsupported platforms', () => {
    expect(() => normalizeToolPlatform('freebsd')).toThrow(/Unsupported platform "freebsd"/i);
    expect(() => normalizeToolPlatform('sunos')).toThrow(/win32, darwin.*linux/i);
  });
});

describe('getPlatformToolDownloads', () => {
  it('returns exact Windows release URLs, .exe binary names, and PowerShell extractor', () => {
    const spec = getPlatformToolDownloads('win32');
    expect(spec.platform).toBe('win32');
    expect(spec.archiveExtractor).toBe('powershell');
    expect(spec.needsChmod).toBe(false);
    expect(spec.rifeBinaryName).toBe('rife-ncnn-vulkan.exe');
    expect(spec.realesrganBinaryName).toBe('realesrgan-ncnn-vulkan.exe');

    expect(spec.nihui.archiveName).toBe('rife-ncnn-vulkan-20221029-windows.zip');
    expect(spec.nihui.directUrl).toContain('rife-ncnn-vulkan-20221029-windows.zip');
    expect(spec.nihui.assetPattern.test('rife-ncnn-vulkan-20221029-windows.zip')).toBe(true);

    expect(spec.tntwise.archiveName).toBe('rife-ncnn-vulkan-20250112-windows.zip');
    expect(spec.tntwise.directUrl).toContain('rife-ncnn-vulkan-20250112-windows.zip');
    expect(spec.tntwise.assetPattern.test('windows.zip')).toBe(true);

    expect(spec.realesrgan.archiveName).toBe('realesrgan-ncnn-vulkan-20220424-windows.zip');
    expect(spec.realesrgan.directUrl).toContain('realesrgan-ncnn-vulkan-20220424-windows.zip');
    expect(spec.realesrgan.assetPattern.test('realesrgan-ncnn-vulkan-20220424-windows.zip')).toBe(
      true,
    );
  });

  it('returns macOS (MoltenVK) release URLs, extensionless binaries, unzip extractor, and nihui fallback for TNTwise', () => {
    const spec = getPlatformToolDownloads('darwin');
    expect(spec.platform).toBe('darwin');
    expect(spec.archiveExtractor).toBe('unzip');
    expect(spec.needsChmod).toBe(true);
    expect(spec.rifeBinaryName).toBe('rife-ncnn-vulkan');
    expect(spec.realesrganBinaryName).toBe('realesrgan-ncnn-vulkan');

    expect(spec.nihui.archiveName).toBe('rife-ncnn-vulkan-20221029-macos.zip');
    expect(spec.nihui.directUrl).toContain('rife-ncnn-vulkan-20221029-macos.zip');
    expect(spec.nihui.assetPattern.test('rife-ncnn-vulkan-20221029-macos.zip')).toBe(true);
    expect(spec.nihui.assetPattern.test('rife-ncnn-vulkan-20221029-windows.zip')).toBe(false);

    expect(spec.tntwise.archiveName).toBe('rife-ncnn-vulkan-20250112-macos.zip');
    expect(spec.tntwise.fallbackComponent).toBe('nihui');
    expect(spec.tntwise.assetPattern.test('rife-ncnn-vulkan-20250112-macos.zip')).toBe(true);

    expect(spec.realesrgan.archiveName).toBe('realesrgan-ncnn-vulkan-20220424-macos.zip');
    expect(spec.realesrgan.directUrl).toContain('realesrgan-ncnn-vulkan-20220424-macos.zip');
    expect(spec.realesrgan.assetPattern.test('realesrgan-ncnn-vulkan-20220424-macos.zip')).toBe(
      true,
    );
  });

  it('returns Linux (Ubuntu) release URLs, extensionless binaries, and unzip extractor', () => {
    const spec = getPlatformToolDownloads('linux');
    expect(spec.platform).toBe('linux');
    expect(spec.archiveExtractor).toBe('unzip');
    expect(spec.needsChmod).toBe(true);
    expect(spec.rifeBinaryName).toBe('rife-ncnn-vulkan');
    expect(spec.realesrganBinaryName).toBe('realesrgan-ncnn-vulkan');

    expect(spec.nihui.archiveName).toBe('rife-ncnn-vulkan-20221029-ubuntu.zip');
    expect(spec.nihui.directUrl).toContain('rife-ncnn-vulkan-20221029-ubuntu.zip');
    expect(spec.nihui.assetPattern.test('rife-ncnn-vulkan-20221029-ubuntu.zip')).toBe(true);

    expect(spec.tntwise.archiveName).toBe('rife-ncnn-vulkan-20250112-ubuntu.zip');
    expect(spec.tntwise.directUrl).toContain('rife-ncnn-vulkan-20250112-ubuntu.zip');
    expect(spec.tntwise.assetPattern.test('ubuntu.zip')).toBe(true);

    expect(spec.realesrgan.archiveName).toBe('realesrgan-ncnn-vulkan-20220424-ubuntu.zip');
    expect(spec.realesrgan.directUrl).toContain('realesrgan-ncnn-vulkan-20220424-ubuntu.zip');
    expect(spec.realesrgan.assetPattern.test('realesrgan-ncnn-vulkan-20220424-ubuntu.zip')).toBe(
      true,
    );
  });

  it('throws on unsupported platform in getPlatformToolDownloads', () => {
    expect(() => getPlatformToolDownloads('openbsd')).toThrow(/Unsupported platform "openbsd"/i);
  });
});

describe('cross-platform resolveToolsDir', () => {
  it('resolves Windows default tools dir via LOCALAPPDATA', () => {
    expect(
      resolveToolsDir({
        platform: 'win32',
        env: { LOCALAPPDATA: 'C:\\Users\\dev\\AppData\\Local' },
      }),
    ).toBe(path.join('C:\\Users\\dev\\AppData\\Local', 'frame-gen-studio', 'tools'));
  });

  it('resolves macOS default tools dir under ~/Library/Application Support/frame-gen-studio/tools', () => {
    expect(
      resolveToolsDir({
        platform: 'darwin',
        env: { HOME: '/Users/alice' },
      }),
    ).toBe(path.join('/Users/alice', 'Library', 'Application Support', 'frame-gen-studio', 'tools'));
  });

  it('resolves Linux default tools dir using XDG_DATA_HOME when set and ~/.local/share fallback when unset', () => {
    expect(
      resolveToolsDir({
        platform: 'linux',
        env: { HOME: '/home/bob', XDG_DATA_HOME: '/srv/xdg-data' },
      }),
    ).toBe(path.join('/srv/xdg-data', 'frame-gen-studio', 'tools'));

    expect(
      resolveToolsDir({
        platform: 'linux',
        env: { HOME: '/home/bob' },
      }),
    ).toBe(path.join('/home/bob', '.local', 'share', 'frame-gen-studio', 'tools'));
  });

  it('honors FRAMEGEN_TOOLS_DIR override on darwin and linux', () => {
    for (const platform of ['darwin', 'linux'] as const) {
      expect(
        resolveToolsDir({
          platform,
          env: {
            HOME: '/home/bob',
            XDG_DATA_HOME: '/srv/xdg-data',
            FRAMEGEN_TOOLS_DIR: '/opt/custom-framegen-tools',
          },
        }),
      ).toBe(path.resolve('/opt/custom-framegen-tools'));
    }
  });
});

describe('simulated darwin and linux binary discovery', () => {
  it('discovers and routes extensionless RIFE binaries on darwin (macOS)', async () => {
    const toolsRoot = await makeTempDir('fg-darwin-rife-');
    const layout = await createUnixToolsLayout(toolsRoot, 'macos');

    const installs = discoverRifeInstallations({ toolsDir: toolsRoot, env: {}, platform: 'darwin' });
    expect(installs).toHaveLength(2);
    expect(installs.every((i) => !i.binaryPath.endsWith('.exe'))).toBe(true);

    const v46 = resolveRifeTool('rife-v4.6', { toolsDir: toolsRoot, env: {}, platform: 'darwin' });
    expect(v46.engine).toBe('nihui');
    expect(v46.binaryPath).toBe(layout.nihuiBin);

    const v426 = resolveRifeTool('rife-v4.26', { toolsDir: toolsRoot, env: {}, platform: 'darwin' });
    expect(v426.engine).toBe('tntwise');
    expect(v426.binaryPath).toBe(layout.tntwiseBin);
  });

  it('discovers and routes extensionless RIFE binaries on linux', async () => {
    const toolsRoot = await makeTempDir('fg-linux-rife-');
    const layout = await createUnixToolsLayout(toolsRoot, 'ubuntu');

    const installs = discoverRifeInstallations({ toolsDir: toolsRoot, env: {}, platform: 'linux' });
    expect(installs).toHaveLength(2);

    const v46 = resolveRifeTool('rife-v4.6', { toolsDir: toolsRoot, env: {}, platform: 'linux' });
    expect(v46.engine).toBe('nihui');
    expect(v46.binaryPath).toBe(layout.nihuiBin);

    const v426 = resolveRifeTool('rife-v4.26', { toolsDir: toolsRoot, env: {}, platform: 'linux' });
    expect(v426.engine).toBe('tntwise');
    expect(v426.binaryPath).toBe(layout.tntwiseBin);
  });

  it('discovers and resolves extensionless Real-ESRGAN binaries on darwin and linux', async () => {
    for (const [platform, suffix] of [
      ['darwin', 'macos'],
      ['linux', 'ubuntu'],
    ] as const) {
      const toolsRoot = await makeTempDir(`fg-${platform}-esrgan-`);
      const layout = await createUnixToolsLayout(toolsRoot, suffix);

      const install = discoverRealEsrganInstallation({
        toolsDir: toolsRoot,
        env: {},
        platform,
      });
      expect(install?.binaryPath).toBe(layout.realesrganBin);
      expect(install?.modelsDir).toBe(layout.realesrganModelsDir);

      const resolved2x = resolveRealEsrganTool(2, undefined, {
        toolsDir: toolsRoot,
        env: {},
        platform,
      });
      expect(resolved2x.binaryPath).toBe(layout.realesrganBin);
      expect(resolved2x.modelName).toBe('realesr-animevideov3');

      const resolved4x = resolveRealEsrganTool(4, 'realesrgan-x4plus', {
        toolsDir: toolsRoot,
        env: {},
        platform,
      });
      expect(resolved4x.binaryPath).toBe(layout.realesrganBin);
      expect(resolved4x.modelName).toBe('realesrgan-x4plus');
    }
  });
});

describe('cross-platform setupTools archive extraction & fallbacks', () => {
  it('uses unzip -o on linux, fetches ubuntu.zip assets, and locates extensionless binaries', async () => {
    const toolsRoot = await makeTempDir('fg-linux-setup-');
    const execCalls: Array<{ command: string; args: readonly string[] }> = [];

    const mockFetch = (async (input: string | URL) => {
      const url = String(input);
      if (url.includes('nihui/rife-ncnn-vulkan/releases/latest')) {
        return new Response(
          JSON.stringify({
            tag_name: '20221029',
            assets: [
              {
                name: 'rife-ncnn-vulkan-20221029-windows.zip',
                browser_download_url: 'https://example.invalid/nihui-win.zip',
              },
              {
                name: 'rife-ncnn-vulkan-20221029-ubuntu.zip',
                browser_download_url: 'https://example.invalid/nihui-ubuntu.zip',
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
                name: 'realesrgan-ncnn-vulkan-20220424-ubuntu.zip',
                browser_download_url: 'https://example.invalid/realesrgan-ubuntu.zip',
              },
            ],
          }),
          { status: 200 },
        );
      }
      return new Response(new Uint8Array([80, 75, 5, 6]), { status: 200 });
    }) as typeof fetch;

    const execRunner: ExecRunner = async (command, args) => {
      execCalls.push({ command, args });
      if (command === 'unzip') {
        const destIdx = args.indexOf('-d');
        const destDir = destIdx >= 0 ? args[destIdx + 1] : '';
        const base = path.basename(destDir);
        if (base === 'nihui-rife') {
          const dir = path.join(destDir, 'rife-ncnn-vulkan-20221029-ubuntu');
          await mkdir(dir, { recursive: true });
          await writeFile(path.join(dir, 'rife-ncnn-vulkan'), '#!/bin/sh\n');
          await createRifeModelDir(dir, 'rife-v4.6');
        } else if (base === 'realesrgan') {
          const modelsDir = path.join(destDir, 'models');
          await mkdir(modelsDir, { recursive: true });
          await writeFile(path.join(destDir, 'realesrgan-ncnn-vulkan'), '#!/bin/sh\n');
          await writeFile(path.join(modelsDir, 'realesr-animevideov3-x2.param'), 'p');
          await writeFile(path.join(modelsDir, 'realesr-animevideov3-x2.bin'), 'b');
        }
        return { exitCode: 0, stdout: 'Archive extracted', stderr: '', durationMs: 3 };
      }
      return { exitCode: 1, stdout: '', stderr: 'no vulkaninfo', durationMs: 1 };
    };

    const result = await setupTools({
      engine: 'nihui',
      withUpscaler: true,
      toolsDir: toolsRoot,
      env: {},
      platform: 'linux',
      fetchFn: mockFetch,
      execRunner,
    });

    const unzipCalls = execCalls.filter((c) => c.command === 'unzip');
    expect(unzipCalls).toHaveLength(2);
    expect(unzipCalls.every((c) => c.args[0] === '-o' && c.args[2] === '-d')).toBe(true);
    expect(result.components.map((c) => c.assetName)).toEqual([
      'rife-ncnn-vulkan-20221029-ubuntu.zip',
      'realesrgan-ncnn-vulkan-20220424-ubuntu.zip',
    ]);
    expect(result.components.every((c) => !c.binaryPath.endsWith('.exe'))).toBe(true);
  });

  it('falls back to nihui macOS release when TNTwise lacks a macOS zip on darwin', async () => {
    const toolsRoot = await makeTempDir('fg-darwin-fallback-');

    const mockFetch = (async (input: string | URL) => {
      const url = String(input);
      if (url.includes('TNTwise/rife-ncnn-vulkan/releases/latest')) {
        return new Response(
          JSON.stringify({
            tag_name: '20250112',
            assets: [
              {
                name: 'rife-ncnn-vulkan-20250112-windows.zip',
                browser_download_url: 'https://example.invalid/tnt-win.zip',
              },
            ],
          }),
          { status: 200 },
        );
      }
      if (url.includes('TNTwise/rife-ncnn-vulkan/releases?per_page=20')) {
        return new Response(
          JSON.stringify([
            {
              tag_name: '20250112',
              assets: [
                {
                  name: 'rife-ncnn-vulkan-20250112-ubuntu.zip',
                  browser_download_url: 'https://example.invalid/tnt-ubuntu.zip',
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
                name: 'rife-ncnn-vulkan-20221029-macos.zip',
                browser_download_url: 'https://example.invalid/nihui-macos.zip',
              },
            ],
          }),
          { status: 200 },
        );
      }
      return new Response(new Uint8Array([80, 75, 5, 6]), { status: 200 });
    }) as typeof fetch;

    const extractZip = async (_zipPath: string, destDir: string) => {
      const dir = path.join(destDir, 'rife-ncnn-vulkan-20221029-macos');
      await mkdir(dir, { recursive: true });
      await writeFile(path.join(dir, 'rife-ncnn-vulkan'), '#!/bin/sh\n');
      await createRifeModelDir(dir, 'rife-v4.6');
    };

    const result = await setupTools({
      engine: 'tntwise',
      toolsDir: toolsRoot,
      env: {},
      platform: 'darwin',
      fetchFn: mockFetch,
      extractZip,
      execRunner: async () => ({ exitCode: 1, stdout: '', stderr: '', durationMs: 1 }),
    });

    expect(result.components).toHaveLength(1);
    expect(result.components[0].component).toBe('tntwise');
    expect(result.components[0].assetName).toBe('rife-ncnn-vulkan-20221029-macos.zip');
    expect(result.components[0].binaryPath.endsWith('rife-ncnn-vulkan')).toBe(true);
  });
});
