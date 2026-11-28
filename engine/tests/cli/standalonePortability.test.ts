import * as fs from 'node:fs';
import { mkdir, mkdtemp, rm, writeFile } from 'node:fs/promises';
import os from 'node:os';
import path from 'node:path';
import { afterEach, describe, expect, it } from 'vitest';
import { runStudioDoctor } from '../../src/cli/doctor.js';
import { parseCliArgs } from '../../src/cli/index.js';
import {
  readStudioUserConfig,
  resolveStudioConfigPath,
  writeStudioUserConfig,
} from '../../src/core/userConfig.js';
import type { ExecRunner } from '../../src/framegen/toolManager.js';
import {
  COMFYUI_ARCHIVE_URL,
  resolveVideoGenRuntimePaths,
  setupVideoGenRuntime,
} from '../../src/videogen/runtimeManager.js';
import {
  buildGitHubArchiveZipUrl,
  DEFAULT_VOICE_CLONER_REPO_URL,
  resolveVoiceClonerBin,
  setupVoiceCloner,
} from '../../src/voiceover/voiceClonerCli.js';

const tempDirs: string[] = [];

async function makeTempDir(prefix = 'fg-portable-'): Promise<string> {
  const dir = await mkdtemp(path.join(os.tmpdir(), prefix));
  tempDirs.push(dir);
  return dir;
}

afterEach(async () => {
  while (tempDirs.length > 0) {
    const dir = tempDirs.pop()!;
    await rm(dir, { recursive: true, force: true });
  }
});

describe('userConfig — dynamic cross-platform config persistence', () => {
  it('resolves OS-standard config paths on win32, darwin, and linux with env override', () => {
    expect(
      resolveStudioConfigPath({
        platform: 'win32',
        env: { LOCALAPPDATA: 'C:\\Users\\alice\\AppData\\Local' },
      }),
    ).toBe('C:\\Users\\alice\\AppData\\Local\\frame-gen-studio\\config.json');

    expect(
      resolveStudioConfigPath({
        platform: 'darwin',
        env: { HOME: '/Users/alice' },
      }),
    ).toBe('/Users/alice/Library/Application Support/frame-gen-studio/config.json');

    expect(
      resolveStudioConfigPath({
        platform: 'linux',
        env: { XDG_CONFIG_HOME: '/home/alice/.xdg' },
      }),
    ).toBe('/home/alice/.xdg/frame-gen-studio/config.json');

    expect(
      resolveStudioConfigPath({
        platform: 'linux',
        env: { FRAMEGEN_CONFIG_PATH: '/custom/fg.json' },
      }),
    ).toBe('/custom/fg.json');
  });

  it('persists and reads shared runtimeDir and voiceClonerDir across workspaces', async () => {
    const tmp = await makeTempDir();
    const cfgPath = path.join(tmp, 'config.json');
    const sharedRt = path.join(tmp, 'shared-runtime');
    const workspaceA = path.join(tmp, 'workspace-a');
    await mkdir(workspaceA, { recursive: true });

    await writeStudioUserConfig(
      {
        runtimeDir: sharedRt,
        voiceClonerDir: path.join(sharedRt, 'voice_cloner'),
      },
      { configPath: cfgPath },
    );

    const loaded = readStudioUserConfig({ configPath: cfgPath });
    expect(loaded.runtimeDir).toBe(sharedRt);
    expect(loaded.voiceClonerDir).toBe(path.join(sharedRt, 'voice_cloner'));

    // A fresh workspace without its own .runtime inherits sharedRt automatically!
    const rtPaths = resolveVideoGenRuntimePaths(workspaceA, undefined, {
      configPath: cfgPath,
      env: { FRAMEGEN_CONFIG_PATH: cfgPath },
    });
    expect(rtPaths.runtimeDir).toBe(path.resolve(sharedRt));
  });
});

describe('voiceClonerCli — GitHub setup & dynamic resolution inside Frame-Gen runtime', () => {
  it('defaults to https://github.com/alif1383/voice_cloner.git and builds GitHub zipball archive URLs for zero-git fallback', () => {
    expect(DEFAULT_VOICE_CLONER_REPO_URL).toBe('https://github.com/alif1383/voice_cloner.git');
    expect(buildGitHubArchiveZipUrl(DEFAULT_VOICE_CLONER_REPO_URL)).toBe(
      'https://github.com/alif1383/voice_cloner/archive/refs/heads/main.zip',
    );
    expect(buildGitHubArchiveZipUrl('https://github.com/example/voice_cloner/', 'dev')).toBe(
      'https://github.com/example/voice_cloner/archive/refs/heads/dev.zip',
    );
  });

  it('installs voice_cloner via local copy into <runtimeDir>/voice_cloner and persists config', async () => {
    const tmp = await makeTempDir();
    const repoRoot = path.join(tmp, 'studio');
    const srcVc = path.join(tmp, 'src_voice_cloner');
    const cfgPath = path.join(tmp, 'cfg', 'config.json');

    await mkdir(repoRoot, { recursive: true });
    await mkdir(srcVc, { recursive: true });
    await writeFile(path.join(srcVc, 'pyproject.toml'), '[project]\nname = "voice-cloner"\n');

    const res = await setupVoiceCloner({
      repoRoot,
      fromLocal: srcVc,
      skipVenv: true,
      configPath: cfgPath,
      env: { FRAMEGEN_CONFIG_PATH: cfgPath },
    });

    expect(res.sourceMethod).toBe('local-copy');
    expect(res.installDir).toBe(path.join(repoRoot, '.runtime', 'voice_cloner'));
    expect(fs.existsSync(path.join(res.installDir, 'pyproject.toml'))).toBe(true);

    // Create stub binary and verify dynamic resolution finds it via workspace-runtime & config
    await mkdir(path.dirname(res.binaryPath), { recursive: true });
    await writeFile(res.binaryPath, 'stub');

    const resolved = resolveVoiceClonerBin({
      repoRoot,
      env: {},
      useUserConfig: false,
    });
    expect(resolved.exists).toBe(true);
    expect(resolved.source).toBe('workspace-runtime');
    expect(resolved.binaryPath).toBe(res.binaryPath);
  });
});

describe('runtimeManager — zero-git ComfyUI archive fallback', () => {
  it('falls back to ComfyUI GitHub zip download when git binary is unavailable', async () => {
    const tmp = await makeTempDir();
    const rtDir = path.join(tmp, 'rt');
    const calls: string[] = [];
    let downloadedUrl = '';

    const mockExec: ExecRunner = async (cmd, args) => {
      calls.push(`${cmd} ${args.join(' ')}`);
      if (cmd === 'git') {
        const err = new Error('spawn git ENOENT');
        throw err;
      }
      if (cmd === 'powershell' || cmd === 'unzip') {
        // Simulate extraction creating ComfyUI-master/main.py inside staging dir
        const argStr = args.join(' ');
        const destMatch =
          argStr.match(/DestinationPath '([^']+)'/) ?? argStr.match(/-d\s+(\S+)/);
        const dest = destMatch ? destMatch[1] : args[args.length - 1];
        const extractedRoot = path.join(dest, 'ComfyUI-master');
        await mkdir(extractedRoot, { recursive: true });
        await writeFile(path.join(extractedRoot, 'main.py'), '# ComfyUI stub\n');
        return { exitCode: 0, stdout: 'extracted', stderr: '', durationMs: 1 };
      }
      return { exitCode: 0, stdout: '', stderr: '', durationMs: 1 };
    };

    const res = await setupVideoGenRuntime({
      repoRoot: tmp,
      runtimeDir: rtDir,
      skipTorchInstall: true,
      skipModelDownload: true,
      execRunner: mockExec,
      downloadRunner: async ({ url, destPath }) => {
        downloadedUrl = url;
        await mkdir(path.dirname(destPath), { recursive: true });
        await writeFile(destPath, 'PKstub');
      },
    });

    expect(downloadedUrl).toBe(COMFYUI_ARCHIVE_URL);
    expect(res.comfyCloned).toBe(true);
    expect(fs.existsSync(path.join(rtDir, 'ComfyUI', 'main.py'))).toBe(true);
    expect(res.warnings.some((w) => w.includes('zip archive fallback'))).toBe(true);
  });
});

describe('CLI doctor & config commands', () => {
  it('parses doctor, config get/set, and voice-clone setup arguments cleanly', () => {
    expect(parseCliArgs(['doctor', '--json', '--gpu', 'auto'])).toMatchObject({
      command: 'doctor',
      json: true,
      gpuVendor: 'auto',
    });

    expect(parseCliArgs(['config', 'get', '--json'])).toEqual({
      command: 'config-get',
      json: true,
    });

    expect(
      parseCliArgs([
        'config',
        'set',
        '--runtime-dir',
        '/data/fg-runtime',
        '--voice-cloner-repo',
        'https://github.com/example/voice_cloner.git',
      ]),
    ).toMatchObject({
      command: 'config-set',
      runtimeDir: '/data/fg-runtime',
      voiceClonerRepoUrl: 'https://github.com/example/voice_cloner.git',
    });

    expect(
      parseCliArgs([
        'voice-clone',
        'setup',
        '--repo',
        'https://github.com/example/voice_cloner.git',
        '--skip-venv',
        '--json',
      ]),
    ).toMatchObject({
      command: 'voice-clone-setup',
      repoUrl: 'https://github.com/example/voice_cloner.git',
      skipVenv: true,
      json: true,
    });
  });

  it('runs studio doctor offline via mocked execRunner without throwing', async () => {
    const tmp = await makeTempDir();
    const cfgPath = path.join(tmp, 'config.json');
    const mockExec: ExecRunner = async () => ({
      exitCode: 1,
      stdout: '',
      stderr: 'not found',
      durationMs: 1,
    });

    const report = await runStudioDoctor({
      repoRoot: tmp,
      configPath: cfgPath,
      env: { FRAMEGEN_CONFIG_PATH: cfgPath, FRAMEGEN_TOOLS_DIR: path.join(tmp, 'tools') },
      execRunner: mockExec,
    });

    expect(report.paths.repoRoot).toBe(path.resolve(tmp));
    expect(report.paths.configPath).toBe(path.resolve(cfgPath));
    expect(report.nextSteps.length).toBeGreaterThan(0);
    expect(typeof report.tiers.liteReady).toBe('boolean');
  });
});
