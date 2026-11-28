import { existsSync } from 'node:fs';
import { mkdir, mkdtemp, readFile, rm, writeFile } from 'node:fs/promises';
import os from 'node:os';
import path from 'node:path';
import { afterEach, describe, expect, it } from 'vitest';
import {
  buildRuntimeEnv,
  COMFYUI_REPO_URL,
  createCurlDownloadRunner,
  getWan22ModelsForMode,
  getWan22SpecsForMode,
  inspectInstalledWan22Models,
  isWindowsSystemDrivePath,
  parseRocmProbeOutput,
  probeRocmRuntime,
  resolveVideoGenRuntimePaths,
  ROCM_TORCH_INDEX_URL,
  ROCM_TORCH_PACKAGES,
  setupVideoGenRuntime,
  WAN22_MODEL_CATALOG,
  WAN22_MODEL_FILENAMES,
  type DownloadRunner,
  type ExecRunner,
  type Wan22ModelGroup,
} from '../../src/videogen/index.js';

const tempDirs: string[] = [];

async function makeTempDir(prefix: string): Promise<string> {
  const dir = await mkdtemp(path.join(os.tmpdir(), prefix));
  tempDirs.push(dir);
  return dir;
}

async function writeModelStubs(
  runtimeDir: string,
  groups: readonly Wan22ModelGroup[],
  content = 'stub-safetensors-data',
): Promise<void> {
  const modelsDir = path.join(runtimeDir, 'ComfyUI', 'models');
  for (const spec of WAN22_MODEL_CATALOG) {
    if (!groups.includes(spec.group)) continue;
    const fullPath = path.join(modelsDir, ...spec.relativePath.split('/'));
    await mkdir(path.dirname(fullPath), { recursive: true });
    await writeFile(fullPath, content);
  }
}

afterEach(async () => {
  while (tempDirs.length > 0) {
    const dir = tempDirs.pop()!;
    await rm(dir, { recursive: true, force: true });
  }
});

describe('WAN22_MODEL_CATALOG', () => {
  it('contains all 12 verified HuggingFace safetensors files across shared, t2v, i2v, and s2v', () => {
    expect(WAN22_MODEL_CATALOG).toHaveLength(12);

    const shared = WAN22_MODEL_CATALOG.filter((s) => s.group === 'shared');
    const t2v = WAN22_MODEL_CATALOG.filter((s) => s.group === 't2v');
    const i2v = WAN22_MODEL_CATALOG.filter((s) => s.group === 'i2v');
    const s2v = WAN22_MODEL_CATALOG.filter((s) => s.group === 's2v');

    expect(shared.map((s) => s.filename)).toEqual([
      'umt5_xxl_fp8_e4m3fn_scaled.safetensors',
      'wan_2.1_vae.safetensors',
    ]);
    expect(t2v.map((s) => s.filename)).toEqual([
      'wan2.2_t2v_high_noise_14B_fp8_scaled.safetensors',
      'wan2.2_t2v_low_noise_14B_fp8_scaled.safetensors',
      'wan2.2_t2v_lightx2v_4steps_lora_v1.1_high_noise.safetensors',
      'wan2.2_t2v_lightx2v_4steps_lora_v1.1_low_noise.safetensors',
    ]);
    expect(i2v.map((s) => s.filename)).toEqual([
      'wan2.2_i2v_high_noise_14B_fp8_scaled.safetensors',
      'wan2.2_i2v_low_noise_14B_fp8_scaled.safetensors',
      'wan2.2_i2v_lightx2v_4steps_lora_v1_high_noise.safetensors',
      'wan2.2_i2v_lightx2v_4steps_lora_v1_low_noise.safetensors',
    ]);
    expect(s2v.map((s) => s.filename)).toEqual([
      WAN22_MODEL_FILENAMES.s2vModel,
      WAN22_MODEL_FILENAMES.s2vAudioEncoder,
    ]);

    const s2vModelSpec = s2v.find((s) => s.id === 's2v_model');
    const s2vAudioSpec = s2v.find((s) => s.id === 's2v_audio_encoder');
    expect(s2vModelSpec).toMatchObject({
      category: 'diffusion_models',
      relativePath: 'diffusion_models/wan2.2_s2v_14B_fp8_scaled.safetensors',
      url: 'https://huggingface.co/Comfy-Org/Wan_2.2_ComfyUI_Repackaged/resolve/main/split_files/diffusion_models/wan2.2_s2v_14B_fp8_scaled.safetensors',
      approximateBytes: 16_394_832_474,
    });
    expect(s2vAudioSpec).toMatchObject({
      category: 'audio_encoders',
      relativePath: 'audio_encoders/wav2vec2_large_english_fp16.safetensors',
      url: 'https://huggingface.co/Comfy-Org/Wan_2.2_ComfyUI_Repackaged/resolve/main/split_files/audio_encoders/wav2vec2_large_english_fp16.safetensors',
      approximateBytes: 630_997_322,
    });

    for (const spec of WAN22_MODEL_CATALOG) {
      expect(spec.url).toMatch(/^https:\/\/huggingface\.co\/Comfy-Org\/Wan_2\.[12]_ComfyUI_[Rr]epackaged\/resolve\/main\/split_files\//);
      expect(spec.relativePath).toBe(`${spec.category}/${spec.filename}`);
      expect(spec.approximateBytes).toBeGreaterThan(0);
    }

    expect(getWan22SpecsForMode('t2v')).toHaveLength(6);
    expect(getWan22SpecsForMode('i2v')).toHaveLength(6);
    expect(getWan22ModelsForMode('s2v').map((s) => s.id)).toEqual([
      'text_encoder',
      'vae',
      't2v_lora_high_noise',
      's2v_model',
      's2v_audio_encoder',
    ]);
    expect(getWan22SpecsForMode('all')).toHaveLength(12);
  });
});

describe('resolveVideoGenRuntimePaths & buildRuntimeEnv', () => {
  it('resolves default <repoRoot>/.runtime and honors explicit > VIDEOGEN_RUNTIME_DIR precedence', () => {
    const repoRoot = path.resolve('D:\\frame_gen_project');

    const defaultPaths = resolveVideoGenRuntimePaths(repoRoot, undefined, {
      env: {},
      platform: 'win32',
    });
    expect(defaultPaths.runtimeDir).toBe(path.resolve(repoRoot, '.runtime'));
    expect(defaultPaths.comfyDir).toBe(path.join(defaultPaths.runtimeDir, 'ComfyUI'));
    expect(defaultPaths.venvPython).toBe(
      path.join(defaultPaths.runtimeDir, 'venv', 'Scripts', 'python.exe'),
    );
    expect(defaultPaths.cacheDir).toBe(path.join(defaultPaths.runtimeDir, 'cache'));
    expect(defaultPaths.modelsDir).toBe(path.join(defaultPaths.comfyDir, 'models'));

    const envPaths = resolveVideoGenRuntimePaths(repoRoot, undefined, {
      env: { VIDEOGEN_RUNTIME_DIR: 'D:\\frame_gen_runtime' },
      platform: 'win32',
    });
    expect(envPaths.runtimeDir).toBe(path.resolve('D:\\frame_gen_runtime'));

    const explicitPaths = resolveVideoGenRuntimePaths(repoRoot, 'D:\\custom_runtime', {
      env: { VIDEOGEN_RUNTIME_DIR: 'D:\\frame_gen_runtime' },
      platform: 'win32',
    });
    expect(explicitPaths.runtimeDir).toBe(path.resolve('D:\\custom_runtime'));

    const linuxPaths = resolveVideoGenRuntimePaths('/srv/framegen', undefined, {
      env: {},
      platform: 'linux',
    });
    expect(linuxPaths.venvPython).toBe(
      path.join(linuxPaths.runtimeDir, 'venv', 'bin', 'python'),
    );
  });

  it('pins all Python/uv/pip/HF/TEMP caches strictly inside <runtimeDir>/cache and sets GPU_RESOURCE_CACHE_SIZE=0', () => {
    const runtimeDir = path.resolve('D:\\frame_gen_project\\.runtime');
    const cacheRoot = path.join(runtimeDir, 'cache');

    const env = buildRuntimeEnv(runtimeDir, {
      PATH: 'D:\\tools\\bin',
      TEMP: 'C:\\Users\\user\\AppData\\Local\\Temp',
      TMP: 'C:\\Users\\user\\AppData\\Local\\Temp',
      HF_HOME: 'C:\\Users\\user\\.cache\\huggingface',
      TORCH_HOME: 'C:\\Users\\user\\.cache\\torch',
      XDG_CACHE_HOME: 'C:\\Users\\user\\.cache',
      PIP_CACHE_DIR: 'C:\\Users\\user\\AppData\\Local\\pip',
      UV_CACHE_DIR: 'C:\\Users\\user\\AppData\\Local\\uv',
      UV_PYTHON_INSTALL_DIR: 'C:\\Users\\user\\AppData\\Roaming\\uv\\python',
    });

    const pinnedKeys = [
      'UV_CACHE_DIR',
      'UV_PYTHON_INSTALL_DIR',
      'PIP_CACHE_DIR',
      'HF_HOME',
      'TORCH_HOME',
      'XDG_CACHE_HOME',
      'TEMP',
      'TMP',
    ] as const;

    for (const key of pinnedKeys) {
      const value = env[key];
      expect(value).toBeDefined();
      const rel = path.relative(cacheRoot, value!);
      expect(rel.startsWith('..')).toBe(false);
      expect(path.isAbsolute(rel)).toBe(false);
      expect(value!.toLowerCase().startsWith('c:')).toBe(false);
    }

    expect(env.GPU_RESOURCE_CACHE_SIZE).toBe('0');
    expect(env.PATH).toBe('D:\\tools\\bin');
  });

  it('detects Windows C: system drive paths cleanly', () => {
    expect(isWindowsSystemDrivePath('C:\\Users\\test\\.runtime', 'win32')).toBe(true);
    expect(isWindowsSystemDrivePath('c:/temp/runtime', 'win32')).toBe(true);
    expect(isWindowsSystemDrivePath('D:\\frame_gen_project\\.runtime', 'win32')).toBe(false);
    expect(isWindowsSystemDrivePath('/tmp/runtime', 'linux')).toBe(false);
  });
});

describe('inspectInstalledWan22Models', () => {
  it('reports installed/missing files and readyModes accurately across partial and complete installs', async () => {
    const runtimeDir = await makeTempDir('videogen-models-');

    // Empty runtime
    const empty = inspectInstalledWan22Models(runtimeDir);
    expect(empty.shared.complete).toBe(false);
    expect(empty.t2v.complete).toBe(false);
    expect(empty.i2v.complete).toBe(false);
    expect(empty.s2v.complete).toBe(false);
    expect(empty.readyModes).toEqual([]);
    expect(empty.installedFiles).toHaveLength(0);
    expect(empty.missingFiles).toHaveLength(12);

    // Shared only -> still no ready mode
    await writeModelStubs(runtimeDir, ['shared']);
    const sharedOnly = inspectInstalledWan22Models(runtimeDir);
    expect(sharedOnly.shared.complete).toBe(true);
    expect(sharedOnly.shared.installed).toHaveLength(2);
    expect(sharedOnly.readyModes).toEqual([]);
    expect(sharedOnly.missingFiles).toHaveLength(10);

    // Shared + T2V -> ['t2v'] ready
    await writeModelStubs(runtimeDir, ['t2v']);
    const t2vReady = inspectInstalledWan22Models(runtimeDir);
    expect(t2vReady.t2v.complete).toBe(true);
    expect(t2vReady.i2v.complete).toBe(false);
    expect(t2vReady.s2v.complete).toBe(false);
    expect(t2vReady.readyModes).toEqual(['t2v']);
    expect(t2vReady.installedFiles).toHaveLength(6);
    expect(t2vReady.missingFiles).toHaveLength(6);

    // Truncated 0-byte I2V file must NOT count as installed
    const zeroByteI2vPath = path.join(
      runtimeDir,
      'ComfyUI',
      'models',
      'diffusion_models',
      'wan2.2_i2v_high_noise_14B_fp8_scaled.safetensors',
    );
    await writeFile(zeroByteI2vPath, '');
    const withZeroByte = inspectInstalledWan22Models(runtimeDir);
    expect(withZeroByte.i2v.installed).toHaveLength(0);
    expect(withZeroByte.readyModes).toEqual(['t2v']);

    // Add complete I2V -> ['t2v', 'i2v'] ready
    await writeModelStubs(runtimeDir, ['i2v']);
    const t2vI2vReady = inspectInstalledWan22Models(runtimeDir);
    expect(t2vI2vReady.shared.complete).toBe(true);
    expect(t2vI2vReady.t2v.complete).toBe(true);
    expect(t2vI2vReady.i2v.complete).toBe(true);
    expect(t2vI2vReady.s2v.complete).toBe(false);
    expect(t2vI2vReady.readyModes).toEqual(['t2v', 'i2v']);
    expect(t2vI2vReady.installedFiles).toHaveLength(10);
    expect(t2vI2vReady.missingFiles).toHaveLength(2);

    // Add complete S2V -> ['t2v', 'i2v', 's2v'] all ready
    await writeModelStubs(runtimeDir, ['s2v']);
    const allReady = inspectInstalledWan22Models(runtimeDir);
    expect(allReady.s2v.complete).toBe(true);
    expect(allReady.readyModes).toEqual(['t2v', 'i2v', 's2v']);
    expect(allReady.baseReadyModes).toEqual(['t2v', 'i2v', 's2v']);
    expect(allReady.installedFiles).toHaveLength(12);
    expect(allReady.missingFiles).toHaveLength(0);
  });

  it('reports s2v ready when shared + s2v_model + s2v_audio_encoder exist and incomplete if either S2V weight is missing', async () => {
    const runtimeDir = await makeTempDir('videogen-models-s2v-');
    await writeModelStubs(runtimeDir, ['shared']);

    // Write only s2v_model -> not ready yet
    const s2vModelPath = path.join(
      runtimeDir,
      'ComfyUI',
      'models',
      'diffusion_models',
      WAN22_MODEL_FILENAMES.s2vModel,
    );
    await mkdir(path.dirname(s2vModelPath), { recursive: true });
    await writeFile(s2vModelPath, 'stub-s2v-model');

    const partial = inspectInstalledWan22Models(runtimeDir);
    expect(partial.s2v.complete).toBe(false);
    expect(partial.readyModes).toEqual([]);

    // Add s2v_audio_encoder -> readyModes includes 's2v'
    const audioEncPath = path.join(
      runtimeDir,
      'ComfyUI',
      'models',
      'audio_encoders',
      WAN22_MODEL_FILENAMES.s2vAudioEncoder,
    );
    await mkdir(path.dirname(audioEncPath), { recursive: true });
    await writeFile(audioEncPath, 'stub-wav2vec2');

    const ready = inspectInstalledWan22Models(runtimeDir);
    expect(ready.s2v.complete).toBe(true);
    expect(ready.readyModes).toEqual(['s2v']);
    expect(ready.baseReadyModes).toEqual(['s2v']);
  });
});

describe('probeRocmRuntime & parseRocmProbeOutput', () => {
  it('parses JSON ROCm probe output even with leading diagnostic lines', () => {
    const noisyStdout = [
      'MIOpen(HIP): Info [GetEnv] GPU_RESOURCE_CACHE_SIZE=0',
      '{"available": true, "torchVersion": "2.13.0+rocm10.0.0", "hipVersion": "7.15.26333", "gpuCount": 1, "gpuName": "AMD Radeon RX 9070 XT", "vramMb": 16384}',
    ].join('\n');

    const parsed = parseRocmProbeOutput(noisyStdout, 'D:\\.runtime\\venv\\Scripts\\python.exe');
    expect(parsed).toEqual({
      available: true,
      pythonPath: 'D:\\.runtime\\venv\\Scripts\\python.exe',
      torchVersion: '2.13.0+rocm10.0.0',
      hipVersion: '7.15.26333',
      gpuCount: 1,
      gpuName: 'AMD Radeon RX 9070 XT',
      vramMb: 16384,
      reason: undefined,
    });

    const cpuOnly = parseRocmProbeOutput(
      '{"available": false, "torchVersion": "2.6.0+cpu", "hipVersion": null, "gpuCount": 0, "gpuName": null, "vramMb": null}',
    );
    expect(cpuOnly.available).toBe(false);
    expect(cpuOnly.gpuCount).toBe(0);
    expect(cpuOnly.torchVersion).toBe('2.6.0+cpu');
    expect(cpuOnly.reason).toBeDefined();

    const malformed = parseRocmProbeOutput('unexpected garbage output');
    expect(malformed.available).toBe(false);
    expect(malformed.reason).toContain('Unable to parse');
  });

  it('invokes venvPython with pinned runtime env and handles available, unavailable, and error results', async () => {
    const runtimeDir = await makeTempDir('videogen-probe-');
    const calls: Array<{ command: string; args: readonly string[]; env?: NodeJS.ProcessEnv }> = [];

    const okRunner: ExecRunner = async (command, args, opts) => {
      calls.push({ command, args, env: opts?.env });
      return {
        exitCode: 0,
        stdout: JSON.stringify({
          available: true,
          torchVersion: '2.13.0+rocm10.0.0',
          hipVersion: '7.15.26333',
          gpuCount: 1,
          gpuName: 'AMD Radeon RX 9070 XT',
          vramMb: 16384,
        }),
        stderr: '',
        durationMs: 12,
      };
    };

    const ok = await probeRocmRuntime(runtimeDir, okRunner, { platform: 'win32' });
    expect(ok.available).toBe(true);
    expect(ok.gpuName).toBe('AMD Radeon RX 9070 XT');
    expect(ok.vramMb).toBe(16384);
    expect(ok.hipVersion).toBe('7.15.26333');
    expect(calls).toHaveLength(1);
    expect(calls[0].command).toBe(path.join(runtimeDir, 'venv', 'Scripts', 'python.exe'));
    expect(calls[0].args[0]).toBe('-c');
    expect(calls[0].args[1]).toContain('import json, torch');
    expect(calls[0].env?.GPU_RESOURCE_CACHE_SIZE).toBe('0');
    expect(calls[0].env?.HF_HOME).toBe(path.join(runtimeDir, 'cache', 'hf'));

    // Non-zero exit code
    const failingRunner: ExecRunner = async () => ({
      exitCode: 1,
      stdout: '',
      stderr: 'ModuleNotFoundError: No module named torch',
      durationMs: 5,
    });
    const failed = await probeRocmRuntime(runtimeDir, failingRunner);
    expect(failed.available).toBe(false);
    expect(failed.gpuCount).toBe(0);
    expect(failed.reason).toContain('No module named torch');

    // Multi-segment relative runtimeDir must NOT double relative path segments
    const relCalls: string[] = [];
    const relResult = await probeRocmRuntime(
      path.join('nested', 'sub', '.runtime'),
      async (command) => {
        relCalls.push(command);
        return {
          exitCode: 0,
          stdout: JSON.stringify({
            available: true,
            torchVersion: '2.13.0+rocm10.0.0',
            hipVersion: '7.15.26333',
            gpuCount: 1,
            gpuName: 'AMD Radeon RX 9070 XT',
            vramMb: 16384,
          }),
          stderr: '',
          durationMs: 2,
        };
      },
      { platform: 'win32' },
    );
    const expectedRelPython = path.join(
      path.resolve('nested', 'sub', '.runtime'),
      'venv',
      'Scripts',
      'python.exe',
    );
    expect(relResult.pythonPath).toBe(expectedRelPython);
    expect(relCalls).toEqual([expectedRelPython]);

    // Missing venvPython without mocked runner
    const missing = await probeRocmRuntime(runtimeDir);
    expect(missing.available).toBe(false);
    expect(missing.reason).toContain('not found');
  });
});

describe('setupVideoGenRuntime', () => {
  it('executes fresh setup and resumable re-run skipping already-installed components and models', async () => {
    const repoRoot = await makeTempDir('videogen-setup-');
    const runtimeDir = path.join(repoRoot, '.runtime');

    const execCalls: Array<{ command: string; args: readonly string[]; env?: NodeJS.ProcessEnv }> =
      [];
    const downloadedUrls: string[] = [];

    const execRunner: ExecRunner = async (command, args, opts) => {
      execCalls.push({ command, args, env: opts?.env });

      // Simulate side effects of git clone and uv venv
      if (command === 'git' && args[0] === 'clone') {
        const dest = args[args.length - 1];
        // Regression guard: fresh git clone target must NOT be pre-populated before cloning
        expect(existsSync(dest)).toBe(false);
        await mkdir(dest, { recursive: true });
        await writeFile(path.join(dest, 'main.py'), '# comfy stub\n');
        await writeFile(
          path.join(dest, 'requirements.txt'),
          'torch>=2.0\ntorchvision\ntorchaudio\nsafetensors>=0.4\neinops\n',
        );
      } else if (command === 'uv' && args[0] === 'venv') {
        const venvDir = args[args.length - 1];
        const pyPath = path.join(venvDir, 'Scripts', 'python.exe');
        await mkdir(path.dirname(pyPath), { recursive: true });
        await writeFile(pyPath, 'python-stub');
      } else if (args[0] === '-c' && args[1]?.includes('import json, torch')) {
        return {
          exitCode: 0,
          stdout: JSON.stringify({
            available: true,
            torchVersion: '2.13.0+rocm10.0.0',
            hipVersion: '7.15.26333',
            gpuCount: 1,
            gpuName: 'AMD Radeon RX 9070 XT',
            vramMb: 16384,
          }),
          stderr: '',
          durationMs: 4,
        };
      }

      return { exitCode: 0, stdout: 'ok', stderr: '', durationMs: 3 };
    };

    const downloadRunner: DownloadRunner = async ({ url, destPath, env }) => {
      expect(env.GPU_RESOURCE_CACHE_SIZE).toBe('0');
      expect(env.HF_HOME).toBe(path.join(runtimeDir, 'cache', 'hf'));
      downloadedUrls.push(url);
      await mkdir(path.dirname(destPath), { recursive: true });
      await writeFile(destPath, `weights:${path.basename(destPath)}`);
    };

    // Pass 1: fresh T2V install (clones ComfyUI, creates venv, installs ROCm torch + filtered requirements, downloads 6 files)
    const first = await setupVideoGenRuntime({
      repoRoot,
      runtimeDir,
      mode: 't2v',
      platform: 'win32',
      execRunner,
      downloadRunner,
    });

    expect(first.comfyCloned).toBe(true);
    expect(first.venvCreated).toBe(true);
    expect(first.torchInstalled).toBe(true);
    expect(first.downloads).toHaveLength(6);
    expect(first.downloads.every((d) => !d.skipped)).toBe(true);
    expect(downloadedUrls).toHaveLength(6);
    expect(first.models.readyModes).toEqual(['t2v']);
    expect(first.rocm.available).toBe(true);
    expect(first.rocm.gpuName).toBe('AMD Radeon RX 9070 XT');

    // Verify exact git clone & ROCm PyTorch wheel commands
    const cloneCall = execCalls.find((c) => c.command === 'git');
    expect(cloneCall?.args).toContain(COMFYUI_REPO_URL);

    const torchCall = execCalls.find(
      (c) => c.command === 'uv' && c.args.includes(ROCM_TORCH_INDEX_URL),
    );
    expect(torchCall).toBeDefined();
    for (const pkg of ROCM_TORCH_PACKAGES) {
      expect(torchCall!.args).toContain(pkg);
    }

    // Verify filtered requirements.txt excludes torch/torchvision/torchaudio so ROCm PyTorch isn't overwritten
    const reqCall = execCalls.find((c) => c.command === 'uv' && c.args.includes('-r'));
    expect(reqCall).toBeDefined();
    const reqFilePath = reqCall!.args[reqCall!.args.indexOf('-r') + 1];
    const filteredReqContent = await readFile(reqFilePath, 'utf8');
    expect(filteredReqContent).not.toMatch(/^torch\b/m);
    expect(filteredReqContent).not.toMatch(/^torchvision\b/m);
    expect(filteredReqContent).not.toMatch(/^torchaudio\b/m);
    expect(filteredReqContent).toContain('safetensors>=0.4');
    expect(filteredReqContent).toContain('einops');

    // Verify every exec call received pinned cache env
    for (const call of execCalls) {
      expect(call.env?.UV_CACHE_DIR).toBe(path.join(runtimeDir, 'cache', 'uv'));
      expect(call.env?.UV_PYTHON_INSTALL_DIR).toBe(path.join(runtimeDir, 'cache', 'python'));
      expect(call.env?.GPU_RESOURCE_CACHE_SIZE).toBe('0');
    }

    // Pass 2: resumable upgrade to 'all' (skips ComfyUI clone, venv, torch, and the 6 existing T2V+shared files; downloads ONLY 6 remaining files: 4 I2V + 2 S2V)
    downloadedUrls.length = 0;
    const second = await setupVideoGenRuntime({
      repoRoot,
      runtimeDir,
      mode: 'all',
      platform: 'win32',
      execRunner,
      downloadRunner,
    });

    expect(second.comfyCloned).toBe(false);
    expect(second.venvCreated).toBe(false);
    expect(second.torchInstalled).toBe(false);
    expect(second.downloads).toHaveLength(12);
    expect(second.downloads.filter((d) => d.skipped)).toHaveLength(6);
    expect(second.downloads.filter((d) => !d.skipped)).toHaveLength(6);
    expect(downloadedUrls).toHaveLength(6);
    expect(second.models.readyModes).toEqual(['t2v', 'i2v', 's2v']);
  });

  it('setupVideoGenRuntime with mode="s2v" creates audio_encoders dir and downloads shared + s2v + 4-step LoRA', async () => {
    const repoRoot = await makeTempDir('videogen-setup-s2v-');
    const runtimeDir = path.join(repoRoot, '.runtime');
    const downloadedIds: string[] = [];

    const result = await setupVideoGenRuntime({
      repoRoot,
      runtimeDir,
      mode: 's2v',
      platform: 'win32',
      skipComfyInstall: true,
      skipTorchInstall: true,
      execRunner: async () => ({
        exitCode: 0,
        stdout: JSON.stringify({ available: true, gpuCount: 1, gpuName: 'RX 9070 XT' }),
        stderr: '',
        durationMs: 1,
      }),
      downloadRunner: async ({ destPath }) => {
        downloadedIds.push(path.basename(destPath));
        await mkdir(path.dirname(destPath), { recursive: true });
        await writeFile(destPath, 's2v-weights');
      },
    });

    expect(existsSync(path.join(runtimeDir, 'ComfyUI', 'models', 'audio_encoders'))).toBe(true);
    expect(result.downloads).toHaveLength(5);
    expect(downloadedIds).toEqual([
      WAN22_MODEL_FILENAMES.textEncoder,
      WAN22_MODEL_FILENAMES.vae,
      WAN22_MODEL_FILENAMES.t2vLoraHighNoise,
      WAN22_MODEL_FILENAMES.s2vModel,
      WAN22_MODEL_FILENAMES.s2vAudioEncoder,
    ]);
    expect(result.models.s2v.complete).toBe(true);
    expect(result.models.readyModes).toEqual(['s2v']);
  });

  it('createCurlDownloadRunner uses resumable -C - flags into .part and atomically renames to destPath', async () => {
    const dir = await makeTempDir('videogen-curl-');
    const destPath = path.join(dir, 'loras', 'test_lora.safetensors');
    const captured: { command?: string; args?: readonly string[] } = {};

    const runner = createCurlDownloadRunner(async (command, args) => {
      captured.command = command;
      captured.args = args;
      const outIdx = args.indexOf('-o');
      const partPath = args[outIdx + 1];
      expect(partPath).toBe(`${destPath}.part`);
      await writeFile(partPath, 'resumed-bytes');
      return { exitCode: 0, stdout: '', stderr: '', durationMs: 2 };
    }, 'win32');

    await runner({
      url: 'https://huggingface.co/example/test_lora.safetensors',
      destPath,
      env: buildRuntimeEnv(dir),
    });

    expect(captured.command).toBe('curl.exe');
    expect(captured.args).toContain('-fL');
    expect(captured.args).toContain('-C');
    expect(captured.args).toContain('-');
    expect(await readFile(destPath, 'utf8')).toBe('resumed-bytes');
  });

  it('rejects Windows C: drive when rejectSystemDrive is true', async () => {
    await expect(
      setupVideoGenRuntime({
        repoRoot: 'C:\\fake_repo',
        runtimeDir: 'C:\\fake_repo\\.runtime',
        platform: 'win32',
        rejectSystemDrive: true,
      }),
    ).rejects.toThrow(/C: drive/i);
  });
});
