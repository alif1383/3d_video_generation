import { mkdir, mkdtemp, rm, writeFile } from 'node:fs/promises';
import os from 'node:os';
import path from 'node:path';
import { afterEach, describe, expect, it } from 'vitest';
import {
  buildRuntimeEnv,
  CPU_TORCH_INDEX_URL,
  detectHardwareProfile,
  inferRocmArchFromGpuName,
  LINUX_ROCM_TORCH_INDEX_URL,
  NVIDIA_CUDA_TORCH_INDEX_URL,
  parseGpuVendorPreference,
  parseNvidiaSmiOutput,
  probeVideoGenRuntime,
  ROCM_TORCH_INDEX_URL,
  ROCM_TORCH_PACKAGES,
  selectTorchWheelSpec,
  setupVideoGenRuntime,
  type DownloadRunner,
  type ExecRunner,
} from '../../src/videogen/index.js';

const tempDirs: string[] = [];

async function makeTempDir(prefix: string): Promise<string> {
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

describe('parseGpuVendorPreference', () => {
  it('accepts auto, nvidia, amd, apple, cpu case-insensitively and defaults empty to auto', () => {
    expect(parseGpuVendorPreference(undefined)).toBe('auto');
    expect(parseGpuVendorPreference('')).toBe('auto');
    expect(parseGpuVendorPreference('  AUTO  ')).toBe('auto');
    expect(parseGpuVendorPreference('NVIDIA')).toBe('nvidia');
    expect(parseGpuVendorPreference('amd')).toBe('amd');
    expect(parseGpuVendorPreference('Apple')).toBe('apple');
    expect(parseGpuVendorPreference('cpu')).toBe('cpu');
  });

  it('throws a descriptive error on invalid vendor values', () => {
    expect(() => parseGpuVendorPreference('intel-arc')).toThrow(/Invalid GPU vendor preference/i);
    expect(() => parseGpuVendorPreference('cuda')).toThrow(/auto, nvidia, amd, apple, cpu/i);
  });
});

describe('parseNvidiaSmiOutput', () => {
  it('parses GPU name, VRAM in GB, and driver version from CSV stdout', () => {
    const single = parseNvidiaSmiOutput('NVIDIA GeForce RTX 4090, 24564, 572.16\n');
    expect(single).toEqual({
      gpuName: 'NVIDIA GeForce RTX 4090',
      vramGb: 24,
      driverVersion: '572.16',
    });

    const multi = parseNvidiaSmiOutput(
      'NVIDIA GeForce RTX 5090, 32607, 572.42\nNVIDIA GeForce RTX 3060, 12288, 572.42\n',
    );
    expect(multi).toEqual({
      gpuName: 'NVIDIA GeForce RTX 5090',
      vramGb: 31.8,
      driverVersion: '572.42',
    });
  });

  it('returns null for non-CSV, error, or stub output and tolerates [N/A] driver', () => {
    expect(parseNvidiaSmiOutput('')).toBeNull();
    expect(parseNvidiaSmiOutput('ok')).toBeNull();
    expect(parseNvidiaSmiOutput('NVIDIA-SMI has failed because it could not communicate')).toBeNull();
    expect(parseNvidiaSmiOutput('Tesla T4, 15360, [N/A]')).toEqual({
      gpuName: 'Tesla T4',
      vramGb: 15,
      driverVersion: undefined,
    });
  });
});

describe('inferRocmArchFromGpuName', () => {
  it('maps RDNA 4 (9070/9060) to gfx1201, RDNA 3 (7900/7800/7700) to gfx1100, and defaults to gfx1201', () => {
    expect(inferRocmArchFromGpuName('AMD Radeon RX 9070 XT')).toBe('gfx1201');
    expect(inferRocmArchFromGpuName('AMD Radeon RX 9060 XT')).toBe('gfx1201');
    expect(inferRocmArchFromGpuName('AMD Radeon RX 7900 XTX')).toBe('gfx1100');
    expect(inferRocmArchFromGpuName('AMD Radeon RX 7800 XT')).toBe('gfx1100');
    expect(inferRocmArchFromGpuName('AMD Radeon RX 7700 XT')).toBe('gfx1100');
    expect(inferRocmArchFromGpuName('AMD Radeon Unknown')).toBe('gfx1201');
    expect(inferRocmArchFromGpuName(undefined)).toBe('gfx1201');
  });
});

describe('selectTorchWheelSpec', () => {
  it('selects cu128 CUDA wheels for NVIDIA', () => {
    const spec = selectTorchWheelSpec('nvidia', 'win32');
    expect(spec.vendor).toBe('nvidia');
    expect(spec.backend).toBe('cuda');
    expect(spec.indexUrl).toBe(NVIDIA_CUDA_TORCH_INDEX_URL);
    expect(spec.packages).toEqual(['torch', 'torchvision', 'torchaudio']);
    expect(spec.comfyExtraArgs).toEqual(['--cache-none', '--disable-auto-launch']);
    expect(spec.extraEnv).toEqual({});
  });

  it('selects ROCm 10.0 Windows wheels for AMD with gfx1201 and gfx1100', () => {
    const rdna4 = selectTorchWheelSpec('amd', 'win32', 'gfx1201');
    expect(rdna4.backend).toBe('rocm');
    expect(rdna4.indexUrl).toBe(ROCM_TORCH_INDEX_URL);
    expect(rdna4.packages).toEqual([...ROCM_TORCH_PACKAGES]);
    expect(rdna4.extraEnv).toEqual({ GPU_RESOURCE_CACHE_SIZE: '0' });

    const rdna3 = selectTorchWheelSpec('amd', 'win32', 'gfx1100');
    expect(rdna3.indexUrl).toBe(ROCM_TORCH_INDEX_URL);
    expect(rdna3.packages).toEqual([
      'torch[device-gfx1100]==2.13.0+rocm10.0.0',
      'torchvision[device-gfx1100]==0.28.0+rocm10.0.0',
      'torchaudio==2.11.0.2+rocm10.0.0',
    ]);
    expect(rdna3.extraEnv).toEqual({ GPU_RESOURCE_CACHE_SIZE: '0' });
  });

  it('selects ROCm 6.3 Linux wheels for AMD on Linux', () => {
    const spec = selectTorchWheelSpec('amd', 'linux', 'gfx1201');
    expect(spec.vendor).toBe('amd');
    expect(spec.backend).toBe('rocm');
    expect(spec.indexUrl).toBe(LINUX_ROCM_TORCH_INDEX_URL);
    expect(spec.packages).toEqual(['torch', 'torchvision', 'torchaudio']);
    expect(spec.extraEnv).toEqual({ GPU_RESOURCE_CACHE_SIZE: '0' });
  });

  it('selects standard PyPI wheels, --force-fp16, and MPS fallback for Apple Silicon', () => {
    const spec = selectTorchWheelSpec('apple', 'darwin');
    expect(spec.vendor).toBe('apple');
    expect(spec.backend).toBe('mps');
    expect(spec.indexUrl).toBeUndefined();
    expect(spec.packages).toEqual(['torch', 'torchvision', 'torchaudio']);
    expect(spec.comfyExtraArgs).toEqual(['--cache-none', '--disable-auto-launch', '--force-fp16']);
    expect(spec.extraEnv).toEqual({ PYTORCH_ENABLE_MPS_FALLBACK: '1' });
    expect(spec.notes.join(' ')).toMatch(/32-48\+?\s*GB unified memory/i);
  });

  it('selects CPU wheels and --cpu flag with warning note for CPU fallback', () => {
    const spec = selectTorchWheelSpec('cpu', 'linux');
    expect(spec.vendor).toBe('cpu');
    expect(spec.backend).toBe('cpu');
    expect(spec.indexUrl).toBe(CPU_TORCH_INDEX_URL);
    expect(spec.packages).toEqual(['torch', 'torchvision', 'torchaudio']);
    expect(spec.comfyExtraArgs).toContain('--cpu');
    expect(spec.notes.join(' ')).toMatch(/warning/i);
  });
});

describe('detectHardwareProfile', () => {
  it('detects NVIDIA GPU via nvidia-smi on Windows and Linux', async () => {
    const execRunner: ExecRunner = async (command) => {
      if (command === 'nvidia-smi') {
        return {
          exitCode: 0,
          stdout: 'NVIDIA GeForce RTX 4090, 24564, 572.16\n',
          stderr: '',
          durationMs: 4,
        };
      }
      return { exitCode: 1, stdout: '', stderr: 'not found', durationMs: 1 };
    };

    const winProfile = await detectHardwareProfile({
      platform: 'win32',
      arch: 'x64',
      env: {},
      execRunner,
    });
    expect(winProfile.vendor).toBe('nvidia');
    expect(winProfile.backend).toBe('cuda');
    expect(winProfile.detectedBy).toBe('nvidia-smi');
    expect(winProfile.gpuName).toBe('NVIDIA GeForce RTX 4090');
    expect(winProfile.vramGb).toBe(24);
    expect(winProfile.driverVersion).toBe('572.16');
    expect(winProfile.torchIndexUrl).toBe(NVIDIA_CUDA_TORCH_INDEX_URL);

    const linuxProfile = await detectHardwareProfile({
      platform: 'linux',
      arch: 'x64',
      env: {},
      execRunner,
    });
    expect(linuxProfile.vendor).toBe('nvidia');
    expect(linuxProfile.detectedBy).toBe('nvidia-smi');
  });

  it('detects AMD Radeon RX 9070 XT on Windows via Win32_VideoController WMI', async () => {
    const execRunner: ExecRunner = async (command) => {
      if (command === 'nvidia-smi') {
        return { exitCode: 1, stdout: '', stderr: 'not found', durationMs: 2 };
      }
      if (command === 'powershell') {
        return {
          exitCode: 0,
          stdout: 'AMD Radeon(TM) Graphics\r\nAMD Radeon RX 9070 XT\r\n',
          stderr: '',
          durationMs: 12,
        };
      }
      return { exitCode: 1, stdout: '', stderr: '', durationMs: 1 };
    };

    const profile = await detectHardwareProfile({
      platform: 'win32',
      arch: 'x64',
      env: {},
      execRunner,
    });
    expect(profile.vendor).toBe('amd');
    expect(profile.backend).toBe('rocm');
    expect(profile.detectedBy).toBe('win32-wmi');
    expect(profile.gpuName).toBe('AMD Radeon RX 9070 XT');
    expect(profile.rocmArch).toBe('gfx1201');
    expect(profile.torchIndexUrl).toBe(ROCM_TORCH_INDEX_URL);
    expect(profile.torchPackages).toEqual([...ROCM_TORCH_PACKAGES]);
    expect(profile.extraEnv).toEqual({ GPU_RESOURCE_CACHE_SIZE: '0' });
  });

  it('detects AMD GPU on Linux via rocm-smi', async () => {
    const execRunner: ExecRunner = async (command) => {
      if (command === 'rocm-smi') {
        return {
          exitCode: 0,
          stdout: [
            '============================ ROCm System Management Interface ============================',
            'GPU[0]          : Card series:          AMD Radeon RX 7900 XTX',
            'GPU[0]          : Card vendor:          Advanced Micro Devices, Inc. [AMD/ATI]',
          ].join('\n'),
          stderr: '',
          durationMs: 6,
        };
      }
      return { exitCode: 1, stdout: '', stderr: 'not found', durationMs: 1 };
    };

    const profile = await detectHardwareProfile({
      platform: 'linux',
      arch: 'x64',
      env: {},
      execRunner,
    });
    expect(profile.vendor).toBe('amd');
    expect(profile.backend).toBe('rocm');
    expect(profile.detectedBy).toBe('rocm-smi');
    expect(profile.gpuName).toBe('AMD Radeon RX 7900 XTX');
    expect(profile.rocmArch).toBe('gfx1100');
    expect(profile.torchIndexUrl).toBe(LINUX_ROCM_TORCH_INDEX_URL);
  });

  it('detects AMD and NVIDIA GPUs on Linux via lspci when rocm-smi and nvidia-smi are absent', async () => {
    const amdLspciRunner: ExecRunner = async (command) => {
      if (command === 'lspci') {
        return {
          exitCode: 0,
          stdout:
            '00:02.0 Host bridge: Intel\n03:00.0 VGA compatible controller: Advanced Micro Devices, Inc. [AMD/ATI] Navi 48 [Radeon RX 9070 XT]\n',
          stderr: '',
          durationMs: 3,
        };
      }
      return { exitCode: 1, stdout: '', stderr: 'missing', durationMs: 1 };
    };

    const amdProfile = await detectHardwareProfile({
      platform: 'linux',
      arch: 'x64',
      env: {},
      execRunner: amdLspciRunner,
    });
    expect(amdProfile.vendor).toBe('amd');
    expect(amdProfile.detectedBy).toBe('lspci');
    expect(amdProfile.rocmArch).toBe('gfx1201');
    expect(amdProfile.gpuName).toContain('Radeon RX 9070 XT');

    const nvidiaLspciRunner: ExecRunner = async (command) => {
      if (command === 'lspci') {
        return {
          exitCode: 0,
          stdout:
            '01:00.0 3D controller: NVIDIA Corporation AD102 [GeForce RTX 4090] (rev a1)\n',
          stderr: '',
          durationMs: 3,
        };
      }
      return { exitCode: 1, stdout: '', stderr: 'missing', durationMs: 1 };
    };

    const nvProfile = await detectHardwareProfile({
      platform: 'linux',
      arch: 'x64',
      env: {},
      execRunner: nvidiaLspciRunner,
    });
    expect(nvProfile.vendor).toBe('nvidia');
    expect(nvProfile.detectedBy).toBe('lspci');
    expect(nvProfile.torchIndexUrl).toBe(NVIDIA_CUDA_TORCH_INDEX_URL);
  });

  it('detects Apple Silicon M3/M4 on darwin/arm64 via sysctl and degrades gracefully if sysctl fails', async () => {
    const macRunner: ExecRunner = async (command, args) => {
      if (command === 'sysctl' && args.includes('machdep.cpu.brand_string')) {
        return { exitCode: 0, stdout: 'Apple M4 Max\n', stderr: '', durationMs: 2 };
      }
      if (command === 'sysctl' && args.includes('hw.memsize')) {
        return {
          exitCode: 0,
          stdout: `${64 * 1024 * 1024 * 1024}\n`,
          stderr: '',
          durationMs: 2,
        };
      }
      return { exitCode: 1, stdout: '', stderr: '', durationMs: 1 };
    };

    const m4 = await detectHardwareProfile({
      platform: 'darwin',
      arch: 'arm64',
      env: {},
      execRunner: macRunner,
    });
    expect(m4.vendor).toBe('apple');
    expect(m4.backend).toBe('mps');
    expect(m4.detectedBy).toBe('macos-sysctl');
    expect(m4.gpuName).toBe('Apple M4 Max');
    expect(m4.vramGb).toBe(64);
    expect(m4.torchIndexUrl).toBeUndefined();
    expect(m4.comfyExtraArgs).toContain('--force-fp16');
    expect(m4.extraEnv).toEqual({ PYTORCH_ENABLE_MPS_FALLBACK: '1' });

    const failingRunner: ExecRunner = async () => {
      throw new Error('sysctl unavailable');
    };
    const fallbackMac = await detectHardwareProfile({
      platform: 'darwin',
      arch: 'arm64',
      env: {},
      execRunner: failingRunner,
    });
    expect(fallbackMac.vendor).toBe('apple');
    expect(fallbackMac.detectedBy).toBe('macos-sysctl');
    expect(fallbackMac.gpuName).toBe('Apple Silicon');
    expect(fallbackMac.vramGb).toBeUndefined();
  });

  it('falls back to CPU when all GPU probes fail or find only integrated non-supported adapters', async () => {
    const cpuRunner: ExecRunner = async (command) => {
      if (command === 'powershell') {
        return {
          exitCode: 0,
          stdout: 'Microsoft Basic Display Adapter\r\nIntel(R) UHD Graphics\r\n',
          stderr: '',
          durationMs: 4,
        };
      }
      return { exitCode: 1, stdout: '', stderr: 'not found', durationMs: 1 };
    };

    const profile = await detectHardwareProfile({
      platform: 'win32',
      arch: 'x64',
      env: {},
      execRunner: cpuRunner,
    });
    expect(profile.vendor).toBe('cpu');
    expect(profile.backend).toBe('cpu');
    expect(profile.detectedBy).toBe('fallback');
    expect(profile.torchIndexUrl).toBe(CPU_TORCH_INDEX_URL);
    expect(profile.comfyExtraArgs).toContain('--cpu');
  });

  it('honors overrideVendor above FRAMEGEN_GPU_VENDOR and hardware probes', async () => {
    let probeCalled = false;
    const execRunner: ExecRunner = async () => {
      probeCalled = true;
      return { exitCode: 0, stdout: 'NVIDIA GeForce RTX 4090, 24564, 572.16', stderr: '', durationMs: 1 };
    };

    const overridden = await detectHardwareProfile({
      platform: 'linux',
      arch: 'x64',
      overrideVendor: 'amd',
      env: { FRAMEGEN_GPU_VENDOR: 'nvidia' },
      execRunner,
    });
    expect(overridden.vendor).toBe('amd');
    expect(overridden.backend).toBe('rocm');
    expect(overridden.detectedBy).toBe('override');
    expect(overridden.torchIndexUrl).toBe(LINUX_ROCM_TORCH_INDEX_URL);
    expect(probeCalled).toBe(false);
  });

  it('honors FRAMEGEN_GPU_VENDOR env override when overrideVendor is omitted or auto', async () => {
    let probeCalled = false;
    const execRunner: ExecRunner = async () => {
      probeCalled = true;
      return { exitCode: 1, stdout: '', stderr: '', durationMs: 1 };
    };

    const fromEnv = await detectHardwareProfile({
      platform: 'win32',
      arch: 'x64',
      overrideVendor: 'auto',
      env: { FRAMEGEN_GPU_VENDOR: 'nvidia' },
      execRunner,
    });
    expect(fromEnv.vendor).toBe('nvidia');
    expect(fromEnv.backend).toBe('cuda');
    expect(fromEnv.detectedBy).toBe('env');
    expect(fromEnv.torchIndexUrl).toBe(NVIDIA_CUDA_TORCH_INDEX_URL);
    expect(probeCalled).toBe(false);
  });
});

describe('buildRuntimeEnv with hardware profiles', () => {
  it('merges hardware.extraEnv and preserves GPU_RESOURCE_CACHE_SIZE=0 when hardware is omitted or AMD', () => {
    const runtimeDir = path.resolve('D:\\frame_gen_project\\.runtime');

    const defaultEnv = buildRuntimeEnv(runtimeDir, {});
    expect(defaultEnv.GPU_RESOURCE_CACHE_SIZE).toBe('0');

    const appleEnv = buildRuntimeEnv(runtimeDir, {}, {
      vendor: 'apple',
      extraEnv: { PYTORCH_ENABLE_MPS_FALLBACK: '1' },
    });
    expect(appleEnv.PYTORCH_ENABLE_MPS_FALLBACK).toBe('1');
    expect(appleEnv.GPU_RESOURCE_CACHE_SIZE).toBeUndefined();

    const nvidiaEnv = buildRuntimeEnv(runtimeDir, {}, {
      vendor: 'nvidia',
      extraEnv: {},
    });
    expect(nvidiaEnv.GPU_RESOURCE_CACHE_SIZE).toBeUndefined();
    expect(nvidiaEnv.HF_HOME).toBe(path.join(runtimeDir, 'cache', 'hf'));
  });
});

describe('setupVideoGenRuntime & probeVideoGenRuntime cross-platform integration', () => {
  it('installs NVIDIA CUDA cu128 wheels when NVIDIA GPU is detected or overridden', async () => {
    const repoRoot = await makeTempDir('videogen-nvidia-');
    const runtimeDir = path.join(repoRoot, '.runtime');
    const execCalls: Array<{ command: string; args: readonly string[]; env?: NodeJS.ProcessEnv }> = [];

    const execRunner: ExecRunner = async (command, args, opts) => {
      execCalls.push({ command, args, env: opts?.env });
      if (command === 'nvidia-smi') {
        return {
          exitCode: 0,
          stdout: 'NVIDIA GeForce RTX 4090, 24564, 572.16\n',
          stderr: '',
          durationMs: 2,
        };
      }
      if (command === 'git' && args[0] === 'clone') {
        const dest = args[args.length - 1];
        await mkdir(dest, { recursive: true });
        await writeFile(path.join(dest, 'main.py'), '# comfy\n');
        await writeFile(path.join(dest, 'requirements.txt'), 'torch\nsafetensors\n');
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
            gpuAvailable: true,
            mpsAvailable: false,
            torchVersion: '2.7.0+cu128',
            hipVersion: null,
            gpuCount: 1,
            gpuName: 'NVIDIA GeForce RTX 4090',
            deviceName: 'NVIDIA GeForce RTX 4090',
            vramMb: 24564,
          }),
          stderr: '',
          durationMs: 3,
        };
      }
      return { exitCode: 0, stdout: 'ok', stderr: '', durationMs: 2 };
    };

    const downloadRunner: DownloadRunner = async ({ destPath }) => {
      await mkdir(path.dirname(destPath), { recursive: true });
      await writeFile(destPath, 'stub');
    };

    const result = await setupVideoGenRuntime({
      repoRoot,
      runtimeDir,
      mode: 't2v',
      platform: 'win32',
      arch: 'x64',
      env: {},
      skipModelDownload: true,
      execRunner,
      downloadRunner,
    });

    expect(result.hardware?.vendor).toBe('nvidia');
    expect(result.hardware?.backend).toBe('cuda');
    expect(result.torchInstalled).toBe(true);
    expect(result.rocm.available).toBe(true);
    expect(result.rocm.gpuName).toBe('NVIDIA GeForce RTX 4090');

    const torchCall = execCalls.find(
      (c) => c.command === 'uv' && c.args.includes(NVIDIA_CUDA_TORCH_INDEX_URL),
    );
    expect(torchCall).toBeDefined();
    expect(torchCall!.args).toContain('torch');
    expect(torchCall!.args).toContain('torchvision');
    expect(torchCall!.args).toContain('torchaudio');
  });

  it('installs Apple Silicon PyPI wheels without --index-url and reports MPS in probeVideoGenRuntime', async () => {
    const repoRoot = await makeTempDir('videogen-apple-');
    const runtimeDir = path.join(repoRoot, '.runtime');
    const execCalls: Array<{ command: string; args: readonly string[]; env?: NodeJS.ProcessEnv }> = [];

    const execRunner: ExecRunner = async (command, args, opts) => {
      execCalls.push({ command, args, env: opts?.env });
      if (command === 'sysctl' && args.includes('machdep.cpu.brand_string')) {
        return { exitCode: 0, stdout: 'Apple M3 Max\n', stderr: '', durationMs: 1 };
      }
      if (command === 'sysctl' && args.includes('hw.memsize')) {
        return { exitCode: 0, stdout: `${48 * 1024 * 1024 * 1024}\n`, stderr: '', durationMs: 1 };
      }
      if (command === 'git' && args[0] === 'clone') {
        const dest = args[args.length - 1];
        await mkdir(dest, { recursive: true });
        await writeFile(path.join(dest, 'main.py'), '# comfy\n');
        await writeFile(path.join(dest, 'requirements.txt'), 'torch\neinops\n');
      } else if (command === 'uv' && args[0] === 'venv') {
        const venvDir = args[args.length - 1];
        const pyPath = path.join(venvDir, 'bin', 'python');
        await mkdir(path.dirname(pyPath), { recursive: true });
        await writeFile(pyPath, 'python-stub');
      } else if (args[0] === '-c' && args[1]?.includes('torch.backends')) {
        return {
          exitCode: 0,
          stdout: JSON.stringify({
            available: true,
            gpuAvailable: true,
            mpsAvailable: true,
            torchVersion: '2.7.0',
            hipVersion: null,
            gpuCount: 1,
            gpuName: 'Apple Silicon (MPS)',
            deviceName: 'Apple Silicon (MPS)',
            vramMb: null,
          }),
          stderr: '',
          durationMs: 3,
        };
      }
      return { exitCode: 0, stdout: 'ok', stderr: '', durationMs: 2 };
    };

    const setupResult = await setupVideoGenRuntime({
      repoRoot,
      runtimeDir,
      mode: 't2v',
      platform: 'darwin',
      arch: 'arm64',
      env: {},
      skipModelDownload: true,
      execRunner,
    });

    expect(setupResult.hardware?.vendor).toBe('apple');
    expect(setupResult.hardware?.backend).toBe('mps');
    expect(setupResult.hardware?.torchIndexUrl).toBeUndefined();
    expect(setupResult.env.PYTORCH_ENABLE_MPS_FALLBACK).toBe('1');
    expect(setupResult.torchInstalled).toBe(true);

    const torchCall = execCalls.find(
      (c) => c.command === 'uv' && c.args[0] === 'pip' && c.args.includes('torch'),
    );
    expect(torchCall).toBeDefined();
    expect(torchCall!.args).not.toContain('--index-url');
    expect(torchCall!.args).toEqual([
      'pip',
      'install',
      '--python',
      path.join(runtimeDir, 'venv', 'bin', 'python'),
      'torch',
      'torchvision',
      'torchaudio',
    ]);

    const probe = await probeVideoGenRuntime({
      repoRoot,
      runtimeDir,
      platform: 'darwin',
      arch: 'arm64',
      env: {},
      execRunner,
    });
    expect(probe.hardware.vendor).toBe('apple');
    expect(probe.hardware.backend).toBe('mps');
    expect(probe.hardware.gpuName).toBe('Apple M3 Max');
    expect(probe.gpuAvailable).toBe(true);
    expect(probe.deviceName).toBe('Apple Silicon (MPS)');
    expect(probe.torch.available).toBe(true);
  });

  it('preserves AMD ROCm 10.0 wheel installation and probeVideoGenRuntime reporting on Windows', async () => {
    const repoRoot = await makeTempDir('videogen-amd-');
    const runtimeDir = path.join(repoRoot, '.runtime');
    const execCalls: Array<{ command: string; args: readonly string[]; env?: NodeJS.ProcessEnv }> = [];

    const execRunner: ExecRunner = async (command, args, opts) => {
      execCalls.push({ command, args, env: opts?.env });
      if (command === 'nvidia-smi') {
        return { exitCode: 1, stdout: '', stderr: 'not found', durationMs: 1 };
      }
      if (command === 'powershell') {
        return { exitCode: 0, stdout: 'AMD Radeon RX 9070 XT\r\n', stderr: '', durationMs: 4 };
      }
      if (command === 'git' && args[0] === 'clone') {
        const dest = args[args.length - 1];
        await mkdir(dest, { recursive: true });
        await writeFile(path.join(dest, 'main.py'), '# comfy\n');
        await writeFile(path.join(dest, 'requirements.txt'), 'torch\nsafetensors\n');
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
            gpuAvailable: true,
            mpsAvailable: false,
            torchVersion: '2.13.0+rocm10.0.0',
            hipVersion: '7.15.26333',
            gpuCount: 1,
            gpuName: 'AMD Radeon RX 9070 XT',
            deviceName: 'AMD Radeon RX 9070 XT',
            vramMb: 16384,
          }),
          stderr: '',
          durationMs: 3,
        };
      }
      return { exitCode: 0, stdout: 'ok', stderr: '', durationMs: 2 };
    };

    const setupResult = await setupVideoGenRuntime({
      repoRoot,
      runtimeDir,
      mode: 't2v',
      platform: 'win32',
      arch: 'x64',
      env: {},
      skipModelDownload: true,
      execRunner,
    });

    expect(setupResult.hardware?.vendor).toBe('amd');
    expect(setupResult.hardware?.rocmArch).toBe('gfx1201');
    expect(setupResult.env.GPU_RESOURCE_CACHE_SIZE).toBe('0');

    const torchCall = execCalls.find(
      (c) => c.command === 'uv' && c.args.includes(ROCM_TORCH_INDEX_URL),
    );
    expect(torchCall).toBeDefined();
    for (const pkg of ROCM_TORCH_PACKAGES) {
      expect(torchCall!.args).toContain(pkg);
    }

    const probe = await probeVideoGenRuntime({
      repoRoot,
      runtimeDir,
      gpuVendor: 'amd',
      platform: 'win32',
      arch: 'x64',
      env: {},
      execRunner,
    });
    expect(probe.hardware.vendor).toBe('amd');
    expect(probe.hardware.detectedBy).toBe('override');
    expect(probe.gpuAvailable).toBe(true);
    expect(probe.deviceName).toBe('AMD Radeon RX 9070 XT');
    expect(probe.hipVersion).toBe('7.15.26333');
  });
});
