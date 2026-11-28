import { defaultExecRunner, type ExecRunner } from '../framegen/toolManager.js';

/* -------------------------------------------------------------------------- */
/* Public Types & Wheel Index Constants                                       */
/* -------------------------------------------------------------------------- */

export type GpuVendor = 'nvidia' | 'amd' | 'apple' | 'cpu';
export type ComputeBackend = 'cuda' | 'rocm' | 'mps' | 'cpu';
export type GpuVendorPreference = GpuVendor | 'auto';

export type HardwareDetectedBy =
  | 'override'
  | 'env'
  | 'nvidia-smi'
  | 'win32-wmi'
  | 'rocm-smi'
  | 'lspci'
  | 'macos-sysctl'
  | 'fallback';

export interface TorchWheelSpec {
  vendor: GpuVendor;
  backend: ComputeBackend;
  indexUrl?: string;
  packages: readonly string[];
  comfyExtraArgs: readonly string[];
  extraEnv: Record<string, string>;
  notes: readonly string[];
}

export interface HardwareProfile {
  platform: NodeJS.Platform;
  arch: string;
  vendor: GpuVendor;
  backend: ComputeBackend;
  detectedBy: HardwareDetectedBy;
  gpuName?: string;
  vramGb?: number;
  driverVersion?: string;
  rocmArch?: string;
  torchIndexUrl?: string;
  torchPackages: readonly string[];
  comfyExtraArgs: readonly string[];
  extraEnv: Record<string, string>;
  notes: readonly string[];
}

export interface DetectHardwareOptions {
  platform?: NodeJS.Platform;
  arch?: string;
  overrideVendor?: GpuVendorPreference;
  env?: NodeJS.ProcessEnv;
  execRunner?: ExecRunner;
}

export interface ParsedNvidiaSmiInfo {
  gpuName: string;
  vramGb?: number;
  driverVersion?: string;
}

export const ROCM_TORCH_INDEX_URL = 'https://stable.repo.amd.com/rocm/whl-next/';
export const NVIDIA_CUDA_TORCH_INDEX_URL = 'https://download.pytorch.org/whl/cu128';
export const LINUX_ROCM_TORCH_INDEX_URL = 'https://download.pytorch.org/whl/rocm6.3';
export const CPU_TORCH_INDEX_URL = 'https://download.pytorch.org/whl/cpu';

const VALID_GPU_VENDOR_PREFERENCES: readonly GpuVendorPreference[] = [
  'auto',
  'nvidia',
  'amd',
  'apple',
  'cpu',
];

const STANDARD_TORCH_PACKAGES = ['torch', 'torchvision', 'torchaudio'] as const;
const BASE_COMFY_ARGS = ['--cache-none', '--disable-auto-launch'] as const;

/* -------------------------------------------------------------------------- */
/* Pure Parsers & Wheel Selection                                             */
/* -------------------------------------------------------------------------- */

/**
 * Validate and normalize a GPU vendor preference string.
 * Accepts `'auto' | 'nvidia' | 'amd' | 'apple' | 'cpu'` (case-insensitive);
 * defaults empty/undefined input to `'auto'` and throws a clear error on invalid values.
 */
export function parseGpuVendorPreference(value?: string): GpuVendorPreference {
  if (value === undefined || value.trim().length === 0) {
    return 'auto';
  }
  const normalized = value.trim().toLowerCase();
  if ((VALID_GPU_VENDOR_PREFERENCES as readonly string[]).includes(normalized)) {
    return normalized as GpuVendorPreference;
  }
  throw new Error(
    `Invalid GPU vendor preference "${value}". Expected one of: ${VALID_GPU_VENDOR_PREFERENCES.join(', ')}.`,
  );
}

/**
 * Parse CSV output from:
 * `nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv,noheader,nounits`
 */
export function parseNvidiaSmiOutput(stdout: string): ParsedNvidiaSmiInfo | null {
  const lines = stdout
    .split(/\r?\n/)
    .map((line) => line.trim())
    .filter((line) => line.length > 0);

  for (const line of lines) {
    if (/^nvidia-smi\b|^failed\b|^error\b/i.test(line)) {
      continue;
    }
    const parts = line.split(',').map((part) => part.trim());
    if (parts.length < 2) {
      continue;
    }
    const gpuName = parts[0];
    if (!gpuName || /^\[?n\/a\]?$/i.test(gpuName)) {
      continue;
    }

    const memMatch = /^(\d+(?:\.\d+)?)/.exec(parts[1] ?? '');
    const vramGb = memMatch
      ? Math.round((Number(memMatch[1]) / 1024) * 10) / 10
      : undefined;

    const rawDriver = parts[2]?.trim();
    const driverVersion =
      rawDriver && !/^\[?n\/a\]?$/i.test(rawDriver) ? rawDriver : undefined;

    return {
      gpuName,
      vramGb,
      driverVersion,
    };
  }

  return null;
}

/**
 * Infer AMD ROCm target architecture (`gfx1201`, `gfx1100`, etc.) from a GPU model name.
 * Maps RX 9070/9060 (RDNA 4) -> `'gfx1201'`, RX 7900/7800/7700 (RDNA 3) -> `'gfx1100'`,
 * and defaults to `'gfx1201'`.
 */
export function inferRocmArchFromGpuName(gpuName?: string): string {
  if (!gpuName || gpuName.trim().length === 0) {
    return 'gfx1201';
  }
  const normalized = gpuName.toLowerCase();
  if (/gfx1201|\b90[67]0\b/.test(normalized)) {
    return 'gfx1201';
  }
  if (/gfx1100|\b7[789]00\b|\bw7[89]00\b/.test(normalized)) {
    return 'gfx1100';
  }
  return 'gfx1201';
}

/**
 * Select PyTorch wheel index URL, package specs, ComfyUI launch flags, and runtime env vars
 * for a target GPU vendor and OS platform.
 */
export function selectTorchWheelSpec(
  vendor: GpuVendor,
  platform: NodeJS.Platform,
  rocmArch?: string,
): TorchWheelSpec {
  switch (vendor) {
    case 'nvidia':
      return {
        vendor: 'nvidia',
        backend: 'cuda',
        indexUrl: NVIDIA_CUDA_TORCH_INDEX_URL,
        packages: [...STANDARD_TORCH_PACKAGES],
        comfyExtraArgs: [...BASE_COMFY_ARGS],
        extraEnv: {},
        notes: [
          'NVIDIA CUDA 12.8 PyTorch wheels (cu128) selected for local Wan 2.2 diffusion.',
        ],
      };

    case 'amd': {
      if (platform === 'win32') {
        const arch = rocmArch?.trim() || 'gfx1201';
        return {
          vendor: 'amd',
          backend: 'rocm',
          indexUrl: ROCM_TORCH_INDEX_URL,
          packages: [
            `torch[device-${arch}]==2.13.0+rocm10.0.0`,
            `torchvision[device-${arch}]==0.28.0+rocm10.0.0`,
            'torchaudio==2.11.0.2+rocm10.0.0',
          ],
          comfyExtraArgs: [...BASE_COMFY_ARGS],
          extraEnv: { GPU_RESOURCE_CACHE_SIZE: '0' },
          notes: [
            `AMD ROCm 10.0 Windows PyTorch wheels (${arch}) selected; GPU_RESOURCE_CACHE_SIZE=0 prevents second-run RDNA slowdowns.`,
          ],
        };
      }
      return {
        vendor: 'amd',
        backend: 'rocm',
        indexUrl: LINUX_ROCM_TORCH_INDEX_URL,
        packages: [...STANDARD_TORCH_PACKAGES],
        comfyExtraArgs: [...BASE_COMFY_ARGS],
        extraEnv: { GPU_RESOURCE_CACHE_SIZE: '0' },
        notes: [
          'AMD ROCm 6.3 Linux PyTorch wheels selected; GPU_RESOURCE_CACHE_SIZE=0 pinned for consistent inference speed.',
        ],
      };
    }

    case 'apple':
      return {
        vendor: 'apple',
        backend: 'mps',
        indexUrl: undefined,
        packages: [...STANDARD_TORCH_PACKAGES],
        comfyExtraArgs: [...BASE_COMFY_ARGS, '--force-fp16'],
        extraEnv: { PYTORCH_ENABLE_MPS_FALLBACK: '1' },
        notes: [
          'Apple Silicon MPS backend via standard PyPI PyTorch (PYTORCH_ENABLE_MPS_FALLBACK=1, --force-fp16). Wan 2.2 14B requires 32-48+ GB unified memory and MPS FP8/FP16 inference is significantly slower than discrete CUDA/ROCm GPUs.',
        ],
      };

    case 'cpu':
      return {
        vendor: 'cpu',
        backend: 'cpu',
        indexUrl: CPU_TORCH_INDEX_URL,
        packages: [...STANDARD_TORCH_PACKAGES],
        comfyExtraArgs: ['--cpu', ...BASE_COMFY_ARGS],
        extraEnv: {},
        notes: [
          'Warning: No supported GPU detected; falling back to CPU PyTorch (--cpu). Wan 2.2 14B diffusion on CPU is extremely slow.',
        ],
      };
  }
}

/* -------------------------------------------------------------------------- */
/* Hardware Probing Helpers                                                   */
/* -------------------------------------------------------------------------- */

function buildHardwareProfile(params: {
  platform: NodeJS.Platform;
  arch: string;
  vendor: GpuVendor;
  detectedBy: HardwareDetectedBy;
  gpuName?: string;
  vramGb?: number;
  driverVersion?: string;
  rocmArch?: string;
  extraNotes?: readonly string[];
}): HardwareProfile {
  const rocmArch =
    params.vendor === 'amd'
      ? (params.rocmArch ?? inferRocmArchFromGpuName(params.gpuName))
      : undefined;
  const spec = selectTorchWheelSpec(params.vendor, params.platform, rocmArch);

  return {
    platform: params.platform,
    arch: params.arch,
    vendor: spec.vendor,
    backend: spec.backend,
    detectedBy: params.detectedBy,
    gpuName: params.gpuName,
    vramGb: params.vramGb,
    driverVersion: params.driverVersion,
    rocmArch,
    torchIndexUrl: spec.indexUrl,
    torchPackages: spec.packages,
    comfyExtraArgs: spec.comfyExtraArgs,
    extraEnv: { ...spec.extraEnv },
    notes: [...spec.notes, ...(params.extraNotes ?? [])],
  };
}

async function safeExec(
  execRunner: ExecRunner,
  command: string,
  args: readonly string[],
  env: NodeJS.ProcessEnv,
): Promise<{ ok: boolean; stdout: string }> {
  try {
    const result = await execRunner(command, args, { env, timeoutMs: 10_000 });
    return {
      ok: result.exitCode === 0,
      stdout: result.stdout ?? '',
    };
  } catch {
    return { ok: false, stdout: '' };
  }
}

function parseWin32VideoControllerOutput(
  stdout: string,
): { vendor: 'nvidia' | 'amd'; gpuName: string } | null {
  const lines = stdout
    .split(/\r?\n/)
    .map((line) => line.trim())
    .filter((line) => line.length > 0);

  const nvidiaMatch = lines.find((line) => /nvidia/i.test(line));
  if (nvidiaMatch) {
    return { vendor: 'nvidia', gpuName: nvidiaMatch };
  }

  // Prefer discrete AMD Radeon RX / PRO W cards over integrated Radeon(TM) Graphics when both exist.
  const amdDiscrete = lines.find((line) => /\bamd\b|radeon/i.test(line) && /\brx\s*\d+|\bw\d{4}\b/i.test(line));
  if (amdDiscrete) {
    return { vendor: 'amd', gpuName: amdDiscrete };
  }

  const amdAny = lines.find((line) => /\bamd\b|radeon/i.test(line));
  if (amdAny) {
    return { vendor: 'amd', gpuName: amdAny };
  }

  return null;
}

function parseRocmSmiProductOutput(stdout: string): string | null {
  const lines = stdout
    .split(/\r?\n/)
    .map((line) => line.trim())
    .filter((line) => line.length > 0 && !/^=+$/.test(line));

  for (const line of lines) {
    const seriesMatch = /card\s+series\s*:\s*(.+)$/i.exec(line);
    if (seriesMatch?.[1]?.trim()) {
      return seriesMatch[1].trim();
    }
  }

  for (const line of lines) {
    const modelMatch = /card\s+model\s*:\s*(.+)$/i.exec(line);
    if (modelMatch?.[1]?.trim() && !/^0x[0-9a-f]+$/i.test(modelMatch[1].trim())) {
      return modelMatch[1].trim();
    }
  }

  for (const line of lines) {
    if (/\bradeon\b|\binstinct\b|\brx\s*\d+/i.test(line)) {
      const colonIdx = line.lastIndexOf(':');
      const extracted = colonIdx >= 0 ? line.slice(colonIdx + 1).trim() : line;
      if (extracted.length > 0) {
        return extracted;
      }
    }
  }

  if (lines.some((line) => /gpu\[\d+\]/i.test(line) && /amd|advanced micro devices/i.test(line))) {
    return 'AMD ROCm GPU';
  }

  return null;
}

function parseLspciOutput(stdout: string): { vendor: 'nvidia' | 'amd'; gpuName: string } | null {
  const gpuLines = stdout
    .split(/\r?\n/)
    .map((line) => line.trim())
    .filter((line) => /(?:vga|3d|display)\b.*controller\s*:/i.test(line));

  const extractName = (line: string): string => {
    const match = /controller\s*:\s*(.+)$/i.exec(line);
    return match?.[1]?.trim() || line;
  };

  const nvidiaLine = gpuLines.find((line) => /nvidia/i.test(line));
  if (nvidiaLine) {
    return { vendor: 'nvidia', gpuName: extractName(nvidiaLine) };
  }

  const amdDiscrete = gpuLines.find(
    (line) => (/\bamd\b|radeon|advanced micro devices/i.test(line)) && /\brx\s*\d+|\bnavi\b/i.test(line),
  );
  if (amdDiscrete) {
    return { vendor: 'amd', gpuName: extractName(amdDiscrete) };
  }

  const amdLine = gpuLines.find((line) => /\bamd\b|radeon|advanced micro devices/i.test(line));
  if (amdLine) {
    return { vendor: 'amd', gpuName: extractName(amdLine) };
  }

  return null;
}

/* -------------------------------------------------------------------------- */
/* Cross-Platform Hardware Auto-Detection                                     */
/* -------------------------------------------------------------------------- */

/**
 * Detect host OS/GPU hardware and resolve the matching PyTorch wheel spec, ComfyUI launch flags,
 * and runtime environment variables.
 *
 * Precedence:
 * 1. Explicit `overrideVendor` (if not `'auto'`)
 * 2. `env.FRAMEGEN_GPU_VENDOR` (if set and not `'auto'`)
 * 3. `darwin` + `arm64` -> Apple Silicon MPS (`sysctl`)
 * 4. `win32` / `linux` -> `nvidia-smi`, then `Win32_VideoController` (`win32`) or `rocm-smi`/`lspci` (`linux`)
 * 5. CPU fallback
 */
export async function detectHardwareProfile(
  options: DetectHardwareOptions = {},
): Promise<HardwareProfile> {
  const platform = options.platform ?? process.platform;
  const arch = options.arch ?? process.arch;
  const env = options.env ?? process.env;
  const execRunner = options.execRunner ?? defaultExecRunner;

  // 1. Explicit overrideVendor
  const overridePref = parseGpuVendorPreference(options.overrideVendor);
  if (overridePref !== 'auto') {
    return buildHardwareProfile({
      platform,
      arch,
      vendor: overridePref,
      detectedBy: 'override',
    });
  }

  // 2. Environment variable FRAMEGEN_GPU_VENDOR
  if (env.FRAMEGEN_GPU_VENDOR !== undefined && env.FRAMEGEN_GPU_VENDOR.trim().length > 0) {
    const envPref = parseGpuVendorPreference(env.FRAMEGEN_GPU_VENDOR);
    if (envPref !== 'auto') {
      return buildHardwareProfile({
        platform,
        arch,
        vendor: envPref,
        detectedBy: 'env',
      });
    }
  }

  // 3. Apple Silicon macOS (darwin / arm64)
  if (platform === 'darwin' && arch === 'arm64') {
    const brandRes = await safeExec(execRunner, 'sysctl', ['-n', 'machdep.cpu.brand_string'], env);
    const memRes = await safeExec(execRunner, 'sysctl', ['-n', 'hw.memsize'], env);

    const gpuName = brandRes.ok && brandRes.stdout.trim().length > 0
      ? brandRes.stdout.trim()
      : 'Apple Silicon';
    const memBytes = memRes.ok ? Number(memRes.stdout.trim()) : Number.NaN;
    const vramGb =
      Number.isFinite(memBytes) && memBytes > 0
        ? Math.round((memBytes / (1024 * 1024 * 1024)) * 10) / 10
        : undefined;

    return buildHardwareProfile({
      platform,
      arch,
      vendor: 'apple',
      detectedBy: 'macos-sysctl',
      gpuName,
      vramGb,
    });
  }

  // 4. Windows / Linux GPU probes
  if (platform === 'win32' || platform === 'linux') {
    // 4a. NVIDIA probe (works on both Windows and Linux)
    const nvidiaRes = await safeExec(
      execRunner,
      'nvidia-smi',
      ['--query-gpu=name,memory.total,driver_version', '--format=csv,noheader,nounits'],
      env,
    );
    if (nvidiaRes.ok) {
      const parsed = parseNvidiaSmiOutput(nvidiaRes.stdout);
      if (parsed) {
        return buildHardwareProfile({
          platform,
          arch,
          vendor: 'nvidia',
          detectedBy: 'nvidia-smi',
          gpuName: parsed.gpuName,
          vramGb: parsed.vramGb,
          driverVersion: parsed.driverVersion,
        });
      }
    }

    // 4b. Windows WMI VideoController probe
    if (platform === 'win32') {
      const wmiRes = await safeExec(
        execRunner,
        'powershell',
        [
          '-NoProfile',
          '-NonInteractive',
          '-Command',
          '(Get-CimInstance Win32_VideoController | Select-Object -ExpandProperty Name) -join "`n"',
        ],
        env,
      );
      if (wmiRes.ok) {
        const parsed = parseWin32VideoControllerOutput(wmiRes.stdout);
        if (parsed) {
          return buildHardwareProfile({
            platform,
            arch,
            vendor: parsed.vendor,
            detectedBy: 'win32-wmi',
            gpuName: parsed.gpuName,
            rocmArch: parsed.vendor === 'amd' ? inferRocmArchFromGpuName(parsed.gpuName) : undefined,
          });
        }
      }
    }

    // 4c. Linux rocm-smi & lspci probes
    if (platform === 'linux') {
      const rocmSmiRes = await safeExec(execRunner, 'rocm-smi', ['--showproductname'], env);
      if (rocmSmiRes.ok) {
        const gpuName = parseRocmSmiProductOutput(rocmSmiRes.stdout);
        if (gpuName) {
          return buildHardwareProfile({
            platform,
            arch,
            vendor: 'amd',
            detectedBy: 'rocm-smi',
            gpuName,
            rocmArch: inferRocmArchFromGpuName(gpuName),
          });
        }
      }

      const lspciRes = await safeExec(execRunner, 'lspci', [], env);
      if (lspciRes.ok) {
        const parsed = parseLspciOutput(lspciRes.stdout);
        if (parsed) {
          return buildHardwareProfile({
            platform,
            arch,
            vendor: parsed.vendor,
            detectedBy: 'lspci',
            gpuName: parsed.gpuName,
            rocmArch: parsed.vendor === 'amd' ? inferRocmArchFromGpuName(parsed.gpuName) : undefined,
          });
        }
      }
    }
  }

  // 5. Fallback to CPU
  return buildHardwareProfile({
    platform,
    arch,
    vendor: 'cpu',
    detectedBy: 'fallback',
    extraNotes: [
      'Set FRAMEGEN_GPU_VENDOR=nvidia|amd|apple|cpu or pass an explicit gpuVendor override if your GPU was not detected.',
    ],
  });
}
