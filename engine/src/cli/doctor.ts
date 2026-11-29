import { existsSync, statfsSync } from 'node:fs';
import os from 'node:os';
import path from 'node:path';
import {
  readStudioUserConfig,
  resolveStudioConfigPath,
  type StudioUserConfig,
} from '../core/userConfig.js';
import { detectFfmpegTools } from '../exporter/ffmpegOptional.js';
import {
  defaultExecRunner,
  discoverRealEsrganInstallation,
  discoverRifeInstallations,
  resolveToolsDir,
  type ExecRunner,
} from '../framegen/toolManager.js';
import {
  detectHardwareProfile,
  inspectInstalledWan22Models,
  probeRocmRuntime,
  resolveVideoGenRuntimePaths,
  type GpuVendorPreference,
  type HardwareProfile,
  type RocmRuntimeProbeResult,
  type Wan22ModelInspection,
} from '../videogen/index.js';
import { resolveGeminiApiKey } from '../voiceover/geminiTts.js';
import { resolveVoiceClonerBin } from '../voiceover/voiceClonerCli.js';
import { findChromiumBrowser } from './headlessExport.js';

export interface StudioDoctorOptions {
  repoRoot?: string;
  runtimeDir?: string;
  gpuVendor?: GpuVendorPreference;
  configPath?: string;
  env?: NodeJS.ProcessEnv;
  platform?: NodeJS.Platform;
  execRunner?: ExecRunner;
}

export interface DiskSpaceReport {
  targetDir: string;
  availableBytes?: number;
  availableGb?: number;
  totalGb?: number;
}

export interface StudioDoctorReport {
  ok: boolean;
  platform: NodeJS.Platform;
  arch: string;
  nodeVersion: string;
  runningUnderAgyNode: boolean;
  tooling: {
    pnpmAvailable: boolean;
    gitAvailable: boolean;
    uvAvailable: boolean;
    ffmpegAvailable: boolean;
    browserPath: string | null;
    browserAvailable: boolean;
  };
  hardware: HardwareProfile;
  /** Total system RAM detected in GiB (rounded to 1 decimal). */
  systemRamGb: number;
  /** True when the machine has < 12 GB VRAM or < 24 GB system RAM and should default to Wan 2.2 TI2V-5B low-VRAM mode. */
  recommendLowVramMode: boolean;
  paths: {
    repoRoot: string;
    configPath: string;
    runtimeDir: string;
    toolsDir: string;
    voiceClonerBinaryPath: string;
    voiceClonerSource: string;
    savedConfig: StudioUserConfig;
  };
  disk: DiskSpaceReport;
  vulkanTools: {
    nihuiRifeInstalled: boolean;
    tntwiseRifeInstalled: boolean;
    realesrganInstalled: boolean;
    rifeModelCount: number;
  };
  videoGen: {
    comfyInstalled: boolean;
    venvPythonExists: boolean;
    torchGpuReady: boolean;
    torchVersion?: string;
    gpuName?: string;
    models: {
      sharedReady: boolean;
      t2vReady: boolean;
      i2vReady: boolean;
      s2vReady: boolean;
      ti2v5bReady: boolean;
      installedBytes: number;
    };
  };
  voice: {
    voiceClonerInstalled: boolean;
    geminiApiKeyConfigured: boolean;
  };
  tiers: {
    liteReady: boolean;
    lowVram5bReady: boolean;
    standardI2vReady: boolean;
    fullCinemaReady: boolean;
  };
  nextSteps: string[];
}

async function isCommandOnPath(
  cmd: string,
  args: readonly string[],
  execRunner: ExecRunner,
  env: NodeJS.ProcessEnv,
): Promise<boolean> {
  try {
    const res = await execRunner(cmd, args, { env, timeoutMs: 5_000 });
    return res.exitCode === 0;
  } catch {
    return false;
  }
}

function measureDiskSpace(targetDir: string): DiskSpaceReport {
  let probePath = path.resolve(targetDir);
  while (!existsSync(probePath)) {
    const parent = path.dirname(probePath);
    if (parent === probePath) break;
    probePath = parent;
  }
  try {
    const stats = statfsSync(probePath);
    const availableBytes = Number(stats.bavail) * Number(stats.bsize);
    const totalBytes = Number(stats.blocks) * Number(stats.bsize);
    return {
      targetDir,
      availableBytes,
      availableGb: Number((availableBytes / 1024 ** 3).toFixed(2)),
      totalGb: Number((totalBytes / 1024 ** 3).toFixed(2)),
    };
  } catch {
    return { targetDir };
  }
}

/**
 * Single-command cross-platform preflight diagnostic for Frame-Gen Studio.
 * Reports hardware, disk free space, Vulkan tools, ComfyUI/Wan 2.2 tier readiness,
 * local voice_cloner & Gemini API key status (redacted), and exact next setup commands.
 */
export async function runStudioDoctor(
  options: StudioDoctorOptions = {},
): Promise<StudioDoctorReport> {
  const repoRoot = path.resolve(options.repoRoot ?? process.cwd());
  const env = options.env ?? process.env;
  const platform = options.platform ?? process.platform;
  const execRunner = options.execRunner ?? defaultExecRunner;

  const configPath = resolveStudioConfigPath({
    configPath: options.configPath,
    env,
    platform,
  });
  const savedConfig = readStudioUserConfig({
    configPath: options.configPath,
    env,
    platform,
  });

  const rtPaths = resolveVideoGenRuntimePaths(repoRoot, options.runtimeDir, {
    env,
    platform,
    configPath: options.configPath,
  });
  const toolsDir = resolveToolsDir({ env, platform });

  const [pnpmAvailable, gitAvailable, uvAvailable, ffmpegInfo, hardware] = await Promise.all([
    platform === 'win32'
      ? isCommandOnPath('cmd.exe', ['/c', 'pnpm', '--version'], execRunner, env)
      : isCommandOnPath('pnpm', ['--version'], execRunner, env),
    isCommandOnPath('git', ['--version'], execRunner, env),
    isCommandOnPath('uv', ['--version'], execRunner, env),
    detectFfmpegTools({ env, execRunner }),
    detectHardwareProfile({
      platform,
      overrideVendor: options.gpuVendor ?? 'auto',
      env,
      execRunner,
    }),
  ]);

  const browserPath = findChromiumBrowser({ env, platform });

  const rifeInstalls = discoverRifeInstallations({ toolsDir, env, platform });
  const nihuiRifeInstalled = rifeInstalls.some((r) => r.engine === 'nihui');
  const tntwiseRifeInstalled = rifeInstalls.some((r) => r.engine === 'tntwise');
  const rifeModelCount = new Set(rifeInstalls.flatMap((r) => Object.keys(r.models))).size;
  const esrganInstall = discoverRealEsrganInstallation({ toolsDir, env, platform });
  const realesrganInstalled = esrganInstall !== null;

  const comfyInstalled = existsSync(path.join(rtPaths.comfyDir, 'main.py'));
  const venvPythonExists = existsSync(rtPaths.venvPython);
  const torchProbe: RocmRuntimeProbeResult = venvPythonExists
    ? await probeRocmRuntime(rtPaths.runtimeDir, execRunner, { platform })
    : {
        available: false,
        pythonPath: rtPaths.venvPython,
        gpuCount: 0,
      };
  const models: Wan22ModelInspection = inspectInstalledWan22Models(rtPaths.runtimeDir);
  const allInstalled = [
    ...models.shared.installed,
    ...models.t2v.installed,
    ...models.i2v.installed,
    ...models.s2v.installed,
    ...(models.ti2v5b?.installed ?? []),
  ];
  const installedBytes = allInstalled.reduce((sum, item) => sum + item.sizeBytes, 0);
  const ti2v5bReady = Boolean(models.ti2v5bReady);

  const vcResolved = resolveVoiceClonerBin({
    repoRoot,
    runtimeDir: rtPaths.runtimeDir,
    env,
    platform,
    configPath: options.configPath,
  });

  const geminiKey = resolveGeminiApiKey({
    cwd: repoRoot,
    env,
  });
  const geminiApiKeyConfigured = geminiKey !== undefined;

  const disk = measureDiskSpace(rtPaths.runtimeDir);
  const systemRamGb = Number((os.totalmem() / 1024 ** 3).toFixed(1));
  const detectedVramGb =
    torchProbe.vramMb !== undefined
      ? torchProbe.vramMb / 1024
      : hardware.vramGb;
  const recommendLowVramMode =
    (detectedVramGb !== undefined && detectedVramGb < 12) || systemRamGb < 24;

  const liteReady =
    browserPath !== null && (tntwiseRifeInstalled || nihuiRifeInstalled) && realesrganInstalled;
  const lowVram5bReady =
    liteReady && comfyInstalled && torchProbe.available && ti2v5bReady;
  const standardI2vReady =
    liteReady && comfyInstalled && torchProbe.available && models.shared.complete && models.i2v.complete;
  const fullCinemaReady = standardI2vReady && models.t2v.complete && models.s2v.complete;

  const nextSteps: string[] = [];
  if (!tntwiseRifeInstalled || !realesrganInstalled) {
    nextSteps.push('framegen setup --engine all --with-upscaler');
  }
  if (!browserPath) {
    nextSteps.push(
      'Install Microsoft Edge or Google Chrome (or set STUDIO_BROWSER_BIN) for zero-FFmpeg WebCodecs MP4 export.',
    );
  }
  if (!comfyInstalled || !torchProbe.available || (!models.i2v.complete && !ti2v5bReady)) {
    if (!uvAvailable) {
      nextSteps.push(
        'Install uv (https://docs.astral.sh/uv/getting-started/installation/) for isolated Python 3.13 ComfyUI setup.',
      );
    }
    if (recommendLowVramMode) {
      nextSteps.push(
        `Low-VRAM / compact system detected (${detectedVramGb !== undefined ? `${detectedVramGb.toFixed(1)} GB VRAM` : 'unknown VRAM'}, ${systemRamGb} GB RAM) -> videogen setup --mode ti2v-5b --gpu auto --runtime-dir "${rtPaths.runtimeDir}" --save-config`,
      );
    } else {
      nextSteps.push(
        `videogen setup --mode i2v --gpu auto --runtime-dir "${rtPaths.runtimeDir}" --save-config`,
      );
      nextSteps.push(
        `(Optional Low-VRAM 6-8 GB GPU / fast mode) videogen setup --mode ti2v-5b --gpu auto --runtime-dir "${rtPaths.runtimeDir}" --save-config`,
      );
    }
  } else if (!recommendLowVramMode && (!models.s2v.complete || !models.t2v.complete)) {
    nextSteps.push(
      `(Optional Tier 3) videogen setup --mode all --gpu auto --runtime-dir "${rtPaths.runtimeDir}"`,
    );
  }
  if (!vcResolved.exists && !geminiApiKeyConfigured) {
    nextSteps.push(
      '(Optional voices) voice-clone setup (clones https://github.com/alif1383/voice_cloner.git into runtime) OR set GEMINI_API_KEY in .env',
    );
  }

  return {
    ok: liteReady,
    platform,
    arch: process.arch,
    nodeVersion: process.version,
    runningUnderAgyNode: env.ELECTRON_RUN_AS_NODE === '1',
    tooling: {
      pnpmAvailable,
      gitAvailable,
      uvAvailable,
      ffmpegAvailable: ffmpegInfo.ffmpegAvailable,
      browserPath,
      browserAvailable: browserPath !== null,
    },
    hardware,
    systemRamGb,
    recommendLowVramMode,
    paths: {
      repoRoot,
      configPath,
      runtimeDir: rtPaths.runtimeDir,
      toolsDir,
      voiceClonerBinaryPath: vcResolved.binaryPath,
      voiceClonerSource: vcResolved.source,
      savedConfig,
    },
    disk,
    vulkanTools: {
      nihuiRifeInstalled,
      tntwiseRifeInstalled,
      realesrganInstalled,
      rifeModelCount,
    },
    videoGen: {
      comfyInstalled,
      venvPythonExists,
      torchGpuReady: torchProbe.available,
      ...(torchProbe.torchVersion ? { torchVersion: torchProbe.torchVersion } : {}),
      ...(torchProbe.gpuName ? { gpuName: torchProbe.gpuName } : {}),
      models: {
        sharedReady: models.shared.complete,
        t2vReady: models.t2v.complete,
        i2vReady: models.i2v.complete,
        s2vReady: models.s2v.complete,
        ti2v5bReady,
        installedBytes,
      },
    },
    voice: {
      voiceClonerInstalled: vcResolved.exists,
      geminiApiKeyConfigured,
    },
    tiers: {
      liteReady,
      lowVram5bReady,
      standardI2vReady,
      fullCinemaReady,
    },
    nextSteps,
  };
}
