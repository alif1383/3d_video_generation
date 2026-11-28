import { spawn, type ChildProcess } from 'node:child_process';
import { existsSync } from 'node:fs';
import { mkdir, rm } from 'node:fs/promises';
import os from 'node:os';
import path from 'node:path';
import type { ExportFps, ExportResolution } from '../core/types.js';
import {
  inspectMp4File,
  type Mp4ContainerInspection,
} from '../exporter/ffmpegOptional.js';
import {
  clampExportFps,
  EXPORT_RESOLUTION_SPECS,
  resolveExportResolution,
  sanitizeExportFilename,
} from '../exporter/webCodecsMp4.js';
import {
  createStudioApiMiddleware,
  startStudioHttpServer,
  type SavedExportEvent,
} from './server.js';

/* -------------------------------------------------------------------------- */
/* Types                                                                      */
/* -------------------------------------------------------------------------- */

export interface BrowserDiscoveryOptions {
  browserBin?: string;
  env?: NodeJS.ProcessEnv;
  platform?: NodeJS.Platform;
  existsFn?: (filePath: string) => boolean;
}

export interface HeadlessExportOptions {
  /** Repository root containing `projects/` and optionally `dist/`. */
  repoRoot: string;
  /** Project directory ID (e.g. `'vice-sunset-chase'`). */
  project: string;
  /** Optional single shot ID filter (forwarded as `?shot=<id>`). */
  shot?: string;
  /** Target export resolution (`'720p'` | `'1080p'`, default: `'1080p'`). */
  resolution?: ExportResolution;
  /** Target export frame rate (`20 | 24 | 30 | 60`, default: `30`). */
  fps?: ExportFps;
  /** Optional explicit export filename (passed as `export_name`). */
  exportName?: string;
  /** Optional explicit destination file path on disk (overrides `exports/<exportName>`). */
  outPath?: string;
  /** Optional single variant ID override (e.g. `'rife-v4.26_m3'`). */
  variant?: string;
  /** Optional 2x2 quad comparison variant IDs (up to 4). */
  quad?: readonly string[];
  /** Optional view mode override (`'single' | 'quad' | 'ab'`). */
  mode?: 'single' | 'quad' | 'ab';
  /** Optional contact-sheet source FPS override (e.g. `5` for benchmark sweeps). */
  sourceFps?: number;
  /** Optional contact-sheet loop count override (e.g. `2`). */
  loopCount?: number;
  /** Filter timeline to benchmark contact-sheet shots only. */
  benchmarkOnly?: boolean;
  /** Optional live theme override (e.g. `'gta-vice'`, `'cinema-clean'`). */
  theme?: string;
  /** Optional CAS sharpening strength override in `[0, 1]`. */
  cas?: number;
  /** Optional HUD visibility override (`true` = `1`, `false` = `0`). */
  hud?: boolean;
  /** Explicit Chromium/Edge executable path override. */
  browserBin?: string;
  /** Maximum export wait timeout in milliseconds (default: 180_000). */
  timeoutMs?: number;
  /** Prefer Vite middleware server even if `dist/index.html` exists. */
  preferVite?: boolean;
  /** Optional progress/log callback. */
  onLog?: (message: string) => void;
  /** Optional abort signal. */
  signal?: AbortSignal;
}

export interface HeadlessExportResult {
  savedPath: string;
  sizeBytes: number;
  containerValid: boolean;
  container: Mp4ContainerInspection;
  filename: string;
  browserPath: string;
  url: string;
  durationMs: number;
}

/* -------------------------------------------------------------------------- */
/* Browser Discovery (Edge / Chrome / Env Override)                           */
/* -------------------------------------------------------------------------- */

function candidatePathsForPlatform(
  platform: NodeJS.Platform,
  env: NodeJS.ProcessEnv,
): string[] {
  const candidates: string[] = [];

  if (platform === 'win32') {
    const programFiles = env.ProgramFiles || 'C:\\Program Files';
    const programFilesX86 = env['ProgramFiles(x86)'] || 'C:\\Program Files (x86)';
    const localAppData = env.LOCALAPPDATA || '';

    candidates.push(
      path.join(programFilesX86, 'Microsoft', 'Edge', 'Application', 'msedge.exe'),
      path.join(programFiles, 'Microsoft', 'Edge', 'Application', 'msedge.exe'),
    );
    if (localAppData) {
      candidates.push(
        path.join(localAppData, 'Microsoft', 'Edge', 'Application', 'msedge.exe'),
      );
    }
    candidates.push(
      path.join(programFiles, 'Google', 'Chrome', 'Application', 'chrome.exe'),
      path.join(programFilesX86, 'Google', 'Chrome', 'Application', 'chrome.exe'),
    );
    if (localAppData) {
      candidates.push(
        path.join(localAppData, 'Google', 'Chrome', 'Application', 'chrome.exe'),
      );
    }

    const pathVar = env.PATH || env.Path || '';
    for (const dir of pathVar.split(';')) {
      const trimmed = dir.trim();
      if (!trimmed) continue;
      candidates.push(path.join(trimmed, 'msedge.exe'));
      candidates.push(path.join(trimmed, 'chrome.exe'));
    }
  } else if (platform === 'darwin') {
    candidates.push(
      '/Applications/Microsoft Edge.app/Contents/MacOS/Microsoft Edge',
      '/Applications/Google Chrome.app/Contents/MacOS/Google Chrome',
      '/Applications/Chromium.app/Contents/MacOS/Chromium',
    );
  } else {
    const pathVar = env.PATH || '';
    for (const dir of pathVar.split(':')) {
      const trimmed = dir.trim();
      if (!trimmed) continue;
      candidates.push(
        path.join(trimmed, 'microsoft-edge'),
        path.join(trimmed, 'google-chrome'),
        path.join(trimmed, 'chromium'),
        path.join(trimmed, 'chromium-browser'),
      );
    }
    candidates.push(
      '/usr/bin/microsoft-edge',
      '/usr/bin/google-chrome',
      '/usr/bin/chromium',
      '/usr/bin/chromium-browser',
    );
  }

  return candidates;
}

/**
 * Locate a Chromium-based browser (Edge or Chrome) suitable for `--headless=new`
 * WebCodecs MP4 export. Checks `browserBin`, `FRAMEGEN_BROWSER_BIN`, standard
 * installation directories, and `PATH`.
 */
export function findChromiumBrowser(options: BrowserDiscoveryOptions = {}): string | null {
  const env = options.env ?? process.env;
  const platform = options.platform ?? process.platform;
  const checkExists = options.existsFn ?? existsSync;

  const explicit = options.browserBin?.trim() || env.FRAMEGEN_BROWSER_BIN?.trim();
  if (explicit) {
    return checkExists(explicit) ? explicit : null;
  }

  const seen = new Set<string>();
  for (const candidate of candidatePathsForPlatform(platform, env)) {
    const key = platform === 'win32' ? candidate.toLowerCase() : candidate;
    if (seen.has(key)) continue;
    seen.add(key);
    if (checkExists(candidate)) {
      return candidate;
    }
  }

  return null;
}

/* -------------------------------------------------------------------------- */
/* URL & CLI Argument Builders                                                */
/* -------------------------------------------------------------------------- */

export function buildHeadlessExportUrl(
  baseUrl: string,
  options: Omit<HeadlessExportOptions, 'repoRoot'>,
): string {
  const resolution = resolveExportResolution(options.resolution ?? '1080p');
  const fps = clampExportFps(options.fps ?? 30, 30);
  const rawName =
    options.exportName ??
    (options.outPath ? path.basename(options.outPath) : `${options.project}-${resolution}-${fps}fps.mp4`);
  const exportName = sanitizeExportFilename(rawName, '.mp4');

  const url = new URL('/', baseUrl);
  url.searchParams.set('project', options.project);
  url.searchParams.set('auto_export', '1');
  url.searchParams.set('resolution', resolution);
  url.searchParams.set('fps', String(fps));
  url.searchParams.set('export_name', exportName);

  if (options.shot) {
    url.searchParams.set('shot', options.shot);
  }
  if (options.variant) {
    url.searchParams.set('variant', options.variant);
  }
  if (options.quad && options.quad.length > 0) {
    url.searchParams.set('quad', options.quad.join(','));
    url.searchParams.set('mode', options.mode ?? 'quad');
  } else if (options.mode) {
    url.searchParams.set('mode', options.mode);
  }
  if (options.sourceFps !== undefined && Number.isFinite(options.sourceFps) && options.sourceFps > 0) {
    url.searchParams.set('source_fps', String(options.sourceFps));
  }
  if (options.loopCount !== undefined && Number.isFinite(options.loopCount) && options.loopCount > 0) {
    url.searchParams.set('loop', String(options.loopCount));
  }
  if (options.benchmarkOnly) {
    url.searchParams.set('benchmark_only', '1');
  }
  if (options.theme) {
    url.searchParams.set('theme', options.theme);
  }
  if (options.cas !== undefined && Number.isFinite(options.cas)) {
    url.searchParams.set('cas', String(Math.max(0, Math.min(1, options.cas))));
  }
  if (options.hud !== undefined) {
    url.searchParams.set('hud', options.hud ? '1' : '0');
  }

  return url.toString();
}

export function buildHeadlessBrowserArgs(
  targetUrl: string,
  userDataDir: string,
  resolution: ExportResolution = '1080p',
): string[] {
  const spec = EXPORT_RESOLUTION_SPECS[resolution];
  return [
    '--headless=new',
    `--user-data-dir=${userDataDir}`,
    '--no-first-run',
    '--no-default-browser-check',
    '--disable-background-timer-throttling',
    '--disable-renderer-backgrounding',
    '--disable-backgrounding-occluded-windows',
    '--autoplay-policy=no-user-gesture-required',
    '--mute-audio',
    '--disable-extensions',
    '--disable-sync',
    `--window-size=${spec.width},${spec.height}`,
    targetUrl,
  ];
}

/* -------------------------------------------------------------------------- */
/* Ephemeral Server Boot (dist/ or Vite Middleware Fallback)                  */
/* -------------------------------------------------------------------------- */

interface EphemeralServerHandle {
  url: string;
  close(): Promise<void>;
}

async function bootEphemeralExportServer(
  repoRoot: string,
  params: {
    overrideOutPath?: string;
    preferVite?: boolean;
    onExportSaved: (event: SavedExportEvent) => void;
    onExportError: (message: string) => void;
  },
): Promise<EphemeralServerHandle> {
  const absRoot = path.resolve(repoRoot);
  const distIndex = path.join(absRoot, 'dist', 'index.html');

  if (!params.preferVite && existsSync(distIndex)) {
    const handle = await startStudioHttpServer(absRoot, {
      host: '127.0.0.1',
      port: 0,
      overrideOutPath: params.overrideOutPath,
      onExportSaved: params.onExportSaved,
      onExportError: params.onExportError,
    });
    return {
      url: handle.url,
      close: () => handle.close(),
    };
  }

  // Fallback to ephemeral Vite server with custom Studio API middleware
  const { createServer } = await import('vite');
  const middleware = createStudioApiMiddleware(absRoot, {
    overrideOutPath: params.overrideOutPath,
    onExportSaved: params.onExportSaved,
    onExportError: params.onExportError,
  });

  const viteServer = await createServer({
    root: absRoot,
    configFile: false,
    logLevel: 'silent',
    server: {
      host: '127.0.0.1',
      port: 0,
      strictPort: false,
    },
    plugins: [
      {
        name: 'frame-gen-headless-export-api',
        configureServer(server) {
          server.middlewares.use(middleware);
        },
      },
    ],
  });

  await viteServer.listen();
  const address = viteServer.httpServer?.address();
  const port = typeof address === 'object' && address !== null ? address.port : 5173;
  return {
    url: `http://127.0.0.1:${port}`,
    close: () => viteServer.close(),
  };
}

async function terminateProcessTree(child: ChildProcess): Promise<void> {
  if (child.exitCode !== null || child.killed) {
    return;
  }

  if (process.platform === 'win32' && child.pid) {
    await new Promise<void>((resolve) => {
      const killer = spawn('taskkill', ['/pid', String(child.pid), '/t', '/f'], {
        windowsHide: true,
        stdio: 'ignore',
      });
      killer.on('close', () => resolve());
      killer.on('error', () => {
        try {
          child.kill('SIGKILL');
        } catch {
          // Ignore
        }
        resolve();
      });
    });
    return;
  }

  try {
    child.kill('SIGTERM');
  } catch {
    // Ignore
  }
}

/* -------------------------------------------------------------------------- */
/* Headless Export Orchestrator                                               */
/* -------------------------------------------------------------------------- */

/**
 * Boot an ephemeral Studio server, launch headless Edge/Chrome to render and
 * encode the requested project/variant/quad view via WebCodecs MP4, wait for
 * `/api/save-export` (or fail fast on `/api/export-error`), clean up temporary
 * profile files, and validate the resulting MP4 container.
 */
export async function runHeadlessBrowserExport(
  options: HeadlessExportOptions,
): Promise<HeadlessExportResult> {
  const startMs = performance.now();
  const resolution = resolveExportResolution(options.resolution ?? '1080p');
  const fps = clampExportFps(options.fps ?? 30, 30);
  const timeoutMs = options.timeoutMs ?? 180_000;

  const browserPath = findChromiumBrowser({ browserBin: options.browserBin });
  if (!browserPath) {
    throw new Error(
      'Unable to find Microsoft Edge or Google Chrome for headless export. ' +
        'Install Edge/Chrome or set FRAMEGEN_BROWSER_BIN to the browser executable path.',
    );
  }

  let resolveSaved!: (event: SavedExportEvent) => void;
  let rejectExport!: (err: Error) => void;
  let settled = false;

  const exportOutcome = new Promise<SavedExportEvent>((resolve, reject) => {
    resolveSaved = (ev) => {
      if (settled) return;
      settled = true;
      resolve(ev);
    };
    rejectExport = (err) => {
      if (settled) return;
      settled = true;
      reject(err);
    };
  });

  const serverHandle = await bootEphemeralExportServer(options.repoRoot, {
    overrideOutPath: options.outPath,
    preferVite: options.preferVite,
    onExportSaved: (ev) => resolveSaved(ev),
    onExportError: (msg) => rejectExport(new Error(`Headless Studio UI reported export error: ${msg}`)),
  });

  const targetUrl = buildHeadlessExportUrl(serverHandle.url, {
    ...options,
    resolution,
    fps,
  });

  const userDataDir = path.join(
    os.tmpdir(),
    `frame-gen-headless-${Date.now()}-${Math.random().toString(16).slice(2)}`,
  );
  await mkdir(userDataDir, { recursive: true });

  const browserArgs = buildHeadlessBrowserArgs(targetUrl, userDataDir, resolution);
  options.onLog?.(`Launching headless browser: ${path.basename(browserPath)} -> ${targetUrl}`);

  let child: ChildProcess | null = null;
  let timeoutHandle: ReturnType<typeof setTimeout> | undefined;

  const onAbort = () => {
    rejectExport(new Error('Headless MP4 export aborted by caller.'));
  };
  if (options.signal) {
    if (options.signal.aborted) {
      await serverHandle.close().catch(() => {});
      await rm(userDataDir, { recursive: true, force: true }).catch(() => {});
      throw new Error('Headless MP4 export aborted before start.');
    }
    options.signal.addEventListener('abort', onAbort, { once: true });
  }

  try {
    const stderrChunks: string[] = [];
    child = spawn(browserPath, browserArgs, {
      windowsHide: true,
      stdio: ['ignore', 'pipe', 'pipe'],
    });

    child.stderr?.on('data', (chunk: Buffer) => {
      const text = chunk.toString('utf8');
      stderrChunks.push(text);
    });

    child.on('error', (err) => {
      rejectExport(new Error(`Failed to spawn headless browser "${browserPath}": ${err.message}`));
    });

    child.on('exit', (code, signal) => {
      // Allow brief grace window in case /api/save-export completed just before exit
      setTimeout(() => {
        if (!settled) {
          const tail = stderrChunks.join('').trim().slice(-600);
          rejectExport(
            new Error(
              `Headless browser exited prematurely (code=${String(code)}, signal=${String(signal)}) before completing export.` +
                (tail ? `\nBrowser stderr: ${tail}` : ''),
            ),
          );
        }
      }, 400);
    });

    timeoutHandle = setTimeout(() => {
      rejectExport(new Error(`Headless MP4 export timed out after ${timeoutMs}ms (${targetUrl}).`));
    }, timeoutMs);

    const saved = await exportOutcome;
    const container = await inspectMp4File(saved.savedPath);

    return {
      savedPath: saved.savedPath,
      sizeBytes: saved.sizeBytes,
      containerValid: container.valid,
      container,
      filename: saved.filename,
      browserPath,
      url: targetUrl,
      durationMs: Math.max(0, performance.now() - startMs),
    };
  } finally {
    if (timeoutHandle !== undefined) {
      clearTimeout(timeoutHandle);
    }
    if (options.signal) {
      options.signal.removeEventListener('abort', onAbort);
    }
    if (child) {
      await terminateProcessTree(child);
    }
    await serverHandle.close().catch(() => {});
    await rm(userDataDir, {
      recursive: true,
      force: true,
      maxRetries: 5,
      retryDelay: 200,
    }).catch(() => {});
  }
}
