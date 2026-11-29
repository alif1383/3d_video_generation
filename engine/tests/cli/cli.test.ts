import { existsSync } from 'node:fs';
import { mkdir, mkdtemp, readFile, rm, writeFile } from 'node:fs/promises';
import http from 'node:http';
import os from 'node:os';
import path from 'node:path';
import { fileURLToPath } from 'node:url';
import sharp from 'sharp';
import { afterEach, describe, expect, it } from 'vitest';
import type {
  HeroImageClientFactory,
  HeroStageInteractionRequest,
} from '../../src/character/index.js';
import {
  buildHeadlessBrowserArgs,
  buildHeadlessExportUrl,
  findChromiumBrowser,
  type HeadlessExportOptions,
} from '../../src/cli/headlessExport.js';
import {
  formatCliHelp,
  initProjectScaffold,
  parseCliArgs,
  parseHeroRefSpec,
  parseSpeakerRefSpec,
  runCli,
} from '../../src/cli/index.js';
import { renderProjectFrame } from '../../src/compositor/renderer.js';
import { getTheme } from '../../src/themes/index.js';
import type { ExecRunner } from '../../src/framegen/index.js';
import {
  hasPathTraversalAttempt,
  startStudioHttpServer,
  type SavedExportEvent,
  type StudioHttpServerHandle,
} from '../../src/cli/server.js';
import {
  computeShotDurationSec,
  validateProjectManifest,
} from '../../src/core/schema.js';
import type {
  FrameSequenceShot,
  VideoGenBackend,
  VideoGenRunOptions,
} from '../../src/core/types.js';
import type { FrameGenSweepOptions } from '../../src/framegen/index.js';
import {
  buildRuntimeEnv,
  inspectInstalledWan22Models,
  resolveVideoGenRuntimePaths,
  VIDEOGEN_PROMPT_PRESETS,
  WAN22_MODEL_CATALOG,
} from '../../src/videogen/index.js';
import {
  buildSilentWav,
  isRiffWav,
  parseWavMetadata,
  type CreateVoiceApiRequest,
  type GeminiVoicesClientFactory,
  type ListVoicesApiParams,
} from '../../src/voiceover/index.js';

/* -------------------------------------------------------------------------- */
/* Raw HTTP Helper (Sends Un-Normalized Paths to Test Real Traversal Guards)  */
/* -------------------------------------------------------------------------- */

interface RawHttpResponse {
  statusCode: number;
  headers: http.IncomingHttpHeaders;
  body: Buffer;
  text: string;
}

function sendRawHttpRequest(options: {
  port: number;
  method?: string;
  rawPath: string;
  headers?: Record<string, string>;
  body?: Buffer | string;
}): Promise<RawHttpResponse> {
  return new Promise((resolve, reject) => {
    const req = http.request(
      {
        hostname: '127.0.0.1',
        port: options.port,
        method: options.method ?? 'GET',
        path: options.rawPath,
        headers: options.headers,
      },
      (res) => {
        const chunks: Buffer[] = [];
        res.on('data', (c: Buffer) => chunks.push(c));
        res.on('end', () => {
          const body = Buffer.concat(chunks);
          resolve({
            statusCode: res.statusCode ?? 0,
            headers: res.headers,
            body,
            text: body.toString('utf8'),
          });
        });
      },
    );
    req.on('error', reject);
    if (options.body !== undefined) {
      req.write(options.body);
    }
    req.end();
  });
}

const cleanupDirs: string[] = [];
const activeServers: StudioHttpServerHandle[] = [];

afterEach(async () => {
  while (activeServers.length > 0) {
    const srv = activeServers.pop()!;
    await srv.close().catch(() => {});
  }
  while (cleanupDirs.length > 0) {
    const dir = cleanupDirs.pop()!;
    await rm(dir, { recursive: true, force: true }).catch(() => {});
  }
});

/* -------------------------------------------------------------------------- */
/* CLI Argument Parser Tests                                                  */
/* -------------------------------------------------------------------------- */

describe('Unified CLI argument parser (parseCliArgs)', () => {
  it('parses help and empty args', () => {
    expect(parseCliArgs([])).toEqual({ command: 'help', topic: undefined });
    expect(parseCliArgs(['--help'])).toEqual({ command: 'help', topic: undefined });
    expect(parseCliArgs(['framegen', '--help'])).toEqual({ command: 'help', topic: 'framegen' });
  });

  it('parses framegen setup and validates --engine', () => {
    expect(parseCliArgs(['framegen', 'setup', '--engine', 'all', '--with-upscaler'])).toEqual({
      command: 'framegen-setup',
      engine: 'all',
      withUpscaler: true,
      force: false,
    });
    expect(parseCliArgs(['framegen', 'setup', '--engine=tntwise', '--force'])).toEqual({
      command: 'framegen-setup',
      engine: 'tntwise',
      withUpscaler: false,
      force: true,
    });
    expect(() => parseCliArgs(['framegen', 'setup', '--engine', 'invalid'])).toThrow(/engine/i);
  });

  it('parses slice in both --project and --sheet modes', () => {
    expect(
      parseCliArgs(['slice', '--project', 'vice-sunset-chase', '--no-stabilize', '--no-color-match']),
    ).toMatchObject({
      command: 'slice',
      project: 'vice-sunset-chase',
      stabilize: false,
      colorMatch: false,
    });

    expect(
      parseCliArgs(['slice', '--sheet', 'assets/chase.jpg', '--cols', '4', '--rows', '3', '--out', 'tmp/kf']),
    ).toMatchObject({
      command: 'slice',
      sheet: 'assets/chase.jpg',
      cols: 4,
      rows: 3,
      out: 'tmp/kf',
      stabilize: true,
      colorMatch: true,
    });

    expect(() => parseCliArgs(['slice'])).toThrow(/specify either/i);
    expect(() => parseCliArgs(['slice', '--project', 'a', '--sheet', 'b.jpg'])).toThrow(/not both/i);
    expect(() => parseCliArgs(['slice', '--sheet', 'a.jpg', '--cols', '3'])).toThrow(/--out/i);
  });

  it('parses framegen run with 2/4 and 2x/4x upscale flags', () => {
    const parsed = parseCliArgs([
      'framegen',
      'run',
      '--project',
      'vice-sunset-chase',
      '--shot',
      'bridge-chase',
      '--model',
      'rife-v4.26',
      '--inbetweens',
      '0,1,2,3,5',
      '--source-fps',
      '5',
      '--upscale',
      '2x',
      '--upscale-stage',
      'pre',
      '--uhd',
      '--tta',
    ]);

    expect(parsed).toEqual({
      command: 'framegen-run',
      project: 'vice-sunset-chase',
      shot: 'bridge-chase',
      model: 'rife-v4.26',
      inbetweens: [0, 1, 2, 3, 5],
      sourceFps: 5,
      upscale: 2,
      upscaleStage: 'pre',
      upscaleModel: undefined,
      uhd: true,
      tta: true,
      gpuId: 0,
    });

    expect(() =>
      parseCliArgs([
        'framegen',
        'run',
        '--project',
        'p',
        '--model',
        'rife-v4.6',
        '--inbetweens',
        '3',
        '--upscale',
        '3',
      ]),
    ).toThrow(/upscale/i);
  });

  it('parses sweep with models, inbetweens, quad, and export-fps', () => {
    const parsed = parseCliArgs([
      'sweep',
      '--project',
      'vice-sunset-chase',
      '--models',
      'rife-v4.6,rife-v4.26',
      '--inbetweens',
      '0,1,2,3,5',
      '--source-fps',
      '5',
      '--loop',
      '2',
      '--upscale',
      '2',
      '--upscale-stage',
      'post',
      '--export-quad',
      '--export-fps',
      '20,30',
      '--resolution',
      '720p',
    ]);

    expect(parsed).toMatchObject({
      command: 'sweep',
      project: 'vice-sunset-chase',
      models: ['rife-v4.6', 'rife-v4.26'],
      inbetweens: [0, 1, 2, 3, 5],
      sourceFps: 5,
      loopCount: 2,
      upscale: 2,
      upscaleStage: 'post',
      exportQuad: true,
      exportFps: [20, 30],
      resolution: '720p',
    });
  });

  it('parses voiceover and strictly rejects deprecated non-3.8 TTS models', () => {
    expect(
      parseCliArgs([
        'voiceover',
        '--project',
        'vice-sunset-chase',
        '--model',
        'gemini-3.8-flash-lite-tts',
        '--write-manifest',
      ]),
    ).toMatchObject({
      command: 'voiceover',
      project: 'vice-sunset-chase',
      model: 'gemini-3.8-flash-lite-tts',
      writeManifest: true,
    });

    expect(() =>
      parseCliArgs(['voiceover', '--project', 'p', '--model', 'gemini-2.5-flash-tts']),
    ).toThrow(/Gemini 3\.8 TTS/i);
  });

  it('parses export flags including quad, theme, cas, hud, and encoder', () => {
    const parsed = parseCliArgs([
      'export',
      '--project',
      'vice-sunset-chase',
      '--variant',
      'rife-v4.26_m3',
      '--fps',
      '20',
      '--resolution',
      '720p',
      '--quad',
      'v1,v2,v3,v4',
      '--source-fps',
      '5',
      '--loop',
      '2',
      '--theme',
      'cinema-clean',
      '--cas',
      '0.4',
      '--no-hud',
      '--out',
      'exports/custom.mp4',
      '--encoder',
      'ffmpeg',
    ]);

    expect(parsed).toMatchObject({
      command: 'export',
      project: 'vice-sunset-chase',
      variant: 'rife-v4.26_m3',
      fps: 20,
      resolution: '720p',
      quad: ['v1', 'v2', 'v3', 'v4'],
      sourceFps: 5,
      loopCount: 2,
      theme: 'cinema-clean',
      cas: 0.4,
      hud: false,
      out: 'exports/custom.mp4',
      encoder: 'ffmpeg',
    });

    expect(parseCliArgs(['export', '--project', 'p', '--hud', '0'])).toMatchObject({
      command: 'export',
      hud: false,
    });
    expect(parseCliArgs(['export', '--project', 'p', '--hud', 'false'])).toMatchObject({
      command: 'export',
      hud: false,
    });
    expect(parseCliArgs(['export', '--project', 'p', '--hud=0'])).toMatchObject({
      command: 'export',
      hud: false,
    });
    expect(parseCliArgs(['export', '--project', 'p', '--hud', '1'])).toMatchObject({
      command: 'export',
      hud: true,
    });
    expect(parseCliArgs(['export', '--project', 'p', '--hud'])).toMatchObject({
      command: 'export',
      hud: true,
    });

    expect(() => parseCliArgs(['export', '--project', 'p', '--fps', '25'])).toThrow(/FPS/i);
    expect(() => parseCliArgs(['export', '--project', 'p', '--cas', '1.5'])).toThrow(/cas/i);
    expect(() => parseCliArgs(['export', '--project', 'p', '--quad', 'a,b,c,d,e'])).toThrow(/quad/i);
    expect(() => parseCliArgs(['export', '--project', 'p', '--encoder', 'nvenc'])).toThrow(/encoder/i);
  });

  it('parses init-project and dev commands', () => {
    expect(
      parseCliArgs([
        'init-project',
        'neon-drift',
        '--theme',
        'cyberpunk-hud',
        '--sheet',
        'my-sheet.png',
        '--cols',
        '4',
        '--rows',
        '3',
        '--source-fps',
        '6',
      ]),
    ).toMatchObject({
      command: 'init-project',
      name: 'neon-drift',
      theme: 'cyberpunk-hud',
      sheet: 'my-sheet.png',
      cols: 4,
      rows: 3,
      sourceFps: 6,
    });

    expect(() =>
      parseCliArgs(['init-project', '../bad', '--theme', 'gta-vice', '--sheet', 'a.png']),
    ).toThrow(/invalid project name/i);

    expect(() =>
      parseCliArgs(['init-project', 'good', '--theme', 'unknown-theme', '--sheet', 'a.png']),
    ).toThrow(/unknown theme/i);

    expect(parseCliArgs(['dev', '--port', '5179', '--project', 'vice-sunset-chase'])).toEqual({
      command: 'dev',
      port: 5179,
      host: '127.0.0.1',
      project: 'vice-sunset-chase',
    });
  });
});

/* -------------------------------------------------------------------------- */
/* init-project Scaffolding & Manifest Validation Tests                       */
/* -------------------------------------------------------------------------- */

describe('init-project scaffolding', () => {
  it('scaffolds a schema-valid project directory and copies the contact sheet', async () => {
    const tmpRepo = await mkdtemp(path.join(os.tmpdir(), 'frame-gen-init-test-'));
    cleanupDirs.push(tmpRepo);

    const srcSheet = path.join(tmpRepo, 'input-grid.png');
    await writeFile(srcSheet, new Uint8Array([137, 80, 78, 71, 13, 10, 26, 10]));

    const logs: string[] = [];
    const exitCode = await runCli(
      [
        'init-project',
        'tokyo-rush',
        '--theme',
        'anime-action',
        '--sheet',
        srcSheet,
        '--cols',
        '4',
        '--rows',
        '3',
        '--source-fps',
        '6',
      ],
      { repoRoot: tmpRepo, log: (l) => logs.push(l) },
    );

    expect(exitCode).toBe(0);

    const manifestPath = path.join(tmpRepo, 'projects', 'tokyo-rush', 'project.json');
    const copiedSheet = path.join(tmpRepo, 'projects', 'tokyo-rush', 'assets', 'input-grid.png');
    expect(existsSync(manifestPath)).toBe(true);
    expect(existsSync(copiedSheet)).toBe(true);

    const manifestJson = JSON.parse(await readFile(manifestPath, 'utf8'));
    const validation = validateProjectManifest(manifestJson);
    expect(validation.valid).toBe(true);
    expect(validation.errors).toEqual([]);
    expect(manifestJson.id).toBe('tokyo-rush');
    expect(manifestJson.theme).toBe('anime-action');
    expect(manifestJson.shots.some((s: { type: string }) => s.type === 'contact_sheet')).toBe(true);

    // Direct helper check for cinema-clean theme
    const second = await initProjectScaffold({
      repoRoot: tmpRepo,
      name: 'minimal-reel',
      theme: 'cinema-clean',
      sheet: srcSheet,
      cols: 3,
      rows: 3,
      sourceFps: 5,
    });
    expect(validateProjectManifest(second.manifest).valid).toBe(true);
  });
});

/* -------------------------------------------------------------------------- */
/* Headless Export URL & Browser Discovery Unit Tests                         */
/* -------------------------------------------------------------------------- */

describe('Headless browser discovery and URL builder', () => {
  it('discovers Edge/Chrome and honors FRAMEGEN_BROWSER_BIN override', () => {
    const envPath = 'C:\\Custom\\msedge.exe';
    expect(
      findChromiumBrowser({
        env: { FRAMEGEN_BROWSER_BIN: envPath },
        platform: 'win32',
        existsFn: (p) => p === envPath,
      }),
    ).toBe(envPath);

    const stdEdge = 'C:\\Program Files (x86)\\Microsoft\\Edge\\Application\\msedge.exe';
    expect(
      findChromiumBrowser({
        env: { 'ProgramFiles(x86)': 'C:\\Program Files (x86)' },
        platform: 'win32',
        existsFn: (p) => p === stdEdge,
      }),
    ).toBe(stdEdge);

    expect(
      findChromiumBrowser({
        env: {},
        platform: 'win32',
        existsFn: () => false,
      }),
    ).toBeNull();
  });

  it('builds complete headless export URL and Chromium flags', () => {
    const url = buildHeadlessExportUrl('http://127.0.0.1:43210', {
      project: 'vice-sunset-chase',
      shot: 'bridge-chase-cinematic',
      resolution: '720p',
      fps: 30,
      quad: ['rife-v4.6_m3', 'rife-v4.26_m3', 'rife-v4.6_m5', 'rife-v4.26_m5'],
      sourceFps: 5,
      loopCount: 2,
      benchmarkOnly: true,
      theme: 'gta-vice',
      cas: 0.35,
      hud: false,
      exportName: 'quad-compare.mp4',
    });

    const parsed = new URL(url);
    expect(parsed.searchParams.get('project')).toBe('vice-sunset-chase');
    expect(parsed.searchParams.get('shot')).toBe('bridge-chase-cinematic');
    expect(parsed.searchParams.get('auto_export')).toBe('1');
    expect(parsed.searchParams.get('resolution')).toBe('720p');
    expect(parsed.searchParams.get('fps')).toBe('30');
    expect(parsed.searchParams.get('quad')).toBe(
      'rife-v4.6_m3,rife-v4.26_m3,rife-v4.6_m5,rife-v4.26_m5',
    );
    expect(parsed.searchParams.get('mode')).toBe('quad');
    expect(parsed.searchParams.get('source_fps')).toBe('5');
    expect(parsed.searchParams.get('loop')).toBe('2');
    expect(parsed.searchParams.get('benchmark_only')).toBe('1');
    expect(parsed.searchParams.get('theme')).toBe('gta-vice');
    expect(parsed.searchParams.get('cas')).toBe('0.35');
    expect(parsed.searchParams.get('hud')).toBe('0');
    expect(parsed.searchParams.get('export_name')).toBe('quad-compare.mp4');

    const args = buildHeadlessBrowserArgs(url, 'C:\\tmp\\profile', '720p');
    expect(args).toContain('--headless=new');
    expect(args).toContain('--window-size=1280,720');
    expect(args[args.length - 1]).toBe(url);
  });
});

/* -------------------------------------------------------------------------- */
/* Ephemeral Studio HTTP Server Routes & Path-Traversal Security Tests        */
/* -------------------------------------------------------------------------- */

describe('Studio HTTP server API routes and path-traversal security', () => {
  it('detects raw and encoded path traversal attempts', () => {
    expect(hasPathTraversalAttempt('/projects/../secret.txt')).toBe(true);
    expect(hasPathTraversalAttempt('/projects/%2e%2e/secret.txt')).toBe(true);
    expect(hasPathTraversalAttempt('/projects/a/%2E%2E%2F%2E%2E/secret.txt')).toBe(true);
    expect(hasPathTraversalAttempt('/projects/a\\..\\secret.txt')).toBe(true);
    expect(hasPathTraversalAttempt('/projects/demo/.framegen/index.json')).toBe(false);
  });

  it('serves /api/projects, /api/framegen, /api/save-export, /api/export-error, static assets, and blocks ../ with 403', async () => {
    const tmpRepo = await mkdtemp(path.join(os.tmpdir(), 'frame-gen-srv-test-'));
    cleanupDirs.push(tmpRepo);

    // Secret file outside projects/ that traversal attempts must NEVER reach
    await writeFile(path.join(tmpRepo, 'secret.txt'), 'TOP_SECRET_DO_NOT_LEAK', 'utf8');

    // Seed project + .framegen/index.json + built dist/index.html
    const projDir = path.join(tmpRepo, 'projects', 'demo-chase');
    await mkdir(path.join(projDir, '.framegen'), { recursive: true });
    await mkdir(path.join(projDir, 'assets'), { recursive: true });
    await mkdir(path.join(tmpRepo, 'dist'), { recursive: true });

    await writeFile(
      path.join(projDir, 'project.json'),
      JSON.stringify({
        version: 1,
        id: 'demo-chase',
        title: 'Demo Chase',
        theme: 'gta-vice',
        width: 1280,
        height: 720,
        fps: 30,
        shots: [{ id: 's1', type: 'title_card', durationSec: 1, title: 'Hi' }],
      }),
      'utf8',
    );
    await writeFile(path.join(projDir, 'assets', 'clip.txt'), '0123456789', 'utf8');
    await writeFile(
      path.join(projDir, '.framegen', 'index.json'),
      JSON.stringify({
        version: 1,
        projectId: 'demo-chase',
        updatedAt: '2026-01-01T00:00:00.000Z',
        gpuName: 'AMD Radeon RX 9070 XT',
        shots: {},
      }),
      'utf8',
    );
    await writeFile(path.join(tmpRepo, 'dist', 'index.html'), '<!doctype html><h1>Studio</h1>', 'utf8');

    const savedEvents: SavedExportEvent[] = [];
    const errorMessages: string[] = [];

    const handle = await startStudioHttpServer(tmpRepo, {
      onExportSaved: (ev) => savedEvents.push(ev),
      onExportError: (msg) => errorMessages.push(msg),
    });
    activeServers.push(handle);

    // 1. GET /api/projects
    const projectsRes = await sendRawHttpRequest({ port: handle.port, rawPath: '/api/projects' });
    expect(projectsRes.statusCode).toBe(200);
    expect(JSON.parse(projectsRes.text)).toEqual({
      projects: [
        {
          id: 'demo-chase',
          title: 'Demo Chase',
          theme: 'gta-vice',
          path: '/projects/demo-chase/project.json',
        },
      ],
    });

    // 2. GET /api/framegen?name=demo-chase (existing index)
    const fgRes = await sendRawHttpRequest({
      port: handle.port,
      rawPath: '/api/framegen?name=demo-chase',
    });
    expect(fgRes.statusCode).toBe(200);
    expect(JSON.parse(fgRes.text)).toMatchObject({
      version: 1,
      projectId: 'demo-chase',
      gpuName: 'AMD Radeon RX 9070 XT',
    });

    // 3. GET /api/framegen?name=unindexed-project (empty index fallback)
    const emptyFgRes = await sendRawHttpRequest({
      port: handle.port,
      rawPath: '/api/framegen?name=unindexed-project',
    });
    expect(emptyFgRes.statusCode).toBe(200);
    expect(JSON.parse(emptyFgRes.text)).toMatchObject({
      version: 1,
      projectId: 'unindexed-project',
      shots: {},
    });

    // 4. GET /api/framegen?name=../secret -> 403
    const badFgRes = await sendRawHttpRequest({
      port: handle.port,
      rawPath: '/api/framegen?name=../secret',
    });
    expect(badFgRes.statusCode).toBe(403);

    // 5. POST /api/save-export?name=render.mp4
    const mp4Bytes = Buffer.from([0x00, 0x00, 0x00, 0x10, 0x66, 0x74, 0x79, 0x70, 0x69, 0x73, 0x6f, 0x6d]);
    const saveRes = await sendRawHttpRequest({
      port: handle.port,
      method: 'POST',
      rawPath: '/api/save-export?name=render.mp4',
      headers: { 'Content-Type': 'video/mp4' },
      body: mp4Bytes,
    });
    expect(saveRes.statusCode).toBe(200);
    const saveJson = JSON.parse(saveRes.text);
    expect(saveJson.ok).toBe(true);
    expect(saveJson.sizeBytes).toBe(mp4Bytes.byteLength);
    expect(existsSync(saveJson.savedPath)).toBe(true);
    expect(savedEvents).toHaveLength(1);
    expect(savedEvents[0].filename).toBe('render.mp4');

    // 6. POST /api/save-export traversal filename -> 403
    const badSaveRes = await sendRawHttpRequest({
      port: handle.port,
      method: 'POST',
      rawPath: '/api/save-export?name=..%2Fevil.mp4',
      body: mp4Bytes,
    });
    expect(badSaveRes.statusCode).toBe(403);

    // 7. POST /api/export-error
    const errRes = await sendRawHttpRequest({
      port: handle.port,
      method: 'POST',
      rawPath: '/api/export-error',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({ message: 'WebCodecs encoder crashed' }),
    });
    expect(errRes.statusCode).toBe(200);
    expect(errorMessages).toEqual(['WebCodecs encoder crashed']);

    // 8. Static /projects/* serving + HTTP Range request
    const assetRes = await sendRawHttpRequest({
      port: handle.port,
      rawPath: '/projects/demo-chase/assets/clip.txt',
      headers: { Range: 'bytes=2-5' },
    });
    expect(assetRes.statusCode).toBe(206);
    expect(assetRes.text).toBe('2345');

    // 9. Static dist/index.html serving
    const indexRes = await sendRawHttpRequest({ port: handle.port, rawPath: '/' });
    expect(indexRes.statusCode).toBe(200);
    expect(indexRes.text).toContain('<h1>Studio</h1>');

    // 10. Strict path-traversal blocking (403 Forbidden!)
    const traversalPaths = [
      '/projects/../secret.txt',
      '/projects/%2e%2e/secret.txt',
      '/projects/demo-chase/../../secret.txt',
      '/projects/demo-chase/%2e%2e%2f%2e%2e%2fsecret.txt',
      '/projects/demo-chase/..\\..\\secret.txt',
      '/../secret.txt',
    ];
    for (const rawPath of traversalPaths) {
      const res = await sendRawHttpRequest({ port: handle.port, rawPath });
      expect(res.statusCode, `Expected 403 for "${rawPath}"`).toBe(403);
      expect(res.text).not.toContain('TOP_SECRET_DO_NOT_LEAK');
    }
  });

  it('serves .videogen/ PNG frames and JSON cleanly while blocking .videogen/../ traversal with 403', async () => {
    expect(
      hasPathTraversalAttempt('/projects/vice-real-motion/.videogen/ocean-drive-chase/frames/0001.png'),
    ).toBe(false);
    expect(
      hasPathTraversalAttempt('/projects/vice-real-motion/.videogen/../../secret.txt'),
    ).toBe(true);

    const tmpRepo = await mkdtemp(path.join(os.tmpdir(), 'frame-gen-vg-srv-test-'));
    cleanupDirs.push(tmpRepo);

    await writeFile(path.join(tmpRepo, 'secret.txt'), 'VIDEOGEN_SECRET_BLOCKED', 'utf8');
    const vgFramesDir = path.join(
      tmpRepo,
      'projects',
      'vice-real-motion',
      '.videogen',
      'ocean-drive-chase',
      'frames',
    );
    await mkdir(vgFramesDir, { recursive: true });
    const pngSignature = Buffer.from([137, 80, 78, 71, 13, 10, 26, 10, 0, 0, 0, 13]);
    await writeFile(path.join(vgFramesDir, '0001.png'), pngSignature);
    await writeFile(
      path.join(vgFramesDir, 'videogen.json'),
      JSON.stringify({
        backend: 'comfyui-wan22',
        mode: 't2v',
        model: 'wan2.2-14b-fp8',
        gpuName: 'AMD Radeon RX 9070 XT',
        width: 832,
        height: 480,
        frames: 49,
        fps: 16,
      }),
      'utf8',
    );

    const handle = await startStudioHttpServer(tmpRepo);
    activeServers.push(handle);

    const pngRes = await sendRawHttpRequest({
      port: handle.port,
      rawPath: '/projects/vice-real-motion/.videogen/ocean-drive-chase/frames/0001.png',
    });
    expect(pngRes.statusCode).toBe(200);
    expect(pngRes.headers['content-type']).toBe('image/png');
    expect(pngRes.body).toEqual(pngSignature);

    const jsonRes = await sendRawHttpRequest({
      port: handle.port,
      rawPath: '/projects/vice-real-motion/.videogen/ocean-drive-chase/frames/videogen.json',
    });
    expect(jsonRes.statusCode).toBe(200);
    expect(jsonRes.headers['content-type']).toContain('application/json');
    expect(JSON.parse(jsonRes.text)).toMatchObject({
      backend: 'comfyui-wan22',
      gpuName: 'AMD Radeon RX 9070 XT',
      frames: 49,
    });

    const badPaths = [
      '/projects/vice-real-motion/.videogen/../../../secret.txt',
      '/projects/vice-real-motion/.videogen/%2e%2e/%2e%2e/%2e%2e/secret.txt',
      '/projects/vice-real-motion/.videogen/ocean-drive-chase/frames/../../../../../secret.txt',
    ];
    for (const rawPath of badPaths) {
      const res = await sendRawHttpRequest({ port: handle.port, rawPath });
      expect(res.statusCode, `Expected 403 for "${rawPath}"`).toBe(403);
      expect(res.text).not.toContain('VIDEOGEN_SECRET_BLOCKED');
    }
  });
});

/* -------------------------------------------------------------------------- */
/* VideoGen CLI Subcommands, FrameSequence framegen run & Starter Manifest    */
/* -------------------------------------------------------------------------- */

describe('VideoGen CLI subcommands (probe, setup, presets, generate)', () => {
  it('documents videogen subcommands and --gpu flags in CLI help text', () => {
    const help = formatCliHelp();
    expect(help).toContain('videogen probe');
    expect(help).toContain('videogen setup');
    expect(help).toContain('videogen presets');
    expect(help).toContain('videogen generate');
    expect(help).toContain('--gpu <auto|nvidia|amd|apple|cpu>');
  });

  it('parses videogen probe, setup, presets, and help flags', () => {
    expect(parseCliArgs(['videogen'])).toEqual({ command: 'help', topic: 'videogen' });
    expect(parseCliArgs(['videogen', '--help'])).toEqual({ command: 'help', topic: 'videogen' });
    expect(parseCliArgs(['videogen', 'generate', '--help'])).toEqual({
      command: 'help',
      topic: 'videogen generate',
    });

    expect(parseCliArgs(['videogen', 'probe'])).toEqual({
      command: 'videogen-probe',
      runtimeDir: undefined,
      gpuVendor: 'auto',
      json: false,
    });
    expect(parseCliArgs(['videogen', 'probe', '--runtime-dir', 'D:\\custom-rt'])).toEqual({
      command: 'videogen-probe',
      runtimeDir: 'D:\\custom-rt',
      gpuVendor: 'auto',
      json: false,
    });

    expect(parseCliArgs(['videogen', 'setup'])).toEqual({
      command: 'videogen-setup',
      mode: 't2v',
      runtimeDir: undefined,
      gpuVendor: 'auto',
      force: false,
    });
    expect(
      parseCliArgs(['videogen', 'setup', '--mode', 'all', '--runtime-dir', 'D:\\rt', '--force']),
    ).toEqual({
      command: 'videogen-setup',
      mode: 'all',
      runtimeDir: 'D:\\rt',
      gpuVendor: 'auto',
      force: true,
    });
    expect(() => parseCliArgs(['videogen', 'setup', '--mode', 'v2v'])).toThrow(/--mode/i);

    expect(parseCliArgs(['videogen', 'presets'])).toEqual({ command: 'videogen-presets' });
    expect(() => parseCliArgs(['videogen', 'unknown'])).toThrow(/unknown videogen subcommand/i);
  });

  it('parses videogen probe --gpu nvidia and --json flags', () => {
    expect(parseCliArgs(['videogen', 'probe', '--gpu', 'nvidia'])).toEqual({
      command: 'videogen-probe',
      runtimeDir: undefined,
      gpuVendor: 'nvidia',
      json: false,
    });
    expect(parseCliArgs(['videogen', 'probe', '--gpu=AMD', '--json'])).toEqual({
      command: 'videogen-probe',
      runtimeDir: undefined,
      gpuVendor: 'amd',
      json: true,
    });
  });

  it('parses videogen setup --mode i2v --gpu apple', () => {
    expect(parseCliArgs(['videogen', 'setup', '--mode', 'i2v', '--gpu', 'apple'])).toEqual({
      command: 'videogen-setup',
      mode: 'i2v',
      runtimeDir: undefined,
      gpuVendor: 'apple',
      force: false,
    });
  });

  it('defaults videogen probe --gpu to auto when omitted', () => {
    const parsed = parseCliArgs(['videogen', 'probe', '--json']);
    expect(parsed).toEqual({
      command: 'videogen-probe',
      runtimeDir: undefined,
      gpuVendor: 'auto',
      json: true,
    });
  });

  it('rejects invalid --gpu values on videogen probe and setup', () => {
    expect(() => parseCliArgs(['videogen', 'probe', '--gpu', 'bogus'])).toThrow(
      /invalid gpu vendor preference/i,
    );
    expect(() => parseCliArgs(['videogen', 'setup', '--mode', 't2v', '--gpu', 'bogus'])).toThrow(
      /invalid gpu vendor preference/i,
    );
    expect(() => parseCliArgs(['videogen', 'probe', '--gpu'])).toThrow(/--gpu requires a value/i);
  });

  it('prints hardware profile in videogen probe human-readable and --json outputs and forwards gpuVendor to setup', async () => {
    const tmpRuntime = await mkdtemp(path.join(os.tmpdir(), 'frame-gen-vg-hw-'));
    cleanupDirs.push(tmpRuntime);

    const mockAppleProbe = async (opts?: {
      repoRoot?: string;
      runtimeDir?: string;
      gpuVendor?: string;
    }) => {
      const paths = resolveVideoGenRuntimePaths(opts?.repoRoot ?? tmpRuntime, opts?.runtimeDir);
      return {
        hardware: {
          platform: 'darwin' as const,
          arch: 'arm64',
          vendor: 'apple' as const,
          backend: 'mps' as const,
          detectedBy: 'override' as const,
          gpuName: 'Apple M4 Max',
          vramGb: 64,
          torchIndexUrl: undefined,
          torchPackages: ['torch', 'torchvision', 'torchaudio'] as const,
          comfyExtraArgs: ['--cache-none', '--disable-auto-launch', '--force-fp16'] as const,
          extraEnv: { PYTORCH_ENABLE_MPS_FALLBACK: '1' },
          notes: [
            'Apple Silicon MPS backend via standard PyPI PyTorch (PYTORCH_ENABLE_MPS_FALLBACK=1, --force-fp16).',
          ],
        },
        paths,
        models: inspectInstalledWan22Models(paths.runtimeDir),
        torch: {
          available: false,
          pythonPath: paths.venvPython,
          gpuCount: 0,
          reason: 'venv not installed',
        },
        gpuAvailable: false,
        gpuCount: 0,
        reason: 'venv not installed',
      };
    };

    let capturedProbeVendor: string | undefined;
    const textLogs: string[] = [];
    const textExit = await runCli(
      ['videogen', 'probe', '--runtime-dir', tmpRuntime, '--gpu', 'apple'],
      {
        log: (l) => textLogs.push(l),
        probeVideoGen: async (opts) => {
          capturedProbeVendor = opts?.gpuVendor;
          return mockAppleProbe(opts);
        },
      },
    );
    expect(textExit).toBe(0);
    expect(capturedProbeVendor).toBe('apple');
    const textOut = textLogs.join('\n');
    expect(textOut).toContain('Hardware: apple (mps, detected via override)');
    expect(textOut).toContain('GPU: Apple M4 Max (64 GB VRAM)');
    expect(textOut).toContain('PyTorch wheel index: PyPI default');
    expect(textOut).toContain('Apple Silicon MPS backend');

    const jsonLogs: string[] = [];
    const jsonExit = await runCli(
      ['videogen', 'probe', '--runtime-dir', tmpRuntime, '--gpu', 'apple', '--json'],
      {
        log: (l) => jsonLogs.push(l),
        probeVideoGen: async (opts) => mockAppleProbe(opts),
      },
    );
    expect(jsonExit).toBe(0);
    const parsedJson = JSON.parse(jsonLogs.join('\n'));
    expect(parsedJson.hardware).toMatchObject({
      vendor: 'apple',
      backend: 'mps',
      detectedBy: 'override',
      gpuName: 'Apple M4 Max',
      vramGb: 64,
    });

    let capturedSetupVendor: string | undefined;
    const setupExit = await runCli(
      ['videogen', 'setup', '--mode', 'i2v', '--gpu', 'nvidia', '--runtime-dir', tmpRuntime],
      {
        log: () => {},
        setupVideoGen: async (opts) => {
          capturedSetupVendor = opts?.gpuVendor;
          const paths = resolveVideoGenRuntimePaths(opts?.repoRoot ?? tmpRuntime, opts?.runtimeDir);
          return {
            paths,
            env: buildRuntimeEnv(paths.runtimeDir),
            mode: opts?.mode ?? 't2v',
            comfyCloned: false,
            venvCreated: false,
            torchInstalled: false,
            downloads: [],
            models: inspectInstalledWan22Models(paths.runtimeDir),
            rocm: { available: false, pythonPath: paths.venvPython, gpuCount: 0 },
            warnings: [],
          };
        },
      },
    );
    expect(setupExit).toBe(0);
    expect(capturedSetupVendor).toBe('nvidia');
  });

  it('parses videogen generate flags including --mode, --preset, --frames, --rife-inbetweens, --no-lora, --no-tiled-vae', () => {
    const parsed = parseCliArgs([
      'videogen',
      'generate',
      '--project',
      'vice-real-motion',
      '--shot',
      'ocean-drive-chase',
      '--mode',
      'i2v',
      '--preset',
      'gta-sunset-cruise',
      '--prompt',
      'Custom pursuit camera on Ocean Drive',
      '--negative',
      'blurry, watermark',
      '--image',
      'assets/hero.png',
      '--width',
      '832',
      '--height',
      '480',
      '--frames',
      '81',
      '--fps',
      '16',
      '--steps',
      '20',
      '--cfg',
      '3.5',
      '--shift',
      '8',
      '--seed',
      '9070',
      '--no-lora',
      '--no-tiled-vae',
      '--rife-inbetweens',
      '1',
      '--rife-model',
      'rife-v4.26',
      '--upscale',
      '2',
      '--upscale-stage',
      'post',
      '--export',
      '--resolution',
      '720p',
      '--runtime-dir',
      'D:\\frame_gen_project\\.runtime',
      '--comfy-url',
      'http://127.0.0.1:8189',
    ]);

    expect(parsed).toEqual({
      command: 'videogen-generate',
      project: 'vice-real-motion',
      shot: 'ocean-drive-chase',
      mode: 'i2v',
      prompt: 'Custom pursuit camera on Ocean Drive',
      preset: 'gta-sunset-cruise',
      negativePrompt: 'blurry, watermark',
      image: 'assets/hero.png',
      width: 832,
      height: 480,
      frames: 81,
      fps: 16,
      steps: 20,
      cfg: 3.5,
      shift: 8,
      seed: 9070,
      useLightningLora: false,
      tiledVae: false,
      rifeInbetweens: 1,
      rifeModel: 'rife-v4.26',
      upscale: 2,
      upscaleStage: 'post',
      upscaleModel: undefined,
      gpuId: 0,
      exportMp4: true,
      resolution: '720p',
      exportFps: undefined,
      runtimeDir: 'D:\\frame_gen_project\\.runtime',
      comfyUrl: 'http://127.0.0.1:8189',
    });

    // Defaults when optional flags are omitted
    const minimal = parseCliArgs([
      'videogen',
      'generate',
      '--project',
      'vice-real-motion',
      '--shot',
      'ocean-drive-chase',
      '--mode',
      't2v',
    ]);
    expect(minimal).toMatchObject({
      command: 'videogen-generate',
      project: 'vice-real-motion',
      shot: 'ocean-drive-chase',
      mode: 't2v',
      useLightningLora: true,
      tiledVae: true,
      rifeModel: 'rife-v4.26',
      upscaleStage: 'pre',
      exportMp4: false,
      resolution: '1080p',
    });

    // Strict validation failures
    expect(() =>
      parseCliArgs(['videogen', 'generate', '--project', 'p', '--shot', 's', '--mode', 'bad']),
    ).toThrow(/--mode/i);
    expect(() =>
      parseCliArgs(['videogen', 'generate', '--project', 'p', '--shot', 's', '--preset', 'nope']),
    ).toThrow(/--preset/i);
    expect(() =>
      parseCliArgs(['videogen', 'generate', '--project', 'p', '--shot', 's', '--frames', '50']),
    ).toThrow(/4k \+ 1/i);
    expect(() =>
      parseCliArgs(['videogen', 'generate', '--project', 'p', '--shot', 's', '--width', '830']),
    ).toThrow(/divisible by 16/i);
    expect(() =>
      parseCliArgs(['videogen', 'generate', '--project', 'p', '--shot', 's', '--steps', '1']),
    ).toThrow(/--steps/i);
    expect(() =>
      parseCliArgs(['videogen', 'generate', '--project', 'p', '--shot', '../escape']),
    ).toThrow(/invalid shot id/i);
  });

  it('executes videogen presets, probe, and setup cleanly', async () => {
    // 1. videogen presets lists all 6 curated presets
    const presetLogs: string[] = [];
    const presetExit = await runCli(['videogen', 'presets'], {
      log: (l) => presetLogs.push(l),
    });
    expect(presetExit).toBe(0);
    const presetText = presetLogs.join('\n');
    for (const id of Object.keys(VIDEOGEN_PROMPT_PRESETS)) {
      expect(presetText).toContain(id);
    }

    // 2. videogen probe reports RX 9070 XT ROCm status and installed/missing models
    const tmpRuntime = await mkdtemp(path.join(os.tmpdir(), 'frame-gen-vg-probe-'));
    cleanupDirs.push(tmpRuntime);
    const modelsDir = path.join(tmpRuntime, 'ComfyUI', 'models');
    for (const spec of WAN22_MODEL_CATALOG) {
      if (spec.group === 'shared' || spec.group === 't2v') {
        const dest = path.join(modelsDir, ...spec.relativePath.split('/'));
        await mkdir(path.dirname(dest), { recursive: true });
        await writeFile(dest, Buffer.alloc(1024, 1));
      }
    }

    const probeLogs: string[] = [];
    const probeExit = await runCli(['videogen', 'probe', '--runtime-dir', tmpRuntime], {
      log: (l) => probeLogs.push(l),
      probeRocm: async (rtDir) => ({
        available: true,
        pythonPath: path.join(rtDir, 'venv', 'Scripts', 'python.exe'),
        torchVersion: '2.13.0+rocm10.0.0',
        hipVersion: '7.1.0',
        gpuCount: 1,
        gpuName: 'AMD Radeon RX 9070 XT',
        vramMb: 16384,
      }),
    });
    expect(probeExit).toBe(0);
    const probeText = probeLogs.join('\n');
    expect(probeText).toContain('AMD Radeon RX 9070 XT');
    expect(probeText).toContain('[shared] 2/2 (COMPLETE)');
    expect(probeText).toContain('[t2v] 4/4 (COMPLETE)');
    expect(probeText).toContain('[i2v] 0/4 (INCOMPLETE)');
    expect(probeText).toContain('Ready modes (4-step LightX2V LoRA): t2v');

    // 3. videogen setup forwards mode + runtimeDir with caches pinned inside <runtimeDir>/cache
    let capturedSetupArgs: { mode?: string; runtimeDir?: string } | undefined;
    const setupLogs: string[] = [];
    const setupExit = await runCli(
      ['videogen', 'setup', '--mode', 'all', '--runtime-dir', tmpRuntime],
      {
        log: (l) => setupLogs.push(l),
        setupVideoGen: async (opts) => {
          capturedSetupArgs = { mode: opts?.mode, runtimeDir: opts?.runtimeDir };
          const paths = resolveVideoGenRuntimePaths(opts?.repoRoot ?? tmpRuntime, opts?.runtimeDir);
          const env = buildRuntimeEnv(paths.runtimeDir);
          return {
            paths,
            env,
            mode: opts?.mode ?? 't2v',
            comfyCloned: false,
            venvCreated: false,
            torchInstalled: false,
            downloads: [],
            models: inspectInstalledWan22Models(paths.runtimeDir),
            rocm: {
              available: true,
              pythonPath: paths.venvPython,
              torchVersion: '2.13.0+rocm10.0.0',
              gpuCount: 1,
              gpuName: 'AMD Radeon RX 9070 XT',
            },
            warnings: [],
          };
        },
      },
    );
    expect(setupExit).toBe(0);
    expect(capturedSetupArgs).toEqual({ mode: 'all', runtimeDir: tmpRuntime });
    expect(setupLogs.join('\n')).toContain(path.join(tmpRuntime, 'cache'));
  });

  it('executes videogen generate end-to-end: updates/creates frame_sequence shot, runs RIFE 2x, and exports MP4', async () => {
    const tmpRepo = await mkdtemp(path.join(os.tmpdir(), 'frame-gen-vg-gen-'));
    cleanupDirs.push(tmpRepo);

    const projectDir = path.join(tmpRepo, 'projects', 'vice-test');
    await mkdir(projectDir, { recursive: true });
    await writeFile(
      path.join(projectDir, 'project.json'),
      JSON.stringify(
        {
          version: 1,
          id: 'vice-test',
          title: 'Vice Test',
          theme: 'gta-vice',
          width: 1920,
          height: 1080,
          fps: 30,
          shots: [
            {
              id: 'existing-chase',
              type: 'frame_sequence',
              framesDir: '.videogen/existing-chase/frames',
              frameCount: 49,
              sourceFps: 16,
              videoGen: {
                enabled: true,
                mode: 't2v',
                prompt: 'Manifest default Ocean Drive chase prompt',
                width: 832,
                height: 480,
                frames: 49,
                fps: 16,
                steps: 4,
                cfg: 1,
                shift: 5,
                useLightningLora: true,
                tiledVae: true,
              },
            },
          ],
        },
        null,
        2,
      ),
      'utf8',
    );

    const generatedCalls: VideoGenRunOptions[] = [];
    const mockBackend: VideoGenBackend = {
      id: 'comfyui-wan22',
      label: 'Mock Wan 2.2',
      isAvailable: async () => true,
      generate: async (opts) => {
        generatedCalls.push(opts);
        await mkdir(opts.outputDir, { recursive: true });
        const count = opts.config.frames;
        const framePaths: string[] = [];
        for (let i = 0; i < count; i++) {
          const p = path.join(opts.outputDir, `${String(i + 1).padStart(4, '0')}.png`);
          await writeFile(p, Buffer.from([137, 80, 78, 71, 13, 10, 26, 10]));
          framePaths.push(p);
        }
        const keyframesManifestPath = path.join(opts.outputDir, 'keyframes.json');
        const telemetryPath = path.join(opts.outputDir, 'videogen.json');
        const telemetry = {
          backend: 'comfyui-wan22',
          mode: opts.config.mode,
          model: opts.config.model ?? 'wan2.2-14b-fp8',
          gpuName: 'AMD Radeon RX 9070 XT',
          width: opts.config.width,
          height: opts.config.height,
          frames: count,
          fps: opts.config.fps ?? 16,
          steps: opts.config.steps ?? 4,
          seed: opts.config.seed ?? 7777,
          totalWallTimeMs: 42_000,
          msPerGeneratedFrame: 42_000 / count,
          framesDir: opts.outputDir,
        };
        await writeFile(keyframesManifestPath, '{}', 'utf8');
        await writeFile(telemetryPath, JSON.stringify(telemetry), 'utf8');
        return {
          framesDir: opts.outputDir,
          framePaths,
          keyframesManifestPath,
          telemetryPath,
          telemetry,
        };
      },
    };

    // Case A: Prompt omitted -> resolves from existing shot's videoGen.prompt in project.json
    const exitA = await runCli(
      ['videogen', 'generate', '--project', 'vice-test', '--shot', 'existing-chase', '--mode', 't2v'],
      {
        repoRoot: tmpRepo,
        log: () => {},
        videoGenBackend: mockBackend,
      },
    );
    expect(exitA).toBe(0);
    expect(generatedCalls).toHaveLength(1);
    expect(generatedCalls[0].config.prompt).toBe('Manifest default Ocean Drive chase prompt');
    expect(generatedCalls[0].outputDir).toBe(
      path.join(projectDir, '.videogen', 'existing-chase', 'frames'),
    );

    // Case B: New shot via --preset + RIFE 2x (--rife-inbetweens 1) + --upscale 2 + --export
    const capturedRifeCalls: FrameGenSweepOptions[] = [];
    const capturedExportCalls: HeadlessExportOptions[] = [];
    const exitB = await runCli(
      [
        'videogen',
        'generate',
        '--project',
        'vice-test',
        '--shot',
        'causeway-shot',
        '--mode',
        't2v',
        '--preset',
        'gta-causeway-pursuit',
        '--frames',
        '9',
        '--fps',
        '16',
        '--rife-inbetweens',
        '1',
        '--rife-model',
        'rife-v4.26',
        '--upscale',
        '2',
        '--upscale-stage',
        'pre',
        '--export',
        '--resolution',
        '720p',
      ],
      {
        repoRoot: tmpRepo,
        log: () => {},
        videoGenBackend: mockBackend,
        runFrameGen: async (opts) => {
          capturedRifeCalls.push(opts);
          const variantId = 'rife-v4.26_m1_up2x-pre';
          const variant = {
            variantId,
            backend: 'rife-ncnn-vulkan' as const,
            model: opts.models[0],
            inbetweens: opts.inbetweensList[0],
            sourceFps: opts.sourceFps,
            effectiveFps: opts.sourceFps * (opts.inbetweensList[0] + 1),
            keyframeCount: opts.keyframePaths.length,
            totalFrames: (opts.keyframePaths.length - 1) * 2 + 1,
            width: 1664,
            height: 960,
            upscale: opts.upscale,
            framesDir: `.framegen/${opts.shotId}/${variantId}`,
            frameFiles: ['000001.png'],
            keyframeSlots: [0],
            keyframeSha256: ['abc'],
            telemetry: {
              backend: 'rife-ncnn-vulkan' as const,
              model: opts.models[0],
              gpuName: 'AMD Radeon RX 9070 XT',
              gpuId: 0,
              keyframeCount: opts.keyframePaths.length,
              inbetweens: 1,
              totalFrames: 17,
              synthesizedFrames: 8,
              inputWidth: 832,
              inputHeight: 480,
              outputWidth: 1664,
              outputHeight: 960,
              totalWallTimeMs: 420,
              inferenceTimeMs: 220,
              msPerSynthesizedFrame: 27.5,
              effectiveFpsThroughput: 40.5,
              keyframeIntegrityVerified: true,
              generatedAt: new Date().toISOString(),
            },
          };
          const shotManifest = {
            version: 1 as const,
            shotId: opts.shotId,
            sourcePath: opts.sourcePath,
            sourceFps: opts.sourceFps,
            keyframeCount: opts.keyframePaths.length,
            keyframesDir: opts.keyframesDir ?? opts.sourcePath,
            defaultVariantId: variantId,
            variants: [variant],
          };
          return {
            index: {
              version: 1,
              projectId: opts.projectId,
              updatedAt: new Date().toISOString(),
              gpuName: 'AMD Radeon RX 9070 XT',
              shots: { [opts.shotId]: shotManifest },
            },
            shotManifest,
            variants: [variant],
            indexPath: path.join(opts.projectDir, '.framegen', 'index.json'),
            reportMarkdown: '# ok',
          };
        },
        runHeadlessExport: async (opts) => {
          capturedExportCalls.push(opts);
          return {
            savedPath: path.join(tmpRepo, 'exports', opts.exportName ?? 'out.mp4'),
            sizeBytes: 245_760,
            containerValid: true,
            container: {
              valid: true,
              sizeBytes: 245_760,
              hasFtyp: true,
              hasMoov: true,
              hasMdat: true,
              fastStart: true,
              majorBrand: 'isom',
              minorVersion: 512,
              compatibleBrands: ['isom', 'iso2', 'avc1', 'mp41'],
              atoms: [
                { type: 'ftyp', offset: 0, size: 32 },
                { type: 'moov', offset: 32, size: 992 },
                { type: 'mdat', offset: 1024, size: 244_736 },
              ],
              moovChildTypes: ['mvhd', 'trak'],
              trackCount: 1,
              errors: [],
            },
            filename: opts.exportName ?? 'out.mp4',
            browserPath: 'msedge.exe',
            url: 'http://127.0.0.1:1234/',
            durationMs: 1200,
          };
        },
      },
    );

    expect(exitB).toBe(0);
    expect(generatedCalls).toHaveLength(2);
    expect(generatedCalls[1].config.prompt).toBe(
      VIDEOGEN_PROMPT_PRESETS['gta-causeway-pursuit'].prompt,
    );
    expect(capturedRifeCalls).toHaveLength(1);
    expect(capturedRifeCalls[0]).toMatchObject({
      projectId: 'vice-test',
      shotId: 'causeway-shot',
      sourceFps: 16,
      models: ['rife-v4.26'],
      inbetweensList: [1],
      keyframesDir: '.videogen/causeway-shot/frames',
      upscale: { enabled: true, scale: 2, stage: 'pre', gpuId: 0 },
    });
    expect(capturedRifeCalls[0].keyframePaths).toHaveLength(9);

    expect(capturedExportCalls).toHaveLength(1);
    expect(capturedExportCalls[0]).toMatchObject({
      project: 'vice-test',
      variant: 'rife-v4.26_m1_up2x-pre',
      resolution: '720p',
      fps: 30,
    });

    // Manifest on disk must be schema-valid and contain both shots
    const savedManifest = JSON.parse(
      await readFile(path.join(projectDir, 'project.json'), 'utf8'),
    );
    const recheck = validateProjectManifest(savedManifest);
    expect(recheck.valid).toBe(true);
    expect(recheck.errors).toEqual([]);
    const newShot = savedManifest.shots.find(
      (s: { id: string }) => s.id === 'causeway-shot',
    ) as FrameSequenceShot;
    expect(newShot).toBeDefined();
    expect(newShot.type).toBe('frame_sequence');
    expect(newShot.framesDir).toBe('.videogen/causeway-shot/frames');
    expect(newShot.frameCount).toBe(9);
    expect(newShot.sourceFps).toBe(16);
    expect(newShot.videoGen?.seed).toBe(7777);
  });

  it('resets sampling defaults on --no-lora, resolves repo-relative --image for I2V, and strips stale inputImage on T2V', async () => {
    const tmpRepo = await mkdtemp(path.join(os.tmpdir(), 'frame-gen-vg-reg-'));
    cleanupDirs.push(tmpRepo);

    const projectDir = path.join(tmpRepo, 'projects', 'vice-reg');
    const localAssetsDir = path.join(projectDir, 'assets');
    const otherAssetsDir = path.join(tmpRepo, 'projects', 'vice-sunset-chase', 'assets');
    await mkdir(localAssetsDir, { recursive: true });
    await mkdir(otherAssetsDir, { recursive: true });

    const localHero = path.join(localAssetsDir, 'local-hero.png');
    const crossRepoHero = path.join(otherAssetsDir, 'duo_establish.jpg');
    await writeFile(localHero, Buffer.from([137, 80, 78, 71, 13, 10, 26, 10]));
    await writeFile(crossRepoHero, Buffer.from([0xff, 0xd8, 0xff, 0xe0]));

    await writeFile(
      path.join(projectDir, 'project.json'),
      JSON.stringify(
        {
          version: 1,
          id: 'vice-reg',
          title: 'Vice Regression',
          theme: 'gta-vice',
          width: 1920,
          height: 1080,
          fps: 30,
          shots: [
            {
              id: 'lora-shot',
              type: 'frame_sequence',
              framesDir: '.videogen/lora-shot/frames',
              frameCount: 49,
              sourceFps: 16,
              videoGen: {
                enabled: true,
                mode: 't2v',
                prompt: 'Ocean Drive pursuit at twilight',
                width: 832,
                height: 480,
                frames: 49,
                fps: 16,
                steps: 4,
                cfg: 1.0,
                shift: 5.0,
                useLightningLora: true,
                tiledVae: true,
              },
            },
          ],
        },
        null,
        2,
      ),
      'utf8',
    );

    const calls: VideoGenRunOptions[] = [];
    const mockBackend: VideoGenBackend = {
      id: 'comfyui-wan22',
      label: 'Mock Wan 2.2',
      isAvailable: async () => true,
      generate: async (opts) => {
        calls.push(opts);
        await mkdir(opts.outputDir, { recursive: true });
        const framePaths: string[] = [];
        for (let i = 0; i < 5; i++) {
          const p = path.join(opts.outputDir, `${String(i + 1).padStart(4, '0')}.png`);
          await writeFile(p, Buffer.from([137, 80, 78, 71, 13, 10, 26, 10]));
          framePaths.push(p);
        }
        return {
          framesDir: opts.outputDir,
          framePaths,
          keyframesManifestPath: path.join(opts.outputDir, 'keyframes.json'),
          telemetryPath: path.join(opts.outputDir, 'videogen.json'),
          telemetry: {
            backend: 'comfyui-wan22',
            mode: opts.config.mode,
            model: opts.config.model ?? 'wan2.2-14b-fp8',
            gpuName: 'AMD Radeon RX 9070 XT',
            width: opts.config.width,
            height: opts.config.height,
            frames: 5,
            fps: opts.config.fps ?? 16,
            steps: opts.config.steps ?? 4,
            seed: opts.config.seed ?? 101,
            totalWallTimeMs: 5000,
            msPerGeneratedFrame: 1000,
            framesDir: opts.outputDir,
          },
        };
      },
    };

    // 1. --no-lora on an existing LoRA shot MUST NOT inherit LoRA steps=4/cfg=1.0/shift=5.0
    const exitNoLora = await runCli(
      ['videogen', 'generate', '--project', 'vice-reg', '--shot', 'lora-shot', '--no-lora'],
      { repoRoot: tmpRepo, log: () => {}, videoGenBackend: mockBackend },
    );
    expect(exitNoLora).toBe(0);
    expect(calls[0].config).toMatchObject({
      mode: 't2v',
      useLightningLora: false,
      steps: 20,
      cfg: 3.5,
      shift: 8.0,
    });
    expect(calls[0].config.inputImage).toBeUndefined();

    // 2. Repo-relative --image resolves against repoRoot so ComfyUiWan22Backend finds the file
    const exitRepoRelI2v = await runCli(
      [
        'videogen',
        'generate',
        '--project',
        'vice-reg',
        '--shot',
        'i2v-cross',
        '--mode',
        'i2v',
        '--preset',
        'gta-sunset-cruise',
        '--image',
        'projects/vice-sunset-chase/assets/duo_establish.jpg',
      ],
      { repoRoot: tmpRepo, log: () => {}, videoGenBackend: mockBackend },
    );
    expect(exitRepoRelI2v).toBe(0);
    expect(calls[1].config.mode).toBe('i2v');
    expect(calls[1].config.inputImage).toBe(crossRepoHero);
    expect(existsSync(calls[1].config.inputImage!)).toBe(true);

    // 3. Project-relative --image resolves cleanly and persists as project-relative POSIX path
    const exitProjRelI2v = await runCli(
      [
        'videogen',
        'generate',
        '--project',
        'vice-reg',
        '--shot',
        'i2v-local',
        '--mode',
        'i2v',
        '--preset',
        'gta-sunset-cruise',
        '--image',
        'assets/local-hero.png',
      ],
      { repoRoot: tmpRepo, log: () => {}, videoGenBackend: mockBackend },
    );
    expect(exitProjRelI2v).toBe(0);
    expect(calls[2].config.inputImage).toBe(localHero);

    let savedManifest = JSON.parse(await readFile(path.join(projectDir, 'project.json'), 'utf8'));
    const localI2vShot = savedManifest.shots.find(
      (s: { id: string }) => s.id === 'i2v-local',
    ) as FrameSequenceShot;
    expect(localI2vShot.videoGen?.inputImage).toBe('assets/local-hero.png');

    // 4. Regenerating an I2V shot with --mode t2v drops stale inputImage cleanly
    const exitSwitchToT2v = await runCli(
      [
        'videogen',
        'generate',
        '--project',
        'vice-reg',
        '--shot',
        'i2v-local',
        '--mode',
        't2v',
      ],
      { repoRoot: tmpRepo, log: () => {}, videoGenBackend: mockBackend },
    );
    expect(exitSwitchToT2v).toBe(0);
    expect(calls[3].config.mode).toBe('t2v');
    expect(calls[3].config.inputImage).toBeUndefined();

    savedManifest = JSON.parse(await readFile(path.join(projectDir, 'project.json'), 'utf8'));
    expect(validateProjectManifest(savedManifest).valid).toBe(true);
    const switchedShot = savedManifest.shots.find(
      (s: { id: string }) => s.id === 'i2v-local',
    ) as FrameSequenceShot;
    expect(switchedShot.videoGen?.mode).toBe('t2v');
    expect(switchedShot.videoGen?.inputImage).toBeUndefined();
  });

  it('supports pnpm studio framegen run directly on frame_sequence shots without slicing', async () => {
    const tmpRepo = await mkdtemp(path.join(os.tmpdir(), 'frame-gen-seq-run-'));
    cleanupDirs.push(tmpRepo);

    const projectDir = path.join(tmpRepo, 'projects', 'seq-project');
    const framesDir = path.join(projectDir, '.videogen', 'ocean-drive-chase', 'frames');
    await mkdir(framesDir, { recursive: true });

    const keyframesEntries = [];
    for (let i = 1; i <= 5; i++) {
      const filename = `${String(i).padStart(4, '0')}.png`;
      await writeFile(path.join(framesDir, filename), Buffer.from([137, 80, 78, 71, 13, 10, 26, 10]));
      keyframesEntries.push({
        index: i - 1,
        filename,
        sha256: `sha_${i}`,
        sourceCell: { x: 0, y: 0, width: 832, height: 480 },
        alignment: { dx: 0, dy: 0, score: 1 },
        colorStats: { meanR: 0, meanG: 0, meanB: 0, stdR: 0, stdG: 0, stdB: 0 },
      });
    }
    await writeFile(
      path.join(framesDir, 'keyframes.json'),
      JSON.stringify({ version: 1, shotId: 'ocean-drive-chase', keyframes: keyframesEntries }),
      'utf8',
    );
    await writeFile(
      path.join(projectDir, 'project.json'),
      JSON.stringify({
        version: 1,
        id: 'seq-project',
        title: 'Seq Project',
        theme: 'gta-vice',
        width: 1920,
        height: 1080,
        fps: 30,
        shots: [
          {
            id: 'ocean-drive-chase',
            type: 'frame_sequence',
            framesDir: '.videogen/ocean-drive-chase/frames',
            frameCount: 5,
            sourceFps: 16,
          },
        ],
      }),
      'utf8',
    );

    const calls: FrameGenSweepOptions[] = [];
    const exit = await runCli(
      [
        'framegen',
        'run',
        '--project',
        'seq-project',
        '--model',
        'rife-v4.26',
        '--inbetweens',
        '1',
      ],
      {
        repoRoot: tmpRepo,
        log: () => {},
        runFrameGen: async (opts) => {
          calls.push(opts);
          const shotManifest = {
            version: 1 as const,
            shotId: opts.shotId,
            sourcePath: opts.sourcePath,
            sourceFps: opts.sourceFps,
            keyframeCount: opts.keyframePaths.length,
            keyframesDir: opts.keyframesDir ?? opts.sourcePath,
            variants: [],
          };
          return {
            index: {
              version: 1,
              projectId: opts.projectId,
              updatedAt: new Date().toISOString(),
              shots: { [opts.shotId]: shotManifest },
            },
            shotManifest,
            variants: [],
            indexPath: path.join(opts.projectDir, '.framegen', 'index.json'),
            reportMarkdown: '',
          };
        },
      },
    );

    expect(exit).toBe(0);
    expect(calls).toHaveLength(1);
    expect(calls[0].shotId).toBe('ocean-drive-chase');
    expect(calls[0].sourceFps).toBe(16);
    expect(calls[0].keyframesDir).toBe('.videogen/ocean-drive-chase/frames');
    expect(calls[0].keyframePaths).toEqual(
      [1, 2, 3, 4, 5].map((i) => path.join(framesDir, `${String(i).padStart(4, '0')}.png`)),
    );

    // Missing keyframe file should fail fast with a clear descriptive error
    await rm(path.join(framesDir, '0005.png'));
    await expect(
      runCli(
        ['framegen', 'run', '--project', 'seq-project', '--model', 'rife-v4.26', '--inbetweens', '1'],
        { repoRoot: tmpRepo, log: () => {} },
      ),
    ).rejects.toThrow(/missing frame sequence keyframe/i);
  });

  it('validates starter projects/vice-real-motion/project.json with 0 errors', async () => {
    const repoRoot = path.resolve(path.dirname(fileURLToPath(import.meta.url)), '..', '..');
    const manifestPath = path.join(repoRoot, 'projects', 'vice-real-motion', 'project.json');
    expect(existsSync(manifestPath)).toBe(true);

    const raw = JSON.parse(await readFile(manifestPath, 'utf8'));
    const result = validateProjectManifest(raw);
    expect(result.valid).toBe(true);
    expect(result.errors).toEqual([]);
    expect(result.manifest).toBeDefined();

    const manifest = result.manifest!;
    expect(manifest.id).toBe('vice-real-motion');
    expect(manifest.theme).toBe('gta-vice');

    const chaseShot = manifest.shots.find(
      (s): s is FrameSequenceShot => s.id === 'ocean-drive-chase' && s.type === 'frame_sequence',
    );
    expect(chaseShot).toBeDefined();
    expect(chaseShot!.framesDir).toBe('.videogen/ocean-drive-chase/frames');
    expect(chaseShot!.frameCount).toBe(49);
    expect(chaseShot!.sourceFps).toBe(16);
    expect(computeShotDurationSec(chaseShot!)).toBeCloseTo(3.0, 5);
    expect(chaseShot!.videoGen).toMatchObject({
      mode: 't2v',
      width: 832,
      height: 480,
      frames: 49,
      fps: 16,
      steps: 4,
      cfg: 1.0,
      shift: 5.0,
      useLightningLora: true,
      tiledVae: true,
    });
    expect(chaseShot!.hud).toMatchObject({
      enabled: true,
      style: 'gta-gameplay',
      wantedStars: 4,
      locationLabel: 'OCEAN DRIVE',
    });

    expect(
      manifest.audioTracks?.some(
        (t) => t.type === 'procedural' && t.cue === 'miami-synthwave-bgm' && t.duckOnVoiceover === true,
      ),
    ).toBe(true);
    expect(
      manifest.audioTracks?.some((t) => t.type === 'procedural' && t.cue === 'v8-engine-rev'),
    ).toBe(true);
    expect(
      manifest.audioTracks?.some((t) => t.type === 'procedural' && t.cue === 'police-siren'),
    ).toBe(true);
    expect(manifest.voiceover?.model).toBe('gemini-3.8-flash-tts');
    expect((manifest.voiceover?.lines.length ?? 0) > 0).toBe(true);
  });
});

/* -------------------------------------------------------------------------- */
/* Voice Design & Hero Staging CLI Subcommands (voice-design, stage-hero)     */
/* -------------------------------------------------------------------------- */

describe('Voice Design & Hero Staging CLI subcommands (voice-design, stage-hero)', () => {
  it('documents voice-design (create/remix/list/get/delete) and stage-hero in CLI help text', () => {
    const help = formatCliHelp();
    expect(help).toContain('voice-design create');
    expect(help).toContain('voice-design remix');
    expect(help).toContain('voice-design list');
    expect(help).toContain('voice-design get');
    expect(help).toContain('voice-design delete');
    expect(help).toContain('stage-hero --prompt');
    expect(help).toContain('--ref <path>');
    expect(help).toContain('--ref <label=path>');
    expect(help).toContain('--previous-id');
    expect(help).toContain('--json');
  });

  it('handles help topics and rejects unknown voice-design actions', () => {
    expect(parseCliArgs(['voice-design'])).toEqual({ command: 'help', topic: 'voice-design' });
    expect(parseCliArgs(['voice-design', '--help'])).toEqual({
      command: 'help',
      topic: 'voice-design',
    });
    expect(parseCliArgs(['voice-design', '-h'])).toEqual({
      command: 'help',
      topic: 'voice-design',
    });
    expect(parseCliArgs(['voice-design', 'create', '--help'])).toEqual({
      command: 'help',
      topic: 'voice-design create',
    });
    expect(parseCliArgs(['stage-hero', '--help'])).toEqual({
      command: 'help',
      topic: 'stage-hero',
    });
    expect(parseCliArgs(['stage-hero', '-h'])).toEqual({
      command: 'help',
      topic: 'stage-hero',
    });

    expect(() => parseCliArgs(['voice-design', 'clone'])).toThrow(
      /unknown voice-design action "clone"/i,
    );
    expect(() => parseCliArgs(['voice-design', 'update', '--id', 'voice_1'])).toThrow(
      /expected "create", "remix", "list", "get", or "delete"/i,
    );
  });

  it('parses voice-design create flags and validates required, enum, and model options', () => {
    const full = parseCliArgs([
      'voice-design',
      'create',
      '--name',
      'Lead Male',
      '--prompt',
      'Deep low-pitched masculine baritone with dry understated gravel',
      '--gender',
      'MALE',
      '--language',
      'en-US',
      '--model',
      'gemini-3.8-flash-lite-tts',
      '--preview-out',
      'tmp/preview.wav',
      '--api-key',
      'test-key-123',
      '--json',
    ]);

    expect(full).toEqual({
      command: 'voice-design-create',
      name: 'Lead Male',
      prompt: 'Deep low-pitched masculine baritone with dry understated gravel',
      gender: 'male',
      language: 'en-US',
      model: 'gemini-3.8-flash-lite-tts',
      previewOut: 'tmp/preview.wav',
      apiKey: 'test-key-123',
      json: true,
    });

    const minimal = parseCliArgs([
      'voice-design',
      'create',
      '--name',
      'Lead Female',
      '--prompt',
      'Warm close-mic conversational female voice',
    ]);
    expect(minimal).toEqual({
      command: 'voice-design-create',
      name: 'Lead Female',
      prompt: 'Warm close-mic conversational female voice',
      gender: undefined,
      language: undefined,
      model: 'gemini-3.8-flash-tts',
      previewOut: undefined,
      apiKey: undefined,
      json: false,
    });

    // Missing required flags & invalid option values
    expect(() => parseCliArgs(['voice-design', 'create', '--prompt', 'Warm voice'])).toThrow(
      /missing required flag --name/i,
    );
    expect(() => parseCliArgs(['voice-design', 'create', '--name', 'Test'])).toThrow(
      /missing required flag --prompt/i,
    );
    expect(() =>
      parseCliArgs([
        'voice-design',
        'create',
        '--name',
        'Test',
        '--prompt',
        'Warm voice',
        '--gender',
        'robot',
      ]),
    ).toThrow(/--gender/i);
    expect(() =>
      parseCliArgs([
        'voice-design',
        'create',
        '--name',
        'Test',
        '--prompt',
        'Warm voice',
        '--model',
        'gemini-2.5-flash-tts',
      ]),
    ).toThrow(/Gemini 3\.8 TTS/i);
  });

  it('parses voice-design remix flags and validates required, enum, and model options', () => {
    const full = parseCliArgs([
      'voice-design',
      'remix',
      '--base',
      'voice_base123',
      '--prompt',
      'Lower pitch slightly with deeper chest resonance and drier endings',
      '--name',
      'Lead Male v2',
      '--gender',
      'male',
      '--language',
      'en-US',
      '--model',
      'gemini-3.8-flash-tts',
      '--preview-out',
      'tmp/remix.wav',
      '--api-key',
      'k-456',
      '--json',
    ]);

    expect(full).toEqual({
      command: 'voice-design-remix',
      base: 'voice_base123',
      prompt: 'Lower pitch slightly with deeper chest resonance and drier endings',
      name: 'Lead Male v2',
      gender: 'male',
      language: 'en-US',
      model: 'gemini-3.8-flash-tts',
      previewOut: 'tmp/remix.wav',
      apiKey: 'k-456',
      json: true,
    });

    // Optional --name omitted, prebuilt base voice accepted
    const minimal = parseCliArgs([
      'voice-design',
      'remix',
      '--base',
      'Kore',
      '--prompt',
      'Slightly softer and slower conversational delivery',
    ]);
    expect(minimal).toMatchObject({
      command: 'voice-design-remix',
      base: 'Kore',
      name: undefined,
      model: 'gemini-3.8-flash-tts',
      json: false,
    });

    // Missing required flags & invalid model
    expect(() =>
      parseCliArgs(['voice-design', 'remix', '--prompt', 'Make deeper']),
    ).toThrow(/missing required flag --base/i);
    expect(() => parseCliArgs(['voice-design', 'remix', '--base', 'Kore'])).toThrow(
      /missing required flag --prompt/i,
    );
    expect(() =>
      parseCliArgs([
        'voice-design',
        'remix',
        '--base',
        'Kore',
        '--prompt',
        'Deeper',
        '--model',
        'gemini-2.0-flash',
      ]),
    ).toThrow(/Gemini 3\.8 TTS/i);
  });

  it('parses voice-design list, get, and delete flags with ID normalization and validation', () => {
    expect(parseCliArgs(['voice-design', 'list'])).toEqual({
      command: 'voice-design-list',
      type: undefined,
      language: undefined,
      gender: undefined,
      search: undefined,
      pageSize: 50,
      apiKey: undefined,
      json: false,
    });

    expect(
      parseCliArgs([
        'voice-design',
        'list',
        '--type',
        'PROMPTED',
        '--language',
        'en-US',
        '--gender',
        'female',
        '--search',
        'warm',
        '--page-size',
        '25',
        '--json',
      ]),
    ).toEqual({
      command: 'voice-design-list',
      type: 'prompted',
      language: 'en-US',
      gender: 'female',
      search: 'warm',
      pageSize: 25,
      apiKey: undefined,
      json: true,
    });

    expect(() => parseCliArgs(['voice-design', 'list', '--type', 'synthetic'])).toThrow(/--type/i);
    expect(() => parseCliArgs(['voice-design', 'list', '--page-size', '0'])).toThrow(
      /--page-size/i,
    );

    expect(
      parseCliArgs([
        'voice-design',
        'get',
        '--id',
        'voices/voice_abc123',
        '--preview-out',
        'tmp/got.wav',
        '--json',
      ]),
    ).toEqual({
      command: 'voice-design-get',
      id: 'voice_abc123',
      previewOut: 'tmp/got.wav',
      apiKey: undefined,
      json: true,
    });
    expect(() => parseCliArgs(['voice-design', 'get'])).toThrow(/missing required flag --id/i);

    expect(parseCliArgs(['voice-design', 'delete', '--id', 'voices/voice_old99', '--json'])).toEqual(
      {
        command: 'voice-design-delete',
        id: 'voice_old99',
        apiKey: undefined,
        json: true,
      },
    );
    expect(() => parseCliArgs(['voice-design', 'delete'])).toThrow(/missing required flag --id/i);
  });

  it('parses stage-hero flags, defaults, and validates required, enum, model, and dimension options', () => {
    const defaults = parseCliArgs([
      'stage-hero',
      '--prompt',
      'Two characters talking in a warm living room at sunset',
      '--out',
      'projects/demo/assets/hero.png',
    ]);
    expect(defaults).toEqual({
      command: 'stage-hero',
      prompt: 'Two characters talking in a warm living room at sunset',
      out: 'projects/demo/assets/hero.png',
      refs: [],
      model: 'gemini-3-pro-image',
      aspect: '16:9',
      size: '2K',
      width: undefined,
      height: undefined,
      previousId: undefined,
      apiKey: undefined,
      json: false,
    });

    const full = parseCliArgs([
      'stage-hero',
      '--json',
      '--prompt',
      'Refined over-the-shoulder angle',
      '--out',
      'exports/hero_ots.png',
      '--model',
      'gemini-nano-banana-2.1',
      '--aspect',
      '21:9',
      '--size',
      '4k',
      '--width',
      '1024',
      '--height',
      '576',
      '--previous-id',
      'inter_prev_789',
      '--api-key',
      'secret-key',
    ]);
    expect(full).toEqual({
      command: 'stage-hero',
      prompt: 'Refined over-the-shoulder angle',
      out: 'exports/hero_ots.png',
      refs: [],
      model: 'gemini-nano-banana-2.1',
      aspect: '21:9',
      size: '4K',
      width: 1024,
      height: 576,
      previousId: 'inter_prev_789',
      apiKey: 'secret-key',
      json: true,
    });

    // Missing required flags & invalid option values
    expect(() => parseCliArgs(['stage-hero', '--out', 'out.png'])).toThrow(
      /missing required flag --prompt/i,
    );
    expect(() => parseCliArgs(['stage-hero', '--prompt', 'Scene'])).toThrow(
      /missing required flag --out/i,
    );
    expect(() =>
      parseCliArgs([
        'stage-hero',
        '--prompt',
        'Scene',
        '--out',
        'out.png',
        '--model',
        'gemini-2.5-flash-image',
      ]),
    ).toThrow(/unsupported or deprecated gemini hero image model/i);
    expect(() =>
      parseCliArgs(['stage-hero', '--prompt', 'Scene', '--out', 'out.png', '--aspect', 'wide']),
    ).toThrow(/--aspect/i);
    expect(() =>
      parseCliArgs(['stage-hero', '--prompt', 'Scene', '--out', 'out.png', '--size', '8K']),
    ).toThrow(/--size/i);
    expect(() =>
      parseCliArgs(['stage-hero', '--prompt', 'Scene', '--out', 'out.png', '--width', '0']),
    ).toThrow(/--width/i);
    expect(() =>
      parseCliArgs(['stage-hero', '--prompt', 'Scene', '--out', 'out.png', '--height', '-12']),
    ).toThrow(/--height/i);
  });

  it('parses repeatable stage-hero --ref flags with plain paths, Label=path, and Windows drive letters safely', () => {
    const parsed = parseCliArgs([
      'stage-hero',
      '--prompt',
      'Stage characters in empty living room',
      '--out',
      'D:\\frame_gen_project\\projects\\demo\\assets\\hero.png',
      '--ref',
      'C:\\Users\\artist\\refs\\jason_closeup.jpg',
      '--ref',
      'd:\\frame_gen_project\\projects\\demo\\refs\\lucia_portrait.png',
      '--ref',
      'Empty living room=d:/frame_gen_project/projects/demo/refs/room_clean.png',
      '--ref=Jason portrait=C:\\Users\\artist\\refs\\jason_keyart.jpg',
      '--ref=D:\\assets\\folder=v2\\props.webp',
      '--ref',
      'relative/path/frame.png',
      '--ref',
      'colon:filename.jpg',
    ]);

    expect(parsed.command).toBe('stage-hero');
    if (parsed.command !== 'stage-hero') {
      throw new Error('Expected stage-hero command');
    }

    expect(parsed.refs).toEqual([
      { path: 'C:\\Users\\artist\\refs\\jason_closeup.jpg' },
      { path: 'd:\\frame_gen_project\\projects\\demo\\refs\\lucia_portrait.png' },
      {
        label: 'Empty living room',
        path: 'd:/frame_gen_project/projects/demo/refs/room_clean.png',
      },
      {
        label: 'Jason portrait',
        path: 'C:\\Users\\artist\\refs\\jason_keyart.jpg',
      },
      { path: 'D:\\assets\\folder=v2\\props.webp' },
      { path: 'relative/path/frame.png' },
      { path: 'colon:filename.jpg' },
    ]);

    // Direct helper checks: ":" must NEVER split a path, only "=" separates label and path
    expect(parseHeroRefSpec('C:\\dir\\photo.png')).toEqual({ path: 'C:\\dir\\photo.png' });
    expect(parseHeroRefSpec('d:/dir/photo.png')).toEqual({ path: 'd:/dir/photo.png' });
    expect(parseHeroRefSpec('Hero:front=C:\\dir\\photo.png')).toEqual({
      label: 'Hero:front',
      path: 'C:\\dir\\photo.png',
    });

    // Malformed --ref values & >14 references limit
    expect(() => parseHeroRefSpec('=refs/img.png')).toThrow(/label before "=" must be non-empty/i);
    expect(() => parseHeroRefSpec('Jason=')).toThrow(/file path after "=" must be non-empty/i);
    expect(() =>
      parseCliArgs(['stage-hero', '--prompt', 'Scene', '--out', 'out.png', '--ref']),
    ).toThrow(/--ref requires a file path/i);

    const tooManyRefArgs = ['stage-hero', '--prompt', 'Scene', '--out', 'out.png'];
    for (let i = 0; i < 15; i++) {
      tooManyRefArgs.push('--ref', `refs/ref_${i}.png`);
    }
    expect(() => parseCliArgs(tooManyRefArgs)).toThrow(/too many --ref flags \(15\)/i);
  });

  it('executes voice-design create and remix offline with preview WAV output and clean --json mode', async () => {
    const tmpRepo = await mkdtemp(path.join(os.tmpdir(), 'frame-gen-vd-create-'));
    cleanupDirs.push(tmpRepo);

    const sampleWav = Buffer.from(buildSilentWav(0.5, 24000, 1, 16));
    const sampleBase64 = sampleWav.toString('base64');
    const capturedRequests: CreateVoiceApiRequest[] = [];

    const mockFactory: GeminiVoicesClientFactory = () => ({
      voices: {
        create: async (params) => {
          capturedRequests.push(params);
          const isRemix = Boolean(params.voice.prompted.base_voice);
          return {
            id: isRemix ? 'voice_remix_002' : 'voice_create_001',
            display_name: params.voice.display_name,
            type: 'prompted',
            model: params.voice.model,
            expire_time: '2026-12-31T00:00:00Z',
            prompted: params.voice.prompted,
            sample_audio: {
              data: sampleBase64,
              mime_type: 'audio/wav',
            },
          };
        },
        list: async () => ({ voices: [] }),
        get: async () => ({}),
        delete: async () => ({}),
      },
    });

    // 1. voice-design create with --preview-out and --json
    const createJsonLogs: string[] = [];
    const createExit = await runCli(
      [
        'voice-design',
        'create',
        '--name',
        'Jason Custom',
        '--prompt',
        'Low calm male baritone with understated gravel',
        '--gender',
        'male',
        '--language',
        'en-US',
        '--preview-out',
        'previews/jason.wav',
        '--json',
      ],
      {
        repoRoot: tmpRepo,
        log: (l) => createJsonLogs.push(l),
        voicesClientFactory: mockFactory,
      },
    );

    expect(createExit).toBe(0);
    expect(capturedRequests).toHaveLength(1);
    expect(capturedRequests[0]).toEqual({
      store: true,
      voice: {
        model: 'gemini-3.8-flash-tts',
        type: 'prompted',
        display_name: 'Jason Custom',
        gender: 'male',
        language_code: 'en-US',
        prompted: {
          input: 'Low calm male baritone with understated gravel',
        },
      },
    });

    const createJson = JSON.parse(createJsonLogs.join('\n'));
    expect(createJson).toMatchObject({
      action: 'create',
      id: 'voice_create_001',
      displayName: 'Jason Custom',
      type: 'prompted',
      model: 'gemini-3.8-flash-tts',
      hasSampleAudio: true,
      previewPath: path.join(tmpRepo, 'previews', 'jason.wav'),
    });
    expect(createJson.previewDurationSec).toBeCloseTo(0.5, 3);
    // Ensure --json output never dumps raw binary buffers or base64 sample audio blobs
    expect(createJson.sampleAudioBuffer).toBeUndefined();
    expect(createJson.raw).toBeUndefined();

    const writtenCreateWav = await readFile(path.join(tmpRepo, 'previews', 'jason.wav'));
    expect(isRiffWav(writtenCreateWav)).toBe(true);
    expect(parseWavMetadata(writtenCreateWav).durationSec).toBeCloseTo(0.5, 3);

    // 2. voice-design remix in human-readable text mode
    const remixTextLogs: string[] = [];
    const remixExit = await runCli(
      [
        'voice-design',
        'remix',
        '--base',
        'voice_create_001',
        '--prompt',
        'Deeper chest resonance, slightly slower cadence',
        '--name',
        'Jason Remixed',
        '--preview-out',
        'previews/jason_v2.wav',
      ],
      {
        repoRoot: tmpRepo,
        log: (l) => remixTextLogs.push(l),
        voicesClientFactory: mockFactory,
      },
    );

    expect(remixExit).toBe(0);
    expect(capturedRequests).toHaveLength(2);
    expect(capturedRequests[1].voice.prompted).toEqual({
      base_voice: 'voice_create_001',
      input: 'Deeper chest resonance, slightly slower cadence',
    });
    const remixOutput = remixTextLogs.join('\n');
    expect(remixOutput).toContain('voice_remix_002');
    expect(remixOutput).toContain('voice_create_001');
    expect(remixOutput).toContain('0.500s');
    expect(existsSync(path.join(tmpRepo, 'previews', 'jason_v2.wav'))).toBe(true);
  });

  it('executes voice-design list, get (with preview WAV), and delete offline in text and --json modes', async () => {
    const tmpRepo = await mkdtemp(path.join(os.tmpdir(), 'frame-gen-vd-mgmt-'));
    cleanupDirs.push(tmpRepo);

    const sampleWav = Buffer.from(buildSilentWav(0.25, 24000, 1, 16));
    const capturedListParams: Array<ListVoicesApiParams | undefined> = [];
    const capturedGetIds: string[] = [];
    const capturedDeleteIds: string[] = [];

    const mockFactory: GeminiVoicesClientFactory = () => ({
      voices: {
        create: async () => ({}),
        list: async (params) => {
          capturedListParams.push(params);
          return {
            voices: [
              {
                id: 'voice_lucia_01',
                display_name: 'Lucia Warm',
                type: 'prompted',
                model: 'gemini-3.8-flash-tts',
                gender: 'female',
                language_code: 'en-US',
                description: 'Warm intimate close-mic voice',
              },
            ],
            next_page_token: 'tok_next',
          };
        },
        get: async (id) => {
          capturedGetIds.push(id);
          return {
            id,
            display_name: 'Lucia Warm',
            type: 'prompted',
            model: 'gemini-3.8-flash-tts',
            gender: 'female',
            language_code: 'en-US',
            prompted: { input: 'Warm female voice' },
            sample_audio: {
              data: sampleWav.toString('base64'),
              mime_type: 'audio/wav',
            },
          };
        },
        delete: async (id) => {
          capturedDeleteIds.push(id);
          return {};
        },
      },
    });

    // 1. voice-design list --json
    const listLogs: string[] = [];
    const listExit = await runCli(
      [
        'voice-design',
        'list',
        '--type',
        'prompted',
        '--language',
        'en-US',
        '--gender',
        'female',
        '--search',
        'Lucia',
        '--page-size',
        '20',
        '--json',
      ],
      { repoRoot: tmpRepo, log: (l) => listLogs.push(l), voicesClientFactory: mockFactory },
    );
    expect(listExit).toBe(0);
    expect(capturedListParams[0]).toEqual({
      type: ['prompted'],
      language_code: ['en-US'],
      gender: ['female'],
      search: 'Lucia',
      page_size: 20,
    });
    const listJson = JSON.parse(listLogs.join('\n'));
    expect(listJson).toMatchObject({
      action: 'list',
      count: 1,
      nextPageToken: 'tok_next',
    });
    expect(listJson.voices[0]).toMatchObject({
      id: 'voice_lucia_01',
      displayName: 'Lucia Warm',
      type: 'prompted',
      gender: 'female',
      languageCode: 'en-US',
    });

    // 2. voice-design get with --preview-out and --json
    const getLogs: string[] = [];
    const getExit = await runCli(
      [
        'voice-design',
        'get',
        '--id',
        'voices/voice_lucia_01',
        '--preview-out',
        'tmp/lucia_get.wav',
        '--json',
      ],
      { repoRoot: tmpRepo, log: (l) => getLogs.push(l), voicesClientFactory: mockFactory },
    );
    expect(getExit).toBe(0);
    expect(capturedGetIds).toEqual(['voice_lucia_01']);
    const getJson = JSON.parse(getLogs.join('\n'));
    expect(getJson).toMatchObject({
      action: 'get',
      id: 'voice_lucia_01',
      displayName: 'Lucia Warm',
      hasSampleAudio: true,
      previewPath: path.join(tmpRepo, 'tmp', 'lucia_get.wav'),
    });
    expect(getJson.previewDurationSec).toBeCloseTo(0.25, 3);
    expect(existsSync(path.join(tmpRepo, 'tmp', 'lucia_get.wav'))).toBe(true);

    // 3. voice-design delete (human text + --json)
    const delTextLogs: string[] = [];
    const delTextExit = await runCli(['voice-design', 'delete', '--id', 'voice_lucia_01'], {
      repoRoot: tmpRepo,
      log: (l) => delTextLogs.push(l),
      voicesClientFactory: mockFactory,
    });
    expect(delTextExit).toBe(0);
    expect(delTextLogs.join('\n')).toContain('Deleted voice "voice_lucia_01"');

    const delJsonLogs: string[] = [];
    const delJsonExit = await runCli(
      ['voice-design', 'delete', '--id', 'voices/voice_lucia_01', '--json'],
      { repoRoot: tmpRepo, log: (l) => delJsonLogs.push(l), voicesClientFactory: mockFactory },
    );
    expect(delJsonExit).toBe(0);
    expect(capturedDeleteIds).toEqual(['voice_lucia_01', 'voice_lucia_01']);
    expect(JSON.parse(delJsonLogs.join('\n'))).toEqual({
      action: 'delete',
      voiceId: 'voice_lucia_01',
      deleted: true,
    });
  });

  it('executes stage-hero offline end-to-end: resolves labeled refs, writes lossless 24-bit RGB PNG, and supports --json mode', async () => {
    const tmpRepo = await mkdtemp(path.join(os.tmpdir(), 'frame-gen-stage-hero-'));
    cleanupDirs.push(tmpRepo);

    const refsDir = path.join(tmpRepo, 'refs');
    await mkdir(refsDir, { recursive: true });

    // Create tiny real reference images (PNG + JPEG) and a mock RGBA output from Gemini
    const refRoomPath = path.join(refsDir, 'room.png');
    const refCharPath = path.join(refsDir, 'character.jpg');
    const refPng = await sharp({
      create: { width: 16, height: 16, channels: 3, background: { r: 30, g: 40, b: 60 } },
    })
      .png()
      .toBuffer();
    const refJpg = await sharp({
      create: { width: 16, height: 16, channels: 3, background: { r: 200, g: 140, b: 90 } },
    })
      .jpeg()
      .toBuffer();
    const mockModelOutputRgbaPng = await sharp({
      create: { width: 128, height: 72, channels: 4, background: { r: 255, g: 120, b: 80, alpha: 1 } },
    })
      .png()
      .toBuffer();

    await writeFile(refRoomPath, refPng);
    await writeFile(refCharPath, refJpg);

    const capturedRequests: HeroStageInteractionRequest[] = [];
    const mockHeroFactory: HeroImageClientFactory = () => ({
      interactions: {
        create: async (params) => {
          capturedRequests.push(params);
          return {
            id: 'inter_hero_42',
            status: 'completed',
            output_image: {
              type: 'image',
              mime_type: 'image/png',
              data: mockModelOutputRgbaPng.toString('base64'),
            },
          };
        },
      },
    });

    // 1. Run with --json, relative labeled ref, absolute plain ref, resize to 64x36, and --previous-id
    const jsonLogs: string[] = [];
    const exitJson = await runCli(
      [
        'stage-hero',
        '--prompt',
        'Warm golden-hour interior two-shot with exact likeness',
        '--out',
        'assets/hero_staged.png',
        '--ref',
        'Living room=refs/room.png',
        '--ref',
        refCharPath,
        '--model',
        'gemini-nano-banana-2.1',
        '--aspect',
        '16:9',
        '--size',
        '2K',
        '--width',
        '64',
        '--height',
        '36',
        '--previous-id',
        'inter_turn_1',
        '--json',
      ],
      {
        repoRoot: tmpRepo,
        log: (l) => jsonLogs.push(l),
        heroImageClientFactory: mockHeroFactory,
      },
    );

    expect(exitJson).toBe(0);
    expect(capturedRequests).toHaveLength(1);
    expect(capturedRequests[0]).toMatchObject({
      model: 'gemini-nano-banana-2.1',
      previous_interaction_id: 'inter_turn_1',
      response_format: {
        type: 'image',
        aspect_ratio: '16:9',
        image_size: '2K',
      },
    });
    // Prompt block + label block + room image + unlabeled char image = 4 input blocks
    expect(capturedRequests[0].input).toHaveLength(4);
    expect(capturedRequests[0].input[0]).toEqual({
      type: 'text',
      text: 'Warm golden-hour interior two-shot with exact likeness',
    });
    expect(capturedRequests[0].input[1]).toEqual({
      type: 'text',
      text: 'Reference [Living room]:',
    });
    expect(capturedRequests[0].input[2]).toMatchObject({
      type: 'image',
      mime_type: 'image/png',
    });
    expect(capturedRequests[0].input[3]).toMatchObject({
      type: 'image',
      mime_type: 'image/jpeg',
    });

    const outPath = path.join(tmpRepo, 'assets', 'hero_staged.png');
    expect(existsSync(outPath)).toBe(true);
    const outBytes = await readFile(outPath);
    expect(outBytes[25]).toBe(2); // Strict 24-bit RGB PNG (colorType === 2)

    const parsedJson = JSON.parse(jsonLogs.join('\n'));
    expect(parsedJson).toMatchObject({
      outPath,
      interactionId: 'inter_hero_42',
      model: 'gemini-nano-banana-2.1',
      width: 64,
      height: 36,
      colorType: 2,
      referenceCount: 2,
    });
    expect(parsedJson.bytes).toBe(outBytes.byteLength);

    // 2. Run in human-readable mode (without --json)
    const textLogs: string[] = [];
    const exitText = await runCli(
      [
        'stage-hero',
        '--prompt',
        'Text-only hero test',
        '--out',
        'assets/hero_text.png',
      ],
      {
        repoRoot: tmpRepo,
        log: (l) => textLogs.push(l),
        heroImageClientFactory: mockHeroFactory,
      },
    );
    expect(exitText).toBe(0);
    const textOutput = textLogs.join('\n');
    expect(textOutput).toContain('Hero frame staged ->');
    expect(textOutput).toContain('colorType=2');
    expect(textOutput).toContain('interactionId=inter_hero_42');
  });
});

/* -------------------------------------------------------------------------- */
/* Stage 15b: render, lipsync, voice-clone CLI & Sub-Viewport VFX Forwarding  */
/* -------------------------------------------------------------------------- */

async function createDialogueRenderFixture(tmpRepo: string, projectId = 'stage15b-demo') {
  const projectDir = path.join(tmpRepo, 'projects', projectId);
  const assetsDir = path.join(projectDir, 'assets');
  const voiceDir = path.join(projectDir, 'audio', 'voiceovers');
  const framesDir1 = path.join(projectDir, '.videogen', 'shot-jason', 'frames');
  const framesDir2 = path.join(projectDir, '.videogen', 'shot-lucia', 'frames');
  await mkdir(assetsDir, { recursive: true });
  await mkdir(voiceDir, { recursive: true });
  await mkdir(framesDir1, { recursive: true });
  await mkdir(framesDir2, { recursive: true });

  const tinyPng = await sharp({
    create: { width: 32, height: 18, channels: 3, background: { r: 40, g: 50, b: 70 } },
  })
    .png()
    .toBuffer();
  await writeFile(path.join(assetsDir, 'hero_jason.png'), tinyPng);
  await writeFile(path.join(assetsDir, 'hero_lucia.png'), tinyPng);
  await writeFile(path.join(framesDir1, '0001.png'), tinyPng);
  await writeFile(path.join(framesDir2, '0001.png'), tinyPng);
  await writeFile(path.join(voiceDir, 'jason-1.wav'), buildSilentWav(1.2, 24000));
  await writeFile(path.join(voiceDir, 'lucia-1.wav'), buildSilentWav(1.4, 24000));

  const manifest = {
    version: 1,
    id: projectId,
    title: 'Stage 15b Dialogue Demo',
    theme: 'gta-photoreal',
    width: 1920,
    height: 1080,
    fps: 30,
    defaultVfx: {
      bloom: 0,
      grain: 0.02,
      vignette: 0.05,
      casSharpen: 0.25,
    },
    shots: [
      {
        id: 'shot-jason',
        label: 'Jason Opens',
        type: 'frame_sequence',
        framesDir: '.videogen/shot-jason/frames',
        frameCount: 81,
        sourceFps: 16,
        durationSec: 5.0,
        videoGen: {
          enabled: true,
          backend: 'comfyui-wan22',
          mode: 'i2v',
          model: 'wan2.2-14b-fp8',
          prompt: 'Jason speaks softly in warm lamp light',
          inputImage: 'assets/hero_jason.png',
          width: 1024,
          height: 576,
          frames: 81,
          fps: 16,
          steps: 4,
          cfg: 1,
          shift: 5,
          useLightningLora: true,
          tiledVae: true,
        },
        frameGen: {
          enabled: true,
          backend: 'rife-ncnn-vulkan',
          model: 'rife-v4.26',
          inbetweens: 1,
          gpuId: 0,
        },
      },
      {
        id: 'shot-lucia',
        label: 'Lucia Replies',
        type: 'frame_sequence',
        framesDir: '.videogen/shot-lucia/frames',
        frameCount: 81,
        sourceFps: 16,
        durationSec: 5.0,
        videoGen: {
          enabled: true,
          backend: 'comfyui-wan22',
          mode: 'i2v',
          model: 'wan2.2-14b-fp8',
          prompt: 'Lucia responds thoughtfully in warm lamp light',
          inputImage: 'assets/hero_lucia.png',
          width: 1024,
          height: 576,
          frames: 81,
          fps: 16,
          steps: 4,
          cfg: 1,
          shift: 5,
          useLightningLora: true,
          tiledVae: true,
        },
      },
    ],
    voiceover: {
      model: 'gemini-3.8-flash-tts',
      speakers: [
        { name: 'Jason', voice: 'Fenrir' },
        { name: 'Lucia', voice: 'Aoede' },
      ],
      lines: [
        {
          id: 'jason-1',
          speaker: 'JASON',
          text: 'You sure about tonight?',
          startSec: 0.25,
          maxEndSec: 4.6,
          shotId: 'shot-jason',
        },
        {
          id: 'lucia-1',
          speaker: 'LUCIA',
          text: 'Only way out is through.',
          startSec: 5.25,
          maxEndSec: 9.6,
          shotId: 'shot-lucia',
        },
      ],
    },
    audioTracks: [
      {
        id: 'vo_jason_1',
        type: 'external',
        role: 'voiceover',
        src: 'audio/voiceovers/jason-1.wav',
        startSec: 0.25,
        durationSec: 1.2,
        shotId: 'shot-jason',
        gain: 0.96,
      },
      {
        id: 'vo_lucia_1',
        type: 'external',
        role: 'voiceover',
        src: 'audio/voiceovers/lucia-1.wav',
        startSec: 5.25,
        durationSec: 1.4,
        shotId: 'shot-lucia',
        gain: 0.96,
      },
    ],
  };

  const manifestPath = path.join(projectDir, 'project.json');
  const manifestRaw = `${JSON.stringify(manifest, null, 2)}\n`;
  await writeFile(manifestPath, manifestRaw, 'utf8');
  return { projectDir, manifestPath, manifestRaw };
}

describe('Stage 15b CLI: render, lipsync, voice-clone & sub-viewport VFX forwarding', () => {
  it('documents render, lipsync, and voice-clone commands in formatCliHelp()', () => {
    const help = formatCliHelp();
    expect(help).toContain('render --project <name> --stage <draft|final>');
    expect(help).toContain('--with-rife');
    expect(help).toContain('--fast-lora');
    expect(help).toContain('--skip-lipsync');
    expect(help).toContain('--lipsync-backend latentsync|musetalk|wan22-s2v');
    expect(help).toContain('--upscale 2x|none');
    expect(help).toContain('--dry-run');
    expect(help).toContain('lipsync probe');
    expect(help).toContain('lipsync run');
    expect(help).toContain('voice-clone doctor');
    expect(help).toContain('voice-clone clone');
    expect(help).toContain('--fit-shots');
  });

  it('parses render command for draft & final stages with all overrides and defaults', () => {
    const draftDefault = parseCliArgs(['render', '--project', 'gta6-house-dialogue']);
    expect(draftDefault).toEqual({
      command: 'render',
      project: 'gta6-house-dialogue',
      stage: 'draft',
      withRife: undefined,
      fastLora: undefined,
      skipLipSync: false,
      lipSyncBackend: undefined,
      upscale: undefined,
      out: undefined,
      dryRun: false,
      json: false,
      runtimeDir: undefined,
      comfyUrl: undefined,
    });

    const draftWithRife = parseCliArgs([
      'render',
      '--project',
      'gta6-house-dialogue',
      '--stage',
      'draft',
      '--with-rife',
      '--dry-run',
      '--json',
      '--out',
      'exports/preview.mp4',
    ]);
    expect(draftWithRife).toMatchObject({
      command: 'render',
      project: 'gta6-house-dialogue',
      stage: 'draft',
      withRife: true,
      dryRun: true,
      json: true,
      out: 'exports/preview.mp4',
    });

    const finalWithOverrides = parseCliArgs([
      'render',
      '--project',
      'gta6-house-dialogue',
      '--stage',
      'final',
      '--fast-lora',
      '--skip-lipsync',
      '--lipsync-backend',
      'musetalk',
      '--upscale',
      'none',
      '--dry-run',
    ]);
    expect(finalWithOverrides).toMatchObject({
      command: 'render',
      project: 'gta6-house-dialogue',
      stage: 'final',
      fastLora: true,
      skipLipSync: true,
      lipSyncBackend: 'musetalk',
      upscale: 'none',
      dryRun: true,
    });

    expect(
      parseCliArgs(['render', '--project', 'p', '--stage', 'final', '--upscale', '2x']),
    ).toMatchObject({
      command: 'render',
      stage: 'final',
      upscale: '2x',
    });
  });

  it('rejects invalid render --stage, --lipsync-backend, and --upscale values', () => {
    expect(() =>
      parseCliArgs(['render', '--project', 'p', '--stage', 'ultra']),
    ).toThrow(/Invalid render stage/i);
    expect(() =>
      parseCliArgs(['render', '--project', 'p', '--stage']),
    ).toThrow(/--stage requires a value/i);
    expect(() =>
      parseCliArgs(['render', '--project', 'p', '--stage', 'final', '--lipsync-backend', 'wav2lip']),
    ).toThrow(/latentsync.*musetalk.*wan22-s2v/i);
    expect(() =>
      parseCliArgs(['render', '--project', 'p', '--stage', 'final', '--upscale', '8x']),
    ).toThrow(/--upscale must be "2x" or "none"/i);
  });

  it('parses lipsync probe and lipsync run subcommands and rejects invalid flags', () => {
    expect(
      parseCliArgs(['lipsync', 'probe', '--backend', 'wan22-s2v', '--gpu', 'amd', '--json']),
    ).toEqual({
      command: 'lipsync-probe',
      backend: 'wan22-s2v',
      runtimeDir: undefined,
      gpuVendor: 'amd',
      json: true,
    });

    expect(
      parseCliArgs([
        'lipsync',
        'run',
        '--project',
        'gta6-house-dialogue',
        '--shot',
        'jason-ots-opens',
        '--backend',
        'latentsync',
        '--steps',
        '20',
        '--guidance',
        '1.5',
        '--pad',
        '8',
        '--json',
      ]),
    ).toMatchObject({
      command: 'lipsync-run',
      project: 'gta6-house-dialogue',
      shot: 'jason-ots-opens',
      backend: 'latentsync',
      inferenceSteps: 20,
      guidanceScale: 1.5,
      padPx: 8,
      json: true,
    });

    expect(parseCliArgs(['lipsync', '--help'])).toEqual({ command: 'help', topic: 'lipsync' });
    expect(() => parseCliArgs(['lipsync', 'unknown'])).toThrow(/Unknown lipsync subcommand/i);
    expect(() => parseCliArgs(['lipsync', 'run'])).toThrow(/--project/i);
    expect(() => parseCliArgs(['lipsync', 'probe', '--backend', 'bad'])).toThrow(/--backend/i);
  });

  it('parses voice-clone doctor and voice-clone clone with Windows-safe = refs', () => {
    expect(
      parseCliArgs([
        'voice-clone',
        'doctor',
        '--device',
        'rocm',
        '--bin',
        'd:\\voice_cloner\\.venv\\Scripts\\voice-cloner.exe',
        '--json',
      ]),
    ).toEqual({
      command: 'voice-clone-doctor',
      device: 'rocm',
      binPath: 'd:\\voice_cloner\\.venv\\Scripts\\voice-cloner.exe',
      json: true,
    });

    const parsedClone = parseCliArgs([
      'voice-clone',
      'clone',
      '--project',
      'gta6-house-dialogue',
      '--ref',
      'JASON=d:\\path\\jason.wav',
      '--ref',
      'LUCIA=C:\\audio\\lucia.wav',
      '--variant',
      'original',
      '--exaggeration',
      '0.55',
      '--cfg-weight',
      '0.45',
      '--temperature',
      '0.8',
      '--seed',
      '42',
      '--device',
      'rocm',
      '--write-manifest',
      '--fit-shots',
      '--bin',
      'd:\\custom\\voice-cloner.exe',
      '--json',
    ]);

    expect(parsedClone).toEqual({
      command: 'voice-clone-clone',
      project: 'gta6-house-dialogue',
      speakerRefs: {
        JASON: 'd:\\path\\jason.wav',
        LUCIA: 'C:\\audio\\lucia.wav',
      },
      variant: 'original',
      exaggeration: 0.55,
      cfgWeight: 0.45,
      temperature: 0.8,
      seed: 42,
      device: 'rocm',
      writeManifest: true,
      fitShots: true,
      offline: false,
      binPath: 'd:\\custom\\voice-cloner.exe',
      json: true,
    });

    expect(parseSpeakerRefSpec('JASON=d:\\voice_cloner\\refs\\jason.wav')).toEqual({
      speaker: 'JASON',
      path: 'd:\\voice_cloner\\refs\\jason.wav',
    });
    expect(() => parseSpeakerRefSpec('d:\\voice_cloner\\refs\\jason.wav')).toThrow(/Speaker=path\.wav/i);
    expect(() => parseCliArgs(['voice-clone', 'clone', '--project', 'p'])).toThrow(/at least one --ref/i);
    expect(() =>
      parseCliArgs([
        'voice-clone',
        'clone',
        '--project',
        'p',
        '--ref',
        'JASON=a.wav',
        '--variant',
        'xl',
      ]),
    ).toThrow(/--variant/i);
    expect(() => parseCliArgs(['voice-clone', 'doctor', '--device', 'tpu'])).toThrow(/--device/i);
    expect(() => parseCliArgs(['voice-clone', 'bogus'])).toThrow(/Unknown voice-clone subcommand/i);
  });

  it('executes render --stage draft --dry-run --json offline with zero GPU calls and untouched project.json', async () => {
    const tmpRepo = await mkdtemp(path.join(os.tmpdir(), 'frame-gen-render-draft-'));
    cleanupDirs.push(tmpRepo);
    const { manifestPath, manifestRaw } = await createDialogueRenderFixture(tmpRepo, 'demo-draft');

    let gpuTouched = false;
    const mockBackend: VideoGenBackend = {
      id: 'comfyui-wan22',
      label: 'Mock Wan 2.2',
      isAvailable: async () => true,
      generate: async () => {
        gpuTouched = true;
        throw new Error('Must not execute GPU on --dry-run');
      },
    };

    const logs: string[] = [];
    const exitCode = await runCli(
      ['render', '--project', 'demo-draft', '--stage', 'draft', '--dry-run', '--json'],
      {
        repoRoot: tmpRepo,
        log: (l) => logs.push(l),
        videoGenBackend: mockBackend,
        runHeadlessExport: async () => {
          gpuTouched = true;
          throw new Error('Must not export on --dry-run');
        },
      },
    );

    expect(exitCode).toBe(0);
    expect(gpuTouched).toBe(false);
    expect(await readFile(manifestPath, 'utf8')).toBe(manifestRaw);

    const plan = JSON.parse(logs.join('\n'));
    expect(plan).toMatchObject({
      dryRun: true,
      project: 'demo-draft',
      stage: 'draft',
      videoGen: {
        enabled: true,
        width: 832,
        height: 480,
        frames: 49,
        steps: 4,
        cfg: 1,
        shift: 5,
        useLightningLora: true,
        shotCount: 2,
      },
      lipSync: {
        enabled: false,
        willRun: false,
        backend: 'latentsync',
      },
      frameGen: {
        enabled: false,
        inbetweens: 0,
      },
      upscale: {
        enabled: false,
      },
      vfx: {
        filmicToneMap: 0,
        halation: 0,
        casSharpen: 0,
      },
      export: {
        resolution: '720p',
        width: 1280,
        height: 720,
        fps: 30,
      },
      reviewGatePrompt:
        'Draft ready! Inspect the preview and, if the models/content/voices look good, finalize at full quality with: pnpm studio render --project demo-draft --stage final',
    });
    expect(plan.stages.map((s: { stage: string }) => s.stage)).toEqual([
      'videogen',
      'lipsync',
      'framegen-upscale',
      'export',
    ]);
  });

  it('executes render --stage final --dry-run --json offline with full 20-step, LatentSync, RIFE, 2x upscale, and filmic VFX plan', async () => {
    const tmpRepo = await mkdtemp(path.join(os.tmpdir(), 'frame-gen-render-final-'));
    cleanupDirs.push(tmpRepo);
    const { manifestPath, manifestRaw } = await createDialogueRenderFixture(tmpRepo, 'demo-final');

    const logs: string[] = [];
    const exitCode = await runCli(
      ['render', '--project', 'demo-final', '--stage', 'final', '--dry-run', '--json'],
      { repoRoot: tmpRepo, log: (l) => logs.push(l) },
    );

    expect(exitCode).toBe(0);
    expect(await readFile(manifestPath, 'utf8')).toBe(manifestRaw);

    const plan = JSON.parse(logs.join('\n'));
    expect(plan).toMatchObject({
      dryRun: true,
      project: 'demo-final',
      stage: 'final',
      videoGen: {
        enabled: true,
        width: 1024,
        height: 576,
        frames: 81,
        steps: 20,
        cfg: 3.5,
        shift: 8,
        useLightningLora: false,
        shotCount: 2,
      },
      lipSync: {
        enabled: true,
        willRun: true,
        backend: 'latentsync',
        dialogueShotIds: ['shot-jason', 'shot-lucia'],
      },
      frameGen: {
        enabled: true,
        model: 'rife-v4.26',
        inbetweens: 1,
      },
      upscale: {
        enabled: true,
        scale: 2,
        stage: 'post',
        model: 'realesr-animevideov3',
      },
      vfx: {
        filmicToneMap: 0.45,
        halation: 0.22,
        casSharpen: 0.15,
      },
      export: {
        resolution: '1080p',
        width: 1920,
        height: 1080,
        fps: 30,
      },
    });
    expect(plan.reviewGatePrompt).toBeUndefined();
    expect(plan.stages[0].enabled).toBe(true);
    expect(plan.stages[1].enabled).toBe(true);
    expect(plan.stages[2].enabled).toBe(true);
    expect(plan.stages[3].enabled).toBe(true);
  });

  it('honors final overrides (--fast-lora --skip-lipsync --upscale none) and prints draft human review-gate prompt', async () => {
    const tmpRepo = await mkdtemp(path.join(os.tmpdir(), 'frame-gen-render-ovr-'));
    cleanupDirs.push(tmpRepo);
    await createDialogueRenderFixture(tmpRepo, 'demo-ovr');

    const finalLogs: string[] = [];
    const finalExit = await runCli(
      [
        'render',
        '--project',
        'demo-ovr',
        '--stage',
        'final',
        '--fast-lora',
        '--skip-lipsync',
        '--upscale',
        'none',
        '--dry-run',
        '--json',
      ],
      { repoRoot: tmpRepo, log: (l) => finalLogs.push(l) },
    );
    expect(finalExit).toBe(0);
    const plan = JSON.parse(finalLogs.join('\n'));
    expect(plan.videoGen).toMatchObject({
      steps: 4,
      cfg: 1,
      shift: 5,
      useLightningLora: true,
    });
    expect(plan.lipSync).toMatchObject({ enabled: false, willRun: false });
    expect(plan.upscale.enabled).toBe(false);
    expect(plan.frameGen).toMatchObject({ enabled: true, inbetweens: 1 });

    const draftHumanLogs: string[] = [];
    const draftExit = await runCli(
      ['render', '--project', 'demo-ovr', '--stage', 'draft', '--dry-run'],
      { repoRoot: tmpRepo, log: (l) => draftHumanLogs.push(l) },
    );
    expect(draftExit).toBe(0);
    const humanOut = draftHumanLogs.join('\n');
    expect(humanOut).toContain('Render Dry-Run Plan');
    expect(humanOut).toContain(
      'Draft ready! Inspect the preview and, if the models/content/voices look good, finalize at full quality with: pnpm studio render --project demo-ovr --stage final',
    );
  });

  it('executes render --stage draft end-to-end offline with DI mocks, restores project.json for subsequent final render, writes stage metadata, and emits review-gate prompt', async () => {
    const tmpRepo = await mkdtemp(path.join(os.tmpdir(), 'frame-gen-render-live-'));
    cleanupDirs.push(tmpRepo);
    const { projectDir, manifestPath, manifestRaw } = await createDialogueRenderFixture(
      tmpRepo,
      'demo-live',
    );

    const generatedShots: string[] = [];
    const mockBackend: VideoGenBackend = {
      id: 'comfyui-wan22',
      label: 'Mock Wan 2.2',
      isAvailable: async () => true,
      generate: async (opts: VideoGenRunOptions) => {
        generatedShots.push(`${opts.shotId}:${opts.config.width}x${opts.config.height}x${opts.config.frames}`);
        await mkdir(opts.outputDir, { recursive: true });
        const framePath = path.join(opts.outputDir, '0001.png');
        const tinyPng = await sharp({
          create: { width: 16, height: 16, channels: 3, background: { r: 20, g: 30, b: 40 } },
        })
          .png()
          .toBuffer();
        await writeFile(framePath, tinyPng);
        return {
          framesDir: opts.outputDir,
          framePaths: [framePath],
          keyframesManifestPath: path.join(opts.outputDir, 'keyframes.json'),
          telemetryPath: path.join(opts.outputDir, 'videogen.json'),
          telemetry: {
            backend: 'comfyui-wan22',
            mode: opts.config.mode,
            model: opts.config.model ?? 'wan2.2-14b-fp8',
            gpuName: 'Mock RX 9070 XT',
            width: opts.config.width,
            height: opts.config.height,
            frames: opts.config.frames,
            fps: opts.config.fps ?? 16,
            steps: opts.config.steps ?? 4,
            seed: 777,
            totalWallTimeMs: 120,
            msPerGeneratedFrame: 2.5,
            framesDir: opts.outputDir,
          },
        };
      },
    };

    const exportedCalls: HeadlessExportOptions[] = [];
    const logs: string[] = [];
    const exitCode = await runCli(
      ['render', '--project', 'demo-live', '--stage', 'draft'],
      {
        repoRoot: tmpRepo,
        log: (l) => logs.push(l),
        videoGenBackend: mockBackend,
        runHeadlessExport: async (opts) => {
          exportedCalls.push(opts);
          const filename = opts.exportName ?? 'demo-live-draft.mp4';
          return {
            filename,
            savedPath: opts.outPath ?? path.join(tmpRepo, 'exports', filename),
            sizeBytes: 4096,
            durationMs: 250,
            browserPath: 'mock-msedge',
            url: 'http://127.0.0.1:43210/?project=demo-live',
            containerValid: true,
            container: {
              valid: true,
              sizeBytes: 4096,
              fastStart: true,
              hasFtyp: true,
              hasMoov: true,
              hasMdat: true,
              majorBrand: 'isom',
              minorVersion: 512,
              compatibleBrands: ['isom', 'iso2', 'avc1', 'mp41'],
              atoms: [
                { type: 'ftyp', offset: 0, size: 32 },
                { type: 'moov', offset: 32, size: 992 },
                { type: 'mdat', offset: 1024, size: 3072 },
              ],
              moovChildTypes: ['mvhd', 'trak'],
              trackCount: 1,
              errors: [],
            },
          };
        },
      },
    );

    expect(exitCode).toBe(0);
    expect(generatedShots).toEqual([
      'shot-jason:832x480x49',
      'shot-lucia:832x480x49',
    ]);
    expect(exportedCalls).toHaveLength(1);
    expect(exportedCalls[0]).toMatchObject({
      project: 'demo-live',
      resolution: '720p',
      fps: 30,
      cas: 0,
    });
    expect(existsSync(path.join(projectDir, '.render', 'stage-draft.json'))).toBe(true);
    expect(logs.join('\n')).toContain(
      'Draft ready! Inspect the preview and, if the models/content/voices look good, finalize at full quality with: pnpm studio render --project demo-live --stage final',
    );

    // Original project.json must be restored verbatim after draft export so final still gets 81f!
    expect(await readFile(manifestPath, 'utf8')).toBe(manifestRaw);

    const finalDryLogs: string[] = [];
    const finalDryExit = await runCli(
      ['render', '--project', 'demo-live', '--stage', 'final', '--dry-run', '--json'],
      { repoRoot: tmpRepo, log: (l) => finalDryLogs.push(l) },
    );
    expect(finalDryExit).toBe(0);
    const finalPlan = JSON.parse(finalDryLogs.join('\n'));
    expect(finalPlan.videoGen).toMatchObject({
      width: 1024,
      height: 576,
      frames: 81,
      steps: 20,
      useLightningLora: false,
    });

    // Even if draft export throws, original project.json is restored cleanly in finally.
    await expect(
      runCli(['render', '--project', 'demo-live', '--stage', 'draft'], {
        repoRoot: tmpRepo,
        log: () => {},
        videoGenBackend: mockBackend,
        runHeadlessExport: async () => {
          throw new Error('Simulated draft export crash');
        },
      }),
    ).rejects.toThrow(/Simulated draft export crash/);
    expect(await readFile(manifestPath, 'utf8')).toBe(manifestRaw);
  });

  it('executes lipsync probe --json and human table offline via DI probeLipSync mock', async () => {
    const tmpRepo = await mkdtemp(path.join(os.tmpdir(), 'frame-gen-lipsync-probe-'));
    cleanupDirs.push(tmpRepo);

    const mockProbes = [
      {
        backend: 'latentsync' as const,
        installed: false,
        repoDir: path.join(tmpRepo, '.runtime', 'lipsync', 'LatentSync'),
        weightsReady: false,
        pythonPath: path.join(tmpRepo, '.runtime', 'venv', 'Scripts', 'python.exe'),
        notes: ['Clone LatentSync into .runtime/lipsync/LatentSync'],
      },
      {
        backend: 'musetalk' as const,
        installed: true,
        repoDir: path.join(tmpRepo, '.runtime', 'lipsync', 'MuseTalk'),
        weightsReady: true,
        pythonPath: path.join(tmpRepo, '.runtime', 'venv', 'Scripts', 'python.exe'),
        notes: [],
      },
    ];

    const jsonLogs: string[] = [];
    const jsonExit = await runCli(['lipsync', 'probe', '--json'], {
      repoRoot: tmpRepo,
      log: (l) => jsonLogs.push(l),
      probeLipSync: async () => mockProbes,
    });
    expect(jsonExit).toBe(0);
    const parsed = JSON.parse(jsonLogs.join('\n'));
    expect(parsed.backends).toHaveLength(2);
    expect(parsed.backends[0].backend).toBe('latentsync');
    expect(parsed.backends[1]).toMatchObject({ backend: 'musetalk', installed: true, weightsReady: true });

    const filteredLogs: string[] = [];
    const filteredExit = await runCli(['lipsync', 'probe', '--backend', 'musetalk'], {
      repoRoot: tmpRepo,
      log: (l) => filteredLogs.push(l),
      probeLipSync: async () => mockProbes,
    });
    expect(filteredExit).toBe(0);
    const tableOut = filteredLogs.join('\n');
    expect(tableOut).toContain('musetalk');
    expect(tableOut).toContain('READY');
    expect(tableOut).not.toContain('latentsync');
  });

  it('executes lipsync run --project --shot --backend --json offline via DI runLipSync mock', async () => {
    const tmpRepo = await mkdtemp(path.join(os.tmpdir(), 'frame-gen-lipsync-run-'));
    cleanupDirs.push(tmpRepo);
    const { projectDir } = await createDialogueRenderFixture(tmpRepo, 'lip-demo');

    const capturedOpts: Array<{ backend?: string; shotIds?: readonly string[] }> = [];
    const logs: string[] = [];
    const exitCode = await runCli(
      ['lipsync', 'run', '--project', 'lip-demo', '--shot', 'shot-jason', '--backend', 'latentsync', '--json'],
      {
        repoRoot: tmpRepo,
        log: (l) => logs.push(l),
        runLipSync: async (opts) => {
          capturedOpts.push({ backend: opts.backend, shotIds: opts.shotIds });
          return {
            projectDir,
            backend: opts.backend ?? 'latentsync',
            processed: [
              {
                shotId: 'shot-jason',
                backend: 'latentsync',
                inputFramesDir: path.join(projectDir, '.videogen', 'shot-jason', 'frames'),
                outputFramesDir: path.join(projectDir, '.lipsync', 'shot-jason'),
                audioPath: path.join(projectDir, 'audio', 'voiceovers', 'jason-1.wav'),
                frameCount: 81,
                width: 1024,
                height: 576,
                durationMs: 4200,
                allRgb24: true,
                metadataPath: path.join(projectDir, '.lipsync', 'shot-jason', 'lipsync.json'),
              },
            ],
            skipped: [],
          };
        },
      },
    );

    expect(exitCode).toBe(0);
    expect(capturedOpts).toEqual([{ backend: 'latentsync', shotIds: ['shot-jason'] }]);
    const json = JSON.parse(logs.join('\n'));
    expect(json.backend).toBe('latentsync');
    expect(json.processed).toHaveLength(1);
    expect(json.processed[0]).toMatchObject({ shotId: 'shot-jason', allRgb24: true });
  });

  it('executes voice-clone doctor offline via DI execRunner mock (PASS and FAIL paths)', async () => {
    const tmpRepo = await mkdtemp(path.join(os.tmpdir(), 'frame-gen-vc-doctor-'));
    cleanupDirs.push(tmpRepo);

    const invokedArgs: string[][] = [];
    const passRunner: ExecRunner = async (_bin, args) => {
      invokedArgs.push([...args]);
      return {
        exitCode: 0,
        stdout: [
          '┌────────────────┬────────┬─────────────────────────────────┐',
          '│ Check          │ Status │ Details                         │',
          '├────────────────┼────────┼─────────────────────────────────┤',
          '│ Compute Device │ PASS   │ rocm (AMD Radeon RX 9070 XT)    │',
          '└────────────────┴────────┴─────────────────────────────────┘',
        ].join('\n'),
        stderr: '',
        durationMs: 42,
      };
    };

    const jsonLogs: string[] = [];
    const passExit = await runCli(
      ['voice-clone', 'doctor', '--device', 'rocm', '--bin', 'd:\\mock\\voice-cloner.exe', '--json'],
      { repoRoot: tmpRepo, log: (l) => jsonLogs.push(l), execRunner: passRunner },
    );
    expect(passExit).toBe(0);
    expect(invokedArgs).toEqual([['doctor', '--device', 'rocm']]);
    const parsed = JSON.parse(jsonLogs.join('\n'));
    expect(parsed).toMatchObject({
      ok: true,
      binaryPath: 'd:\\mock\\voice-cloner.exe',
      deviceSummary: 'rocm (AMD Radeon RX 9070 XT)',
      exitCode: 0,
    });

    const failRunner: ExecRunner = async () => ({
      exitCode: 1,
      stdout: '│ Compute Device │ FAIL   │ No GPU detected │',
      stderr: 'ROCm unavailable',
      durationMs: 15,
    });
    const failLogs: string[] = [];
    const failExit = await runCli(
      ['voice-clone', 'doctor', '--bin', 'd:\\mock\\voice-cloner.exe'],
      { repoRoot: tmpRepo, log: (l) => failLogs.push(l), execRunner: failRunner },
    );
    expect(failExit).toBe(1);
    expect(failLogs.join('\n')).toContain('Voice-Cloner Doctor: FAIL');
    expect(failLogs.join('\n')).toContain('ROCm unavailable');
  });

  it('executes voice-clone clone offline via DI execRunner mock and updates manifest cleanly', async () => {
    const tmpRepo = await mkdtemp(path.join(os.tmpdir(), 'frame-gen-vc-clone-'));
    cleanupDirs.push(tmpRepo);
    const { projectDir, manifestPath } = await createDialogueRenderFixture(tmpRepo, 'vc-demo');

    const jasonRef = path.join(projectDir, 'assets', 'jason_ref.wav');
    const luciaRef = path.join(projectDir, 'assets', 'lucia_ref.wav');
    await writeFile(jasonRef, buildSilentWav(1.0, 24000));
    await writeFile(luciaRef, buildSilentWav(1.0, 24000));

    const capturedArgs: string[][] = [];
    const mockRunner: ExecRunner = async (_bin, args) => {
      capturedArgs.push([...args]);
      // Write valid silent WAVs for every `-o <path>` argument passed to voice-cloner clone
      for (let i = 0; i < args.length; i++) {
        if (args[i] === '-o' && args[i + 1]) {
          await mkdir(path.dirname(args[i + 1]), { recursive: true });
          await writeFile(args[i + 1], buildSilentWav(1.5, 24000));
        }
      }
      return {
        exitCode: 0,
        stdout: 'Cloned 2 lines successfully.',
        stderr: '',
        durationMs: 310,
      };
    };

    const logs: string[] = [];
    const exitCode = await runCli(
      [
        'voice-clone',
        'clone',
        '--project',
        'vc-demo',
        '--ref',
        `JASON=${jasonRef}`,
        '--ref',
        `LUCIA=${luciaRef}`,
        '--variant',
        'original',
        '--exaggeration',
        '0.5',
        '--cfg-weight',
        '0.45',
        '--seed',
        '7',
        '--write-manifest',
        '--fit-shots',
        '--bin',
        'd:\\mock\\voice-cloner.exe',
        '--json',
      ],
      { repoRoot: tmpRepo, log: (l) => logs.push(l), execRunner: mockRunner },
    );

    expect(exitCode).toBe(0);
    expect(capturedArgs).toHaveLength(1);
    expect(capturedArgs[0]).toContain('--variant');
    expect(capturedArgs[0]).toContain('original');
    expect(capturedArgs[0]).toContain('--exaggeration');
    expect(capturedArgs[0]).toContain('--cfg-weight');
    expect(capturedArgs[0]).toContain(jasonRef);
    expect(capturedArgs[0]).toContain(luciaRef);

    const parsed = JSON.parse(logs.join('\n'));
    expect(parsed.outputs).toHaveLength(2);
    expect(parsed.hasTimingIssues).toBe(false);
    expect(parsed.manifestWritten).toBe(true);
    expect(parsed.manifestPath).toBe(manifestPath);
  });

  it('forwards options.casRegion into applyVfxOverlay for sub-viewport filmic/halation clipping', () => {
    const getImageDataRegions: Array<[number, number, number, number]> = [];
    const putImageDataCoords: Array<[number, number]> = [];

    const mockCtx = {
      save: () => {},
      restore: () => {},
      translate: () => {},
      scale: () => {},
      rotate: () => {},
      beginPath: () => {},
      rect: () => {},
      clip: () => {},
      fillRect: () => {},
      clearRect: () => {},
      drawImage: () => {},
      fillText: () => {},
      strokeText: () => {},
      measureText: () => ({ width: 20 }),
      createLinearGradient: () => ({ addColorStop: () => {} }),
      createRadialGradient: () => ({ addColorStop: () => {} }),
      getImageData: (x: number, y: number, w: number, h: number) => {
        getImageDataRegions.push([x, y, w, h]);
        const data = new Uint8ClampedArray(w * h * 4);
        for (let i = 0; i < data.length; i += 4) {
          data[i] = 240;
          data[i + 1] = 200;
          data[i + 2] = 160;
          data[i + 3] = 255;
        }
        return { data, width: w, height: h };
      },
      putImageData: (_img: unknown, x: number, y: number) => {
        putImageDataCoords.push([x, y]);
      },
      fillStyle: '#000',
      strokeStyle: '#000',
      lineWidth: 1,
      globalAlpha: 1,
      globalCompositeOperation: 'source-over',
      filter: 'none',
      font: '16px sans-serif',
      textAlign: 'left',
      textBaseline: 'alphabetic',
    } as unknown as Parameters<typeof renderProjectFrame>[0];

    const manifest = {
      version: 1 as const,
      id: 'sub-vp-test',
      title: 'Sub Viewport Test',
      theme: 'cinema-clean' as const,
      width: 640,
      height: 360,
      fps: 30 as const,
      defaultVfx: {
        filmicToneMap: 0.45,
        halation: 0.22,
        casSharpen: 0,
        bloom: 0,
        grain: 0,
        vignette: 0,
      },
      shots: [
        {
          id: 'title',
          type: 'title_card' as const,
          durationSec: 2,
          title: 'SUB-VIEWPORT',
        },
      ],
    };

    const subRegion = { x: 320, y: 180, width: 320, height: 180 };
    renderProjectFrame(mockCtx, 320, 180, 0.5, {
      manifest,
      resolveTheme: (id) => getTheme(id)!,
      casRegion: subRegion,
    });

    expect(getImageDataRegions).toEqual([[320, 180, 320, 180]]);
    expect(putImageDataCoords).toEqual([[320, 180]]);
  });
});

/* -------------------------------------------------------------------------- */
/* Stage 16b: Wan 2.2 S2V-14B CLI Wiring (videogen & render)                  */
/* -------------------------------------------------------------------------- */

async function createS2VRenderFixture(
  tmpRepo: string,
  projectId: string,
  options: { luciaMode?: 'i2v' | 's2v'; jasonAudioDurationSec?: number; luciaAudioDurationSec?: number } = {},
) {
  const luciaMode = options.luciaMode ?? 'i2v';
  const jasonDur = options.jasonAudioDurationSec ?? 3.9;
  const luciaDur = options.luciaAudioDurationSec ?? 3.4;

  const projectDir = path.join(tmpRepo, 'projects', projectId);
  const assetsDir = path.join(projectDir, 'assets');
  const voiceDir = path.join(projectDir, 'audio', 'voiceovers');
  const framesDir1 = path.join(projectDir, '.videogen', 'shot-jason', 'frames');
  const framesDir2 = path.join(projectDir, '.videogen', 'shot-lucia', 'frames');
  await mkdir(assetsDir, { recursive: true });
  await mkdir(voiceDir, { recursive: true });
  await mkdir(framesDir1, { recursive: true });
  await mkdir(framesDir2, { recursive: true });

  const tinyPng = await sharp({
    create: { width: 32, height: 18, channels: 3, background: { r: 40, g: 55, b: 80 } },
  })
    .png()
    .toBuffer();
  await writeFile(path.join(assetsDir, 'hero_jason.png'), tinyPng);
  await writeFile(path.join(assetsDir, 'hero_lucia.png'), tinyPng);
  await writeFile(path.join(framesDir1, '0001.png'), tinyPng);
  await writeFile(path.join(framesDir2, '0001.png'), tinyPng);
  await writeFile(path.join(voiceDir, 'jason-1.wav'), buildSilentWav(jasonDur, 24000));
  await writeFile(path.join(voiceDir, 'lucia-1.wav'), buildSilentWav(luciaDur, 24000));

  const manifest = {
    version: 1,
    id: projectId,
    title: 'Stage 16b S2V Dialogue Demo',
    theme: 'gta-photoreal',
    width: 1920,
    height: 1080,
    fps: 30,
    shots: [
      {
        id: 'shot-jason',
        label: 'Jason S2V',
        type: 'frame_sequence',
        framesDir: '.videogen/shot-jason/frames',
        frameCount: 65,
        sourceFps: 16,
        durationSec: 4.0,
        videoGen: {
          enabled: true,
          backend: 'comfyui-wan22',
          mode: 's2v',
          model: 'wan2.2-14b-fp8',
          prompt: 'Jason speaks naturally in warm practical lamp light',
          inputImage: 'assets/hero_jason.png',
          inputAudio: 'audio/voiceovers/jason-1.wav',
          width: 832,
          height: 480,
          frames: 65,
          fps: 16,
          steps: 4,
          cfg: 1,
          shift: 5,
          useLightningLora: true,
          tiledVae: true,
        },
      },
      {
        id: 'shot-lucia',
        label: luciaMode === 's2v' ? 'Lucia S2V' : 'Lucia I2V',
        type: 'frame_sequence',
        framesDir: '.videogen/shot-lucia/frames',
        frameCount: luciaMode === 's2v' ? 57 : 81,
        sourceFps: 16,
        durationSec: luciaMode === 's2v' ? 3.5 : 5.0,
        videoGen: {
          enabled: true,
          backend: 'comfyui-wan22',
          mode: luciaMode,
          model: 'wan2.2-14b-fp8',
          prompt: 'Lucia replies in warm practical lamp light',
          inputImage: 'assets/hero_lucia.png',
          ...(luciaMode === 's2v' ? { inputAudio: 'audio/voiceovers/lucia-1.wav' } : {}),
          width: 1024,
          height: 576,
          frames: luciaMode === 's2v' ? 57 : 81,
          fps: 16,
          steps: 4,
          cfg: 1,
          shift: 5,
          useLightningLora: true,
          tiledVae: true,
        },
      },
    ],
    audioTracks: [
      {
        id: 'vo_jason_1',
        type: 'external',
        role: 'voiceover',
        src: 'audio/voiceovers/jason-1.wav',
        startSec: 0.05,
        durationSec: jasonDur,
        shotId: 'shot-jason',
        gain: 0.96,
      },
      {
        id: 'vo_lucia_1',
        type: 'external',
        role: 'voiceover',
        src: 'audio/voiceovers/lucia-1.wav',
        startSec: 4.05,
        durationSec: luciaDur,
        shotId: 'shot-lucia',
        gain: 0.96,
      },
    ],
  };

  const manifestPath = path.join(projectDir, 'project.json');
  const manifestRaw = `${JSON.stringify(manifest, null, 2)}\n`;
  await writeFile(manifestPath, manifestRaw, 'utf8');
  return { projectDir, manifestPath, manifestRaw };
}

describe('Stage 16b CLI: Wan 2.2 S2V-14B wiring (videogen & render)', () => {
  it('documents S2V flags in formatCliHelp() and parses s2v / --audio / --auto-s2v CLI flags', () => {
    const help = formatCliHelp();
    expect(help).toContain('videogen setup [--mode t2v|i2v|s2v|ti2v-5b|all]');
    expect(help).toContain('--mode <t2v|i2v|s2v>');
    expect(help).toContain('[--audio <path>]');
    expect(help).toContain('[--auto-s2v]');

    expect(parseCliArgs(['videogen', 'setup', '--mode', 's2v'])).toEqual({
      command: 'videogen-setup',
      mode: 's2v',
      runtimeDir: undefined,
      gpuVendor: 'auto',
      force: false,
    });
    expect(parseCliArgs(['videogen', 'setup', '--mode', 'all', '--gpu', 'amd'])).toEqual({
      command: 'videogen-setup',
      mode: 'all',
      runtimeDir: undefined,
      gpuVendor: 'amd',
      force: false,
    });

    const s2vGen = parseCliArgs([
      'videogen',
      'generate',
      '--project',
      'demo',
      '--shot',
      'dialogue-1',
      '--mode',
      's2v',
      '--image',
      'assets/hero.png',
      '--audio',
      'audio/voiceovers/line1.wav',
      '--frames',
      '65',
      '--steps',
      '1',
    ]);
    expect(s2vGen).toMatchObject({
      command: 'videogen-generate',
      project: 'demo',
      shot: 'dialogue-1',
      mode: 's2v',
      image: 'assets/hero.png',
      audio: 'audio/voiceovers/line1.wav',
      frames: 65,
      steps: 1,
    });

    const renderAutoS2V = parseCliArgs([
      'render',
      '--project',
      'demo',
      '--stage',
      'draft',
      '--auto-s2v',
      '--dry-run',
      '--json',
    ]);
    expect(renderAutoS2V).toMatchObject({
      command: 'render',
      project: 'demo',
      stage: 'draft',
      autoS2V: true,
      dryRun: true,
      json: true,
    });
  });

  it('executes videogen setup --mode s2v and --mode all forwarding exact setup mode and reporting [s2v] status', async () => {
    const tmpRuntime = await mkdtemp(path.join(os.tmpdir(), 'frame-gen-vg-setup-s2v-'));
    cleanupDirs.push(tmpRuntime);

    const capturedModes: Array<string | undefined> = [];
    const runSetupWithMode = async (modeArg: 's2v' | 'all') => {
      const logs: string[] = [];
      const exit = await runCli(
        ['videogen', 'setup', '--mode', modeArg, '--runtime-dir', tmpRuntime],
        {
          log: (l) => logs.push(l),
          setupVideoGen: async (opts) => {
            capturedModes.push(opts?.mode);
            const paths = resolveVideoGenRuntimePaths(
              opts?.repoRoot ?? tmpRuntime,
              opts?.runtimeDir,
            );
            return {
              paths,
              env: buildRuntimeEnv(paths.runtimeDir),
              mode: opts?.mode ?? 't2v',
              comfyCloned: false,
              venvCreated: false,
              torchInstalled: false,
              downloads: [],
              models: inspectInstalledWan22Models(paths.runtimeDir),
              rocm: {
                available: true,
                pythonPath: paths.venvPython,
                torchVersion: '2.13.0+rocm10.0.0',
                gpuCount: 1,
                gpuName: 'AMD Radeon RX 9070 XT',
              },
              warnings: [],
            };
          },
        },
      );
      return { exit, output: logs.join('\n') };
    };

    const s2vRes = await runSetupWithMode('s2v');
    expect(s2vRes.exit).toBe(0);
    expect(s2vRes.output).toContain('mode=s2v');
    expect(s2vRes.output).toContain('[s2v] 0/2 (INCOMPLETE)');

    const allRes = await runSetupWithMode('all');
    expect(allRes.exit).toBe(0);
    expect(allRes.output).toContain('mode=all');
    expect(allRes.output).toContain('[s2v] 0/2 (INCOMPLETE)');

    expect(capturedModes).toEqual(['s2v', 'all']);
  });

  it('surfaces s2v model readiness in videogen probe human-readable and --json outputs', async () => {
    const tmpRuntime = await mkdtemp(path.join(os.tmpdir(), 'frame-gen-vg-probe-s2v-'));
    cleanupDirs.push(tmpRuntime);

    const modelsDir = path.join(tmpRuntime, 'ComfyUI', 'models');
    for (const spec of WAN22_MODEL_CATALOG) {
      if (spec.group === 'shared' || spec.group === 's2v') {
        const dest = path.join(modelsDir, ...spec.relativePath.split('/'));
        await mkdir(path.dirname(dest), { recursive: true });
        await writeFile(dest, Buffer.alloc(1024, 1));
      }
    }

    const mockRocmProbe = async (rtDir: string) => ({
      available: true,
      pythonPath: path.join(rtDir, 'venv', 'Scripts', 'python.exe'),
      torchVersion: '2.13.0+rocm10.0.0',
      hipVersion: '7.1.0',
      gpuCount: 1,
      gpuName: 'AMD Radeon RX 9070 XT',
      vramMb: 16384,
    });

    const textLogs: string[] = [];
    const textExit = await runCli(['videogen', 'probe', '--runtime-dir', tmpRuntime], {
      log: (l) => textLogs.push(l),
      probeRocm: mockRocmProbe,
    });
    expect(textExit).toBe(0);
    const textOut = textLogs.join('\n');
    expect(textOut).toContain('[shared] 2/2 (COMPLETE)');
    expect(textOut).toContain('[s2v] 2/2 (COMPLETE)');
    expect(textOut).toContain('diffusion_models/wan2.2_s2v_14B_fp8_scaled.safetensors');
    expect(textOut).toContain('audio_encoders/wav2vec2_large_english_fp16.safetensors');
    expect(textOut).toContain('Ready modes (4-step LightX2V LoRA): s2v');
    expect(textOut).toContain('Base ready modes (without LoRA):    s2v');

    const jsonLogs: string[] = [];
    const jsonExit = await runCli(['videogen', 'probe', '--runtime-dir', tmpRuntime, '--json'], {
      log: (l) => jsonLogs.push(l),
      probeRocm: mockRocmProbe,
    });
    expect(jsonExit).toBe(0);
    const parsedJson = JSON.parse(jsonLogs.join('\n'));
    expect(parsedJson.models.s2v.complete).toBe(true);
    expect(parsedJson.models.s2v.installed).toHaveLength(2);
    expect(parsedJson.models.readyModes).toContain('s2v');
    expect(parsedJson.models.baseReadyModes).toContain('s2v');
  });

  it('resolves project-relative, repo-relative, and manifest inputAudio on videogen generate --mode s2v', async () => {
    const tmpRepo = await mkdtemp(path.join(os.tmpdir(), 'frame-gen-vg-gen-s2v-'));
    cleanupDirs.push(tmpRepo);

    const projectDir = path.join(tmpRepo, 'projects', 's2v-cli-demo');
    const assetsDir = path.join(projectDir, 'assets');
    const voiceDir = path.join(projectDir, 'audio', 'voiceovers');
    const sharedAudioDir = path.join(tmpRepo, 'projects', 'shared-bank', 'audio');
    await mkdir(assetsDir, { recursive: true });
    await mkdir(voiceDir, { recursive: true });
    await mkdir(sharedAudioDir, { recursive: true });

    const heroImg = path.join(assetsDir, 'hero.png');
    const projAudio = path.join(voiceDir, 'line1.wav');
    const crossRepoAudio = path.join(sharedAudioDir, 'cross_line.wav');
    await writeFile(heroImg, Buffer.from([137, 80, 78, 71, 13, 10, 26, 10]));
    await writeFile(projAudio, buildSilentWav(2.0, 24000));
    await writeFile(crossRepoAudio, buildSilentWav(1.5, 24000));

    await writeFile(
      path.join(projectDir, 'project.json'),
      JSON.stringify(
        {
          version: 1,
          id: 's2v-cli-demo',
          title: 'S2V CLI Demo',
          theme: 'gta-photoreal',
          width: 1920,
          height: 1080,
          fps: 30,
          shots: [
            {
              id: 'manifest-s2v',
              type: 'frame_sequence',
              framesDir: '.videogen/manifest-s2v/frames',
              frameCount: 33,
              sourceFps: 16,
              videoGen: {
                enabled: true,
                mode: 's2v',
                prompt: 'Character delivers dialogue line naturally',
                inputImage: 'assets/hero.png',
                inputAudio: 'audio/voiceovers/line1.wav',
                width: 832,
                height: 480,
                frames: 33,
                fps: 16,
                steps: 4,
                cfg: 1.0,
                shift: 5.0,
                useLightningLora: true,
                tiledVae: true,
              },
            },
          ],
        },
        null,
        2,
      ),
      'utf8',
    );

    const calls: VideoGenRunOptions[] = [];
    const mockBackend: VideoGenBackend = {
      id: 'comfyui-wan22',
      label: 'Mock Wan 2.2 S2V',
      isAvailable: async () => true,
      generate: async (opts) => {
        calls.push(opts);
        await mkdir(opts.outputDir, { recursive: true });
        const framePaths: string[] = [];
        for (let i = 0; i < 5; i++) {
          const p = path.join(opts.outputDir, `${String(i + 1).padStart(4, '0')}.png`);
          await writeFile(p, Buffer.from([137, 80, 78, 71, 13, 10, 26, 10]));
          framePaths.push(p);
        }
        return {
          framesDir: opts.outputDir,
          framePaths,
          keyframesManifestPath: path.join(opts.outputDir, 'keyframes.json'),
          telemetryPath: path.join(opts.outputDir, 'videogen.json'),
          telemetry: {
            backend: 'comfyui-wan22',
            mode: opts.config.mode,
            model: opts.config.model ?? 'wan2.2-14b-fp8',
            gpuName: 'AMD Radeon RX 9070 XT',
            width: opts.config.width,
            height: opts.config.height,
            frames: 5,
            fps: opts.config.fps ?? 16,
            steps: opts.config.steps ?? 4,
            seed: opts.config.seed ?? 42,
            totalWallTimeMs: 2500,
            msPerGeneratedFrame: 500,
            framesDir: opts.outputDir,
          },
        };
      },
    };

    // 1. Existing manifest S2V shot: resolves shot.videoGen.inputAudio & inputImage relative to projectDir
    const exitA = await runCli(
      ['videogen', 'generate', '--project', 's2v-cli-demo', '--shot', 'manifest-s2v'],
      { repoRoot: tmpRepo, log: () => {}, videoGenBackend: mockBackend },
    );
    expect(exitA).toBe(0);
    expect(calls[0].config.mode).toBe('s2v');
    expect(calls[0].config.inputImage).toBe(heroImg);
    expect(calls[0].config.inputAudio).toBe(projAudio);

    let savedManifest = JSON.parse(await readFile(path.join(projectDir, 'project.json'), 'utf8'));
    expect(validateProjectManifest(savedManifest).valid).toBe(true);
    const persistedS2V = savedManifest.shots.find(
      (s: { id: string }) => s.id === 'manifest-s2v',
    ) as FrameSequenceShot;
    expect(persistedS2V.videoGen?.inputImage).toBe('assets/hero.png');
    expect(persistedS2V.videoGen?.inputAudio).toBe('audio/voiceovers/line1.wav');

    // 2. Repo-relative --audio resolves against repoRoot
    const exitB = await runCli(
      [
        'videogen',
        'generate',
        '--project',
        's2v-cli-demo',
        '--shot',
        'cross-s2v',
        '--mode',
        's2v',
        '--prompt',
        'Cross-repo audio test',
        '--image',
        'assets/hero.png',
        '--audio',
        'projects/shared-bank/audio/cross_line.wav',
      ],
      { repoRoot: tmpRepo, log: () => {}, videoGenBackend: mockBackend },
    );
    expect(exitB).toBe(0);
    expect(calls[1].config.mode).toBe('s2v');
    expect(calls[1].config.inputImage).toBe(heroImg);
    expect(calls[1].config.inputAudio).toBe(crossRepoAudio);

    // 3. Switching back to --mode t2v drops stale inputImage and inputAudio cleanly
    const exitC = await runCli(
      [
        'videogen',
        'generate',
        '--project',
        's2v-cli-demo',
        '--shot',
        'manifest-s2v',
        '--mode',
        't2v',
      ],
      { repoRoot: tmpRepo, log: () => {}, videoGenBackend: mockBackend },
    );
    expect(exitC).toBe(0);
    expect(calls[2].config.inputAudio).toBeUndefined();
    savedManifest = JSON.parse(await readFile(path.join(projectDir, 'project.json'), 'utf8'));
    expect(validateProjectManifest(savedManifest).valid).toBe(true);
    const switched = savedManifest.shots.find(
      (s: { id: string }) => s.id === 'manifest-s2v',
    ) as FrameSequenceShot;
    expect(switched.videoGen?.inputAudio).toBeUndefined();
    expect(switched.videoGen?.inputImage).toBeUndefined();
  });

  it('preserves real-time 4k+1 S2V frame counts + 4-step LoRA and inputAudio in render --stage draft --dry-run', async () => {
    const tmpRepo = await mkdtemp(path.join(os.tmpdir(), 'frame-gen-render-s2v-draft-'));
    cleanupDirs.push(tmpRepo);
    const { manifestPath, manifestRaw } = await createS2VRenderFixture(
      tmpRepo,
      'demo-s2v-draft',
      { luciaMode: 'i2v', jasonAudioDurationSec: 3.9 },
    );

    const jsonLogs: string[] = [];
    const jsonExit = await runCli(
      ['render', '--project', 'demo-s2v-draft', '--stage', 'draft', '--dry-run', '--json'],
      { repoRoot: tmpRepo, log: (l) => jsonLogs.push(l) },
    );
    expect(jsonExit).toBe(0);
    expect(await readFile(manifestPath, 'utf8')).toBe(manifestRaw);

    const plan = JSON.parse(jsonLogs.join('\n'));
    // 3.9s @ 16 FPS -> ceil(62.4) + 1 = 64 -> snapped 4k+1 = 65 frames (NOT clamped to draft 49f)
    expect(plan.videoGen).toMatchObject({
      enabled: true,
      width: 832,
      height: 480,
      frames: 65,
      steps: 4,
      cfg: 1,
      shift: 5,
      useLightningLora: true,
      s2vShotIds: ['shot-jason'],
    });
    const vgStage = plan.stages[0];
    expect(vgStage.shots).toEqual([
      expect.objectContaining({
        shotId: 'shot-jason',
        mode: 's2v',
        inputAudio: 'audio/voiceovers/jason-1.wav',
        frames: 65,
        width: 832,
        height: 480,
        useLightningLora: true,
        steps: 4,
      }),
      expect.objectContaining({
        shotId: 'shot-lucia',
        mode: 'i2v',
        frames: 49,
        width: 832,
        height: 480,
        useLightningLora: true,
        steps: 4,
      }),
    ]);

    // Human-readable dry-run shows S2V shot details with real-time frames & inputAudio
    const textLogs: string[] = [];
    const textExit = await runCli(
      ['render', '--project', 'demo-s2v-draft', '--stage', 'draft', '--dry-run'],
      { repoRoot: tmpRepo, log: (l) => textLogs.push(l) },
    );
    expect(textExit).toBe(0);
    const textOut = textLogs.join('\n');
    expect(textOut).toContain('shot-jason: S2V 832x480, 65f @ 16 FPS, audio=audio/voiceovers/jason-1.wav');
    expect(textOut).toContain('shot-lucia: I2V 832x480, 49f @ 16 FPS');
  });

  it('skips redundant lipsync on S2V shots in render --stage final --dry-run while keeping lipsync for non-S2V shots, and skips stage when all dialogue shots are S2V', async () => {
    const tmpRepo = await mkdtemp(path.join(os.tmpdir(), 'frame-gen-render-s2v-final-'));
    cleanupDirs.push(tmpRepo);

    // Case A: Mixed (shot-jason = s2v, shot-lucia = i2v)
    await createS2VRenderFixture(tmpRepo, 'demo-s2v-mixed', { luciaMode: 'i2v' });
    const mixedLogs: string[] = [];
    const mixedExit = await runCli(
      ['render', '--project', 'demo-s2v-mixed', '--stage', 'final', '--dry-run', '--json'],
      { repoRoot: tmpRepo, log: (l) => mixedLogs.push(l) },
    );
    expect(mixedExit).toBe(0);
    const mixedPlan = JSON.parse(mixedLogs.join('\n'));
    expect(mixedPlan.lipSync).toMatchObject({
      enabled: true,
      willRun: true,
      backend: 'latentsync',
      dialogueShotIds: ['shot-lucia'],
      skippedNativeS2VShotIds: ['shot-jason'],
    });
    expect(mixedPlan.stages[1]).toMatchObject({
      stage: 'lipsync',
      enabled: true,
      dialogueShotIds: ['shot-lucia'],
      skippedNativeS2VShotIds: ['shot-jason'],
    });
    expect(mixedPlan.stages[1].summary).toContain('shot-lucia');
    expect(mixedPlan.stages[1].summary).toContain('native Wan 2.2 S2V');

    // Case B: All dialogue shots are native S2V -> Stage 2 lipsync is skipped completely
    await createS2VRenderFixture(tmpRepo, 'demo-s2v-all', { luciaMode: 's2v' });
    const allLogs: string[] = [];
    const allExit = await runCli(
      ['render', '--project', 'demo-s2v-all', '--stage', 'final', '--dry-run', '--json'],
      { repoRoot: tmpRepo, log: (l) => allLogs.push(l) },
    );
    expect(allExit).toBe(0);
    const allPlan = JSON.parse(allLogs.join('\n'));
    expect(allPlan.lipSync).toMatchObject({
      enabled: true,
      willRun: false,
      dialogueShotIds: [],
      skippedNativeS2VShotIds: ['shot-jason', 'shot-lucia'],
    });
    expect(allPlan.stages[1]).toMatchObject({
      stage: 'lipsync',
      enabled: false,
      dialogueShotIds: [],
      skippedNativeS2VShotIds: ['shot-jason', 'shot-lucia'],
    });
    expect(allPlan.stages[1].summary).toMatch(/Skipped.*native Wan 2\.2 S2V/i);
  });

  it('promotes I2V dialogue shots to native S2V with --auto-s2v on render and skips Stage 2 lipsync', async () => {
    const tmpRepo = await mkdtemp(path.join(os.tmpdir(), 'frame-gen-render-auto-s2v-'));
    cleanupDirs.push(tmpRepo);
    await createDialogueRenderFixture(tmpRepo, 'demo-auto-s2v');

    const logs: string[] = [];
    const exitCode = await runCli(
      ['render', '--project', 'demo-auto-s2v', '--stage', 'final', '--auto-s2v', '--dry-run', '--json'],
      { repoRoot: tmpRepo, log: (l) => logs.push(l) },
    );
    expect(exitCode).toBe(0);

    const plan = JSON.parse(logs.join('\n'));
    expect(plan.videoGen.s2vShotIds).toEqual(['shot-jason', 'shot-lucia']);
    expect(plan.stages[0].shots).toEqual([
      expect.objectContaining({
        shotId: 'shot-jason',
        mode: 's2v',
        inputAudio: 'audio/voiceovers/jason-1.wav',
      }),
      expect.objectContaining({
        shotId: 'shot-lucia',
        mode: 's2v',
        inputAudio: 'audio/voiceovers/lucia-1.wav',
      }),
    ]);
    expect(plan.lipSync).toMatchObject({
      willRun: false,
      dialogueShotIds: [],
      skippedNativeS2VShotIds: ['shot-jason', 'shot-lucia'],
    });
    expect(plan.stages[1].enabled).toBe(false);
    expect(plan.stages[1].summary).toMatch(/native Wan 2\.2 S2V/i);
  });

  it('resolves inputImage & inputAudio for S2V shots in live render --stage final and runs lipsync only on non-S2V shots', async () => {
    const tmpRepo = await mkdtemp(path.join(os.tmpdir(), 'frame-gen-render-s2v-live-'));
    cleanupDirs.push(tmpRepo);
    const { projectDir } = await createS2VRenderFixture(tmpRepo, 'demo-s2v-live', {
      luciaMode: 'i2v',
    });

    const generatedConfigs: Array<{
      shotId: string;
      mode: string;
      inputImage?: string;
      inputAudio?: string;
    }> = [];
    const tinyPng = await sharp({
      create: { width: 16, height: 16, channels: 3, background: { r: 20, g: 30, b: 40 } },
    })
      .png()
      .toBuffer();

    const mockBackend: VideoGenBackend = {
      id: 'comfyui-wan22',
      label: 'Mock Wan 2.2',
      isAvailable: async () => true,
      generate: async (opts: VideoGenRunOptions) => {
        generatedConfigs.push({
          shotId: opts.shotId,
          mode: opts.config.mode,
          inputImage: opts.config.inputImage,
          inputAudio: opts.config.inputAudio,
        });
        await mkdir(opts.outputDir, { recursive: true });
        const framePath = path.join(opts.outputDir, '0001.png');
        await writeFile(framePath, tinyPng);
        return {
          framesDir: opts.outputDir,
          framePaths: [framePath],
          keyframesManifestPath: path.join(opts.outputDir, 'keyframes.json'),
          telemetryPath: path.join(opts.outputDir, 'videogen.json'),
          telemetry: {
            backend: 'comfyui-wan22',
            mode: opts.config.mode,
            model: opts.config.model ?? 'wan2.2-14b-fp8',
            gpuName: 'Mock RX 9070 XT',
            width: opts.config.width,
            height: opts.config.height,
            frames: opts.config.frames,
            fps: opts.config.fps ?? 16,
            steps: opts.config.steps ?? 4,
            seed: 42,
            totalWallTimeMs: 100,
            msPerGeneratedFrame: 2,
            framesDir: opts.outputDir,
          },
        };
      },
    };

    const lipSyncCalls: Array<readonly string[] | undefined> = [];
    const exitCode = await runCli(
      [
        'render',
        '--project',
        'demo-s2v-live',
        '--stage',
        'final',
        '--fast-lora',
        '--upscale',
        'none',
      ],
      {
        repoRoot: tmpRepo,
        log: () => {},
        videoGenBackend: mockBackend,
        runLipSync: async (opts) => {
          lipSyncCalls.push(opts.shotIds);
          const outDir = path.join(projectDir, '.lipsync', 'shot-lucia');
          await mkdir(outDir, { recursive: true });
          await writeFile(path.join(outDir, '0001.png'), tinyPng);
          return {
            projectDir,
            backend: opts.backend ?? 'latentsync',
            processed: [
              {
                shotId: 'shot-lucia',
                backend: 'latentsync',
                inputFramesDir: path.join(projectDir, '.videogen', 'shot-lucia', 'frames'),
                outputFramesDir: outDir,
                audioPath: path.join(projectDir, 'audio', 'voiceovers', 'lucia-1.wav'),
                frameCount: 1,
                width: 16,
                height: 16,
                durationMs: 50,
                allRgb24: true,
                metadataPath: path.join(outDir, 'lipsync.json'),
              },
            ],
            skipped: [],
          };
        },
        runFrameGen: async (opts) => {
          const variantId = 'rife-v4.26_m1';
          const shotManifest = {
            version: 1 as const,
            shotId: opts.shotId,
            sourcePath: opts.sourcePath,
            sourceFps: opts.sourceFps,
            keyframeCount: opts.keyframePaths.length,
            keyframesDir: opts.keyframesDir ?? opts.sourcePath,
            defaultVariantId: variantId,
            variants: [],
          };
          return {
            index: {
              version: 1,
              projectId: opts.projectId,
              updatedAt: new Date().toISOString(),
              shots: { [opts.shotId]: shotManifest },
            },
            shotManifest,
            variants: [],
            indexPath: path.join(opts.projectDir, '.framegen', 'index.json'),
            reportMarkdown: '',
          };
        },
        runHeadlessExport: async (opts) => ({
          filename: opts.exportName ?? 'demo-s2v-live-final.mp4',
          savedPath: opts.outPath ?? path.join(tmpRepo, 'exports', 'demo-s2v-live-final.mp4'),
          sizeBytes: 4096,
          durationMs: 120,
          browserPath: 'mock-msedge',
          url: 'http://127.0.0.1:43210/?project=demo-s2v-live',
          containerValid: true,
          container: {
            valid: true,
            sizeBytes: 4096,
            fastStart: true,
            hasFtyp: true,
            hasMoov: true,
            hasMdat: true,
            majorBrand: 'isom',
            minorVersion: 512,
            compatibleBrands: ['isom', 'iso2', 'avc1', 'mp41'],
            atoms: [
              { type: 'ftyp', offset: 0, size: 32 },
              { type: 'moov', offset: 32, size: 992 },
              { type: 'mdat', offset: 1024, size: 3072 },
            ],
            moovChildTypes: ['mvhd', 'trak'],
            trackCount: 1,
            errors: [],
          },
        }),
      },
    );

    expect(exitCode).toBe(0);
    expect(generatedConfigs).toEqual([
      {
        shotId: 'shot-jason',
        mode: 's2v',
        inputImage: path.join(projectDir, 'assets', 'hero_jason.png'),
        inputAudio: path.join(projectDir, 'audio', 'voiceovers', 'jason-1.wav'),
      },
      {
        shotId: 'shot-lucia',
        mode: 'i2v',
        inputImage: path.join(projectDir, 'assets', 'hero_lucia.png'),
        inputAudio: undefined,
      },
    ]);
    // Lip-sync MUST be called ONLY for the non-S2V shot ('shot-lucia'), excluding native S2V ('shot-jason')
    expect(lipSyncCalls).toEqual([['shot-lucia']]);
  });

  it('supports multi-shot videogen generate batch (omitted --shot and comma-separated --shot a,b)', async () => {
    const parsedAll = parseCliArgs(['videogen', 'generate', '--project', 'batch-demo']);
    expect(parsedAll).toMatchObject({ command: 'videogen-generate', project: 'batch-demo' });
    expect((parsedAll as { shot?: string }).shot).toBeUndefined();

    const parsedList = parseCliArgs([
      'videogen',
      'generate',
      '--project',
      'batch-demo',
      '--shot',
      'shot-jason,shot-lucia',
    ]);
    expect(parsedList).toMatchObject({
      command: 'videogen-generate',
      project: 'batch-demo',
      shot: 'shot-jason',
      shots: ['shot-jason', 'shot-lucia'],
    });

    const tmpRepo = await mkdtemp(path.join(os.tmpdir(), 'frame-gen-vg-batch-'));
    cleanupDirs.push(tmpRepo);
    await createS2VRenderFixture(tmpRepo, 'batch-demo', { luciaMode: 'i2v' });

    const generatedShotIds: string[] = [];
    const mockBackend: VideoGenBackend = {
      id: 'comfyui-wan22',
      label: 'Mock Batch Backend',
      isAvailable: async () => true,
      generate: async (opts) => {
        generatedShotIds.push(opts.shotId);
        await mkdir(opts.outputDir, { recursive: true });
        const framePaths: string[] = [];
        for (let i = 1; i <= 5; i++) {
          const p = path.join(opts.outputDir, `${String(i).padStart(4, '0')}.png`);
          await writeFile(p, 'mock-png');
          framePaths.push(p);
        }
        return {
          framesDir: opts.outputDir,
          framePaths,
          keyframesManifestPath: path.join(opts.outputDir, 'keyframes.json'),
          telemetryPath: path.join(opts.outputDir, 'videogen.json'),
          telemetry: {
            backend: 'comfyui-wan22',
            mode: opts.config.mode,
            model: opts.config.model ?? 'wan2.2-14b-fp8',
            gpuName: 'Mock RX 9070 XT',
            width: opts.config.width,
            height: opts.config.height,
            frames: 5,
            fps: opts.config.fps ?? 16,
            steps: opts.config.steps ?? 4,
            seed: 42,
            totalWallTimeMs: 100,
            msPerGeneratedFrame: 20,
            framesDir: opts.outputDir,
          },
        };
      },
    };

    const exitCode = await runCli(['videogen', 'generate', '--project', 'batch-demo'], {
      repoRoot: tmpRepo,
      log: () => {},
      videoGenBackend: mockBackend,
    });
    expect(exitCode).toBe(0);
    expect(generatedShotIds).toEqual(['shot-jason', 'shot-lucia']);
  });
});
