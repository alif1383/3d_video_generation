import { createHash } from 'node:crypto';
import http from 'node:http';
import type { AddressInfo } from 'node:net';
import { mkdir, mkdtemp, readFile, rm, writeFile } from 'node:fs/promises';
import os from 'node:os';
import path from 'node:path';
import sharp from 'sharp';
import { afterEach, describe, expect, it } from 'vitest';
import type { KeyframesManifest, VideoGenBackend, VideoGenTelemetry } from '../../src/core/types.js';
import { readPngColorType } from '../../src/framegen/rifeNcnn.js';
import {
  ComfyExecutionError,
  ComfyUiWan22Backend,
  DEFAULT_VIDEOGEN_BACKEND_ID,
  ensureComfyServerRunning,
  getVideoGenBackend,
  listVideoGenBackends,
  registerVideoGenBackend,
  requireVideoGenBackend,
  resetVideoGenBackends,
  unregisterVideoGenBackend,
  uploadAudioToComfy,
  type ComfyWorkflowGraph,
} from '../../src/videogen/index.js';

interface MockComfyState {
  uploadedBodies: Buffer[];
  submittedPrompts: Array<{ promptId: string; workflow: ComfyWorkflowGraph; clientId?: string }>;
  historyPollCount: Map<string, number>;
  pollsBeforeReady: number;
  executionErrorForPrompt?: {
    nodeId: string;
    nodeType: string;
    exceptionType: string;
    exceptionMessage: string;
  };
  rejectPromptWith400?: { message: string; nodeErrors?: Record<string, unknown> };
  neverCompletePrompt?: boolean;
  serverReady: boolean;
  frameBuffers: Map<string, Buffer>;
}

interface MockComfyServer {
  baseUrl: string;
  port: number;
  state: MockComfyState;
  close: () => Promise<void>;
}

const tempDirs: string[] = [];
const activeServers: MockComfyServer[] = [];

async function makeTempDir(prefix: string): Promise<string> {
  const dir = await mkdtemp(path.join(os.tmpdir(), prefix));
  tempDirs.push(dir);
  return dir;
}

async function createRgba32Png(
  width: number,
  height: number,
  r: number,
  g: number,
  b: number,
): Promise<Buffer> {
  const raw = Buffer.alloc(width * height * 4);
  for (let i = 0; i < width * height; i++) {
    raw[i * 4] = r;
    raw[i * 4 + 1] = g;
    raw[i * 4 + 2] = b;
    raw[i * 4 + 3] = 255;
  }
  return await sharp(raw, { raw: { width, height, channels: 4 } })
    .png({ compressionLevel: 1, palette: false })
    .toBuffer();
}

async function startMockComfyServer(options?: {
  frameCount?: number;
  width?: number;
  height?: number;
  pollsBeforeReady?: number;
  initiallyReady?: boolean;
}): Promise<MockComfyServer> {
  const frameCount = options?.frameCount ?? 5;
  const width = options?.width ?? 64;
  const height = options?.height ?? 48;
  const frameBuffers = new Map<string, Buffer>();

  for (let i = 0; i < frameCount; i++) {
    const filename = `framegen_out_${String(i + 1).padStart(5, '0')}_.png`;
    // Intentionally return 32-bit RGBA (colorType=6) PNGs to prove normalization to 24-bit RGB (colorType=2)!
    const rgbaPng = await createRgba32Png(width, height, 20 + i * 35, 80 + i * 20, 200 - i * 25);
    frameBuffers.set(filename, rgbaPng);
  }

  const state: MockComfyState = {
    uploadedBodies: [],
    submittedPrompts: [],
    historyPollCount: new Map(),
    pollsBeforeReady: options?.pollsBeforeReady ?? 2,
    serverReady: options?.initiallyReady ?? true,
    frameBuffers,
  };

  let promptCounter = 0;

  const server = http.createServer((req, res) => {
    const url = new URL(req.url ?? '/', 'http://127.0.0.1');

    if (!state.serverReady) {
      res.writeHead(503, { 'Content-Type': 'application/json' });
      res.end(JSON.stringify({ error: 'booting' }));
      return;
    }

    if (req.method === 'GET' && url.pathname === '/system_stats') {
      res.writeHead(200, { 'Content-Type': 'application/json' });
      res.end(
        JSON.stringify({
          system: { os: 'win32', comfyui_version: '0.3.42' },
          devices: [
            {
              name: 'AMD Radeon RX 9070 XT',
              type: 'cuda',
              index: 0,
              vram_total: 16 * 1024 * 1024 * 1024,
              vram_free: 4 * 1024 * 1024 * 1024,
              torch_vram_total: 12 * 1024 * 1024 * 1024,
              torch_vram_free: 2 * 1024 * 1024 * 1024,
            },
          ],
        }),
      );
      return;
    }

    if (req.method === 'POST' && url.pathname === '/upload/image') {
      const chunks: Buffer[] = [];
      req.on('data', (chunk: Buffer) => chunks.push(chunk));
      req.on('end', () => {
        const body = Buffer.concat(chunks);
        state.uploadedBodies.push(body);
        res.writeHead(200, { 'Content-Type': 'application/json' });
        res.end(
          JSON.stringify({
            name: 'uploaded_hero_still.png',
            subfolder: '',
            type: 'input',
          }),
        );
      });
      return;
    }

    if (req.method === 'POST' && url.pathname === '/prompt') {
      const chunks: Buffer[] = [];
      req.on('data', (chunk: Buffer) => chunks.push(chunk));
      req.on('end', () => {
        if (state.rejectPromptWith400) {
          res.writeHead(400, { 'Content-Type': 'application/json' });
          res.end(
            JSON.stringify({
              error: { message: state.rejectPromptWith400.message },
              node_errors: state.rejectPromptWith400.nodeErrors ?? {},
            }),
          );
          return;
        }
        const parsed = JSON.parse(Buffer.concat(chunks).toString('utf8')) as {
          prompt: ComfyWorkflowGraph;
          client_id?: string;
        };
        promptCounter += 1;
        const promptId = `prompt-${promptCounter}`;
        state.submittedPrompts.push({
          promptId,
          workflow: parsed.prompt,
          clientId: parsed.client_id,
        });
        state.historyPollCount.set(promptId, 0);
        res.writeHead(200, { 'Content-Type': 'application/json' });
        res.end(JSON.stringify({ prompt_id: promptId, number: promptCounter, node_errors: {} }));
      });
      return;
    }

    if (req.method === 'GET' && url.pathname === '/queue') {
      const running: unknown[][] = [];
      const pending: unknown[][] = [];
      for (const item of state.submittedPrompts) {
        const count = state.historyPollCount.get(item.promptId) ?? 0;
        if (count === 1) {
          pending.push([0, item.promptId]);
        } else if (count >= 2 && count <= state.pollsBeforeReady) {
          running.push([0, item.promptId]);
        }
      }
      res.writeHead(200, { 'Content-Type': 'application/json' });
      res.end(JSON.stringify({ queue_running: running, queue_pending: pending }));
      return;
    }

    if (req.method === 'GET' && url.pathname.startsWith('/history/')) {
      const promptId = decodeURIComponent(url.pathname.slice('/history/'.length));
      const nextCount = (state.historyPollCount.get(promptId) ?? 0) + 1;
      state.historyPollCount.set(promptId, nextCount);

      if (state.neverCompletePrompt || nextCount <= state.pollsBeforeReady) {
        res.writeHead(200, { 'Content-Type': 'application/json' });
        res.end(JSON.stringify({}));
        return;
      }

      if (state.executionErrorForPrompt) {
        const err = state.executionErrorForPrompt;
        res.writeHead(200, { 'Content-Type': 'application/json' });
        res.end(
          JSON.stringify({
            [promptId]: {
              outputs: {},
              status: {
                status_str: 'error',
                completed: false,
                messages: [
                  [
                    'execution_error',
                    {
                      node_id: err.nodeId,
                      node_type: err.nodeType,
                      exception_type: err.exceptionType,
                      exception_message: err.exceptionMessage,
                    },
                  ],
                ],
              },
            },
          }),
        );
        return;
      }

      const images = Array.from(state.frameBuffers.keys()).map((filename) => ({
        filename,
        subfolder: '',
        type: 'output',
      }));
      res.writeHead(200, { 'Content-Type': 'application/json' });
      res.end(
        JSON.stringify({
          [promptId]: {
            outputs: {
              '16': { images },
            },
            status: {
              status_str: 'success',
              completed: true,
              messages: [],
            },
          },
        }),
      );
      return;
    }

    if (req.method === 'GET' && url.pathname === '/view') {
      const filename = url.searchParams.get('filename') ?? '';
      const buf = state.frameBuffers.get(filename);
      if (!buf) {
        res.writeHead(404);
        res.end('not found');
        return;
      }
      res.writeHead(200, { 'Content-Type': 'image/png' });
      res.end(buf);
      return;
    }

    res.writeHead(404);
    res.end('unknown route');
  });

  await new Promise<void>((resolve) => server.listen(0, '127.0.0.1', resolve));
  const address = server.address() as AddressInfo;
  const mockServer: MockComfyServer = {
    baseUrl: `http://127.0.0.1:${address.port}`,
    port: address.port,
    state,
    close: async () =>
      await new Promise<void>((resolve, reject) =>
        server.close((err) => (err ? reject(err) : resolve())),
      ),
  };
  activeServers.push(mockServer);
  return mockServer;
}

afterEach(async () => {
  resetVideoGenBackends();
  while (activeServers.length > 0) {
    const srv = activeServers.pop()!;
    await srv.close().catch(() => {});
  }
  while (tempDirs.length > 0) {
    const dir = tempDirs.pop()!;
    await rm(dir, { recursive: true, force: true });
  }
});

describe('VideoGenBackend registry', () => {
  it('auto-registers comfyui-wan22 and supports register, lookup, list, unregister, and reset', () => {
    const defaultBackend = getVideoGenBackend();
    expect(defaultBackend).toBeDefined();
    expect(defaultBackend?.id).toBe(DEFAULT_VIDEOGEN_BACKEND_ID);
    expect(requireVideoGenBackend('comfyui-wan22')).toBe(defaultBackend);
    expect(listVideoGenBackends().map((b) => b.id)).toContain('comfyui-wan22');

    const custom: VideoGenBackend = {
      id: 'mock-cloud-video',
      label: 'Mock Cloud Video',
      isAvailable: async () => true,
      generate: async () => {
        throw new Error('not called');
      },
    };
    registerVideoGenBackend(custom);
    expect(getVideoGenBackend('mock-cloud-video')).toBe(custom);
    expect(listVideoGenBackends().map((b) => b.id)).toEqual(['comfyui-wan22', 'mock-cloud-video']);

    expect(unregisterVideoGenBackend('mock-cloud-video')).toBe(true);
    expect(getVideoGenBackend('mock-cloud-video')).toBeUndefined();

    registerVideoGenBackend(custom);
    resetVideoGenBackends();
    expect(getVideoGenBackend('mock-cloud-video')).toBeUndefined();
    expect(getVideoGenBackend('comfyui-wan22')).toBeDefined();

    resetVideoGenBackends(false);
    expect(listVideoGenBackends()).toHaveLength(0);
    expect(() => requireVideoGenBackend('comfyui-wan22')).toThrow(/not registered/i);
    expect(() =>
      registerVideoGenBackend({
        id: '   ',
        label: 'Invalid',
        isAvailable: async () => false,
        generate: async () => {
          throw new Error('never');
        },
      }),
    ).toThrow(/non-empty string id/i);
  });
});

describe('ComfyUiWan22Backend over ephemeral HTTP ComfyUI mock', () => {
  it('runs T2V end-to-end, normalizes 32-bit RGBA outputs to 24-bit RGB (colorType=2), and writes keyframes.json + videogen.json', async () => {
    const mock = await startMockComfyServer({ frameCount: 5, width: 64, height: 48 });
    const projectDir = await makeTempDir('videogen-t2v-');
    const outputDir = path.join(projectDir, '.videogen', 'shot_01');

    // Confirm raw mock PNGs start as 32-bit RGBA (colorType === 6)
    const sampleRawPath = path.join(projectDir, 'raw_sample.png');
    await writeFile(sampleRawPath, Array.from(mock.state.frameBuffers.values())[0]);
    expect(await readPngColorType(sampleRawPath)).toBe(6);

    const progressPhases: string[] = [];
    const backend = new ComfyUiWan22Backend({
      comfyUrl: mock.baseUrl,
      pollIntervalMs: 10,
      promptTimeoutMs: 5_000,
    });

    expect(await backend.isAvailable()).toBe(true);

    const result = await backend.generate({
      projectDir,
      shotId: 'shot_01_chase',
      outputDir,
      config: {
        mode: 't2v',
        prompt: 'High-speed supercar racing along Miami Ocean Drive at dusk.',
        width: 832,
        height: 480,
        frames: 5,
        fps: 16,
        seed: 777,
      },
      onProgress: (info) => progressPhases.push(info.phase),
    });

    expect(result.framesDir).toBe(path.resolve(outputDir));
    expect(result.framePaths).toHaveLength(5);
    expect(mock.state.submittedPrompts).toHaveLength(1);
    expect(mock.state.uploadedBodies).toHaveLength(0);
    expect(progressPhases).toContain('submit');
    expect(progressPhases).toContain('queued');
    expect(progressPhases).toContain('generating');
    expect(progressPhases).toContain('download');
    expect(progressPhases).toContain('done');

    // Every downloaded PNG MUST be normalized to 24-bit RGB (colorType === 2) for RIFE
    for (let i = 0; i < result.framePaths.length; i++) {
      const framePath = result.framePaths[i];
      expect(path.basename(framePath)).toBe(`${String(i + 1).padStart(4, '0')}.png`);
      expect(await readPngColorType(framePath)).toBe(2);
    }

    // Verify keyframes.json (KeyframesManifest) and exact per-file SHA-256 hashes
    const manifest = JSON.parse(await readFile(result.keyframesManifestPath, 'utf8')) as KeyframesManifest;
    expect(manifest.version).toBe(1);
    expect(manifest.shotId).toBe('shot_01_chase');
    expect(manifest.frameWidth).toBe(64);
    expect(manifest.frameHeight).toBe(48);
    expect(manifest.frameCount).toBe(5);
    expect(manifest.keyframes).toHaveLength(5);
    for (let i = 0; i < 5; i++) {
      const fileBytes = await readFile(result.framePaths[i]);
      const actualSha = createHash('sha256').update(fileBytes).digest('hex');
      expect(manifest.keyframes[i].sha256).toBe(actualSha);
      expect(manifest.keyframes[i].filename).toBe(`${String(i + 1).padStart(4, '0')}.png`);
      expect(manifest.keyframes[i].colorStats.meanR).toBeCloseTo(20 + i * 35, 1);
    }

    // Verify videogen.json (VideoGenTelemetry)
    const telemetry = JSON.parse(await readFile(result.telemetryPath, 'utf8')) as VideoGenTelemetry;
    expect(telemetry.backend).toBe('comfyui-wan22');
    expect(telemetry.mode).toBe('t2v');
    expect(telemetry.gpuName).toBe('AMD Radeon RX 9070 XT');
    expect(telemetry.frames).toBe(5);
    expect(telemetry.fps).toBe(16);
    expect(telemetry.steps).toBe(4);
    expect(telemetry.seed).toBe(777);
    expect(telemetry.peakVramMb).toBe(12288);
    expect(telemetry.totalWallTimeMs).toBeGreaterThan(0);
    expect(telemetry.msPerGeneratedFrame).toBeGreaterThan(0);
  });

  it('uploads starting hero still for I2V, wires LoadImage + WanImageToVideo, and normalizes frames to 24-bit RGB', async () => {
    const mock = await startMockComfyServer({ frameCount: 5, width: 64, height: 48, pollsBeforeReady: 1 });
    const projectDir = await makeTempDir('videogen-i2v-');
    const assetsDir = path.join(projectDir, 'assets');
    await mkdir(assetsDir, { recursive: true });

    const heroPath = path.join(assetsDir, 'hero_still.png');
    await writeFile(heroPath, await createRgba32Png(64, 48, 255, 64, 180));

    const outputDir = path.join(projectDir, '.videogen', 'shot_i2v');
    const backend = new ComfyUiWan22Backend({
      comfyUrl: mock.baseUrl,
      pollIntervalMs: 10,
      promptTimeoutMs: 5_000,
    });

    const result = await backend.generate({
      projectDir,
      shotId: 'shot_02_i2v',
      outputDir,
      config: {
        mode: 'i2v',
        inputImage: 'assets/hero_still.png',
        prompt: 'Camera smoothly pulls back as neon reflections ripple across the wet street.',
        width: 832,
        height: 480,
        frames: 5,
        seed: 99,
      },
    });

    // Multipart upload hit /upload/image with the hero image
    expect(mock.state.uploadedBodies).toHaveLength(1);
    const uploadText = mock.state.uploadedBodies[0].toString('latin1');
    expect(uploadText).toContain('name="image"');
    expect(uploadText).toContain('filename="hero_still.png"');

    // Submitted workflow uses LoadImage referencing server-returned filename + WanImageToVideo
    expect(mock.state.submittedPrompts).toHaveLength(1);
    const submittedGraph = mock.state.submittedPrompts[0].workflow;
    const loadImgNode = Object.values(submittedGraph).find((n) => n.class_type === 'LoadImage');
    const wanI2vNode = Object.values(submittedGraph).find((n) => n.class_type === 'WanImageToVideo');
    expect(loadImgNode?.inputs.image).toBe('uploaded_hero_still.png');
    expect(wanI2vNode).toBeDefined();

    // All frames normalized to 24-bit RGB
    expect(result.framePaths).toHaveLength(5);
    for (const framePath of result.framePaths) {
      expect(await readPngColorType(framePath)).toBe(2);
    }

    const manifest = JSON.parse(await readFile(result.keyframesManifestPath, 'utf8')) as KeyframesManifest;
    expect(manifest.sourcePath).toBe('assets/hero_still.png');
    expect(result.telemetry.mode).toBe('i2v');
  });

  it('auto-spawns headless ComfyUI with --cache-none and pinned env when not running, then stops it cleanly', async () => {
    const mock = await startMockComfyServer({ initiallyReady: false, pollsBeforeReady: 0 });
    const runtimeDir = await makeTempDir('videogen-autospawn-');

    let spawnCalled = false;
    let stopCalled = false;
    let capturedArgs: readonly string[] = [];
    let capturedEnv: NodeJS.ProcessEnv = {};

    const handle = await ensureComfyServerRunning({
      baseUrl: mock.baseUrl,
      runtimeDir,
      pollIntervalMs: 10,
      readyTimeoutMs: 2_000,
      spawnServer: async (params) => {
        spawnCalled = true;
        capturedArgs = params.args;
        capturedEnv = params.env;
        // Flip the mock server to ready shortly after spawn
        setTimeout(() => {
          mock.state.serverReady = true;
        }, 25);
        return {
          stop: async () => {
            stopCalled = true;
          },
        };
      },
    });

    expect(spawnCalled).toBe(true);
    expect(handle.spawned).toBe(true);
    expect(capturedArgs).toContain('--listen');
    expect(capturedArgs).toContain('127.0.0.1');
    expect(capturedArgs).toContain('--port');
    expect(capturedArgs).toContain(String(mock.port));
    expect(capturedArgs).toContain('--cache-none');
    expect(capturedArgs).toContain('--disable-auto-launch');
    expect(capturedEnv.GPU_RESOURCE_CACHE_SIZE).toBe('0');
    expect(capturedEnv.HF_HOME).toBe(path.join(runtimeDir, 'cache', 'hf'));

    await handle.stop();
    expect(stopCalled).toBe(true);
  });

  it('stops auto-spawned ComfyUI cleanly in finally on both success and failure, and fails fast on premature server crash', async () => {
    const mock = await startMockComfyServer({ frameCount: 5, width: 64, height: 48, initiallyReady: false, pollsBeforeReady: 0 });
    const projectDir = await makeTempDir('videogen-lifecycle-');
    const runtimeDir = path.join(projectDir, '.runtime');

    // Case 1: generate() spawns and stops cleanly on success
    let stopCount = 0;
    const backend = new ComfyUiWan22Backend({
      comfyUrl: mock.baseUrl,
      runtimeDir,
      pollIntervalMs: 10,
      readyTimeoutMs: 2_000,
      promptTimeoutMs: 5_000,
      spawnServer: async () => {
        setTimeout(() => {
          mock.state.serverReady = true;
        }, 15);
        return {
          stop: async () => {
            stopCount += 1;
            mock.state.serverReady = false;
          },
        };
      },
    });

    const result = await backend.generate({
      projectDir,
      shotId: 'autospawn_ok',
      outputDir: path.join(projectDir, '.videogen', 'ok'),
      config: {
        mode: 't2v',
        prompt: 'Auto-spawn lifecycle verification prompt.',
        width: 832,
        height: 480,
        frames: 5,
      },
    });
    expect(result.framePaths).toHaveLength(5);
    expect(stopCount).toBe(1);

    // Case 2: generate() still stops spawned server when execution fails
    mock.state.executionErrorForPrompt = {
      nodeId: '13',
      nodeType: 'KSamplerAdvanced',
      exceptionType: 'RuntimeError',
      exceptionMessage: 'Simulated sampler crash',
    };
    await expect(
      backend.generate({
        projectDir,
        shotId: 'autospawn_err',
        outputDir: path.join(projectDir, '.videogen', 'err'),
        config: {
          mode: 't2v',
          prompt: 'Auto-spawn error cleanup verification prompt.',
          width: 832,
          height: 480,
          frames: 5,
        },
      }),
    ).rejects.toThrow(/Simulated sampler crash/);
    expect(stopCount).toBe(2);

    // Case 2b: auto-spawn with default/relative runtimeDir resolves against repoRoot/process.cwd(), NOT projectDir
    mock.state.executionErrorForPrompt = undefined;
    mock.state.serverReady = false;
    let capturedSpawnPython = '';
    let capturedSpawnCwd = '';
    const defaultRootBackend = new ComfyUiWan22Backend({
      comfyUrl: mock.baseUrl,
      pollIntervalMs: 10,
      readyTimeoutMs: 2_000,
      promptTimeoutMs: 5_000,
      spawnServer: async (params) => {
        capturedSpawnPython = params.pythonPath;
        capturedSpawnCwd = params.cwd;
        setTimeout(() => {
          mock.state.serverReady = true;
        }, 15);
        return {
          stop: async () => {
            mock.state.serverReady = false;
          },
        };
      },
    });
    await defaultRootBackend.generate({
      projectDir,
      shotId: 'autospawn_cwd_root',
      runtimeDir: '.runtime',
      outputDir: path.join(projectDir, '.videogen', 'cwd_root'),
      config: {
        mode: 't2v',
        prompt: 'Verify default runtime resolution uses workspace root rather than projectDir.',
        width: 832,
        height: 480,
        frames: 5,
      },
    });
    const expectedWorkspaceRuntime = path.resolve(process.cwd(), '.runtime');
    expect(capturedSpawnCwd).toBe(path.join(expectedWorkspaceRuntime, 'ComfyUI'));
    expect(capturedSpawnCwd.startsWith(path.resolve(projectDir))).toBe(false);
    expect(capturedSpawnPython.startsWith(expectedWorkspaceRuntime)).toBe(true);

    // Case 3: premature server exit aborts waitForComfyReady immediately
    await expect(
      ensureComfyServerRunning({
        baseUrl: mock.baseUrl,
        runtimeDir,
        pollIntervalMs: 10,
        readyTimeoutMs: 5_000,
        spawnServer: async () => ({
          stop: async () => {},
          exited: Promise.resolve({ code: 1, stderr: 'ImportError: torch HIP library missing' }),
        }),
      }),
    ).rejects.toThrow(/exited prematurely.*ImportError/i);
  });

  it('evaluates offline runtime readiness in ComfyUiWan22Backend.isAvailable()', async () => {
    const runtimeDir = await makeTempDir('videogen-avail-');
    const unavailableUrl = 'http://127.0.0.1:1';

    const backendMissing = new ComfyUiWan22Backend({
      comfyUrl: unavailableUrl,
      runtimeDir,
      fetchFn: async () => {
        throw new Error('ECONNREFUSED');
      },
    });
    expect(await backendMissing.isAvailable()).toBe(false);

    // Populate ComfyUI/main.py + shared + t2v model stubs + mocked ROCm probe
    const comfyDir = path.join(runtimeDir, 'ComfyUI');
    await mkdir(comfyDir, { recursive: true });
    await writeFile(path.join(comfyDir, 'main.py'), '# comfy');
    const t2vPaths = [
      'text_encoders/umt5_xxl_fp8_e4m3fn_scaled.safetensors',
      'vae/wan_2.1_vae.safetensors',
      'diffusion_models/wan2.2_t2v_high_noise_14B_fp8_scaled.safetensors',
      'diffusion_models/wan2.2_t2v_low_noise_14B_fp8_scaled.safetensors',
      'loras/wan2.2_t2v_lightx2v_4steps_lora_v1.1_high_noise.safetensors',
      'loras/wan2.2_t2v_lightx2v_4steps_lora_v1.1_low_noise.safetensors',
    ];
    for (const rel of t2vPaths) {
      const full = path.join(comfyDir, 'models', ...rel.split('/'));
      await mkdir(path.dirname(full), { recursive: true });
      await writeFile(full, 'stub');
    }

    const backendReady = new ComfyUiWan22Backend({
      comfyUrl: unavailableUrl,
      runtimeDir,
      fetchFn: async () => {
        throw new Error('ECONNREFUSED');
      },
      execRunner: async () => ({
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
        durationMs: 3,
      }),
    });
    expect(await backendReady.isAvailable()).toBe(true);
  });

  it('surfaces ComfyUI execution errors, /prompt validation failures, timeouts, and aborts cleanly', async () => {
    const mock = await startMockComfyServer({ pollsBeforeReady: 0 });
    const projectDir = await makeTempDir('videogen-errors-');
    const outputDir = path.join(projectDir, '.videogen', 'err_shot');

    const backend = new ComfyUiWan22Backend({
      comfyUrl: mock.baseUrl,
      pollIntervalMs: 10,
      promptTimeoutMs: 120,
    });

    // 1. Execution error inside /history/{id}
    mock.state.executionErrorForPrompt = {
      nodeId: '15',
      nodeType: 'VAEDecodeTiled',
      exceptionType: 'OutOfMemoryError',
      exceptionMessage: 'HIP out of memory',
    };
    await expect(
      backend.generate({
        projectDir,
        shotId: 'err_oom',
        outputDir,
        config: {
          mode: 't2v',
          prompt: 'OOM test prompt',
          width: 832,
          height: 480,
          frames: 5,
        },
      }),
    ).rejects.toThrow(ComfyExecutionError);
    await expect(
      backend.generate({
        projectDir,
        shotId: 'err_oom',
        outputDir,
        config: {
          mode: 't2v',
          prompt: 'OOM test prompt',
          width: 832,
          height: 480,
          frames: 5,
        },
      }),
    ).rejects.toThrow(/VAEDecodeTiled.*HIP out of memory/);
    mock.state.executionErrorForPrompt = undefined;

    // 2. HTTP 400 validation error on /prompt
    mock.state.rejectPromptWith400 = {
      message: 'Failed to validate prompt',
      nodeErrors: { '5': { errors: [{ message: 'Model file not found' }] } },
    };
    await expect(
      backend.generate({
        projectDir,
        shotId: 'err_400',
        outputDir,
        config: {
          mode: 't2v',
          prompt: 'Bad model test',
          width: 832,
          height: 480,
          frames: 5,
        },
      }),
    ).rejects.toThrow(/Failed to validate prompt.*node_errors/);
    mock.state.rejectPromptWith400 = undefined;

    // 3. Prompt timeout
    mock.state.neverCompletePrompt = true;
    await expect(
      backend.generate({
        projectDir,
        shotId: 'err_timeout',
        outputDir,
        config: {
          mode: 't2v',
          prompt: 'Timeout test',
          width: 832,
          height: 480,
          frames: 5,
        },
      }),
    ).rejects.toThrow(/Timed out waiting for ComfyUI prompt/i);

    // 4. AbortSignal cancellation
    const ac = new AbortController();
    setTimeout(() => ac.abort(), 30);
    await expect(
      backend.generate({
        projectDir,
        shotId: 'err_abort',
        outputDir,
        signal: ac.signal,
        config: {
          mode: 't2v',
          prompt: 'Abort test',
          width: 832,
          height: 480,
          frames: 5,
        },
      }),
    ).rejects.toThrow(/aborted/i);

    // 5. Missing I2V inputImage fails before touching server
    mock.state.neverCompletePrompt = false;
    await expect(
      backend.generate({
        projectDir,
        shotId: 'err_no_img',
        outputDir,
        config: {
          mode: 'i2v',
          prompt: 'Missing image test',
          width: 832,
          height: 480,
          frames: 5,
        },
      }),
    ).rejects.toThrow(/inputImage/i);
  });
});

describe('uploadAudioToComfy & ComfyUiWan22Backend S2V mode (DI mock fetchFn)', () => {
  it('uploadAudioToComfy posts multipart audio to /upload/image with type=input, overwrite=true, and returns uploaded filename', async () => {
    const dir = await makeTempDir('videogen-upload-audio-');
    const wavPath = path.join(dir, 'dialogue_line.wav');
    await writeFile(wavPath, Buffer.from('RIFF....WAVEfmt '));

    let capturedUrl = '';
    let capturedMethod = '';
    let capturedType = '';
    let capturedOverwrite = '';
    let capturedFileName = '';
    let capturedMime = '';

    const mockFetch: typeof fetch = async (input, init) => {
      capturedUrl = String(input);
      capturedMethod = init?.method ?? '';
      const form = init?.body as FormData;
      capturedType = String(form.get('type'));
      capturedOverwrite = String(form.get('overwrite'));
      const file = form.get('image') as File;
      capturedFileName = file.name;
      capturedMime = file.type;
      return new Response(
        JSON.stringify({
          name: 'dialogue_line.wav',
          subfolder: 's2v_in',
          type: 'input',
        }),
        { status: 200, headers: { 'Content-Type': 'application/json' } },
      );
    };

    const uploaded = await uploadAudioToComfy('http://127.0.0.1:8188/', wavPath, {
      fetchFn: mockFetch,
    });

    expect(capturedUrl).toBe('http://127.0.0.1:8188/upload/image');
    expect(capturedMethod).toBe('POST');
    expect(capturedType).toBe('input');
    expect(capturedOverwrite).toBe('true');
    expect(capturedFileName).toBe('dialogue_line.wav');
    expect(capturedMime).toBe('audio/wav');
    expect(uploaded).toBe('s2v_in/dialogue_line.wav');
  });

  it('uploadAudioToComfy throws descriptive errors on HTTP error or invalid payload', async () => {
    const dir = await makeTempDir('videogen-upload-audio-err-');
    const mp3Path = path.join(dir, 'clip.mp3');
    await writeFile(mp3Path, Buffer.from('ID3fake'));

    await expect(
      uploadAudioToComfy('http://127.0.0.1:8188', mp3Path, {
        fetchFn: async () => new Response('disk full', { status: 500 }),
      }),
    ).rejects.toThrow(/HTTP 500.*disk full/);

    await expect(
      uploadAudioToComfy('http://127.0.0.1:8188', mp3Path, {
        fetchFn: async () =>
          new Response(JSON.stringify({ subfolder: '' }), {
            status: 200,
            headers: { 'Content-Type': 'application/json' },
          }),
      }),
    ).rejects.toThrow(/invalid payload/i);
  });

  it('runs Wan 2.2 S2V end-to-end with DI mock fetchFn, uploading image + audio and normalizing RGBA frames to 24-bit RGB (colorType=2)', async () => {
    const projectDir = await makeTempDir('videogen-s2v-');
    const assetsDir = path.join(projectDir, 'assets');
    const audioDir = path.join(projectDir, 'audio', 'voiceovers');
    await mkdir(assetsDir, { recursive: true });
    await mkdir(audioDir, { recursive: true });

    const heroPath = path.join(assetsDir, 'hero_face.png');
    await writeFile(heroPath, await createRgba32Png(64, 48, 220, 140, 110));
    const wavPath = path.join(audioDir, 'lucia_01.wav');
    await writeFile(wavPath, Buffer.from('RIFF\x24\x00\x00\x00WAVEfmt '));

    const framePngs = new Map<string, Buffer>();
    for (let i = 0; i < 5; i++) {
      const fname = `s2v_out_${String(i + 1).padStart(5, '0')}_.png`;
      framePngs.set(fname, await createRgba32Png(64, 48, 40 + i * 25, 110 + i * 15, 180 - i * 10));
    }

    const uploadedFiles: Array<{ filename: string; mime: string }> = [];
    let submittedGraph: ComfyWorkflowGraph | undefined;

    const mockFetch: typeof fetch = async (input, init) => {
      const url = new URL(String(input));
      if (url.pathname === '/system_stats') {
        return new Response(
          JSON.stringify({
            devices: [
              {
                name: 'AMD Radeon RX 9070 XT',
                vram_total: 16 * 1024 * 1024 * 1024,
                vram_free: 5 * 1024 * 1024 * 1024,
              },
            ],
          }),
          { status: 200, headers: { 'Content-Type': 'application/json' } },
        );
      }
      if (url.pathname === '/upload/image' && init?.method === 'POST') {
        const form = init.body as FormData;
        const file = form.get('image') as File;
        uploadedFiles.push({ filename: file.name, mime: file.type });
        return new Response(
          JSON.stringify({
            name: `comfy_${file.name}`,
            subfolder: '',
            type: 'input',
          }),
          { status: 200, headers: { 'Content-Type': 'application/json' } },
        );
      }
      if (url.pathname === '/prompt' && init?.method === 'POST') {
        const parsed = JSON.parse(String(init.body)) as { prompt: ComfyWorkflowGraph };
        submittedGraph = parsed.prompt;
        return new Response(
          JSON.stringify({ prompt_id: 's2v-prompt-1', number: 1, node_errors: {} }),
          { status: 200, headers: { 'Content-Type': 'application/json' } },
        );
      }
      if (url.pathname === '/history/s2v-prompt-1') {
        return new Response(
          JSON.stringify({
            's2v-prompt-1': {
              outputs: {
                '16': {
                  images: Array.from(framePngs.keys()).map((filename) => ({
                    filename,
                    subfolder: '',
                    type: 'output',
                  })),
                },
              },
              status: { status_str: 'success', completed: true, messages: [] },
            },
          }),
          { status: 200, headers: { 'Content-Type': 'application/json' } },
        );
      }
      if (url.pathname === '/view') {
        const filename = url.searchParams.get('filename') ?? '';
        const buf = framePngs.get(filename);
        if (!buf) {
          return new Response('missing', { status: 404 });
        }
        return new Response(new Uint8Array(buf), {
          status: 200,
          headers: { 'Content-Type': 'image/png' },
        });
      }
      return new Response('not found', { status: 404 });
    };

    const outputDir = path.join(projectDir, '.videogen', 'shot_s2v');
    const backend = new ComfyUiWan22Backend({
      comfyUrl: 'http://127.0.0.1:8188',
      fetchFn: mockFetch,
      pollIntervalMs: 5,
      promptTimeoutMs: 5_000,
    });

    const result = await backend.generate({
      projectDir,
      shotId: 'shot_lucia_s2v',
      outputDir,
      config: {
        mode: 's2v',
        inputImage: 'assets/hero_face.png',
        inputAudio: 'audio/voiceovers/lucia_01.wav',
        prompt: 'Lucia speaks softly with natural lip articulation and expressive brow motion.',
        width: 832,
        height: 480,
        frames: 5,
        fps: 16,
        seed: 512,
      },
    });

    expect(uploadedFiles).toEqual([
      { filename: 'hero_face.png', mime: 'image/png' },
      { filename: 'lucia_01.wav', mime: 'audio/wav' },
    ]);

    expect(submittedGraph).toBeDefined();
    const nodes = Object.values(submittedGraph!);
    const loadImg = nodes.find((n) => n.class_type === 'LoadImage');
    const loadAudio = nodes.find((n) => n.class_type === 'LoadAudio');
    const s2vNode = nodes.find((n) => n.class_type === 'WanSoundImageToVideo');
    expect(loadImg?.inputs.image).toBe('comfy_hero_face.png');
    expect(loadAudio?.inputs.audio).toBe('comfy_lucia_01.wav');
    expect(s2vNode).toBeDefined();
    expect('audio_scale' in s2vNode!.inputs).toBe(false);

    expect(result.framePaths).toHaveLength(5);
    for (const framePath of result.framePaths) {
      expect(await readPngColorType(framePath)).toBe(2);
    }

    const manifest = JSON.parse(
      await readFile(result.keyframesManifestPath, 'utf8'),
    ) as KeyframesManifest;
    expect(manifest.sourcePath).toBe('assets/hero_face.png');
    expect(manifest.frameCount).toBe(5);
    expect(result.telemetry.mode).toBe('s2v');
    expect(result.telemetry.steps).toBe(4);
  });

  it('fails fast before contacting ComfyUI when S2V inputImage or inputAudio is missing or absent on disk', async () => {
    const projectDir = await makeTempDir('videogen-s2v-err-');
    const heroPath = path.join(projectDir, 'hero.png');
    await writeFile(heroPath, await createRgba32Png(32, 32, 100, 100, 100));

    let fetchCalled = false;
    const backend = new ComfyUiWan22Backend({
      comfyUrl: 'http://127.0.0.1:8188',
      fetchFn: async () => {
        fetchCalled = true;
        throw new Error('should not contact server');
      },
    });

    await expect(
      backend.generate({
        projectDir,
        shotId: 's2v_no_audio',
        outputDir: path.join(projectDir, '.videogen', 'out'),
        config: {
          mode: 's2v',
          inputImage: 'hero.png',
          prompt: 'Missing audio test',
          width: 832,
          height: 480,
          frames: 5,
        },
      }),
    ).rejects.toThrow(/inputAudio/i);

    await expect(
      backend.generate({
        projectDir,
        shotId: 's2v_missing_audio_file',
        outputDir: path.join(projectDir, '.videogen', 'out'),
        config: {
          mode: 's2v',
          inputImage: 'hero.png',
          inputAudio: 'audio/does_not_exist.wav',
          prompt: 'Missing audio file test',
          width: 832,
          height: 480,
          frames: 5,
        },
      }),
    ).rejects.toThrow(/input audio not found/i);

    expect(fetchCalled).toBe(false);
  });

  it('reuses a single warm ComfyUI server across multiple shots in withSharedServer and cleans stale trailing frames', async () => {
    const server = await startMockComfyServer({ frameCount: 5, width: 64, height: 48, initiallyReady: false });
    const projectDir = await makeTempDir('videogen-shared-srv-');
    const outDirA = path.join(projectDir, '.videogen', 'shot-a', 'frames');
    const outDirB = path.join(projectDir, '.videogen', 'shot-b', 'frames');
    await mkdir(outDirA, { recursive: true });
    // Pre-populate stale frame 0009.png from an older longer run to verify stale cleanup
    await writeFile(path.join(outDirA, '0009.png'), await createRgba32Png(64, 48, 1, 2, 3));

    let spawnCount = 0;
    let stopCount = 0;
    const backend = new ComfyUiWan22Backend({
      comfyUrl: server.baseUrl,
      pollIntervalMs: 10,
      deflicker: false,
      spawnServer: async () => {
        spawnCount += 1;
        server.state.serverReady = true;
        return {
          stop: async () => {
            stopCount += 1;
            server.state.serverReady = false;
          },
        };
      },
    });

    await backend.withSharedServer(async () => {
      const resA = await backend.generate({
        projectDir,
        shotId: 'shot-a',
        outputDir: outDirA,
        config: { mode: 't2v', prompt: 'Shot A warm batch', width: 832, height: 480, frames: 5 },
      });
      const resB = await backend.generate({
        projectDir,
        shotId: 'shot-b',
        outputDir: outDirB,
        config: { mode: 't2v', prompt: 'Shot B warm batch', width: 832, height: 480, frames: 5 },
      });
      expect(resA.framePaths).toHaveLength(5);
      expect(resB.framePaths).toHaveLength(5);
      expect(stopCount).toBe(0);
    });

    // Spawned exactly ONCE for both shots and stopped ONCE when session exited
    expect(spawnCount).toBe(1);
    expect(stopCount).toBe(1);
    expect(server.state.submittedPrompts).toHaveLength(2);
    // Stale 0009.png was cleaned before saving the 5 new frames
    const { existsSync } = await import('node:fs');
    expect(existsSync(path.join(outDirA, '0009.png'))).toBe(false);
  });
});
