import * as fs from 'node:fs';
import * as os from 'node:os';
import * as path from 'node:path';
import { afterEach, describe, expect, it, vi } from 'vitest';
import { computeProjectDurationSec, validateProjectManifest } from '../../src/core/schema.js';
import type { ProjectManifest } from '../../src/core/types.js';
import type { ExecRunner } from '../../src/framegen/toolManager.js';
import {
  buildSilentWav,
  buildVoiceClonerCloneArgs,
  buildVoiceClonerDoctorArgs,
  cloneProjectVoiceovers,
  cloneVoicesWithCli,
  parseVoiceClonerDoctorOutput,
  resolveDefaultVoiceClonerDir,
  resolveVoiceClonerBin,
  runVoiceClonerDoctor,
  type VoiceClonerLineJob,
} from '../../src/voiceover/index.js';

const tempDirs: string[] = [];

function createTempDir(prefix = 'fg-vc-test-'): string {
  const dir = fs.mkdtempSync(path.join(os.tmpdir(), prefix));
  tempDirs.push(dir);
  return dir;
}

afterEach(() => {
  while (tempDirs.length > 0) {
    const dir = tempDirs.pop();
    if (dir && fs.existsSync(dir)) {
      fs.rmSync(dir, { recursive: true, force: true });
    }
  }
});

function makeDialogueManifest(): ProjectManifest {
  return {
    version: 1,
    id: 'test-dialogue-scene',
    title: 'Test Cloned Dialogue Scene',
    theme: 'gta-photoreal',
    width: 1920,
    height: 1080,
    fps: 30,
    shots: [
      {
        id: 'shot-jason-1',
        label: 'Jason Opens',
        type: 'frame_sequence',
        framesDir: '.videogen/shot-jason-1/frames',
        frameCount: 81,
        sourceFps: 16,
        durationSec: 5.0,
      },
      {
        id: 'shot-lucia-1',
        label: 'Lucia Replies',
        type: 'frame_sequence',
        framesDir: '.videogen/shot-lucia-1/frames',
        frameCount: 81,
        sourceFps: 16,
        durationSec: 5.0,
      },
      {
        id: 'shot-jason-2',
        label: 'Jason Reassures',
        type: 'frame_sequence',
        framesDir: '.videogen/shot-jason-2/frames',
        frameCount: 81,
        sourceFps: 16,
        durationSec: 5.0,
      },
    ],
    voiceover: {
      model: 'gemini-3.8-flash-tts',
      speakers: [
        { name: 'Jason', voice: 'Fenrir', subtitleColor: '#ffb347' },
        { name: 'Lucia', voice: 'Aoede', subtitleColor: '#ff6eb4' },
      ],
      lines: [
        {
          id: 'jason-line-1',
          speaker: 'JASON',
          text: 'Hey. You still thinking about tonight?',
          startSec: 0.25,
          maxEndSec: 5.0,
          shotId: 'shot-jason-1',
          gain: 0.96,
        },
        {
          id: 'lucia-line-1',
          speaker: 'LUCIA',
          text: 'Once we hit that vault, there is no going back.',
          startSec: 5.25,
          maxEndSec: 10.0,
          shotId: 'shot-lucia-1',
          gain: 0.96,
        },
        {
          id: 'jason-line-2',
          speaker: 'JASON',
          text: 'We stick together, we get out clean.',
          startSec: 10.25,
          maxEndSec: 15.0,
          shotId: 'shot-jason-2',
          gain: 0.96,
        },
      ],
    },
    audioTracks: [
      {
        id: 'bgm_ambient',
        type: 'procedural',
        role: 'bgm',
        cue: 'cinematic-drone',
        startSec: 0,
        durationSec: 15.0,
        gain: 0.06,
        duckOnVoiceover: true,
      },
      {
        id: 'sfx_door',
        type: 'procedural',
        role: 'sfx',
        cue: 'whoosh-cut',
        startSec: 4.9,
        durationSec: 0.3,
        gain: 0.25,
      },
    ],
    subtitles: [
      {
        id: 'sub_intro_note',
        startSec: 0.0,
        endSec: 0.2,
        text: 'Vice City — Night',
      },
    ],
  };
}

/**
 * Helper to create a mock ExecRunner that writes deterministic silent WAV files
 * for every `-o <outPath>` argument passed to `voice-cloner clone`.
 */
function makeMockCloneExecRunner(
  durationsByIndex: readonly number[],
  options: {
    sampleRate?: number;
    channels?: number;
    stdout?: string;
    stderr?: string;
    exitCode?: number;
    durationMs?: number;
  } = {},
): {
  runner: ExecRunner;
  calls: Array<{ command: string; args: readonly string[] }>;
} {
  const calls: Array<{ command: string; args: readonly string[] }> = [];
  const sampleRate = options.sampleRate ?? 24000;
  const channels = options.channels ?? 1;

  const runner: ExecRunner = async (command, args) => {
    calls.push({ command, args: [...args] });
    const exitCode = options.exitCode ?? 0;

    if (exitCode === 0) {
      const outPaths: string[] = [];
      for (let i = 0; i < args.length - 1; i++) {
        if (args[i] === '-o' || args[i] === '--out') {
          outPaths.push(args[i + 1]);
        }
      }
      for (let i = 0; i < outPaths.length; i++) {
        const dur = durationsByIndex[i] ?? 2.0;
        const wavBytes = buildSilentWav(dur, sampleRate, channels, 16);
        fs.mkdirSync(path.dirname(outPaths[i]), { recursive: true });
        fs.writeFileSync(outPaths[i], wavBytes);
      }
    }

    return {
      exitCode,
      stdout: options.stdout ?? '',
      stderr: options.stderr ?? '',
      durationMs: options.durationMs ?? 1250,
    };
  };

  return { runner, calls };
}

describe('voiceClonerCli — resolveVoiceClonerBin', () => {
  it('prioritizes explicit binPath over env vars and defaults', () => {
    const resolved = resolveVoiceClonerBin({
      binPath: 'D:\\custom\\voice-cloner.exe',
      env: {
        VOICE_CLONER_BIN: 'D:\\env-bin\\voice-cloner.exe',
        VOICE_CLONER_ROOT: 'D:\\env-root',
      },
      platform: 'win32',
      existsSync: () => true,
    });

    expect(resolved).toEqual({
      binaryPath: 'D:\\custom\\voice-cloner.exe',
      exists: true,
      source: 'option',
    });
  });

  it('uses VOICE_CLONER_BIN before VOICE_CLONER_ROOT and defaults', () => {
    const resolved = resolveVoiceClonerBin({
      env: {
        VOICE_CLONER_BIN: '/opt/vc/bin/voice-cloner',
        VOICE_CLONER_ROOT: '/opt/other',
      },
      platform: 'linux',
      existsSync: (p) => p === '/opt/vc/bin/voice-cloner',
    });

    expect(resolved).toEqual({
      binaryPath: '/opt/vc/bin/voice-cloner',
      exists: true,
      source: 'env:VOICE_CLONER_BIN',
    });
  });

  it('derives platform-specific venv path from VOICE_CLONER_ROOT', () => {
    const winRes = resolveVoiceClonerBin({
      env: { VOICE_CLONER_ROOT: 'E:\\tools\\vc' },
      platform: 'win32',
      existsSync: () => false,
    });
    expect(winRes).toEqual({
      binaryPath: 'E:\\tools\\vc\\.venv\\Scripts\\voice-cloner.exe',
      exists: false,
      source: 'env:VOICE_CLONER_ROOT',
    });

    const posixRes = resolveVoiceClonerBin({
      env: { VOICE_CLONER_ROOT: '/srv/voice_cloner' },
      platform: 'darwin',
      existsSync: () => true,
    });
    expect(posixRes).toEqual({
      binaryPath: '/srv/voice_cloner/.venv/bin/voice-cloner',
      exists: true,
      source: 'env:VOICE_CLONER_ROOT',
    });
  });

  it('resolves co-located workspace/.runtime/voice_cloner first and falls back dynamically to homeDir (no hardcoded drive letters)', () => {
    const winWorkspaceDefault = resolveDefaultVoiceClonerDir({
      repoRoot: 'C:\\work\\studio',
      env: {},
      platform: 'win32',
      useUserConfig: false,
    });
    expect(winWorkspaceDefault).toContain('voice_cloner');

    const winHomeDefault = resolveVoiceClonerBin({
      env: { USERPROFILE: 'C:\\Users\\tester' },
      platform: 'win32',
      useUserConfig: false,
      existsSync: () => false,
    });
    expect(winHomeDefault).toEqual({
      binaryPath: 'C:\\Users\\tester\\voice_cloner\\.venv\\Scripts\\voice-cloner.exe',
      exists: false,
      source: 'default',
    });

    const posixDefault = resolveVoiceClonerBin({
      env: { HOME: '/home/tester' },
      platform: 'linux',
      useUserConfig: false,
      existsSync: () => false,
    });
    expect(posixDefault).toEqual({
      binaryPath: '/home/tester/voice_cloner/.venv/bin/voice-cloner',
      exists: false,
      source: 'default',
    });

    // Verify co-located <repoRoot>/.runtime/voice_cloner discovery
    const tmp = createTempDir();
    const colocatedBin =
      process.platform === 'win32'
        ? path.join(tmp, '.runtime', 'voice_cloner', '.venv', 'Scripts', 'voice-cloner.exe')
        : path.join(tmp, '.runtime', 'voice_cloner', '.venv', 'bin', 'voice-cloner');
    fs.mkdirSync(path.dirname(colocatedBin), { recursive: true });
    fs.writeFileSync(colocatedBin, 'stub');
    const colocated = resolveVoiceClonerBin({
      repoRoot: tmp,
      env: {},
      useUserConfig: false,
    });
    expect(colocated.exists).toBe(true);
    expect(colocated.source).toBe('workspace-runtime');
    expect(colocated.binaryPath).toBe(colocatedBin);

    // Verify explicit binPath check on real disk
    const fakeBin = path.join(tmp, 'voice-cloner.exe');
    fs.writeFileSync(fakeBin, 'stub');
    const onDisk = resolveVoiceClonerBin({ binPath: fakeBin });
    expect(onDisk.exists).toBe(true);
    expect(onDisk.source).toBe('option');
  });
});

describe('voiceClonerCli — buildVoiceClonerDoctorArgs & buildVoiceClonerCloneArgs', () => {
  it('builds doctor args with and without --device and rejects invalid devices', () => {
    expect(buildVoiceClonerDoctorArgs()).toEqual(['doctor']);
    expect(buildVoiceClonerDoctorArgs('rocm')).toEqual(['doctor', '--device', 'rocm']);
    expect(buildVoiceClonerDoctorArgs('cpu')).toEqual(['doctor', '--device', 'cpu']);
    expect(() =>
      buildVoiceClonerDoctorArgs('tpu' as unknown as 'auto'),
    ).toThrow(/Invalid voice-cloner device/);
  });

  it('builds single-load multi-character clone args for turbo and omits exaggeration/cfg-weight', () => {
    const jobs: VoiceClonerLineJob[] = [
      {
        lineId: 'line-1',
        speaker: 'Jason',
        voiceRef: 'refs/jason.wav',
        text: 'Stand down right now.',
        outPath: 'out/line-1.wav',
      },
      {
        lineId: 'line-2',
        speaker: 'Lucia',
        voiceRef: 'refs/lucia.wav',
        text: 'You are already too late! [chuckle]',
        outPath: 'out/line-2.wav',
      },
    ];

    const args = buildVoiceClonerCloneArgs({
      jobs,
      variant: 'turbo',
      device: 'rocm',
      temperature: 0.75,
      exaggeration: 1.4,
      cfgWeight: 0.35,
      seed: 42,
      offline: true,
    });

    expect(args).toEqual([
      'clone',
      '-v',
      'refs/jason.wav',
      '-v',
      'refs/lucia.wav',
      '-t',
      'Stand down right now.',
      '-t',
      'You are already too late! [chuckle]',
      '-o',
      'out/line-1.wav',
      '-o',
      'out/line-2.wav',
      '--variant',
      'turbo',
      '--device',
      'rocm',
      '--temperature',
      '0.75',
      '--seed',
      '42',
      '--offline',
    ]);
    expect(args).not.toContain('--exaggeration');
    expect(args).not.toContain('--cfg-weight');
  });

  it('includes --exaggeration and --cfg-weight when variant is original', () => {
    const args = buildVoiceClonerCloneArgs({
      jobs: [
        {
          lineId: 'v1',
          speaker: 'Villain',
          voiceRef: 'villain-slug',
          text: 'No mercy!',
          outPath: 'out/villain.wav',
        },
      ],
      variant: 'original',
      exaggeration: 1.3,
      cfgWeight: 0.4,
      seed: 99,
    });

    expect(args).toEqual([
      'clone',
      '-v',
      'villain-slug',
      '-t',
      'No mercy!',
      '-o',
      'out/villain.wav',
      '--variant',
      'original',
      '--seed',
      '99',
      '--exaggeration',
      '1.3',
      '--cfg-weight',
      '0.4',
    ]);
  });

  it('validates empty jobs, blank fields, invalid variant, and non-finite numeric parameters', () => {
    expect(() => buildVoiceClonerCloneArgs({ jobs: [] })).toThrow(/at least one line job/i);

    const baseJob: VoiceClonerLineJob = {
      lineId: 'a',
      speaker: 'A',
      voiceRef: 'ref.wav',
      text: 'Hello',
      outPath: 'out.wav',
    };

    expect(() =>
      buildVoiceClonerCloneArgs({ jobs: [{ ...baseJob, voiceRef: '   ' }] }),
    ).toThrow(/voiceRef/);
    expect(() =>
      buildVoiceClonerCloneArgs({ jobs: [{ ...baseJob, text: '' }] }),
    ).toThrow(/text/);
    expect(() =>
      buildVoiceClonerCloneArgs({ jobs: [{ ...baseJob, outPath: '  ' }] }),
    ).toThrow(/outPath/);
    expect(() =>
      buildVoiceClonerCloneArgs({
        jobs: [baseJob],
        variant: 'ultra' as unknown as 'turbo',
      }),
    ).toThrow(/Invalid voice-cloner variant/);
    expect(() =>
      buildVoiceClonerCloneArgs({ jobs: [baseJob], temperature: Number.NaN }),
    ).toThrow(/temperature/);
    expect(() =>
      buildVoiceClonerCloneArgs({ jobs: [baseJob], seed: 3.14 }),
    ).toThrow(/seed/);
  });
});

describe('voiceClonerCli — parseVoiceClonerDoctorOutput & runVoiceClonerDoctor', () => {
  it('extracts Compute Device from ANSI Rich Unicode table output when all checks PASS', () => {
    const stdout = [
      '                Voice Cloner Diagnostics',
      '┏━━━━━━━━━━━━━━━━┳━━━━━━━━┳━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━┓',
      '┃ Check          ┃ Status ┃ Details                               ┃',
      '┡━━━━━━━━━━━━━━━━╇━━━━━━━━╇━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━┩',
      '│ Python (>=3.12)│ \x1b[32mPASS\x1b[0m   │ 3.12.9                                │',
      '│ Compute Device │ \x1b[32mPASS\x1b[0m   │ rocm (AMD Radeon RX 9070 XT, 16.0 GB) │',
      '│ Tensor Matmul  │ \x1b[32mPASS\x1b[0m   │ 64x64 float32 matmul finite on cuda   │',
      '│ Audio Codecs   │ \x1b[32mPASS\x1b[0m   │ Round-trip OK (WAV, MP3, FLAC)        │',
      '└────────────────┴────────┴───────────────────────────────────────┘',
    ].join('\n');

    const parsed = parseVoiceClonerDoctorOutput(stdout, 0);
    expect(parsed).toEqual({
      ok: true,
      deviceSummary: 'rocm (AMD Radeon RX 9070 XT, 16.0 GB)',
    });
  });

  it('handles wrapped multi-line Compute Device table rows and ASCII pipes', () => {
    const stdout = [
      '+----------------+--------+----------------------------------+',
      '| Python (>=3.12)| PASS   | 3.12.9                           |',
      '| Compute Device | PASS   | cuda (NVIDIA GeForce RTX 4090,   |',
      '|                |        | 24.0 GB VRAM)                    |',
      '+----------------+--------+----------------------------------+',
    ].join('\n');

    const parsed = parseVoiceClonerDoctorOutput(stdout, 0);
    expect(parsed).toEqual({
      ok: true,
      deviceSummary: 'cuda (NVIDIA GeForce RTX 4090, 24.0 GB VRAM)',
    });
  });

  it('reports ok=false on non-zero exit code or FAIL row', () => {
    const failRowStdout = [
      '│ Python (>=3.12)│ PASS │ 3.12.9       │',
      '│ Compute Device │ PASS │ cpu (16 core)│',
      '│ Audio Codecs   │ FAIL │ ffmpeg error │',
    ].join('\n');

    expect(parseVoiceClonerDoctorOutput(failRowStdout, 1)).toEqual({
      ok: false,
      deviceSummary: 'cpu (16 core)',
    });
    expect(parseVoiceClonerDoctorOutput(failRowStdout, 0).ok).toBe(false);
    expect(parseVoiceClonerDoctorOutput('Compute Device: mps (Apple M3 Max)', 0)).toEqual({
      ok: true,
      deviceSummary: 'mps (Apple M3 Max)',
    });
  });

  it('executes doctor via DI ExecRunner and propagates device flag', async () => {
    const mockRunner = vi.fn<ExecRunner>().mockResolvedValue({
      exitCode: 0,
      stdout: '│ Compute Device │ PASS │ rocm (AMD Radeon RX 9070 XT) │\n',
      stderr: '',
      durationMs: 412,
    });

    const result = await runVoiceClonerDoctor({
      device: 'rocm',
      binPath: '/mock/voice-cloner',
      execRunner: mockRunner,
      timeoutMs: 10000,
    });

    expect(mockRunner).toHaveBeenCalledTimes(1);
    expect(mockRunner).toHaveBeenCalledWith(
      '/mock/voice-cloner',
      ['doctor', '--device', 'rocm'],
      expect.objectContaining({ timeoutMs: 10000 }),
    );
    expect(result).toEqual({
      ok: true,
      binaryPath: '/mock/voice-cloner',
      deviceSummary: 'rocm (AMD Radeon RX 9070 XT)',
      exitCode: 0,
      stdout: '│ Compute Device │ PASS │ rocm (AMD Radeon RX 9070 XT) │\n',
      stderr: '',
      durationMs: 412,
    });
  });

  it('returns ok=false gracefully when binary does not exist and no execRunner is injected', async () => {
    const missingBin = path.join(createTempDir(), 'does-not-exist.exe');
    const result = await runVoiceClonerDoctor({ binPath: missingBin });
    expect(result.ok).toBe(false);
    expect(result.exitCode).toBe(-1);
    expect(result.binaryPath).toBe(missingBin);
    expect(result.stderr).toMatch(/not found/i);
  });
});

describe('voiceClonerCli — cloneVoicesWithCli', () => {
  it('creates nested output directories, runs single-load clone, collects warnings, and parses WAV metadata', async () => {
    const tmp = createTempDir();
    const out1 = path.join(tmp, 'nested', 'dir', 'line1.wav');
    const out2 = path.join(tmp, 'nested', 'dir', 'line2.wav');

    const { runner, calls } = makeMockCloneExecRunner([2.5, 3.25], {
      sampleRate: 24000,
      channels: 1,
      stdout: '\x1b[33mWarning:\x1b[0m Reference padded from 4.2s to 5.2s for turbo.\nDone.\n',
      stderr: 'Warning: Reference padded from 4.2s to 5.2s for turbo.\nWarning: Long line chunked.\n',
      durationMs: 3450,
    });

    const res = await cloneVoicesWithCli({
      binPath: '/mock/voice-cloner',
      variant: 'turbo',
      device: 'rocm',
      seed: 7,
      jobs: [
        {
          lineId: 'l1',
          speaker: 'Jason',
          voiceRef: 'refs/jason.wav',
          text: 'Line one',
          outPath: out1,
        },
        {
          lineId: 'l2',
          speaker: 'Lucia',
          voiceRef: 'refs/lucia.wav',
          text: 'Line two',
          outPath: out2,
        },
      ],
      execRunner: runner,
    });

    // Single-load invocation!
    expect(calls).toHaveLength(1);
    expect(calls[0].command).toBe('/mock/voice-cloner');
    expect(res.variant).toBe('turbo');
    expect(res.commandDurationMs).toBe(3450);
    expect(res.warnings).toEqual([
      'Warning: Reference padded from 4.2s to 5.2s for turbo.',
      'Warning: Long line chunked.',
    ]);

    expect(res.outputs).toHaveLength(2);
    expect(res.outputs[0]).toMatchObject({
      lineId: 'l1',
      speaker: 'Jason',
      voiceRef: 'refs/jason.wav',
      outputPath: out1,
      durationSec: 2.5,
      sampleRate: 24000,
      channels: 1,
    });
    expect(res.outputs[0].bytes).toBeGreaterThan(44);
    expect(res.outputs[1]).toMatchObject({
      lineId: 'l2',
      speaker: 'Lucia',
      durationSec: 3.25,
      sampleRate: 24000,
      channels: 1,
    });
  });

  it('throws descriptive error on non-zero CLI exit code', async () => {
    const tmp = createTempDir();
    const { runner } = makeMockCloneExecRunner([], {
      exitCode: 2,
      stderr: 'Error: Invalid reference clip (< 3.0s)',
    });

    await expect(
      cloneVoicesWithCli({
        binPath: '/mock/voice-cloner',
        jobs: [
          {
            lineId: 'bad',
            speaker: 'Jason',
            voiceRef: 'short.wav',
            text: 'Too short',
            outPath: path.join(tmp, 'bad.wav'),
          },
        ],
        execRunner: runner,
      }),
    ).rejects.toThrow(/exit code 2.*Invalid reference clip/);
  });

  it('throws if CLI exits 0 without producing an expected output WAV', async () => {
    const tmp = createTempDir();
    const runner: ExecRunner = async () => ({
      exitCode: 0,
      stdout: 'OK',
      stderr: '',
      durationMs: 100,
    });

    await expect(
      cloneVoicesWithCli({
        binPath: '/mock/voice-cloner',
        jobs: [
          {
            lineId: 'missing',
            speaker: 'Jason',
            voiceRef: 'ref.wav',
            text: 'Hello',
            outPath: path.join(tmp, 'never-created.wav'),
          },
        ],
        execRunner: runner,
      }),
    ).rejects.toThrow(/expected output WAV for line "missing" was not found/);
  });
});

describe('voiceClonerCli — cloneProjectVoiceovers', () => {
  it('matches speakerRefs case-insensitively, updates audioTracks & subtitles, and does not mutate input manifest', async () => {
    const projectDir = createTempDir();
    const refsDir = path.join(projectDir, 'refs');
    fs.mkdirSync(refsDir, { recursive: true });
    const jasonRef = path.join(refsDir, 'jason_ref.wav');
    fs.writeFileSync(jasonRef, buildSilentWav(5.0));

    const manifest = makeDialogueManifest();
    const originalSnapshot = structuredClone(manifest);

    const { runner, calls } = makeMockCloneExecRunner([3.5, 4.1, 3.2]);

    const res = await cloneProjectVoiceovers({
      projectDir,
      manifest,
      speakerRefs: {
        jason: 'refs/jason_ref.wav', // relative file inside projectDir -> resolved to abs path
        Lucia: 'lucia-saved-slug', // saved voice slug -> passed verbatim
      },
      binPath: '/mock/voice-cloner',
      execRunner: runner,
    });

    // Original manifest untouched
    expect(manifest).toEqual(originalSnapshot);

    // Single invocation for all 3 lines
    expect(calls).toHaveLength(1);
    expect(calls[0].args).toContain(jasonRef);
    expect(calls[0].args).toContain('lucia-saved-slug');

    expect(res.hasTimingIssues).toBe(false);
    expect(res.timingIssues).toHaveLength(0);
    expect(res.manifestWritten).toBe(false);
    expect(res.tracks).toHaveLength(3);
    expect(res.subtitles).toHaveLength(3);

    expect(res.tracks[0]).toMatchObject({
      id: 'jason-line-1',
      type: 'external',
      role: 'voiceover',
      src: 'audio/voiceovers/jason-line-1-cloned.wav',
      startSec: 0.25,
      durationSec: 3.5,
      gain: 0.96,
      speaker: 'JASON',
      shotId: 'shot-jason-1',
    });

    // Preserved non-voiceover tracks (bgm + sfx) plus 3 voiceover tracks
    expect(res.manifest.audioTracks).toHaveLength(5);
    expect(res.manifest.audioTracks?.[0].id).toBe('bgm_ambient');
    expect(res.manifest.audioTracks?.[1].id).toBe('sfx_door');

    // Preserved unrelated subtitle cue + 3 cloned cues with resolved speakerColor
    expect(res.manifest.subtitles).toHaveLength(4);
    expect(res.manifest.subtitles?.[0].id).toBe('sub_intro_note');
    expect(res.manifest.subtitles?.[1]).toMatchObject({
      id: 'sub_jason-line-1',
      startSec: 0.25,
      endSec: 3.75,
      speakerColor: '#ffb347',
    });
    expect(res.manifest.subtitles?.[2]).toMatchObject({
      id: 'sub_lucia-line-1',
      startSec: 5.25,
      endSec: 9.35,
      speakerColor: '#ff6eb4',
    });
  });

  it('fits shot durations, recomputes sequential timestamps & BGM length so validateVoiceoverTiming has 0 issues', async () => {
    const projectDir = createTempDir();
    const manifest = makeDialogueManifest();

    // Line 1: 4.44s -> 0.25 + 4.44 + 0.40 = 5.09s
    // Line 2: 5.44s (longer than original 5.0s shot!) -> 0.25 + 5.44 + 0.40 = 6.09s
    // Line 3: 3.40s -> 0.25 + 3.40 + 0.40 = 4.05s -> clamped to Math.max(4.5, 4.05) = 4.5s
    const { runner } = makeMockCloneExecRunner([4.44, 5.44, 3.4]);

    const res = await cloneProjectVoiceovers({
      projectDir,
      manifest,
      speakerRefs: {
        JASON: 'jason-voice',
        lucia: 'lucia-voice',
      },
      fitShotsToAudio: true,
      leadInSec: 0.25,
      trailOutSec: 0.4,
      binPath: '/mock/voice-cloner',
      execRunner: runner,
    });

    expect(res.hasTimingIssues).toBe(false);
    expect(res.timingIssues).toEqual([]);

    // Shot durations resized cleanly
    expect(res.manifest.shots[0].durationSec).toBe(5.09);
    expect(res.manifest.shots[1].durationSec).toBe(6.09);
    expect(res.manifest.shots[2].durationSec).toBe(4.5);

    // Sequential start times recomputed: 0 -> 5.09 -> 11.18 (total 15.68)
    expect(res.tracks[0].startSec).toBe(0.25);
    expect(res.tracks[1].startSec).toBe(5.34); // 5.09 + 0.25
    expect(res.tracks[2].startSec).toBe(11.43); // 11.18 + 0.25

    // Subtitles aligned with recomputed startSec + exact measured durations
    expect(res.subtitles[0]).toMatchObject({ startSec: 0.25, endSec: 4.69 });
    expect(res.subtitles[1]).toMatchObject({ startSec: 5.34, endSec: 10.78 });
    expect(res.subtitles[2]).toMatchObject({ startSec: 11.43, endSec: 14.83 });

    // BGM duration matches recomputed total project duration (15.68s)
    const totalDur = computeProjectDurationSec(res.manifest);
    expect(totalDur).toBeCloseTo(15.68, 2);
    const bgmTrack = res.manifest.audioTracks?.find((t) => t.id === 'bgm_ambient');
    expect(bgmTrack?.durationSec).toBe(15.68);
  });

  it('writes valid project.json atomically when writeManifest is true', async () => {
    const projectDir = createTempDir();
    const manifest = makeDialogueManifest();
    const { runner } = makeMockCloneExecRunner([2.8, 3.1, 2.5]);

    const res = await cloneProjectVoiceovers({
      projectDir,
      manifest,
      speakerRefs: {
        jason: 'jason-voice',
        lucia: 'lucia-voice',
      },
      outputSubdir: 'audio/cloned-v2',
      filenameSuffix: '',
      fitShotsToAudio: true,
      writeManifest: true,
      binPath: '/mock/voice-cloner',
      execRunner: runner,
    });

    expect(res.manifestWritten).toBe(true);
    expect(res.manifestPath).toBe(path.join(projectDir, 'project.json'));
    expect(fs.existsSync(res.manifestPath!)).toBe(true);

    const persisted = JSON.parse(fs.readFileSync(res.manifestPath!, 'utf8')) as ProjectManifest;
    const validation = validateProjectManifest(persisted);
    expect(validation.valid).toBe(true);
    expect(validation.errors).toEqual([]);

    expect(persisted.audioTracks?.find((t) => t.id === 'jason-line-1')).toMatchObject({
      src: 'audio/cloned-v2/jason-line-1.wav',
      durationSec: 2.8,
    });
  });

  it('throws clear errors on missing speakerRefs, empty voiceover lines, or escaping outputSubdir', async () => {
    const projectDir = createTempDir();
    const manifest = makeDialogueManifest();
    const { runner } = makeMockCloneExecRunner([2.0, 2.0, 2.0]);

    // Missing Lucia in speakerRefs
    await expect(
      cloneProjectVoiceovers({
        projectDir,
        manifest,
        speakerRefs: { jason: 'jason-voice' },
        binPath: '/mock/voice-cloner',
        execRunner: runner,
      }),
    ).rejects.toThrow(/No voice reference found.*LUCIA/i);

    // Path traversal escaping projectDir
    await expect(
      cloneProjectVoiceovers({
        projectDir,
        manifest,
        speakerRefs: { jason: 'jason-voice', lucia: 'lucia-voice' },
        outputSubdir: '../../outside',
        binPath: '/mock/voice-cloner',
        execRunner: runner,
      }),
    ).rejects.toThrow(/escapes project directory/i);

    // Empty voiceover lines
    const emptyManifest: ProjectManifest = {
      ...manifest,
      voiceover: { lines: [] },
    };
    await expect(
      cloneProjectVoiceovers({
        projectDir,
        manifest: emptyManifest,
        speakerRefs: { jason: 'jason-voice' },
        binPath: '/mock/voice-cloner',
        execRunner: runner,
      }),
    ).rejects.toThrow(/no voiceover\.lines to clone/i);
  });
});
