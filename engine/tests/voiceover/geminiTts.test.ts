import * as fs from 'node:fs';
import * as os from 'node:os';
import * as path from 'node:path';
import { afterEach, describe, expect, it, vi } from 'vitest';
import { validateProjectManifest } from '../../src/core/schema.js';
import type { ProjectManifest } from '../../src/core/types.js';
import {
  buildMultiSpeakerRequest,
  buildSingleSpeakerRequest,
  buildSilentWav,
  computeTtsCacheKey,
  DEFAULT_GEMINI_TTS_MODEL,
  extractAudioBufferFromInteraction,
  GEMINI_VOICE_CATALOG,
  getVoiceInfo,
  getVoicePreset,
  GTA_VICE_SPEAKERS,
  isKnownPrebuiltVoice,
  isRetryableTtsError,
  LITE_GEMINI_TTS_MODEL,
  listPrebuiltVoices,
  listVoicePresets,
  parseMultiSpeakerTranscript,
  parseWavMetadata,
  presetToSpeakerSpec,
  redactSecrets,
  requireGeminiApiKey,
  resolveGeminiApiKey,
  SUPPORTED_GEMINI_TTS_MODELS,
  synthesizeMultiSpeakerDialogue,
  synthesizeProjectVoiceovers,
  synthesizeVoiceoverLine,
  validateTtsModel,
  VoiceoverTimingError,
  type GeminiTtsClient,
  type InteractionResponseLike,
  type TtsInteractionRequest,
} from '../../src/voiceover/index.js';

const tempDirs: string[] = [];

function createTempDir(prefix = 'fg-vo-test-'): string {
  const dir = fs.mkdtempSync(path.join(os.tmpdir(), prefix));
  tempDirs.push(dir);
  return dir;
}

function makeWavInteractionResponse(
  durationSec: number,
  sampleRate = 24000,
  viaStepsFallback = false,
): InteractionResponseLike {
  const wavBytes = buildSilentWav(durationSec, sampleRate, 1, 16);
  const base64 = Buffer.from(wavBytes).toString('base64');
  if (viaStepsFallback) {
    return {
      id: 'int_steps_fallback',
      status: 'completed',
      steps: [
        {
          type: 'model_output',
          content: [
            {
              type: 'audio',
              mime_type: 'audio/wav',
              data: base64,
            },
          ],
        },
      ],
    };
  }
  return {
    id: 'int_primary',
    status: 'completed',
    output_audio: {
      type: 'audio',
      mime_type: 'audio/wav',
      data: base64,
    },
  };
}

afterEach(() => {
  while (tempDirs.length > 0) {
    const dir = tempDirs.pop();
    if (dir && fs.existsSync(dir)) {
      fs.rmSync(dir, { recursive: true, force: true });
    }
  }
});

describe('voicePresets — curated Gemini 3.8 voice catalog & character presets', () => {
  it('includes core Gemini 3.8 prebuilt voices and supports case-insensitive lookups', () => {
    const requiredVoices = [
      'Kore',
      'Puck',
      'Charon',
      'Fenrir',
      'Aoede',
      'Zephyr',
      'Orus',
      'Sulafat',
      'Algenib',
      'Achernar',
    ];
    expect(listPrebuiltVoices().length).toBeGreaterThanOrEqual(requiredVoices.length);
    for (const voice of requiredVoices) {
      expect(isKnownPrebuiltVoice(voice)).toBe(true);
      expect(isKnownPrebuiltVoice(voice.toLowerCase())).toBe(true);
      const info = getVoiceInfo(voice);
      expect(info?.name).toBe(voice);
    }
    expect(isKnownPrebuiltVoice('NonExistentVoice123')).toBe(false);
    expect(GEMINI_VOICE_CATALOG.length).toBe(listPrebuiltVoices().length);
  });

  it('provides GTA 6 and generic genre presets mapped to valid Gemini 3.8 voices', () => {
    const requiredPresets = [
      'dispatch',
      'lucia',
      'jason',
      'vcpd-air1',
      'trailer-narrator',
      'anime-hero',
      'cyberpunk-ai',
      'documentary-host',
    ];
    for (const id of requiredPresets) {
      const preset = getVoicePreset(id);
      expect(preset).toBeDefined();
      expect(isKnownPrebuiltVoice(preset!.voice)).toBe(true);
      expect(preset!.stylePrompt.length).toBeGreaterThan(10);
      expect(preset!.subtitleColor).toMatch(/^#[0-9a-f]{6}$/i);
    }

    // Alias lookup
    expect(getVoicePreset('air1')?.id).toBe('vcpd-air1');
    expect(getVoicePreset('VCPD-AIR1')?.id).toBe('vcpd-air1');
    expect(listVoicePresets('gta-vice')).toHaveLength(4);
    expect(GTA_VICE_SPEAKERS).toHaveLength(4);
    expect(new Set(GTA_VICE_SPEAKERS.map((s) => s.voice)).size).toBe(4);

    const luciaSpec = presetToSpeakerSpec('lucia', 'Lucia');
    expect(luciaSpec.name).toBe('Lucia');
    expect(luciaSpec.voice).toBe('Aoede');
    expect(() => presetToSpeakerSpec('unknown-preset')).toThrow(/Unknown voice preset/);
  });
});

describe('geminiTts — Gemini 3.8 model validation & zero deprecated model IDs', () => {
  it('defaults to gemini-3.8-flash-tts and accepts gemini-3.8-flash-lite-tts', () => {
    expect(DEFAULT_GEMINI_TTS_MODEL).toBe('gemini-3.8-flash-tts');
    expect(LITE_GEMINI_TTS_MODEL).toBe('gemini-3.8-flash-lite-tts');
    expect(SUPPORTED_GEMINI_TTS_MODELS).toEqual([
      'gemini-3.8-flash-tts',
      'gemini-3.8-flash-lite-tts',
    ]);

    expect(validateTtsModel(undefined)).toBe('gemini-3.8-flash-tts');
    expect(validateTtsModel('')).toBe('gemini-3.8-flash-tts');
    expect(validateTtsModel('gemini-3.8-flash-tts')).toBe('gemini-3.8-flash-tts');
    expect(validateTtsModel('gemini-3.8-flash-lite-tts')).toBe('gemini-3.8-flash-lite-tts');
  });

  it('rejects deprecated gemini-2.5 / gemini-2.0 / gemini-1.5 model IDs', () => {
    const deprecated = [
      'gemini-2.5-flash-preview-tts',
      'gemini-2.5-pro-preview-tts',
      'gemini-2.5-flash',
      'gemini-2.0-flash',
      'gemini-1.5-pro',
    ];
    for (const badModel of deprecated) {
      expect(() => validateTtsModel(badModel)).toThrow(/Unsupported or deprecated/);
      expect(() =>
        buildSingleSpeakerRequest({ text: 'Test line', voice: 'Kore', model: badModel }),
      ).toThrow(/Unsupported or deprecated/);
    }
  });

  it('contains zero deprecated model IDs anywhere in src/voiceover/', () => {
    const srcDir = path.resolve(process.cwd(), 'src', 'voiceover');
    const files = fs.readdirSync(srcDir).filter((f) => f.endsWith('.ts'));
    expect(files.length).toBeGreaterThanOrEqual(4);
    for (const file of files) {
      const content = fs.readFileSync(path.join(srcDir, file), 'utf8');
      expect(content).not.toMatch(/gemini-(?:2\.5|2\.0|1\.5)/i);
    }
  });
});

describe('geminiTts — exact v1beta Interactions API payload builders', () => {
  it('builds exact single-speaker payload with speech_metadata style annotation', () => {
    const req = buildSingleSpeakerRequest({
      text: 'All units, high-speed pursuit southbound on Ocean Drive.',
      voice: 'Kore',
      style: 'Urgent police radio dispatcher',
    });

    expect(req).toStrictEqual({
      model: 'gemini-3.8-flash-tts',
      input: [
        {
          type: 'user_input',
          content: [
            {
              type: 'text',
              text: 'All units, high-speed pursuit southbound on Ocean Drive.',
              annotations: [
                {
                  type: 'speech_metadata',
                  style: 'Urgent police radio dispatcher',
                },
              ],
            },
          ],
        },
      ],
      response_format: { type: 'audio' },
      generation_config: {
        speech_config: [{ voice: 'Kore' }],
      },
    });
  });

  it('omits annotations on single-speaker payload when style is omitted and supports lite model', () => {
    const req = buildSingleSpeakerRequest({
      model: 'gemini-3.8-flash-lite-tts',
      text: 'Welcome back to Vice City.',
      voice: 'Algenib',
    });

    expect(req.model).toBe('gemini-3.8-flash-lite-tts');
    expect(req.input[0].content[0]).toStrictEqual({
      type: 'text',
      text: 'Welcome back to Vice City.',
    });
    expect(req.input[0].content[0].annotations).toBeUndefined();
    expect(req.response_format).toStrictEqual({ type: 'audio' });
    expect(req.generation_config).toStrictEqual({
      speech_config: [{ voice: 'Algenib' }],
    });
  });

  it('builds exact multi-speaker payload with per-turn speaker & style annotations', () => {
    const req = buildMultiSpeakerRequest({
      turns: [
        { speaker: 'Lucia', text: 'Air support on the causeway!', style: 'Calm under fire' },
        { speaker: 'Jason', text: 'Hold on — cutting into Ocean Drive!' },
      ],
      speakers: [
        { speaker: 'Lucia', voice: 'Aoede' },
        { speaker: 'Jason', voice: 'Fenrir' },
      ],
    });

    expect(req).toStrictEqual({
      model: 'gemini-3.8-flash-tts',
      input: [
        {
          type: 'user_input',
          content: [
            {
              type: 'text',
              text: 'Air support on the causeway!',
              annotations: [
                {
                  type: 'speech_metadata',
                  speaker: 'Lucia',
                  style: 'Calm under fire',
                },
              ],
            },
            {
              type: 'text',
              text: 'Hold on — cutting into Ocean Drive!',
              annotations: [
                {
                  type: 'speech_metadata',
                  speaker: 'Jason',
                },
              ],
            },
          ],
        },
      ],
      response_format: { type: 'audio' },
      generation_config: {
        speech_config: {
          speakers: [
            { speaker: 'Lucia', voice: 'Aoede' },
            { speaker: 'Jason', voice: 'Fenrir' },
          ],
        },
      },
    });
  });

  it('rejects invalid single-speaker and multi-speaker inputs cleanly', () => {
    expect(() => buildSingleSpeakerRequest({ text: '   ', voice: 'Kore' })).toThrow(/non-empty/);
    expect(() => buildSingleSpeakerRequest({ text: 'Hi', voice: '' })).toThrow(/non-empty/);
    expect(() => buildMultiSpeakerRequest({ turns: [], speakers: [{ speaker: 'A', voice: 'Kore' }] })).toThrow();
    expect(() =>
      buildMultiSpeakerRequest({
        turns: [{ speaker: 'Unknown', text: 'Hello' }],
        speakers: [{ speaker: 'Lucia', voice: 'Aoede' }],
      }),
    ).toThrow(/unknown speaker/i);
    expect(() =>
      buildMultiSpeakerRequest({
        turns: [{ speaker: 'Lucia', text: 'Hello' }],
        speakers: [
          { speaker: 'Lucia', voice: 'Aoede' },
          { speaker: 'Lucia', voice: 'Kore' },
        ],
      }),
    ).toThrow(/Duplicate/);
  });

  it('parses multi-speaker transcripts and extracts audio from both output_audio and steps fallback', () => {
    const turns = parseMultiSpeakerTranscript(
      'Lucia: Watch the cruiser on the right!\nStay low.\nJason: I see it — punching it!',
      GTA_VICE_SPEAKERS,
    );
    expect(turns).toHaveLength(2);
    expect(turns[0].speaker).toBe('Lucia');
    expect(turns[0].text).toBe('Watch the cruiser on the right! Stay low.');
    expect(turns[1].speaker).toBe('Jason');
    expect(turns[1].text).toBe('I see it — punching it!');

    // Primary output_audio path
    const primaryBuf = extractAudioBufferFromInteraction(makeWavInteractionResponse(1.0, 24000, false));
    expect(parseWavMetadata(primaryBuf).durationSec).toBeCloseTo(1.0, 5);

    // Fallback model_output steps path
    const stepsBuf = extractAudioBufferFromInteraction(makeWavInteractionResponse(1.5, 24000, true));
    expect(parseWavMetadata(stepsBuf).durationSec).toBeCloseTo(1.5, 5);

    // Raw PCM audio/l16 fallback wrapping
    const rawPcm = Buffer.alloc(24000 * 2 * 0.5); // 0.5s mono 16-bit
    const wrapped = extractAudioBufferFromInteraction({
      output_audio: {
        type: 'audio',
        mime_type: 'audio/l16;rate=24000',
        data: rawPcm.toString('base64'),
      },
    });
    expect(parseWavMetadata(wrapped).durationSec).toBeCloseTo(0.5, 5);

    expect(() => extractAudioBufferFromInteraction({ status: 'completed' })).toThrow(/no audio data/i);
  });
});

describe('geminiTts — safe API key priority resolution & secret redaction', () => {
  it('follows strict priority: --api-key > GEMINI_API_KEY > GOOGLE_API_KEY > .env > config.json', () => {
    const rootDir = createTempDir('fg-key-test-');
    const homeDir = createTempDir('fg-home-test-');

    const envFilePath = path.join(rootDir, '.env');
    fs.writeFileSync(envFilePath, 'GEMINI_API_KEY=dotenv-gemini-key\nGOOGLE_API_KEY=dotenv-google-key\n', 'utf8');

    const configDir = path.join(homeDir, '.gemini', 'config', 'frame-gen-studio');
    fs.mkdirSync(configDir, { recursive: true });
    fs.writeFileSync(
      path.join(configDir, 'config.json'),
      JSON.stringify({ geminiApiKey: 'config-file-key' }),
      'utf8',
    );

    // 1. --api-key wins over everything
    expect(
      resolveGeminiApiKey({
        apiKey: 'cli-flag-key',
        env: { GEMINI_API_KEY: 'env-gemini-key', GOOGLE_API_KEY: 'env-google-key' },
        cwd: rootDir,
        homeDir,
      }),
    ).toStrictEqual({ apiKey: 'cli-flag-key', source: 'cli' });

    // 2. GEMINI_API_KEY wins over GOOGLE_API_KEY, .env, and config.json
    expect(
      resolveGeminiApiKey({
        env: { GEMINI_API_KEY: 'env-gemini-key', GOOGLE_API_KEY: 'env-google-key' },
        cwd: rootDir,
        homeDir,
      }),
    ).toStrictEqual({ apiKey: 'env-gemini-key', source: 'env:GEMINI_API_KEY' });

    // 3. GOOGLE_API_KEY wins over .env and config.json
    expect(
      resolveGeminiApiKey({
        env: { GOOGLE_API_KEY: 'env-google-key' },
        cwd: rootDir,
        homeDir,
      }),
    ).toStrictEqual({ apiKey: 'env-google-key', source: 'env:GOOGLE_API_KEY' });

    // 4. .env (via dotenv) wins over config.json
    expect(
      resolveGeminiApiKey({
        env: {},
        cwd: rootDir,
        homeDir,
      }),
    ).toStrictEqual({ apiKey: 'dotenv-gemini-key', source: 'dotenv:.env' });

    // 4b. .env falls back to GOOGLE_API_KEY inside .env if GEMINI_API_KEY is absent
    fs.writeFileSync(envFilePath, 'GOOGLE_API_KEY=dotenv-only-google-key\n', 'utf8');
    expect(
      resolveGeminiApiKey({
        env: {},
        cwd: rootDir,
        homeDir,
      }),
    ).toStrictEqual({ apiKey: 'dotenv-only-google-key', source: 'dotenv:.env' });

    // 5. ~/.gemini/config/frame-gen-studio/config.json fallback when .env absent
    fs.unlinkSync(envFilePath);
    expect(
      resolveGeminiApiKey({
        env: {},
        cwd: rootDir,
        homeDir,
      }),
    ).toStrictEqual({ apiKey: 'config-file-key', source: 'config-file' });

    // 6. None available -> null / requireGeminiApiKey throws cleanly
    const emptyHome = createTempDir('fg-empty-home-');
    expect(resolveGeminiApiKey({ env: {}, cwd: rootDir, homeDir: emptyHome })).toBeNull();
    expect(() => requireGeminiApiKey({ env: {}, cwd: rootDir, homeDir: emptyHome })).toThrow(
      /Gemini API key not found/,
    );
  });

  it('redacts secret API keys from surfaced errors', async () => {
    const secret = 'AIzaSySUPER_SECRET_TEST_KEY_999';
    expect(redactSecrets(`Request failed for key=${secret}`, secret)).toBe(
      'Request failed for key=[REDACTED]',
    );

    const cacheDir = createTempDir('fg-redact-cache-');
    const failingClient: GeminiTtsClient = {
      interactions: {
        create: vi.fn().mockRejectedValue(
          Object.assign(new Error(`401 Unauthorized for apiKey=${secret}`), { status: 401 }),
        ),
      },
    };

    await expect(
      synthesizeVoiceoverLine({
        text: 'Secret leak check',
        voice: 'Kore',
        apiKey: secret,
        cacheDir,
        clientFactory: () => failingClient,
        retry: { sleep: async () => {} },
      }),
    ).rejects.toThrow(/\[REDACTED\]/);

    try {
      await synthesizeVoiceoverLine({
        text: 'Secret leak check',
        voice: 'Kore',
        apiKey: secret,
        cacheDir,
        clientFactory: () => failingClient,
        retry: { sleep: async () => {} },
      });
    } catch (err) {
      expect((err as Error).message).not.toContain(secret);
    }
  });
});

describe('geminiTts — SHA-256 disk caching & exponential backoff retries', () => {
  it('writes SHA-256 cached WAV on miss and skips API call on cache hit', async () => {
    const cacheDir = createTempDir('fg-cache-');
    const outPath1 = path.join(cacheDir, 'out1.wav');
    const outPath2 = path.join(cacheDir, 'out2.wav');

    const createMock = vi.fn(async (_req: TtsInteractionRequest) =>
      makeWavInteractionResponse(1.25, 24000),
    );
    const clientFactory = vi.fn(() => ({ interactions: { create: createMock } }));

    // Miss -> calls API once
    const first = await synthesizeVoiceoverLine({
      text: 'All units intercept red muscle car.',
      voice: 'Kore',
      style: 'Crisp police radio',
      cacheDir,
      outputPath: outPath1,
      apiKey: 'mock-key',
      clientFactory,
    });

    expect(first.fromCache).toBe(false);
    expect(first.attempts).toBe(1);
    expect(first.wav.durationSec).toBeCloseTo(1.25, 5);
    expect(createMock).toHaveBeenCalledTimes(1);
    expect(fs.existsSync(path.join(cacheDir, `${first.cacheKey}.wav`))).toBe(true);
    expect(fs.existsSync(outPath1)).toBe(true);

    // Hit -> skips API completely (even without an API key!)
    const second = await synthesizeVoiceoverLine({
      text: 'All units intercept red muscle car.',
      voice: 'Kore',
      style: 'Crisp police radio',
      cacheDir,
      outputPath: outPath2,
      env: {},
      clientFactory,
    });

    expect(second.fromCache).toBe(true);
    expect(second.attempts).toBe(0);
    expect(second.cacheKey).toBe(first.cacheKey);
    expect(second.wav.durationSec).toBeCloseTo(1.25, 5);
    expect(createMock).toHaveBeenCalledTimes(1);
    expect(clientFactory).toHaveBeenCalledTimes(1);
    expect(fs.existsSync(outPath2)).toBe(true);

    // Changing model invalidates SHA-256 key and triggers API call
    const liteReq = buildSingleSpeakerRequest({
      model: 'gemini-3.8-flash-lite-tts',
      text: 'All units intercept red muscle car.',
      voice: 'Kore',
      style: 'Crisp police radio',
    });
    expect(computeTtsCacheKey(liteReq)).not.toBe(first.cacheKey);

    const third = await synthesizeVoiceoverLine({
      model: 'gemini-3.8-flash-lite-tts',
      text: 'All units intercept red muscle car.',
      voice: 'Kore',
      style: 'Crisp police radio',
      cacheDir,
      apiKey: 'mock-key',
      clientFactory,
    });
    expect(third.fromCache).toBe(false);
    expect(createMock).toHaveBeenCalledTimes(2);

    // forceRegenerate bypasses cache hit and calls API again
    const forced = await synthesizeVoiceoverLine({
      text: 'All units intercept red muscle car.',
      voice: 'Kore',
      style: 'Crisp police radio',
      cacheDir,
      forceRegenerate: true,
      apiKey: 'mock-key',
      clientFactory,
    });
    expect(forced.fromCache).toBe(false);
    expect(createMock).toHaveBeenCalledTimes(3);

    // Corrupt cached WAV on disk is safely detected and regenerated
    fs.writeFileSync(path.join(cacheDir, `${first.cacheKey}.wav`), Buffer.from('CORRUPT-DATA'));
    const recovered = await synthesizeVoiceoverLine({
      text: 'All units intercept red muscle car.',
      voice: 'Kore',
      style: 'Crisp police radio',
      cacheDir,
      apiKey: 'mock-key',
      clientFactory,
    });
    expect(recovered.fromCache).toBe(false);
    expect(recovered.wav.durationSec).toBeCloseTo(1.25, 5);
    expect(createMock).toHaveBeenCalledTimes(4);
  });

  it('retries HTTP 429 rate-limit error and succeeds on attempt 2 with backoff', async () => {
    const cacheDir = createTempDir('fg-retry-429-');
    const sleptDelays: number[] = [];
    const retryEvents: Array<{ attempt: number; status?: number; delayMs: number }> = [];

    let callCount = 0;
    const createMock = vi.fn(async () => {
      callCount += 1;
      if (callCount === 1) {
        throw Object.assign(new Error('429 RESOURCE_EXHAUSTED: rate limit exceeded'), {
          status: 429,
        });
      }
      return makeWavInteractionResponse(2.0, 24000);
    });

    const result = await synthesizeVoiceoverLine({
      text: 'Chopper Air-1 has visual.',
      speaker: 'vcpd-air1',
      cacheDir,
      apiKey: 'mock-key',
      clientFactory: () => ({ interactions: { create: createMock } }),
      retry: {
        maxRetries: 3,
        baseDelayMs: 500,
        jitterRatio: 0,
        sleep: async (ms) => {
          sleptDelays.push(ms);
        },
        onRetry: (info) => {
          retryEvents.push({ attempt: info.attempt, status: info.status, delayMs: info.delayMs });
        },
      },
    });

    expect(result.attempts).toBe(2);
    expect(result.fromCache).toBe(false);
    expect(result.wav.durationSec).toBeCloseTo(2.0, 5);
    expect(createMock).toHaveBeenCalledTimes(2);
    expect(sleptDelays).toEqual([500]);
    expect(retryEvents).toEqual([{ attempt: 1, status: 429, delayMs: 500 }]);

    // Respects Retry-After header when larger than base exponential delay
    const retryAfterDelays: number[] = [];
    let raCalls = 0;
    const raClient: GeminiTtsClient = {
      interactions: {
        create: vi.fn(async () => {
          raCalls += 1;
          if (raCalls === 1) {
            throw Object.assign(new Error('429 Too Many Requests'), {
              status: 429,
              headers: { 'retry-after': '2' },
            });
          }
          return makeWavInteractionResponse(0.75, 24000);
        }),
      },
    };
    const raResult = await synthesizeVoiceoverLine({
      text: 'Respect retry-after header.',
      voice: 'Kore',
      disableCache: true,
      apiKey: 'mock-key',
      clientFactory: () => raClient,
      retry: {
        maxRetries: 2,
        baseDelayMs: 300,
        jitterRatio: 0,
        sleep: async (ms) => {
          retryAfterDelays.push(ms);
        },
      },
    });
    expect(raResult.attempts).toBe(2);
    expect(retryAfterDelays).toEqual([2000]);
  });

  it('applies exponential backoff on transient 503 errors and does not retry 400 errors', async () => {
    const cacheDir = createTempDir('fg-retry-5xx-');
    const sleptDelays: number[] = [];

    let calls = 0;
    const transientClient: GeminiTtsClient = {
      interactions: {
        create: vi.fn(async () => {
          calls += 1;
          if (calls <= 2) {
            throw Object.assign(new Error('503 Service Unavailable'), { status: 503 });
          }
          return makeWavInteractionResponse(1.0, 24000, true);
        }),
      },
    };

    const res = await synthesizeMultiSpeakerDialogue({
      turns: [
        { speaker: 'Lucia', text: 'Left turn ahead.' },
        { speaker: 'Jason', text: 'Got it!' },
      ],
      speakers: [
        { speaker: 'Lucia', voice: 'Aoede' },
        { speaker: 'Jason', voice: 'Fenrir' },
      ],
      cacheDir,
      apiKey: 'mock-key',
      clientFactory: () => transientClient,
      retry: {
        maxRetries: 3,
        baseDelayMs: 250,
        jitterRatio: 0,
        sleep: async (ms) => {
          sleptDelays.push(ms);
        },
      },
    });

    expect(res.attempts).toBe(3);
    expect(sleptDelays).toEqual([250, 500]);
    expect(res.wav.durationSec).toBeCloseTo(1.0, 5);

    // 400 Bad Request must NOT retry
    expect(isRetryableTtsError(Object.assign(new Error('Bad Request'), { status: 400 })).retryable).toBe(false);
    const badSleep = vi.fn(async () => {});
    const badClient: GeminiTtsClient = {
      interactions: {
        create: vi.fn().mockRejectedValue(Object.assign(new Error('400 Invalid voice'), { status: 400 })),
      },
    };
    await expect(
      synthesizeVoiceoverLine({
        text: 'Will fail immediately',
        voice: 'Kore',
        disableCache: true,
        apiKey: 'mock-key',
        clientFactory: () => badClient,
        retry: { maxRetries: 3, sleep: badSleep },
      }),
    ).rejects.toThrow(/after 1 attempt/);
    expect(badSleep).not.toHaveBeenCalled();
  });
});

describe('geminiTts — synthesizeProjectVoiceovers end-to-end with mocked client', () => {
  function createGtaProjectManifest(): ProjectManifest {
    return {
      version: 1,
      id: 'vice-sunset-chase',
      title: 'Vice Sunset Chase',
      theme: 'gta-vice',
      width: 1920,
      height: 1080,
      fps: 30,
      shots: [
        {
          id: 'intro_card',
          type: 'title_card',
          durationSec: 2.0,
          title: 'VICE SUNSET CHASE',
        },
        {
          id: 'duo_establish',
          type: 'parallax_still',
          src: 'assets/duo.jpg',
          durationSec: 4.0,
        },
        {
          id: 'bridge_chase',
          type: 'contact_sheet',
          src: 'assets/sheet.jpg',
          grid: { cols: 3, rows: 3 },
          sourceFps: 2.0, // (9 - 1) / 2.0 = 4.0s
        },
      ],
      voiceover: {
        model: 'gemini-3.8-flash-tts',
        speakers: [...GTA_VICE_SPEAKERS],
        lines: [
          {
            id: 'vo_01_dispatch',
            startSec: 0.2,
            maxEndSec: 1.9,
            shotId: 'intro_card',
            speaker: 'Dispatch',
            text: 'All units, 10-80 pursuit heading east on Vice Causeway.',
          },
          {
            id: 'vo_02_duo_dialogue',
            startSec: 2.3,
            maxEndSec: 5.8,
            shotId: 'duo_establish',
            speakers: [
              { name: 'Lucia', voice: 'Aoede', stylePrompt: 'Confident under fire' },
              { name: 'Jason', voice: 'Fenrir', stylePrompt: 'Focused getaway driver' },
            ],
            text: 'Lucia: Chopper is closing in!\nJason: Let them chase the sunset.',
          },
          {
            id: 'vo_03_air1',
            startSec: 6.3,
            maxEndSec: 9.8,
            shotId: 'bridge_chase',
            speaker: 'Air1',
            text: 'Air-1 has visual — suspect hitting one-twenty across the bridge.',
          },
        ],
      },
    };
  }

  it('synthesizes project voiceovers, verifies zero bleed/overlap, produces valid ExternalAudioTrack[], and caches on repeat', async () => {
    const projectDir = createTempDir('fg-proj-vo-');
    const manifest = createGtaProjectManifest();

    const capturedPayloads: TtsInteractionRequest[] = [];
    const durationByIndex = [1.4, 3.0, 2.5];

    const clientFactory = vi.fn(
      (_apiKey: string): GeminiTtsClient => ({
        interactions: {
          create: vi.fn(async (params: TtsInteractionRequest) => {
            const idx = capturedPayloads.length;
            capturedPayloads.push(params);
            return makeWavInteractionResponse(durationByIndex[idx] ?? 1.0, 24000);
          }),
        },
      }),
    );

    const result = await synthesizeProjectVoiceovers(manifest, projectDir, {
      apiKey: 'mock-project-key',
      clientFactory,
      strictTiming: true,
    });

    expect(result.model).toBe('gemini-3.8-flash-tts');
    expect(result.apiCalls).toBe(3);
    expect(result.cacheHits).toBe(0);
    expect(result.hasTimingIssues).toBe(false);
    expect(result.timingIssues).toEqual([]);
    expect(result.tracks).toHaveLength(3);
    expect(result.subtitles).toHaveLength(3);

    // Verify exact v1beta request structures: single, multi, single
    expect(capturedPayloads).toHaveLength(3);
    expect(capturedPayloads[0].model).toBe('gemini-3.8-flash-tts');
    expect(Array.isArray(capturedPayloads[0].generation_config.speech_config)).toBe(true);
    expect(capturedPayloads[0].generation_config.speech_config).toStrictEqual([{ voice: 'Kore' }]);

    expect(Array.isArray(capturedPayloads[1].generation_config.speech_config)).toBe(false);
    expect(capturedPayloads[1].generation_config.speech_config).toStrictEqual({
      speakers: [
        { speaker: 'Lucia', voice: 'Aoede' },
        { speaker: 'Jason', voice: 'Fenrir' },
      ],
    });
    expect(capturedPayloads[1].input[0].content).toHaveLength(2);
    expect(capturedPayloads[1].input[0].content[0].annotations?.[0]).toStrictEqual({
      type: 'speech_metadata',
      speaker: 'Lucia',
      style: 'Confident under fire',
    });

    expect(capturedPayloads[2].generation_config.speech_config).toStrictEqual([{ voice: 'Charon' }]);

    // Verify generated WAV files exist on disk & ExternalAudioTrack[] conforms to frozen schema
    for (let i = 0; i < result.tracks.length; i++) {
      const track = result.tracks[i];
      expect(track.type).toBe('external');
      expect(track.role).toBe('voiceover');
      expect(track.src).toBe(`audio/voiceovers/${manifest.voiceover!.lines[i].id}.wav`);
      expect(track.durationSec).toBeCloseTo(durationByIndex[i], 5);

      const absWav = path.join(projectDir, track.src);
      expect(fs.existsSync(absWav)).toBe(true);
      expect(parseWavMetadata(fs.readFileSync(absWav)).durationSec).toBeCloseTo(
        durationByIndex[i],
        5,
      );
    }

    // Confirm resulting manifest with wired tracks & subtitles passes frozen core manifest validator!
    const wiredManifest: ProjectManifest = {
      ...manifest,
      audioTracks: result.tracks,
      subtitles: result.subtitles,
    };
    const validation = validateProjectManifest(wiredManifest);
    expect(validation.valid).toBe(true);
    expect(validation.errors).toEqual([]);

    // Second run must be a 100% cache hit with zero API calls
    const secondRun = await synthesizeProjectVoiceovers(manifest, projectDir, {
      env: {},
      clientFactory,
    });
    expect(secondRun.cacheHits).toBe(3);
    expect(secondRun.apiCalls).toBe(0);
    expect(capturedPayloads).toHaveLength(3);
  });

  it('detects voiceover overlap, shot bleed, and maxEndSec bleed (and throws under strictTiming)', async () => {
    const projectDir = createTempDir('fg-proj-bleed-');
    const manifest = createGtaProjectManifest();

    // Return long 4.5s WAVs for every line so line 1 bleeds past intro_card (2.0s) AND overlaps line 2 (2.3s)!
    const clientFactory = () => ({
      interactions: {
        create: vi.fn(async () => makeWavInteractionResponse(4.5, 24000)),
      },
    });

    const report = await synthesizeProjectVoiceovers(manifest, projectDir, {
      apiKey: 'mock-key',
      clientFactory,
      strictTiming: false,
    });

    expect(report.hasTimingIssues).toBe(true);
    const kinds = new Set(report.timingIssues.map((i) => i.kind));
    expect(kinds.has('overlap')).toBe(true);
    expect(kinds.has('shot-bleed')).toBe(true);
    expect(kinds.has('max-end-bleed')).toBe(true);
    expect(kinds.has('project-bleed')).toBe(true);

    await expect(
      synthesizeProjectVoiceovers(manifest, projectDir, {
        apiKey: 'mock-key',
        clientFactory,
        strictTiming: true,
      }),
    ).rejects.toThrow(VoiceoverTimingError);
  });

  it('blocks path-traversal outputPath outside projectDir', async () => {
    const projectDir = createTempDir('fg-proj-traversal-');
    const manifest = createGtaProjectManifest();
    manifest.voiceover!.lines = [
      {
        id: 'evil',
        startSec: 0,
        speaker: 'Dispatch',
        text: 'Escape test',
        outputPath: '../../escape.wav',
      },
    ];

    await expect(
      synthesizeProjectVoiceovers(manifest, projectDir, {
        apiKey: 'mock-key',
        clientFactory: () => ({
          interactions: {
            create: vi.fn(async () => makeWavInteractionResponse(0.5)),
          },
        }),
      }),
    ).rejects.toThrow(/escapes project directory/);
  });

  it('supports fallbackToSubtitles when manifest.voiceover is omitted', async () => {
    const projectDir = createTempDir('fg-proj-sub-fallback-');
    const manifest: ProjectManifest = {
      version: 1,
      id: 'sub-only-demo',
      title: 'Subtitle Fallback Demo',
      width: 1280,
      height: 720,
      fps: 24,
      shots: [{ id: 'shot_1', type: 'title_card', durationSec: 4.0, title: 'INTRO' }],
      subtitles: [
        {
          id: 'cue_1',
          startSec: 0.25,
          endSec: 3.5,
          speaker: 'trailer-narrator',
          text: 'In a city built on neon and chrome.',
          shotId: 'shot_1',
        },
      ],
    };

    const res = await synthesizeProjectVoiceovers(manifest, projectDir, {
      apiKey: 'mock-key',
      fallbackToSubtitles: true,
      clientFactory: () => ({
        interactions: {
          create: vi.fn(async () => makeWavInteractionResponse(2.0, 24000)),
        },
      }),
    });

    expect(res.tracks).toHaveLength(1);
    expect(res.tracks[0].src).toBe('audio/voiceovers/cue_1.wav');
    expect(res.tracks[0].durationSec).toBeCloseTo(2.0, 5);
    expect(res.hasTimingIssues).toBe(false);
  });
});
