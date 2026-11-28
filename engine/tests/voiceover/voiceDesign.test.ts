import * as fs from 'node:fs';
import * as os from 'node:os';
import * as path from 'node:path';
import { afterEach, describe, expect, it, vi } from 'vitest';
import {
  buildCreateDesignedVoiceRequest,
  buildRemixVoiceRequest,
  buildSilentWav,
  createDefaultGeminiVoicesClient,
  createDesignedVoice,
  DEFAULT_GEMINI_TTS_MODEL,
  deleteVoice,
  extractSampleAudioBuffer,
  getVoice,
  isRiffWav,
  listVoices,
  LITE_GEMINI_TTS_MODEL,
  normalizeVoiceId,
  parseWavMetadata,
  remixVoice,
  WavParseError,
  type CreateVoiceApiRequest,
  type GeminiVoicesClient,
  type ListVoicesApiParams,
  type VoiceResourceLike,
} from '../../src/voiceover/index.js';

const tempDirs: string[] = [];

function createTempDir(prefix = 'fg-voice-design-test-'): string {
  const dir = fs.mkdtempSync(path.join(os.tmpdir(), prefix));
  tempDirs.push(dir);
  return dir;
}

function makeMockVoicesClient(overrides: Partial<GeminiVoicesClient['voices']> = {}): GeminiVoicesClient {
  return {
    voices: {
      create: vi.fn(async (params: CreateVoiceApiRequest): Promise<VoiceResourceLike> => ({
        id: 'voice_mock_default',
        display_name: params.voice.display_name,
        type: params.voice.type,
        model: params.voice.model,
        prompted: { ...params.voice.prompted },
      })),
      list: vi.fn(async () => ({ voices: [] })),
      get: vi.fn(async (id: string) => ({
        id,
        type: 'prompted',
        model: DEFAULT_GEMINI_TTS_MODEL,
      })),
      delete: vi.fn(async () => ({})),
      ...overrides,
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

describe('voiceDesign — pure POST /v1beta/voices request builders', () => {
  it('builds exact Voice Design payload with default Gemini 3.8 model and metadata fields', () => {
    const payload = buildCreateDesignedVoiceRequest({
      displayName: 'Lucia Caminos',
      gender: 'female',
      languageCode: 'en-US',
      input: 'Warm, confident young Latina woman from Miami with subtle rasp and dry humor.',
    });

    expect(payload).toStrictEqual({
      store: true,
      voice: {
        model: 'gemini-3.8-flash-tts',
        type: 'prompted',
        display_name: 'Lucia Caminos',
        gender: 'female',
        language_code: 'en-US',
        prompted: {
          input: 'Warm, confident young Latina woman from Miami with subtle rasp and dry humor.',
        },
      },
    });
  });

  it('omits unset or whitespace-only optional fields and supports lite model + discovery metadata', () => {
    const minimal = buildCreateDesignedVoiceRequest({
      input: '  Calm documentary narrator with steady baritone cadence.  ',
      displayName: '   ',
      gender: '',
    });

    expect(minimal).toStrictEqual({
      store: true,
      voice: {
        model: DEFAULT_GEMINI_TTS_MODEL,
        type: 'prompted',
        prompted: {
          input: 'Calm documentary narrator with steady baritone cadence.',
        },
      },
    });
    expect('display_name' in minimal.voice).toBe(false);
    expect('gender' in minimal.voice).toBe(false);
    expect('language_code' in minimal.voice).toBe(false);

    const rich = buildCreateDesignedVoiceRequest({
      model: LITE_GEMINI_TTS_MODEL,
      displayName: 'Vice Dispatch',
      description: 'Crisp tactical police radio dispatcher',
      gender: 'female',
      languageCode: 'en-US',
      regionCode: 'US',
      accent: 'American',
      persona: 'Focused, Authoritative',
      context: 'Tactical Radio',
      pitch: 'medium',
      input: 'Clear, brisk female dispatch operator over clean studio radio mic.',
    });

    expect(rich).toStrictEqual({
      store: true,
      voice: {
        model: 'gemini-3.8-flash-lite-tts',
        type: 'prompted',
        display_name: 'Vice Dispatch',
        description: 'Crisp tactical police radio dispatcher',
        gender: 'female',
        language_code: 'en-US',
        region_code: 'US',
        accent: 'American',
        persona: 'Focused, Authoritative',
        context: 'Tactical Radio',
        pitch: 'medium',
        prompted: {
          input: 'Clear, brisk female dispatch operator over clean studio radio mic.',
        },
      },
    });
  });

  it('rejects empty or whitespace-only Voice Design prompt input', () => {
    expect(() => buildCreateDesignedVoiceRequest({ input: '' })).toThrow(/non-empty string/i);
    expect(() => buildCreateDesignedVoiceRequest({ input: '   \t\n  ' })).toThrow(/non-empty string/i);
  });

  it('rejects deprecated Gemini 2.5 / 2.0 / 1.5 and unknown model IDs in design and remix builders', () => {
    const badModels = [
      'gemini-2.5-flash-preview-tts',
      'gemini-2.5-pro-preview-tts',
      'gemini-2.5-flash',
      'gemini-2.0-flash',
      'gemini-1.5-pro',
      'custom-unknown-tts',
    ];

    for (const badModel of badModels) {
      expect(() =>
        buildCreateDesignedVoiceRequest({
          model: badModel,
          input: 'Crisp studio narrator voice.',
        }),
      ).toThrow(/Unsupported or deprecated/);

      expect(() =>
        buildRemixVoiceRequest({
          model: badModel,
          baseVoice: 'Kore',
          input: 'Slightly deeper and calmer.',
        }),
      ).toThrow(/Unsupported or deprecated/);
    }
  });

  it('builds exact Voice Remixing payload from a prebuilt or extended-library base voice', () => {
    const payload = buildRemixVoiceRequest({
      baseVoice: 'Fenrir',
      displayName: 'Jason Duval (Relaxed)',
      gender: 'male',
      languageCode: 'en-US',
      input: 'Keep the gritty baritone timbre but make it warmer, slower, and laid-back.',
    });

    expect(payload).toStrictEqual({
      store: true,
      voice: {
        model: 'gemini-3.8-flash-tts',
        type: 'prompted',
        display_name: 'Jason Duval (Relaxed)',
        gender: 'male',
        language_code: 'en-US',
        prompted: {
          base_voice: 'Fenrir',
          input: 'Keep the gritty baritone timbre but make it warmer, slower, and laid-back.',
        },
      },
    });
  });

  it('supports stored voice_... base voice IDs and strips optional voices/ prefix in buildRemixVoiceRequest', () => {
    const direct = buildRemixVoiceRequest({
      baseVoice: 'voice_lucia_base01',
      input: 'Make the delivery slightly huskier and more intimate for a late-night scene.',
    });
    expect(direct.voice.prompted).toStrictEqual({
      base_voice: 'voice_lucia_base01',
      input: 'Make the delivery slightly huskier and more intimate for a late-night scene.',
    });

    const prefixed = buildRemixVoiceRequest({
      baseVoice: '  voices/voice_lucia_base01  ',
      input: 'Add subtle amusement and slightly quicker pacing.',
    });
    expect(prefixed.voice.prompted.base_voice).toBe('voice_lucia_base01');
  });

  it('rejects empty baseVoice or empty input in buildRemixVoiceRequest', () => {
    expect(() =>
      buildRemixVoiceRequest({ baseVoice: '', input: 'Lower the pitch slightly.' }),
    ).toThrow(/baseVoice/i);
    expect(() =>
      buildRemixVoiceRequest({ baseVoice: 'voices/   ', input: 'Lower the pitch slightly.' }),
    ).toThrow(/baseVoice/i);
    expect(() =>
      buildRemixVoiceRequest({ baseVoice: 'Kore', input: '   ' }),
    ).toThrow(/non-empty string/i);
  });
});

describe('voiceDesign — extractSampleAudioBuffer & normalizeVoiceId', () => {
  it('passes valid RIFF/WAVE sample_audio bytes through untouched', () => {
    const wavBytes = buildSilentWav(1.25, 24000, 1, 16);
    const voiceResp: VoiceResourceLike = {
      id: 'voice_wav_pass',
      type: 'prompted',
      sample_audio: {
        mime_type: 'audio/wav',
        data: Buffer.from(wavBytes).toString('base64'),
      },
    };

    const extracted = extractSampleAudioBuffer(voiceResp);
    expect(extracted).not.toBeNull();
    expect(isRiffWav(extracted!)).toBe(true);
    expect(Buffer.compare(extracted!, Buffer.from(wavBytes))).toBe(0);

    const meta = parseWavMetadata(extracted!);
    expect(meta.sampleRate).toBe(24000);
    expect(meta.channels).toBe(1);
    expect(meta.bitsPerSample).toBe(16);
    expect(meta.durationSec).toBeCloseTo(1.25, 6);
  });

  it('wraps raw 16-bit PCM sample_audio into a valid RIFF/WAVE container using MIME rate & channels', () => {
    // 0.5 seconds of 16-bit stereo PCM at 16000 Hz => 16000 * 0.5 * 2 ch * 2 bytes = 32000 bytes
    const rawPcm = Buffer.alloc(32000, 0);
    const voiceResp: VoiceResourceLike = {
      id: 'voice_pcm_wrap',
      type: 'prompted',
      sample_audio: {
        mime_type: 'audio/l16;rate=16000;channels=2',
        data: rawPcm.toString('base64'),
      },
    };

    const extracted = extractSampleAudioBuffer(voiceResp);
    expect(extracted).not.toBeNull();
    expect(isRiffWav(extracted!)).toBe(true);
    expect(extracted!.byteLength).toBe(44 + rawPcm.byteLength);

    const meta = parseWavMetadata(extracted!);
    expect(meta.sampleRate).toBe(16000);
    expect(meta.channels).toBe(2);
    expect(meta.bitsPerSample).toBe(16);
    expect(meta.durationSec).toBeCloseTo(0.5, 6);

    // Also defaults to 24kHz mono when audio/pcm omits parameters
    const monoPcm = Buffer.alloc(24000 * 2, 0); // 1.0s @ 24kHz mono 16-bit
    const wrappedDefault = extractSampleAudioBuffer({
      id: 'voice_pcm_default',
      sample_audio: {
        mime_type: 'audio/pcm',
        data: monoPcm.toString('base64'),
      },
    });
    expect(wrappedDefault).not.toBeNull();
    expect(parseWavMetadata(wrappedDefault!).durationSec).toBeCloseTo(1.0, 6);
  });

  it('returns null when voiceResponse, sample_audio, or sample_audio.data is absent', () => {
    expect(extractSampleAudioBuffer(undefined)).toBeNull();
    expect(extractSampleAudioBuffer(null)).toBeNull();
    expect(extractSampleAudioBuffer({ id: 'voice_no_sample', type: 'prompted' })).toBeNull();
    expect(extractSampleAudioBuffer({ id: 'voice_empty_obj', sample_audio: {} })).toBeNull();
  });

  it('rejects explicitly empty or zero-byte base64 sample_audio.data', () => {
    expect(() =>
      extractSampleAudioBuffer({
        id: 'voice_empty_str',
        sample_audio: { mime_type: 'audio/wav', data: '' },
      }),
    ).toThrow(/empty base64 sample_audio/i);

    expect(() =>
      extractSampleAudioBuffer({
        id: 'voice_spaces',
        sample_audio: { mime_type: 'audio/wav', data: '   \n  ' },
      }),
    ).toThrow(/empty base64 sample_audio/i);

    expect(() =>
      extractSampleAudioBuffer({
        id: 'voice_pad_only',
        sample_audio: { mime_type: 'audio/wav', data: '====' },
      }),
    ).toThrow(/empty base64 sample_audio/i);
  });

  it('normalizes voice IDs with or without voices/ prefix and rejects blanks', () => {
    expect(normalizeVoiceId('voice_abc123')).toBe('voice_abc123');
    expect(normalizeVoiceId('  voices/voice_abc123  ')).toBe('voice_abc123');
    expect(normalizeVoiceId('VOICES/voice_XYZ')).toBe('voice_XYZ');
    expect(() => normalizeVoiceId('')).toThrow(/non-empty/i);
    expect(() => normalizeVoiceId('voices/   ')).toThrow(/non-empty/i);
  });
});

describe('voiceDesign — createDesignedVoice & remixVoice with DI mock clients', () => {
  it('createDesignedVoice writes sample_audio preview WAV to temp dir and measures exact duration', async () => {
    const tmpDir = createTempDir();
    const previewOutPath = path.join(tmpDir, 'previews', 'lucia_custom.wav');
    const wavBytes = buildSilentWav(2.4, 24000, 1, 16);

    const createSpy = vi.fn(async (params: CreateVoiceApiRequest): Promise<VoiceResourceLike> => ({
      id: 'voice_lucia_designed_01',
      display_name: params.voice.display_name,
      type: 'prompted',
      model: params.voice.model,
      expire_time: '2027-11-24T00:00:00Z',
      prompted: { input: params.voice.prompted.input },
      sample_audio: {
        mime_type: 'audio/wav',
        data: Buffer.from(wavBytes).toString('base64'),
      },
    }));

    const mockClient = makeMockVoicesClient({ create: createSpy });
    const result = await createDesignedVoice({
      displayName: 'Lucia Custom',
      gender: 'female',
      languageCode: 'en-US',
      input: 'Warm, grounded Latina voice with subtle Miami cadence and confident dry humor.',
      previewOutPath,
      clientFactory: () => mockClient,
    });

    expect(createSpy).toHaveBeenCalledTimes(1);
    expect(createSpy).toHaveBeenCalledWith({
      store: true,
      voice: {
        model: 'gemini-3.8-flash-tts',
        type: 'prompted',
        display_name: 'Lucia Custom',
        gender: 'female',
        language_code: 'en-US',
        prompted: {
          input: 'Warm, grounded Latina voice with subtle Miami cadence and confident dry humor.',
        },
      },
    });

    expect(result.id).toBe('voice_lucia_designed_01');
    expect(result.displayName).toBe('Lucia Custom');
    expect(result.type).toBe('prompted');
    expect(result.model).toBe('gemini-3.8-flash-tts');
    expect(result.expireTime).toBe('2027-11-24T00:00:00Z');
    expect(result.previewPath).toBe(previewOutPath);
    expect(result.previewDurationSec).toBeCloseTo(2.4, 6);
    expect(result.previewWav?.sampleRate).toBe(24000);
    expect(result.raw.id).toBe('voice_lucia_designed_01');

    // Verify file written to disk is an intact RIFF/WAVE matching exact duration
    expect(fs.existsSync(previewOutPath)).toBe(true);
    const diskBytes = fs.readFileSync(previewOutPath);
    expect(isRiffWav(diskBytes)).toBe(true);
    const diskMeta = parseWavMetadata(diskBytes);
    expect(diskMeta.durationSec).toBeCloseTo(2.4, 6);
    expect(diskMeta.sampleRate).toBe(24000);
  });

  it('createDesignedVoice wraps PCM preview audio and handles responses without sample_audio cleanly', async () => {
    const tmpDir = createTempDir();

    // Case A: raw PCM sample_audio wrapped as WAV
    const pcmPreviewPath = path.join(tmpDir, 'pcm_preview.wav');
    const pcmBytes = Buffer.alloc(24000 * 2 * 1.5, 0); // 1.5s @ 24kHz mono 16-bit
    const pcmClient = makeMockVoicesClient({
      create: vi.fn(async () => ({
        id: 'voice_pcm_preview',
        type: 'prompted',
        model: DEFAULT_GEMINI_TTS_MODEL,
        sample_audio: {
          mime_type: 'audio/l16;rate=24000',
          data: pcmBytes.toString('base64'),
        },
      })),
    });

    const pcmResult = await createDesignedVoice({
      input: 'Gravelly desert narrator.',
      previewOutPath: pcmPreviewPath,
      clientFactory: () => pcmClient,
    });

    expect(pcmResult.previewPath).toBe(pcmPreviewPath);
    expect(pcmResult.previewDurationSec).toBeCloseTo(1.5, 6);
    expect(parseWavMetadata(fs.readFileSync(pcmPreviewPath)).durationSec).toBeCloseTo(1.5, 6);

    // Case B: no sample_audio returned -> no file written, previewPath & previewDurationSec undefined
    const missingPreviewPath = path.join(tmpDir, 'should_not_exist.wav');
    const noAudioClient = makeMockVoicesClient({
      create: vi.fn(async () => ({
        id: 'voice_no_preview',
        display_name: 'Silent Meta Voice',
        type: 'prompted',
        model: DEFAULT_GEMINI_TTS_MODEL,
      })),
    });

    const noAudioResult = await createDesignedVoice({
      displayName: 'Silent Meta Voice',
      input: 'Calm radio anchor.',
      previewOutPath: missingPreviewPath,
      clientFactory: () => noAudioClient,
    });

    expect(noAudioResult.id).toBe('voice_no_preview');
    expect(noAudioResult.previewPath).toBeUndefined();
    expect(noAudioResult.previewDurationSec).toBeUndefined();
    expect(fs.existsSync(missingPreviewPath)).toBe(false);
  });

  it('createDesignedVoice rejects missing voice id, aborted signals, and corrupt WAV preview payloads', async () => {
    const tmpDir = createTempDir();

    // Missing id in response
    const noIdClient = makeMockVoicesClient({
      create: vi.fn(async () => ({ type: 'prompted' })),
    });
    await expect(
      createDesignedVoice({
        input: 'Test voice.',
        clientFactory: () => noIdClient,
      }),
    ).rejects.toThrow(/persistent voice id/i);

    // Pre-aborted signal never invokes client
    const controller = new AbortController();
    controller.abort();
    const neverCalled = vi.fn();
    await expect(
      createDesignedVoice({
        input: 'Test voice.',
        signal: controller.signal,
        clientFactory: () => makeMockVoicesClient({ create: neverCalled }),
      }),
    ).rejects.toThrow(/aborted/i);
    expect(neverCalled).not.toHaveBeenCalled();

    // Corrupt WAV payload rejected before writing broken file
    const corruptOutPath = path.join(tmpDir, 'corrupt.wav');
    const corruptClient = makeMockVoicesClient({
      create: vi.fn(async () => ({
        id: 'voice_corrupt_wav',
        type: 'prompted',
        sample_audio: {
          mime_type: 'audio/wav',
          data: Buffer.from('NOT_A_VALID_RIFF_WAV_FILE').toString('base64'),
        },
      })),
    });
    await expect(
      createDesignedVoice({
        input: 'Corrupt sample voice.',
        previewOutPath: corruptOutPath,
        clientFactory: () => corruptClient,
      }),
    ).rejects.toBeInstanceOf(WavParseError);
    expect(fs.existsSync(corruptOutPath)).toBe(false);
  });

  it('remixVoice remixes a prebuilt or stored base voice into a new independent voice_... with preview WAV', async () => {
    const tmpDir = createTempDir();
    const previewOutPath = path.join(tmpDir, 'jason_remix.wav');
    const wavBytes = buildSilentWav(1.8, 24000, 1, 16);

    const createSpy = vi.fn(async (params: CreateVoiceApiRequest): Promise<VoiceResourceLike> => ({
      id: 'voice_jason_remix_99',
      display_name: params.voice.display_name,
      type: 'prompted',
      model: params.voice.model,
      prompted: {
        base_voice: params.voice.prompted.base_voice,
        input: params.voice.prompted.input,
      },
      sample_audio: {
        mime_type: 'audio/wav',
        data: Buffer.from(wavBytes).toString('base64'),
      },
    }));

    const result = await remixVoice({
      baseVoice: 'voice_jason_base_01',
      displayName: 'Jason Calm Living-Room Remix',
      gender: 'male',
      languageCode: 'en-US',
      input: 'Slightly softer, amused, relaxed conversational tone while keeping the same voice identity.',
      previewOutPath,
      clientFactory: () => makeMockVoicesClient({ create: createSpy }),
    });

    expect(createSpy).toHaveBeenCalledWith({
      store: true,
      voice: {
        model: 'gemini-3.8-flash-tts',
        type: 'prompted',
        display_name: 'Jason Calm Living-Room Remix',
        gender: 'male',
        language_code: 'en-US',
        prompted: {
          base_voice: 'voice_jason_base_01',
          input:
            'Slightly softer, amused, relaxed conversational tone while keeping the same voice identity.',
        },
      },
    });

    expect(result.id).toBe('voice_jason_remix_99');
    expect(result.baseVoice).toBe('voice_jason_base_01');
    expect(result.displayName).toBe('Jason Calm Living-Room Remix');
    expect(result.type).toBe('prompted');
    expect(result.model).toBe('gemini-3.8-flash-tts');
    expect(result.previewPath).toBe(previewOutPath);
    expect(result.previewDurationSec).toBeCloseTo(1.8, 6);
    expect(parseWavMetadata(fs.readFileSync(previewOutPath)).durationSec).toBeCloseTo(1.8, 6);
  });

  it('redacts API key secrets on createDesignedVoice and remixVoice errors', async () => {
    const fakeSecret = 'AIzaSy-TEST-SECRET-VOICE-KEY-987654';
    const failingClient = makeMockVoicesClient({
      create: vi.fn(async () => {
        throw new Error(
          `HTTP 403 Forbidden for x-goog-api-key=${fakeSecret} (url key=${encodeURIComponent(fakeSecret)})`,
        );
      }),
    });

    try {
      await createDesignedVoice({
        apiKey: fakeSecret,
        input: 'Cinematic trailer announcer.',
        clientFactory: () => failingClient,
      });
      expect.unreachable('Expected createDesignedVoice to reject');
    } catch (err) {
      const msg = (err as Error).message;
      expect(msg).not.toContain(fakeSecret);
      expect(msg).toContain('[REDACTED]');
    }

    try {
      await remixVoice({
        apiKey: fakeSecret,
        baseVoice: 'Kore',
        input: 'Slightly deeper.',
        clientFactory: () => failingClient,
      });
      expect.unreachable('Expected remixVoice to reject');
    } catch (err) {
      const msg = (err as Error).message;
      expect(msg).not.toContain(fakeSecret);
      expect(msg).toContain('[REDACTED]');
    }
  });
});

describe('voiceDesign — listVoices, getVoice, deleteVoice & default client', () => {
  it('listVoices forwards normalized query filters and maps stored + prebuilt voices with pagination', async () => {
    const listSpy = vi.fn(async (_params?: ListVoicesApiParams) => ({
      voices: [
        {
          id: 'voice_lucia_01',
          display_name: 'Lucia Custom',
          type: 'prompted',
          model: 'gemini-3.8-flash-tts',
          gender: 'female',
          language_code: 'en-US',
          accent: 'American',
          prompted: { input: 'Warm Latina voice.' },
        },
        {
          id: 'Kore',
          display_name: 'Kore',
          type: 'prebuilt',
          gender: 'female',
          language_code: 'en-US',
          pitch: 'medium',
        },
      ],
      next_page_token: 'page_tok_2',
    }));

    const result = await listVoices({
      type: ['prompted', 'prebuilt'],
      languageCode: 'en-US',
      gender: 'female',
      accent: ['American'],
      pitch: 'medium',
      search: 'Lucia',
      pageSize: 25,
      pageToken: 'page_tok_1',
      clientFactory: () => makeMockVoicesClient({ list: listSpy }),
    });

    expect(listSpy).toHaveBeenCalledWith({
      type: ['prompted', 'prebuilt'],
      language_code: ['en-US'],
      gender: ['female'],
      accent: ['American'],
      pitch: ['medium'],
      search: 'Lucia',
      page_size: 25,
      page_token: 'page_tok_1',
    });

    expect(result.voices).toHaveLength(2);
    expect(result.voices[0]).toMatchObject({
      id: 'voice_lucia_01',
      displayName: 'Lucia Custom',
      type: 'prompted',
      model: 'gemini-3.8-flash-tts',
      languageCode: 'en-US',
      promptInput: 'Warm Latina voice.',
      hasSampleAudio: false,
    });
    expect(result.voices[1]).toMatchObject({
      id: 'Kore',
      displayName: 'Kore',
      type: 'prebuilt',
      pitch: 'medium',
    });
    expect(result.nextPageToken).toBe('page_tok_2');

    // Invalid pageSize rejected before hitting client
    await expect(
      listVoices({
        pageSize: 0,
        clientFactory: () => makeMockVoicesClient({ list: listSpy }),
      }),
    ).rejects.toThrow(RangeError);
  });

  it('getVoice normalizes voiceId, returns metadata, and optionally saves preview WAV', async () => {
    const tmpDir = createTempDir();
    const previewOutPath = path.join(tmpDir, 'fetched_preview.wav');
    const wavBytes = buildSilentWav(0.75, 24000, 1, 16);

    const getSpy = vi.fn(async (id: string): Promise<VoiceResourceLike> => ({
      id,
      display_name: 'Lucia Remixed',
      type: 'prompted',
      model: DEFAULT_GEMINI_TTS_MODEL,
      prompted: {
        base_voice: 'Aoede',
        input: 'Warmer and calmer.',
      },
      sample_audio: {
        mime_type: 'audio/wav',
        data: Buffer.from(wavBytes).toString('base64'),
      },
    }));

    const voice = await getVoice({
      voiceId: 'voices/voice_lucia_remix_07',
      previewOutPath,
      clientFactory: () => makeMockVoicesClient({ get: getSpy }),
    });

    expect(getSpy).toHaveBeenCalledWith('voice_lucia_remix_07');
    expect(voice.id).toBe('voice_lucia_remix_07');
    expect(voice.displayName).toBe('Lucia Remixed');
    expect(voice.baseVoice).toBe('Aoede');
    expect(voice.hasSampleAudio).toBe(true);
    expect(voice.previewPath).toBe(previewOutPath);
    expect(voice.previewDurationSec).toBeCloseTo(0.75, 6);
    expect(parseWavMetadata(fs.readFileSync(previewOutPath)).durationSec).toBeCloseTo(0.75, 6);
  });

  it('deleteVoice normalizes voiceId and redacts secrets across list/get/delete mock errors', async () => {
    const deleteSpy = vi.fn(async () => ({}));
    const deleted = await deleteVoice({
      voiceId: 'voices/voice_temp_test_42',
      clientFactory: () => makeMockVoicesClient({ delete: deleteSpy }),
    });

    expect(deleteSpy).toHaveBeenCalledWith('voice_temp_test_42');
    expect(deleted).toStrictEqual({
      voiceId: 'voice_temp_test_42',
      deleted: true,
      raw: {},
    });

    const fakeSecret = 'AIzaSy-CRUD-SECRET-KEY-555111';
    const failingClient = makeMockVoicesClient({
      list: vi.fn(async () => {
        throw new Error(`list failed with key ${fakeSecret}`);
      }),
      get: vi.fn(async () => {
        throw new Error(`get failed with key ${fakeSecret}`);
      }),
      delete: vi.fn(async () => {
        throw new Error(`delete failed with key ${fakeSecret}`);
      }),
    });

    for (const op of [
      () => listVoices({ apiKey: fakeSecret, clientFactory: () => failingClient }),
      () => getVoice({ apiKey: fakeSecret, voiceId: 'voice_1', clientFactory: () => failingClient }),
      () => deleteVoice({ apiKey: fakeSecret, voiceId: 'voice_1', clientFactory: () => failingClient }),
    ]) {
      try {
        await op();
        expect.unreachable('Expected operation to reject');
      } catch (err) {
        const msg = (err as Error).message;
        expect(msg).not.toContain(fakeSecret);
        expect(msg).toContain('[REDACTED]');
      }
    }
  });

  it('createDefaultGeminiVoicesClient exposes create/list/get/delete and source has zero deprecated models', () => {
    const client = createDefaultGeminiVoicesClient('AIzaSy-OFFLINE-CONSTRUCTOR-CHECK');
    expect(typeof client.voices.create).toBe('function');
    expect(typeof client.voices.list).toBe('function');
    expect(typeof client.voices.get).toBe('function');
    expect(typeof client.voices.delete).toBe('function');

    const sourcePath = path.resolve(process.cwd(), 'src', 'voiceover', 'voiceDesign.ts');
    const sourceContent = fs.readFileSync(sourcePath, 'utf8');
    expect(sourceContent).not.toMatch(/gemini-(?:2\.5|2\.0|1\.5)/i);
  });
});
