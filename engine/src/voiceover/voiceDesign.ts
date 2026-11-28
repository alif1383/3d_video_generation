import { randomBytes } from 'node:crypto';
import * as fs from 'node:fs';
import * as path from 'node:path';
import { GoogleGenAI } from '@google/genai';
import {
  redactSecrets,
  requireGeminiApiKey,
  resolveGeminiApiKey,
  validateTtsModel,
  type GeminiTtsModel,
  type ResolveGeminiApiKeyOptions,
} from './geminiTts.js';
import {
  isRiffWav,
  parseWavMetadata,
  wrapPcmAsWav,
  type ParsedWavMetadata,
} from './wavUtils.js';

/* -------------------------------------------------------------------------- */
/* Gemini 3.8 Voices API (`v1beta/voices`) Request / Response Types           */
/* -------------------------------------------------------------------------- */

export type VoiceDesignType = 'prompted' | 'prebuilt' | 'replicated' | (string & {});

export type VoicePitch = 'low' | 'medium' | 'high' | (string & {});

export interface VoiceAudioData {
  /** Base64-encoded audio payload (typically RIFF/WAVE or L16 PCM). */
  data?: string;
  /** IANA MIME type (e.g. `'audio/wav'`, `'audio/l16;rate=24000'`). */
  mime_type?: string;
  /** Optional explicit PCM sample rate in Hz. */
  sample_rate?: number;
  /** Optional explicit PCM channel count. */
  channels?: number;
}

export interface PromptedVoiceConfig {
  /** Natural-language prompt describing the voice or remix alterations. */
  input: string;
  /** Optional base voice name (e.g. `'Kore'`, `'Fenrir'`) or stored voice ID (`voice_...`). */
  base_voice?: string;
}

export interface PromptedVoiceInput {
  model: GeminiTtsModel;
  type: 'prompted';
  display_name?: string;
  description?: string;
  gender?: string;
  language_code?: string;
  region_code?: string;
  accent?: string;
  persona?: string;
  context?: string;
  pitch?: VoicePitch;
  prompted: PromptedVoiceConfig;
}

export interface CreateVoiceApiRequest {
  store: true;
  voice: PromptedVoiceInput;
}

export interface VoiceResourceLike {
  id?: string;
  key?: string;
  display_name?: string;
  type?: VoiceDesignType;
  model?: string;
  description?: string;
  gender?: string;
  language_code?: string;
  region_code?: string;
  accent?: string;
  persona?: string;
  context?: string;
  pitch?: VoicePitch;
  expire_time?: string;
  prompted?: {
    input?: string;
    base_voice?: string;
  };
  sample_audio?: VoiceAudioData;
  usage?: Record<string, unknown>;
}

export interface ListVoicesApiParams {
  accent?: string[];
  contexts?: string[];
  gender?: string[];
  language_code?: string[];
  page_size?: number;
  page_token?: string;
  persona?: string[];
  pitch?: string[];
  region_code?: string[];
  search?: string;
  type?: string[];
}

export interface ListVoicesApiResponse {
  voices?: VoiceResourceLike[];
  next_page_token?: string;
}

export interface DeleteVoiceApiResponse {
  [key: string]: unknown;
}

export interface GeminiVoicesClient {
  voices: {
    create(params: CreateVoiceApiRequest): Promise<VoiceResourceLike>;
    list(params?: ListVoicesApiParams): Promise<ListVoicesApiResponse>;
    get(id: string): Promise<VoiceResourceLike>;
    delete(id: string): Promise<DeleteVoiceApiResponse>;
  };
}

export type GeminiVoicesClientFactory = (apiKey: string) => GeminiVoicesClient;

/* -------------------------------------------------------------------------- */
/* Internal Helpers                                                           */
/* -------------------------------------------------------------------------- */

function trimOptional(value: string | undefined): string | undefined {
  if (typeof value !== 'string') {
    return undefined;
  }
  const trimmed = value.trim();
  return trimmed.length > 0 ? trimmed : undefined;
}

function normalizeStringArrayFilter(
  value: string | readonly string[] | undefined,
): string[] | undefined {
  if (value === undefined) {
    return undefined;
  }
  const raw = typeof value === 'string' ? [value] : value;
  const cleaned = raw
    .map((entry) => (typeof entry === 'string' ? entry.trim() : ''))
    .filter((entry) => entry.length > 0);
  return cleaned.length > 0 ? cleaned : undefined;
}

function redactErrorMessage(error: unknown, apiKey?: string): string {
  const rawMessage = error instanceof Error ? error.message : String(error);
  let safe = redactSecrets(rawMessage, apiKey);
  if (apiKey && apiKey.length > 0) {
    const encoded = encodeURIComponent(apiKey);
    if (encoded !== apiKey) {
      safe = redactSecrets(safe, encoded);
    }
  }
  return safe;
}

function parseMimeParamInt(mimeType: string | undefined, keys: readonly string[]): number | undefined {
  if (!mimeType) {
    return undefined;
  }
  for (const key of keys) {
    const match = new RegExp(`(?:^|;\\s*)${key}=(\\d+)`, 'i').exec(mimeType);
    if (!match) {
      continue;
    }
    const parsed = Number.parseInt(match[1], 10);
    if (Number.isInteger(parsed) && parsed > 0) {
      return parsed;
    }
  }
  return undefined;
}

function writeBufferAtomically(filePath: string, data: Uint8Array): void {
  const dir = path.dirname(filePath);
  fs.mkdirSync(dir, { recursive: true });
  const tempPath = path.join(
    dir,
    `.${path.basename(filePath)}.tmp-${process.pid}-${randomBytes(4).toString('hex')}`,
  );
  try {
    fs.writeFileSync(tempPath, data);
    fs.renameSync(tempPath, filePath);
  } catch (err) {
    try {
      if (fs.existsSync(tempPath)) {
        fs.unlinkSync(tempPath);
      }
    } catch {
      // Ignore temp file cleanup error.
    }
    throw err;
  }
}

function isCompressedNonWavMime(mimeType: string | undefined): boolean {
  const mime = (mimeType ?? '').toLowerCase();
  return (
    mime.startsWith('audio/mpeg') ||
    mime.startsWith('audio/mp3') ||
    mime.startsWith('audio/ogg') ||
    mime.startsWith('audio/flac') ||
    mime.startsWith('audio/aac') ||
    mime.startsWith('audio/opus') ||
    mime.startsWith('audio/webm')
  );
}

/**
 * Normalize and validate a stored custom voice ID, stripping an optional `voices/` prefix
 * so both `'voice_abc123'` and `'voices/voice_abc123'` work cleanly with `/v1beta/voices/{id}`.
 */
export function normalizeVoiceId(voiceId: string): string {
  const trimmed = typeof voiceId === 'string' ? voiceId.trim() : '';
  const stripped = trimmed.replace(/^voices\//i, '').trim();
  if (!stripped) {
    throw new Error('voiceId must be a non-empty voice identifier (e.g. "voice_abc123").');
  }
  return stripped;
}

/* -------------------------------------------------------------------------- */
/* Pure `POST /v1beta/voices` Request Builders                                */
/* -------------------------------------------------------------------------- */

export interface CreateDesignedVoiceRequestInput {
  /** Natural-language voice description prompt (required, non-empty). */
  input: string;
  /** Optional display name for the stored custom voice (e.g. `'Lucia Caminos'`). */
  displayName?: string;
  /** Gemini 3.8 TTS model ID (defaults to `'gemini-3.8-flash-tts'`). */
  model?: string;
  /** Optional perceived gender presentation (e.g. `'female'`, `'male'`, `'neutral'`). */
  gender?: string;
  /** Optional primary BCP-47 language tag (e.g. `'en-US'`, `'es-US'`). */
  languageCode?: string;
  /** Optional descriptive summary of vocal timbre, personality, and tone. */
  description?: string;
  /** Optional ISO 3166-1 alpha-2 or UN M.49 region code (e.g. `'US'`). */
  regionCode?: string;
  /** Optional regional accent descriptor (e.g. `'American'`, `'Miami Cuban-American'`). */
  accent?: string;
  /** Optional intended persona or character archetype (e.g. `'Warm, Confident'`). */
  persona?: string;
  /** Optional optimal usage context (e.g. `'Conversational'`, `'Cinematic Dialogue'`). */
  context?: string;
  /** Optional vocal pitch (`'low'`, `'medium'`, `'high'`). */
  pitch?: VoicePitch;
}

export interface RemixVoiceRequestInput extends CreateDesignedVoiceRequestInput {
  /**
   * Existing base voice to edit/remix: either a prebuilt/extended-library speaker name
   * (e.g. `'Kore'`, `'Fenrir'`) or a stored custom voice ID (`'voice_...'`).
   */
  baseVoice: string;
}

function buildOptionalVoiceMetadata(
  params: CreateDesignedVoiceRequestInput,
): Omit<PromptedVoiceInput, 'model' | 'type' | 'prompted'> {
  const displayName = trimOptional(params.displayName);
  const description = trimOptional(params.description);
  const gender = trimOptional(params.gender);
  const languageCode = trimOptional(params.languageCode);
  const regionCode = trimOptional(params.regionCode);
  const accent = trimOptional(params.accent);
  const persona = trimOptional(params.persona);
  const context = trimOptional(params.context);
  const pitch = trimOptional(params.pitch);

  return {
    ...(displayName ? { display_name: displayName } : {}),
    ...(description ? { description } : {}),
    ...(gender ? { gender } : {}),
    ...(languageCode ? { language_code: languageCode } : {}),
    ...(regionCode ? { region_code: regionCode } : {}),
    ...(accent ? { accent } : {}),
    ...(persona ? { persona } : {}),
    ...(context ? { context } : {}),
    ...(pitch ? { pitch } : {}),
  };
}

/**
 * Pure builder producing the exact Gemini 3.8 Voice Design `POST /v1beta/voices` payload.
 * Enforces `store: true`, `type: 'prompted'`, non-empty `input`, and valid Gemini 3.8 TTS model.
 */
export function buildCreateDesignedVoiceRequest(
  input: CreateDesignedVoiceRequestInput,
): CreateVoiceApiRequest {
  const model = validateTtsModel(input.model);
  const promptText = trimOptional(input.input);
  if (!promptText) {
    throw new Error('Designed voice prompt (input) must be a non-empty string.');
  }

  return {
    store: true,
    voice: {
      model,
      type: 'prompted',
      ...buildOptionalVoiceMetadata(input),
      prompted: {
        input: promptText,
      },
    },
  };
}

/**
 * Pure builder producing the exact Gemini 3.8 Voice Remixing `POST /v1beta/voices` payload.
 * Remixes a prebuilt, extended-library, or stored `voice_...` base voice via `prompted.base_voice`.
 */
export function buildRemixVoiceRequest(input: RemixVoiceRequestInput): CreateVoiceApiRequest {
  const model = validateTtsModel(input.model);
  const rawBaseVoice = trimOptional(input.baseVoice);
  const baseVoice = rawBaseVoice ? rawBaseVoice.replace(/^voices\//i, '').trim() : '';
  if (!baseVoice) {
    throw new Error('Remix voice baseVoice must be a non-empty voice name or stored voice ID.');
  }

  const promptText = trimOptional(input.input);
  if (!promptText) {
    throw new Error('Remix voice prompt (input) must be a non-empty string.');
  }

  return {
    store: true,
    voice: {
      model,
      type: 'prompted',
      ...buildOptionalVoiceMetadata(input),
      prompted: {
        base_voice: baseVoice,
        input: promptText,
      },
    },
  };
}

/* -------------------------------------------------------------------------- */
/* Sample Audio Extraction & WAV Normalization                                */
/* -------------------------------------------------------------------------- */

/**
 * Decode `voiceResponse.sample_audio.data` (base64) into a RIFF/WAVE `Buffer`.
 *
 * - Returns `null` when `sample_audio` or `sample_audio.data` is absent.
 * - Throws if `sample_audio.data` is explicitly present as an empty/invalid zero-byte base64 string.
 * - Passes intact RIFF/WAVE payloads through untouched.
 * - Wraps raw 16-bit PCM (`audio/l16`, `audio/pcm`, or omitted MIME) with a 44-byte RIFF/WAVE header.
 */
export function extractSampleAudioBuffer(
  voiceResponse: VoiceResourceLike | null | undefined,
): Buffer | null {
  const sampleAudio = voiceResponse?.sample_audio;
  if (!sampleAudio || sampleAudio.data === undefined || sampleAudio.data === null) {
    return null;
  }

  if (typeof sampleAudio.data !== 'string') {
    throw new Error('Voice response sample_audio.data must be a base64-encoded string.');
  }

  const trimmed = sampleAudio.data.trim();
  if (trimmed.length === 0) {
    throw new Error('Voice response contained an empty base64 sample_audio payload.');
  }

  const decoded = Buffer.from(trimmed, 'base64');
  if (decoded.byteLength === 0) {
    throw new Error('Voice response contained an empty base64 sample_audio payload.');
  }

  if (isRiffWav(decoded)) {
    return decoded;
  }

  const mime = (sampleAudio.mime_type ?? '').toLowerCase();
  if (mime === '' || mime.startsWith('audio/l16') || mime.startsWith('audio/pcm')) {
    const sampleRate =
      sampleAudio.sample_rate ??
      parseMimeParamInt(sampleAudio.mime_type, ['rate', 'sample_rate']) ??
      24000;
    const channels =
      sampleAudio.channels ?? parseMimeParamInt(sampleAudio.mime_type, ['channels']) ?? 1;
    return Buffer.from(wrapPcmAsWav(decoded, sampleRate, channels, 16));
  }

  return decoded;
}

/* -------------------------------------------------------------------------- */
/* Default `@google/genai` `v1beta` Voices Client Factory                     */
/* -------------------------------------------------------------------------- */

/**
 * Create a DI-compatible live `@google/genai` client pinned to `v1beta` supporting
 * `voices.create`, `voices.list`, `voices.get`, and `voices.delete`, with secret redaction
 * on all thrown errors.
 */
export function createDefaultGeminiVoicesClient(apiKey: string): GeminiVoicesClient {
  const client = new GoogleGenAI({
    apiKey,
    httpOptions: { apiVersion: 'v1beta' },
  });

  return {
    voices: {
      create: async (params) => {
        try {
          const result = await client.voices.create(params);
          return result as VoiceResourceLike;
        } catch (err) {
          throw new Error(`Gemini voices.create failed: ${redactErrorMessage(err, apiKey)}`);
        }
      },
      list: async (params) => {
        try {
          const result = await client.voices.list(params);
          return result as ListVoicesApiResponse;
        } catch (err) {
          throw new Error(`Gemini voices.list failed: ${redactErrorMessage(err, apiKey)}`);
        }
      },
      get: async (id) => {
        const normalizedId = normalizeVoiceId(id);
        try {
          const result = await client.voices.get(normalizedId);
          return result as VoiceResourceLike;
        } catch (err) {
          throw new Error(
            `Gemini voices.get("${normalizedId}") failed: ${redactErrorMessage(err, apiKey)}`,
          );
        }
      },
      delete: async (id) => {
        const normalizedId = normalizeVoiceId(id);
        try {
          const result = await client.voices.delete(normalizedId);
          return (result ?? {}) as DeleteVoiceApiResponse;
        } catch (err) {
          throw new Error(
            `Gemini voices.delete("${normalizedId}") failed: ${redactErrorMessage(err, apiKey)}`,
          );
        }
      },
    },
  };
}

/* -------------------------------------------------------------------------- */
/* Public High-Level Voice Design, Remix & Management Operations              */
/* -------------------------------------------------------------------------- */

export interface CommonVoicesExecutionOptions extends ResolveGeminiApiKeyOptions {
  /** Injectable voices client factory for deterministic offline unit tests. */
  clientFactory?: GeminiVoicesClientFactory;
  /** Optional abort signal. */
  signal?: AbortSignal;
}

export interface CreateDesignedVoiceOptions
  extends CreateDesignedVoiceRequestInput,
    CommonVoicesExecutionOptions {
  /** Optional file path to save the decoded `sample_audio` preview WAV. */
  previewOutPath?: string;
}

export interface RemixVoiceOptions
  extends RemixVoiceRequestInput,
    CommonVoicesExecutionOptions {
  /** Optional file path to save the decoded `sample_audio` preview WAV. */
  previewOutPath?: string;
}

export interface DesignedVoiceResult {
  /** Persistent server-assigned custom voice ID (`voice_...`). */
  id: string;
  /** User-facing display name (from response or request fallback). */
  displayName?: string;
  /** Voice type (typically `'prompted'`). */
  type: VoiceDesignType;
  /** Gemini 3.8 TTS model ID used to design/remix the voice. */
  model: string;
  /** Base voice name/ID when created via Voice Remixing. */
  baseVoice?: string;
  /** Natural-language design/remix prompt associated with the voice. */
  promptInput?: string;
  /** Server expiration timestamp for the stored voice, if returned. */
  expireTime?: string;
  /** Path where the preview WAV was written (when `previewOutPath` was given and audio existed). */
  previewPath?: string;
  /** Exact measured duration of the preview WAV in seconds via `parseWavMetadata`. */
  previewDurationSec?: number;
  /** Parsed RIFF/WAVE metadata for the preview audio when present. */
  previewWav?: ParsedWavMetadata;
  /** Decoded preview audio bytes when `sample_audio` was returned by the API. */
  sampleAudioBuffer?: Buffer;
  /** Exact request payload sent to `POST /v1beta/voices`. */
  request: CreateVoiceApiRequest;
  /** Raw `VoiceOutput` resource returned by the Gemini Voices API. */
  raw: VoiceResourceLike;
}

export interface VoiceSummary {
  id: string;
  displayName?: string;
  type: VoiceDesignType;
  model?: string;
  description?: string;
  gender?: string;
  languageCode?: string;
  regionCode?: string;
  accent?: string;
  persona?: string;
  context?: string;
  pitch?: VoicePitch;
  expireTime?: string;
  baseVoice?: string;
  promptInput?: string;
  hasSampleAudio: boolean;
  raw: VoiceResourceLike;
}

export interface ListVoicesOptions extends CommonVoicesExecutionOptions {
  /** Filter by voice type(s): `'prebuilt'`, `'prompted'`, `'replicated'`. */
  type?: string | readonly string[];
  /** Filter by BCP-47 language code(s) (e.g. `'en-US'`). */
  languageCode?: string | readonly string[];
  /** Filter by ISO 3166-1 alpha-2 / UN M.49 region code(s) (e.g. `'US'`). */
  regionCode?: string | readonly string[];
  /** Filter by accent descriptor(s) (e.g. `'American'`, `'British'`). */
  accent?: string | readonly string[];
  /** Filter by gender presentation(s) (e.g. `'female'`, `'male'`, `'neutral'`). */
  gender?: string | readonly string[];
  /** Filter by vocal persona(s) (e.g. `'Warm, Friendly'`). */
  persona?: string | readonly string[];
  /** Filter by usage context(s) (e.g. `'Conversational'`, `'News'`). */
  contexts?: string | readonly string[];
  /** Filter by vocal pitch(es) (`'low'`, `'medium'`, `'high'`). */
  pitch?: string | readonly string[];
  /** Free-text substring search matched against `display_name` and `description`. */
  search?: string;
  /** Maximum voices per page (positive integer, up to 1000). */
  pageSize?: number;
  /** Pagination token returned by a previous `listVoices` call. */
  pageToken?: string;
}

export interface ListVoicesResult {
  voices: VoiceSummary[];
  nextPageToken?: string;
  raw: ListVoicesApiResponse;
}

export interface GetVoiceOptions extends CommonVoicesExecutionOptions {
  /** Stored custom voice ID (`voice_...`) or resource name (`voices/voice_...`). */
  voiceId: string;
  /** Optional output path to save `sample_audio` preview WAV if present in the response. */
  previewOutPath?: string;
}

export interface GetVoiceResult extends VoiceSummary {
  previewPath?: string;
  previewDurationSec?: number;
  previewWav?: ParsedWavMetadata;
  sampleAudioBuffer?: Buffer;
}

export interface DeleteVoiceOptions extends CommonVoicesExecutionOptions {
  /** Stored custom voice ID (`voice_...`) or resource name (`voices/voice_...`) to delete. */
  voiceId: string;
}

export interface DeleteVoiceResult {
  voiceId: string;
  deleted: true;
  raw: DeleteVoiceApiResponse;
}

function resolveVoicesClient(options: CommonVoicesExecutionOptions): {
  client: GeminiVoicesClient;
  apiKeyForRedaction: string;
} {
  const resolvedKey = resolveGeminiApiKey(options);
  let apiKeyForClient: string;
  if (options.clientFactory) {
    apiKeyForClient = resolvedKey?.apiKey ?? '';
  } else {
    apiKeyForClient = (resolvedKey ?? requireGeminiApiKey(options)).apiKey;
  }
  const factory = options.clientFactory ?? createDefaultGeminiVoicesClient;
  return {
    client: factory(apiKeyForClient),
    apiKeyForRedaction: apiKeyForClient,
  };
}

function normalizeVoiceResource(raw: VoiceResourceLike): VoiceSummary {
  const id = trimOptional(raw.id) ?? trimOptional(raw.display_name) ?? '';
  const hasSampleAudio =
    typeof raw.sample_audio?.data === 'string' && raw.sample_audio.data.trim().length > 0;
  return {
    id,
    ...(raw.display_name !== undefined ? { displayName: raw.display_name } : {}),
    type: raw.type ?? 'prebuilt',
    ...(raw.model !== undefined ? { model: raw.model } : {}),
    ...(raw.description !== undefined ? { description: raw.description } : {}),
    ...(raw.gender !== undefined ? { gender: raw.gender } : {}),
    ...(raw.language_code !== undefined ? { languageCode: raw.language_code } : {}),
    ...(raw.region_code !== undefined ? { regionCode: raw.region_code } : {}),
    ...(raw.accent !== undefined ? { accent: raw.accent } : {}),
    ...(raw.persona !== undefined ? { persona: raw.persona } : {}),
    ...(raw.context !== undefined ? { context: raw.context } : {}),
    ...(raw.pitch !== undefined ? { pitch: raw.pitch } : {}),
    ...(raw.expire_time !== undefined ? { expireTime: raw.expire_time } : {}),
    ...(raw.prompted?.base_voice !== undefined ? { baseVoice: raw.prompted.base_voice } : {}),
    ...(raw.prompted?.input !== undefined ? { promptInput: raw.prompted.input } : {}),
    hasSampleAudio,
    raw,
  };
}

function processOptionalSampleAudio(
  raw: VoiceResourceLike,
  previewOutPath?: string,
): {
  sampleAudioBuffer?: Buffer;
  previewWav?: ParsedWavMetadata;
  previewDurationSec?: number;
  previewPath?: string;
} {
  const sampleAudioBuffer = extractSampleAudioBuffer(raw);
  if (!sampleAudioBuffer) {
    return {};
  }

  let previewWav: ParsedWavMetadata | undefined;
  let previewDurationSec: number | undefined;
  if (!isCompressedNonWavMime(raw.sample_audio?.mime_type)) {
    previewWav = parseWavMetadata(sampleAudioBuffer);
    previewDurationSec = previewWav.durationSec;
  }

  let previewPath: string | undefined;
  if (previewOutPath) {
    writeBufferAtomically(previewOutPath, sampleAudioBuffer);
    previewPath = previewOutPath;
  }

  return {
    sampleAudioBuffer,
    ...(previewWav ? { previewWav } : {}),
    ...(previewDurationSec !== undefined ? { previewDurationSec } : {}),
    ...(previewPath ? { previewPath } : {}),
  };
}

async function executeCreateVoice(
  request: CreateVoiceApiRequest,
  options: CommonVoicesExecutionOptions & { previewOutPath?: string },
  operationLabel: 'design' | 'remix',
): Promise<DesignedVoiceResult> {
  if (options.signal?.aborted) {
    throw new Error(`Gemini voice ${operationLabel} request aborted before API call.`);
  }

  const { client, apiKeyForRedaction } = resolveVoicesClient(options);

  let raw: VoiceResourceLike;
  try {
    raw = await client.voices.create(request);
  } catch (err) {
    throw new Error(
      `Gemini voice ${operationLabel} request failed: ${redactErrorMessage(err, apiKeyForRedaction)}`,
    );
  }

  const id = trimOptional(raw?.id);
  if (!id) {
    throw new Error(
      `Gemini voice ${operationLabel} response did not return a persistent voice id.`,
    );
  }

  const preview = processOptionalSampleAudio(raw, options.previewOutPath);
  const displayName = trimOptional(raw.display_name) ?? request.voice.display_name;
  const baseVoice = trimOptional(raw.prompted?.base_voice) ?? request.voice.prompted.base_voice;
  const promptInput = trimOptional(raw.prompted?.input) ?? request.voice.prompted.input;

  return {
    id,
    ...(displayName !== undefined ? { displayName } : {}),
    type: raw.type ?? request.voice.type,
    model: trimOptional(raw.model) ?? request.voice.model,
    ...(baseVoice !== undefined ? { baseVoice } : {}),
    ...(promptInput !== undefined ? { promptInput } : {}),
    ...(raw.expire_time ? { expireTime: raw.expire_time } : {}),
    ...preview,
    request,
    raw,
  };
}

/**
 * Create a persistent custom voice from a natural-language description via Gemini 3.8 Voice Design
 * (`POST /v1beta/voices` with `store: true`, `type: 'prompted'`).
 *
 * Optionally saves the returned `sample_audio` preview WAV to `previewOutPath` and measures exact
 * duration via `parseWavMetadata`.
 */
export async function createDesignedVoice(
  options: CreateDesignedVoiceOptions,
): Promise<DesignedVoiceResult> {
  const request = buildCreateDesignedVoiceRequest(options);
  return executeCreateVoice(request, options, 'design');
}

/**
 * Remix an existing prebuilt, extended-library, or stored `voice_...` base voice into a new
 * independent persistent `voice_...` via Gemini 3.8 Voice Remixing (`POST /v1beta/voices`).
 *
 * Optionally saves the returned `sample_audio` preview WAV to `previewOutPath` and measures exact
 * duration via `parseWavMetadata`.
 */
export async function remixVoice(options: RemixVoiceOptions): Promise<DesignedVoiceResult> {
  const request = buildRemixVoiceRequest(options);
  return executeCreateVoice(request, options, 'remix');
}

/**
 * List custom stored voices owned by the caller and prebuilt / Extended Voice Library voices
 * via `GET /v1beta/voices`.
 */
export async function listVoices(options: ListVoicesOptions = {}): Promise<ListVoicesResult> {
  if (options.pageSize !== undefined) {
    if (!Number.isInteger(options.pageSize) || options.pageSize <= 0) {
      throw new RangeError(
        `listVoices pageSize must be a positive integer, received ${String(options.pageSize)}.`,
      );
    }
  }

  if (options.signal?.aborted) {
    throw new Error('Gemini listVoices request aborted before API call.');
  }

  const apiParams: ListVoicesApiParams = {};
  const type = normalizeStringArrayFilter(options.type);
  const languageCode = normalizeStringArrayFilter(options.languageCode);
  const regionCode = normalizeStringArrayFilter(options.regionCode);
  const accent = normalizeStringArrayFilter(options.accent);
  const gender = normalizeStringArrayFilter(options.gender);
  const persona = normalizeStringArrayFilter(options.persona);
  const contexts = normalizeStringArrayFilter(options.contexts);
  const pitch = normalizeStringArrayFilter(options.pitch);
  const search = trimOptional(options.search);
  const pageToken = trimOptional(options.pageToken);

  if (type) apiParams.type = type;
  if (languageCode) apiParams.language_code = languageCode;
  if (regionCode) apiParams.region_code = regionCode;
  if (accent) apiParams.accent = accent;
  if (gender) apiParams.gender = gender;
  if (persona) apiParams.persona = persona;
  if (contexts) apiParams.contexts = contexts;
  if (pitch) apiParams.pitch = pitch;
  if (search) apiParams.search = search;
  if (options.pageSize !== undefined) apiParams.page_size = options.pageSize;
  if (pageToken) apiParams.page_token = pageToken;

  const hasParams = Object.keys(apiParams).length > 0;
  const { client, apiKeyForRedaction } = resolveVoicesClient(options);

  let raw: ListVoicesApiResponse;
  try {
    raw = await client.voices.list(hasParams ? apiParams : undefined);
  } catch (err) {
    throw new Error(
      `Gemini listVoices request failed: ${redactErrorMessage(err, apiKeyForRedaction)}`,
    );
  }

  const voices = Array.isArray(raw?.voices) ? raw.voices.map(normalizeVoiceResource) : [];
  const nextPageToken = trimOptional(raw?.next_page_token);

  return {
    voices,
    ...(nextPageToken ? { nextPageToken } : {}),
    raw: raw ?? {},
  };
}

/**
 * Retrieve metadata (and optional preview audio) for a custom stored voice (`voice_...`)
 * via `GET /v1beta/voices/{id}`.
 */
export async function getVoice(options: GetVoiceOptions): Promise<GetVoiceResult> {
  const voiceId = normalizeVoiceId(options.voiceId);
  if (options.signal?.aborted) {
    throw new Error('Gemini getVoice request aborted before API call.');
  }

  const { client, apiKeyForRedaction } = resolveVoicesClient(options);

  let raw: VoiceResourceLike;
  try {
    raw = await client.voices.get(voiceId);
  } catch (err) {
    throw new Error(
      `Gemini getVoice("${voiceId}") request failed: ${redactErrorMessage(err, apiKeyForRedaction)}`,
    );
  }

  const summary = normalizeVoiceResource(raw ?? {});
  const preview = processOptionalSampleAudio(raw ?? {}, options.previewOutPath);

  return {
    ...summary,
    id: summary.id || voiceId,
    ...preview,
  };
}

/**
 * Delete an unused custom stored voice (`voice_...`) via `DELETE /v1beta/voices/{id}`.
 */
export async function deleteVoice(options: DeleteVoiceOptions): Promise<DeleteVoiceResult> {
  const voiceId = normalizeVoiceId(options.voiceId);
  if (options.signal?.aborted) {
    throw new Error('Gemini deleteVoice request aborted before API call.');
  }

  const { client, apiKeyForRedaction } = resolveVoicesClient(options);

  let raw: DeleteVoiceApiResponse;
  try {
    raw = await client.voices.delete(voiceId);
  } catch (err) {
    throw new Error(
      `Gemini deleteVoice("${voiceId}") request failed: ${redactErrorMessage(err, apiKeyForRedaction)}`,
    );
  }

  return {
    voiceId,
    deleted: true,
    raw: raw ?? {},
  };
}
