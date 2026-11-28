import { createHash, randomBytes } from 'node:crypto';
import * as fs from 'node:fs';
import * as os from 'node:os';
import * as path from 'node:path';
import { GoogleGenAI } from '@google/genai';
import * as dotenv from 'dotenv';
import { computeProjectDurationSec, computeShotTimeline } from '../core/schema.js';
import type {
  ExternalAudioTrack,
  ProjectManifest,
  SubtitleCue,
  VoiceoverLineSpec,
  VoiceoverSpeakerSpec,
} from '../core/types.js';
import { getVoicePreset } from './voicePresets.js';
import {
  isRiffWav,
  parseWavMetadata,
  wrapPcmAsWav,
  type ParsedWavMetadata,
} from './wavUtils.js';

/* -------------------------------------------------------------------------- */
/* Gemini 3.8 TTS Model Constants & Validation                                */
/* -------------------------------------------------------------------------- */

export const DEFAULT_GEMINI_TTS_MODEL = 'gemini-3.8-flash-tts' as const;
export const LITE_GEMINI_TTS_MODEL = 'gemini-3.8-flash-lite-tts' as const;
export const SUPPORTED_GEMINI_TTS_MODELS = [
  DEFAULT_GEMINI_TTS_MODEL,
  LITE_GEMINI_TTS_MODEL,
] as const;

export type GeminiTtsModel = (typeof SUPPORTED_GEMINI_TTS_MODELS)[number];

/**
 * Validate and normalize a Gemini TTS model identifier.
 * Strictly enforces current Gemini 3.8 TTS models only (`gemini-3.8-flash-tts`,
 * `gemini-3.8-flash-lite-tts`) and rejects deprecated or unknown model IDs.
 */
export function validateTtsModel(model?: string): GeminiTtsModel {
  if (model === undefined || model.trim().length === 0) {
    return DEFAULT_GEMINI_TTS_MODEL;
  }
  const trimmed = model.trim();
  if ((SUPPORTED_GEMINI_TTS_MODELS as readonly string[]).includes(trimmed)) {
    return trimmed as GeminiTtsModel;
  }
  throw new Error(
    `Unsupported or deprecated Gemini TTS model "${trimmed}". Only Gemini 3.8 TTS models are allowed: ${SUPPORTED_GEMINI_TTS_MODELS.join(', ')}.`,
  );
}

/* -------------------------------------------------------------------------- */
/* v1beta Interactions API Request / Response Types                           */
/* -------------------------------------------------------------------------- */

export interface TtsSpeechMetadataAnnotation {
  type: 'speech_metadata';
  speaker?: string;
  style?: string;
}

export interface TtsTextContentBlock {
  type: 'text';
  text: string;
  annotations?: TtsSpeechMetadataAnnotation[];
}

export interface TtsUserInputStep {
  type: 'user_input';
  content: TtsTextContentBlock[];
}

export interface SingleSpeakerSpeechConfigEntry {
  voice: string;
  language?: string;
}

export interface SingleSpeakerInteractionRequest {
  model: GeminiTtsModel;
  input: [TtsUserInputStep];
  response_format: { type: 'audio' };
  generation_config: {
    speech_config: [SingleSpeakerSpeechConfigEntry];
  };
}

export interface MultiSpeakerSpeechConfigEntry {
  speaker: string;
  voice: string;
  language?: string;
}

export interface MultiSpeakerInteractionRequest {
  model: GeminiTtsModel;
  input: [TtsUserInputStep];
  response_format: { type: 'audio' };
  generation_config: {
    speech_config: {
      speakers: MultiSpeakerSpeechConfigEntry[];
    };
  };
}

export type TtsInteractionRequest =
  | SingleSpeakerInteractionRequest
  | MultiSpeakerInteractionRequest;

export interface InteractionAudioBlock {
  type?: string;
  data?: string;
  mime_type?: string;
  sample_rate?: number;
  channels?: number;
}

export interface InteractionStepLike {
  type?: string;
  content?: Array<InteractionAudioBlock | { type?: string; [key: string]: unknown }>;
}

export interface InteractionResponseLike {
  id?: string;
  status?: string;
  output_audio?: InteractionAudioBlock;
  steps?: InteractionStepLike[];
}

export interface GeminiTtsClient {
  interactions: {
    create(params: TtsInteractionRequest): Promise<InteractionResponseLike>;
  };
}

export type GeminiTtsClientFactory = (apiKey: string) => GeminiTtsClient;

/* -------------------------------------------------------------------------- */
/* Safe API Key Resolution                                                    */
/* -------------------------------------------------------------------------- */

export type ApiKeySource =
  | 'cli'
  | 'env:GEMINI_API_KEY'
  | 'env:GOOGLE_API_KEY'
  | 'dotenv:.env'
  | 'config-file';

export interface ResolveGeminiApiKeyOptions {
  /** Explicit API key passed via CLI flag (`--api-key`). Highest priority. */
  apiKey?: string;
  /** Environment dictionary (defaults to `process.env`). Injectable for unit tests. */
  env?: Record<string, string | undefined>;
  /** Directory containing `.env` (defaults to `process.cwd()`). */
  cwd?: string;
  /** Explicit `.env` file path override. */
  envFilePath?: string;
  /** Home directory override for `~/.gemini/config/frame-gen-studio/config.json`. */
  homeDir?: string;
  /** Explicit config JSON file path override. */
  configPath?: string;
}

export interface ResolvedApiKey {
  apiKey: string;
  source: ApiKeySource;
}

/**
 * Redact any occurrences of a secret API key from an error or log message.
 */
export function redactSecrets(message: string, secret?: string): string {
  if (!secret || secret.length === 0) {
    return message;
  }
  return message.split(secret).join('[REDACTED]');
}

function readNonEmpty(value: unknown): string | undefined {
  if (typeof value !== 'string') {
    return undefined;
  }
  const trimmed = value.trim();
  return trimmed.length > 0 ? trimmed : undefined;
}

/**
 * Resolve the Gemini API key safely without ever logging or mutating global state.
 *
 * Strict priority order:
 * 1. Explicit `--api-key` (`options.apiKey`)
 * 2. `GEMINI_API_KEY` environment variable
 * 3. `GOOGLE_API_KEY` environment variable
 * 4. `.env` file parsed via `dotenv` (`GEMINI_API_KEY`, then `GOOGLE_API_KEY`)
 * 5. `~/.gemini/config/frame-gen-studio/config.json` (`geminiApiKey` / `GEMINI_API_KEY` / `apiKey`)
 */
export function resolveGeminiApiKey(options: ResolveGeminiApiKeyOptions = {}): ResolvedApiKey | null {
  const cliKey = readNonEmpty(options.apiKey);
  if (cliKey) {
    return { apiKey: cliKey, source: 'cli' };
  }

  const env = options.env ?? process.env;
  const envGeminiKey = readNonEmpty(env.GEMINI_API_KEY);
  if (envGeminiKey) {
    return { apiKey: envGeminiKey, source: 'env:GEMINI_API_KEY' };
  }

  const envGoogleKey = readNonEmpty(env.GOOGLE_API_KEY);
  if (envGoogleKey) {
    return { apiKey: envGoogleKey, source: 'env:GOOGLE_API_KEY' };
  }

  const envPath = options.envFilePath ?? path.join(options.cwd ?? process.cwd(), '.env');
  if (fs.existsSync(envPath)) {
    try {
      const rawEnv = fs.readFileSync(envPath, 'utf8');
      const parsed = dotenv.parse(rawEnv);
      const dotenvKey = readNonEmpty(parsed.GEMINI_API_KEY) ?? readNonEmpty(parsed.GOOGLE_API_KEY);
      if (dotenvKey) {
        return { apiKey: dotenvKey, source: 'dotenv:.env' };
      }
    } catch {
      // Ignore unreadable .env and continue to config file fallback.
    }
  }

  const configPath =
    options.configPath ??
    path.join(
      options.homeDir ?? os.homedir(),
      '.gemini',
      'config',
      'frame-gen-studio',
      'config.json',
    );
  if (fs.existsSync(configPath)) {
    try {
      const rawJson = fs.readFileSync(configPath, 'utf8');
      const parsed = JSON.parse(rawJson) as Record<string, unknown>;
      const configKey =
        readNonEmpty(parsed.geminiApiKey) ??
        readNonEmpty(parsed.GEMINI_API_KEY) ??
        readNonEmpty(parsed.apiKey);
      if (configKey) {
        return { apiKey: configKey, source: 'config-file' };
      }
    } catch {
      // Ignore malformed config file and fall through to null.
    }
  }

  return null;
}

/**
 * Resolve the Gemini API key or throw a clear, key-safe configuration error.
 */
export function requireGeminiApiKey(options: ResolveGeminiApiKeyOptions = {}): ResolvedApiKey {
  const resolved = resolveGeminiApiKey(options);
  if (!resolved) {
    throw new Error(
      'Gemini API key not found. Provide --api-key, set GEMINI_API_KEY (or GOOGLE_API_KEY), add GEMINI_API_KEY to .env, or configure ~/.gemini/config/frame-gen-studio/config.json.',
    );
  }
  return resolved;
}

/* -------------------------------------------------------------------------- */
/* Pure v1beta Interactions Request Builders                                  */
/* -------------------------------------------------------------------------- */

export interface SingleSpeakerTtsRequestInput {
  text: string;
  voice: string;
  style?: string;
  model?: string;
  language?: string;
}

/**
 * Pure builder producing the exact Gemini 3.8 TTS single-speaker `v1beta` Interactions payload.
 */
export function buildSingleSpeakerRequest(
  params: SingleSpeakerTtsRequestInput,
): SingleSpeakerInteractionRequest {
  const model = validateTtsModel(params.model);
  const text = params.text.trim();
  if (!text) {
    throw new Error('Single-speaker TTS text must be a non-empty string.');
  }
  const voice = params.voice.trim();
  if (!voice) {
    throw new Error('Single-speaker TTS voice must be a non-empty string.');
  }

  const style = params.style?.trim();
  const contentBlock: TtsTextContentBlock = style
    ? {
        type: 'text',
        text,
        annotations: [{ type: 'speech_metadata', style }],
      }
    : {
        type: 'text',
        text,
      };

  const language = params.language?.trim();
  const speechEntry: SingleSpeakerSpeechConfigEntry = language ? { voice, language } : { voice };

  return {
    model,
    input: [
      {
        type: 'user_input',
        content: [contentBlock],
      },
    ],
    response_format: { type: 'audio' },
    generation_config: {
      speech_config: [speechEntry],
    },
  };
}

export interface MultiSpeakerTurn {
  speaker: string;
  text: string;
  style?: string;
}

export interface MultiSpeakerVoiceMapping {
  speaker: string;
  voice: string;
  language?: string;
}

export interface MultiSpeakerTtsRequestInput {
  turns: readonly MultiSpeakerTurn[];
  speakers: readonly MultiSpeakerVoiceMapping[];
  model?: string;
}

/**
 * Pure builder producing the exact Gemini 3.8 TTS multi-speaker `v1beta` Interactions payload.
 */
export function buildMultiSpeakerRequest(
  params: MultiSpeakerTtsRequestInput,
): MultiSpeakerInteractionRequest {
  const model = validateTtsModel(params.model);

  if (!Array.isArray(params.turns) || params.turns.length === 0) {
    throw new Error('Multi-speaker TTS request requires at least one dialogue turn.');
  }
  if (!Array.isArray(params.speakers) || params.speakers.length === 0) {
    throw new Error('Multi-speaker TTS request requires at least one speaker voice mapping.');
  }

  const speakerEntries: MultiSpeakerSpeechConfigEntry[] = [];
  const registeredSpeakers = new Set<string>();

  for (let i = 0; i < params.speakers.length; i++) {
    const raw = params.speakers[i];
    const speaker = raw.speaker.trim();
    const voice = raw.voice.trim();
    if (!speaker || !voice) {
      throw new Error(`Multi-speaker mapping at index ${i} must have non-empty speaker and voice.`);
    }
    if (registeredSpeakers.has(speaker)) {
      throw new Error(`Duplicate multi-speaker mapping for speaker "${speaker}".`);
    }
    registeredSpeakers.add(speaker);
    const language = raw.language?.trim();
    speakerEntries.push(language ? { speaker, voice, language } : { speaker, voice });
  }

  const contentBlocks: TtsTextContentBlock[] = params.turns.map((turn, idx) => {
    const speaker = turn.speaker.trim();
    const text = turn.text.trim();
    if (!speaker || !text) {
      throw new Error(`Dialogue turn at index ${idx} must have non-empty speaker and text.`);
    }
    if (!registeredSpeakers.has(speaker)) {
      throw new Error(
        `Dialogue turn ${idx} references unknown speaker "${speaker}". Configured speakers: ${Array.from(registeredSpeakers).join(', ')}.`,
      );
    }
    const style = turn.style?.trim();
    const annotation: TtsSpeechMetadataAnnotation = style
      ? { type: 'speech_metadata', speaker, style }
      : { type: 'speech_metadata', speaker };

    return {
      type: 'text',
      text,
      annotations: [annotation],
    };
  });

  return {
    model,
    input: [
      {
        type: 'user_input',
        content: contentBlocks,
      },
    ],
    response_format: { type: 'audio' },
    generation_config: {
      speech_config: {
        speakers: speakerEntries,
      },
    },
  };
}

/* -------------------------------------------------------------------------- */
/* Default @google/genai v1beta Client Factory & Audio Extraction             */
/* -------------------------------------------------------------------------- */

/**
 * Create a live `@google/genai` client pinned to the `v1beta` Interactions API.
 */
export function createDefaultGeminiTtsClient(apiKey: string): GeminiTtsClient {
  const client = new GoogleGenAI({
    apiKey,
    httpOptions: { apiVersion: 'v1beta' },
  });
  return {
    interactions: {
      create: async (params) => {
        const interaction = await client.interactions.create(params);
        return interaction as InteractionResponseLike;
      },
    },
  };
}

function parseMimeParamInt(mimeType: string | undefined, key: string): number | undefined {
  if (!mimeType) {
    return undefined;
  }
  const match = new RegExp(`(?:^|;\\s*)${key}=(\\d+)`, 'i').exec(mimeType);
  if (!match) {
    return undefined;
  }
  const parsed = Number.parseInt(match[1], 10);
  return Number.isInteger(parsed) && parsed > 0 ? parsed : undefined;
}

/**
 * Extract RIFF/WAVE bytes from a Gemini 3.8 TTS Interactions API response.
 * Checks `interaction.output_audio.data` first, then falls back to scanning
 * `interaction.steps` for `model_output` audio blocks.
 */
export function extractAudioBufferFromInteraction(interaction: InteractionResponseLike): Buffer {
  let audioBlock: InteractionAudioBlock | undefined;

  if (
    interaction.output_audio &&
    typeof interaction.output_audio.data === 'string' &&
    interaction.output_audio.data.length > 0
  ) {
    audioBlock = interaction.output_audio;
  } else if (Array.isArray(interaction.steps)) {
    for (const step of interaction.steps) {
      if (step.type !== 'model_output' || !Array.isArray(step.content)) {
        continue;
      }
      for (const item of step.content) {
        if (
          item &&
          item.type === 'audio' &&
          typeof item.data === 'string' &&
          item.data.length > 0
        ) {
          audioBlock = item as InteractionAudioBlock;
          break;
        }
      }
      if (audioBlock) {
        break;
      }
    }
  }

  if (!audioBlock || !audioBlock.data) {
    throw new Error(
      'Gemini TTS interaction response contained no audio data in output_audio or model_output steps.',
    );
  }

  const decoded = Buffer.from(audioBlock.data, 'base64');
  if (decoded.byteLength === 0) {
    throw new Error('Gemini TTS interaction returned an empty base64 audio payload.');
  }

  if (isRiffWav(decoded)) {
    return decoded;
  }

  const mime = (audioBlock.mime_type ?? '').toLowerCase();
  if (mime.startsWith('audio/l16') || mime.startsWith('audio/pcm')) {
    const sampleRate =
      audioBlock.sample_rate ?? parseMimeParamInt(audioBlock.mime_type, 'rate') ?? 24000;
    const channels =
      audioBlock.channels ?? parseMimeParamInt(audioBlock.mime_type, 'channels') ?? 1;
    return Buffer.from(wrapPcmAsWav(decoded, sampleRate, channels, 16));
  }

  return decoded;
}

/* -------------------------------------------------------------------------- */
/* SHA-256 Disk Cache Utilities                                               */
/* -------------------------------------------------------------------------- */

function canonicalizeValue(value: unknown): unknown {
  if (Array.isArray(value)) {
    return value.map(canonicalizeValue);
  }
  if (value !== null && typeof value === 'object') {
    const sorted: Record<string, unknown> = {};
    const keys = Object.keys(value as Record<string, unknown>).sort();
    for (const key of keys) {
      const prop = (value as Record<string, unknown>)[key];
      if (prop !== undefined) {
        sorted[key] = canonicalizeValue(prop);
      }
    }
    return sorted;
  }
  return value;
}

/**
 * Compute a deterministic SHA-256 hex key over `{ model, requestPayload }`.
 */
export function computeTtsCacheKey(requestPayload: TtsInteractionRequest): string {
  const canonical = JSON.stringify(
    canonicalizeValue({
      model: requestPayload.model,
      requestPayload,
    }),
  );
  return createHash('sha256').update(canonical, 'utf8').digest('hex');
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

/* -------------------------------------------------------------------------- */
/* Retry & Exponential Backoff                                                */
/* -------------------------------------------------------------------------- */

export interface TtsRetryOptions {
  /** Maximum retry attempts after the initial try (default: 4). */
  maxRetries?: number;
  /** Initial backoff delay in ms (default: 1500). */
  baseDelayMs?: number;
  /** Upper cap on backoff delay in ms (default: 30000). */
  maxDelayMs?: number;
  /** Random jitter factor in [0, 1] added to delay (default: 0.15). Set 0 for deterministic tests. */
  jitterRatio?: number;
  /** Injectable async sleep function for fast unit tests. */
  sleep?: (ms: number) => Promise<void>;
  /** Optional observer invoked before each retry wait. */
  onRetry?: (info: {
    attempt: number;
    maxRetries: number;
    delayMs: number;
    status?: number;
    message: string;
  }) => void;
}

export interface RetryClassification {
  retryable: boolean;
  status?: number;
  retryAfterMs?: number;
}

const RETRYABLE_HTTP_STATUSES = new Set<number>([429, 500, 502, 503, 504]);
const NON_RETRYABLE_HTTP_STATUSES = new Set<number>([400, 401, 403, 404, 422]);

function extractHttpStatus(error: unknown): number | undefined {
  if (!error || typeof error !== 'object') {
    return undefined;
  }
  const record = error as Record<string, unknown>;
  const candidates = [
    record.status,
    record.statusCode,
    record.code,
    (record.response as Record<string, unknown> | undefined)?.status,
    (record.cause as Record<string, unknown> | undefined)?.status,
    (record.error as Record<string, unknown> | undefined)?.code,
  ];
  for (const c of candidates) {
    if (typeof c === 'number' && Number.isInteger(c) && c >= 100 && c <= 599) {
      return c;
    }
  }
  if (typeof record.message === 'string') {
    const match = /\b(429|500|502|503|504|400|401|403|404)\b/.exec(record.message);
    if (match) {
      return Number.parseInt(match[1], 10);
    }
  }
  return undefined;
}

function extractRetryAfterMs(error: unknown): number | undefined {
  if (!error || typeof error !== 'object') {
    return undefined;
  }
  const record = error as Record<string, unknown>;
  const headers = record.headers ?? (record.response as Record<string, unknown> | undefined)?.headers;
  let raw: string | null | undefined;
  if (headers && typeof (headers as Headers).get === 'function') {
    raw = (headers as Headers).get('retry-after');
  } else if (headers && typeof headers === 'object') {
    const h = headers as Record<string, unknown>;
    const v = h['retry-after'] ?? h['Retry-After'];
    raw = typeof v === 'string' || typeof v === 'number' ? String(v) : undefined;
  }
  if (!raw) {
    return undefined;
  }
  const sec = Number(raw);
  if (Number.isFinite(sec) && sec >= 0) {
    return Math.round(sec * 1000);
  }
  const dateMs = Date.parse(raw);
  if (Number.isFinite(dateMs)) {
    return Math.max(0, dateMs - Date.now());
  }
  return undefined;
}

/**
 * Classify whether a Gemini API error should be retried (HTTP 429, transient 5xx, or socket reset).
 */
export function isRetryableTtsError(error: unknown): RetryClassification {
  const status = extractHttpStatus(error);
  const retryAfterMs = extractRetryAfterMs(error);

  if (status !== undefined) {
    if (RETRYABLE_HTTP_STATUSES.has(status)) {
      return { retryable: true, status, retryAfterMs };
    }
    if (NON_RETRYABLE_HTTP_STATUSES.has(status)) {
      return { retryable: false, status };
    }
  }

  const msg = error instanceof Error ? error.message : String(error ?? '');
  if (
    /RESOURCE_EXHAUSTED|RATE_LIMIT|TOO_MANY_REQUESTS|UNAVAILABLE|INTERNAL|ECONNRESET|ETIMEDOUT|EAI_AGAIN|fetch failed/i.test(
      msg,
    )
  ) {
    return { retryable: true, status, retryAfterMs };
  }

  return { retryable: false, status };
}

function defaultSleep(ms: number): Promise<void> {
  return new Promise((resolve) => {
    setTimeout(resolve, ms);
  });
}

/* -------------------------------------------------------------------------- */
/* Core Execution Engine (Cache + Retry + WAV Validation)                     */
/* -------------------------------------------------------------------------- */

export interface CommonTtsExecutionOptions extends ResolveGeminiApiKeyOptions {
  /** Gemini 3.8 TTS model id (default: 'gemini-3.8-flash-tts'). */
  model?: string;
  /** Optional target WAV output file path to write on disk. */
  outputPath?: string;
  /** Cache directory for `.voiceover-cache/<hash>.wav` (defaults to `<cwd>/.voiceover-cache`). */
  cacheDir?: string;
  /** Disable reading/writing the disk cache. */
  disableCache?: boolean;
  /** Bypass existing cache entry and overwrite it with a fresh synthesis. */
  forceRegenerate?: boolean;
  /** Injectable client factory for deterministic offline tests. */
  clientFactory?: GeminiTtsClientFactory;
  /** Retry & exponential backoff settings. */
  retry?: TtsRetryOptions;
  /** Optional abort signal. */
  signal?: AbortSignal;
}

export interface SynthesizeAudioResult {
  audioBuffer: Buffer;
  wav: ParsedWavMetadata;
  model: GeminiTtsModel;
  cacheKey: string;
  cachePath?: string;
  fromCache: boolean;
  attempts: number;
  outputPath?: string;
  request: TtsInteractionRequest;
}

async function executeTtsRequest(
  request: TtsInteractionRequest,
  options: CommonTtsExecutionOptions,
): Promise<SynthesizeAudioResult> {
  const cacheKey = computeTtsCacheKey(request);
  const useCache = !options.disableCache;
  const cacheDir = options.cacheDir ?? path.join(options.cwd ?? process.cwd(), '.voiceover-cache');
  const cachePath = useCache ? path.join(cacheDir, `${cacheKey}.wav`) : undefined;

  // 1. Check SHA-256 disk cache first (skips API call & does not require API key on hit).
  if (useCache && cachePath && !options.forceRegenerate && fs.existsSync(cachePath)) {
    try {
      const cachedBuf = fs.readFileSync(cachePath);
      const wav = parseWavMetadata(cachedBuf);
      if (options.outputPath) {
        writeBufferAtomically(options.outputPath, cachedBuf);
      }
      return {
        audioBuffer: cachedBuf,
        wav,
        model: request.model,
        cacheKey,
        cachePath,
        fromCache: true,
        attempts: 0,
        outputPath: options.outputPath,
        request,
      };
    } catch {
      // Cached file was corrupt/unreadable — fall through and regenerate cleanly.
    }
  }

  if (options.signal?.aborted) {
    throw new Error('Voiceover synthesis aborted before API request.');
  }

  // 2. Resolve API key safely & create client.
  const resolvedKey = resolveGeminiApiKey(options);
  let apiKeyForClient: string;
  if (options.clientFactory) {
    apiKeyForClient = resolvedKey?.apiKey ?? '';
  } else {
    apiKeyForClient = (resolvedKey ?? requireGeminiApiKey(options)).apiKey;
  }

  const clientFactory = options.clientFactory ?? createDefaultGeminiTtsClient;
  const client = clientFactory(apiKeyForClient);

  // 3. Call Interactions API with exponential backoff retry on 429 / transient 5xx.
  const maxRetries = options.retry?.maxRetries ?? 4;
  const baseDelayMs = options.retry?.baseDelayMs ?? 1500;
  const maxDelayMs = options.retry?.maxDelayMs ?? 30000;
  const jitterRatio = options.retry?.jitterRatio ?? 0.15;
  const sleepFn = options.retry?.sleep ?? defaultSleep;

  let attempts = 0;
  let audioBuffer: Buffer | undefined;
  let wav: ParsedWavMetadata | undefined;

  while (true) {
    if (options.signal?.aborted) {
      throw new Error('Voiceover synthesis aborted.');
    }

    attempts += 1;
    try {
      const interaction = await client.interactions.create(request);
      const extracted = extractAudioBufferFromInteraction(interaction);
      const parsed = parseWavMetadata(extracted);
      audioBuffer = extracted;
      wav = parsed;
      break;
    } catch (err) {
      const classification = isRetryableTtsError(err);
      const safeMessage = redactSecrets(
        err instanceof Error ? err.message : String(err),
        apiKeyForClient,
      );

      if (!classification.retryable || attempts > maxRetries) {
        const finalError = new Error(
          `Gemini TTS request failed after ${attempts} attempt(s): ${safeMessage}`,
        );
        throw finalError;
      }

      const expDelay = baseDelayMs * 2 ** (attempts - 1);
      const baseWait = Math.max(expDelay, classification.retryAfterMs ?? 0);
      const jitter = jitterRatio > 0 ? Math.round(baseWait * jitterRatio * Math.random()) : 0;
      const delayMs = Math.min(maxDelayMs, baseWait + jitter);

      options.retry?.onRetry?.({
        attempt: attempts,
        maxRetries,
        delayMs,
        status: classification.status,
        message: safeMessage,
      });

      await sleepFn(delayMs);
    }
  }

  if (useCache && cachePath) {
    writeBufferAtomically(cachePath, audioBuffer);
  }
  if (options.outputPath) {
    writeBufferAtomically(options.outputPath, audioBuffer);
  }

  return {
    audioBuffer,
    wav,
    model: request.model,
    cacheKey,
    cachePath,
    fromCache: false,
    attempts,
    outputPath: options.outputPath,
    request,
  };
}

/* -------------------------------------------------------------------------- */
/* Public Synthesis Functions                                                 */
/* -------------------------------------------------------------------------- */

export interface SynthesizeVoiceoverLineOptions extends CommonTtsExecutionOptions {
  /** Spoken line text. */
  text: string;
  /** Explicit Gemini 3.8 prebuilt voice name (e.g. 'Kore', 'Aoede', 'Fenrir'). */
  voice?: string;
  /** Optional character preset id (e.g. 'dispatch', 'lucia', 'jason', 'vcpd-air1'). */
  speaker?: string;
  /** Optional delivery/style annotation for `speech_metadata`. */
  style?: string;
  /** Optional BCP-47 language tag (e.g. 'en-US'). */
  language?: string;
}

/**
 * Synthesize a single-speaker voiceover line via Gemini 3.8 TTS (`v1beta` Interactions API).
 */
export async function synthesizeVoiceoverLine(
  options: SynthesizeVoiceoverLineOptions,
): Promise<SynthesizeAudioResult> {
  const preset = options.speaker ? getVoicePreset(options.speaker) : undefined;
  const resolvedVoice = options.voice?.trim() || preset?.voice;
  if (!resolvedVoice) {
    throw new Error(
      `No voice resolved for speaker "${options.speaker ?? ''}". Provide an explicit "voice" or a known preset id.`,
    );
  }
  const resolvedStyle = options.style ?? preset?.stylePrompt;

  const request = buildSingleSpeakerRequest({
    text: options.text,
    voice: resolvedVoice,
    style: resolvedStyle,
    model: options.model,
    language: options.language,
  });

  return executeTtsRequest(request, options);
}

export type SpeakerInput = MultiSpeakerVoiceMapping | VoiceoverSpeakerSpec;

export interface SynthesizeMultiSpeakerOptions extends CommonTtsExecutionOptions {
  turns: readonly MultiSpeakerTurn[];
  speakers: readonly SpeakerInput[];
}

function normalizeSpeakerMapping(input: SpeakerInput): MultiSpeakerVoiceMapping {
  if ('speaker' in input) {
    return {
      speaker: input.speaker,
      voice: input.voice,
      ...(input.language ? { language: input.language } : {}),
    };
  }
  return {
    speaker: input.name,
    voice: input.voice,
  };
}

/**
 * Synthesize a multi-speaker dialogue clip via Gemini 3.8 TTS (`v1beta` Interactions API).
 */
export async function synthesizeMultiSpeakerDialogue(
  options: SynthesizeMultiSpeakerOptions,
): Promise<SynthesizeAudioResult> {
  const normalizedSpeakers = options.speakers.map(normalizeSpeakerMapping);
  const styleBySpeaker = new Map<string, string>();
  for (const sp of options.speakers) {
    if ('name' in sp && sp.stylePrompt) {
      styleBySpeaker.set(sp.name.trim().toLowerCase(), sp.stylePrompt);
    }
  }

  const enrichedTurns: MultiSpeakerTurn[] = options.turns.map((turn) => {
    const fallbackStyle = styleBySpeaker.get(turn.speaker.trim().toLowerCase());
    const style = turn.style ?? fallbackStyle;
    return style ? { speaker: turn.speaker, text: turn.text, style } : { speaker: turn.speaker, text: turn.text };
  });

  const request = buildMultiSpeakerRequest({
    turns: enrichedTurns,
    speakers: normalizedSpeakers,
    model: options.model,
  });

  return executeTtsRequest(request, options);
}

/* -------------------------------------------------------------------------- */
/* Multi-Speaker Transcript Parser & Timing Validation                        */
/* -------------------------------------------------------------------------- */

/**
 * Parse a `Speaker: utterance` multi-line transcript into structured `MultiSpeakerTurn[]`.
 */
export function parseMultiSpeakerTranscript(
  transcript: string,
  speakers: readonly VoiceoverSpeakerSpec[],
  defaultStyle?: string,
): MultiSpeakerTurn[] {
  const byLowerName = new Map<string, VoiceoverSpeakerSpec>();
  for (const sp of speakers) {
    byLowerName.set(sp.name.trim().toLowerCase(), sp);
  }

  const rawLines = transcript
    .split(/\r?\n/)
    .map((line) => line.trim())
    .filter((line) => line.length > 0);

  const turns: MultiSpeakerTurn[] = [];

  for (const rawLine of rawLines) {
    const colonIdx = rawLine.indexOf(':');
    if (colonIdx > 0) {
      const candidateSpeaker = rawLine.slice(0, colonIdx).trim();
      const utterance = rawLine.slice(colonIdx + 1).trim();
      const matchedSpec = byLowerName.get(candidateSpeaker.toLowerCase());
      if (matchedSpec && utterance.length > 0) {
        const style = matchedSpec.stylePrompt ?? defaultStyle;
        turns.push(
          style
            ? { speaker: matchedSpec.name, text: utterance, style }
            : { speaker: matchedSpec.name, text: utterance },
        );
        continue;
      }
    }

    if (turns.length > 0) {
      turns[turns.length - 1] = {
        ...turns[turns.length - 1],
        text: `${turns[turns.length - 1].text} ${rawLine}`,
      };
    }
  }

  return turns;
}

export interface VoiceoverTimingIssue {
  kind: 'overlap' | 'shot-bleed' | 'max-end-bleed' | 'project-bleed';
  lineId: string;
  otherLineId?: string;
  shotId?: string;
  startSec: number;
  actualEndSec: number;
  limitEndSec: number;
  overflowSec: number;
  message: string;
}

export class VoiceoverTimingError extends Error {
  readonly issues: readonly VoiceoverTimingIssue[];

  constructor(issues: readonly VoiceoverTimingIssue[]) {
    super(
      `Voiceover timing validation failed with ${issues.length} issue(s):\n${issues
        .map((i) => `  - [${i.kind}] ${i.message}`)
        .join('\n')}`,
    );
    this.name = 'VoiceoverTimingError';
    this.issues = issues;
  }
}

export interface VoiceoverTimingItem {
  id: string;
  startSec: number;
  durationSec: number;
  maxEndSec?: number;
  shotId?: string;
}

/**
 * Validate measured voiceover durations against each other (zero overlap) and
 * against shot/project timeline boundaries (zero transition bleed).
 */
export function validateVoiceoverTiming(
  items: readonly VoiceoverTimingItem[],
  manifest: ProjectManifest,
  toleranceSec = 0.001,
): VoiceoverTimingIssue[] {
  const issues: VoiceoverTimingIssue[] = [];
  const timeline = computeShotTimeline(manifest);
  const totalProjectDurationSec = computeProjectDurationSec(manifest);
  const shotById = new Map(timeline.map((entry) => [entry.shot.id, entry]));

  // 1. Check line-to-line overlaps in chronological order.
  const sorted = [...items].sort((a, b) => a.startSec - b.startSec);
  for (let i = 1; i < sorted.length; i++) {
    const prev = sorted[i - 1];
    const curr = sorted[i];
    const prevEnd = prev.startSec + prev.durationSec;
    if (prevEnd > curr.startSec + toleranceSec) {
      const overflowSec = prevEnd - curr.startSec;
      issues.push({
        kind: 'overlap',
        lineId: curr.id,
        otherLineId: prev.id,
        startSec: curr.startSec,
        actualEndSec: prevEnd,
        limitEndSec: curr.startSec,
        overflowSec,
        message: `Voiceover "${prev.id}" ends at ${prevEnd.toFixed(3)}s, overlapping "${curr.id}" starting at ${curr.startSec.toFixed(3)}s by ${(overflowSec * 1000).toFixed(1)}ms.`,
      });
    }
  }

  // 2. Check maxEndSec, shot boundary bleed, and total project duration bleed.
  for (const item of items) {
    const endSec = item.startSec + item.durationSec;

    if (item.maxEndSec !== undefined && endSec > item.maxEndSec + toleranceSec) {
      const overflowSec = endSec - item.maxEndSec;
      issues.push({
        kind: 'max-end-bleed',
        lineId: item.id,
        shotId: item.shotId,
        startSec: item.startSec,
        actualEndSec: endSec,
        limitEndSec: item.maxEndSec,
        overflowSec,
        message: `Voiceover "${item.id}" ends at ${endSec.toFixed(3)}s, exceeding maxEndSec (${item.maxEndSec.toFixed(3)}s) by ${(overflowSec * 1000).toFixed(1)}ms.`,
      });
    }

    const linkedShot = item.shotId
      ? shotById.get(item.shotId)
      : timeline.find(
          (entry) =>
            entry.durationSec > 0 &&
            item.startSec >= entry.startSec - toleranceSec &&
            item.startSec < entry.endSec - toleranceSec,
        );

    if (linkedShot) {
      if (item.startSec < linkedShot.startSec - toleranceSec) {
        const overflowSec = linkedShot.startSec - item.startSec;
        issues.push({
          kind: 'shot-bleed',
          lineId: item.id,
          shotId: linkedShot.shot.id,
          startSec: item.startSec,
          actualEndSec: endSec,
          limitEndSec: linkedShot.endSec,
          overflowSec,
          message: `Voiceover "${item.id}" starts at ${item.startSec.toFixed(3)}s before linked shot "${linkedShot.shot.id}" begins at ${linkedShot.startSec.toFixed(3)}s.`,
        });
      }
      if (endSec > linkedShot.endSec + toleranceSec) {
        const overflowSec = endSec - linkedShot.endSec;
        issues.push({
          kind: 'shot-bleed',
          lineId: item.id,
          shotId: linkedShot.shot.id,
          startSec: item.startSec,
          actualEndSec: endSec,
          limitEndSec: linkedShot.endSec,
          overflowSec,
          message: `Voiceover "${item.id}" ends at ${endSec.toFixed(3)}s, bleeding past shot "${linkedShot.shot.id}" end (${linkedShot.endSec.toFixed(3)}s) by ${(overflowSec * 1000).toFixed(1)}ms.`,
        });
      }
    }

    if (totalProjectDurationSec > 0 && endSec > totalProjectDurationSec + toleranceSec) {
      const overflowSec = endSec - totalProjectDurationSec;
      issues.push({
        kind: 'project-bleed',
        lineId: item.id,
        shotId: item.shotId,
        startSec: item.startSec,
        actualEndSec: endSec,
        limitEndSec: totalProjectDurationSec,
        overflowSec,
        message: `Voiceover "${item.id}" ends at ${endSec.toFixed(3)}s, exceeding total project duration (${totalProjectDurationSec.toFixed(3)}s) by ${(overflowSec * 1000).toFixed(1)}ms.`,
      });
    }
  }

  return issues;
}

/* -------------------------------------------------------------------------- */
/* Project-Level Voiceover Synthesis                                          */
/* -------------------------------------------------------------------------- */

export interface SynthesizeProjectVoiceoversOptions
  extends Omit<CommonTtsExecutionOptions, 'outputPath'> {
  /** Throw `VoiceoverTimingError` when any overlap or shot-bleed issue is detected (default: false). */
  strictTiming?: boolean;
  /** Timing tolerance in seconds for overlap/bleed checks (default: 0.001). */
  timingToleranceSec?: number;
  /** Optional delay between live API calls (cache misses) in ms to respect RPM limits (default: 0). */
  delayBetweenApiCallsMs?: number;
  /** When `manifest.voiceover` is omitted, synthesize directly from `manifest.subtitles` if true. */
  fallbackToSubtitles?: boolean;
  /** Default voice name when fallback subtitles have no speaker preset match. */
  defaultVoice?: string;
}

export interface SynthesizedVoiceoverLineEntry {
  line: VoiceoverLineSpec;
  track: ExternalAudioTrack;
  subtitle: SubtitleCue;
  wav: ParsedWavMetadata;
  outputPath: string;
  relativeSrc: string;
  cacheKey: string;
  fromCache: boolean;
  attempts: number;
}

export interface ProjectVoiceoverSynthesisResult {
  model: GeminiTtsModel;
  tracks: ExternalAudioTrack[];
  subtitles: SubtitleCue[];
  lines: SynthesizedVoiceoverLineEntry[];
  timingIssues: VoiceoverTimingIssue[];
  hasTimingIssues: boolean;
  cacheHits: number;
  apiCalls: number;
}

function toPosixRelativePath(relPath: string): string {
  return relPath.replace(/\\/g, '/').replace(/^\/+/, '');
}

function resolveProjectOutputPath(projectDir: string, relativeOutput: string): {
  absPath: string;
  relativeSrc: string;
} {
  const normalizedRel = toPosixRelativePath(relativeOutput);
  const absProjectDir = path.resolve(projectDir);
  const absPath = path.resolve(absProjectDir, normalizedRel);
  const relCheck = path.relative(absProjectDir, absPath);
  if (relCheck.startsWith('..') || path.isAbsolute(relCheck)) {
    throw new Error(
      `Voiceover outputPath "${relativeOutput}" escapes project directory "${absProjectDir}".`,
    );
  }
  return {
    absPath,
    relativeSrc: toPosixRelativePath(relCheck),
  };
}

function mergeSpeakerSpecs(
  projectSpeakers: readonly VoiceoverSpeakerSpec[] | undefined,
  lineSpeakers: readonly VoiceoverSpeakerSpec[] | undefined,
): VoiceoverSpeakerSpec[] {
  const merged = new Map<string, VoiceoverSpeakerSpec>();
  for (const sp of projectSpeakers ?? []) {
    merged.set(sp.name.trim().toLowerCase(), sp);
  }
  for (const sp of lineSpeakers ?? []) {
    merged.set(sp.name.trim().toLowerCase(), sp);
  }
  return Array.from(merged.values());
}

function buildFallbackLinesFromSubtitles(
  subtitles: readonly SubtitleCue[],
  defaultVoice?: string,
): VoiceoverLineSpec[] {
  return subtitles.map((cue) => ({
    id: cue.id,
    startSec: cue.startSec,
    maxEndSec: cue.endSec,
    shotId: cue.shotId,
    text: cue.text,
    speaker: cue.speaker,
    voice: cue.speaker ? undefined : defaultVoice,
    subtitleText: cue.text,
    subtitleColor: cue.speakerColor,
  }));
}

/**
 * Synthesize all voiceover lines defined in a `ProjectManifest` into WAV files inside `projectDir`,
 * measure exact RIFF/WAVE durations, validate zero overlap & shot boundaries, and return
 * ready-to-wire `ExternalAudioTrack[]` and synchronized `SubtitleCue[]`.
 */
export async function synthesizeProjectVoiceovers(
  manifest: ProjectManifest,
  projectDir: string,
  options: SynthesizeProjectVoiceoversOptions = {},
): Promise<ProjectVoiceoverSynthesisResult> {
  const model = validateTtsModel(options.model ?? manifest.voiceover?.model);
  const cacheDir = options.cacheDir ?? path.join(projectDir, '.voiceover-cache');

  let sourceLines: readonly VoiceoverLineSpec[] = manifest.voiceover?.lines ?? [];
  if (
    sourceLines.length === 0 &&
    options.fallbackToSubtitles &&
    manifest.subtitles &&
    manifest.subtitles.length > 0
  ) {
    sourceLines = buildFallbackLinesFromSubtitles(manifest.subtitles, options.defaultVoice);
  }

  if (sourceLines.length === 0) {
    return {
      model,
      tracks: [],
      subtitles: [],
      lines: [],
      timingIssues: [],
      hasTimingIssues: false,
      cacheHits: 0,
      apiCalls: 0,
    };
  }

  const lines: SynthesizedVoiceoverLineEntry[] = [];
  const tracks: ExternalAudioTrack[] = [];
  const subtitles: SubtitleCue[] = [];
  let cacheHits = 0;
  let apiCalls = 0;

  const sleepFn = options.retry?.sleep ?? defaultSleep;
  const interCallDelayMs = options.delayBetweenApiCallsMs ?? 0;

  for (const line of sourceLines) {
    if (options.signal?.aborted) {
      throw new Error('Project voiceover synthesis aborted.');
    }

    const effectiveSpeakers = mergeSpeakerSpecs(manifest.voiceover?.speakers, line.speakers);
    const defaultRelPath = `audio/voiceovers/${line.id}.wav`;
    const { absPath, relativeSrc } = resolveProjectOutputPath(
      projectDir,
      line.outputPath ?? defaultRelPath,
    );

    const parsedTurns =
      effectiveSpeakers.length > 0
        ? parseMultiSpeakerTranscript(line.text, effectiveSpeakers, line.stylePrompt)
        : [];
    const distinctTurnSpeakers = new Set(parsedTurns.map((t) => t.speaker));
    const isMultiSpeaker =
      (line.speakers !== undefined && line.speakers.length > 1) ||
      (line.speakers !== undefined && parsedTurns.length > 0) ||
      distinctTurnSpeakers.size > 1;

    const commonOpts: CommonTtsExecutionOptions = {
      ...options,
      model,
      cacheDir,
      cwd: options.cwd ?? projectDir,
      outputPath: absPath,
    };

    let synthResult: SynthesizeAudioResult;
    let resolvedSpeakerColor = line.subtitleColor;

    if (isMultiSpeaker) {
      const turns = parsedTurns;
      if (turns.length === 0) {
        throw new Error(
          `Voiceover line "${line.id}" specifies multiple speakers, but no "Speaker: text" turns matched configured speakers (${effectiveSpeakers.map((s) => s.name).join(', ')}).`,
        );
      }
      const usedSpeakerNames = new Set(turns.map((t) => t.speaker));
      const activeSpeakers = effectiveSpeakers.filter((s) => usedSpeakerNames.has(s.name));
      if (!resolvedSpeakerColor && activeSpeakers.length === 1) {
        resolvedSpeakerColor = activeSpeakers[0].subtitleColor;
      }

      if (apiCalls > 0 && interCallDelayMs > 0) {
        const probeReq = buildMultiSpeakerRequest({
          turns,
          speakers: activeSpeakers.map(normalizeSpeakerMapping),
          model,
        });
        const probeKey = computeTtsCacheKey(probeReq);
        const probeCachePath = path.join(cacheDir, `${probeKey}.wav`);
        if (options.disableCache || options.forceRegenerate || !fs.existsSync(probeCachePath)) {
          await sleepFn(interCallDelayMs);
        }
      }

      synthResult = await synthesizeMultiSpeakerDialogue({
        ...commonOpts,
        turns,
        speakers: activeSpeakers,
      });
    } else {
      const matchedSpec = line.speaker
        ? effectiveSpeakers.find(
            (s) => s.name.trim().toLowerCase() === line.speaker!.trim().toLowerCase(),
          )
        : effectiveSpeakers.length === 1
          ? effectiveSpeakers[0]
          : undefined;
      const matchedPreset = line.speaker ? getVoicePreset(line.speaker) : undefined;

      const voice =
        line.voice?.trim() ??
        matchedSpec?.voice ??
        matchedPreset?.voice ??
        options.defaultVoice?.trim();

      if (!voice) {
        throw new Error(
          `Voiceover line "${line.id}" could not resolve a Gemini voice. Specify line.voice, configure voiceover.speakers, or use a built-in preset name in line.speaker.`,
        );
      }

      const style = line.stylePrompt ?? matchedSpec?.stylePrompt ?? matchedPreset?.stylePrompt;
      resolvedSpeakerColor =
        line.subtitleColor ?? matchedSpec?.subtitleColor ?? matchedPreset?.subtitleColor;

      if (apiCalls > 0 && interCallDelayMs > 0) {
        const probeReq = buildSingleSpeakerRequest({
          text: line.text,
          voice,
          style,
          model,
        });
        const probeKey = computeTtsCacheKey(probeReq);
        const probeCachePath = path.join(cacheDir, `${probeKey}.wav`);
        if (options.disableCache || options.forceRegenerate || !fs.existsSync(probeCachePath)) {
          await sleepFn(interCallDelayMs);
        }
      }

      synthResult = await synthesizeVoiceoverLine({
        ...commonOpts,
        text: line.text,
        voice,
        speaker: line.speaker,
        style,
      });
    }

    if (synthResult.fromCache) {
      cacheHits += 1;
    } else {
      apiCalls += 1;
    }

    const track: ExternalAudioTrack = {
      id: line.id,
      type: 'external',
      role: 'voiceover',
      src: relativeSrc,
      startSec: line.startSec,
      durationSec: synthResult.wav.durationSec,
      gain: line.gain ?? 1.0,
      ...(line.speaker ? { speaker: line.speaker } : {}),
      ...(line.shotId ? { shotId: line.shotId } : {}),
    };

    const subtitle: SubtitleCue = {
      id: `sub_${line.id}`,
      startSec: line.startSec,
      endSec: line.startSec + synthResult.wav.durationSec,
      text: line.subtitleText ?? line.text,
      ...(line.speaker ? { speaker: line.speaker } : {}),
      ...(resolvedSpeakerColor ? { speakerColor: resolvedSpeakerColor } : {}),
      ...(line.shotId ? { shotId: line.shotId } : {}),
    };

    tracks.push(track);
    subtitles.push(subtitle);
    lines.push({
      line,
      track,
      subtitle,
      wav: synthResult.wav,
      outputPath: absPath,
      relativeSrc,
      cacheKey: synthResult.cacheKey,
      fromCache: synthResult.fromCache,
      attempts: synthResult.attempts,
    });
  }

  const timingItems: VoiceoverTimingItem[] = lines.map((entry) => ({
    id: entry.line.id,
    startSec: entry.line.startSec,
    durationSec: entry.wav.durationSec,
    maxEndSec: entry.line.maxEndSec,
    shotId: entry.line.shotId,
  }));

  const timingIssues = validateVoiceoverTiming(
    timingItems,
    manifest,
    options.timingToleranceSec ?? 0.001,
  );

  if (options.strictTiming && timingIssues.length > 0) {
    throw new VoiceoverTimingError(timingIssues);
  }

  return {
    model,
    tracks,
    subtitles,
    lines,
    timingIssues,
    hasTimingIssues: timingIssues.length > 0,
    cacheHits,
    apiCalls,
  };
}
