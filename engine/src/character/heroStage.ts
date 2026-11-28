import { randomBytes } from 'node:crypto';
import { existsSync } from 'node:fs';
import { mkdir, readFile, rename, unlink, writeFile } from 'node:fs/promises';
import path from 'node:path';
import { GoogleGenAI } from '@google/genai';
import sharp from 'sharp';
import {
  redactSecrets,
  requireGeminiApiKey,
  resolveGeminiApiKey,
  type ResolveGeminiApiKeyOptions,
} from '../voiceover/geminiTts.js';

/* -------------------------------------------------------------------------- */
/* Gemini Multi-Reference Image Model Constants & Validation                  */
/* -------------------------------------------------------------------------- */

export const DEFAULT_HERO_IMAGE_MODEL = 'gemini-3-pro-image' as const;
export const FAST_HERO_IMAGE_MODEL = 'gemini-nano-banana-2.1' as const;
export const SUPPORTED_HERO_IMAGE_MODELS = [
  DEFAULT_HERO_IMAGE_MODEL,
  FAST_HERO_IMAGE_MODEL,
] as const;

export type HeroImageModel = (typeof SUPPORTED_HERO_IMAGE_MODELS)[number];

/** Maximum total reference images accepted by Gemini multi-reference image models. */
export const MAX_REFERENCE_IMAGES = 14 as const;

export const DEFAULT_HERO_ASPECT_RATIO = '16:9' as const;
export const DEFAULT_HERO_IMAGE_SIZE = '2K' as const;

export const SUPPORTED_HERO_IMAGE_MIME_TYPES = [
  'image/png',
  'image/jpeg',
  'image/webp',
] as const;

export type SupportedHeroImageMimeType = (typeof SUPPORTED_HERO_IMAGE_MIME_TYPES)[number];

export interface HeroImageModelLimits {
  readonly model: HeroImageModel;
  readonly maxTotalReferences: number;
  readonly maxCharacterReferences: number;
  readonly maxSceneOrObjectReferences: number;
}

/**
 * Per-model reference composition guidance:
 * - `gemini-3-pro-image`: up to 5 character refs + 6 scene/object refs (14 total max)
 * - `gemini-nano-banana-2.1`: up to 4 character refs + 10 object refs (14 total max)
 */
export const HERO_IMAGE_MODEL_LIMITS: Record<HeroImageModel, HeroImageModelLimits> = {
  [DEFAULT_HERO_IMAGE_MODEL]: {
    model: DEFAULT_HERO_IMAGE_MODEL,
    maxTotalReferences: MAX_REFERENCE_IMAGES,
    maxCharacterReferences: 5,
    maxSceneOrObjectReferences: 6,
  },
  [FAST_HERO_IMAGE_MODEL]: {
    model: FAST_HERO_IMAGE_MODEL,
    maxTotalReferences: MAX_REFERENCE_IMAGES,
    maxCharacterReferences: 4,
    maxSceneOrObjectReferences: 10,
  },
};

/**
 * Validate and normalize a Gemini hero-staging image model identifier.
 * Strictly allows `gemini-3-pro-image` and `gemini-nano-banana-2.1`, rejecting
 * deprecated (`gemini-2.5-*`, `gemini-2.0-*`, `gemini-1.5-*`) and unknown models.
 */
export function validateHeroImageModel(model?: string): HeroImageModel {
  if (model === undefined || model.trim().length === 0) {
    return DEFAULT_HERO_IMAGE_MODEL;
  }
  const trimmed = model.trim();
  if ((SUPPORTED_HERO_IMAGE_MODELS as readonly string[]).includes(trimmed)) {
    return trimmed as HeroImageModel;
  }
  throw new Error(
    `Unsupported or deprecated Gemini hero image model "${trimmed}". Supported models: ${SUPPORTED_HERO_IMAGE_MODELS.join(', ')}.`,
  );
}

/**
 * Infer a supported reference image MIME type from a file path extension.
 * Supports `.png`, `.jpg`/`.jpeg`, and `.webp`.
 */
export function inferImageMimeType(filePath: string): SupportedHeroImageMimeType {
  const ext = path.extname(filePath).toLowerCase();
  if (ext === '.png') {
    return 'image/png';
  }
  if (ext === '.jpg' || ext === '.jpeg') {
    return 'image/jpeg';
  }
  if (ext === '.webp') {
    return 'image/webp';
  }
  throw new Error(
    `Unsupported reference image extension "${ext || '(none)'}" for "${filePath}". Supported formats: .png, .jpg, .jpeg, .webp.`,
  );
}

function validateImageMimeType(mimeType: string, context: string): SupportedHeroImageMimeType {
  const normalized = mimeType.trim().toLowerCase();
  if ((SUPPORTED_HERO_IMAGE_MIME_TYPES as readonly string[]).includes(normalized)) {
    return normalized as SupportedHeroImageMimeType;
  }
  throw new Error(
    `Unsupported reference image MIME type "${mimeType}" (${context}). Supported MIME types: ${SUPPORTED_HERO_IMAGE_MIME_TYPES.join(', ')}.`,
  );
}

/* -------------------------------------------------------------------------- */
/* Interactions API Image Request / Response Types                            */
/* -------------------------------------------------------------------------- */

export type HeroImageAspectRatio =
  | '1:1'
  | '2:3'
  | '3:2'
  | '3:4'
  | '4:3'
  | '4:5'
  | '5:4'
  | '9:16'
  | '16:9'
  | '21:9'
  | '1:8'
  | '8:1'
  | '1:4'
  | '4:1'
  | (string & {});

export type HeroImageSize = '512' | '1K' | '2K' | '4K' | (string & {});

export interface HeroTextContentBlock {
  type: 'text';
  text: string;
}

export interface HeroImageContentBlock {
  type: 'image';
  mime_type: SupportedHeroImageMimeType;
  data: string;
}

export type HeroStageInputBlock = HeroTextContentBlock | HeroImageContentBlock;

export interface HeroStageReferenceBlock {
  /** Base64-encoded reference image bytes. */
  data: string;
  /** Reference image MIME type (`image/png`, `image/jpeg`, or `image/webp`). */
  mimeType: SupportedHeroImageMimeType;
  /**
   * Optional descriptive label interleaved as a text block before this image
   * (e.g., `"Jason close-up"` -> `"Reference [Jason close-up]:"`).
   */
  label?: string;
}

export interface HeroImageResponseFormat {
  type: 'image';
  aspect_ratio: HeroImageAspectRatio;
  image_size: HeroImageSize;
}

export interface HeroStageInteractionRequest {
  model: HeroImageModel;
  input: HeroStageInputBlock[];
  previous_interaction_id?: string;
  response_format: HeroImageResponseFormat;
}

export interface BuildHeroStageRequestParams {
  /** Scene composition, character likeness, wardrobe, lighting, and camera prompt. */
  prompt: string;
  /** Reference images (0 for text-to-image, or 1..14 for multi-reference staging). */
  references?: readonly HeroStageReferenceBlock[];
  /** Gemini image model (default: `'gemini-3-pro-image'`). */
  model?: string;
  /** Output aspect ratio (default: `'16:9'`). */
  aspectRatio?: HeroImageAspectRatio;
  /** Output resolution tier (default: `'2K'`). */
  imageSize?: HeroImageSize;
  /** Optional previous interaction ID for multi-turn likeness or staging refinement. */
  previousInteractionId?: string;
}

export interface InteractionImageBlock {
  type?: string;
  data?: string;
  mime_type?: string;
  uri?: string;
}

export interface HeroImageInteractionStepLike {
  type?: string;
  content?: Array<InteractionImageBlock | { type?: string; [key: string]: unknown }>;
}

export interface HeroImageInteractionResponseLike {
  id?: string;
  status?: string;
  output_image?: InteractionImageBlock;
  steps?: HeroImageInteractionStepLike[];
}

export interface HeroImageClient {
  interactions: {
    create(params: HeroStageInteractionRequest): Promise<HeroImageInteractionResponseLike>;
  };
}

export type HeroImageClientFactory = (apiKey: string) => HeroImageClient;

/* -------------------------------------------------------------------------- */
/* Pure Interactions API Request Builder                                      */
/* -------------------------------------------------------------------------- */

/**
 * Pure builder producing the exact Gemini Interactions API payload for multi-reference
 * character hero-frame staging.
 */
export function buildHeroStageRequest(
  params: BuildHeroStageRequestParams,
): HeroStageInteractionRequest {
  const model = validateHeroImageModel(params.model);
  const prompt = typeof params.prompt === 'string' ? params.prompt.trim() : '';
  if (prompt.length === 0) {
    throw new Error('Hero stage request prompt must be a non-empty string.');
  }

  const references = params.references ?? [];
  if (references.length > MAX_REFERENCE_IMAGES) {
    throw new Error(
      `Too many reference images (${references.length}). Maximum supported by ${model} is ${MAX_REFERENCE_IMAGES}.`,
    );
  }

  const input: HeroStageInputBlock[] = [{ type: 'text', text: prompt }];

  for (let i = 0; i < references.length; i++) {
    const ref = references[i];
    const data = typeof ref.data === 'string' ? ref.data.trim() : '';
    if (data.length === 0) {
      throw new Error(`Reference image at index ${i} must have non-empty base64 data.`);
    }
    const mimeType = validateImageMimeType(ref.mimeType, `reference index ${i}`);
    const label = ref.label?.trim();
    if (label && label.length > 0) {
      input.push({
        type: 'text',
        text: `Reference [${label}]:`,
      });
    }
    input.push({
      type: 'image',
      mime_type: mimeType,
      data,
    });
  }

  const aspectRatio = (params.aspectRatio?.trim() || DEFAULT_HERO_ASPECT_RATIO) as HeroImageAspectRatio;
  const imageSize = (params.imageSize?.trim() || DEFAULT_HERO_IMAGE_SIZE) as HeroImageSize;
  const previousInteractionId = params.previousInteractionId?.trim();

  const request: HeroStageInteractionRequest = {
    model,
    input,
    response_format: {
      type: 'image',
      aspect_ratio: aspectRatio,
      image_size: imageSize,
    },
  };

  if (previousInteractionId && previousInteractionId.length > 0) {
    request.previous_interaction_id = previousInteractionId;
  }

  return request;
}

/* -------------------------------------------------------------------------- */
/* Image Extraction & Default @google/genai Client Factory                    */
/* -------------------------------------------------------------------------- */

function stripDataUriPrefix(rawBase64: string): string {
  const trimmed = rawBase64.trim();
  const match = /^data:image\/[a-z0-9.+-]+;base64,(.+)$/is.exec(trimmed);
  return match ? match[1].trim() : trimmed;
}

/**
 * Extract raw image bytes from a Gemini Interactions API response.
 * Checks `interaction.output_image?.data` first, then falls back to scanning
 * `interaction.steps` for `model_output` content items with `type === 'image'`.
 */
export function extractImageBufferFromInteraction(
  interaction: HeroImageInteractionResponseLike,
): Buffer {
  let base64Data: string | undefined;

  if (
    interaction?.output_image &&
    typeof interaction.output_image.data === 'string' &&
    interaction.output_image.data.trim().length > 0
  ) {
    base64Data = interaction.output_image.data;
  } else if (Array.isArray(interaction?.steps)) {
    for (const step of interaction.steps) {
      if (!step || step.type !== 'model_output' || !Array.isArray(step.content)) {
        continue;
      }
      for (const item of step.content) {
        if (
          item &&
          item.type === 'image' &&
          typeof item.data === 'string' &&
          item.data.trim().length > 0
        ) {
          base64Data = item.data;
          break;
        }
      }
      if (base64Data) {
        break;
      }
    }
  }

  if (!base64Data) {
    throw new Error(
      'Gemini image interaction response contained no image data in output_image or model_output steps.',
    );
  }

  const cleaned = stripDataUriPrefix(base64Data);
  const decoded = Buffer.from(cleaned, 'base64');
  if (decoded.byteLength === 0) {
    throw new Error('Gemini image interaction returned an empty base64 image payload.');
  }

  return decoded;
}

/**
 * Create a DI-compatible live `@google/genai` client for the `v1beta` Interactions API,
 * redacting the API key from any thrown error messages.
 */
export function createDefaultHeroImageClient(apiKey: string): HeroImageClient {
  const trimmedKey = typeof apiKey === 'string' ? apiKey.trim() : '';
  if (trimmedKey.length === 0) {
    throw new Error('createDefaultHeroImageClient requires a non-empty Gemini API key.');
  }

  const client = new GoogleGenAI({
    apiKey: trimmedKey,
    httpOptions: { apiVersion: 'v1beta' },
  });

  return {
    interactions: {
      create: async (params) => {
        try {
          const interaction = await client.interactions.create(params);
          return interaction as HeroImageInteractionResponseLike;
        } catch (err) {
          const rawMessage = err instanceof Error ? err.message : String(err);
          throw new Error(redactSecrets(rawMessage, trimmedKey));
        }
      },
    },
  };
}

/* -------------------------------------------------------------------------- */
/* Lossless 24-bit RGB PNG Normalization (colorType === 2)                    */
/* -------------------------------------------------------------------------- */

const PNG_SIGNATURE = Buffer.from([0x89, 0x50, 0x4e, 0x47, 0x0d, 0x0a, 0x1a, 0x0a]);

function readPngColorType(pngBytes: Buffer): number {
  if (pngBytes.byteLength < 26 || !pngBytes.subarray(0, 8).equals(PNG_SIGNATURE)) {
    throw new Error('Normalized hero image output is not a valid PNG buffer.');
  }
  return pngBytes[25];
}

export interface NormalizeHeroImageOptions {
  /** Optional target pixel width (cropped with `fit: 'cover'` when resizing). */
  targetWidth?: number;
  /** Optional target pixel height (cropped with `fit: 'cover'` when resizing). */
  targetHeight?: number;
  /** Lossless PNG compression level 0..9 (default: 6). */
  compressionLevel?: number;
}

export interface NormalizedHeroPng {
  pngBytes: Buffer;
  width: number;
  height: number;
  bytes: number;
  colorType: number;
}

/**
 * Normalize an arbitrary decoded image buffer (PNG/RGBA/JPEG/WebP/grayscale) into a
 * lossless 24-bit RGB PNG (`colorType === 2`) compatible with Wan 2.2 I2V and Windows
 * `rife-ncnn-vulkan` (`nihui`/`TNTwise` 3-channel RGB expectation).
 */
export async function normalizeHeroImageToRgb24Png(
  inputBuffer: Buffer,
  options: NormalizeHeroImageOptions = {},
): Promise<NormalizedHeroPng> {
  if (!Buffer.isBuffer(inputBuffer) || inputBuffer.byteLength === 0) {
    throw new Error('Cannot normalize an empty image buffer.');
  }

  const { targetWidth, targetHeight, compressionLevel = 6 } = options;

  if (targetWidth !== undefined && (!Number.isInteger(targetWidth) || targetWidth <= 0)) {
    throw new RangeError(`targetWidth must be a positive integer, received ${String(targetWidth)}`);
  }
  if (targetHeight !== undefined && (!Number.isInteger(targetHeight) || targetHeight <= 0)) {
    throw new RangeError(`targetHeight must be a positive integer, received ${String(targetHeight)}`);
  }
  if (!Number.isInteger(compressionLevel) || compressionLevel < 0 || compressionLevel > 9) {
    throw new RangeError(
      `compressionLevel must be an integer between 0 and 9, received ${String(compressionLevel)}`,
    );
  }

  let pipeline = sharp(inputBuffer).rotate();
  if (targetWidth !== undefined || targetHeight !== undefined) {
    pipeline = pipeline.resize(targetWidth, targetHeight, {
      fit: 'cover',
      position: 'centre',
    });
  }

  const { data: pngBytes, info } = await pipeline
    .removeAlpha()
    .toColourspace('srgb')
    .png({
      compressionLevel,
      adaptiveFiltering: true,
      palette: false,
    })
    .toBuffer({ resolveWithObject: true });

  const colorType = readPngColorType(pngBytes);
  if (colorType !== 2) {
    throw new Error(
      `Expected lossless 24-bit RGB PNG (colorType=2), but sharp emitted colorType=${colorType}.`,
    );
  }

  return {
    pngBytes,
    width: info.width,
    height: info.height,
    bytes: pngBytes.byteLength,
    colorType,
  };
}

/* -------------------------------------------------------------------------- */
/* End-to-End Multi-Reference Hero-Frame Staging                              */
/* -------------------------------------------------------------------------- */

export interface HeroFileReference {
  /** Path to a local reference image file (`.png`, `.jpg`, `.jpeg`, `.webp`). */
  path: string;
  /** Optional subject/location label interleaved before the image. */
  label?: string;
  /** Optional explicit MIME type override (defaults to `inferImageMimeType(path)`). */
  mimeType?: SupportedHeroImageMimeType;
}

export interface HeroMemoryReference {
  /** In-memory image bytes (`Buffer` or `Uint8Array`) or base64-encoded string. */
  data: Buffer | Uint8Array | string;
  /** Image MIME type (`image/png`, `image/jpeg`, or `image/webp`). */
  mimeType: SupportedHeroImageMimeType;
  /** Optional subject/location label interleaved before the image. */
  label?: string;
}

export type HeroStageReferenceInput = string | HeroFileReference | HeroMemoryReference;

export interface StageHeroFrameOptions extends ResolveGeminiApiKeyOptions {
  /** Scene composition, character likeness, wardrobe, lighting, and camera prompt. */
  prompt: string;
  /** Destination PNG file path (parent directories are created automatically). */
  outPath: string;
  /** Reference image paths or in-memory buffers (0..14). */
  references?: readonly HeroStageReferenceInput[];
  /** Gemini image model (default: `'gemini-3-pro-image'`). */
  model?: string;
  /** Output aspect ratio requested from Gemini (default: `'16:9'`). */
  aspectRatio?: HeroImageAspectRatio;
  /** Output image size tier requested from Gemini (default: `'2K'`). */
  imageSize?: HeroImageSize;
  /** Optional previous interaction ID for multi-turn refinement. */
  previousInteractionId?: string;
  /** Optional target pixel width for `sharp` cover-crop normalization (e.g. `1024`). */
  targetWidth?: number;
  /** Optional target pixel height for `sharp` cover-crop normalization (e.g. `576`). */
  targetHeight?: number;
  /** Lossless PNG compression level 0..9 (default: 6). */
  pngCompressionLevel?: number;
  /** Injectable client instance for deterministic offline unit tests. */
  client?: HeroImageClient;
  /** Injectable client factory for deterministic offline unit tests. */
  clientFactory?: HeroImageClientFactory;
  /** Optional abort signal. */
  signal?: AbortSignal;
}

export interface StageHeroFrameResult {
  /** Absolute path to the emitted lossless 24-bit RGB PNG file. */
  outPath: string;
  /** Interaction ID returned by Gemini (reusable as `previousInteractionId`). */
  interactionId: string | undefined;
  /** Validated Gemini image model used to stage the hero frame. */
  model: HeroImageModel;
  /** Output PNG width in pixels. */
  width: number;
  /** Output PNG height in pixels. */
  height: number;
  /** Output PNG size in bytes. */
  bytes: number;
  /** PNG IHDR colorType byte (strictly `2` = 24-bit RGB without alpha). */
  colorType: number;
  /** Number of reference images submitted to the model. */
  referenceCount: number;
}

function throwIfAborted(signal?: AbortSignal): void {
  if (signal?.aborted) {
    throw new Error('Hero frame staging aborted.');
  }
}

async function resolveReferenceInputs(
  references: readonly HeroStageReferenceInput[],
  model: HeroImageModel,
): Promise<HeroStageReferenceBlock[]> {
  if (references.length > MAX_REFERENCE_IMAGES) {
    throw new Error(
      `Too many reference images (${references.length}). Maximum supported by ${model} is ${MAX_REFERENCE_IMAGES}.`,
    );
  }

  const blocks: HeroStageReferenceBlock[] = [];

  for (let i = 0; i < references.length; i++) {
    const ref = references[i];

    if (typeof ref === 'string') {
      const filePath = ref.trim();
      if (filePath.length === 0) {
        throw new Error(`Reference image path at index ${i} must be non-empty.`);
      }
      if (!existsSync(filePath)) {
        throw new Error(`Reference image file not found at index ${i}: "${filePath}".`);
      }
      const mimeType = inferImageMimeType(filePath);
      const rawBytes = await readFile(filePath);
      if (rawBytes.byteLength === 0) {
        throw new Error(`Reference image file at index ${i} is empty: "${filePath}".`);
      }
      blocks.push({
        mimeType,
        data: rawBytes.toString('base64'),
      });
      continue;
    }

    if ('path' in ref) {
      const filePath = ref.path.trim();
      if (filePath.length === 0) {
        throw new Error(`Reference image path at index ${i} must be non-empty.`);
      }
      if (!existsSync(filePath)) {
        throw new Error(`Reference image file not found at index ${i}: "${filePath}".`);
      }
      const mimeType = ref.mimeType
        ? validateImageMimeType(ref.mimeType, `reference "${filePath}"`)
        : inferImageMimeType(filePath);
      const rawBytes = await readFile(filePath);
      if (rawBytes.byteLength === 0) {
        throw new Error(`Reference image file at index ${i} is empty: "${filePath}".`);
      }
      blocks.push({
        mimeType,
        data: rawBytes.toString('base64'),
        ...(ref.label?.trim() ? { label: ref.label.trim() } : {}),
      });
      continue;
    }

    const mimeType = validateImageMimeType(ref.mimeType, `in-memory reference index ${i}`);
    let base64: string;
    if (typeof ref.data === 'string') {
      base64 = stripDataUriPrefix(ref.data);
      if (base64.length === 0) {
        throw new Error(`In-memory reference image at index ${i} has empty base64 data.`);
      }
    } else {
      if (ref.data.byteLength === 0) {
        throw new Error(`In-memory reference image at index ${i} has empty byte buffer.`);
      }
      base64 = Buffer.from(ref.data.buffer, ref.data.byteOffset, ref.data.byteLength).toString(
        'base64',
      );
    }

    blocks.push({
      mimeType,
      data: base64,
      ...(ref.label?.trim() ? { label: ref.label.trim() } : {}),
    });
  }

  return blocks;
}

async function writeBufferAtomically(filePath: string, data: Uint8Array): Promise<void> {
  const dir = path.dirname(filePath);
  await mkdir(dir, { recursive: true });
  const tempPath = path.join(
    dir,
    `.${path.basename(filePath)}.tmp-${process.pid}-${randomBytes(4).toString('hex')}`,
  );
  try {
    await writeFile(tempPath, data);
    await rename(tempPath, filePath);
  } catch (err) {
    await unlink(tempPath).catch(() => {});
    throw err;
  }
}

/**
 * Stage a multi-reference character hero frame via Gemini's Interactions API
 * (`gemini-3-pro-image` or `gemini-nano-banana-2.1`), normalize the output to a
 * lossless 24-bit RGB PNG (`colorType === 2`, optionally cover-cropped to
 * `targetWidth × targetHeight`), and write it atomically to `outPath`.
 */
export async function stageHeroFrame(options: StageHeroFrameOptions): Promise<StageHeroFrameResult> {
  throwIfAborted(options.signal);

  const rawOutPath = typeof options.outPath === 'string' ? options.outPath.trim() : '';
  if (rawOutPath.length === 0) {
    throw new Error('stageHeroFrame requires a non-empty outPath.');
  }
  const outPath = path.resolve(rawOutPath);

  const model = validateHeroImageModel(options.model);
  const references = await resolveReferenceInputs(options.references ?? [], model);

  const request = buildHeroStageRequest({
    prompt: options.prompt,
    references,
    model,
    aspectRatio: options.aspectRatio,
    imageSize: options.imageSize,
    previousInteractionId: options.previousInteractionId,
  });

  throwIfAborted(options.signal);

  const resolvedKey = resolveGeminiApiKey(options);
  let apiKeyForClient: string;
  let client: HeroImageClient;

  if (options.client) {
    apiKeyForClient = resolvedKey?.apiKey ?? '';
    client = options.client;
  } else if (options.clientFactory) {
    apiKeyForClient = resolvedKey?.apiKey ?? '';
    client = options.clientFactory(apiKeyForClient);
  } else {
    apiKeyForClient = (resolvedKey ?? requireGeminiApiKey(options)).apiKey;
    client = createDefaultHeroImageClient(apiKeyForClient);
  }

  let interaction: HeroImageInteractionResponseLike;
  try {
    interaction = await client.interactions.create(request);
  } catch (err) {
    const rawMessage = err instanceof Error ? err.message : String(err);
    const safeMessage = redactSecrets(rawMessage, apiKeyForClient);
    throw new Error(`Gemini hero frame staging failed: ${safeMessage}`);
  }

  throwIfAborted(options.signal);

  const rawImageBuffer = extractImageBufferFromInteraction(interaction);
  const normalized = await normalizeHeroImageToRgb24Png(rawImageBuffer, {
    targetWidth: options.targetWidth,
    targetHeight: options.targetHeight,
    compressionLevel: options.pngCompressionLevel,
  });

  throwIfAborted(options.signal);

  await writeBufferAtomically(outPath, normalized.pngBytes);

  const interactionId =
    typeof interaction.id === 'string' && interaction.id.trim().length > 0
      ? interaction.id.trim()
      : undefined;

  return {
    outPath,
    interactionId,
    model,
    width: normalized.width,
    height: normalized.height,
    bytes: normalized.bytes,
    colorType: normalized.colorType,
    referenceCount: references.length,
  };
}
