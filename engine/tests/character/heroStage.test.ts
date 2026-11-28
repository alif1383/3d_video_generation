import * as fs from 'node:fs';
import * as os from 'node:os';
import * as path from 'node:path';
import sharp from 'sharp';
import { afterEach, describe, expect, it, vi } from 'vitest';
import {
  buildHeroStageRequest,
  createDefaultHeroImageClient,
  DEFAULT_HERO_ASPECT_RATIO,
  DEFAULT_HERO_IMAGE_MODEL,
  DEFAULT_HERO_IMAGE_SIZE,
  extractImageBufferFromInteraction,
  FAST_HERO_IMAGE_MODEL,
  HERO_IMAGE_MODEL_LIMITS,
  inferImageMimeType,
  MAX_REFERENCE_IMAGES,
  normalizeHeroImageToRgb24Png,
  stageHeroFrame,
  SUPPORTED_HERO_IMAGE_MODELS,
  validateHeroImageModel,
  type HeroImageClient,
  type HeroImageInteractionResponseLike,
  type HeroStageInteractionRequest,
  type HeroStageReferenceBlock,
} from '../../src/character/index.js';

const PNG_SIGNATURE = Buffer.from([0x89, 0x50, 0x4e, 0x47, 0x0d, 0x0a, 0x1a, 0x0a]);
const tempDirs: string[] = [];

function createTempDir(prefix = 'fg-hero-stage-test-'): string {
  const dir = fs.mkdtempSync(path.join(os.tmpdir(), prefix));
  tempDirs.push(dir);
  return dir;
}

async function makeRgbaPngFixture(
  width: number,
  height: number,
  color = { r: 220, g: 85, b: 140, alpha: 0.75 },
): Promise<Buffer> {
  return sharp({
    create: {
      width,
      height,
      channels: 4,
      background: color,
    },
  })
    .png({ compressionLevel: 1, palette: false })
    .toBuffer();
}

async function makeJpegFixture(
  width: number,
  height: number,
  color = { r: 30, g: 165, b: 210 },
): Promise<Buffer> {
  return sharp({
    create: {
      width,
      height,
      channels: 3,
      background: color,
    },
  })
    .jpeg({ quality: 92 })
    .toBuffer();
}

async function makeWebpFixture(
  width: number,
  height: number,
  color = { r: 245, g: 190, b: 60 },
): Promise<Buffer> {
  return sharp({
    create: {
      width,
      height,
      channels: 3,
      background: color,
    },
  })
    .webp({ quality: 90 })
    .toBuffer();
}

async function makeGrayscalePngFixture(width: number, height: number): Promise<Buffer> {
  const raw = Buffer.alloc(width * height, 128);
  return sharp(raw, {
    raw: { width, height, channels: 1 },
  })
    .toColourspace('b-w')
    .png({ compressionLevel: 1, palette: false })
    .toBuffer();
}

afterEach(() => {
  while (tempDirs.length > 0) {
    const dir = tempDirs.pop();
    if (dir && fs.existsSync(dir)) {
      fs.rmSync(dir, { recursive: true, force: true });
    }
  }
});

describe('validateHeroImageModel & constants', () => {
  it('defaults to gemini-3-pro-image and accepts both supported Gemini image models', () => {
    expect(DEFAULT_HERO_IMAGE_MODEL).toBe('gemini-3-pro-image');
    expect(FAST_HERO_IMAGE_MODEL).toBe('gemini-nano-banana-2.1');
    expect(SUPPORTED_HERO_IMAGE_MODELS).toEqual([
      'gemini-3-pro-image',
      'gemini-nano-banana-2.1',
    ]);
    expect(MAX_REFERENCE_IMAGES).toBe(14);
    expect(DEFAULT_HERO_ASPECT_RATIO).toBe('16:9');
    expect(DEFAULT_HERO_IMAGE_SIZE).toBe('2K');

    expect(validateHeroImageModel()).toBe('gemini-3-pro-image');
    expect(validateHeroImageModel('')).toBe('gemini-3-pro-image');
    expect(validateHeroImageModel('   ')).toBe('gemini-3-pro-image');
    expect(validateHeroImageModel(' gemini-3-pro-image ')).toBe('gemini-3-pro-image');
    expect(validateHeroImageModel('gemini-nano-banana-2.1')).toBe('gemini-nano-banana-2.1');
  });

  it('exposes per-model reference composition limits matching model capabilities', () => {
    expect(HERO_IMAGE_MODEL_LIMITS['gemini-3-pro-image']).toEqual({
      model: 'gemini-3-pro-image',
      maxTotalReferences: 14,
      maxCharacterReferences: 5,
      maxSceneOrObjectReferences: 6,
    });
    expect(HERO_IMAGE_MODEL_LIMITS['gemini-nano-banana-2.1']).toEqual({
      model: 'gemini-nano-banana-2.1',
      maxTotalReferences: 14,
      maxCharacterReferences: 4,
      maxSceneOrObjectReferences: 10,
    });
  });

  it('strictly rejects deprecated Gemini 2.5/2.0/1.5 and unknown models', () => {
    const forbidden = [
      'gemini-2.5-flash-image',
      'gemini-2.5-flash',
      'gemini-2.5-pro',
      'gemini-2.0-flash',
      'gemini-2.0-flash-exp',
      'gemini-1.5-pro',
      'gemini-1.5-flash',
      'imagen-3.0-generate-001',
      'unknown-image-model',
    ];
    for (const model of forbidden) {
      expect(() => validateHeroImageModel(model)).toThrow(/Unsupported or deprecated/i);
    }
  });
});

describe('inferImageMimeType', () => {
  it('infers PNG, JPEG (.jpg/.jpeg), and WebP case-insensitively', () => {
    expect(inferImageMimeType('refs/jason.png')).toBe('image/png');
    expect(inferImageMimeType('C:\\photos\\LUCIA.PNG')).toBe('image/png');
    expect(inferImageMimeType('refs/motel.jpg')).toBe('image/jpeg');
    expect(inferImageMimeType('refs/motel.JPEG')).toBe('image/jpeg');
    expect(inferImageMimeType('refs/palm_street.webp')).toBe('image/webp');
  });

  it('rejects unsupported or missing file extensions', () => {
    expect(() => inferImageMimeType('refs/raw.bmp')).toThrow(/Unsupported reference image extension/i);
    expect(() => inferImageMimeType('refs/anim.gif')).toThrow(/Unsupported reference image extension/i);
    expect(() => inferImageMimeType('refs/notes.txt')).toThrow(/Unsupported reference image extension/i);
    expect(() => inferImageMimeType('refs/noext')).toThrow(/\(none\)/);
  });
});

describe('buildHeroStageRequest', () => {
  it('builds a text-to-image Interactions payload with 16:9 and 2K defaults when no refs provided', () => {
    const req = buildHeroStageRequest({
      prompt: '  Golden hour Vice City beachfront boulevard, cinematic 35mm film still.  ',
    });

    expect(req).toEqual({
      model: 'gemini-3-pro-image',
      input: [
        {
          type: 'text',
          text: 'Golden hour Vice City beachfront boulevard, cinematic 35mm film still.',
        },
      ],
      response_format: {
        type: 'image',
        aspect_ratio: '16:9',
        image_size: '2K',
      },
    });
    expect('previous_interaction_id' in req).toBe(false);
  });

  it('builds an unlabeled multi-image request with exact mime_type and base64 data blocks', () => {
    const req = buildHeroStageRequest({
      prompt: 'Jason and Lucia standing beside a matte-black muscle car at sunset.',
      references: [
        { data: 'QUFB', mimeType: 'image/png' },
        { data: 'QkJC', mimeType: 'image/jpeg' },
        { data: 'Q0ND', mimeType: 'image/webp' },
      ],
    });

    expect(req.input).toEqual([
      {
        type: 'text',
        text: 'Jason and Lucia standing beside a matte-black muscle car at sunset.',
      },
      { type: 'image', mime_type: 'image/png', data: 'QUFB' },
      { type: 'image', mime_type: 'image/jpeg', data: 'QkJC' },
      { type: 'image', mime_type: 'image/webp', data: 'Q0ND' },
    ]);
  });

  it('interleaves per-reference label text blocks before labeled images only', () => {
    const req = buildHeroStageRequest({
      prompt: 'Wide establishing two-shot inside the sunlit Ocean Beach motel room.',
      references: [
        { label: 'Jason close-up', data: 'SkFTT04=', mimeType: 'image/png' },
        { label: '  Lucia profile  ', data: 'TFVDSUE=', mimeType: 'image/jpeg' },
        { data: 'Uk9PTQ==', mimeType: 'image/webp' },
      ],
    });

    expect(req.input).toEqual([
      {
        type: 'text',
        text: 'Wide establishing two-shot inside the sunlit Ocean Beach motel room.',
      },
      { type: 'text', text: 'Reference [Jason close-up]:' },
      { type: 'image', mime_type: 'image/png', data: 'SkFTT04=' },
      { type: 'text', text: 'Reference [Lucia profile]:' },
      { type: 'image', mime_type: 'image/jpeg', data: 'TFVDSUE=' },
      { type: 'image', mime_type: 'image/webp', data: 'Uk9PTQ==' },
    ]);
  });

  it('supports gemini-nano-banana-2.1, custom aspectRatio/imageSize, and previous_interaction_id', () => {
    const req = buildHeroStageRequest({
      prompt: 'Tighten lighting on Jason jawline and keep Lucia jacket color identical.',
      model: FAST_HERO_IMAGE_MODEL,
      aspectRatio: '21:9',
      imageSize: '4K',
      previousInteractionId: '  int_prev_turn_42  ',
      references: [{ label: 'Jason', data: 'QUFB', mimeType: 'image/png' }],
    });

    expect(req.model).toBe('gemini-nano-banana-2.1');
    expect(req.previous_interaction_id).toBe('int_prev_turn_42');
    expect(req.response_format).toEqual({
      type: 'image',
      aspect_ratio: '21:9',
      image_size: '4K',
    });
  });

  it('allows exactly 14 reference images and strictly rejects 15 references', () => {
    const fourteenRefs: HeroStageReferenceBlock[] = Array.from({ length: 14 }, (_, idx) => ({
      data: Buffer.from(`ref-${idx}`).toString('base64'),
      mimeType: 'image/png',
    }));

    const okReq = buildHeroStageRequest({
      prompt: 'Crowd street scene with all 14 visual anchors.',
      references: fourteenRefs,
    });
    expect(okReq.input).toHaveLength(1 + 14);

    const fifteenRefs: HeroStageReferenceBlock[] = [
      ...fourteenRefs,
      { data: 'ZXh0cmE=', mimeType: 'image/jpeg' },
    ];
    expect(() =>
      buildHeroStageRequest({
        prompt: 'Too many refs.',
        references: fifteenRefs,
      }),
    ).toThrow(/Too many reference images \(15\).*14/);
  });

  it('rejects empty prompt, empty reference data, and invalid reference MIME types', () => {
    expect(() => buildHeroStageRequest({ prompt: '   ' })).toThrow(/non-empty string/i);
    expect(() =>
      buildHeroStageRequest({
        prompt: 'Valid prompt',
        references: [{ data: '   ', mimeType: 'image/png' }],
      }),
    ).toThrow(/non-empty base64 data/i);
    expect(() =>
      buildHeroStageRequest({
        prompt: 'Valid prompt',
        references: [{ data: 'QUFB', mimeType: 'image/gif' as 'image/png' }],
      }),
    ).toThrow(/Unsupported reference image MIME type/i);
  });
});

describe('extractImageBufferFromInteraction', () => {
  it('prefers interaction.output_image.data over steps fallback', () => {
    const primaryBytes = Buffer.from('primary-hero-image-bytes');
    const fallbackBytes = Buffer.from('fallback-step-bytes');
    const response: HeroImageInteractionResponseLike = {
      id: 'int_primary_1',
      status: 'completed',
      output_image: {
        type: 'image',
        mime_type: 'image/png',
        data: primaryBytes.toString('base64'),
      },
      steps: [
        {
          type: 'model_output',
          content: [
            {
              type: 'image',
              mime_type: 'image/png',
              data: fallbackBytes.toString('base64'),
            },
          ],
        },
      ],
    };

    const extracted = extractImageBufferFromInteraction(response);
    expect(extracted.equals(primaryBytes)).toBe(true);
  });

  it('falls back to scanning model_output steps and strips data URI prefixes', () => {
    const stepBytes = Buffer.from('step-model-output-image');
    const response: HeroImageInteractionResponseLike = {
      id: 'int_steps_2',
      status: 'completed',
      steps: [
        {
          type: 'user_input',
          content: [{ type: 'image', mime_type: 'image/png', data: Buffer.from('ignored').toString('base64') }],
        },
        {
          type: 'model_output',
          content: [
            { type: 'text', text: 'Staged hero frame.' },
            {
              type: 'image',
              mime_type: 'image/jpeg',
              data: `data:image/jpeg;base64,${stepBytes.toString('base64')}`,
            },
          ],
        },
      ],
    };

    const extracted = extractImageBufferFromInteraction(response);
    expect(extracted.equals(stepBytes)).toBe(true);
  });

  it('throws clear errors when response has no image data or decodes empty', () => {
    expect(() =>
      extractImageBufferFromInteraction({
        id: 'int_empty_1',
        status: 'completed',
        steps: [{ type: 'model_output', content: [{ type: 'text', text: 'No image here.' }] }],
      }),
    ).toThrow(/contained no image data/i);

    expect(() =>
      extractImageBufferFromInteraction({
        id: 'int_empty_2',
        output_image: { type: 'image', data: '====' },
      }),
    ).toThrow(/empty base64 image payload/i);
  });
});

describe('normalizeHeroImageToRgb24Png', () => {
  it('strips alpha from 32-bit RGBA PNG (colorType=6) into lossless 24-bit RGB PNG (colorType=2)', async () => {
    const rgbaFixture = await makeRgbaPngFixture(160, 90);
    expect(rgbaFixture.subarray(0, 8).equals(PNG_SIGNATURE)).toBe(true);
    expect(rgbaFixture[25]).toBe(6);

    const normalized = await normalizeHeroImageToRgb24Png(rgbaFixture);
    expect(normalized.colorType).toBe(2);
    expect(normalized.pngBytes[25]).toBe(2);
    expect(normalized.width).toBe(160);
    expect(normalized.height).toBe(90);
    expect(normalized.bytes).toBe(normalized.pngBytes.byteLength);

    const meta = await sharp(normalized.pngBytes).metadata();
    expect(meta.format).toBe('png');
    expect(meta.channels).toBe(3);
    expect(meta.hasAlpha).toBe(false);
  });

  it('normalizes JPEG and grayscale PNG inputs to colorType=2 and cover-crops to 1024x576', async () => {
    const jpegFixture = await makeJpegFixture(1200, 900);
    const fromJpeg = await normalizeHeroImageToRgb24Png(jpegFixture, {
      targetWidth: 1024,
      targetHeight: 576,
    });
    expect(fromJpeg.width).toBe(1024);
    expect(fromJpeg.height).toBe(576);
    expect(fromJpeg.colorType).toBe(2);
    expect(fromJpeg.pngBytes[25]).toBe(2);

    const grayFixture = await makeGrayscalePngFixture(64, 64);
    expect(grayFixture[25]).toBe(0);
    const fromGray = await normalizeHeroImageToRgb24Png(grayFixture, {
      targetWidth: 128,
      targetHeight: 72,
    });
    expect(fromGray.width).toBe(128);
    expect(fromGray.height).toBe(72);
    expect(fromGray.colorType).toBe(2);
    expect(fromGray.pngBytes[25]).toBe(2);
  });

  it('rejects invalid resize dimensions, compressionLevel, or empty input buffers', async () => {
    const png = await makeRgbaPngFixture(16, 16);
    await expect(normalizeHeroImageToRgb24Png(Buffer.alloc(0))).rejects.toThrow(/empty image buffer/i);
    await expect(normalizeHeroImageToRgb24Png(png, { targetWidth: 0 })).rejects.toThrow(RangeError);
    await expect(normalizeHeroImageToRgb24Png(png, { targetHeight: -576 })).rejects.toThrow(RangeError);
    await expect(normalizeHeroImageToRgb24Png(png, { compressionLevel: 10 })).rejects.toThrow(RangeError);
  });
});

describe('stageHeroFrame — end-to-end with DI mock clients and real sharp fixtures', () => {
  it('loads disk & in-memory refs, calls DI client, cover-crops RGBA output to 1024x576 24-bit RGB PNG on disk', async () => {
    const tmpDir = createTempDir();
    const jasonRefPath = path.join(tmpDir, 'refs', 'jason.png');
    const luciaRefPath = path.join(tmpDir, 'refs', 'lucia.jpg');
    const roomRefPath = path.join(tmpDir, 'refs', 'motel.webp');
    fs.mkdirSync(path.dirname(jasonRefPath), { recursive: true });

    const jasonBytes = await makeRgbaPngFixture(48, 48, { r: 190, g: 140, b: 110, alpha: 1 });
    const luciaBytes = await makeJpegFixture(48, 48, { r: 170, g: 120, b: 95 });
    const roomBytes = await makeWebpFixture(64, 36, { r: 240, g: 175, b: 90 });
    const inMemoryCarBytes = await makeRgbaPngFixture(64, 36, { r: 20, g: 20, b: 25, alpha: 1 });

    fs.writeFileSync(jasonRefPath, jasonBytes);
    fs.writeFileSync(luciaRefPath, luciaBytes);
    fs.writeFileSync(roomRefPath, roomBytes);

    // Mock Gemini returning a 1536x1024 32-bit RGBA PNG (colorType=6)
    const modelReturnedRgbaPng = await makeRgbaPngFixture(1536, 1024, {
      r: 255,
      g: 120,
      b: 75,
      alpha: 0.9,
    });
    expect(modelReturnedRgbaPng[25]).toBe(6);

    const capturedRequests: HeroStageInteractionRequest[] = [];
    const mockClient: HeroImageClient = {
      interactions: {
        create: vi.fn(async (params: HeroStageInteractionRequest) => {
          capturedRequests.push(params);
          return {
            id: 'int_hero_stage_001',
            status: 'completed',
            output_image: {
              type: 'image',
              mime_type: 'image/png',
              data: modelReturnedRgbaPng.toString('base64'),
            },
          };
        }),
      },
    };

    const outPath = path.join(tmpDir, 'nested', 'shots', 'shot01_hero.png');
    const result = await stageHeroFrame({
      prompt: 'Jason and Lucia inside the Ocean Beach motel looking out toward the muscle car.',
      outPath,
      references: [
        { path: jasonRefPath, label: 'Jason close-up' },
        { path: luciaRefPath, label: 'Lucia portrait' },
        roomRefPath,
        { label: 'Muscle car', data: inMemoryCarBytes, mimeType: 'image/png' },
      ],
      targetWidth: 1024,
      targetHeight: 576,
      client: mockClient,
    });

    expect(capturedRequests).toHaveLength(1);
    const req = capturedRequests[0];
    expect(req.model).toBe('gemini-3-pro-image');
    expect(req.response_format).toEqual({
      type: 'image',
      aspect_ratio: '16:9',
      image_size: '2K',
    });
    // prompt + (label+img) for Jason + (label+img) for Lucia + img for room + (label+img) for car = 8 blocks
    expect(req.input).toHaveLength(8);
    expect(req.input[1]).toEqual({ type: 'text', text: 'Reference [Jason close-up]:' });
    expect(req.input[2]).toEqual({
      type: 'image',
      mime_type: 'image/png',
      data: jasonBytes.toString('base64'),
    });
    expect(req.input[3]).toEqual({ type: 'text', text: 'Reference [Lucia portrait]:' });
    expect(req.input[4]).toEqual({
      type: 'image',
      mime_type: 'image/jpeg',
      data: luciaBytes.toString('base64'),
    });
    expect(req.input[5]).toEqual({
      type: 'image',
      mime_type: 'image/webp',
      data: roomBytes.toString('base64'),
    });
    expect(req.input[6]).toEqual({ type: 'text', text: 'Reference [Muscle car]:' });
    expect(req.input[7]).toEqual({
      type: 'image',
      mime_type: 'image/png',
      data: inMemoryCarBytes.toString('base64'),
    });

    expect(result).toEqual({
      outPath: path.resolve(outPath),
      interactionId: 'int_hero_stage_001',
      model: 'gemini-3-pro-image',
      width: 1024,
      height: 576,
      bytes: fs.statSync(outPath).size,
      colorType: 2,
      referenceCount: 4,
    });

    const writtenPng = fs.readFileSync(outPath);
    expect(writtenPng.subarray(0, 8).equals(PNG_SIGNATURE)).toBe(true);
    expect(writtenPng[25]).toBe(2);
    const meta = await sharp(writtenPng).metadata();
    expect(meta.width).toBe(1024);
    expect(meta.height).toBe(576);
    expect(meta.channels).toBe(3);
    expect(meta.hasAlpha).toBe(false);
  });

  it('handles JPEG response via steps fallback, preserves native size, and supports multi-turn nano-banana-2.1 via clientFactory', async () => {
    const tmpDir = createTempDir();
    const modelReturnedJpeg = await makeJpegFixture(320, 180, { r: 45, g: 195, b: 180 });
    const receivedApiKeys: string[] = [];
    let capturedRequest: HeroStageInteractionRequest | undefined;

    const outPath = path.join(tmpDir, 'refined_hero.png');
    const result = await stageHeroFrame({
      prompt: 'Shift camera 10 degrees left and increase sunset rim light on both faces.',
      model: FAST_HERO_IMAGE_MODEL,
      previousInteractionId: 'int_hero_stage_001',
      aspectRatio: '16:9',
      imageSize: '1K',
      outPath,
      apiKey: 'AIzaSy-DI-MOCK-KEY-0001',
      clientFactory: (apiKey) => {
        receivedApiKeys.push(apiKey);
        return {
          interactions: {
            create: async (params) => {
              capturedRequest = params;
              return {
                id: 'int_hero_stage_002',
                status: 'completed',
                steps: [
                  {
                    type: 'model_output',
                    content: [
                      {
                        type: 'image',
                        mime_type: 'image/jpeg',
                        data: modelReturnedJpeg.toString('base64'),
                      },
                    ],
                  },
                ],
              };
            },
          },
        };
      },
    });

    expect(receivedApiKeys).toEqual(['AIzaSy-DI-MOCK-KEY-0001']);
    expect(capturedRequest?.model).toBe('gemini-nano-banana-2.1');
    expect(capturedRequest?.previous_interaction_id).toBe('int_hero_stage_001');
    expect(capturedRequest?.response_format).toEqual({
      type: 'image',
      aspect_ratio: '16:9',
      image_size: '1K',
    });

    expect(result.interactionId).toBe('int_hero_stage_002');
    expect(result.model).toBe('gemini-nano-banana-2.1');
    expect(result.width).toBe(320);
    expect(result.height).toBe(180);
    expect(result.colorType).toBe(2);
    expect(result.referenceCount).toBe(0);

    const writtenPng = fs.readFileSync(outPath);
    expect(writtenPng.subarray(0, 8).equals(PNG_SIGNATURE)).toBe(true);
    expect(writtenPng[25]).toBe(2);
  });

  it('redacts API key secrets when the client throws an error containing the key', async () => {
    const tmpDir = createTempDir();
    const secretKey = 'AIzaSy-SUPER-SECRET-TEST-KEY-987654321';
    const outPath = path.join(tmpDir, 'should_not_exist.png');

    const failingClient: HeroImageClient = {
      interactions: {
        create: async () => {
          throw new Error(
            `POST https://generativelanguage.googleapis.com/v1beta/interactions?key=${secretKey} failed with 403 for ${secretKey}`,
          );
        },
      },
    };

    let caughtError: unknown;
    try {
      await stageHeroFrame({
        prompt: 'Neon alleyway establishing shot.',
        outPath,
        env: { GEMINI_API_KEY: secretKey },
        client: failingClient,
      });
    } catch (err) {
      caughtError = err;
    }

    expect(caughtError).toBeInstanceOf(Error);
    const message = (caughtError as Error).message;
    expect(message).toContain('[REDACTED]');
    expect(message).not.toContain(secretKey);
    expect(fs.existsSync(outPath)).toBe(false);
  });

  it('fails fast on missing reference files, >14 references, empty outPath, or pre-aborted AbortSignal without calling client', async () => {
    const tmpDir = createTempDir();
    const spyCreate = vi.fn();
    const mockClient: HeroImageClient = {
      interactions: { create: spyCreate },
    };

    await expect(
      stageHeroFrame({
        prompt: 'Test missing ref',
        outPath: path.join(tmpDir, 'out.png'),
        references: [path.join(tmpDir, 'does-not-exist.png')],
        client: mockClient,
      }),
    ).rejects.toThrow(/Reference image file not found/i);

    const fifteenInMemory = Array.from({ length: 15 }, (_, idx) => ({
      data: Buffer.from(`img-${idx}`),
      mimeType: 'image/png' as const,
    }));
    await expect(
      stageHeroFrame({
        prompt: 'Test too many refs',
        outPath: path.join(tmpDir, 'out.png'),
        references: fifteenInMemory,
        client: mockClient,
      }),
    ).rejects.toThrow(/Too many reference images \(15\)/);

    await expect(
      stageHeroFrame({
        prompt: 'Test empty outPath',
        outPath: '   ',
        client: mockClient,
      }),
    ).rejects.toThrow(/non-empty outPath/i);

    const controller = new AbortController();
    controller.abort();
    await expect(
      stageHeroFrame({
        prompt: 'Test aborted',
        outPath: path.join(tmpDir, 'aborted.png'),
        client: mockClient,
        signal: controller.signal,
      }),
    ).rejects.toThrow(/aborted/i);

    expect(spyCreate).not.toHaveBeenCalled();
  });

  it('requires a Gemini API key when no DI client/clientFactory is provided and supports Uint8Array in-memory refs', async () => {
    const tmpDir = createTempDir();
    const outPath = path.join(tmpDir, 'missing_key.png');

    await expect(
      stageHeroFrame({
        prompt: 'Stage without API key',
        outPath,
        env: {},
        envFilePath: path.join(tmpDir, 'nonexistent.env'),
        configPath: path.join(tmpDir, 'nonexistent.json'),
      }),
    ).rejects.toThrow(/Gemini API key not found/i);

    // Also verify a sliced Uint8Array view encodes only its own slice bytes
    const pngBytes = await makeRgbaPngFixture(32, 32);
    const padded = new Uint8Array(pngBytes.byteLength + 8);
    padded.set(pngBytes, 4);
    const slicedView = padded.subarray(4, 4 + pngBytes.byteLength);

    let capturedData = '';
    const okOutPath = path.join(tmpDir, 'uint8_ref.png');
    const result = await stageHeroFrame({
      prompt: 'Stage with sliced Uint8Array reference',
      outPath: okOutPath,
      references: [{ label: 'Sliced ref', data: slicedView, mimeType: 'image/png' }],
      client: {
        interactions: {
          create: async (params) => {
            const imgBlock = params.input[2];
            if (imgBlock.type === 'image') {
              capturedData = imgBlock.data;
            }
            return {
              id: 'int_uint8_1',
              output_image: { type: 'image', mime_type: 'image/png', data: pngBytes.toString('base64') },
            };
          },
        },
      },
    });

    expect(capturedData).toBe(pngBytes.toString('base64'));
    expect(result.referenceCount).toBe(1);
    expect(result.colorType).toBe(2);
  });

  it('constructs a DI-compatible default GoogleGenAI client wrapper and rejects empty API keys', () => {
    const client = createDefaultHeroImageClient('AIzaSy-OFFLINE-CONSTRUCTOR-CHECK');
    expect(typeof client.interactions.create).toBe('function');
    expect(() => createDefaultHeroImageClient('   ')).toThrow(/non-empty Gemini API key/i);
  });
});
