import { describe, expect, it } from 'vitest';
import { isValidVideoGenDimension, isValidWanFrameCount } from '../../src/core/schema.js';
import type { VideoGenConfig } from '../../src/core/types.js';
import {
  buildWan22I2vWorkflow,
  buildWan22S2vWorkflow,
  buildWan22T2vWorkflow,
  buildWan22Workflow,
  DEFAULT_NEGATIVE_PROMPT,
  getVideoGenPromptPreset,
  listVideoGenPromptPresets,
  VIDEOGEN_PROMPT_PRESETS,
  WAN22_MODEL_FILENAMES,
  type ComfyWorkflowNode,
} from '../../src/videogen/index.js';

const STOCK_COMFY_NODES = new Set([
  'CLIPLoader',
  'CLIPTextEncode',
  'VAELoader',
  'UNETLoader',
  'LoraLoaderModelOnly',
  'ModelSamplingSD3',
  'EmptyHunyuanLatentVideo',
  'LoadImage',
  'WanImageToVideo',
  'WanFirstLastFrameToVideo',
  'AudioEncoderLoader',
  'LoadAudio',
  'AudioEncoderEncode',
  'WanSoundImageToVideo',
  'KSampler',
  'KSamplerAdvanced',
  'VAEDecodeTiled',
  'VAEDecode',
  'SaveImage',
]);

function findNodesByClass(
  workflow: Record<string, ComfyWorkflowNode>,
  classType: string,
): Array<[string, ComfyWorkflowNode]> {
  return Object.entries(workflow).filter(([, node]) => node.class_type === classType);
}

function makeBaseT2vConfig(overrides: Partial<VideoGenConfig> = {}): VideoGenConfig {
  return {
    mode: 't2v',
    prompt: 'High-speed magenta widebody supercar racing down Ocean Drive in Miami at twilight.',
    width: 832,
    height: 480,
    frames: 49,
    seed: 1337,
    ...overrides,
  };
}

function makeBaseI2vConfig(overrides: Partial<VideoGenConfig> = {}): VideoGenConfig {
  return {
    mode: 'i2v',
    prompt: 'Smooth cinematic chase camera accelerating away from the beachfront hotel.',
    inputImage: 'assets/hero_still.png',
    width: 832,
    height: 480,
    frames: 49,
    seed: 2026,
    ...overrides,
  };
}

describe('DEFAULT_NEGATIVE_PROMPT & VIDEOGEN_PROMPT_PRESETS', () => {
  it('defines a non-empty negative prompt suppressing blur, artifacts, and static frames', () => {
    expect(DEFAULT_NEGATIVE_PROMPT.length).toBeGreaterThan(30);
    expect(DEFAULT_NEGATIVE_PROMPT.toLowerCase()).toContain('blurry');
    expect(DEFAULT_NEGATIVE_PROMPT.toLowerCase()).toContain('static');
    expect(DEFAULT_NEGATIVE_PROMPT.toLowerCase()).toContain('artifacts');
  });

  it('provides all 6 curated GTA 6 and cross-genre presets with valid geometry & frame counts', () => {
    const requiredIds = [
      'gta-ocean-drive-chase',
      'gta-causeway-pursuit',
      'gta-sunset-cruise',
      'cinema-noir-rain',
      'anime-rooftop-duel',
      'cyberpunk-neon-run',
    ] as const;

    expect(Object.keys(VIDEOGEN_PROMPT_PRESETS).sort()).toEqual([...requiredIds].sort());
    expect(listVideoGenPromptPresets()).toHaveLength(6);

    for (const id of requiredIds) {
      const preset = getVideoGenPromptPreset(id);
      expect(preset).toBeDefined();
      expect(preset!.id).toBe(id);
      expect(preset!.prompt.trim().length).toBeGreaterThan(40);
      expect(preset!.negativePrompt.trim().length).toBeGreaterThan(10);
      expect(isValidVideoGenDimension(preset!.defaultWidth)).toBe(true);
      expect(isValidVideoGenDimension(preset!.defaultHeight)).toBe(true);
      expect(isValidWanFrameCount(preset!.defaultFrames)).toBe(true);
      expect(preset!.defaultFps).toBeGreaterThan(0);
    }

    expect(getVideoGenPromptPreset('gta-ocean-drive-chase')?.theme).toBe('gta-vice');
    expect(getVideoGenPromptPreset('cinema-noir-rain')?.theme).toBe('cinema-clean');
    expect(getVideoGenPromptPreset('anime-rooftop-duel')?.theme).toBe('anime-action');
    expect(getVideoGenPromptPreset('cyberpunk-neon-run')?.theme).toBe('cyberpunk-hud');
    expect(getVideoGenPromptPreset('does-not-exist')).toBeUndefined();
  });
});

describe('buildWan22T2vWorkflow', () => {
  it('wires default 4-step LightX2V LoRA dual-expert T2V graph with zero custom nodes', () => {
    const built = buildWan22T2vWorkflow({
      config: makeBaseT2vConfig(),
      filenamePrefix: 'vice_chase_shot01',
    });

    expect(built.mode).toBe('t2v');
    expect(built.width).toBe(832);
    expect(built.height).toBe(480);
    expect(built.frames).toBe(49);
    expect(built.steps).toBe(4);
    expect(built.splitStep).toBe(2);
    expect(built.cfg).toBe(1.0);
    expect(built.shift).toBe(5.0);
    expect(built.seed).toBe(1337);
    expect(built.useLightningLora).toBe(true);
    expect(built.tiledVae).toBe(true);

    // Every node must be a stock ComfyUI built-in node (zero custom nodes)
    for (const [, node] of Object.entries(built.workflow)) {
      expect(STOCK_COMFY_NODES.has(node.class_type)).toBe(true);
    }

    // CLIPLoader + positive/negative CLIPTextEncode
    const clipLoaders = findNodesByClass(built.workflow, 'CLIPLoader');
    expect(clipLoaders).toHaveLength(1);
    const [clipId, clipNode] = clipLoaders[0];
    expect(clipNode.inputs).toEqual({
      clip_name: WAN22_MODEL_FILENAMES.textEncoder,
      type: 'wan',
      device: 'default',
    });

    const textEncoders = findNodesByClass(built.workflow, 'CLIPTextEncode');
    expect(textEncoders).toHaveLength(2);
    const [posId, posNode] = textEncoders[0];
    const [negId, negNode] = textEncoders[1];
    expect(posNode.inputs).toEqual({
      text: makeBaseT2vConfig().prompt,
      clip: [clipId, 0],
    });
    expect(negNode.inputs).toEqual({
      text: DEFAULT_NEGATIVE_PROMPT,
      clip: [clipId, 0],
    });

    // VAELoader
    const vaeLoaders = findNodesByClass(built.workflow, 'VAELoader');
    expect(vaeLoaders).toHaveLength(1);
    const [vaeId, vaeNode] = vaeLoaders[0];
    expect(vaeNode.inputs).toEqual({ vae_name: WAN22_MODEL_FILENAMES.vae });

    // Dual UNETLoader (high_noise + low_noise, weight_dtype='default')
    const unetLoaders = findNodesByClass(built.workflow, 'UNETLoader');
    expect(unetLoaders).toHaveLength(2);
    const [highUnetId, highUnet] = unetLoaders[0];
    const [lowUnetId, lowUnet] = unetLoaders[1];
    expect(highUnet.inputs).toEqual({
      unet_name: WAN22_MODEL_FILENAMES.t2vHighNoise,
      weight_dtype: 'default',
    });
    expect(lowUnet.inputs).toEqual({
      unet_name: WAN22_MODEL_FILENAMES.t2vLowNoise,
      weight_dtype: 'default',
    });

    // Dual LoraLoaderModelOnly (strength_model=1.0)
    const loras = findNodesByClass(built.workflow, 'LoraLoaderModelOnly');
    expect(loras).toHaveLength(2);
    const [highLoraId, highLora] = loras[0];
    const [lowLoraId, lowLora] = loras[1];
    expect(highLora.inputs).toEqual({
      model: [highUnetId, 0],
      lora_name: WAN22_MODEL_FILENAMES.t2vLoraHighNoise,
      strength_model: 1.0,
    });
    expect(lowLora.inputs).toEqual({
      model: [lowUnetId, 0],
      lora_name: WAN22_MODEL_FILENAMES.t2vLoraLowNoise,
      strength_model: 1.0,
    });

    // Dual ModelSamplingSD3 (shift=5.0)
    const samplings = findNodesByClass(built.workflow, 'ModelSamplingSD3');
    expect(samplings).toHaveLength(2);
    const [highSamplingId, highSampling] = samplings[0];
    const [lowSamplingId, lowSampling] = samplings[1];
    expect(highSampling.inputs).toEqual({ model: [highLoraId, 0], shift: 5.0 });
    expect(lowSampling.inputs).toEqual({ model: [lowLoraId, 0], shift: 5.0 });

    // EmptyHunyuanLatentVideo (no LoadImage or WanImageToVideo)
    expect(findNodesByClass(built.workflow, 'LoadImage')).toHaveLength(0);
    expect(findNodesByClass(built.workflow, 'WanImageToVideo')).toHaveLength(0);
    const latents = findNodesByClass(built.workflow, 'EmptyHunyuanLatentVideo');
    expect(latents).toHaveLength(1);
    const [latentId, latentNode] = latents[0];
    expect(latentNode.inputs).toEqual({
      width: 832,
      height: 480,
      length: 49,
      batch_size: 1,
    });

    // Dual KSamplerAdvanced: 0->2 (add_noise enable, leftover enable) -> 2->10000 (disable, disable)
    const samplers = findNodesByClass(built.workflow, 'KSamplerAdvanced');
    expect(samplers).toHaveLength(2);
    const [highSamplerId, highSampler] = samplers[0];
    const [lowSamplerId, lowSampler] = samplers[1];
    expect(highSampler.inputs).toEqual({
      model: [highSamplingId, 0],
      add_noise: 'enable',
      noise_seed: 1337,
      steps: 4,
      cfg: 1.0,
      sampler_name: 'euler',
      scheduler: 'simple',
      positive: [posId, 0],
      negative: [negId, 0],
      latent_image: [latentId, 0],
      start_at_step: 0,
      end_at_step: 2,
      return_with_leftover_noise: 'enable',
    });
    expect(lowSampler.inputs).toEqual({
      model: [lowSamplingId, 0],
      add_noise: 'disable',
      noise_seed: 1337,
      steps: 4,
      cfg: 1.0,
      sampler_name: 'euler',
      scheduler: 'simple',
      positive: [posId, 0],
      negative: [negId, 0],
      latent_image: [highSamplerId, 0],
      start_at_step: 2,
      end_at_step: 10000,
      return_with_leftover_noise: 'disable',
    });

    // VAEDecodeTiled (defaults: 256/64/128/8) -> SaveImage
    expect(findNodesByClass(built.workflow, 'VAEDecode')).toHaveLength(0);
    const tiledDecoders = findNodesByClass(built.workflow, 'VAEDecodeTiled');
    expect(tiledDecoders).toHaveLength(1);
    const [decodeId, decodeNode] = tiledDecoders[0];
    expect(decodeNode.inputs).toEqual({
      samples: [lowSamplerId, 0],
      vae: [vaeId, 0],
      tile_size: 256,
      overlap: 64,
      temporal_size: 128,
      temporal_overlap: 8,
    });

    const saves = findNodesByClass(built.workflow, 'SaveImage');
    expect(saves).toHaveLength(1);
    const [saveId, saveNode] = saves[0];
    expect(saveId).toBe(built.saveNodeId);
    expect(saveNode.inputs).toEqual({
      images: [decodeId, 0],
      filename_prefix: 'vice_chase_shot01',
    });
  });

  it('builds 20-step non-LoRA graph with shift=8.0, cfg=3.5, split 0->10 and 10->10000', () => {
    const built = buildWan22T2vWorkflow({
      config: makeBaseT2vConfig({ useLightningLora: false }),
    });

    expect(built.useLightningLora).toBe(false);
    expect(built.steps).toBe(20);
    expect(built.splitStep).toBe(10);
    expect(built.cfg).toBe(3.5);
    expect(built.shift).toBe(8.0);

    // Zero LoraLoaderModelOnly nodes
    expect(findNodesByClass(built.workflow, 'LoraLoaderModelOnly')).toHaveLength(0);

    // UNETLoaders connect directly to ModelSamplingSD3 with shift=8.0
    const unetLoaders = findNodesByClass(built.workflow, 'UNETLoader');
    const samplings = findNodesByClass(built.workflow, 'ModelSamplingSD3');
    expect(samplings[0][1].inputs).toEqual({ model: [unetLoaders[0][0], 0], shift: 8.0 });
    expect(samplings[1][1].inputs).toEqual({ model: [unetLoaders[1][0], 0], shift: 8.0 });

    const samplers = findNodesByClass(built.workflow, 'KSamplerAdvanced');
    expect(samplers[0][1].inputs.steps).toBe(20);
    expect(samplers[0][1].inputs.cfg).toBe(3.5);
    expect(samplers[0][1].inputs.start_at_step).toBe(0);
    expect(samplers[0][1].inputs.end_at_step).toBe(10);
    expect(samplers[1][1].inputs.steps).toBe(20);
    expect(samplers[1][1].inputs.cfg).toBe(3.5);
    expect(samplers[1][1].inputs.start_at_step).toBe(10);
    expect(samplers[1][1].inputs.end_at_step).toBe(10000);
  });

  it('switches to untiled VAEDecode when tiledVae is explicitly false', () => {
    const built = buildWan22T2vWorkflow({
      config: makeBaseT2vConfig({ tiledVae: false }),
    });

    expect(built.tiledVae).toBe(false);
    expect(findNodesByClass(built.workflow, 'VAEDecodeTiled')).toHaveLength(0);
    const decoders = findNodesByClass(built.workflow, 'VAEDecode');
    expect(decoders).toHaveLength(1);
    const [decodeId, decodeNode] = decoders[0];
    const [, vaeId] = [null, findNodesByClass(built.workflow, 'VAELoader')[0][0]];
    const lowSamplerId = findNodesByClass(built.workflow, 'KSamplerAdvanced')[1][0];
    expect(decodeNode.inputs).toEqual({
      samples: [lowSamplerId, 0],
      vae: [vaeId, 0],
    });
    expect(built.workflow[built.saveNodeId].inputs.images).toEqual([decodeId, 0]);
  });

  it('snaps non-4k+1 frame counts via normalizeWanFrameCount and honors custom steps/cfg/shift', () => {
    const built50 = buildWan22T2vWorkflow({
      config: makeBaseT2vConfig({ frames: 50, steps: 6, cfg: 1.5, shift: 6.5 }),
    });
    expect(built50.frames).toBe(49);
    expect(built50.splitStep).toBe(3);
    expect(built50.cfg).toBe(1.5);
    expect(built50.shift).toBe(6.5);
    expect(findNodesByClass(built50.workflow, 'EmptyHunyuanLatentVideo')[0][1].inputs.length).toBe(
      49,
    );

    const built80 = buildWan22T2vWorkflow({
      config: makeBaseT2vConfig({ frames: 80 }),
    });
    expect(built80.frames).toBe(81);

    const builtSmall = buildWan22T2vWorkflow({
      config: makeBaseT2vConfig({ frames: 3 }),
    });
    expect(builtSmall.frames).toBe(5);
  });

  it('validates mod-16 dimensions in [256, 2048], non-empty prompt, and steps >= 2', () => {
    expect(() =>
      buildWan22T2vWorkflow({ config: makeBaseT2vConfig({ width: 830 }) }),
    ).toThrow(RangeError);
    expect(() =>
      buildWan22T2vWorkflow({ config: makeBaseT2vConfig({ height: 479 }) }),
    ).toThrow(RangeError);
    expect(() =>
      buildWan22T2vWorkflow({ config: makeBaseT2vConfig({ width: 128 }) }),
    ).toThrow(RangeError);
    expect(() =>
      buildWan22T2vWorkflow({ config: makeBaseT2vConfig({ height: 2064 }) }),
    ).toThrow(RangeError);
    expect(() =>
      buildWan22T2vWorkflow({ config: makeBaseT2vConfig({ frames: 0 }) }),
    ).toThrow(RangeError);
    expect(() =>
      buildWan22T2vWorkflow({ config: makeBaseT2vConfig({ prompt: '   ' }) }),
    ).toThrow(/prompt/i);
    expect(() =>
      buildWan22T2vWorkflow({ config: makeBaseT2vConfig({ steps: 1 }) }),
    ).toThrow(RangeError);
  });
});

describe('buildWan22I2vWorkflow & buildWan22Workflow dispatcher', () => {
  it('wires I2V models, LoadImage, and WanImageToVideo outputs (0=pos, 1=neg, 2=latent) into dual samplers', () => {
    const built = buildWan22I2vWorkflow({
      config: makeBaseI2vConfig({ frames: 80 }),
      uploadedImageName: 'uploaded_hero_still.png',
      filenamePrefix: 'vice_i2v_clip',
    });

    expect(built.mode).toBe('i2v');
    expect(built.frames).toBe(81);

    for (const [, node] of Object.entries(built.workflow)) {
      expect(STOCK_COMFY_NODES.has(node.class_type)).toBe(true);
    }

    // Uses I2V UNETs & v1 LoRAs
    const unetLoaders = findNodesByClass(built.workflow, 'UNETLoader');
    expect(unetLoaders[0][1].inputs.unet_name).toBe(WAN22_MODEL_FILENAMES.i2vHighNoise);
    expect(unetLoaders[1][1].inputs.unet_name).toBe(WAN22_MODEL_FILENAMES.i2vLowNoise);

    const loras = findNodesByClass(built.workflow, 'LoraLoaderModelOnly');
    expect(loras[0][1].inputs.lora_name).toBe(WAN22_MODEL_FILENAMES.i2vLoraHighNoise);
    expect(loras[1][1].inputs.lora_name).toBe(WAN22_MODEL_FILENAMES.i2vLoraLowNoise);

    // Uses LoadImage + WanImageToVideo instead of EmptyHunyuanLatentVideo
    expect(findNodesByClass(built.workflow, 'EmptyHunyuanLatentVideo')).toHaveLength(0);
    const loadImages = findNodesByClass(built.workflow, 'LoadImage');
    expect(loadImages).toHaveLength(1);
    const [loadImgId, loadImgNode] = loadImages[0];
    expect(loadImgNode.inputs).toEqual({ image: 'uploaded_hero_still.png' });

    const textEncoders = findNodesByClass(built.workflow, 'CLIPTextEncode');
    const vaeId = findNodesByClass(built.workflow, 'VAELoader')[0][0];

    const i2vNodes = findNodesByClass(built.workflow, 'WanImageToVideo');
    expect(i2vNodes).toHaveLength(1);
    const [i2vId, i2vNode] = i2vNodes[0];
    expect(i2vNode.inputs).toEqual({
      positive: [textEncoders[0][0], 0],
      negative: [textEncoders[1][0], 0],
      vae: [vaeId, 0],
      width: 832,
      height: 480,
      length: 81,
      batch_size: 1,
      start_image: [loadImgId, 0],
    });

    // Both KSamplerAdvanced nodes consume WanImageToVideo's conditioned positive/negative,
    // and high-noise consumes latent slot 2.
    const samplers = findNodesByClass(built.workflow, 'KSamplerAdvanced');
    expect(samplers[0][1].inputs.positive).toEqual([i2vId, 0]);
    expect(samplers[0][1].inputs.negative).toEqual([i2vId, 1]);
    expect(samplers[0][1].inputs.latent_image).toEqual([i2vId, 2]);
    expect(samplers[1][1].inputs.positive).toEqual([i2vId, 0]);
    expect(samplers[1][1].inputs.negative).toEqual([i2vId, 1]);
    expect(samplers[1][1].inputs.latent_image).toEqual([samplers[0][0], 0]);
  });

  it('throws a clear error when I2V image is missing or empty', () => {
    expect(() =>
      buildWan22I2vWorkflow({
        config: makeBaseI2vConfig({ inputImage: undefined }),
      }),
    ).toThrow(/uploadedImageName|inputImage/i);

    expect(() =>
      buildWan22I2vWorkflow({
        config: makeBaseI2vConfig(),
        uploadedImageName: '   ',
      }),
    ).toThrow(/uploadedImageName|inputImage/i);
  });

  it('supports I2V with useLightningLora=false, tiledVae=false, and explicit empty negativePrompt', () => {
    const built = buildWan22I2vWorkflow({
      config: makeBaseI2vConfig({
        useLightningLora: false,
        tiledVae: false,
        negativePrompt: '',
      }),
      uploadedImageName: 'start_frame.png',
    });

    expect(built.steps).toBe(20);
    expect(built.splitStep).toBe(10);
    expect(built.cfg).toBe(3.5);
    expect(built.shift).toBe(8.0);
    expect(findNodesByClass(built.workflow, 'LoraLoaderModelOnly')).toHaveLength(0);
    expect(findNodesByClass(built.workflow, 'VAEDecodeTiled')).toHaveLength(0);
    expect(findNodesByClass(built.workflow, 'VAEDecode')).toHaveLength(1);
    const textEncoders = findNodesByClass(built.workflow, 'CLIPTextEncode');
    expect(textEncoders[1][1].inputs.text).toBe('');
  });

  it('dispatches cleanly through buildWan22Workflow based on config.mode', () => {
    const t2v = buildWan22Workflow({ config: makeBaseT2vConfig() });
    expect(t2v.mode).toBe('t2v');
    expect(findNodesByClass(t2v.workflow, 'EmptyHunyuanLatentVideo')).toHaveLength(1);

    const i2v = buildWan22Workflow({
      config: makeBaseI2vConfig(),
      uploadedImageName: 'start.png',
    });
    expect(i2v.mode).toBe('i2v');
    expect(findNodesByClass(i2v.workflow, 'WanImageToVideo')).toHaveLength(1);

    const s2v = buildWan22Workflow({
      config: {
        mode: 's2v',
        prompt: 'Character delivers dialogue in warm sunset light.',
        inputImage: 'assets/hero.png',
        inputAudio: 'audio/voiceovers/line_01.wav',
        width: 832,
        height: 480,
        frames: 81,
        seed: 77,
      },
      uploadedImageName: 'uploaded_hero.png',
      uploadedAudioName: 'uploaded_line_01.wav',
    });
    expect(s2v.mode).toBe('s2v');
    expect(findNodesByClass(s2v.workflow, 'WanSoundImageToVideo')).toHaveLength(1);
  });
});

describe('buildWan22S2vWorkflow', () => {
  function makeBaseS2vConfig(overrides: Partial<VideoGenConfig> = {}): VideoGenConfig {
    return {
      mode: 's2v',
      prompt: 'Natural conversational dialogue performance with realistic lip and brow motion.',
      inputImage: 'assets/hero_close.png',
      inputAudio: 'audio/voiceovers/line_01.wav',
      width: 832,
      height: 480,
      frames: 81,
      seed: 404,
      ...overrides,
    };
  }

  it('wires stock ComfyUI 0.46.0 4-step LightX2V LoRA S2V graph with zero custom nodes and no audio_scale', () => {
    const built = buildWan22S2vWorkflow({
      config: makeBaseS2vConfig(),
      uploadedImageName: 'hero_uploaded.png',
      uploadedAudioName: 'dialogue_uploaded.wav',
      filenamePrefix: 'dialogue_s2v_01',
    });

    expect(built.mode).toBe('s2v');
    expect(built.width).toBe(832);
    expect(built.height).toBe(480);
    expect(built.frames).toBe(81);
    expect(built.steps).toBe(4);
    expect(built.cfg).toBe(1.0);
    expect(built.shift).toBe(5.0);
    expect(built.seed).toBe(404);
    expect(built.useLightningLora).toBe(true);
    expect(built.tiledVae).toBe(true);

    for (const [, node] of Object.entries(built.workflow)) {
      expect(STOCK_COMFY_NODES.has(node.class_type)).toBe(true);
    }

    // Single S2V UNETLoader
    const unetLoaders = findNodesByClass(built.workflow, 'UNETLoader');
    expect(unetLoaders).toHaveLength(1);
    const [unetId, unetNode] = unetLoaders[0];
    expect(unetNode.inputs).toEqual({
      unet_name: WAN22_MODEL_FILENAMES.s2vModel,
      weight_dtype: 'default',
    });

    // Optional 4-step LoRA reuses t2v_lora_high_noise
    const loras = findNodesByClass(built.workflow, 'LoraLoaderModelOnly');
    expect(loras).toHaveLength(1);
    const [loraId, loraNode] = loras[0];
    expect(loraNode.inputs).toEqual({
      model: [unetId, 0],
      lora_name: WAN22_MODEL_FILENAMES.t2vLoraHighNoise,
      strength_model: 1.0,
    });

    // ModelSamplingSD3 receives LoRA output with shift=5.0
    const samplings = findNodesByClass(built.workflow, 'ModelSamplingSD3');
    expect(samplings).toHaveLength(1);
    const [samplingId, samplingNode] = samplings[0];
    expect(samplingNode.inputs).toEqual({ model: [loraId, 0], shift: 5.0 });

    // LoadImage + AudioEncoderLoader + LoadAudio + AudioEncoderEncode
    const [loadImgId, loadImgNode] = findNodesByClass(built.workflow, 'LoadImage')[0];
    expect(loadImgNode.inputs).toEqual({ image: 'hero_uploaded.png' });

    const [audioLoaderId, audioLoaderNode] = findNodesByClass(
      built.workflow,
      'AudioEncoderLoader',
    )[0];
    expect(audioLoaderNode.inputs).toEqual({
      audio_encoder_name: WAN22_MODEL_FILENAMES.s2vAudioEncoder,
    });

    const [loadAudioId, loadAudioNode] = findNodesByClass(built.workflow, 'LoadAudio')[0];
    expect(loadAudioNode.inputs).toEqual({ audio: 'dialogue_uploaded.wav' });

    const [audioEncodeId, audioEncodeNode] = findNodesByClass(
      built.workflow,
      'AudioEncoderEncode',
    )[0];
    expect(audioEncodeNode.inputs).toEqual({
      audio_encoder: [audioLoaderId, 0],
      audio: [loadAudioId, 0],
    });

    // WanSoundImageToVideo exact ComfyUI 0.46.0 inputs (NO audio_scale!)
    const textEncoders = findNodesByClass(built.workflow, 'CLIPTextEncode');
    const vaeId = findNodesByClass(built.workflow, 'VAELoader')[0][0];
    const [s2vId, s2vNode] = findNodesByClass(built.workflow, 'WanSoundImageToVideo')[0];
    expect(s2vNode.inputs).toEqual({
      positive: [textEncoders[0][0], 0],
      negative: [textEncoders[1][0], 0],
      vae: [vaeId, 0],
      width: 832,
      height: 480,
      length: 81,
      batch_size: 1,
      ref_image: [loadImgId, 0],
      audio_encoder_output: [audioEncodeId, 0],
    });
    expect('audio_scale' in s2vNode.inputs).toBe(false);

    // Single KSampler (no KSamplerAdvanced)
    expect(findNodesByClass(built.workflow, 'KSamplerAdvanced')).toHaveLength(0);
    const [samplerId, samplerNode] = findNodesByClass(built.workflow, 'KSampler')[0];
    expect(samplerNode.inputs).toEqual({
      model: [samplingId, 0],
      seed: 404,
      steps: 4,
      cfg: 1.0,
      sampler_name: 'euler',
      scheduler: 'simple',
      positive: [s2vId, 0],
      negative: [s2vId, 1],
      latent_image: [s2vId, 2],
      denoise: 1.0,
    });

    // VAEDecodeTiled -> SaveImage
    const [decodeId, decodeNode] = findNodesByClass(built.workflow, 'VAEDecodeTiled')[0];
    expect(decodeNode.inputs).toEqual({
      samples: [samplerId, 0],
      vae: [vaeId, 0],
      tile_size: 256,
      overlap: 64,
      temporal_size: 128,
      temporal_overlap: 8,
    });
    const [saveId, saveNode] = findNodesByClass(built.workflow, 'SaveImage')[0];
    expect(saveId).toBe(built.saveNodeId);
    expect(saveNode.inputs).toEqual({
      images: [decodeId, 0],
      filename_prefix: 'dialogue_s2v_01',
    });
  });

  it('builds un-distilled 20-step S2V graph without LoraLoaderModelOnly (shift=8.0, cfg=3.5)', () => {
    const built = buildWan22S2vWorkflow({
      config: makeBaseS2vConfig({ useLightningLora: false, width: 1024, height: 576 }),
      uploadedImageName: 'hero_hd.png',
      uploadedAudioName: 'line_hd.wav',
    });

    expect(built.useLightningLora).toBe(false);
    expect(built.steps).toBe(20);
    expect(built.cfg).toBe(3.5);
    expect(built.shift).toBe(8.0);
    expect(findNodesByClass(built.workflow, 'LoraLoaderModelOnly')).toHaveLength(0);

    const [unetId] = findNodesByClass(built.workflow, 'UNETLoader')[0];
    const [, samplingNode] = findNodesByClass(built.workflow, 'ModelSamplingSD3')[0];
    expect(samplingNode.inputs).toEqual({ model: [unetId, 0], shift: 8.0 });

    const [, samplerNode] = findNodesByClass(built.workflow, 'KSampler')[0];
    expect(samplerNode.inputs.steps).toBe(20);
    expect(samplerNode.inputs.cfg).toBe(3.5);
    expect(samplerNode.inputs.sampler_name).toBe('euler');
    expect(samplerNode.inputs.scheduler).toBe('simple');
  });

  it('supports untiled VAEDecode, custom S2V model overrides, and 4k+1 frame snapping', () => {
    const built = buildWan22S2vWorkflow({
      config: makeBaseS2vConfig({ tiledVae: false, frames: 78 }),
      uploadedImageName: 'ref.png',
      uploadedAudioName: 'speech.wav',
      models: {
        s2vUnet: 'custom_s2v.safetensors',
        s2vLora: 'custom_lora.safetensors',
        audioEncoder: 'custom_wav2vec2.safetensors',
      },
    });

    expect(built.frames).toBe(77);
    expect(findNodesByClass(built.workflow, 'VAEDecodeTiled')).toHaveLength(0);
    expect(findNodesByClass(built.workflow, 'VAEDecode')).toHaveLength(1);
    expect(findNodesByClass(built.workflow, 'UNETLoader')[0][1].inputs.unet_name).toBe(
      'custom_s2v.safetensors',
    );
    expect(findNodesByClass(built.workflow, 'LoraLoaderModelOnly')[0][1].inputs.lora_name).toBe(
      'custom_lora.safetensors',
    );
    expect(
      findNodesByClass(built.workflow, 'AudioEncoderLoader')[0][1].inputs.audio_encoder_name,
    ).toBe('custom_wav2vec2.safetensors');
  });

  it('throws clear errors when S2V image or audio input is missing or blank', () => {
    expect(() =>
      buildWan22S2vWorkflow({
        config: makeBaseS2vConfig({ inputImage: undefined }),
      }),
    ).toThrow(/uploadedImageName|inputImage/i);

    expect(() =>
      buildWan22S2vWorkflow({
        config: makeBaseS2vConfig({ inputAudio: undefined }),
      }),
    ).toThrow(/uploadedAudioName|inputAudio/i);

    expect(() =>
      buildWan22S2vWorkflow({
        config: makeBaseS2vConfig(),
        uploadedAudioName: '   ',
      }),
    ).toThrow(/uploadedAudioName|inputAudio/i);
  });

  it('switches I2V to stock WanFirstLastFrameToVideo (FLF2V) when endImage or uploadedEndImageName is provided', () => {
    const built = buildWan22I2vWorkflow({
      config: makeBaseI2vConfig({
        frames: 25,
        endImage: 'assets/hero_end.png',
      }),
      uploadedImageName: 'start_uploaded.png',
      uploadedEndImageName: 'end_uploaded.png',
    });

    expect(built.mode).toBe('i2v');
    expect(built.frames).toBe(25);
    for (const [, node] of Object.entries(built.workflow)) {
      expect(STOCK_COMFY_NODES.has(node.class_type)).toBe(true);
    }

    const loadImages = findNodesByClass(built.workflow, 'LoadImage');
    expect(loadImages).toHaveLength(2);
    const startId = loadImages.find(([, n]) => n.inputs.image === 'start_uploaded.png')?.[0];
    const endId = loadImages.find(([, n]) => n.inputs.image === 'end_uploaded.png')?.[0];
    expect(startId).toBeDefined();
    expect(endId).toBeDefined();

    expect(findNodesByClass(built.workflow, 'WanImageToVideo')).toHaveLength(0);
    const flfNodes = findNodesByClass(built.workflow, 'WanFirstLastFrameToVideo');
    expect(flfNodes).toHaveLength(1);
    const [, flfNode] = flfNodes[0];
    expect(flfNode.inputs.start_image).toEqual([startId, 0]);
    expect(flfNode.inputs.end_image).toEqual([endId, 0]);
    expect(flfNode.inputs.length).toBe(25);
  });
});
