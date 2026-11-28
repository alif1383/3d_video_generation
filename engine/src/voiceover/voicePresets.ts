import type { VoiceoverSpeakerSpec } from '../core/types.js';

/**
 * Curated Gemini 3.8 TTS prebuilt voice names.
 */
export const GEMINI_PREBUILT_VOICE_NAMES = [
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
  'Leda',
  'Callirrhoe',
  'Autonoe',
  'Enceladus',
  'Iapetus',
  'Umbriel',
  'Algieba',
  'Despina',
  'Erinome',
  'Rasalgethi',
  'Laomedeia',
  'Alnilam',
  'Schedar',
  'Gacrux',
  'Pulcherrima',
  'Achird',
  'Zubenelgenubi',
  'Vindemiatrix',
  'Sadachbia',
  'Sadaltager',
] as const;

export type GeminiPrebuiltVoiceName = (typeof GEMINI_PREBUILT_VOICE_NAMES)[number];

export interface GeminiVoiceInfo {
  readonly name: GeminiPrebuiltVoiceName;
  readonly gender: 'female' | 'male' | 'neutral';
  readonly tone: string;
  readonly pitch: 'low' | 'medium' | 'high';
  readonly description: string;
  readonly recommendedRoles: readonly string[];
}

export type VoicePresetGenre = 'gta-vice' | 'cinema' | 'anime' | 'cyberpunk' | 'documentary';

export interface VoiceCharacterPreset {
  readonly id: string;
  readonly displayName: string;
  readonly genre: VoicePresetGenre;
  readonly voice: GeminiPrebuiltVoiceName;
  readonly stylePrompt: string;
  readonly subtitleColor: string;
  readonly description: string;
}

/**
 * Full curated catalog of Gemini 3.8 TTS prebuilt voices with vocal characteristics.
 */
export const GEMINI_VOICE_CATALOG: readonly GeminiVoiceInfo[] = [
  {
    name: 'Kore',
    gender: 'female',
    tone: 'Firm, crisp, authoritative',
    pitch: 'medium',
    description: 'Clear, composed delivery with sharp articulation suited for command comms and leads.',
    recommendedRoles: ['dispatch', 'tactical-comms', 'news-anchor', 'protagonist'],
  },
  {
    name: 'Puck',
    gender: 'male',
    tone: 'Upbeat, energetic, agile',
    pitch: 'medium',
    description: 'Vibrant and expressive voice with punchy pacing for high-energy action and anime.',
    recommendedRoles: ['anime-hero', 'sidekick', 'street-racer', 'hype-announcer'],
  },
  {
    name: 'Charon',
    gender: 'male',
    tone: 'Deep, informative, commanding',
    pitch: 'low',
    description: 'Resonant low-register voice ideal for tactical air support, narration, and authority figures.',
    recommendedRoles: ['vcpd-air1', 'commander', 'narrator', 'antagonist'],
  },
  {
    name: 'Fenrir',
    gender: 'male',
    tone: 'Gritty, excitable, intense',
    pitch: 'medium',
    description: 'Raw, high-stakes intensity with street-level authenticity for action protagonists.',
    recommendedRoles: ['jason', 'driver', 'action-lead', 'mercenary'],
  },
  {
    name: 'Aoede',
    gender: 'female',
    tone: 'Breezy, confident, expressive',
    pitch: 'medium',
    description: 'Charismatic and natural vocal presence with effortless composure under pressure.',
    recommendedRoles: ['lucia', 'co-lead', 'radio-dj', 'storyteller'],
  },
  {
    name: 'Zephyr',
    gender: 'female',
    tone: 'Bright, sleek, articulate',
    pitch: 'high',
    description: 'Crisp, modern clarity well suited for futuristic HUD assistants and sci-fi interfaces.',
    recommendedRoles: ['cyberpunk-ai', 'hud-assistant', 'navigator', 'tech-briefing'],
  },
  {
    name: 'Orus',
    gender: 'male',
    tone: 'Firm, steady, resolute',
    pitch: 'low',
    description: 'Grounded and unflinching cadence built for tactical briefings and noir monologues.',
    recommendedRoles: ['detective', 'tactical-lead', 'noir-narrator'],
  },
  {
    name: 'Sulafat',
    gender: 'female',
    tone: 'Warm, inviting, lucid',
    pitch: 'medium',
    description: 'Balanced warmth and narrative clarity ideal for documentary and long-form narration.',
    recommendedRoles: ['documentary-host', 'explainer', 'guide'],
  },
  {
    name: 'Algenib',
    gender: 'male',
    tone: 'Gravelly, cinematic, booming',
    pitch: 'low',
    description: 'Textured bass timbre with dramatic trailer-grade weight and presence.',
    recommendedRoles: ['trailer-narrator', 'boss', 'epic-intro'],
  },
  {
    name: 'Achernar',
    gender: 'female',
    tone: 'Soft, measured, poised',
    pitch: 'high',
    description: 'Smooth, understated vocal poise for subtle narration, stealth comms, and AI telemetry.',
    recommendedRoles: ['stealth-handler', 'ai-voice', 'cinematic-whisper'],
  },
  {
    name: 'Leda',
    gender: 'female',
    tone: 'Youthful, vivid, agile',
    pitch: 'high',
    description: 'Lively youthful delivery for anime co-leads and fast-paced dialogue.',
    recommendedRoles: ['anime-partner', 'runner', 'spotter'],
  },
  {
    name: 'Callirrhoe',
    gender: 'female',
    tone: 'Easy-going, smooth, relaxed',
    pitch: 'medium',
    description: 'Laid-back coastal cadence suited for Vice City radio hosts and casual banter.',
    recommendedRoles: ['radio-host', 'fixer', 'conversational-lead'],
  },
  {
    name: 'Autonoe',
    gender: 'female',
    tone: 'Bright, confident, direct',
    pitch: 'medium',
    description: 'Direct and focused tone that cuts cleanly through dense SFX and music beds.',
    recommendedRoles: ['mission-control', 'engineer', 'reporter'],
  },
  {
    name: 'Enceladus',
    gender: 'male',
    tone: 'Breathy, atmospheric, intimate',
    pitch: 'low',
    description: 'Close-mic dramatic presence suited for moody intros and suspense narration.',
    recommendedRoles: ['suspense-narrator', 'anti-hero'],
  },
  {
    name: 'Iapetus',
    gender: 'male',
    tone: 'Clear, direct, dependable',
    pitch: 'medium',
    description: 'Clean studio intelligibility for tutorials, telemetry callouts, and hosts.',
    recommendedRoles: ['host', 'analyst', 'briefing'],
  },
  {
    name: 'Umbriel',
    gender: 'male',
    tone: 'Easy-going, calm, conversational',
    pitch: 'medium',
    description: 'Relaxed delivery with understated humor and natural timing.',
    recommendedRoles: ['co-driver', 'narrator', 'podcast-host'],
  },
  {
    name: 'Algieba',
    gender: 'male',
    tone: 'Smooth, polished, velvety',
    pitch: 'low',
    description: 'Polished broadcast smoothness for luxury intros and sleek crime dramas.',
    recommendedRoles: ['crime-boss', 'announcer', 'host'],
  },
  {
    name: 'Despina',
    gender: 'female',
    tone: 'Smooth, poised, refined',
    pitch: 'medium',
    description: 'Refined narrative flow for cinema intros and high-fashion commercials.',
    recommendedRoles: ['cinema-narrator', 'presenter'],
  },
  {
    name: 'Erinome',
    gender: 'female',
    tone: 'Clear, crisp, exact',
    pitch: 'medium',
    description: 'High-clarity pronunciation ideal for fast tactical readouts.',
    recommendedRoles: ['operator', 'dispatcher'],
  },
  {
    name: 'Rasalgethi',
    gender: 'male',
    tone: 'Informative, articulate, composed',
    pitch: 'medium',
    description: 'Measured documentary and analytical narration voice.',
    recommendedRoles: ['documentary-host', 'scientist', 'commentator'],
  },
  {
    name: 'Laomedeia',
    gender: 'female',
    tone: 'Upbeat, spirited, warm',
    pitch: 'high',
    description: 'Energetic and charismatic delivery for trailers and vibrant intros.',
    recommendedRoles: ['announcer', 'heroine'],
  },
  {
    name: 'Alnilam',
    gender: 'male',
    tone: 'Firm, decisive, tactical',
    pitch: 'low',
    description: 'Disciplined tactical tone for law enforcement and military characters.',
    recommendedRoles: ['swat-lead', 'pilot', 'officer'],
  },
  {
    name: 'Schedar',
    gender: 'male',
    tone: 'Even, steady, unhurried',
    pitch: 'medium',
    description: 'Controlled, balanced cadence that holds steady across multi-line monologues.',
    recommendedRoles: ['narrator', 'mentor'],
  },
  {
    name: 'Gacrux',
    gender: 'female',
    tone: 'Mature, grounded, resonant',
    pitch: 'low',
    description: 'Experienced, commanding female presence for veteran leads and handlers.',
    recommendedRoles: ['handler', 'chief', 'narrator'],
  },
  {
    name: 'Pulcherrima',
    gender: 'female',
    tone: 'Forward, bold, expressive',
    pitch: 'medium',
    description: 'Bold dramatic projection suited for confrontations and high-energy hooks.',
    recommendedRoles: ['rival', 'action-lead'],
  },
  {
    name: 'Achird',
    gender: 'male',
    tone: 'Friendly, approachable, brisk',
    pitch: 'medium',
    description: 'Approachable conversational cadence for modern explainers and sidekicks.',
    recommendedRoles: ['tech-partner', 'explainer'],
  },
  {
    name: 'Zubenelgenubi',
    gender: 'male',
    tone: 'Casual, wry, streetwise',
    pitch: 'medium',
    description: 'Relaxed streetwise charisma suited for crime-drama dialogue.',
    recommendedRoles: ['informant', 'fixer', 'street-ally'],
  },
  {
    name: 'Vindemiatrix',
    gender: 'female',
    tone: 'Gentle, reflective, nuanced',
    pitch: 'medium',
    description: 'Nuanced emotional delivery for quiet dramatic beats and epilogues.',
    recommendedRoles: ['dramatic-lead', 'epilogue-narrator'],
  },
  {
    name: 'Sadachbia',
    gender: 'male',
    tone: 'Lively, sharp, charismatic',
    pitch: 'medium',
    description: 'Quick-witted vocal flair for heist banter and fast cuts.',
    recommendedRoles: ['heist-planner', 'rival'],
  },
  {
    name: 'Sadaltager',
    gender: 'male',
    tone: 'Knowledgeable, clear, authoritative',
    pitch: 'medium',
    description: 'Authoritative educational and investigative voice.',
    recommendedRoles: ['investigator', 'documentary-narrator'],
  },
] as const;

/**
 * Ready-to-use character presets for GTA 6 (`gta-vice`) and generic genres.
 */
export const VOICE_CHARACTER_PRESETS: Readonly<Record<string, VoiceCharacterPreset>> = {
  // GTA 6 / Vice City flagship cast
  dispatch: {
    id: 'dispatch',
    displayName: 'VCPD Dispatch',
    genre: 'gta-vice',
    voice: 'Kore',
    stylePrompt:
      'Crisp, urgent police radio dispatcher tone with clipped tactical cadence and controlled authority',
    subtitleColor: '#56d4ff',
    description: 'Vice City Police Department central radio dispatch coordinating pursuit units.',
  },
  lucia: {
    id: 'lucia',
    displayName: 'Lucia',
    genre: 'gta-vice',
    voice: 'Aoede',
    stylePrompt:
      'Confident, street-smart, calm under pressure with warm Vice City grit and wry adrenaline',
    subtitleColor: '#ff6eb4',
    description: 'Sharp, fearless getaway co-lead navigating Vice Beach at sunset.',
  },
  jason: {
    id: 'jason',
    displayName: 'Jason',
    genre: 'gta-vice',
    voice: 'Fenrir',
    stylePrompt:
      'Gritty, focused, low-key intense getaway driver with steady urgency and dry composure',
    subtitleColor: '#ffb347',
    description: 'High-stakes muscle-car getaway driver threading traffic at full throttle.',
  },
  'vcpd-air1': {
    id: 'vcpd-air1',
    displayName: 'VCPD Air-1',
    genre: 'gta-vice',
    voice: 'Charon',
    stylePrompt:
      'Authoritative tactical police helicopter pilot over radio comms, brisk and commanding',
    subtitleColor: '#ff5566',
    description: 'Airborne VCPD chopper tracking high-speed suspects along Ocean Drive.',
  },

  // Generic genre presets
  'trailer-narrator': {
    id: 'trailer-narrator',
    displayName: 'Trailer Narrator',
    genre: 'cinema',
    voice: 'Algenib',
    stylePrompt:
      'Deep, resonant blockbuster movie trailer narrator with deliberate dramatic pauses and gravitas',
    subtitleColor: '#f5e6c8',
    description: 'Classic theatrical trailer narrator with gravelly cinematic weight.',
  },
  'anime-hero': {
    id: 'anime-hero',
    displayName: 'Anime Hero',
    genre: 'anime',
    voice: 'Puck',
    stylePrompt:
      'High-energy shonen protagonist, passionate, determined, fast-paced with heroic conviction',
    subtitleColor: '#ffd166',
    description: 'Fiery anime lead tailored for speedline action bursts and dramatic declarations.',
  },
  'cyberpunk-ai': {
    id: 'cyberpunk-ai',
    displayName: 'Cyberpunk AI',
    genre: 'cyberpunk',
    voice: 'Zephyr',
    stylePrompt:
      'Sleek neural HUD synthetic voice, cool, precise, subtly detached with crisp digital articulation',
    subtitleColor: '#00f5d4',
    description: 'Synthetic visor AI delivering combat telemetry and tactical alerts.',
  },
  'documentary-host': {
    id: 'documentary-host',
    displayName: 'Documentary Host',
    genre: 'documentary',
    voice: 'Sulafat',
    stylePrompt:
      'Warm, articulate documentary narrator, measured pacing, insightful and calm authority',
    subtitleColor: '#e2e8f0',
    description: 'Clear, warm documentary storyteller for clean-cinema breakdowns and showcases.',
  },
};

const VOICE_MAP = new Map<string, GeminiVoiceInfo>(
  GEMINI_VOICE_CATALOG.map((info) => [info.name.toLowerCase(), info]),
);

const PRESET_ALIASES: Readonly<Record<string, string>> = {
  'vcpd-dispatch': 'dispatch',
  'vcpd dispatch': 'dispatch',
  air1: 'vcpd-air1',
  'air-1': 'vcpd-air1',
  'vcpd air-1': 'vcpd-air1',
  'vcpd air1': 'vcpd-air1',
  narrator: 'trailer-narrator',
  trailer: 'trailer-narrator',
  anime: 'anime-hero',
  cyberpunk: 'cyberpunk-ai',
  ai: 'cyberpunk-ai',
  doc: 'documentary-host',
  documentary: 'documentary-host',
};

/**
 * Look up metadata for a Gemini 3.8 prebuilt voice (case-insensitive).
 */
export function getVoiceInfo(voiceName: string): GeminiVoiceInfo | undefined {
  return VOICE_MAP.get(voiceName.trim().toLowerCase());
}

/**
 * Check whether a voice name belongs to the curated Gemini 3.8 prebuilt catalog.
 */
export function isKnownPrebuiltVoice(voiceName: string): boolean {
  return getVoiceInfo(voiceName) !== undefined;
}

/**
 * Return all curated Gemini 3.8 prebuilt voice definitions.
 */
export function listPrebuiltVoices(): readonly GeminiVoiceInfo[] {
  return GEMINI_VOICE_CATALOG;
}

/**
 * Resolve a built-in character preset by id or common alias (case-insensitive).
 */
export function getVoicePreset(presetId: string): VoiceCharacterPreset | undefined {
  const normalized = presetId.trim().toLowerCase();
  if (!normalized) {
    return undefined;
  }
  const direct = VOICE_CHARACTER_PRESETS[normalized];
  if (direct) {
    return direct;
  }
  const aliasedKey = PRESET_ALIASES[normalized];
  return aliasedKey ? VOICE_CHARACTER_PRESETS[aliasedKey] : undefined;
}

/**
 * List character presets, optionally filtered by genre.
 */
export function listVoicePresets(genre?: VoicePresetGenre): readonly VoiceCharacterPreset[] {
  const all = Object.values(VOICE_CHARACTER_PRESETS);
  if (!genre) {
    return all;
  }
  return all.filter((preset) => preset.genre === genre);
}

/**
 * Convert a built-in character preset into a frozen-contract `VoiceoverSpeakerSpec`.
 */
export function presetToSpeakerSpec(
  presetId: string,
  speakerNameOverride?: string,
): VoiceoverSpeakerSpec {
  const preset = getVoicePreset(presetId);
  if (!preset) {
    throw new Error(
      `Unknown voice preset "${presetId}". Available presets: ${Object.keys(VOICE_CHARACTER_PRESETS).join(', ')}.`,
    );
  }
  return {
    name: speakerNameOverride?.trim() || preset.displayName,
    voice: preset.voice,
    stylePrompt: preset.stylePrompt,
    subtitleColor: preset.subtitleColor,
  };
}

/**
 * Ready-to-use GTA 6 / Vice City speaker roster conforming to `VoiceoverSpeakerSpec`.
 */
export const GTA_VICE_SPEAKERS: readonly VoiceoverSpeakerSpec[] = [
  presetToSpeakerSpec('dispatch', 'Dispatch'),
  presetToSpeakerSpec('lucia', 'Lucia'),
  presetToSpeakerSpec('jason', 'Jason'),
  presetToSpeakerSpec('vcpd-air1', 'Air1'),
];
