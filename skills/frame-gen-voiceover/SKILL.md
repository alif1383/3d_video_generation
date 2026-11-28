---
name: frame-gen-voiceover
description: >-
  Produce studio-grade solo character voices and narration for Frame-Gen Studio using
  local offline Chatterbox voice cloning (`voice-clone`, installed inside Frame-Gen's
  `<runtimeDir>/voice_cloner`) or cloud Gemini 3.8 TTS & Voice Design, with mandatory
  audition-by-ear QA and zero-overlap / zero-bleed timing validation.
---

# Frame-Gen Studio — Character Voiceover & Cloning Skill

Load this skill whenever adding or regenerating narration or character dialogue in a Frame-Gen Studio project.

---

## 1. Choose the Right Voice Provider

Check `doctor --json` (`voice.voiceClonerInstalled` and `voice.geminiApiKeyConfigured`):

### Option A — Local Offline Voice Cloning (`voice-clone`, Recommended & $0 Unlimited)
- Uses the co-located `voice_cloner` installation inside `<runtimeDir>/voice_cloner` (installed in one command via `skills/frame-gen-setup/SKILL.md`: `studio-cli.mjs voice-clone setup`, which clones `https://github.com/alif1383/voice_cloner.git` automatically).
- **Chatterbox Turbo (`--variant turbo`)**: Fast, expressive, supports inline paralinguistic tags (`[laugh]`, `[chuckle]`, `[sigh]`, `[gasp]`, `[cough]`, `[snort]`, `[shush]`, `[clear throat]`).
- **Chatterbox Original (`--variant original`)**: Full acting intensity sliders (`--exaggeration 0.0-2.0`, `--cfg-weight 0.0-1.0`).
- Clones all project dialogue lines in **one single GPU model load** (strictly never run concurrently with ComfyUI Wan 2.2!):
  ```bash
  agy-node scripts/studio-cli.mjs voice-clone doctor --json
  agy-node scripts/studio-cli.mjs voice-clone clone --project <id> \
    --ref "NARRATOR=projects/<id>/refs/narrator_ref.wav" \
    --ref "HERO=projects/<id>/refs/hero_ref.wav" \
    --variant turbo --seed 42 --write-manifest --fit-shots --offline --json
  ```
- **Small-Creature / Cute-Character Pitch Polish**: For adorable puppies, kittens, or tiny fantasy creatures, applying a clean uniform `1.08×–1.12×` speed/vocal-tract brighten (preserving natural formants without metallic phase-vocoder artifacts) immediately separates their voice from an adult narrator and makes them unmistakably character-matched!

### Option B — Cloud Gemini 3.8 TTS & Custom Voice Design (`GEMINI_API_KEY`)
- Requires `GEMINI_API_KEY` in `<workspace>/.env` (never read/print/commit `.env`) and `@google/genai` installed (`pnpm install`).
- Supports 30 prebuilt voices (`voiceover --project <id> --write-manifest`) plus persistent custom Voice Design & iterative Voice Remixing (`voice-design create` / `remix`).

---

## 2. Mandatory Voice Choreography & Quality Rules

1. **Audition EVERY Generated Voice WAV by Ear (`read_file`)**: Never wire an un-listened WAV into `project.json`! Check pronunciation, pacing, emotional delivery, and character-voice match. Re-take any garbled, clipped, or off-character line immediately.
2. **Strictly 1 Solo Speaker at a Time**: Never overlap two characters' voiceover tracks.
3. **Zero Shot-Boundary Bleed**: Measure exact WAV duration and verify `startSec + durationSec <= shotEndSec - 0.15` (leave at least `0.15–0.30 s` breathing room before cuts!).
4. **Zero Subtitles With Spoken Audio**: Keep `"subtitles": []` in `project.json` whenever spoken voiceover/narration is present unless the user explicitly requests subtitles.
5. **Balanced Mix Hierarchy**:
   - Voiceover tracks: `gain: 0.95–1.00`, `role: "voiceover"`, `shotId: "<shotId>"`
   - BGM track: `gain: 0.12–0.18`, `duckOnVoiceover: true`, `duckGain: 0.30–0.36`
   - Ambient/continuous SFX: `gain: 0.14–0.22`, `duckOnVoiceover: true`, `duckGain: 0.45`
   - Short accents (barks, chimes, impacts): `gain: 0.25–0.36`, placed cleanly in dialogue gaps!
