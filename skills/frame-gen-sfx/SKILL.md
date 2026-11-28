---
name: frame-gen-sfx
description: >-
  Design, synthesize, inspect, and frame-sync realistic Foley sound effects (SFX),
  procedural WebAudio cues, and dynamic background music (BGM) for Frame-Gen Studio
  projects. Covers built-in `src/audio/synthEngine.ts` cues, CC0/Public-Domain Foley
  fetching (`scripts/fetch_cc0_sfx.mjs`), zero-dependency multi-layer Foley WAV
  generation (`scripts/generate_sfx.mjs`), and mandatory frame-accurate visual-to-audio
  choreography rules.
---

# Frame-Gen Studio — SFX, Foley & Audio Choreography Skill

Use this skill whenever adding, improving, or syncing **sound effects (SFX), Foley, ambient beds, or background music (BGM)** in any Frame-Gen Studio `projects/<id>/project.json`.

> [!IMPORTANT]
> - **For character speech / dialogue**, use local voice cloning (`voice-clone`, installed inside `<runtimeDir>/voice_cloner`) or Gemini 3.8 TTS (`voiceover`), NOT this SFX skill (see `frame-gen-voiceover`).
> - **Never guess SFX timestamps blind before seeing the rendered video frames!** Always inspect rendered frames (`.videogen/<shotId>/frames/0001.png..00NN.png`) to lock door swings, footsteps, impacts, and transitions to the exact frames where motion actually occurs.

---

## Mode A — Built-in Procedural WebAudio Cues (`src/audio/synthEngine.ts`)

Frame-Gen Studio's `StudioAudioMixer` (`src/audio/mixer.ts`) includes **9 deterministic built-in WebAudio cues** that require zero external WAV files and render identically during live Studio playback and offline WebCodecs MP4 export.

| `cue` (`ProceduralCueName`) | Best Role | Character & Use Case |
| :--- | :---: | :--- |
| `cinematic-drone` | `bgm` | Moody low tension bed (`gain: 0.05–0.08`, `duckOnVoiceover: true`, `duckGain: 0.35`) — great for heist/drama buildup (cut with `fadeOutSec: 0.02` for comedic dead-silence drops!) |
| `miami-synthwave-bgm` | `bgm` | Retro Vice City neon synthwave driving bed |
| `chase-tension-bgm` | `bgm` | High-energy action/pursuit pulse |
| `v8-engine-rev` | `sfx` | Muscle/supercar V8 engine acceleration roar |
| `police-siren` | `sfx` | Alternating emergency pursuit siren |
| `tire-screech` | `sfx` | Asphalt drift / hard braking tire squeal |
| `whoosh-cut` | `sfx` | Fast whip-pan / scene transition air whoosh |
| `bass-drop` | `sfx` | Heavy sub-bass trailer sting / title slam |
| `anime-impact` | `sfx` | Sharp stylized anime clash / speedline hit |

### Procedural Track Schema (`project.json` → `audioTracks[]`)
```json
{
  "id": "bgm_heist_tension",
  "type": "procedural",
  "role": "bgm",
  "cue": "cinematic-drone",
  "startSec": 0,
  "durationSec": 9.0,
  "gain": 0.06,
  "fadeInSec": 0.25,
  "fadeOutSec": 0.02,
  "intensity": 0.22,
  "duckOnVoiceover": true,
  "duckGain": 0.35
}
```

---

## Mode B — Real Studio-Recorded CC0 / Public-Domain Foley (`scripts/fetch_cc0_sfx.mjs`, Preferred for Realism!)

For grounded photorealistic Foley (wooden doors, footsteps on hardwood/gravel, glass, mechanical clicks) where real microphone recordings sound vastly more convincing than procedural synthesis, **ALWAYS check real CC0 / Public-Domain studio libraries first** using the bundled zero-dependency fetcher:

```powershell
# Search Internet Archive (e.g. CC0 Hollywood Red Library) and Wikimedia Commons for audio
node .agents/skills/frame-gen-sfx/scripts/fetch_cc0_sfx.mjs search "footsteps wooden floor"

# List exact lossless WAV / FLAC files inside an Internet Archive CC0 collection
node .agents/skills/frame-gen-sfx/scripts/fetch_cc0_sfx.mjs archive-files Red_Library_Footsteps_1 --filter "wood"

# Download a verified CC0 / Public-Domain recording directly into projects/<id>/audio/sfx/
node .agents/skills/frame-gen-sfx/scripts/fetch_cc0_sfx.mjs download "<url>" --out projects/<id>/audio/sfx/raw_sfx.wav
```

**Verified CC0 / Public-Domain Studio Sources**:
- **Internet Archive `Red_Library_Footsteps_1`** (`CC0 1.0 Universal` — Hollywood archival studio master WAVs: `R10-24-Footsteps on Wooden Floor.wav`, `R10-21-Walking with Boots on Wooden Floor.wav`, `R10-09-Heavy Boots on Wooden Floor.wav`, `R10-14-Quick Steps on Wooden Floor.wav`).
- **Wikimedia Commons Public Domain / CC0** (`File:Door_handle_creaking.ogg`, `File:Squeaky_door.ogg`, `File:Squeaky_door_hinge.ogg`, `File:Dull_thud.ogg`).
- After downloading a real recording, decode/trim to exact `44.1 kHz` 16-bit mono PCM WAV, normalize to `-1.3 dB` (`peak ~0.86`), and place individual real footstep hits at the **exact millisecond** observed in the rendered video frames!

---

## Mode C — Procedural Multi-Layered Foley WAVs (`scripts/generate_sfx.mjs`, Fallback / Stylized)

For grounded indoor/outdoor Foley (doors unlatching and swinging open, hardwood footsteps, impacts, room tone, cinematic whooshes) where synthetic oscillators sound artificial, generate deterministic **44.1 kHz 16-bit PCM WAV** files into `projects/<id>/audio/sfx/` using the bundled zero-dependency Node script:

```powershell
# List all built-in Foley & SFX presets
node .agents/skills/frame-gen-sfx/scripts/generate_sfx.mjs list

# Generate realistic indoor brass door knob + latch click (0.42s)
node .agents/skills/frame-gen-sfx/scripts/generate_sfx.mjs generate door_latch `
  --out projects/<id>/audio/sfx/door-latch.wav

# Generate organic multi-stage wooden door opening & creak (1.45s)
node .agents/skills/frame-gen-sfx/scripts/generate_sfx.mjs generate door_open_creak `
  --duration 1.45 --out projects/<id>/audio/sfx/door-open-creak.wav

# Generate hardwood floorboard footsteps at exact frame-verified offsets
node .agents/skills/frame-gen-sfx/scripts/generate_sfx.mjs generate wood_footsteps `
  --step-times "0.04,0.68,1.32" --out projects/<id>/audio/sfx/cj-footsteps.wav

# Inspect exact WAV duration & get a ready-to-paste project.json audioTracks[] entry
node .agents/skills/frame-gen-sfx/scripts/generate_sfx.mjs info `
  projects/<id>/audio/sfx/door-open-creak.wav --start-sec 9.0 --gain 0.85
```

### Available Foley Presets (`scripts/generate_sfx.mjs`)

| Preset | Default Dur | Synthesis Architecture (Why It Sounds Real) |
| :--- | :---: | :--- |
| `door_latch` | `0.42 s` | Hand-bump transient + dual brass spring clicks (`2.5–4.1 kHz` SVF bandpass) + hollow wood door-jamb unseal thump (`132 → 88 Hz`) + living-room early reflections |
| `door_open_creak` | `1.45 s` | Brass latch release + lowpass brown-noise heavy door air whoosh + **irregular stochastic stick-slip wood friction** routed through 3 shifting wooden-panel formants (`410 / 790 / 1480 Hz`, zero buzzy sawtooth!) + soft door-stop settle bump + room reflections |
| `wood_footsteps` | `1.80 s` | Per-step heel strike (`88–97 Hz` hollow floorboard pitch-drop + `1.35 kHz` leather sole slap) + `+70 ms` forefoot roll + subtle floorboard settle creak + alternating left/right weight + room reflections |
| `impact_thud` | `0.65 s` | Damped sub-bass pitch drop (`95 → 38 Hz`) + wood/body contact noise burst + room reflections |
| `whoosh_cinematic` | `0.90 s` | Sweeping resonant bandpass (`160 → 1510 Hz`) + low-end air pressure swell |
| `room_tone` | `5.00 s` | Lowpass warm brown-noise indoor air bed (`260 Hz` LP, soft `-17 dB` peak) |

### Adding New Custom Foley Presets
When a scene needs a new Foley sound not yet in `scripts/generate_sfx.mjs`:
1. Follow **acoustic layering** (never bare sine/sawtooth oscillators!):
   - **Transient attack**: short exponentially decaying SVF-bandpassed Gaussian noise (`5–30 ms`) + 2–4 inharmonic damped modal frequencies.
   - **Body / texture**: pink/brown noise or stochastic micro-impulses shaped through 2–3 resonant Chamberlin SVF formants matching the physical material (wood `120–900 Hz`, glass `2.2–6.5 kHz`, metal `1.8–5.5 kHz`, cloth/air `150–1200 Hz`).
   - **Space**: pass through `applyRoomAcoustics(buf, 0.20..0.30)` for indoor scenes so SFX never sound dry/pasted-on.
   - **Mastering**: always run `masterBuffer(buf, targetPeak)` (20 Hz DC blocker, `-1.5 dB` peak normalization, anti-click edge fades).
2. Add the preset to `PRESETS` in `.agents/skills/frame-gen-sfx/scripts/generate_sfx.mjs` and document it in the table above.

---

## Mode C — Mandatory Frame-Accurate Choreography & Mixing Rules

1. **Inspect Rendered Frames First, Sync SFX Second — AND Audit the Exported Video**:
   - After Wan 2.2 generates `.videogen/<shotId>/frames/0001.png..00NN.png`, sample key frames (e.g., every 8–10 frames) via `read_file` to find the **exact frame index $k$** where:
     - a door starts swinging open ($t = \frac{k - 1}{\text{sourceFps}}$),
     - horses/characters start moving AND the **exact frame they come to a complete halt** (hoofbeats/footsteps MUST stop on the exact frame movement stops — never let hoof clatter linger over stationary or dismounted characters!),
     - an object lands, a fire blast ignites, or a reveal hits.
   - Convert local shot time $t_{\text{local}}$ to global timeline `startSec = shotStartSec + t_local`.
   - **Mandatory Post-Export Audio-Visual Sync Check**: When adapting an existing soundtrack (or after exporting any multi-shot video with Foley), inspect the exported MP4's frames at every major SFX timestamp (hoofbeats start/stop, door swing, blast, chime) against the audio waveform/slices via `read_file`! If a sound effect bleeds past a visual stop (e.g. hoofbeats continuing after horses stop at camp), either extend the visual riding beat to match or trim/attenuate that SFX tail before delivering the final MP4.
2. **Exact Duration & Zero Shot-Boundary Bleed**:
   - Always check exact WAV duration via `generate_sfx.mjs info <path.wav>` and set `durationSec` cleanly so SFX don't awkwardly bleed across hard cuts unless intentionally designed as a J-cut or L-cut (e.g. a door latch click `0.4 s` before cutting to the door swinging open!).
3. **Gain Hierarchy, Dynamic Multi-Act BGM & Per-Shot Action Foley (Make Videos Come to Life Without Overpowering Speech!)**:
   - **Dialogue & Crowd Vocals (`role: "voiceover"`)**: `gain: 0.95–1.00` (always the loudest, clearest element in the mix).
   - **Action / Ambient Foley SFX (`role: "sfx"`)**:
     - **Continuous / Wind / Burner / Water / Whoosh Foley under speech**: Keep subtle at **`gain: 0.14–0.22`** with **`duckOnVoiceover: true, duckGain: 0.45`** (WAVs normalized to `-1.5 dB` sound WAY too loud if played at `0.55–0.85` over voices!).
     - **Short Punctuation Accents (door clicks, footsteps in dead silence, magical chime bursts)**: **`gain: 0.22–0.38`** under speech, or up to `0.55–0.75` ONLY during silent / no-voiceover beats!
     - **Pair every high-motion / FLF2V shot with a dedicated layered Foley cue** synced to its exact visual action (burner *WHOOSH*, gale wind, windmill swooshes, river splash + catch chime, oak ignition shimmer).
   - **Dynamic Multi-Act BGM (`role: "bgm"`)**: Instead of a flat, monotonous loop, compose/structure BGM to **shift tempo, rhythm, harmony, and instrumentation at the exact cut timestamps** of your story acts, mixed tastefully at **`gain: 0.12–0.18`** (or `0.05–0.10` for moody tension drones) with `duckOnVoiceover: true`, `duckGain: 0.30–0.35`.
   - **Comedic / Dramatic Silence Drops**: Cap tension BGM `durationSec` to the exact frame-1 boundary of the punchline shot with `fadeOutSec: 0.02` so the cut lands in dead silence before the Foley/punchline hits.
4. **External Track Wiring (`project.json` → `audioTracks[]`)**:
   ```json
   {
     "id": "sfx_door_open_creak",
     "type": "external",
     "role": "sfx",
     "src": "audio/sfx/door-open-creak.wav",
     "startSec": 9.0,
     "durationSec": 1.45,
     "gain": 0.85
   }
   ```
   Paths in `src` are relative to `projects/<id>/` (served at `/projects/<id>/audio/sfx/...` by both the Studio UI and headless WebCodecs MP4 exporter).
