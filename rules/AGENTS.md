# Frame-Gen Studio — Plugin Rules

These rules are always active when the **Frame-Gen Studio** plugin is enabled. Detailed procedures, schemas, and commands live in each domain skill — **always load the matching skill before acting** instead of guessing flags or paths.

---

## 1. Zero-Node / Zero-Git Standalone Execution (`agy-node`, `ensure_engine.mjs`, `vcs.mjs`)

Frame-Gen Studio ships a self-contained pure-JS engine bundle inside `<plugin-root>/engine/` (`vendor/typescript`, `vendor/mp4-muxer`, `vendor/isomorphic-git`, `vendor/vitest-shim`, `vendor/dotenv-shim`, `vendor/sharp-shim`, `vendor/genai-shim`, plus prebuilt `dist/`). Users do **NOT** need global Node.js, pnpm, or Git installed to run the CLI, slice contact sheets, run Vulkan RIFE / Real-ESRGAN, manage local VCS commits, or export `1080p` WebCodecs MP4s.

1. **Bootstrap & Resolve `<workspace>`**:
   - **Windows (PowerShell)**:
     ```powershell
     & "<plugin-root>/scripts/bootstrap-node.cmd" "<plugin-root>/scripts/ensure_engine.mjs" --workspace "<workspace>"
     ```
   - **macOS / Linux**:
     ```sh
     sh "<plugin-root>/scripts/bootstrap-node.sh" "<plugin-root>/scripts/ensure_engine.mjs" --workspace "<workspace>"
     ```
   - Once `agy-node` is created on `PATH`, run CLI commands inside `<workspace>` via:
     - `agy-node scripts/studio-cli.mjs <command>` (zero-install standalone mode), **or**
     - `pnpm studio <command>` (if working inside a developer repo with `node_modules`).
2. **Shared Persistent GPU Runtime (Never Duplicate 80 GB Weights!)**:
   - Heavy GPU assets (ComfyUI, Python venv, Wan 2.2 weights, and optional `voice_cloner`) live ONCE in the user's shared `runtimeDir` (saved in Frame-Gen Studio's OS-standard `config.json` or `VIDEOGEN_RUNTIME_DIR`). Never hardcode drive letters like `D:\` or user home paths.
3. **VCS (`scripts/vcs.mjs`)**:
   - Auto-selects native `git` if installed, or seamlessly falls back to bundled pure-JS `isomorphic-git`:
     `agy-node scripts/vcs.mjs check` → `init` → `status` → `commit -m "<message>"`.

---

## 2. Skill Routing (Load Before Acting)

| Task / Trigger | Mandatory Skill |
| :--- | :--- |
| First-run onboarding, missing GPU/Vulkan/ComfyUI/Wan 2.2 tools, installing `voice_cloner` from GitHub, or `doctor` failures | `skills/frame-gen-setup/SKILL.md` |
| Planning shots, generating Master Sheet & hero stills (`assets/hero_*.png`), Gate 0 continuity audit & approval | `skills/frame-gen-hero-staging/SKILL.md` |
| Dialogue, narration, local `voice_cloner` Chatterbox voices, Gemini 3.8 TTS / Voice Design, and zero-bleed timing | `skills/frame-gen-voiceover/SKILL.md` |
| Sound effects (SFX), real CC0 Foley fetching, procedural Foley synthesis, and dynamic multi-act BGM | `skills/frame-gen-sfx/SKILL.md` |
| Rendering Stage 1 Draft (`--stage draft --with-rife`), Stage 2 Final (`--stage final`), real-time `15 → 30 FPS` cadence, and post-export watch audit | `skills/frame-gen-render/SKILL.md` |

---

## 3. Mandatory Three-Gate Production Workflow & Guardrails

1. **Preflight First & Hardware-Adaptive Model Routing**: Before rendering on a new machine, run `doctor --json`. If required tools for the user's requested mode are missing, load `frame-gen-setup` and guide setup cleanly before generating video.
   - **Lower-End Systems (`6–11 GB` VRAM or `16–23 GB` RAM, i.e. `recommendLowVramMode: true`)**: Automatically recommend and use **Low-VRAM Mode (`Wan 2.2 TI2V-5B`)** — install via `videogen setup --mode ti2v-5b --gpu auto --save-config` (`~18 GB` disk, zero custom nodes) and render with `--low-vram` (`model: "wan2.2-ti2v-5b"`, `832×480` single-stage 20-step `cfg: 5.0, shift: 8.0`, CPU UMT5-XXL offload + ComfyUI `--lowvram` + tighter `VAEDecodeTiled`, omitting `endImage` since TI2V-5B uses `start_image`, followed by Vulkan RIFE `15→30 FPS` + `2×` Real-ESRGAN).
   - **Standard / High-VRAM Systems (`12–16 GB+` VRAM & `24–32 GB+` RAM)**: Use the full **Wan 2.2 14B FP8** pipeline (Draft `832×480` 4-step LightX2V LoRA → Final `1024×576` 20-step un-distilled, supporting FLF2V `endImage` and native S2V-14B).
2. **Gate 0 — Hero Stills First → User Approval**: Always generate the Master Visual Anchor + shot hero stills FIRST (using Antigravity's built-in `image-generator` subagent with zero API key, or optional `stage-hero`), run the 8-point continuity self-audit via `read_file`, show clickable links, and **STOP & WAIT for user approval** before spending GPU time on Wan 2.2 (skip only if the user explicitly opted out).
3. **Gate 1 — Fast Draft First → User Review**: Always run `--stage draft --with-rife` (`832×480`, 4-step LoRA on 14B or `--low-vram` TI2V-5B on 6–11 GB GPUs, fast Vulkan RIFE `30 FPS`, `720p` MP4) first, watch/audit it, and **STOP & ASK the user** before launching `--stage final` (`1024×576`, 20-step un-distilled Wan 2.2 + `2× Real-ESRGAN` + `1080p` MP4; on 6–11 GB GPUs, keep `--low-vram` so Stage 2 uses TI2V-5B + RIFE + `2× Real-ESRGAN` safely within VRAM).
4. **Strictly 1 Local GPU Job at a Time**: Never run ComfyUI Wan 2.2, Vulkan RIFE/Real-ESRGAN, Lip-Sync, or local Chatterbox voice cloning concurrently on the same GPU.
5. **Real-Time `15 → 30 FPS` Cadence & Hybrid Motion**: Match every shot's `durationSec` directly to its `4k+1` frame count at `15 FPS` (`RIFE M=1 → 30.0 FPS` 1:1). Use pure I2V (no `endImage`) for running/galloping/tracking past rigid buildings; use pixel-locked FLF2V (`inputImage` + `endImage`) strictly for in-place actions and state/lighting transformations.
6. **Non-Human Characters**: Always pass `--skip-lipsync` on Stage 2 Final for animals, creatures, robots, or non-human characters so human face lip-sync never distorts them.
7. **Zero Subtitles With Spoken Audio & Solo Speakers**: Set `"subtitles": []` whenever spoken narration/dialogue is present (unless the user explicitly asks for captions). Never overlap two characters speaking at once.
8. **Mandatory Post-Export Watch Audit**: After every video export, watch and listen to the rendered `.mp4` via `read_file` to verify zero morphing landmarks, zero sluggish legs, balanced SFX/BGM gain, and dead-on audio-visual sync before delivering it.
9. **Secrets Hygiene**: Never read, print, echo, or commit `.env` or `GEMINI_API_KEY`.
