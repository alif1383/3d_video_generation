---
name: frame-gen-render
description: >-
  Author project.json shot timelines, choose the right motion mode (pure I2V vs
  pixel-locked FLF2V vs native S2V), execute Two-Stage Rendering (Stage 1 Draft ->
  User Review -> Stage 2 Final 1080p master), enforce real-time 15->30 FPS cadence,
  and perform mandatory post-export visual & audio-sync verification.
---

# Frame-Gen Studio — Video Rendering & Two-Stage Master Skill

Load this skill whenever authoring `projects/<id>/project.json` or running `render`, `videogen generate`, `framegen run`, or `export`.

---

## 1. Real-Time `15 → 30 FPS` Cadence (Zero Slow-Mo, Zero Judder)

- Always set every Wan 2.2 shot's `sourceFps: 15` and `videoGen.fps: 15`, and match `durationSec` directly to its valid `4k + 1` frame count:
  - `49f` → `3.27 s` | `53f` → `3.53 s` | `57f` → `3.73 s` | `65f` → `4.27 s` | `69f` → `4.53 s` | `73f` → `4.80 s` | `81f` → `5.33 s`
- With Vulkan RIFE `v4.26 M=1` (`15 → 30.0 FPS`), every frame maps cleanly `1:1` into a `30 FPS` MP4 — zero sluggish slow-motion legs and zero 3:2 frame-duplication judder!
- **Never stretch a 49-frame clip across 5+ seconds.**

## 2. Hybrid Motion Mode Selection (Per Shot)

| Shot Motion Type | Recommended Mode | Key Rules |
| :--- | :--- | :--- |
| **Lower-end GPUs (`6–11 GB` VRAM or `16–23 GB` RAM)** | **Low-VRAM Wan 2.2 `TI2V-5B`** (`model: "wan2.2-ti2v-5b"`, pass `--low-vram`) | Single-stage 5B dense model (`Wan22ImageToVideoLatent`, `832×480` mod-32, `steps: 20, cfg: 5.0, shift: 8.0`, `uni_pc`, NO 14B LightX2V LoRA, NO `endImage`). Runs `--lowvram` + CPU UMT5-XXL + tighter `VAEDecodeTiled`, followed by RIFE `15→30 FPS` + `2× Real-ESRGAN`! |
| **Continuous travel, gallops, runs, side-tracking pans past buildings** | **Pure Single-Frame I2V** (`inputImage` ONLY, omit `endImage`) | Lets rigid landmarks pan smoothly off-screen at full speed with zero castle/cottage shrinking or morphing! Keep `shakePx: 0` on wide tracking shots. |
| **In-place actions & dramatic state/lighting changes** | **Pixel-Locked FLF2V** (`inputImage` + `endImage`) | Keep background landmarks 100% pixel-locked at identical scale & position between `hero_0Na` and `hero_0Nb`. |
| **Single-speaker human dialogue close-ups** | **Native Wan 2.2 S2V-14B** (`mode: "s2v"`, `inputImage` + `inputAudio`) | Unobstructed front-3/4 face, real-time length up to `97f` (`~6s`), auto-skips redundant post-pass lip-sync on Stage 2 Final! |
| **Unbroken walk-in → speech cut** | **Pixel-Exact Last-Frame Chaining** | Copy Shot $N$'s last generated frame (`00NN.png`) as Shot $N+1$'s `inputImage`. |

## 3. Non-Human / Animated Creature Rule (`--skip-lipsync`)

- For animals, puppies, kittens, dragons, robots, or stylized non-human characters, **ALWAYS pass `--skip-lipsync`** during Stage 2 Final so `latentsync` never attempts human face warping on non-human snouts!

## 4. Two-Stage Render Execution

Always preview with `--dry-run --json` first, then run **Stage 1 Draft** before **Stage 2 Final**:

```bash
# Stage 1 — Fast Draft (832x480, 4-step LoRA on 14B OR add --low-vram for 6-11 GB TI2V-5B GPUs -> fast RIFE 30 FPS -> 720p MP4)
agy-node scripts/studio-cli.mjs render --project <id> --stage draft --with-rife [--low-vram] --dry-run --json
agy-node scripts/studio-cli.mjs render --project <id> --stage draft --with-rife [--low-vram]
```

### Mandatory User Review Gate
1. Watch and listen to the exported draft `.mp4` via `read_file` first! Verify motion pacing, rigid landmarks, voice timbre, and exact SFX timestamps.
2. Present the clickable `file:///` draft `.mp4` link to the user and **STOP & ASK** whether to revise anything or proceed to Stage 2 Final. **Never run Stage 2 unprompted.**

```bash
# Stage 2 — Full-Quality 1080p Cinema Master (1024x576 20-step un-distilled 14B on 16 GB+ GPUs, OR add --low-vram for TI2V-5B on 6-11 GB GPUs -> RIFE 30 FPS -> 2x Real-ESRGAN -> Filmic + Halation -> 1080p MP4)
agy-node scripts/studio-cli.mjs render --project <id> --stage final [--low-vram] [--skip-lipsync] --dry-run --json
agy-node scripts/studio-cli.mjs render --project <id> --stage final [--low-vram] [--skip-lipsync]
```

*(Note: 8 un-distilled 20-step `1024×576` shots + `2×` Real-ESRGAN take ~2–3 hours on a 16 GB discrete GPU; pass `--fast-lora` only if the user explicitly asks for faster 4-step `1080p` turnaround.)*

## 5. Mandatory Post-Export Watch Audit

After **every** Draft or Final MP4 export:
1. Open and watch/listen to the `.mp4` directly with `read_file` (or sample frames + audio if `> 100 MB`).
2. Verify:
   - Rigid background landmarks (zero morphing/shrinking/shifting sides),
   - Real-time crisp motion (zero slow-mo legs),
   - Every SFX cue stops immediately when its visual action stops (e.g., hoofbeats stop when riders stop),
   - Zero overlapping voices, zero shot-boundary voice bleed, balanced BGM ducking, and `"subtitles": []` when spoken narration exists.
3. Commit updated project files atomically via `agy-node scripts/vcs.mjs commit -m "..."`.
