---
name: frame-gen-hero-staging
description: >-
  Plan, generate, visually audit, and get user approval on continuity-locked hero
  keyframes (`assets/hero_*.png`) via Antigravity's built-in `image-generator` subagent
  (zero API key) or `stage-hero` CLI before committing local GPU time to Wan 2.2 video
  diffusion. Enforces strict cross-shot proportional scale, character/wardrobe lock,
  prop & companion permanence, chronological day/night lighting, spatial 180-degree
  geography, continuous timing choreography, and the mandatory Gate 0 Hero Review.
---

# Frame-Gen Studio — Hero Photo Generation & Continuity Skill

Load this skill **before generating any hero still or starting any new I2V/S2V video scene** in any Frame-Gen Studio workspace (`<workspace>`).

> [!IMPORTANT]
> **Mandatory Gate 0 — Hero Stills First → User Approval (Before VideoGen)**:
> - Unless the user explicitly says they do **not** want to review hero images (e.g., *"skip hero check"*, *"don't ask me about hero images"*, *"go straight to video"*), **ALWAYS generate ONLY the master design/anchor image + shot hero stills FIRST**, visually self-audit every still, present them to the user with clickable links, and **STOP & WAIT for user approval** before running Wan 2.2, RIFE, or MP4 export.
> - **Why**: Staging 4–6 2K hero stills takes **~1–2 minutes**, whereas animating them with local Wan 2.2 + RIFE takes **10–25+ minutes**. Fixing a character face, object scale, prop design, or camera angle at Gate 0 saves >90% of wasted GPU time.

---

## 1. Pre-Staging Continuity Blueprint (Plan Before Calling `stage-hero`)

Never call `stage-hero` shot-by-shot from loose ad-hoc prompts. First lock a concise **Hero Continuity Blueprint** covering every shot in the sequence:

1. **Cast, Wardrobe & Rendering Style Bible**:
   - Lock exact visual identity per character: age/species, face/hair/fur markings, exact clothing/accessories (collar & bell, earrings, cap, shoes, belt), and exact rendering medium (*photoreal live-action cinema*, *Pixar/DreamWorks 3D CGI*, *2004 PS2 low-poly*, *cel-shaded anime*). Never let a character drift between stylized and photoreal across cuts.
2. **Proportional Scale Lock (Big Stays Big!)**:
   - **If an object, landmark, furniture piece, vehicle, or celestial character is big in Shot 1, it MUST stay proportionally big in Shot 2, Shot 3, etc.** (accounting naturally for camera distance/focal length, never shrinking or ballooning relative to characters on the same depth plane!).
   - Anchor every recurring prop/building against your lead character's height:

| Element Type | Proportional Scale Rule | Continuity Bug to Prevent |
| :--- | :--- | :--- |
| **Doorways & Archways** | Clearly taller and wider than characters walking under/through them (`~1.4×–2.5×` character height). | Archway towering over a kitten in Shot 1 then shrinking to waist-high in Shot 2. |
| **Fountains, Statues & Trees** | Lock exact tier count, basin diameter, and height ratio vs. characters across every angle. | 1-tier birdbath in Shot 5 suddenly mutating into a tall 3-tier stone fountain in Shot 6. |
| **Tables, Desks & Counters** | Waist-to-chest height (`~40–65%` of standing adult height); chairs/sofas knee-to-hip height. | Tables taller than characters or sofas changing cushion height between OTS cuts. |
| **Vehicles (Cars, Carriages, Bikes)** | Full-sized cars clearly longer/wider than a standing person's height (`~1.8×–2.8×`); roofs near adult head height. | Toy-sized cars behind characters or vehicle scale changing between wide and medium shots. |
| **Pets, Companions & Handheld Props** | Pets, cups, books, tools, and weapons maintain identical relative proportions to hands/bodies across every cut. | Handheld prop shrinking/enlarging or pet growing to dog size in a close-up. |
| **Celestial / Sky Elements** | Moon/sun size, face style, glow, and accessories (e.g. nightcap) stay locked unless an intentional story beat changes them. | Moon shifting size, style, or gaining/losing a hat out of story order. |

3. **Chronological Day/Night & Lighting Progression**:
   - Lock the time of day on every shot so it progresses logically forward:
     `Dawn / Morning → Midday / Afternoon → Golden Hour / Sunset / Dusk → Twilight / Night → (next day) Dawn / Morning`.
   - **Never** jump backwards or erratically (e.g., `Night → Midday → Morning`) unless explicitly framed as a flashback or dream.
   - Lock practical light sources and color temperature across reverse angles (e.g., warm tungsten table lamp on right, overhead hallway light, glowing street lantern on left, starry indigo ambient fill) so shadows and rim lights match seamlessly across every cut.
4. **In-Scene Object, Prop & Companion Permanence (No Vanishing Items)**:
   - Items, furniture, vehicles, open/closed doors, and animal companions present in a location must **never** abruptly vanish or reset state between shots in the same scene.
   - Examples:
     - If a character opens a wooden front door in Shot 3, the door MUST remain open at the exact same angle behind them in Shot 4.
     - If a character dismounts a horse or puts down a bag, keep the horse/bag visible in the background or script its natural exit — never pop it out of existence.
5. **Distinct Locations → Visibly Distinct Backdrops**:
   - Whenever the story moves to a new location (e.g., garden cottage path → moonlit lakeside fountain meadow; indoor living room → outdoor street), visibly change the ground/sky/landmarks so the audience reads the location change immediately, while keeping the same rendering style, character proportions, and time-of-day lighting.
6. **Spatial Geography & 180-Degree Axis Consistency**:
   - Lock screen-left / screen-right geography before staging:
     - Lock direction of travel (e.g., character walks left → right along the path in Shot 1 and arrives from left → right at the archway in Shot 2).
     - Lock room layout and door hinge sides (e.g., left-hinged door, terrarium on left wall, bamboo blinds on right wall, sofa on right).
     - Lock eyelines in dialogue OTS pairs (Speaker A on left looking right; Speaker B on right looking left).
7. **Real-Time `15 → 30 FPS` Pacing & Hybrid I2V vs. Pixel-Locked FLF2V Staging (Zero Slow-Mo, Zero Morphing Landmarks!)**:
   - **True `1.0×` Native Frame Cadence (NEVER Stretch `49f` Over `5+ s`!)**: Match every shot's `durationSec` directly to its `4k + 1` native Wan 2.2 frame count at **`sourceFps: 15`** (`49f = 3.27 s`, `57f = 3.73 s`, `65f = 4.33 s`, `73f = 4.87 s`, `81f = 5.33 s`, `85f = 5.60 s`) so Vulkan RIFE `M=1` (`15 → 30.0 FPS`) delivers exact 1:1 frames into a `30 FPS` MP4 with zero slow-motion legs and zero 3:2 frame-duplication judder!
   - **Hybrid Mode Rule — Pick the Right Motion Mode Per Shot**:
     - **Pure Single-Frame I2V (Start Hero ONLY, omit `endImage`)** for **continuous gallops, runs, dismount/arrival transitions, and side-tracking pans past buildings/landmarks**: Never ask FLF2V to shrink a castle or shift a cottage from screen-right to screen-left between `a` and `b` — doing so causes buildings to breathe/warp or slide unnaturally across the frame and forces running hooves to slow down to hit Frame `N`'s pose! Let pure I2V pan rigid landmarks cleanly off-screen at full natural speed.
     - **Pixel-Locked `FLF2V` (`inputImage` + `endImage`)** strictly for **in-place physical actions & dramatic state/lighting transformations** where the camera and background landmarks stay **100% pixel-locked at identical scale and screen position** between `hero_0Na` and `hero_0Nb` (e.g., owl eyes snapping open in a tree hollow, dragon fireball blast, plucking a thorn amid golden sparkles, storm stripping lanterns off a lit tree, confetti celebration).
     - **Native Wan 2.2 S2V-14B (`mode: "s2v"`)** for single-speaker dialogue close-ups (unobstructed front-3/4 face, no `endImage`), and **pixel-exact last-frame chaining** (`00NN.png` → Shot $N+1$ `inputImage`) for unbroken single-camera walk-in → speech sequences.
   - **Clean Motion Readiness & Audio-Locked Cuts**: Split arrival-on-horseback vs. seated-camp shots cleanly (never teleport-dismount mid-shot while hoofbeats are still playing!), keep `shakePx: 0` on wide tracking shots, and never apply conflicting virtual zoom against background perspective.

---

## 2. Master-Anchor-First Multi-Reference Staging Workflow

Always build references in **three crisp waves** (`Master → Primary / Start Stills → FLF2V End Stills`):

### Wave 1 — Master Visual Anchor (1 Image, Inspect First!)
- **Multi-location / 3D / Anime / Character-driven stories**: Stage ONE **Master Character & Prop Design Sheet** (`projects/<id>/assets/ref_<subject>_sheet.png`, `2K`, `16:9`) containing every lead character (front 3/4 + walking 3/4) and every recurring hero prop (archway, fountain, vehicle, sky-ship, landmark) in the target art style.
- **Single-room / Live-action dialogue scenes**: Stage ONE **Master Establishing / Two-Shot Plate** (`projects/<id>/assets/hero_master.png`, `2K`, `16:9`) locking exact room architecture, lighting, furniture scale, and wardrobe.
- Inspect the Master Anchor via `read_file` right away. If likeness, proportions, or art direction aren't nailed here, fix it first (or refine with `--previous-id <interactionId>`) before fanning out to shots!

### Wave 2A — Parallel Primary & FLF2V Start Hero Stills (`hero_0Na_*.png`)
- Stage independent Start / S2V hero stills **in parallel** (`stage-hero` is cloud-side and never touches your local GPU).
- **Default Zero-API-Key Path (`image-generator` Subagents — Recommended)**: Use parallel Antigravity **`image-generator` subagents** (keep concurrent batches at **`≤ 4`** to avoid burst rate limits), explicitly referencing `projects/<id>/assets/ref_master_sheet.png` (and the `a` start frame for `b` end frames), then normalize every saved image to `1024×576` lossless 24-bit RGB PNG (`colorType === 2`, alpha stripped). Works with **zero API key**!
- **Optional CLI Power Mode (`stage-hero`)**: When `GEMINI_API_KEY` is configured in `.env`, you can also call `agy-node scripts/studio-cli.mjs stage-hero` (or `pnpm studio stage-hero`), passing full workspace-relative paths (`--out projects/<id>/assets/hero_01a_<name>.png`) and up to 14 labeled `--ref` inputs:
  1. The **Master Sheet / Anchor** (locks style, fur/skin/wardrobe, lighting),
  2. Any **source character photo or original storyboard beat frame**, AND
  3. Any **adjacent shot's already-staged hero still** whenever two shots share an exact room, doorway, or hero prop.

### Wave 2B — Parallel FLF2V End Hero Stills (`hero_0Nb_*.png`, Anchored on `a` + Master!)
- Once every Start Hero (`0Na`) passes visual inspection, stage each matching **FLF2V End Hero (`0Nb`)** passing **BOTH `Master=ref_master_sheet.png` AND `Start=hero_0Na_*.png`** as references!
- Explicitly specify whether the background camera stays **pixel-locked** (for dramatic lighting/weather/celebration transformations) or **sweeps/recedes** (for high-speed travel past landmarks), ensuring unmistakable physical displacement from `a → b` while keeping characters, wardrobe, and prop scales 100% locked.

```powershell
# Example: Wave 1 Master Sheet / Anchor
pnpm studio stage-hero `
  --project my-scene `
  --model gemini-3-pro-image `
  --out projects/my-scene/assets/ref_master_sheet.png `
  --ref projects/my-scene/refs/source_ref_1.png `
  --aspect 16:9 --size 2K `
  --prompt "..."

# Example: Wave 2 Shot Hero Still anchored on Master + Adjacent Shot
pnpm studio stage-hero `
  --project my-scene `
  --model gemini-3-pro-image `
  --out projects/my-scene/assets/hero_02_action.png `
  --ref projects/my-scene/assets/ref_master_sheet.png `
  --ref projects/my-scene/assets/hero_01_establish.png `
  --aspect 16:9 --size 2K `
  --prompt "... Keep exact character scale, prop proportions, lighting, and room layout from reference 1 and 2. Zero text, zero speech bubbles, no watermarks, no HUD."
```

- **Model Selection**:
  - `gemini-nano-banana-2.1`: sharpest photoreal live-action likeness (up to 14 refs).
  - `gemini-3-pro-image`: top choice for Pixar 3D CGI, stylized animation, and multi-prop design sheets.
- **Zero Baked Text / UI**: Every hero prompt MUST explicitly forbid baked text, labels, speech bubbles, subtitles, watermarks, and HUDs (`"zero text, zero speech bubbles, no watermarks, no HUD"`). All titles, subtitles, and HUDs are rendered crisply by the Studio compositor post-interpolation.
- **24-Bit RGB Guarantee**: `stage-hero` automatically writes lossless 24-bit RGB PNG (`colorType === 2`, alpha stripped), ensuring downstream ComfyUI + Vulkan `rife-ncnn-vulkan` never hit RGBA stride corruption.

---

## 3. Mandatory Pre-Review Self-Audit Checklist (Before Showing the User)

Before presenting the hero stills at Gate 0, open **EVERY** generated `assets/hero_*.png` side-by-side via `read_file` and verify all **8 checks**. Re-stage any still that fails *before* asking the user to review:

1. **Proportional Scale Continuity**: Compare every shared object (doorways, archways, fountains, tables, sofas, vehicles, moon, pets) across consecutive stills — big objects stay big, small objects stay small relative to characters.
2. **Character & Wardrobe Lock**: Identical face/eyes/hair/fur, stripes/markings, collar/bell/jewelry, outfit, and rendering style across all shots.
3. **Prop & Environment Permanence**: Identical prop structure (same number of fountain tiers, same doorway/hinge side, same room furniture), no magically vanishing or morphing props.
4. **Spatial Geography & Direction**: Left/right placement, walking direction, and OTS eyelines stay consistent across every cut.
5. **Day/Night & Lighting Continuity**: Chronological time of day, consistent sky mood, practical lamp colors, and shadow direction.
6. **Wan 2.2 Motion Readiness**: Clean unobstructed starting pose with room to move in the scripted direction; large clear face for any S2V lip-sync shot; no clipped limbs or awkward foreground blocks (unless intentional OTS).
7. **Timing & Story Beat Alignment**: Each still matches its planned timestamp window, narration/dialogue beat, and audio cues seamlessly.
8. **Clean Pixels**: Zero baked text/speech bubbles/watermarks, zero extra limbs/tails, lossless `colorType === 2` 24-bit RGB PNG.

---

## 4. Gate 0 User Handoff (STOP & Wait for Approval)

Once all hero stills pass your self-audit:
1. Present a concise shot-by-shot table showing:
   - Clickable `file:///` links to the master sheet and every `hero_*.png`,
   - Exact shot time window (`0.0–3.0 s`, etc.) and planned motion/dialogue beat,
   - Any planned pixel-exact last-frame chains (so the user knows why a continuous follow-up shot reuses the prior shot's end frame).
2. **STOP and explicitly ask the user**:
   > *"Please check the hero stills above — do the character likeness, object proportions, continuity, and framing look good to proceed to Stage 1 Draft video generation, or would you like me to tweak/re-stage any shot first?"*
3. **Do NOT launch Wan 2.2, RIFE, or MP4 export until the user approves** (unless the user explicitly opted out of hero review upfront!).
