#!/usr/bin/env node
/**
 * ensure_engine.mjs — Standalone Zero-Dependency Engine Scaffolder & Workspace Resolver
 * for Frame-Gen Studio.
 *
 * Runs on Antigravity's built-in `agy-node` (or system `node`) with ZERO external
 * dependencies (no global `node`, `pnpm`, `npm`, `python`, or `git` required).
 *
 * Storage Separation Design:
 * - The plugin bundle `<plugin-root>/engine/` stays tiny (< 10 MB) and holds only
 *   engine source, prebuilt `dist/`, pure-JS `vendor/` shims, and 1 starter template.
 * - Heavy GPU assets (ComfyUI + Python venv + Wan 2.2 weights + `voice_cloner`)
 *   live ONCE in the user's shared persistent `runtimeDir` (configured in
 *   `StudioUserConfig` / `VIDEOGEN_RUNTIME_DIR`) and are NEVER duplicated across
 *   conversations or workspaces.
 *
 * Resolution Order:
 * 1. `--in-place`: uses `<plugin-root>/engine/` directly.
 * 2. Existing Workspace (`--workspace <dir>` or `process.cwd()`): if `<dir>/src/core/schema.ts`
 *    exists (and is not `<plugin-root>/engine`), syncs `vendor/` & `scripts/` without
 *    touching user `projects/`, `exports/`, or `.runtime/` (`source: 'workspace'`).
 * 3. Explicit Scaffold (`--scaffold` + `--workspace <dir>`): copies `<plugin-root>/engine/`
 *    into `<dir>` (`source: 'scaffolded_from_bundled_engine'`).
 * 4. Default Isolated Conversation Scratch Workspace:
 *    Copies `<plugin-root>/engine/` into
 *    `<appDataDir>/brain/<conversation-id>/scratch/frame-gen-studio` so each session
 *    stays cleanly isolated while automatically reusing the shared persistent GPU runtime!
 */

import fs from 'node:fs';
import os from 'node:os';
import path from 'node:path';
import { fileURLToPath } from 'node:url';

const __dirname = path.dirname(fileURLToPath(import.meta.url));
const PLUGIN_ROOT = path.resolve(__dirname, '..');

function isEngineRoot(dir) {
  return Boolean(dir) && fs.existsSync(path.join(dir, 'src', 'core', 'schema.ts'));
}

const BUNDLED_ENGINE_DIR = isEngineRoot(path.join(PLUGIN_ROOT, 'engine'))
  ? path.join(PLUGIN_ROOT, 'engine')
  : PLUGIN_ROOT;

const SKIP_DIRS = new Set([
  'node_modules',
  '.runtime',
  'exports',
  '.git',
  '.cache',
  '.voiceover-cache',
  'dist-plugin',
  '__pycache__',
]);
const ALWAYS_UPDATE_FILES = new Set(['package.json', 'tsconfig.json', 'vite.config.ts']);

export function getDefaultScratchEngineDir() {
  const appDataDir =
    process.env.ANTIGRAVITY_APP_DATA_DIR ||
    path.join(os.homedir(), '.gemini', 'antigravity');
  const conversationId =
    process.env.ANTIGRAVITY_CONVERSATION_ID || 'default-session';
  return path.resolve(
    appDataDir,
    'brain',
    conversationId,
    'scratch',
    'frame-gen-studio',
  );
}

function copyTreeSync(srcDir, destDir, overwrite = true, copiedFiles = null) {
  fs.mkdirSync(destDir, { recursive: true });
  for (const entry of fs.readdirSync(srcDir, { withFileTypes: true })) {
    if (SKIP_DIRS.has(entry.name)) continue;
    const srcPath = path.join(srcDir, entry.name);
    const destPath = path.join(destDir, entry.name);

    if (entry.isDirectory()) {
      const forceDir =
        entry.name === 'vendor' || entry.name === 'scripts' || entry.name === 'dist';
      copyTreeSync(srcPath, destPath, overwrite || forceDir, copiedFiles);
    } else if (entry.isFile()) {
      if (overwrite || !fs.existsSync(destPath) || ALWAYS_UPDATE_FILES.has(entry.name)) {
        try {
          fs.copyFileSync(srcPath, destPath);
          if (copiedFiles) copiedFiles.push(destPath);
        } catch {
          // Ignore locked identical files
        }
      }
    }
  }
}

function ensureRuntimeSubdirs(dir) {
  fs.mkdirSync(path.join(dir, 'exports'), { recursive: true });
  fs.mkdirSync(path.join(dir, 'projects'), { recursive: true });
}

export function ensureEngine({
  workspace,
  scaffold = false,
  inPlace = false,
} = {}) {
  const resolvedPluginEngine = path.resolve(BUNDLED_ENGINE_DIR);

  if (inPlace) {
    ensureRuntimeSubdirs(resolvedPluginEngine);
    return {
      workspace: resolvedPluginEngine,
      source: 'plugin_in_place',
      pluginRoot: PLUGIN_ROOT,
    };
  }

  const candidate = workspace ? path.resolve(workspace) : process.cwd();

  if (
    !scaffold &&
    candidate !== resolvedPluginEngine &&
    isEngineRoot(candidate)
  ) {
    // Sync pure-JS vendor & scripts if bundled inside plugin engine
    for (const sub of ['vendor', 'scripts']) {
      const srcSub = path.join(resolvedPluginEngine, sub);
      if (fs.existsSync(srcSub)) {
        copyTreeSync(srcSub, path.join(candidate, sub), false);
      }
    }
    ensureRuntimeSubdirs(candidate);
    return {
      workspace: candidate,
      source: 'workspace',
      pluginRoot: PLUGIN_ROOT,
    };
  }

  if (scaffold && workspace) {
    const dest = path.resolve(workspace);
    const copied = [];
    copyTreeSync(resolvedPluginEngine, dest, true, copied);
    ensureRuntimeSubdirs(dest);
    return {
      workspace: dest,
      source: 'scaffolded_from_bundled_engine',
      copiedFiles: copied.length,
      pluginRoot: PLUGIN_ROOT,
    };
  }

  // Default: isolated conversation scratch directory
  const scratchDir = getDefaultScratchEngineDir();
  const overwrite = !isEngineRoot(scratchDir);
  const copied = [];
  copyTreeSync(resolvedPluginEngine, scratchDir, overwrite, copied);
  ensureRuntimeSubdirs(scratchDir);
  return {
    workspace: scratchDir,
    source: overwrite ? 'scratch_scaffolded' : 'scratch_reused',
    copiedFiles: copied.length,
    pluginRoot: PLUGIN_ROOT,
  };
}

function parseArgs(argv) {
  const opts = { workspace: undefined, scaffold: false, inPlace: false, json: false };
  for (let i = 0; i < argv.length; i++) {
    const a = argv[i];
    if (a === '--workspace' && argv[i + 1]) opts.workspace = argv[++i];
    else if (a === '--scaffold') {
      opts.scaffold = true;
      if (argv[i + 1] && !argv[i + 1].startsWith('--') && !opts.workspace) {
        opts.workspace = argv[++i];
      }
    } else if (a === '--in-place') opts.inPlace = true;
    else if (a === '--json') opts.json = true;
  }
  return opts;
}

if (path.resolve(process.argv[1] || '') === path.resolve(fileURLToPath(import.meta.url))) {
  const opts = parseArgs(process.argv.slice(2));
  const res = ensureEngine(opts);
  if (opts.json) {
    console.log(JSON.stringify(res, null, 2));
  } else {
    console.log(`Engine ready at: ${res.workspace} (source=${res.source})`);
  }
}
