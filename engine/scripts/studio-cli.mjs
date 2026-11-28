#!/usr/bin/env node
/**
 * Frame-Gen Studio Zero-Dependency CLI Wrapper (`scripts/studio-cli.mjs`)
 *
 * Runs directly on Antigravity's built-in `agy-node` (or system `node`) with ZERO
 * external `node`, `pnpm`, `tsx`, or `vite` installation required!
 *
 * Usage:
 *   agy-node scripts/studio-cli.mjs doctor --json
 *   agy-node scripts/studio-cli.mjs config get
 *   agy-node scripts/studio-cli.mjs framegen setup --engine all --with-upscaler
 *   agy-node scripts/studio-cli.mjs videogen setup --mode i2v --gpu auto --save-config
 *   agy-node scripts/studio-cli.mjs voice-clone setup --repo <github-url>
 *   agy-node scripts/studio-cli.mjs render --project <id> --stage draft --with-rife
 *   agy-node scripts/studio-cli.mjs dev [--port 5173]
 *   agy-node scripts/studio-cli.mjs typecheck
 *   agy-node scripts/studio-cli.mjs test [filter]
 */

import fs from 'node:fs';
import path from 'node:path';
import { spawnSync } from 'node:child_process';
import { register } from 'node:module';
import { fileURLToPath, pathToFileURL } from 'node:url';

const __filename = fileURLToPath(import.meta.url);
const __dirname = path.dirname(__filename);
const ENGINE_ROOT = path.resolve(__dirname, '..');

function runTypecheck() {
  const tscCandidates = [
    path.join(ENGINE_ROOT, 'vendor', 'typescript', 'lib', 'tsc.js'),
    path.join(ENGINE_ROOT, 'node_modules', 'typescript', 'lib', 'tsc.js'),
  ];
  const tscPath = tscCandidates.find((p) => fs.existsSync(p));
  if (!tscPath) {
    console.error('[studio-cli] TypeScript compiler not found in vendor/ or node_modules/.');
    return false;
  }
  const tsconfigPath = path.join(ENGINE_ROOT, 'tsconfig.json');
  const res = spawnSync(process.execPath, [tscPath, '--noEmit', '-p', tsconfigPath], {
    cwd: ENGINE_ROOT,
    stdio: 'inherit',
    env: { ...process.env, ELECTRON_RUN_AS_NODE: '1' },
  });
  return res.status === 0;
}

async function runZeroDepDevServer(args) {
  let port = 5173;
  let host = '127.0.0.1';
  let project = '';
  for (let i = 0; i < args.length; i++) {
    if (args[i] === '--port' && args[i + 1]) port = Number(args[++i]) || 5173;
    else if (args[i] === '--host' && args[i + 1]) host = args[++i];
    else if (args[i] === '--project' && args[i + 1]) project = args[++i];
  }

  register(pathToFileURL(path.join(__dirname, 'ts-loader-hooks.mjs')).href);
  const { startStudioHttpServer } = await import(
    pathToFileURL(path.join(ENGINE_ROOT, 'src', 'cli', 'server.ts')).href
  );

  const distDir = path.join(ENGINE_ROOT, 'dist');
  const handle = await startStudioHttpServer(ENGINE_ROOT, {
    distDir,
    host,
    port,
  });

  const query = project ? `/?project=${encodeURIComponent(project)}` : '/';
  console.log(`Frame-Gen Studio running at http://${handle.host}:${handle.port}${query}`);

  await new Promise((resolve) => {
    const shutdown = () => {
      void handle.close().finally(resolve);
    };
    process.once('SIGINT', shutdown);
    process.once('SIGTERM', shutdown);
  });
  return 0;
}

async function main() {
  const args = process.argv.slice(2);
  const cmd = args[0] || '--help';

  if (cmd === 'typecheck') {
    process.exitCode = runTypecheck() ? 0 : 1;
    return;
  }

  if (cmd === 'dev') {
    const hasVite = fs.existsSync(path.join(ENGINE_ROOT, 'node_modules', 'vite', 'package.json'));
    if (!hasVite) {
      process.exitCode = await runZeroDepDevServer(args.slice(1));
      return;
    }
  }

  // Register pure-JS TypeScript + vendor-fallback loader hooks so src/cli/index.ts runs with zero node_modules
  register(pathToFileURL(path.join(__dirname, 'ts-loader-hooks.mjs')).href);
  const { runCli } = await import(
    pathToFileURL(path.join(ENGINE_ROOT, 'src', 'cli', 'index.ts')).href
  );
  const exitCode = await runCli(args, { repoRoot: ENGINE_ROOT });
  process.exitCode = exitCode;
}

main().catch((err) => {
  console.error(`[studio-cli] Error: ${err?.stack || err?.message || err}`);
  process.exitCode = 1;
});
