#!/usr/bin/env node
/**
 * Frame-Gen Studio VCS Helper (`scripts/vcs.mjs`)
 *
 * Automatically selects native `git` when installed, or falls back seamlessly
 * to the bundled pure-JS `isomorphic-git` engine (`vendor/isomorphic-git/index.mjs`)
 * so real `.git` repositories and atomic commits work even without Git installed.
 *
 * Usage:
 *   agy-node scripts/vcs.mjs check
 *   agy-node scripts/vcs.mjs init
 *   agy-node scripts/vcs.mjs status
 *   agy-node scripts/vcs.mjs commit -m "feat(project): add new scene"
 *   agy-node scripts/vcs.mjs log [-n 5]
 */

import { spawnSync } from 'node:child_process';
import fs from 'node:fs';
import path from 'node:path';
import { fileURLToPath, pathToFileURL } from 'node:url';

const __dirname = path.dirname(fileURLToPath(import.meta.url));
const ENGINE_ROOT = fs.existsSync(path.resolve(__dirname, '../vendor'))
  ? path.resolve(__dirname, '..')
  : path.resolve(__dirname, '../engine');

async function loadIsoGit() {
  const candidates = [
    path.join(ENGINE_ROOT, 'vendor', 'isomorphic-git', 'index.mjs'),
    path.resolve(__dirname, '..', 'vendor', 'isomorphic-git', 'index.mjs'),
  ];
  for (const isoPath of candidates) {
    if (fs.existsSync(isoPath)) {
      const mod = await import(pathToFileURL(isoPath).href);
      return mod.default;
    }
  }
  return null;
}

function hasNativeGit(forceIsomorphic = false) {
  if (forceIsomorphic || process.env.FRAMEGEN_FORCE_ISOMORPHIC_GIT === '1') {
    return false;
  }
  const res = spawnSync('git', ['--version'], { encoding: 'utf8', stdio: 'pipe' });
  return res.status === 0;
}

function ensureUserIdentity(cwd) {
  const checkEmail = spawnSync('git', ['config', 'user.email'], { cwd, encoding: 'utf8' });
  if (checkEmail.status !== 0 || !checkEmail.stdout.trim()) {
    spawnSync('git', ['config', 'user.name', 'Frame-Gen Studio Agent'], { cwd });
    spawnSync('git', ['config', 'user.email', 'agent@frame-gen-studio.local'], { cwd });
  }
}

async function main() {
  const rawArgs = process.argv.slice(2);
  const forceIsoIdx = rawArgs.indexOf('--force-isomorphic');
  const forceIsomorphic = forceIsoIdx !== -1;
  if (forceIsomorphic) rawArgs.splice(forceIsoIdx, 1);

  let dir = process.cwd();
  const dirIdx = rawArgs.indexOf('--dir');
  if (dirIdx !== -1 && rawArgs[dirIdx + 1]) {
    dir = path.resolve(rawArgs[dirIdx + 1]);
    rawArgs.splice(dirIdx, 2);
  } else if (
    !fs.existsSync(path.join(dir, '.git')) &&
    !fs.existsSync(path.join(dir, 'src')) &&
    fs.existsSync(path.join(ENGINE_ROOT, 'src'))
  ) {
    dir = ENGINE_ROOT;
  }

  const cmd = rawArgs[0] || 'status';
  const useNative = hasNativeGit(forceIsomorphic);
  const backend = useNative ? 'native-git' : 'isomorphic-git';
  const isoGit = await loadIsoGit();

  if (cmd === 'check') {
    console.log(
      JSON.stringify(
        {
          backend,
          nativeGitAvailable: useNative,
          isomorphicGitAvailable: Boolean(isoGit),
          dir,
        },
        null,
        2,
      ),
    );
    return;
  }

  if (!useNative && !isoGit) {
    throw new Error(
      'Neither native `git` nor bundled `vendor/isomorphic-git` is available. Install Git or run from the packaged plugin engine.',
    );
  }

  if (cmd === 'init') {
    if (useNative) {
      if (!fs.existsSync(path.join(dir, '.git'))) {
        const res = spawnSync('git', ['init'], { cwd: dir, encoding: 'utf8' });
        if (res.status !== 0) throw new Error(res.stderr || 'git init failed');
      }
      ensureUserIdentity(dir);
    } else {
      await isoGit.init({ dir });
    }
    console.log(`[vcs:${backend}] Repository initialized at ${dir}`);
    return;
  }

  if (cmd === 'status') {
    if (useNative && fs.existsSync(path.join(dir, '.git'))) {
      const res = spawnSync('git', ['status', '--short'], { cwd: dir, encoding: 'utf8' });
      console.log(`[vcs:${backend}] status in ${dir}:`);
      console.log(res.stdout.trim() || 'Clean working tree.');
    } else {
      const st = await isoGit.status({ dir });
      console.log(`[vcs:${backend}] status in ${dir} (initialized=${st.initialized}):`);
      if (st.changes.length === 0) {
        console.log('Clean working tree.');
      } else {
        for (const c of st.changes) {
          console.log(` ${c.status.padEnd(10)} ${c.path}`);
        }
      }
    }
    return;
  }

  if (cmd === 'add') {
    if (useNative && fs.existsSync(path.join(dir, '.git'))) {
      const targets = rawArgs.slice(1).length > 0 ? rawArgs.slice(1) : ['-A'];
      const res = spawnSync('git', ['add', ...targets], { cwd: dir, encoding: 'utf8' });
      if (res.status !== 0) throw new Error(res.stderr || 'git add failed');
      console.log(`[vcs:${backend}] Staged files.`);
    } else {
      const entries = await isoGit.addAll({ dir });
      console.log(`[vcs:${backend}] Staged ${entries.length} files.`);
    }
    return;
  }

  if (cmd === 'commit') {
    let msg = 'chore: update frame-gen studio project';
    const mIdx = rawArgs.findIndex((a) => a === '-m' || a === '--message');
    if (mIdx !== -1 && rawArgs[mIdx + 1]) {
      msg = rawArgs[mIdx + 1];
    } else if (rawArgs[1]) {
      msg = rawArgs.slice(1).join(' ');
    }

    if (useNative) {
      if (!fs.existsSync(path.join(dir, '.git'))) {
        spawnSync('git', ['init'], { cwd: dir, encoding: 'utf8' });
      }
      ensureUserIdentity(dir);
      spawnSync('git', ['add', '-A'], { cwd: dir, encoding: 'utf8' });
      const statusCheck = spawnSync('git', ['status', '--porcelain'], { cwd: dir, encoding: 'utf8' });
      if (!statusCheck.stdout.trim()) {
        console.log(`[vcs:${backend}] Nothing to commit, working tree clean.`);
        return;
      }
      const res = spawnSync('git', ['commit', '-m', msg], { cwd: dir, encoding: 'utf8' });
      if (res.status !== 0) throw new Error(res.stderr || res.stdout || 'git commit failed');
      console.log(`[vcs:${backend}] ${res.stdout.trim()}`);
    } else {
      const result = await isoGit.commit({ dir, message: msg });
      console.log(
        `[vcs:${backend}] [${result.commitOid.slice(0, 7)}] ${msg} (${result.fileCount} files tracked)`,
      );
    }
    return;
  }

  if (cmd === 'log') {
    let depth = 5;
    const nIdx = rawArgs.indexOf('-n');
    if (nIdx !== -1 && rawArgs[nIdx + 1]) {
      depth = Math.max(1, Number(rawArgs[nIdx + 1]) || 5);
    }
    if (useNative && fs.existsSync(path.join(dir, '.git'))) {
      const res = spawnSync('git', ['log', '--oneline', `-n`, String(depth)], {
        cwd: dir,
        encoding: 'utf8',
      });
      console.log(res.stdout.trim() || '(no commits yet)');
    } else {
      const commits = await isoGit.log({ dir, depth });
      if (!commits || commits.length === 0) {
        console.log('(no commits yet)');
      } else {
        for (const c of commits) {
          console.log(`${c.oid.slice(0, 7)} ${c.message.split('\n')[0]}`);
        }
      }
    }
    return;
  }

  console.error(`Unknown vcs command "${cmd}". Expected: check, init, status, add, commit, log.`);
  process.exit(1);
}

main().catch((err) => {
  console.error(`[vcs] Error: ${err?.message || err}`);
  process.exit(1);
});
