/**
 * Node.js module customization hooks (`module.register`) for Frame-Gen Studio.
 *
 * Allows `agy-node` (or system `node`) to execute Frame-Gen Studio's TypeScript
 * CLI (`src/cli/index.ts`) and tests with ZERO `node_modules` installed by:
 * 1. Resolving ESM `.js` relative specifiers to sibling `.ts` source files (`../core/schema.js` -> `../core/schema.ts`).
 * 2. Resolving bare dependencies (`mp4-muxer`, `dotenv`, `sharp`, `@google/genai`, `vitest`, `isomorphic-git`)
 *    from `node_modules/` if present, otherwise falling back seamlessly to `vendor/` pure-JS shims.
 * 3. Transpiling `.ts` modules on the fly using bundled `vendor/typescript` (or `node_modules/typescript`).
 */

import fs from 'node:fs';
import path from 'node:path';
import { createRequire } from 'node:module';
import { fileURLToPath, pathToFileURL } from 'node:url';

const __dirname = path.dirname(fileURLToPath(import.meta.url));
const ENGINE_ROOT = path.resolve(__dirname, '..');
const require = createRequire(import.meta.url);

function loadTypeScript() {
  const candidates = [
    path.join(ENGINE_ROOT, 'vendor', 'typescript', 'lib', 'typescript.js'),
    path.join(ENGINE_ROOT, 'node_modules', 'typescript', 'lib', 'typescript.js'),
  ];
  for (const c of candidates) {
    if (fs.existsSync(c)) {
      return require(c);
    }
  }
  return require('typescript');
}

const ts = loadTypeScript();

const VENDOR_FALLBACKS = {
  'mp4-muxer': ['vendor/mp4-muxer/mp4-muxer.mjs'],
  'isomorphic-git': ['vendor/isomorphic-git/index.mjs'],
  vitest: ['vendor/vitest-shim/index.mjs'],
  dotenv: ['vendor/dotenv-shim/index.mjs', 'scripts/shims/dotenv-shim.mjs'],
  sharp: ['vendor/sharp-shim/index.mjs', 'scripts/shims/sharp-shim.mjs'],
  '@google/genai': ['vendor/genai-shim/index.mjs', 'scripts/shims/genai-shim.mjs'],
};

function hasInstalledNodeModule(specifier) {
  const pkgPath = path.join(ENGINE_ROOT, 'node_modules', ...specifier.split('/'), 'package.json');
  return fs.existsSync(pkgPath);
}

function resolveVendorFallback(specifier) {
  const rels = VENDOR_FALLBACKS[specifier];
  if (!rels) return null;
  for (const rel of rels) {
    const abs = path.join(ENGINE_ROOT, rel);
    if (fs.existsSync(abs)) {
      return abs;
    }
  }
  return null;
}

function tryResolveTsFile(candidateBase) {
  const candidates = [];
  if (candidateBase.endsWith('.js')) {
    const stem = candidateBase.slice(0, -3);
    candidates.push(`${stem}.ts`, `${stem}.tsx`, candidateBase);
  } else {
    candidates.push(
      candidateBase,
      `${candidateBase}.ts`,
      `${candidateBase}.mjs`,
      `${candidateBase}.js`,
      path.join(candidateBase, 'index.ts'),
      path.join(candidateBase, 'index.mjs'),
      path.join(candidateBase, 'index.js'),
    );
  }

  for (const c of candidates) {
    if (fs.existsSync(c) && fs.statSync(c).isFile()) {
      return c;
    }
  }
  return null;
}

export async function resolve(specifier, context, nextResolve) {
  if (Object.prototype.hasOwnProperty.call(VENDOR_FALLBACKS, specifier)) {
    if (!hasInstalledNodeModule(specifier)) {
      const fallback = resolveVendorFallback(specifier);
      if (fallback) {
        return {
          url: pathToFileURL(fallback).href,
          shortCircuit: true,
        };
      }
    }
  }

  if (
    (specifier.startsWith('./') || specifier.startsWith('../') || specifier.startsWith('/')) &&
    context.parentURL &&
    context.parentURL.startsWith('file:')
  ) {
    const parentDir = path.dirname(fileURLToPath(context.parentURL));
    const targetBase = specifier.startsWith('/')
      ? path.join(ENGINE_ROOT, specifier)
      : path.resolve(parentDir, specifier);
    const resolvedFile = tryResolveTsFile(targetBase);
    if (resolvedFile) {
      return {
        url: pathToFileURL(resolvedFile).href,
        shortCircuit: true,
      };
    }
  }

  return nextResolve(specifier, context);
}

export async function load(url, context, nextLoad) {
  if (url.startsWith('file:') && (url.endsWith('.ts') || url.endsWith('.tsx'))) {
    const filePath = fileURLToPath(url);
    const rawSource = fs.readFileSync(filePath, 'utf8');
    const transpiled = ts.transpileModule(rawSource, {
      fileName: filePath,
      compilerOptions: {
        target: ts.ScriptTarget.ES2022,
        module: ts.ModuleKind.ESNext,
        moduleResolution: ts.ModuleResolutionKind.Bundler,
        isolatedModules: true,
        sourceMap: false,
      },
    });
    return {
      format: 'module',
      source: transpiled.outputText,
      shortCircuit: true,
    };
  }
  return nextLoad(url, context);
}
