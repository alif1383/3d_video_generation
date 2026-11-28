/**
 * Pure-JS zero-dependency fallback shim for `dotenv` when running under `agy-node`
 * without `node_modules`. Supports `config({ path, override })` and `parse(src)`.
 */
import fs from 'node:fs';
import path from 'node:path';

export function parse(src) {
  const out = {};
  const text = Buffer.isBuffer(src) ? src.toString('utf8') : String(src ?? '');
  for (const rawLine of text.split(/\r?\n/)) {
    const line = rawLine.trim();
    if (!line || line.startsWith('#')) continue;
    const eq = line.indexOf('=');
    if (eq <= 0) continue;
    const key = line.slice(0, eq).trim().replace(/^export\s+/, '');
    let val = line.slice(eq + 1).trim();
    if (
      (val.startsWith('"') && val.endsWith('"')) ||
      (val.startsWith("'") && val.endsWith("'"))
    ) {
      val = val.slice(1, -1);
    }
    out[key] = val;
  }
  return out;
}

export function config(options = {}) {
  const envPath = options.path ? path.resolve(String(options.path)) : path.resolve(process.cwd(), '.env');
  if (!fs.existsSync(envPath)) {
    return { parsed: {} };
  }
  try {
    const parsed = parse(fs.readFileSync(envPath, 'utf8'));
    for (const [k, v] of Object.entries(parsed)) {
      if (options.override || process.env[k] === undefined) {
        process.env[k] = v;
      }
    }
    return { parsed };
  } catch (error) {
    return { error };
  }
}

export default { parse, config };
