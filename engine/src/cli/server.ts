import { createReadStream, existsSync, realpathSync } from 'node:fs';
import { mkdir, readdir, readFile, stat, writeFile } from 'node:fs/promises';
import http, { type IncomingMessage, type ServerResponse } from 'node:http';
import path from 'node:path';
import { resolveProjectThemeId } from '../core/schema.js';
import type { ProjectFrameGenIndex, ProjectManifest } from '../core/types.js';

/* -------------------------------------------------------------------------- */
/* Types & Options                                                            */
/* -------------------------------------------------------------------------- */

export interface StudioProjectSummary {
  id: string;
  title: string;
  theme: string;
  path: string;
}

export interface SavedExportEvent {
  savedPath: string;
  sizeBytes: number;
  filename: string;
}

export interface StudioApiMiddlewareOptions {
  /** Override exports destination directory (defaults to `<repoRoot>/exports`). */
  exportsDir?: string;
  /** Override exact output file path for `POST /api/save-export` (used by CLI `--out`). */
  overrideOutPath?: string;
  /** Maximum upload size in bytes for `POST /api/save-export` (default: 1 GiB). */
  maxUploadBytes?: number;
  /** Callback invoked immediately after a successful `POST /api/save-export`. */
  onExportSaved?: (event: SavedExportEvent) => void;
  /** Callback invoked when `POST /api/export-error` receives an error report. */
  onExportError?: (message: string) => void;
}

export interface StudioHttpServerOptions extends StudioApiMiddlewareOptions {
  /** Static frontend build directory (defaults to `<repoRoot>/dist`). */
  distDir?: string;
  /** Host to bind when using `startStudioHttpServer` (default: `'127.0.0.1'`). */
  host?: string;
  /** Port to bind when using `startStudioHttpServer` (default: `0` for ephemeral port). */
  port?: number;
}

export interface StudioHttpServerHandle {
  server: http.Server;
  host: string;
  port: number;
  url: string;
  close(): Promise<void>;
}

export type ConnectNextFunction = (err?: unknown) => void;

export type StudioConnectMiddleware = (
  req: IncomingMessage,
  res: ServerResponse,
  next: ConnectNextFunction,
) => void;

/* -------------------------------------------------------------------------- */
/* MIME Types & Security Helpers                                              */
/* -------------------------------------------------------------------------- */

const DEFAULT_MAX_UPLOAD_BYTES = 1024 * 1024 * 1024; // 1 GiB

const MIME_TYPES: Readonly<Record<string, string>> = {
  '.html': 'text/html; charset=utf-8',
  '.htm': 'text/html; charset=utf-8',
  '.js': 'application/javascript; charset=utf-8',
  '.mjs': 'application/javascript; charset=utf-8',
  '.css': 'text/css; charset=utf-8',
  '.json': 'application/json; charset=utf-8',
  '.map': 'application/json; charset=utf-8',
  '.png': 'image/png',
  '.jpg': 'image/jpeg',
  '.jpeg': 'image/jpeg',
  '.webp': 'image/webp',
  '.gif': 'image/gif',
  '.svg': 'image/svg+xml',
  '.ico': 'image/x-icon',
  '.wav': 'audio/wav',
  '.mp3': 'audio/mpeg',
  '.ogg': 'audio/ogg',
  '.mp4': 'video/mp4',
  '.webm': 'video/webm',
  '.woff': 'font/woff',
  '.woff2': 'font/woff2',
  '.md': 'text/markdown; charset=utf-8',
  '.txt': 'text/plain; charset=utf-8',
};

function getMimeType(filePath: string): string {
  const ext = path.extname(filePath).toLowerCase();
  return MIME_TYPES[ext] ?? 'application/octet-stream';
}

function sendJson(res: ServerResponse, statusCode: number, body: unknown): void {
  const payload = JSON.stringify(body);
  res.statusCode = statusCode;
  res.setHeader('Content-Type', 'application/json; charset=utf-8');
  res.setHeader('Cache-Control', 'no-store');
  res.setHeader('Content-Length', Buffer.byteLength(payload));
  res.end(payload);
}

/**
 * Inspect raw URL path (before URL normalization collapses `..`) to catch any
 * path traversal attempts (`..`, encoded `%2e%2e`, backslashes, or null bytes).
 */
export function hasPathTraversalAttempt(rawPathname: string): boolean {
  if (rawPathname.includes('\0') || rawPathname.includes('\\')) {
    return true;
  }
  if (/(^|\/)\.\.(\/|$)/.test(rawPathname)) {
    return true;
  }
  if (/%2e%2e/i.test(rawPathname) || /%5c/i.test(rawPathname) || /%00/i.test(rawPathname)) {
    return true;
  }
  try {
    const decoded = decodeURIComponent(rawPathname);
    if (decoded.includes('\0') || decoded.includes('\\')) {
      return true;
    }
    if (/(^|\/)\.\.(\/|$)/.test(decoded)) {
      return true;
    }
  } catch {
    return true;
  }
  return false;
}

function isPathInsideRoot(rootDir: string, candidatePath: string): boolean {
  const resolvedRoot = path.resolve(rootDir);
  const resolvedCandidate = path.resolve(candidatePath);
  if (process.platform === 'win32') {
    const lowerRoot = resolvedRoot.toLowerCase();
    const lowerCand = resolvedCandidate.toLowerCase();
    return lowerCand === lowerRoot || lowerCand.startsWith(lowerRoot + path.sep);
  }
  return (
    resolvedCandidate === resolvedRoot ||
    resolvedCandidate.startsWith(resolvedRoot + path.sep)
  );
}

/**
 * Safely resolve a URL-relative path inside `rootDir`. Returns `null` if the
 * target escapes `rootDir` (including via symlinks).
 */
export function resolveSafeFilePath(rootDir: string, relativePath: string): string | null {
  const trimmed = relativePath.replace(/^\/+/, '');
  const resolvedRoot = path.resolve(rootDir);
  const resolved = path.resolve(resolvedRoot, trimmed);
  if (!isPathInsideRoot(resolvedRoot, resolved)) {
    return null;
  }
  if (existsSync(resolved) && existsSync(resolvedRoot)) {
    try {
      const realRoot = realpathSync(resolvedRoot);
      const realTarget = realpathSync(resolved);
      if (!isPathInsideRoot(realRoot, realTarget)) {
        return null;
      }
    } catch {
      return null;
    }
  }
  return resolved;
}

function isSafeIdentifier(value: string): boolean {
  return (
    value.length > 0 &&
    !value.includes('..') &&
    !value.includes('/') &&
    !value.includes('\\') &&
    !value.includes('\0') &&
    /^[a-zA-Z0-9][a-zA-Z0-9._-]*$/.test(value)
  );
}

function isSafeExportFilename(name: string): boolean {
  return (
    name.length > 0 &&
    name.length <= 200 &&
    !name.includes('..') &&
    !name.includes('/') &&
    !name.includes('\\') &&
    !name.includes('\0') &&
    /^[a-zA-Z0-9][a-zA-Z0-9._-]*$/.test(name)
  );
}

async function readRequestBody(req: IncomingMessage, maxBytes: number): Promise<Buffer> {
  return await new Promise<Buffer>((resolve, reject) => {
    const chunks: Buffer[] = [];
    let total = 0;
    let settled = false;

    req.on('data', (chunk: Buffer | string) => {
      if (settled) return;
      const buf = typeof chunk === 'string' ? Buffer.from(chunk) : chunk;
      total += buf.byteLength;
      if (total > maxBytes) {
        settled = true;
        reject(new Error(`Request body exceeded maximum limit of ${maxBytes} bytes.`));
        return;
      }
      chunks.push(buf);
    });

    req.on('end', () => {
      if (settled) return;
      settled = true;
      resolve(Buffer.concat(chunks));
    });

    req.on('error', (err) => {
      if (settled) return;
      settled = true;
      reject(err);
    });
  });
}

async function serveStaticFile(
  req: IncomingMessage,
  res: ServerResponse,
  filePath: string,
): Promise<boolean> {
  if (!existsSync(filePath)) {
    return false;
  }

  let fileStat;
  try {
    fileStat = await stat(filePath);
  } catch {
    return false;
  }
  if (!fileStat.isFile()) {
    return false;
  }

  const mimeType = getMimeType(filePath);
  const totalSize = fileStat.size;
  res.setHeader('Content-Type', mimeType);
  res.setHeader('Accept-Ranges', 'bytes');
  res.setHeader('Cache-Control', 'no-cache');

  if (req.method === 'HEAD') {
    res.statusCode = 200;
    res.setHeader('Content-Length', totalSize);
    res.end();
    return true;
  }

  const pipeWithErrorGuard = (stream: ReturnType<typeof createReadStream>): void => {
    stream.on('error', () => {
      if (!res.headersSent) {
        sendJson(res, 500, { ok: false, error: 'Failed to stream static file.' });
      } else {
        res.destroy();
      }
    });
    stream.pipe(res);
  };

  const rangeHeader = req.headers.range;
  if (typeof rangeHeader === 'string' && rangeHeader.startsWith('bytes=')) {
    const [startRaw, endRaw] = rangeHeader.replace(/^bytes=/, '').split('-');
    let start: number;
    let end: number;
    if (!startRaw && endRaw) {
      const suffixLen = Number.parseInt(endRaw, 10);
      if (!Number.isInteger(suffixLen) || suffixLen <= 0) {
        res.statusCode = 416;
        res.setHeader('Content-Range', `bytes */${totalSize}`);
        res.end();
        return true;
      }
      start = Math.max(0, totalSize - suffixLen);
      end = totalSize - 1;
    } else {
      start = startRaw ? Number.parseInt(startRaw, 10) : 0;
      end = endRaw ? Number.parseInt(endRaw, 10) : totalSize - 1;
    }

    if (
      !Number.isInteger(start) ||
      !Number.isInteger(end) ||
      start < 0 ||
      end < start ||
      start >= totalSize
    ) {
      res.statusCode = 416;
      res.setHeader('Content-Range', `bytes */${totalSize}`);
      res.end();
      return true;
    }

    const clampedEnd = Math.min(end, totalSize - 1);
    const chunkLen = clampedEnd - start + 1;
    res.statusCode = 206;
    res.setHeader('Content-Range', `bytes ${start}-${clampedEnd}/${totalSize}`);
    res.setHeader('Content-Length', chunkLen);
    pipeWithErrorGuard(createReadStream(filePath, { start, end: clampedEnd }));
    return true;
  }

  res.statusCode = 200;
  res.setHeader('Content-Length', totalSize);
  pipeWithErrorGuard(createReadStream(filePath));
  return true;
}

/* -------------------------------------------------------------------------- */
/* Project & FrameGen Listing Helpers                                         */
/* -------------------------------------------------------------------------- */

export async function listStudioProjects(repoRoot: string): Promise<StudioProjectSummary[]> {
  const projectsDir = path.join(path.resolve(repoRoot), 'projects');
  if (!existsSync(projectsDir)) {
    return [];
  }

  const entries = await readdir(projectsDir, { withFileTypes: true });
  const summaries: StudioProjectSummary[] = [];

  for (const entry of entries) {
    if (!entry.isDirectory()) {
      continue;
    }
    const dirName = entry.name;
    const manifestPath = path.join(projectsDir, dirName, 'project.json');
    if (!existsSync(manifestPath)) {
      continue;
    }
    try {
      const raw = await readFile(manifestPath, 'utf8');
      const parsed = JSON.parse(raw) as Partial<ProjectManifest>;
      summaries.push({
        id: dirName,
        title: typeof parsed.title === 'string' && parsed.title.trim().length > 0 ? parsed.title : dirName,
        theme: resolveProjectThemeId(parsed),
        path: `/projects/${dirName}/project.json`,
      });
    } catch {
      // Skip malformed project.json without breaking project discovery
    }
  }

  summaries.sort((a, b) => a.id.localeCompare(b.id));
  return summaries;
}

/* -------------------------------------------------------------------------- */
/* Connect / Vite / Node Reusable API Middleware                              */
/* -------------------------------------------------------------------------- */

/**
 * Create reusable Node/Connect middleware serving Frame-Gen Studio API endpoints
 * (`/api/projects`, `/api/framegen`, `/api/save-export`, `/api/export-error`) and
 * static `/projects/*` assets with strict path-traversal protection (`403`).
 */
export function createStudioApiMiddleware(
  repoRoot: string,
  options: StudioApiMiddlewareOptions = {},
): StudioConnectMiddleware {
  const absRepoRoot = path.resolve(repoRoot);
  const projectsRoot = path.join(absRepoRoot, 'projects');
  const exportsDir = path.resolve(options.exportsDir ?? path.join(absRepoRoot, 'exports'));
  const maxUploadBytes = options.maxUploadBytes ?? DEFAULT_MAX_UPLOAD_BYTES;

  const handleRequest = async (
    req: IncomingMessage,
    res: ServerResponse,
    next: ConnectNextFunction,
  ): Promise<void> => {
    const method = (req.method ?? 'GET').toUpperCase();
    const rawUrl = req.url ?? '/';
    const queryIdx = rawUrl.indexOf('?');
    const rawPathname = queryIdx >= 0 ? rawUrl.slice(0, queryIdx) : rawUrl;
    const rawSearch = queryIdx >= 0 ? rawUrl.slice(queryIdx) : '';

    // 1. Strict raw path-traversal guard BEFORE URL normalization collapses `../`
    if (
      (rawPathname.startsWith('/projects/') ||
        rawPathname === '/projects' ||
        rawPathname.startsWith('/api/')) &&
      hasPathTraversalAttempt(rawPathname)
    ) {
      sendJson(res, 403, { ok: false, error: 'Forbidden: path traversal rejected.' });
      return;
    }

    const searchParams = new URLSearchParams(rawSearch.startsWith('?') ? rawSearch.slice(1) : rawSearch);

    // 2. GET /api/projects
    if (rawPathname === '/api/projects') {
      if (method !== 'GET') {
        sendJson(res, 405, { ok: false, error: 'Method Not Allowed' });
        return;
      }
      const projects = await listStudioProjects(absRepoRoot);
      sendJson(res, 200, { projects });
      return;
    }

    // 3. GET /api/framegen?name=<project>
    if (rawPathname === '/api/framegen') {
      if (method !== 'GET') {
        sendJson(res, 405, { ok: false, error: 'Method Not Allowed' });
        return;
      }
      const projectName = searchParams.get('name')?.trim() ?? '';
      if (!projectName) {
        sendJson(res, 400, { ok: false, error: 'Missing required query parameter "name".' });
        return;
      }
      if (projectName.includes('..') || projectName.includes('/') || projectName.includes('\\')) {
        sendJson(res, 403, { ok: false, error: 'Forbidden: invalid project name.' });
        return;
      }
      if (!isSafeIdentifier(projectName)) {
        sendJson(res, 400, { ok: false, error: `Invalid project name "${projectName}".` });
        return;
      }

      const indexPath = resolveSafeFilePath(
        projectsRoot,
        path.join(projectName, '.framegen', 'index.json'),
      );
      if (!indexPath) {
        sendJson(res, 403, { ok: false, error: 'Forbidden: path escapes projects root.' });
        return;
      }

      if (existsSync(indexPath)) {
        try {
          const raw = await readFile(indexPath, 'utf8');
          const parsed = JSON.parse(raw) as ProjectFrameGenIndex;
          sendJson(res, 200, parsed);
          return;
        } catch (err) {
          sendJson(res, 500, {
            ok: false,
            error: `Failed to parse framegen index: ${err instanceof Error ? err.message : String(err)}`,
          });
          return;
        }
      }

      const emptyIndex: ProjectFrameGenIndex = {
        version: 1,
        projectId: projectName,
        updatedAt: new Date().toISOString(),
        shots: {},
      };
      sendJson(res, 200, emptyIndex);
      return;
    }

    // 4. POST /api/save-export?name=<filename>
    if (rawPathname === '/api/save-export') {
      if (method !== 'POST') {
        sendJson(res, 405, { ok: false, error: 'Method Not Allowed' });
        return;
      }
      const rawName = searchParams.get('name')?.trim() ?? '';
      if (!rawName && !options.overrideOutPath) {
        sendJson(res, 400, { ok: false, error: 'Missing required query parameter "name".' });
        return;
      }
      if (
        rawName &&
        (rawName.includes('..') || rawName.includes('/') || rawName.includes('\\') || rawName.includes('\0'))
      ) {
        sendJson(res, 403, { ok: false, error: 'Forbidden: unsafe export filename.' });
        return;
      }
      const filename = rawName || path.basename(options.overrideOutPath!);
      if (!isSafeExportFilename(filename)) {
        sendJson(res, 400, { ok: false, error: `Invalid export filename "${filename}".` });
        return;
      }

      let body: Buffer;
      try {
        body = await readRequestBody(req, maxUploadBytes);
      } catch (err) {
        sendJson(res, 413, {
          ok: false,
          error: err instanceof Error ? err.message : String(err),
        });
        return;
      }

      if (body.byteLength === 0) {
        sendJson(res, 400, { ok: false, error: 'Export payload is empty (0 bytes).' });
        return;
      }

      const targetPath = options.overrideOutPath
        ? path.resolve(options.overrideOutPath)
        : resolveSafeFilePath(exportsDir, filename);

      if (!targetPath) {
        sendJson(res, 403, { ok: false, error: 'Forbidden: export destination escapes exports directory.' });
        return;
      }

      await mkdir(path.dirname(targetPath), { recursive: true });
      await writeFile(targetPath, body);

      const savedEvent: SavedExportEvent = {
        savedPath: targetPath,
        sizeBytes: body.byteLength,
        filename,
      };
      options.onExportSaved?.(savedEvent);

      sendJson(res, 200, {
        ok: true,
        savedPath: targetPath,
        sizeBytes: body.byteLength,
        filename,
      });
      return;
    }

    // 5. POST /api/export-error
    if (rawPathname === '/api/export-error') {
      if (method !== 'POST') {
        sendJson(res, 405, { ok: false, error: 'Method Not Allowed' });
        return;
      }
      let message = 'Unknown headless export error';
      try {
        const body = await readRequestBody(req, 256 * 1024);
        const text = body.toString('utf8').trim();
        if (text.length > 0) {
          try {
            const parsed = JSON.parse(text) as { message?: string; error?: string };
            message = parsed.message || parsed.error || text;
          } catch {
            message = text;
          }
        }
      } catch {
        // Keep default message
      }
      options.onExportError?.(message);
      sendJson(res, 200, { ok: true, recorded: true, message });
      return;
    }

    // 6. Static /projects/* assets
    if (rawPathname.startsWith('/projects/')) {
      if (method !== 'GET' && method !== 'HEAD') {
        sendJson(res, 405, { ok: false, error: 'Method Not Allowed' });
        return;
      }

      let decodedRel: string;
      try {
        decodedRel = decodeURIComponent(rawPathname.slice('/projects/'.length));
      } catch {
        sendJson(res, 400, { ok: false, error: 'Malformed URI encoding.' });
        return;
      }

      const safeFile = resolveSafeFilePath(projectsRoot, decodedRel);
      if (!safeFile) {
        sendJson(res, 403, { ok: false, error: 'Forbidden: path escapes projects root.' });
        return;
      }

      const served = await serveStaticFile(req, res, safeFile);
      if (!served) {
        sendJson(res, 404, { ok: false, error: 'Project asset not found.' });
      }
      return;
    }

    next();
  };

  return (req, res, next) => {
    void handleRequest(req, res, next).catch((err) => {
      if (!res.headersSent) {
        sendJson(res, 500, {
          ok: false,
          error: err instanceof Error ? err.message : String(err),
        });
      }
    });
  };
}

/* -------------------------------------------------------------------------- */
/* Standalone HTTP Server (API + /projects/* + static dist/)                  */
/* -------------------------------------------------------------------------- */

/**
 * Create a standalone Node `http.Server` combining `createStudioApiMiddleware`
 * with static serving of the built frontend `dist/` directory.
 */
export function createStudioHttpServer(
  repoRoot: string,
  options: StudioHttpServerOptions = {},
): http.Server {
  const absRepoRoot = path.resolve(repoRoot);
  const distDir = path.resolve(options.distDir ?? path.join(absRepoRoot, 'dist'));
  const apiMiddleware = createStudioApiMiddleware(absRepoRoot, options);

  return http.createServer((req, res) => {
    apiMiddleware(req, res, () => {
      void (async () => {
        const method = (req.method ?? 'GET').toUpperCase();
        const rawUrl = req.url ?? '/';
        const queryIdx = rawUrl.indexOf('?');
        const rawPathname = queryIdx >= 0 ? rawUrl.slice(0, queryIdx) : rawUrl;

        if (hasPathTraversalAttempt(rawPathname)) {
          sendJson(res, 403, { ok: false, error: 'Forbidden: path traversal rejected.' });
          return;
        }

        if (method !== 'GET' && method !== 'HEAD') {
          sendJson(res, 404, { ok: false, error: 'Not Found' });
          return;
        }

        if (existsSync(distDir)) {
          let decodedPath: string;
          try {
            decodedPath = decodeURIComponent(rawPathname);
          } catch {
            sendJson(res, 400, { ok: false, error: 'Malformed URI encoding.' });
            return;
          }

          const relPath = decodedPath === '/' ? 'index.html' : decodedPath.replace(/^\/+/, '');
          const safeDistFile = resolveSafeFilePath(distDir, relPath);
          if (!safeDistFile) {
            sendJson(res, 403, { ok: false, error: 'Forbidden: path escapes dist root.' });
            return;
          }

          if (await serveStaticFile(req, res, safeDistFile)) {
            return;
          }

          // SPA fallback to dist/index.html for extensionless routes
          if (!path.extname(relPath)) {
            const indexFile = path.join(distDir, 'index.html');
            if (await serveStaticFile(req, res, indexFile)) {
              return;
            }
          }
        }

        sendJson(res, 404, { ok: false, error: 'Not Found' });
      })().catch((err) => {
        if (!res.headersSent) {
          sendJson(res, 500, {
            ok: false,
            error: err instanceof Error ? err.message : String(err),
          });
        }
      });
    });
  });
}

/**
 * Boot and bind a standalone Studio HTTP server (defaults to ephemeral port `0`
 * on `127.0.0.1`) and return a clean handle with `.url` and `.close()`.
 */
export async function startStudioHttpServer(
  repoRoot: string,
  options: StudioHttpServerOptions = {},
): Promise<StudioHttpServerHandle> {
  const host = options.host ?? '127.0.0.1';
  const requestedPort = options.port ?? 0;
  const server = createStudioHttpServer(repoRoot, options);

  await new Promise<void>((resolve, reject) => {
    server.once('error', reject);
    server.listen(requestedPort, host, () => {
      server.removeListener('error', reject);
      resolve();
    });
  });

  const address = server.address();
  const port = typeof address === 'object' && address !== null ? address.port : requestedPort;

  return {
    server,
    host,
    port,
    url: `http://${host}:${port}`,
    close: () =>
      new Promise<void>((resolve, reject) => {
        server.close((err) => {
          if (err) {
            reject(err);
          } else {
            resolve();
          }
        });
      }),
  };
}
