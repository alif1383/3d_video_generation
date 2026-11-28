#!/usr/bin/env node
/**
 * Frame-Gen Studio — CC0 / Public-Domain Real Studio Foley Search & Downloader
 *
 * Searches Internet Archive (CC0 / Public Domain sound libraries like Red Library),
 * Wikimedia Commons (Public Domain / CC0 real microphone Foley recordings),
 * and downloads audio files directly into a project's audio/sfx/ folder.
 */

import { mkdirSync, writeFileSync } from 'node:fs';
import path from 'node:path';

const HEADERS = {
  'User-Agent': 'FrameGenStudio/1.0 (https://localhost; CC0 Foley Downloader)',
  Accept: 'application/json,*/*',
};

async function searchArchive(query) {
  const url =
    'https://archive.org/advancedsearch.php?q=' +
    encodeURIComponent(`${query} AND mediatype:audio`) +
    '&fl[]=identifier&fl[]=title&fl[]=licenseurl&rows=12&output=json';
  const res = await fetch(url, { headers: HEADERS });
  if (!res.ok) throw new Error(`Archive.org HTTP ${res.status}`);
  const data = await res.json();
  return (data.response?.docs ?? []).map((d) => ({
    source: 'archive.org',
    id: d.identifier,
    title: d.title,
    license: d.licenseurl ?? 'check-metadata',
    metadataUrl: `https://archive.org/metadata/${encodeURIComponent(d.identifier)}`,
  }));
}

async function listArchiveFiles(identifier, filterRe) {
  const res = await fetch(`https://archive.org/metadata/${encodeURIComponent(identifier)}`, {
    headers: HEADERS,
  });
  if (!res.ok) throw new Error(`Archive metadata HTTP ${res.status}`);
  const meta = await res.json();
  const re = filterRe ? new RegExp(filterRe, 'i') : null;
  const files = (meta.files ?? [])
    .filter((f) => /\.(wav|ogg|mp3|flac)$/i.test(f.name ?? ''))
    .filter((f) => !re || re.test(f.name))
    .slice(0, 30)
    .map((f) => ({
      name: f.name,
      size: Number(f.size ?? 0),
      length: f.length,
      url: `https://archive.org/download/${encodeURIComponent(identifier)}/${encodeURIComponent(f.name).replace(/%2F/g, '/')}`,
    }));
  return {
    identifier,
    title: meta.metadata?.title,
    license: meta.metadata?.licenseurl ?? meta.metadata?.rights,
    files,
  };
}

async function searchWikimedia(query) {
  const api =
    'https://commons.wikimedia.org/w/api.php?action=query&list=search&srnamespace=6&srlimit=12&format=json&srsearch=' +
    encodeURIComponent(`${query} filetype:audio`);
  const res = await fetch(api, { headers: HEADERS });
  if (!res.ok) throw new Error(`Wikimedia HTTP ${res.status}`);
  const data = await res.json();
  const titles = (data.query?.search ?? []).map((x) => x.title);
  if (titles.length === 0) return [];
  const infoUrl =
    'https://commons.wikimedia.org/w/api.php?action=query&prop=imageinfo&iiprop=url|extmetadata|size|mime&format=json&titles=' +
    encodeURIComponent(titles.join('|'));
  const infoRes = await fetch(infoUrl, { headers: HEADERS });
  const infoData = await infoRes.json();
  return Object.values(infoData.query?.pages ?? [])
    .map((p) => {
      const ii = p.imageinfo?.[0];
      if (!ii?.url) return null;
      return {
        source: 'wikimedia',
        title: p.title,
        license: ii.extmetadata?.LicenseShortName?.value ?? 'unknown',
        mime: ii.mime,
        sizeBytes: ii.size,
        url: ii.url,
      };
    })
    .filter(Boolean);
}

async function downloadUrl(url, outPath) {
  const res = await fetch(url, { headers: HEADERS, redirect: 'follow' });
  if (!res.ok) throw new Error(`Download HTTP ${res.status} for ${url}`);
  const buf = Buffer.from(await res.arrayBuffer());
  mkdirSync(path.dirname(path.resolve(outPath)), { recursive: true });
  writeFileSync(outPath, buf);
  return { url, path: path.resolve(outPath), sizeBytes: buf.length };
}

const [, , cmd, arg1, ...rest] = process.argv;
if (cmd === 'search' && arg1) {
  const [arch, wm] = await Promise.allSettled([searchArchive(arg1), searchWikimedia(arg1)]);
  console.log(
    JSON.stringify(
      {
        query: arg1,
        archive: arch.status === 'fulfilled' ? arch.value : { error: arch.reason?.message },
        wikimedia: wm.status === 'fulfilled' ? wm.value : { error: wm.reason?.message },
      },
      null,
      2,
    ),
  );
} else if (cmd === 'archive-files' && arg1) {
  const filterIdx = rest.indexOf('--filter');
  const filter = filterIdx >= 0 ? rest[filterIdx + 1] : undefined;
  console.log(JSON.stringify(await listArchiveFiles(arg1, filter), null, 2));
} else if (cmd === 'download' && arg1) {
  const outIdx = rest.indexOf('--out');
  const outPath = outIdx >= 0 ? rest[outIdx + 1] : path.basename(new URL(arg1).pathname);
  console.log(JSON.stringify(await downloadUrl(arg1, outPath), null, 2));
} else {
  console.log('Usage:');
  console.log('  node fetch_cc0_sfx.mjs search "<query>"');
  console.log('  node fetch_cc0_sfx.mjs archive-files <identifier> [--filter "wood"]');
  console.log('  node fetch_cc0_sfx.mjs download "<url>" --out <path>');
}
