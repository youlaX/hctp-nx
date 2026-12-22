// Runs the page's own disc check and package maker in Node, for test/check_zip.py:
//   node installer/test/full_node.mjs <disc.iso> <out.zip>
// Also tries what a player may get wrong: a cut image, another game's disc, a changed program, no disc at all.
import { open, readFile } from 'node:fs/promises';
import { checkDisc, parseManifest } from '../lib/disc.js';
import { buildPackage, releaseFile } from '../lib/package.js';

const [iso, out] = process.argv.slice(2);
const here = (name) => new URL(`../${name}`, import.meta.url);
const game = JSON.parse(await readFile(here('game.json'))), build = JSON.parse(await readFile(here('release/manifest.json')));
const fetchRelease = async (name, hash) => releaseFile(name, new Uint8Array(await readFile(here(`release/${name}`))), hash);
const disc = parseManifest(new TextDecoder().decode(await readFile(here('release/disc_manifest.tsv'))));
const handle = await open(iso), { size } = await handle.stat();
const read = async (at, length) => {
  const { buffer, bytesRead } = await handle.read(Buffer.alloc(length), 0, length, at);
  return new Uint8Array(buffer.buffer, buffer.byteOffset, bytesRead);
};
const swap = (from, to) => async (at, length) => {  // the same disc with some bytes changed
  const b = Buffer.from(await read(at, length));
  for (let i; (i = b.indexOf(from)) >= 0;) b.write(to, i, 'latin1');
  return new Uint8Array(b);
};
let failed = 0;
const expect = (name, problem, words) => {
  const good = words === null ? problem === null : problem?.includes(words);
  if (!good) failed++;
  console.log(good ? 'ok  ' : 'FAIL', name, '->', problem ?? 'accepted');
};
const tried = async (r, n = size) => { try { return await checkDisc(r, n, disc, build); } catch (e) { return e.message; } };
expect('the real disc', await tried(read), null);
expect('zeros', await tried(async (at, n) => new Uint8Array(n)), 'not a PlayStation 2 disc');
expect('a tiny file', await tried(read, 1000), 'not a PlayStation 2 disc');
expect('cut short', await tried(read, 3e9), 'cut short');
expect('another version', await tried(swap('SLES_520.36', 'SLUS_207.87')), 'Only the European version');
expect('changed program', await tried(async (at, n) => { const b = await read(at, n); if (n > 5e6) b[n >> 1] ^= 1; return b; }), 'not the original');
if (out) {
  const file = await open(out, 'w');
  const report = await buildPackage({ game, build, disc, read, fetchRelease,
    sink: { write: async (b) => { await file.write(b); }, close: async () => {} },
    events: { log: console.log, progress: () => {}, start: (n) => console.log('expected size', n) } });
  await file.close();
  console.log(report);
  if (report.damaged.length) failed++;
}
await handle.close();
process.exit(failed ? 1 : 0);
