// hctp-nx web installer: writes the package, switch/HCTP/ on the SD card, into one zip (stored, not compressed).
import { ZipWriter, crc32Update, zipSize } from './zip.js';
import { sha256 } from './disc.js';

const SECTOR = 2048;
const PIECE = 4 << 20;

export async function buildPackage({ game, build, disc, read, fetchRelease, sink, events }) {
  const began = Date.now();
  events.log('Getting the program...');
  const root = `switch/${game.folder}/`;
  const list = [];  // { to, size, parts: [{ at, size }] in the disc image } or { to, bytes }
  for (const f of build.release) list.push({ to: root + f.to, bytes: await fetchRelease(f.name, f.sha256) });
  for (const f of list) f.size = f.bytes.length;
  const boot = disc.files.find((f) => f.path === build.boot);
  list.push({ to: `${root}disc/${build.boot}`, size: boot.size, parts: [{ at: boot.sector * SECTOR, size: boot.size }], path: boot.path });
  const meta = disc.meta.map((m) => ({ at: m.sector * SECTOR, size: m.count * SECTOR }));
  list.push({ to: `${root}disc/disc_meta.bin`, size: meta.reduce((n, m) => n + m.size, 0), parts: meta, path: 'disc_meta.bin' });
  for (const f of disc.files) list.push({ to: `${root}disc/${f.to}`, size: f.size, parts: [{ at: f.sector * SECTOR, size: f.size }], path: f.path });

  const total = zipSize(list.map((f) => ({ path: f.to, size: f.size })));
  events.start(total);
  const zip = new ZipWriter(sink);
  const damaged = [];
  events.log(`Copying ${disc.files.length} game files...`);
  for (const f of list) {
    let crc = 0;
    await zip.addFile(f.to, f.size, f.bytes ? [f.bytes] : pieces(read, f.parts), (chunk) => {
      if (f.path) crc = crc32Update(crc, chunk);
      events.progress(Math.min(1, zip.offset / total));
    });
    // every file is compared with the original disc's (CRC-32), so a bad copy of a disc does not end up as a mystery on the console
    if (f.path && crc !== build.crc32[f.path]) damaged.push(f.path);
  }
  const size = await zip.finish();
  if (size !== total) throw new Error(`the zip came out as ${size} bytes instead of ${total}`);
  return { size, damaged, files: list.length, seconds: Math.round((Date.now() - began) / 1000) };
}

async function* pieces(read, parts) {
  for (const p of parts) {
    for (let done = 0; done < p.size;) {
      const want = Math.min(PIECE, p.size - done);
      const chunk = await read(p.at + done, want);
      if (chunk.length !== want) throw new Error('the disc image could not be read to its end');
      yield chunk;
      done += want;
    }
  }
}

export async function releaseFile(name, bytes, hash) {
  if (await sha256(bytes) !== hash) throw new Error(`${name} did not arrive whole: reload the page and try again`);
  return bytes;
}
