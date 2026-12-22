// hctp-nx web installer: reads the player's PlayStation 2 disc image (ISO 9660) and says what goes into the package.
// Works in the page's worker and in Node (test/full_node.mjs). `read(offset, length)` returns those bytes of the image.
const SECTOR = 2048;
const latin1 = new TextDecoder('latin1');

const hex = (bytes) => Array.from(new Uint8Array(bytes), (b) => b.toString(16).padStart(2, '0')).join('');
export const sha256 = async (bytes) => hex(await crypto.subtle.digest('SHA-256', bytes));

// Every file on the disc: Map of path -> { sector, size }
export async function listIso(read, imageSize) {
  const files = new Map();
  if (imageSize < 17 * SECTOR) return null;
  const pvd = await read(16 * SECTOR, SECTOR);
  if (pvd[0] !== 1 || latin1.decode(pvd.subarray(1, 6)) !== 'CD001') return null;
  const u32 = (b, at) => new DataView(b.buffer, b.byteOffset, b.byteLength).getUint32(at, true);
  const seen = new Set();
  const walk = async (sector, size, prefix, depth) => {
    if (depth > 16 || seen.has(sector) || !size) return;
    seen.add(sector);
    if (size > 16 << 20 || sector * SECTOR + size > imageSize) throw new Error('This disc image is cut short.');
    const dir = await read(sector * SECTOR, size);
    for (let at = 0; at < size;) {
      const length = dir[at];
      if (!length) { at = (Math.floor(at / SECTOR) + 1) * SECTOR; continue; }
      if (length < 34 || at + length > size) throw new Error('A folder on this disc image is damaged.');
      const raw = dir.subarray(at + 33, at + 33 + dir[at + 32]);
      const first = u32(dir, at + 2), bytes = u32(dir, at + 10), folder = (dir[at + 25] & 2) !== 0;
      at += length;
      if (raw.length === 1 && raw[0] < 2) continue;  // the folder itself and the one above it
      const path = prefix + latin1.decode(raw).split(';')[0];
      if (folder) await walk(first, bytes, path + '/', depth + 1);
      else files.set(path, { sector: first, size: bytes });
    }
  };
  await walk(u32(pvd, 158), u32(pvd, 166), '', 0);
  return files;
}

// release/disc_manifest.tsv, the list the game itself reads: { sectors, meta: [{ sector, count }], files: [{ sector, size, path, to }] }
export function parseManifest(text) {
  const disc = { sectors: 0, meta: [], files: [] };
  for (const line of text.split('\n')) {
    const f = line.split('\t');
    if (f[0] === 'TOTAL_SECTORS') disc.sectors = Number(f[1]);
    else if (f[0] === 'META') disc.meta.push({ sector: Number(f[1]), count: Number(f[2]) });
    else if (f[0] === 'FILE') disc.files.push({ sector: Number(f[2]), size: Number(f[3]), path: f[4], to: f[5] });
  }
  return disc;
}

// Is this the disc the release was made from? Returns null when it is, else what is wrong, in words for the player.
export async function checkDisc(read, imageSize, disc, build) {
  const files = await listIso(read, imageSize);
  if (!files) return 'This is not a PlayStation 2 disc image. Choose the .iso file itself (unpack a .zip or .7z first).';
  const cnf = files.get('SYSTEM.CNF');
  const text = cnf && cnf.size < 4096 ? latin1.decode(await read(cnf.sector * SECTOR, cnf.size)) : '';
  const boot = /BOOT2\s*=\s*cdrom0:\\?([^;\s]+)/i.exec(text)?.[1];
  if (!boot) return 'This disc image has no PlayStation 2 game on it.';
  if (boot.toUpperCase() !== build.boot) {
    return `This disc is ${boot.replace('_', '-').replace('.', '')}. Only the European version of the game works: ${build.disc_id}.`;
  }
  const exe = files.get(boot);
  if (!exe || await sha256(await read(exe.sector * SECTOR, exe.size)) !== build.boot_sha256) {
    return "The game's program on this disc is not the original one (a changed or damaged copy), so this release cannot use it.";
  }
  if (imageSize < disc.sectors * SECTOR) return 'This disc image is cut short: make the copy of your disc again.';
  const wrong = disc.files.filter((f) => files.get(f.path)?.size !== f.size || files.get(f.path)?.sector !== f.sector);
  if (wrong.length) {
    return `${wrong.length} of ${disc.files.length} files on this disc image are missing or changed ` +
           `(${wrong.slice(0, 3).map((f) => f.path).join(', ')}${wrong.length > 3 ? ', ...' : ''}): use an unchanged copy of the disc.`;
  }
  return null;
}
