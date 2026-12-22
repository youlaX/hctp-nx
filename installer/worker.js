// hctp-nx web installer: checks the disc image and makes the package off the page's thread, streaming the zip to the download
// service worker (sw.js). The download stream is nfsmw-nx-installer's (StevensND), through renut_nx_ultimate_installer (GPL-3.0).
import { checkDisc, parseManifest } from './lib/disc.js';
import { buildPackage, releaseFile } from './lib/package.js';

async function fetchBytes(url) {
  const response = await fetch(url, { cache: 'no-cache' });  // never an old copy next to a newer release
  if (!response.ok) throw new Error(`${url}: HTTP ${response.status}`);
  return new Uint8Array(await response.arrayBuffer());
}
const fetchRelease = async (name, hash) => releaseFile(name, await fetchBytes(`./release/${name}`), hash);

async function setup() {
  const [game, build] = (await Promise.all([fetchBytes('./game.json'), fetchBytes('./release/manifest.json')]))
    .map((b) => JSON.parse(new TextDecoder().decode(b)));
  const list = build.release.find((f) => f.name === 'disc_manifest.tsv');
  return { game, build, disc: parseManifest(new TextDecoder().decode(await fetchRelease(list.name, list.sha256))) };
}

// Sends every write as one chunk, and only when the download has asked for more ("pull").
function portSink(port) {
  let credits = 0, cancelled = false, waiting = null;
  port.onmessage = ({ data }) => {
    if (data.type === 'pull') credits++;
    else if (data.type === 'cancel') cancelled = true;
    if (waiting) { const wake = waiting; waiting = null; wake(); }
  };
  return {
    async write(bytes) {
      while (!credits && !cancelled) await new Promise((resolve) => (waiting = resolve));
      if (cancelled) throw new Error('the download was cancelled');
      credits--;
      const copy = bytes.slice();
      port.postMessage({ type: 'chunk', buffer: copy.buffer }, [copy.buffer]);
    },
    async close() { port.postMessage({ type: 'end' }); },
    fail(message) { port.postMessage({ type: 'error', message }); },
  };
}

self.onmessage = async ({ data }) => {
  const read = async (offset, length) => new Uint8Array(await data.file.slice(offset, offset + length).arrayBuffer());
  const sink = data.port && portSink(data.port);
  try {
    const { game, build, disc } = await setup();
    const problem = await checkDisc(read, data.file.size, disc, build);
    if (data.type === 'check') return postMessage({ type: 'checked', problem });
    if (problem) throw new Error(problem);
    const report = await buildPackage({
      game, build, disc, read, fetchRelease, sink,
      events: {
        log: (text) => postMessage({ type: 'log', text }),
        progress: (fraction) => postMessage({ type: 'progress', fraction }),
        start: (size) => postMessage({ type: 'start', size }),
      },
    });
    postMessage({ type: 'done', ...report });
  } catch (error) {
    const message = error.message || String(error);
    sink?.fail(message);
    postMessage({ type: 'error', message });
  }
};
