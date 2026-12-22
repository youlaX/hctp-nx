// hctp-nx web installer: the page. The player chooses their disc image; worker.js checks it and makes the Switch package from
// it, and sw.js serves that as a download. The game's own values come from game.json and release/manifest.json.
// From renut_nx_ultimate_installer's app.js (ChanseyIsTheBest) with nfsmw-nx-installer's download flow (StevensND); GPL-3.0.
const $ = (id) => document.getElementById(id);
const isoInput = $('iso'), chosen = $('chosen'), detected = $('detected'), create = $('create'), bar = $('bar'), logBox = $('log');
const getJson = (url) => fetch(url, { cache: 'no-cache' }).then((r) => r.json());
const game = getJson('./game.json'), manifest = getJson('./release/manifest.json');
let file = null;  // the disc image, once it has passed the check
let busy = false, checking = 0, downloadFrame = null;

game.then((g) => {
  document.title = `${g.package} web installer`;
  for (const el of document.querySelectorAll('[data-game]')) el.textContent = g[el.dataset.game];
  create.textContent = `Create ${g.package}.zip`;
});
manifest.then((m) => ($('version').textContent = `version ${m.version}`));

function log(text, error = false) {
  const line = document.createElement('div');
  line.textContent = text;
  if (error) line.className = 'error';
  logBox.appendChild(line);
  logBox.scrollTop = logBox.scrollHeight;
}
const formatSize = (n) => n >= 1 << 30 ? `${(n / (1 << 30)).toFixed(2)} GB` : `${(n / (1 << 20)).toFixed(0)} MB`;
function show(state, text) {
  detected.hidden = false;
  detected.className = `detected ${state}`;
  detected.textContent = text;
}
function update() {
  create.disabled = busy || !file;
  isoInput.disabled = busy;
}

isoInput.addEventListener('change', (event) => {
  const [picked] = event.target.files;
  event.target.value = '';
  if (!picked || busy) return;
  file = null;
  update();
  const turn = ++checking;
  chosen.textContent = `${picked.name}, ${formatSize(picked.size)}`;
  show('', 'Checking the disc image...');
  const worker = new Worker('./worker.js', { type: 'module' });
  const answer = async (problem) => {
    worker.terminate();
    if (turn !== checking) return;
    if (problem) return show('bad', problem);
    show('good', `${(await game).title} (${(await manifest).edition}): this disc works.`);
    file = picked;
    update();
  };
  worker.onmessage = ({ data }) => answer(data.type === 'checked' ? data.problem : data.message);
  worker.onerror = (e) => answer(e.message || 'The page could not start its worker: use a current Chrome or Edge.');
  worker.postMessage({ type: 'check', file: picked });
});

// The zip is served by sw.js as a normal browser download, streamed while it is being made.
async function downloadHelper() {
  if (!('serviceWorker' in navigator)) throw new Error('this browser cannot stream a download (a private window?): use Chrome or Edge');
  await navigator.serviceWorker.register('./sw.js', { updateViaCache: 'none' });
  const registration = await navigator.serviceWorker.ready;
  if (!navigator.serviceWorker.controller) {
    const claimed = new Promise((resolve) => navigator.serviceWorker.addEventListener('controllerchange', resolve, { once: true }));
    registration.active.postMessage({ type: 'claim' });
    await claimed;
  }
  return navigator.serviceWorker.controller;
}
const helper = downloadHelper();
helper.catch(() => {});

create.addEventListener('click', async () => {
  if (!file || busy) return;
  busy = true;
  update();
  logBox.textContent = '';
  let controller;
  try {
    controller = await helper;
  } catch (error) {
    log(`Error: ${error.message}`, true);
    busy = false;
    return update();
  }
  const zipName = `${(await game).package}.zip`;
  bar.hidden = false;
  bar.value = 0;
  const channel = new MessageChannel();
  const keepAlive = setInterval(() => controller.postMessage({ type: 'ping' }), 10000);
  const worker = new Worker('./worker.js', { type: 'module' });
  const finish = () => {
    clearInterval(keepAlive);
    worker.terminate();
    busy = false;
    update();
  };
  worker.onmessage = async ({ data }) => {
    if (data.type === 'log') log(data.text);
    else if (data.type === 'progress') bar.value = data.fraction;
    else if (data.type === 'start') {
      const id = `${Date.now()}-${Math.random().toString(36).slice(2)}`;
      const ack = new MessageChannel();
      const registered = new Promise((resolve) => (ack.port1.onmessage = resolve));
      controller.postMessage({ type: 'download', id, filename: zipName, size: data.size }, [channel.port2, ack.port2]);
      await registered;
      // a hidden frame opens the download: its request is a navigation, which always reaches the service worker
      downloadFrame?.remove();
      downloadFrame = document.createElement('iframe');
      downloadFrame.hidden = true;
      downloadFrame.src = `./download/${id}/${zipName}`;
      document.body.appendChild(downloadFrame);
      log(`Download started: ${zipName}, ${formatSize(data.size)}. Keep this page open until it finishes.`);
    } else if (data.type === 'done') {
      bar.value = 1;
      if (data.damaged.length) {
        log(`Careful: ${data.damaged.length} file(s) differ from the original disc (${data.damaged.slice(0, 5).join(', ')}). ` +
            'The game may stop or show faults there: a fresh copy of your disc is better.', true);
      } else log('Every game file matches the original disc.');
      log(`Finished: ${zipName} is ${formatSize(data.size)}. Now step 3.`);
      finish();
    } else if (data.type === 'error') {
      log(`Error: ${data.message}`, true);
      finish();
    }
  };
  worker.onerror = (event) => { log(`Error: ${event.message}`, true); finish(); };
  worker.postMessage({ type: 'build', file, port: channel.port1 }, [channel.port1]);
});
