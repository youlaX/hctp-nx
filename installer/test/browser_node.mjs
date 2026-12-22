// The whole way a player goes, in Microsoft Edge or Chrome without a window: opens the page, chooses the disc image, presses the button
// and lets the download finish.  node installer/test/browser_node.mjs <disc.iso> <download folder> [page address] [screenshot.png]
// Without an address it serves installer/ on this computer. BROWSER names another browser program.
import { spawn } from 'node:child_process';
import { createServer } from 'node:http';
import { mkdtemp, readFile, rm, stat, writeFile } from 'node:fs/promises';
import { tmpdir } from 'node:os';
import { extname, join, resolve } from 'node:path';
import { fileURLToPath } from 'node:url';

const [iso, folder, address, picture] = process.argv.slice(2);
const root = fileURLToPath(new URL('..', import.meta.url));
const types = { '.html': 'text/html', '.js': 'text/javascript', '.json': 'application/json', '.png': 'image/png' };
const server = createServer(async (request, response) => {
  const path = decodeURIComponent(new URL(request.url, 'http://x').pathname);
  try {
    const body = await readFile(join(root, path.endsWith('/') ? path + 'index.html' : path));
    response.writeHead(200, { 'Content-Type': types[extname(path) || '.html'] || 'application/octet-stream' }).end(body);
  } catch { response.writeHead(404).end(); }
});
await new Promise((done) => server.listen(0, '127.0.0.1', done));
const url = address || `http://localhost:${server.address().port}/`;

const profile = await mkdtemp(join(tmpdir(), 'hctp-installer-test-'));
const browser = spawn(process.env.BROWSER || 'C:/Program Files (x86)/Microsoft/Edge/Application/msedge.exe',
  ['--headless=new', '--remote-debugging-port=0', `--user-data-dir=${profile}`, '--no-first-run', '--window-size=1000,1500', 'about:blank'],
  { stdio: 'ignore' });
let endpoint = null;  // the browser writes its port into the profile (the program started here may hand over to another and end)
for (let i = 0; i < 120 && !endpoint; i++) {
  await new Promise((r) => setTimeout(r, 250));
  const lines = await readFile(join(profile, 'DevToolsActivePort'), 'utf8').catch(() => '');
  if (lines.includes('/devtools')) endpoint = `ws://127.0.0.1:${lines.split('\n')[0].trim()}${lines.split('\n')[1].trim()}`;
}
if (!endpoint) { console.log('FAIL the browser did not start, exit', browser.exitCode); process.exit(1); }
const socket = new WebSocket(endpoint);
await new Promise((done) => (socket.onopen = done));
let count = 0;
const waiting = new Map(), errors = [];
let progress = null;
socket.onmessage = ({ data }) => {
  const m = JSON.parse(data);
  if (m.id) { const w = waiting.get(m.id); waiting.delete(m.id); m.error ? w.fail(new Error(m.error.message)) : w.done(m.result); }
  else if (m.method === 'Browser.downloadProgress') progress = m.params;
  else if (m.method === 'Runtime.exceptionThrown') errors.push(m.params.exceptionDetails.exception?.description || m.params.exceptionDetails.text);
  else if (m.method === 'Log.entryAdded' && m.params.entry.level === 'error') errors.push(`${m.params.entry.text} ${m.params.entry.url || ''}`);
};
let sessionId;
const send = (method, params = {}) => new Promise((done, fail) => {
  waiting.set(++count, { done, fail });
  socket.send(JSON.stringify({ id: count, method, params, sessionId }));
});
const page = async (expression) => (await send('Runtime.evaluate', { expression, awaitPromise: true, returnByValue: true })).result.value;
const until = async (expression, seconds) => {
  for (let i = 0; i < seconds * 4; i++) { const v = await page(expression); if (v) return v; await new Promise((r) => setTimeout(r, 250)); }
  throw new Error(`timed out: ${expression}; log: ${await page('document.getElementById("log")?.innerText')}`);
};
let code = 1;
try {
  await send('Browser.setDownloadBehavior', { behavior: 'allow', downloadPath: resolve(folder), eventsEnabled: true });
  const { targetId } = await send('Target.createTarget', { url: 'about:blank' });
  sessionId = (await send('Target.attachToTarget', { targetId, flatten: true })).sessionId;
  await send('Page.enable'); await send('Runtime.enable'); await send('Log.enable'); await send('DOM.enable');
  await send('Page.navigate', { url });
  console.log('page:', url, '|', await until('document.getElementById("version")?.textContent', 30), '|', await page('document.title'));
  const { root: doc } = await send('DOM.getDocument');
  const { nodeId } = await send('DOM.querySelector', { nodeId: doc.nodeId, selector: '#iso' });
  await send('DOM.setFileInputFiles', { nodeId, files: [resolve(iso)] });
  console.log('disc:', await until('/good|bad/.test(document.getElementById("detected").className) && document.getElementById("detected").innerText', 60));
  await page('document.getElementById("create").click()');
  const log = await until('!document.getElementById("create").disabled && /Finished|Error/.test(document.getElementById("log").innerText) && document.getElementById("log").innerText', 540);
  console.log(log);
  for (let i = 0; i < 120 && progress?.state !== 'completed'; i++) await new Promise((r) => setTimeout(r, 250));
  console.log('download:', progress?.state, progress?.receivedBytes, 'on disk', (await stat(join(folder, 'hctp-nx.zip'))).size);
  if (picture) await writeFile(picture, Buffer.from((await send('Page.captureScreenshot', { captureBeyondViewport: true })).data, 'base64'));
  if (progress?.state === 'completed' && /Finished/.test(log) && !/Careful|Error/.test(log)) code = 0;
} catch (error) { console.log('FAIL', error.message); }
console.log('page errors:', errors.length ? errors : 'none');
sessionId = undefined;
await send('Browser.close').catch(() => {});
await new Promise((r) => setTimeout(r, 1500));
await rm(profile, { recursive: true, force: true, maxRetries: 10 }).catch(() => {});
server.close();
process.exit(code);
