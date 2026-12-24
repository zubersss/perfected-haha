// Small file server for tests. usage: node tests/serve.mjs [port]
import http from 'node:http'; import { readFile } from 'node:fs/promises'; import { extname, join, normalize } from 'node:path'; import { fileURLToPath } from 'node:url';
const root = fileURLToPath(new URL('..', import.meta.url)), type = { '.html': 'text/html', '.js': 'text/javascript', '.wasm': 'application/wasm', '.json': 'application/json', '.css': 'text/css' };
export const serve = port => new Promise(r => { const s = http.createServer(async (q, a) => { try { const p = normalize(decodeURIComponent(q.url.split('?')[0].split('#')[0])); const b = await readFile(join(root, p.endsWith('/') ? p + 'index.html' : p)); a.setHeader('content-type', type[extname(p)] || (p.endsWith('/') ? 'text/html' : 'application/octet-stream')); a.end(b); } catch { a.statusCode = 404; a.end(); } }).listen(port, () => r(s)); });
if (process.argv[1] === fileURLToPath(import.meta.url)) serve(+process.argv[2] || 8080);
