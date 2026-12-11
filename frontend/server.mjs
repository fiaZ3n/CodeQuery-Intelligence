import fs from 'node:fs';
import http from 'node:http';
import path from 'node:path';
import { fileURLToPath } from 'node:url';
import { buildFrontend } from './scripts/build.mjs';

const __filename = fileURLToPath(import.meta.url);
const __dirname = path.dirname(__filename);
const DIST_DIR = path.join(__dirname, 'dist');
const SRC_DIR = path.join(__dirname, 'src');

const HOST = process.env.HOST ?? '127.0.0.1';
const PORT = Number(process.env.PORT ?? 5173);
const API_TARGET = new URL(process.env.API_TARGET ?? 'http://127.0.0.1:8000');
const WATCH_MODE = process.argv.includes('--watch');

const MIME_TYPES = {
  '.html': 'text/html; charset=utf-8',
  '.js': 'application/javascript; charset=utf-8',
  '.mjs': 'application/javascript; charset=utf-8',
  '.css': 'text/css; charset=utf-8',
  '.json': 'application/json; charset=utf-8',
  '.svg': 'image/svg+xml',
  '.png': 'image/png',
  '.jpg': 'image/jpeg',
  '.ico': 'image/x-icon',
  '.map': 'application/json; charset=utf-8',
};

function proxyApiRequest(req, res) {
  const targetUrl = new URL(req.url || '/', API_TARGET);
  const proxyReq = http.request(
    {
      hostname: targetUrl.hostname,
      port: targetUrl.port || (targetUrl.protocol === 'https:' ? 443 : 80),
      path: `${targetUrl.pathname}${targetUrl.search}`,
      method: req.method,
      headers: {
        ...req.headers,
        host: targetUrl.host,
      },
    },
    (proxyRes) => {
      res.writeHead(proxyRes.statusCode || 502, proxyRes.headers);
      proxyRes.pipe(res, { end: true });
    },
  );

  proxyReq.on('error', (err) => {
    if (!res.headersSent) {
      res.writeHead(502, { 'Content-Type': 'application/json; charset=utf-8' });
    }
    res.end(
      JSON.stringify({
        detail: `Backend API proxy error (${API_TARGET.origin}): ${err.message}`,
      }),
    );
  });

  req.pipe(proxyReq, { end: true });
}

function serveStaticFile(req, res) {
  const urlPath = new URL(req.url || '/', `http://${req.headers.host || 'localhost'}`).pathname;
  if (urlPath === '/api' || urlPath.startsWith('/api/')) {
    proxyApiRequest(req, res);
    return;
  }

  const distRoot = path.resolve(DIST_DIR);
  const cleanRel = decodeURIComponent(urlPath).replace(/^\/+/, '');
  let targetFile = path.resolve(distRoot, cleanRel || 'index.html');

  if (!targetFile.startsWith(distRoot + path.sep) && targetFile !== distRoot) {
    res.writeHead(403, { 'Content-Type': 'text/plain; charset=utf-8' });
    res.end('Forbidden');
    return;
  }

  if (!fs.existsSync(targetFile) || fs.statSync(targetFile).isDirectory()) {
    targetFile = path.join(distRoot, 'index.html');
  }

  if (!fs.existsSync(targetFile)) {
    res.writeHead(503, { 'Content-Type': 'text/plain; charset=utf-8' });
    res.end('Frontend bundle not built. Run npm run build first.');
    return;
  }

  const ext = path.extname(targetFile).toLowerCase();
  const contentType = MIME_TYPES[ext] ?? 'application/octet-stream';
  res.writeHead(200, { 'Content-Type': contentType });
  fs.createReadStream(targetFile).pipe(res);
}

async function main() {
  if (!fs.existsSync(path.join(DIST_DIR, 'index.html')) || WATCH_MODE) {
    await buildFrontend();
  }

  if (WATCH_MODE && fs.existsSync(SRC_DIR)) {
    let timer = null;
    fs.watch(SRC_DIR, { recursive: true }, () => {
      if (timer) clearTimeout(timer);
      timer = setTimeout(async () => {
        try {
          await buildFrontend({ skipTypecheck: true });
          console.log('[node-dev] Rebuilt frontend bundle');
        } catch (err) {
          console.error('[node-dev] Rebuild failed:', err instanceof Error ? err.message : err);
        }
      }, 150);
    });
  }

  const server = http.createServer(serveStaticFile);
  server.listen(PORT, HOST, () => {
    console.log(
      `CodeQuery pure Node.js server listening on http://${HOST}:${PORT} (proxying /api -> ${API_TARGET.origin})`,
    );
  });
}

main().catch((err) => {
  console.error(err);
  process.exit(1);
});
