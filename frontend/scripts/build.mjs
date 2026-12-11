import { spawnSync } from 'node:child_process';
import fs from 'node:fs';
import path from 'node:path';
import { fileURLToPath } from 'node:url';
import esbuild from 'esbuild';

const __filename = fileURLToPath(import.meta.url);
const __dirname = path.dirname(__filename);
const FRONTEND_DIR = path.resolve(__dirname, '..');
const DIST_DIR = path.join(FRONTEND_DIR, 'dist');
const ASSETS_DIR = path.join(DIST_DIR, 'assets');

export async function buildFrontend({ skipTypecheck = false } = {}) {
  if (!skipTypecheck) {
    const tscBin = path.join(FRONTEND_DIR, 'node_modules', '.bin', 'tsc');
    const tscResult = spawnSync(tscBin, ['--noEmit'], {
      cwd: FRONTEND_DIR,
      stdio: 'inherit',
    });
    if (tscResult.status !== 0) {
      throw new Error(`TypeScript check failed with exit code ${tscResult.status ?? 1}`);
    }
  }

  fs.rmSync(DIST_DIR, { recursive: true, force: true });
  fs.mkdirSync(ASSETS_DIR, { recursive: true });

  const apiBase = process.env.API_BASE_URL ?? '/api/v1';

  await esbuild.build({
    entryPoints: [path.join(FRONTEND_DIR, 'src', 'main.tsx')],
    bundle: true,
    minify: true,
    sourcemap: true,
    format: 'esm',
    target: ['es2022'],
    jsx: 'automatic',
    outdir: ASSETS_DIR,
    entryNames: 'app',
    define: {
      'process.env.NODE_ENV': '"production"',
      'globalThis.__CODEQUERY_API_BASE__': JSON.stringify(apiBase),
    },
    loader: {
      '.css': 'css',
    },
  });

  const templateHtml = fs.readFileSync(path.join(FRONTEND_DIR, 'index.html'), 'utf-8');
  const cssExists = fs.existsSync(path.join(ASSETS_DIR, 'app.css'));
  const styleTag = cssExists ? '    <link rel="stylesheet" href="/assets/app.css" />\n  ' : '  ';
  const builtHtml = templateHtml
    .replace('</head>', `${styleTag}</head>`)
    .replace(
      /<script\s+type="module"\s+src="\/src\/main\.tsx"\s*><\/script>/,
      '<script type="module" src="/assets/app.js"></script>',
    );

  fs.writeFileSync(path.join(DIST_DIR, 'index.html'), builtHtml, 'utf-8');
  return DIST_DIR;
}

const isDirectRun = path.resolve(process.argv[1] || '') === __filename;
if (isDirectRun) {
  const skipTypecheck = process.argv.includes('--skip-typecheck');
  const start = Date.now();
  buildFrontend({ skipTypecheck })
    .then(() => {
      console.log(`Built CodeQuery frontend into ${DIST_DIR} in ${Date.now() - start}ms (Node.js + esbuild)`);
    })
    .catch((err) => {
      console.error(err instanceof Error ? err.message : err);
      process.exit(1);
    });
}
