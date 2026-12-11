import { spawnSync } from 'node:child_process';
import fs from 'node:fs';
import path from 'node:path';
import { fileURLToPath } from 'node:url';
import esbuild from 'esbuild';

const __filename = fileURLToPath(import.meta.url);
const __dirname = path.dirname(__filename);
const FRONTEND_DIR = path.resolve(__dirname, '..');

const ignoreCssPlugin = {
  name: 'ignore-css',
  setup(build) {
    build.onLoad({ filter: /\.css$/ }, () => ({ contents: '', loader: 'js' }));
  },
};

async function runTests() {
  const tmpDir = fs.mkdtempSync(path.join(FRONTEND_DIR, '.tmp-test-'));
  const setupFile = path.join(tmpDir, 'setup.mjs');
  const testFile = path.join(tmpDir, 'app.test.mjs');

  try {
    await esbuild.build({
      entryPoints: [path.join(FRONTEND_DIR, 'src', 'test', 'setup.ts')],
      bundle: true,
      platform: 'node',
      format: 'esm',
      target: ['node20'],
      packages: 'external',
      outfile: setupFile,
    });

    await esbuild.build({
      entryPoints: [path.join(FRONTEND_DIR, 'src', 'test', 'App.test.tsx')],
      bundle: true,
      platform: 'node',
      format: 'esm',
      target: ['node20'],
      jsx: 'automatic',
      packages: 'external',
      outfile: testFile,
      plugins: [ignoreCssPlugin],
      define: {
        'process.env.NODE_ENV': '"test"',
        'globalThis.__CODEQUERY_API_BASE__': '"/api/v1"',
      },
    });

    const result = spawnSync(process.execPath, ['--import', setupFile, '--test', testFile], {
      cwd: FRONTEND_DIR,
      stdio: 'inherit',
    });
    process.exitCode = result.status ?? 1;
  } finally {
    fs.rmSync(tmpDir, { recursive: true, force: true });
  }
}

runTests().catch((err) => {
  console.error(err);
  process.exit(1);
});
