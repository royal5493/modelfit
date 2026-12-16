import { spawnSync } from 'node:child_process';
import fs from 'node:fs';
import os from 'node:os';
import path from 'node:path';
import { build } from 'esbuild';

const outFile = path.join(os.tmpdir(), `modelfit-test-${process.pid}.mjs`);

try {
  await build({
    entryPoints: ['tests/modelfit.test.ts'],
    bundle: true,
    platform: 'node',
    format: 'esm',
    outfile: outFile,
  });

  const res = spawnSync(process.execPath, ['--test', outFile], { stdio: 'inherit' });
  process.exitCode = res.status ?? 1;
} finally {
  if (fs.existsSync(outFile)) {
    fs.unlinkSync(outFile);
  }
}
