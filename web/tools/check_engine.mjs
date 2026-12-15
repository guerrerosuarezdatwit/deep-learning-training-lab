// Verifies that the browser engine reproduces PyTorch's logits.
// Usage: node web/tools/check_engine.mjs [web/data]
import { readFileSync, existsSync } from 'node:fs';
import { createModel, decodeBase64 } from '../js/engine.js';

const root = process.argv[2] || new URL('../data', import.meta.url).pathname;
const index = JSON.parse(readFileSync(`${root}/index.json`, 'utf8'));
let failed = false;

for (const run of index.runs) {
  const dir = `${root}/${run.id}`;
  if (!existsSync(`${dir}/check.json`)) continue;
  const meta = JSON.parse(readFileSync(`${dir}/model.json`, 'utf8'));
  const bytes = decodeBase64(new Uint8Array(readFileSync(`${dir}/weights.b64.txt`)));
  const model = createModel(meta, bytes.buffer);
  const check = JSON.parse(readFileSync(`${dir}/check.json`, 'utf8'));
  let worst = 0, agree = 0, ms = 0;
  check.inputs.forEach((inp, i) => {
    const out = model.run(Float32Array.from(inp));
    ms += out.ms;
    const ref = check.logits[i];
    out.logits.forEach((v, k) => { worst = Math.max(worst, Math.abs(v - ref[k])); });
    const a = out.logits.indexOf(Math.max(...out.logits));
    const b = ref.indexOf(Math.max(...ref));
    agree += a === b;
  });
  const ok = agree === check.inputs.length && worst < 0.05;
  failed ||= !ok;
  console.log(`${ok ? 'PASS' : 'FAIL'} ${run.id}: argmax ${agree}/${check.inputs.length}, ` +
    `max |dlogit| ${worst.toFixed(4)} (float16 weights), ${(ms / check.inputs.length).toFixed(1)} ms/image`);
}
process.exit(failed ? 1 : 0);
