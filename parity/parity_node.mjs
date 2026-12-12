// Python-vs-JavaScript parity test for the exported TF.js graph model.
//
// The notebook writes, next to web_model_<arch>/:
//   parity_cases_<arch>.json   class names + Python (SavedModel) probabilities
//   parity_inputs_<arch>.bin   the exact uint8 input tensors, 224x224x3 each
//
// Usage (Node >= 18, from this folder):
//   npm install
//   node parity_node.mjs ../out/web_model_mnv3l ../out/parity_cases_mnv3l.json
//
// Pure-JS CPU backend (no native build). It's slow (~1-3 s per image) but
// that doesn't matter for 40 images. Exit code 0 = pass.
//
// Pass criteria (float16 weights allow small drift):
//   * max |p_js - p_py| <= 0.02 for every case
//   * top-1 identical for every case where Python's top-1 beats top-2 by > 0.05

import * as tf from "@tensorflow/tfjs";
import { readFile } from "node:fs/promises";
import path from "node:path";

const MAX_ABS = 0.02;
const MARGIN = 0.05;

async function loadGraphModelFromDir(dir) {
  const json = JSON.parse(await readFile(path.join(dir, "model.json"), "utf8"));
  const handler = {
    load: async () => {
      const specs = [];
      const parts = [];
      for (const group of json.weightsManifest) {
        specs.push(...group.weights);
        for (const p of group.paths) parts.push(await readFile(path.join(dir, p)));
      }
      const total = parts.reduce((n, b) => n + b.byteLength, 0);
      const all = new Uint8Array(total);
      let off = 0;
      for (const b of parts) { all.set(b, off); off += b.byteLength; }
      return {
        modelTopology: json.modelTopology,
        weightSpecs: specs,
        weightData: all.buffer,
        format: json.format,
        generatedBy: json.generatedBy,
        convertedBy: json.convertedBy,
        signature: json.signature,
        userDefinedMetadata: json.userDefinedMetadata,
        modelInitializer: json.modelInitializer,
      };
    },
  };
  return tf.loadGraphModel(handler);
}

function argmax2(a) {
  let i1 = 0, i2 = -1;
  for (let i = 1; i < a.length; i++) {
    if (a[i] > a[i1]) { i2 = i1; i1 = i; }
    else if (i2 < 0 || a[i] > a[i2]) i2 = i;
  }
  return [i1, i2];
}

const [modelDir, casesPath] = process.argv.slice(2);
if (!modelDir || !casesPath) {
  console.error("usage: node parity_node.mjs <web_model_dir> <parity_cases.json>");
  process.exit(2);
}

await tf.setBackend("cpu");
const cases = JSON.parse(await readFile(casesPath, "utf8"));
const inputs = await readFile(path.join(path.dirname(casesPath), cases.inputs_file));
const [H, W, C] = cases.input_shape;
const per = H * W * C;
const model = await loadGraphModelFromDir(modelDir);
const labels = JSON.parse(await readFile(path.join(modelDir, "labels.json"), "utf8"));
if (JSON.stringify(labels) !== JSON.stringify(cases.class_names)) {
  console.error("FAIL: labels.json does not match the class order in parity cases");
  process.exit(1);
}

let worst = 0, flips = 0, strictFlips = 0;
for (let k = 0; k < cases.cases.length; k++) {
  const u8 = inputs.subarray(k * per, (k + 1) * per);
  const x = tf.tensor4d(Float32Array.from(u8), [1, H, W, C]);
  const y = model.predict(x);
  const pJs = Array.from(await (Array.isArray(y) ? y[0] : y).data());
  tf.dispose([x, y]);
  const pPy = cases.cases[k].probs;
  const diff = Math.max(...pJs.map((v, i) => Math.abs(v - pPy[i])));
  worst = Math.max(worst, diff);
  const [a1, a2] = argmax2(pPy);
  const [b1] = argmax2(pJs);
  if (a1 !== b1) {
    flips++;
    if (pPy[a1] - pPy[a2] > MARGIN) strictFlips++;
    console.log(`  case ${k} (${cases.cases[k].photo_id}): py=${labels[a1]} js=${labels[b1]} max|dp|=${diff.toFixed(4)}`);
  }
}
const pass = worst <= MAX_ABS && strictFlips === 0;
console.log(`${cases.cases.length} cases | worst max|dp| = ${worst.toFixed(5)} | ` +
  `top-1 flips = ${flips} (${strictFlips} with margin > ${MARGIN}) -> ${pass ? "PASS" : "FAIL"}`);
process.exit(pass ? 0 : 1);
