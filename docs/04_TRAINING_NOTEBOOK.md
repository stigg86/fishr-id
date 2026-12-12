# 04 · Training notebook: how to run it, and what can go wrong

*Round 2, job 4. Notebook: `notebooks/train_kaggle.ipynb` (generated from
`notebooks/train_kaggle.py`, which is the file to edit and review). Helpers:
the `fishrid/` package.*

> **Testing status, honestly:** the pure-Python parts (metadata streaming,
> manifest caps, attribution, pHash dedupe, leak-free splits, temperature
> scaling, metrics, CLIP scoring and probe, attribution guard, frozen-split
> reuse) are covered by `tests/test_fishrid.py` on synthetic data. GitHub
> Actions (`.github/workflows/tests.yml`) runs them on every push, so
> "tests pass" can be checked there instead of taken on trust. **The
> TensorFlow parts (`fishrid/tfmodel.py`, the training, export and
> conversion cells) and `parity/parity_node.mjs` have not been run**: the
> environment I wrote them in has no TensorFlow, GPU or npm access. They're
> syntax-checked only. That's why `SMOKE_TEST = True` exists: run it first.

## 1. One-time setup on Kaggle

1. *New Notebook → File → Import Notebook →* GitHub URL of
   `notebooks/train_kaggle.ipynb` (or upload the file).
2. Settings: **Accelerator = GPU T4** (×1 is enough; the code doesn't use
   the second GPU), **Internet = On**.
3. Inputs (optional, *Add Input*):
   - `fishr-field-set`: **private** Kaggle dataset, `images/<filename>`
     matching `eval/field_set/labels.csv`. Only ever evaluated on, and
     copied to `/tmp` so it never ends up in saved outputs.
   - `fishr-id-cache`: the `out/` folder from an earlier run (see §3).

## 2. The stages and what they cost

| § | Stage | What happens | Rough time (estimates) |
|---|---|---|---|
| 1 | `metadata` | Streams `taxa`, `observations` (13.9 GB gz), `photos` (21.5 GB gz), `observers` from the public S3 bucket with pandas' C parser in 2–4 M-row chunks. Keeps research grade + CC0/CC-BY + our taxa. Writes `manifest_v1.csv`, `ATTRIBUTION.csv`, `coverage_manifest.csv`, `licence_tally.csv`. | ~35 GB download plus parsing; plan for **about an hour**. Nothing big touches disk. |
| 2 | `images` | 32 threads download `medium` images, resize to 384 px long side, JPEG q92 → `out/images/{photo_id}.jpg` | ~17k images ≈ 1 GB, a few minutes |
| 3 | `dedupe` | 64-bit pHash. Hamming ≤ 6 → keep one per cluster (CC0, then first photo, preferred); **clusters with conflicting labels are dropped entirely**. Field set vs all candidates at ≤ 8 → **aborts** on any match. | seconds to minutes |
| 4 | `domains` | `scripts/clip_domain_tag.py` (job 3) → `domain_tags.csv`, `domain_emb.npy`, and the 600-image `domain_sample.csv` to label | minutes |
| 5 | `split` | Union-find groups on photographer **and** pHash ≤ 10 similarity, then `StratifiedGroupKFold` (k=7): fold 0 = test, fold 1 = val (~14% each). Val is then halved by group into `val_stop` (early stopping) and `val_cal` (temperature + abstain). Commons/external images are train-only. Writes `splits_v1.csv` (with pHash) and `ATTRIBUTION_final.csv`; **stops if any training image lacks an attribution row**. **Asserts no group spans two splits.** If `split` is skipped, the frozen split is reused; new rows go to train unless their photographer or a near-duplicate is in val/test (then dropped, with counts printed). | seconds |
| 6 | datasets | Balanced sampler (P(class) ∝ n^0.5), angler-style images repeated 2.5×, augmentation preview saved to `augment_examples.png`. **Look at this image before training.** | — |
| 7 | `train` | Head only, 6 epochs at 1e-3 → unfreeze top 50% (BatchNorm frozen) → AdamW, cosine with 1-epoch warmup to 1e-4, up to 25 epochs, early stop on **val macro-F1** (patience 5), best checkpoint kept | MNv3-L on ~13k train images: roughly 1–3 min/epoch on a T4, so under an hour (estimate) |
| 8 | `calibrate` | On `val_cal` only: temperature T fitted on NLL; abstain threshold = lowest τ giving ≥ 90% accuracy on answered images; "other fish" top-1 also abstains | seconds |
| 9 | `evaluate` | iNat test (all), iNat test (out-of-water), **field set**. Top-1/top-3 with 95% Wilson CIs, macro-F1, ECE, per-class recall, confusion matrix, top confusions, abstain rate | seconds |
| 10 | `export` | Float32 rebuild + temperature + softmax baked in → Keras 3 `model.export` (SavedModel) → `tensorflowjs_converter --quantize_float16` **in its own venv** → `web_model_<arch>/` + `labels.json`, `preprocess.json`, `thresholds.json` + parity cases | a few minutes (venv install dominates) |

Set `STAGES` to run a subset (e.g. only `["metadata"]` for the first
session). If `split` is skipped, the notebook reuses `out/splits_v1.csv`,
which is how you keep the split frozen across experiments.

## 3. Recommended order

1. **Session 1:** `STAGES=["metadata"]`. When it's done, *Save Version*,
   then *New Dataset from output* → `fishr-id-cache`. Commit
   `coverage_manifest.csv` and `licence_tally.csv` to `data/`. They're the
   photo-licence counts that replace the GBIF observation-licence counts in
   `species_v1.csv`.
2. **Session 2:** attach the cache, `SMOKE_TEST=True`, all stages. Fix
   whatever breaks. The TF code is untested (see the box at the top).
   `SMOKE_TEST=True` without the cache raises an error instead of starting
   the ~35 GB stream.
3. **Session 3:** `SMOKE_TEST=False`, stages `images` → `domains`. Label
   `domain_sample.csv`, validate CLIP (docs/03). Update the cache.
4. **Session 4:** the full run, `ARCH="mnv3l"`. Then the same with
   `ARCH="effb0"`, skipping `split` so both use the identical split.
5. Compare **field-set** top-3 and macro-F1. Ship the smaller model unless
   the bigger one is clearly better on the field set (round 1 rule).

## 4. Augmentation recipe (as implemented in `fishrid/tfmodel.py`)

Pad to square (grey 114) → random resized crop (area 0.45–1.0, aspect
0.75–1.33) → **30%: rotate ±90° (held-by-the-jaw vertical shots)** →
horizontal flip → brightness ±0.18, contrast 0.75–1.25, saturation
0.6–1.2, hue ±0.03 → **30%: post-mortem fade** (blend 20–55% towards grey,
contrast × 0.7–0.9, slight darkening) → 30%: white-balance gains 0.88–1.12
per channel → 15%: Gaussian blur σ 0.6–1.6 → 30%: JPEG quality 35–95 →
25%: random erase 2–12% of the image with a flat colour (hands, fingers) →
per batch: rotation ±25° filling with grey.

Hue is kept small on purpose: colour is real signal (dorada's gold band,
vieja's colours) and must not be augmented away.

## 5. Gotchas this notebook already handles (don't "fix" them back)

- **Keras 3 and the TF.js converter don't get along** (the `save_format`
  error, `.keras` conversion corrupting weights, the "InputLayer should be
  passed either a batchInputShape" load error). The notebook goes Keras 3 →
  `model.export()` SavedModel → `--input_format=tf_saved_model
  --output_format=tfjs_graph_model`, and the app loads it with
  `tf.loadGraphModel`. Never use a layers model.
- **`pip install tensorflowjs` can replace Kaggle's TensorFlow.** It's
  installed into `/tmp/tfjs_env` and only the converter runs from there.
  The converter is pinned (`TFJS_VERSION = "4.22.0"`), and
  `parity/package.json` pins the same `@tensorflow/tfjs` runtime, so the
  converter and the parity test can't drift apart. If Kaggle's Python
  outgrows that release, bump both together.
- **TF.js has no float16 tensors.** If mixed precision is ever enabled for
  training, the export still rebuilds the model under `float32` before
  saving (`build_export_model`). `--quantize_float16` only compresses the
  *weights* in the files; compute stays float32 in the browser.
- **Temperature and softmax are inside the exported graph**, so the app
  reads calibrated probabilities directly. `thresholds.json` records T for
  the model card, but the app must *not* apply it again.
- **Preprocessing contract** (`preprocess.json`): pad to a centred square
  with grey 114, resize to 224, RGB float 0–255, no normalisation (both
  backbones include their own rescaling). `parity/preprocess.js` is the
  reference browser implementation. Copy it rather than rewriting it.
- **EXIF orientation:** `tf.io.decode_jpeg` ignores it. Field photos are
  rotated upright with PIL first. In the app, `createImageBitmap(...,
  {imageOrientation: "from-image"})` does the same.
- **The field set is never in `out/`.** It's oriented into `/tmp`, so it
  can't leak into saved outputs or the cache dataset.

## 6. Parity test (Python vs JavaScript)

The export writes `out/parity_cases_<arch>.json` and
`out/parity_inputs_<arch>.bin`: 40 test images as **exact uint8 input
tensors**, plus the SavedModel's probabilities for them. The notebook also
prints SavedModel-vs-Keras max |Δp|, which should be ~1e-6.

Download `out/web_model_<arch>/` and the two parity files, then:

```bash
cd parity && npm install
node parity_node.mjs ../out/web_model_mnv3l ../out/parity_cases_mnv3l.json
```

**Pass:** max |p_js − p_py| ≤ 0.02 on every case (the float16 weights cause
small drift), and no top-1 flip where Python's top-1 leads by more than
0.05. Exit code 0/1, so it can run in CI later.

This checks the **model** conversion. The **app's preprocessing** is a
separate risk. Once FISHR loads the model, run the same 40 original
JPEGs through `fishridInput()` in the app and compare top-1 with the
notebook's `eval_preprocess` output. Expect ≥ 95% agreement; canvas
resampling differs slightly from TF's area resize.

## 7. What to commit after a real run

Commit: `out/splits_v1.csv` → `data/splits_v1.csv`,
`out/coverage_manifest.csv`, `out/licence_tally.csv`,
`out/eval_results_<arch>.json` → `eval/`, `out/confusion_<arch>.png`,
`out/train_log_<arch>.csv`, the model-card table the last cell prints, and
`data/domain_labels_*.csv`.

**Don't commit** images, metadata dumps, `*.keras`, SavedModels or web-model
shards (`.gitignore` already blocks most of these). Release the web model as
a GitHub Release asset together with `ATTRIBUTION.csv`, `labels.json`,
`preprocess.json` and `thresholds.json`.

## 8. EfficientNet-B0 flag

`ARCH = "effb0"` swaps in `keras.applications.EfficientNetB0` (ImageNet
weights, built-in rescaling, 0–255 input). Everything else is identical,
including the split, so the comparison is fair. Expect ~1.5–2× training
time and a ~2 MB larger float16 web model (round 1 estimates).
