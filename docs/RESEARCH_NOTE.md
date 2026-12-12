# fishr-id — research note (v1 planning)

Prepared 12 Dec 2026. Audience: whoever builds the dataset pipeline and
integration. Scope: datasets and licensing, species coverage, domain gap,
architecture, training, evaluation, risks.

> This is planning research, not results. No model has been trained yet.
> Species counts are research-grade iNaturalist observations with images,
> via GBIF (dataset `50c9509d-22c7-4a22-a47d-8c48425ef4a7`), pulled
> 12 Dec 2026 and independently re-verified the same day — all 25 counts
> matched exactly. See `data/coverage_counts.csv`.

## TL;DR

1. Train only on CC0 + CC-BY photos, from the iNaturalist Open Data bucket
   on AWS — not by scraping the iNat API. Ship an `ATTRIBUTION.csv`. Leave
   out NC, ND and SA for v1.
2. The CC0/CC-BY filter cuts usable data about 7×: ~85% of iNat fish
   observations are CC-BY-NC. Shallow reef and rocky-shore species still
   have plenty. The pelagics shore anglers catch most (mackerel, horse
   mackerel, bonito, amberjack) have almost nothing, because iNat photos
   come mostly from divers.
3. v1 = 16 species + an "other fish" class. Pelagics and *Serranus* wait
   for v1.1, once we have our own angler photos.
4. The biggest risk is domain gap, not the model. Most iNat images are
   underwater; users photograph dead fish on rocks. Build a field test set
   of real catch photos before training, and quote only that number
   publicly.
5. Model: MobileNetV3-Large (224), EfficientNet-B0 as comparison. Export
   as a TF.js graph model quantised to float16 (~6–8 MB). Train on free
   Kaggle T4s in under an hour.

## 1. Dataset sources and licence verdicts

Two separate layers:

1. **Copyright licence on each photo**, set by the photographer (CC0,
   CC-BY, CC-BY-NC, CC-BY-SA, ND variants, or all rights reserved). The
   licence travels with the image wherever you get it.
2. **Platform terms of use.** iNaturalist's Terms of Use (Section 7)
   prohibit using iNat data to train AI/ML models for commercial purposes.
   Those terms govern the website, apps and API. Forum discussion suggests
   the AWS Open Data bucket is governed only by the photo licences, but
   that reading isn't settled.

FISHR is free with no ads, so it's non-commercial today. That stops being
true if FISHR ever adds ads, a paid tier, or gets folded into a paid
product. Decide now whether that could ever happen — it's much cheaper to
train clean from day one than to retrain later.

Whether trained weights count as a "derivative work" of the training images
is legally unsettled; this note isn't legal advice. The safe position is to
use only licences that allow commercial use and adaptation, so the question
doesn't matter.

| Source | Verdict |
|---|---|
| iNat Open Data (AWS `s3://inaturalist-open-data`) — CC0 / CC-BY photos | ✅ Primary source. Needs attribution (CC-BY): keep `ATTRIBUTION.csv` with photo_id, observer login/name, licence. |
| iNat Open Data — CC-BY-NC (~85% of fish photos) | ⚠️ Exclude from v1. Taints the weights if FISHR ever monetises. If ever used, separate clearly-labelled `-nc` model. |
| iNat — CC-BY-SA | ⚠️ Exclude from v1 (ShareAlike could force the model's licence). |
| iNat — ND variants / all rights reserved | ❌ Exclude. |
| Scraping the iNat API / website | ❌ Don't. API is for apps, not bulk data; ToS AI clause applies directly. Use the AWS bucket. |
| GBIF (iNat research-grade dataset) | ✅ For counting/planning. Images resolve back to iNat; same photo-licence rules. |
| FishBase (~20k photos, mostly CC-BY-NC / per-photo copyright) | ❌ Reference only, not training. |
| Fish4Knowledge (Taiwan reef video frames) | ❌ Wrong species, wrong domain, unclear licence. |
| Fish-Vista / FishAIR (museum specimens) | ❌ Mostly CC-BY-NC, mostly American freshwater. |
| Wikimedia Commons (per-file CC0/CC-BY/SA) | ✅ Worth mining for angler/market-style photos iNat lacks. Filter per file, verify labels by hand. |
| Our own photos (Stig, friends, opted-in FISHR users) | ✅✅ Most valuable long-term. Needs explicit in-app opt-in granting CC0/CC-BY. |

### Metadata access (verified 12 Dec 2026)

The bucket root holds individual gzipped tables — no need for the 37 GB
metadata tarball:

- `taxa.csv.gz` — 40 MB. Columns: `taxon_id, ancestry, rank_level, rank,
  name, active` (1,681,330 rows).
- `observers.csv.gz` — 18 MB. Columns: `observer_id, login, name`.
- `observations.csv.gz` — 13.9 GB. Columns: `observation_uuid,
  observer_id, latitude, longitude, positional_accuracy, taxon_id,
  quality_grade, observed_on, anomaly_score`.
- `photos.csv.gz` — 21.5 GB. Columns: `photo_uuid, photo_id,
  observation_uuid, observer_id, extension, license, width, height,
  position`. Licence values look like `CC-BY-NC`.
- Image URL: `https://inaturalist-open-data.s3.amazonaws.com/photos/{photo_id}/medium.{extension}`
  (medium = 500px long side).

`scripts/build_manifest.py` streams these tables and keeps only
research-grade observations of listed species with CC0/CC-BY photos, so the
full tables are never loaded into memory — but streaming still downloads
them, so run it somewhere with fast network (Kaggle) or against local files.

## 2. Species coverage (actual counts)

Research-grade iNat observations with images, worldwide (not Canaries-only),
via GBIF, 12 Dec 2026. Observation counts, not photo counts (~1.3–2 photos
per observation; use at most 1–2 per observation to avoid near-duplicates).
Licence shown is the observation licence; the pipeline filters on photo
licence, which is usually but not always the same. Full table:
`data/species_v1.csv` and `data/coverage_counts.csv`.

**v1 (16):** *Thalassoma pavo* 1,369 · *Sarpa salpa* 1,215 ·
*Diplodus vulgaris* 1,163 · *Diplodus sargus* 1,016 ·
*Sparisoma cretense* 960 · *Oblada melanura* 792 ·
*Mullus surmuletus* 551 · *Epinephelus marginatus* 448 ·
*Dicentrarchus labrax* 412 · *Sparus aurata* 303 ·
*Diplodus puntazzo* 298 · *Mycteroperca fusca* 296 · *Muraena helena* 290 ·
*Boops boops* 233 · *Diplodus cervinus* 227 · *Balistes capriscus* 207
(CC0+CC-BY observations each).

**v1.1 candidates:** *Serranus atricauda* 120 · *Seriola dumerili* 117 ·
*Spondyliosoma cantharus* 91 · *Dentex dentex* 86 · *Pagrus pagrus* 83.

**Excluded (too little licensed data):** *Pomadasys incisus* 57 ·
*Sarda sarda* 40 · *Scomber colias* 24 · *Trachurus trachurus* 20.

What this tells us:

- The ~85% NC share is consistent across species; the CC0/CC-BY filter
  costs roughly 7× in volume.
- iNat is biased toward divers/snorkellers. Reef and rocky-shore species
  have lots of data; pelagics shore anglers catch constantly (caballa,
  chicharro, bonito) have almost none. **v1 will not cover some of FISHR's
  most common catches** — say so in the README, and make them the first
  target for our own photo collection.
- Practical floor: ~150 usable images per class; 300+ is comfortable; cap
  ~1,000 per class.
- Add one **"other fish"** class (mix of other Canary/NE-Atlantic species,
  including the v1.1/excluded ones and common non-target fish). Without it,
  the model forces every unknown catch into one of the 16.
- Not yet counted: rays, *Serranus cabrilla/scriba*, *Kyphosus*, mullets,
  *Trachurus picturatus*, *Pagellus* spp. The pipeline prints coverage for
  every species in `data/species_v1.csv`; extend that file to count more.
- Canary forms differ (e.g. *Diplodus sargus cadenati* vs Mediterranean
  *D. s. sargus*). Oversample Macaronesian observations where possible;
  roll subspecies up to species level (the pipeline does this via the taxa
  ancestry chain).

## 3. Domain gap: underwater vs dead fish on rocks

The biggest threat to real-world accuracy. A model trained on underwater
shots learns blue water, swimming pose and live colours. On a dead fish in
hand or on a rock: colours/patterns fade or darken (the very features that
separate lookalikes), pose/framing changes (side-on, vertical by the jaw,
hands/rods/buckets in frame), lighting changes (harsh sun, flash, phone
HDR). Expect ~85% on underwater test images to drop noticeably — possibly
10–25 points — on real catch photos. Only the field test set (§6) tells us
the true number.

Mitigations, roughly in order of value:

1. **Mine the in-domain subset.** Tag candidate images offline with a
   zero-shot CLIP model (OpenCLIP, Apache-2.0): "fish underwater" vs "dead
   fish held in a hand" / "fish on rocks" / "fish on boat deck" / "fish at
   a market". Oversample out-of-water images 2–3×; report accuracy per
   subset.
2. **Crop to the fish** with an open-vocabulary detector (OWL-ViT /
   Grounding DINO) offline; in the app, a "fill the frame" overlay.
3. **Add angler-style data:** Wikimedia Commons CC0/CC-BY, and above all
   our own catches. Even 30–50 real catch photos per species in training
   helps a lot — but keep the field test set separate.
4. **Targeted augmentation** (§5): rotations for held-vertical fish,
   brightness/white-balance shifts, mild desaturation for post-mortem
   fading. No heavy hue shifts — colour carries real signal.
5. **Merge** species photos genuinely can't separate (§6).

## 4. Architecture for TF.js on a mid-range Android

| | MobileNetV3-Large 224 | EfficientNet-B0 224 | MobileNetV3-Small | EfficientNet-Lite0 |
|---|---|---|---|---|
| Params (backbone) | ~3.0M | ~4.0M | ~1.7M | ~4.7M |
| ImageNet top-1 | ~75% | ~77% | ~65–68% | ~75% |
| Weights float16 TF.js | ~6–7 MB | ~8–9 MB | ~3–4 MB | ~9 MB |
| In tf.keras.applications | ✅ | ✅ | ✅ | ❌ |

**Recommendation: MobileNetV3-Large** as the shipping model (built for
phone CPUs, size/accuracy sweet spot); train EfficientNet-B0 as a
comparison. Skip EfficientNet-Lite (not in keras.applications, TF.js
conversion headaches).

Expected speed (WebGL, mid-range 2022–2024 Android): ~30–120 ms/image warm;
first inference 1–3 s+ while shaders compile, so warm up with a dummy
tensor on load. Try WebGPU in recent Chrome, fall back WebGL → WASM.
Benchmark on Stig's phone; these are estimates.

Expected accuracy (estimates from comparable fine-grained transfer-learning
projects, **not guarantees**): in-distribution iNat test top-1 ~80–88%,
top-3 ~93–97%; real catch photos top-1 maybe ~60–80% for v1, top-3
~85–90% — which is why showing top-3 is the right UX.

Export gotchas:

- Keras 3 / tensorflowjs_converter incompatibilities: use tf-keras
  (Keras 2, `TF_USE_LEGACY_KERAS=1`) or SavedModel →
  `--output_format=tfjs_graph_model` (recommended). Load with
  `tf.loadGraphModel`.
- `keras.applications.MobileNetV3*` has preprocessing built in (expects
  0–255 input). Don't also normalise in JS. Write a parity test: same
  image, Python vs browser, logits within ~1e-3.
- Quantise `--quantize_float16` (near-lossless). uint8 only if size
  matters, re-checking field-set accuracy.
- PWA: service worker caches the shards (or `indexeddb://`) so the model
  downloads once and works offline.

Alternative: PyTorch (timm) → ONNX → onnxruntime-web. Often less painful
conversion, bigger runtime. Stick with TF.js unless the converter fights.

## 5. Training setup

**Compute:** Kaggle Notebooks — 2× T4, ~30 GPU-hours/week, 12 h sessions,
20 GB disk, internet on to pull from S3. Colab free works but quotas are
opaque. Data ~10–17k images at medium size ≈ 1–2 GB; download is the slow
part. One T4: ~1–2 min/epoch, full run under an hour.

**Recipe (Keras):**

1. Head only: freeze backbone, GAP → Dropout(0.3) → Dense. AdamW lr 1e-3,
   5–8 epochs.
2. Fine-tune top ~40–60% of backbone, BatchNorm frozen, AdamW lr 1e-4
   cosine + 1-epoch warmup, weight decay 1e-4–1e-5, 20–30 epochs, early
   stopping on val macro-F1.
3. Loss: categorical cross-entropy, label smoothing 0.1. Batch 64.
   Input 224 (try 256 if the field set improves).

**Augmentation:** RandomResizedCrop (0.4–1.0), horizontal flip, ±30°
rotation plus random 90° rotations, brightness/contrast ±25%, hue ≤0.03,
saturation 0.6–1.2, mild blur, JPEG quality 40–95, small random erasing
(hands/fingers). MixUp/CutMix low-strength optional — test it.

**Imbalance:** cap ~1,000/class, class-balanced sampler or
class_weight ∝ 1/√n, report macro metrics. Max 1–2 images per observation.

**Calibration:** temperature scaling on validation (one scalar in JS before
softmax). Abstain rule: top-1 < ~0.45 or "other fish" wins → "Not sure —
here are the closest matches".

## 6. Evaluation: honest methodology

- **Split by photographer** (`observer_id`), not image/observation —
  otherwise one diver's 40 reef photos leak across splits and inflate
  accuracy. ~70/15/15 GroupShuffleSplit, stratified as far as possible.
- **Near-duplicate removal** across splits via perceptual hashing
  (pHash, Hamming ≤ 6). One image per observation in val/test.
- **Three test sets, reported separately:** (1) iNat held-out, all images;
  (2) iNat held-out, out-of-water only (CLIP-tagged, hand spot-checked);
  (3) **FISHR field set — the number we publish.** 300–500 real Tenerife
  catch photos, labelled/double-checked, frozen before training, never
  trained on.
- **Metrics:** top-1, top-3, macro-F1, per-class recall, confusion matrix,
  calibration error, abstain rate + accuracy-when-not-abstaining.

**Confusion pairs to watch:** the *Diplodus* group (*sargus/vulgaris/
cervinus/puntazzo* — band count, caudal spot, snout; fading blurs bands);
*Epinephelus marginatus* vs *Mycteroperca fusca* (mero vs abade);
*Sparus aurata* vs other silver breams once the gold band fades;
*Oblada* vs *Boops* vs *Spondyliosoma*; *Serranus* spp. when added.
Practically impossible from a photo → merge to genus: *Trachurus* spp. →
"Trachurus sp.", *Scomber* spp. → "Scomber sp.", *Seriola* spp., mullets →
family.

**What to claim publicly:** field-set top-1/top-3 with sample size and 95%
confidence interval (e.g. "top-3 87% ± 3% on 412 real catch photos, 16
species"), iNat number for context, species list spelled out. Never
headline the iNat-only figure.

## 7. Top risks

1. **Domain gap** (§3) — high likelihood, high impact. Field set, CLIP
   filtering, cropping, own data.
2. **Licence trap** — high impact if FISHR monetises. Train clean
   CC0/CC-BY, attribute everything, document provenance.
3. **Pelagic coverage gap** — most-caught shore species not in v1. Tell
   users plainly, make "other fish" work, prioritise own-photo collection
   for caballa/chicharro/bonito/medregal.
4. **Open-set failure** — without "other fish" + abstain, unknown catches
   get confident wrong answers. Both are required, not optional.
5. **Label noise** — research-grade is good, not perfect (juveniles, dead
   fish, taxonomy changes). Roll up via taxa table, hand spot-check ~50
   images/class, drop tiny/multi-species images.
6. **Lookalikes** (§6) — merge where needed, show top-3.
7. **TF.js conversion / preprocessing mismatch** — silent accuracy
   collapse. Parity test + graph-model export.
8. **Model size / first-load UX** — ≤ ~8 MB float16, cached, warm-up,
   progress bar on first download.
9. **Dataset drift** — photos deleted/relicensed, snapshot lags. Pin the
   metadata snapshot date and a manifest of photo_ids (+ SHA-256) in the
   repo for reproducibility.

## 8. Repo layout and licences

```
data/manifest_v1.csv     photo_id, species, split, sha256, licence, observer
ATTRIBUTION.csv          per-photo photographer credit (generated)
notebooks/train_kaggle.ipynb
export/                  TF.js graph model + labels.json + temperature.json
eval/field_set/          field test labels (photos only if ours to publish)
MODEL_CARD.md            data, licences, species, field metrics, confusions
```

Code MIT; model weights CC-BY 4.0 (compatible with CC0/CC-BY inputs, keeps
attribution clean).

## Sources

- iNaturalist Terms of Use §7: https://www.inaturalist.org/terms
- iNaturalist Open Data: https://github.com/inaturalist/inaturalist-open-data
  · https://registry.opendata.aws/inaturalist-open-data
- iNat developers page: https://www.inaturalist.org/pages/developers
- GBIF occurrence API, iNat research-grade dataset
  `50c9509d-22c7-4a22-a47d-8c48425ef4a7` (counts retrieved 2026-12-12)
- FishBase picture licensing: https://fishbase.de/summary/citation.php
- MobileNetV3 paper: https://arxiv.org/abs/1905.02244
- TF.js converter / Keras 3 issues: https://github.com/tensorflow/tfjs/issues/8229
