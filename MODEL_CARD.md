# Model card — fishr-id

> **Status: no model trained yet.** This card is a skeleton to fill in after
> the first training run. Do not quote any accuracy figure until the field
> test set section below is completed with real numbers.

## Model details

- **Name / version:** _TBD (e.g. fishr-id v1.0)_
- **Architecture:** MobileNetV3-Large, 224×224 input _(planned; confirm)_
- **Framework / export:** TensorFlow/Keras → TF.js graph model, float16
  quantised _(planned)_
- **Model size:** _TBD MB_
- **Classes:** 16 species + "other fish" (see `data/species_v1.csv`)
- **Output:** top-3 species with calibrated confidence; abstains below
  threshold _TBD_
- **Weights licence:** CC-BY 4.0
- **Code licence:** MIT

## Intended use

- **Primary:** suggesting species ID for shore-caught fish in the Canary
  Islands inside the FISHR catch-log app, offline on the user's phone.
  The angler always confirms; nothing auto-saves.
- **Not intended for:** regulatory/legal species determination, minimum-size
  or closed-season compliance decisions, food safety ("is this safe to
  eat?"), or identification outside the listed species/region. A wrong ID
  must never be the basis for keeping a protected or undersized fish —
  when in doubt, the app shows "not sure" and the angler checks.

## Training data

- **Source:** iNaturalist Open Data (AWS), CC0 + CC-BY photos only,
  research-grade observations. _Snapshot date: TBD. Manifest:
  `data/manifest_v1.csv`. Attribution: `ATTRIBUTION.csv`._
- **Images per class:** _TBD table_
- **Known bias:** mostly underwater diver photography; pelagic species
  (mackerel, horse mackerel, bonito, amberjack) effectively absent in v1.
  See `docs/RESEARCH_NOTE.md` §2–3.
- **Own/angler photos in training:** _TBD (count, licence grant)_
- **Splits:** by photographer (`observer_id`) and visual similarity
  (pHash ≤ 10), near-duplicates (≤ 6) removed. ~71% train / ~14% val /
  ~14% test. Validation is halved by group: **`val_stop`** chooses the
  checkpoint (early stopping on macro-F1, head-only model as fallback) and
  **`val_cal`** fits the temperature and the abstain threshold. The test
  set and field set are never used for any choice. _Seed / counts: TBD_
- **Commons / external images:** train split only, never val/test.
  _Count per class: TBD_
- **Attribution:** every training image has a row in
  `ATTRIBUTION_final.csv` (iNat and Commons); the training run refuses to
  start otherwise.

## Evaluation

Report all three test sets separately. **The field set is the headline
number**; never headline the iNat-only figure.

| Test set | n | Top-1 | Top-3 | Macro-F1 |
|---|---:|---:|---:|---:|
| iNat held-out (all) | _TBD_ | _TBD_ | _TBD_ | _TBD_ |
| iNat held-out (out-of-water) | _TBD_ | _TBD_ | _TBD_ | _TBD_ |
| **Field set (real catches)** | _TBD_ | _TBD_ | _TBD_ | _TBD_ |

- Field set composition: _TBD (species, photographers, date range, frozen
  before training: yes/no)_
- 95% confidence intervals: _TBD_
- Abstain rate / accuracy when not abstaining: _TBD_
- Calibration (temperature, ECE before/after, fitted on `val_cal`): _TBD_
- Per-class recall: _TBD table_
- Worst confusion pairs: _TBD (expect Diplodus group; mero vs abade)_
- Browser parity test (Python vs TF.js logits): _TBD_
- On-device latency (device, backend, warm/cold): _TBD_

## Limitations

- Covers only the listed species; everything else should land in
  "other fish" / abstain — _measure how often it doesn't: TBD_.
- Trained mostly on underwater photos; accuracy on dead fish on rocks is
  the field-set number above, not the iNat number.
- Lookalike breams (*Diplodus* spp.) and groupers (mero/abade) are expected
  weak spots, especially juveniles and faded dead fish.
- Canary forms (e.g. *Diplodus sargus cadenati*) may differ from
  Mediterranean training photos.
- _Add anything else the evaluation turns up — honesty here is the point._

## Ethical / legal notes

- Training photos are CC0/CC-BY only; photographers credited in
  `ATTRIBUTION.csv`. No NC/ND/SA material in v1.
- Catch-photo contributions require an explicit CC0/CC-BY grant from the
  photographer (in-app opt-in planned).
- Identification is a suggestion for a personal catch log, not an authority
  on protected species or size limits.

## Changelog

- _TBD — v1.0 first trained model_
