# 03 · CLIP domain filtering

*Round 2, job 3. Code: `fishrid/domain_prompts.py`,
`scripts/clip_domain_tag.py`, `tools/label_domains.html`. Hooked into the
training notebook's §4.*

## What it's for

Two uses, both narrow:

1. **Oversampling.** Photos that look like FISHR users' photos (dead or held
   fish, out of water) get `ANGLER_WEIGHT` (2.5×) in the training sampler.
2. **Honest reporting.** The iNat test set is reported separately for
   out-of-water images, which is the closest proxy to the field set we have
   at scale.

It doesn't choose labels, doesn't decide what's in the dataset (except an
optional `not_a_photo` drop, off by default), and never ships.

## Model

**OpenCLIP ViT-L-14, `laion2b_s32b_b82k`** (`laion/CLIP-ViT-L-14-laion2B-s32B-b82K`).

- **Licence:** MIT on the Hugging Face model card.
- **Why L/14:** it's the strongest of the MIT-licensed OpenCLIP models, and
  it's cheap at our scale. Embedding about 17k images on one T4 in fp16 is a
  matter of minutes (estimate; the script prints progress). A ViT-B-16
  would also do if Kaggle memory gets tight.
- **Provenance, said plainly:** LAION-2B is scraped web data. So is
  ImageNet, which the MobileNetV3 backbone was pretrained on. **No
  pretrained vision model is "clean" in the sense our training-data rule
  uses.** The project's line: the CC0/CC-BY rule governs **the images we
  train on and redistribute credit for**. Off-the-shelf pretrained models
  used as tools (CLIP for sorting) or as starting weights (ImageNet) are
  disclosed on the model card, not avoided. If Stig wants a stricter line
  for CLIP, the fallback is the linear probe below on ImageNet features,
  but that has the same provenance problem, just one step removed. Worth one
  sentence on the model card either way.

## Classes and prompts

Seven domains (`fishrid/domain_prompts.py`), 3–7 prompts each, averaged as
L2-normalised text embeddings (prompt ensembling):

| Domain | Meaning | Angler-style? |
|---|---|---|
| `underwater` | live fish in the sea or a rock pool, diver/snorkel shots | no |
| `in_hand` | held by a person (hand, fingers, held up by the jaw) | **yes** |
| `on_surface` | lying on rocks, concrete, pier, sand, ground | **yes** |
| `boat_deck` | on a boat deck, in a fish box on board | **yes** |
| `market_kitchen` | ice, tray, plate, cutting board, foil, counter | **yes** |
| `aquarium` | live fish behind glass | no |
| `not_a_photo` | drawing, engraving, stamp, specimen jar, X-ray, screenshot | no (drop candidate) |

**Decision variable:** `p_angler = p(in_hand) + p(on_surface) +
p(boat_deck) + p(market_kitchen)`. Summing the four angler-style classes is
more robust than trusting the argmax among them. CLIP often confuses "on
rocks" with "in hand" when a hand is half-visible, and for oversampling we
don't care which of the four it is.

Zero-shot scores use CLIP's standard logit scale of 100 and a softmax over
the 7 class embeddings.

## Thresholds

| Output | Rule | Default | Chosen how |
|---|---|---|---|
| `angler_style` | `p_angler ≥ τ` | τ = 0.5 | From the validation sample: highest-recall τ with precision ≥ 0.90 |
| `drop_not_photo` | `p_not_a_photo ≥ 0.8` | **off** (`DROP_NOT_PHOTO=False`) | Turn on only if precision ≥ 0.95 on the validation sample |

Asymmetric costs: a false `angler_style` just oversamples an underwater photo
(mild). A false `not_a_photo` throws away a good photo (worse, and the
species are already data-poor). That's why one threshold is tuned for
recall and the other for precision.

## Validation before trusting it on ~17k images

The notebook writes `out/domain_sample.csv`: **600 images = 300 uniformly
random + 300 stratified across `p_angler` deciles** (30 per decile), shuffled
together, with a `sampling` column. The random half gives unbiased
precision/recall estimates. The decile half ensures enough angler-style
positives (they may be only ~10–20% of iNat) to draw a usable PR curve.

**Labelling:** open `tools/label_domains.html` in any browser (phone works),
load `domain_sample.csv`, press 1–7 per image (0 = skip / unsure / several
fish). It's about 20–30 minutes for 600. Progress is kept in the browser.
Export `domain_labels.csv` and commit it as
`data/domain_labels_<name>.csv`.

**Agreement check:** Stig and Pal both label the same first 100 images.
Cohen's κ on the binary angler-style / not decision should be ≥ 0.8. If it
isn't, the category definitions above are ambiguous: fix the wording and
relabel, before blaming CLIP.

**Metrics** (paste into a notebook cell):

```python
import pandas as pd, numpy as np
from sklearn.metrics import precision_recall_curve, cohen_kappa_score
from fishrid.domain_prompts import ANGLER_STYLE
tags = pd.read_csv("out/domain_tags.csv", dtype={"photo_id": str})
lab  = pd.read_csv("data/domain_labels_stig.csv", dtype=str)
samp = pd.read_csv("out/domain_sample.csv", dtype={"photo_id": str})
d = lab[lab.domain != "skip"].merge(tags, on="photo_id").merge(
        samp[["photo_id", "sampling"]], on="photo_id")
d["y"] = d.domain.isin(ANGLER_STYLE)

rnd = d[d.sampling == "random"]                     # unbiased estimates
for t in (0.3, 0.4, 0.5, 0.6, 0.7):
    pred = rnd.p_angler >= t
    tp = (pred & rnd.y).sum()
    print(f"tau={t}: precision={tp/max(pred.sum(),1):.2f} "
          f"recall={tp/max(rnd.y.sum(),1):.2f}  (n_pos={rnd.y.sum()})")

p, r, th = precision_recall_curve(d.y, d.p_angler)  # shape from all 600
ok = p[:-1] >= 0.90
print("chosen tau:", th[ok][np.argmax(r[:-1][ok])] if ok.any() else "none")
print("7-way confusion (random half):")
print(pd.crosstab(rnd.domain, rnd.p_top))
```

**Acceptance criteria** (on the random half):

- `angler_style`: **precision ≥ 0.90 and recall ≥ 0.80** at the chosen τ.
- `not_a_photo`: precision ≥ 0.95 at 0.8 before `DROP_NOT_PHOTO=True`.

**If zero-shot misses the bar**, fit the linear probe. It reuses the saved
embeddings, so no re-encoding is needed:

```
python scripts/clip_domain_tag.py --manifest out/manifest_dedup.csv \
    --images out/images --out out/domain_tags.csv \
    --labels data/domain_labels_stig.csv --probe
```

It prints 5-fold cross-validated per-class precision/recall, then tags
everything with the probe (`probe_*` columns), and `angler_style` switches
to the probe's `probe_angler`. A logistic probe on 600 labels typically
beats zero-shot on a narrow task like this, but treat that as a hypothesis:
the CV report is the evidence.

**Report on the model card:** the method (zero-shot or probe), τ,
precision/recall on the random half, and the per-class share of
angler-style training images. That share is useful in itself: it shows
which species the model has mostly seen underwater.

## Known failure modes to look for while labelling

- **Rock-pool and shallow-water shots** of live fish can look "on rocks".
  They're `underwater` (live, in water).
- **Fish in a bucket or cooler**: label `on_surface` if outdoors at the
  spot, `market_kitchen` if indoors. Both are angler-style, so the
  distinction doesn't matter for the decision.
- **Spearfishing photos** (dead fish held underwater) are rare but
  confusing. Label `in_hand`, since that's what the user will photograph.
- **Screenshots of other apps or maps** sometimes appear as iNat photos →
  `not_a_photo`.
