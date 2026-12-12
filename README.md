# fishr-id

**An offline fish-identification model for Canary Islands shore fishing,
trained only on openly licensed photos.**

fishr-id is the identification engine for
[FISHR](https://github.com/stigg86/fishr), a catch-log app built for shore
anglers in Tenerife. You photograph your catch; the model suggests the
species — top 3 guesses with confidence, you tap the right one. It runs
entirely on the phone: no API key, no account, no photo leaving the device,
and it works on the rocks where there's no signal.

## Why build our own model?

FISHR currently identifies fish through a cloud vision API with a
user-supplied key. That works, but it needs internet, needs a key, sends your
photo to a third party, and could break or start charging at any time. A
small model of our own fixes all four:

- **Offline** — identification where you actually fish, not where there's wifi.
- **Free forever** — no per-call cost, no key for users to paste in.
- **Private** — catch photos (and the spots in them) never leave the phone.
- **Ours** — trained on a documented, licence-clean dataset, with honest
  accuracy numbers measured on real catch photos, not marketing claims.

## Status

Planning and dataset stage. No model has been trained yet, and no accuracy
figures exist — when they do, they'll be measured on a held-out set of real
catch photographs and published in [MODEL_CARD.md](MODEL_CARD.md) with sample
sizes. The full planning research is in
[docs/RESEARCH_NOTE.md](docs/RESEARCH_NOTE.md).

## v1 species

Version 1 covers **16 species + an "other fish" class** (so an unknown catch
gets "not sure" instead of a confident wrong answer). Species were chosen by
how much licence-clean training data exists — counts are research-grade
iNaturalist observations with photos under CC0/CC-BY licences, via GBIF,
12 Dec 2026 (see [data/coverage_counts.csv](data/coverage_counts.csv)):

| Species | English | Canarian | CC0+CC-BY obs |
|---|---|---|---:|
| *Thalassoma pavo* | Ornate wrasse | pejeverde | 1,369 |
| *Sarpa salpa* | Salema | salema | 1,215 |
| *Diplodus vulgaris* | Two-banded sea bream | seifía | 1,163 |
| *Diplodus sargus* | White sea bream | sargo | 1,016 |
| *Sparisoma cretense* | Parrotfish | vieja | 960 |
| *Oblada melanura* | Saddled bream | galana | 792 |
| *Mullus surmuletus* | Striped red mullet | salmonete | 551 |
| *Epinephelus marginatus* | Dusky grouper | mero | 448 |
| *Dicentrarchus labrax* | European sea bass | lubina | 412 |
| *Sparus aurata* | Gilt-head bream | dorada | 303 |
| *Diplodus puntazzo* | Sharpsnout bream | sargo picudo | 298 |
| *Mycteroperca fusca* | Island (Canary) grouper | abade | 296 |
| *Muraena helena* | Mediterranean moray | morena | 290 |
| *Boops boops* | Bogue | boga | 233 |
| *Diplodus cervinus* | Zebra sea bream | sargo breado | 227 |
| *Balistes capriscus* | Grey triggerfish | gallo cochino | 207 |

Full list including v1.1 candidates and excluded species:
[data/species_v1.csv](data/species_v1.csv).

### Honest coverage caveat

The fish shore anglers catch most — Atlantic chub mackerel (*caballa*),
horse mackerel (*chicharro*), bonito, amberjack (*medregal*) — are **not in
v1**. iNaturalist photos come mostly from divers, and pelagic fish have
almost no licence-clean photos (caballa: 24 usable observations). v1 is a
reef-and-rock fish model. The pelagics are the first target for our own
photo collection (see "Contribute catch photos" below), and FISHR will say
plainly which species v1 covers rather than guessing.

## Licensing approach

Training data is restricted to **CC0 and CC-BY** photographs from the
[iNaturalist Open Data](https://github.com/inaturalist/inaturalist-open-data)
bucket on AWS. About 85% of iNaturalist fish photos are CC-BY-NC; excluding
them costs roughly 7× the data, but it keeps the model clean if FISHR ever
charges money, and every photographer is credited in a generated
`ATTRIBUTION.csv`. NC, ND and SA photos are excluded from v1. We do not
scrape the iNaturalist API or website.

- Code in this repo: **MIT** (see [LICENSE](LICENSE))
- Trained model weights: **CC-BY 4.0**
- Training photos: remain under their original CC0/CC-BY licences, credited
  per-photo in `ATTRIBUTION.csv`

## Roadmap

1. **Dataset** — `scripts/build_manifest.py` streams the iNaturalist open
   metadata, filters to research-grade CC0/CC-BY photos of the v1 species,
   and writes the training manifest + attribution file. *(In progress)*
2. **Field test set** — 300–500 real catch photos from Tenerife shore
   fishing, labelled and frozen *before* training. This is the exam the
   model has to pass; it's never trained on. The biggest known risk is the
   gap between underwater training photos and dead fish on rocks, and only
   this set measures it.
3. **Training** — fine-tune MobileNetV3-Large (224px) on free Kaggle GPUs,
   EfficientNet-B0 as a comparison run. Split by photographer to avoid
   leakage, dedupe near-identical images, calibrate confidence, add an
   abstain rule for low-confidence guesses.
4. **TF.js integration** — export as a TensorFlow.js graph model, quantised
   to float16 (~6–8 MB), cached by FISHR's service worker for offline use.
   Top-3 predictions with confidence in the app; nothing auto-saves without
   the angler tapping.

## Contribute catch photos

Real catch photos are the most valuable data this project can get — they're
exactly what the model will see in use, and they're what the pelagic species
are missing. If you fish the Canaries and have photos of identified catches
(especially caballa, chicharro, bonito and medregal), they'd help twice
over: some for training, some for the field test set.

Contribution needs to come with a clear licence grant (CC0 or CC-BY) so the
model stays clean — an in-app opt-in in FISHR is planned. Until that exists,
open an issue on this repo and we'll sort it out properly rather than
scraping anything.

## Repository layout

```
data/species_v1.csv        v1 / v1.1 / excluded species with coverage counts
data/coverage_counts.csv   GBIF coverage counts, 12 Dec 2026
scripts/build_manifest.py  metadata -> training manifest + attribution
scripts/clip_domain_tag.py CLIP domain tags (underwater / in hand / ...)
fishrid/                   pipeline package: metadata, images, splits,
                           calibration, metrics, TF model/export
notebooks/train_kaggle.*   end-to-end Kaggle training notebook (.py is the
                           source; .ipynb is generated by tools/py2ipynb.py)
parity/                    Python-vs-TF.js parity test + reference browser
                           preprocessing (preprocess.js)
tools/label_domains.html   browser tool for hand-labelling photo domains
tests/                     unit tests (python -m pytest tests/)
docs/RESEARCH_NOTE.md      planning research: datasets, licences, risks
docs/01_COMMONS_MINING.md  Wikimedia Commons harvest + label verification
docs/02_DATASET_HUNT.md    other datasets, licence verdicts
docs/03_CLIP_DOMAIN_FILTER.md  domain tagger design + validation
docs/04_TRAINING_NOTEBOOK.md   how to run the notebook, gotchas, parity
docs/05_UK_SPECIES_PACK.md     UK species counts, v1 set, minimum-size sources
docs/06_ID_GAME_DESIGN.md      ID game: consensus, gold, anti-gaming, active learning
MODEL_CARD.md              model details and honest metrics (after training)
eval/field_set/            field test set labels (photos stay out of git
                           unless they're ours to publish)
```

Training images and downloaded metadata are never committed to git — the
repo holds the scripts that fetch them, the manifests, and the results.

## Roadmap idea: ID game + regional expansion (Stig, 12 Dec 2026)

Turn label collection into a game: daily 10 fish photos, guess the species,
compare scores on WhatsApp (same format as the Spanish Daily Challenge).
Player guesses become training labels; consensus = trusted label, disagreement
flags hard cases. Gold-standard photos (known species) measure player accuracy
and weight votes. Model guess revealed after player's — photos where humans
beat the model go into the next training round (active learning).

Regional expansion: Canary species v1 (current), UK species next (Stig's
easiest audience to reach), worldwide as the long-term goal. Each region is a
species list + dataset + field set; the pipeline and game are region-agnostic.

Game design note (Stig): mix species worldwide in the game, not just local —
players learn about new fish. Difficulty tiers (local/common vs exotic),
discovery card after each guess (name, where it lives, one fact). Region packs
still structure the model/dataset; the game draws across all of them.
