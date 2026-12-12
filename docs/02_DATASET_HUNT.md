# 02 · Dataset hunt beyond iNaturalist and Commons

*Round 2, job 2. Written 12 Dec 2026.*

**Rule applied to every source:** the licence must come from the
*publisher's own page* (the repository record, the paper's data statement,
the museum's portal). A mirror's licence badge (Roboflow, GTS.ai, random
Kaggle re-uploads) doesn't count, because nobody can license images they
don't own. "Licence read" below means I read it on the publisher's page this
round. "Not verified" means I couldn't, and the source is on hold until
someone does.

## Verdicts

| Source | Species overlap with our list | Photo domain | Licence (where read) | Verdict |
|---|---|---|---|---|
| **OBSEA tagged images 2013–14** (PANGAEA, doi:10.1594/PANGAEA.946149) | High: *Diplodus vulgaris, sargus, cervinus, puntazzo*, *Oblada*, *Spondyliosoma*, *Dentex*, *Pagrus*, *Sarpa*, *Sparus*, *Seriola dumerili*, *Thalassoma*, *Epinephelus marginatus*, *Boops*, *Serranus cabrilla*, *Trachurus* sp. | Underwater, fixed time-lapse camera at 20 m, NW Med | **CC-BY-4.0, read on the PANGAEA record** | ✅ **Use, capped.** Best clean source for v1.1 *Seriola / Dentex / Spondyliosoma / Pagrus*. See notes. |
| **OBSEA YOLO training set** (Zenodo 14888440, 2025) | High: same as above plus *Mullus surmuletus*, *Muraena helena* | Underwater, same camera, bounding boxes | **CC BY 4.0, read on the Zenodo record** | ✅ **Use, capped.** Same caveats; likely overlaps the PANGAEA images, so dedupe across both. |
| **"A Large-Scale Fish Dataset"** (Ulucan et al. 2020, Kaggle `crowww/a-large-scale-fish-dataset`) | *Sparus aurata*, *Dicentrarchus labrax*, horse mackerel (*Trachurus*), striped red mullet (*M. surmuletus*), red mullet (*M. barbatus*) | **Dead fish from a supermarket in Izmir**: our out-of-water domain | **Not verified.** The Kaggle page didn't expose a licence to my fetch. A Roboflow copy says CC BY 4.0, but that's a mirror. | ⏸ **Hold.** Read the licence on the Kaggle page while signed in, or email the authors (Izmir University of Economics). Also read §Notes: most images are flipped/rotated augmentations. |
| **GBIF, non-iNat image publishers** | Unknown until queried | Mixed (citizen science, surveys, museums) | Per dataset *and* per image. GBIF itself warns occurrence images can be licensed more restrictively than the occurrence data. | 🔍 **Run one query** (below); judge each publisher separately. |
| **NHM London Data Portal**, specimen images | Some NE Atlantic species likely | Preserved museum specimens (faded, in jars or on trays) | **CC BY 4.0 for specimen images, read on the portal's citation page** | ❌ for training (wrong domain: preserved specimens lose colour). Possibly useful as `not_a_photo` negatives for the CLIP check. |
| **Smithsonian NMNH Fishes** | Low: collection strengths are Indo-Pacific and Caribbean shore fishes | Preserved specimens, radiographs | CC0 (Smithsonian Open Access) | ❌ Wrong domain and region. Clean licence, nothing useful for v1. |
| **Fish-Vista / FishAIR** (Imageomics) | Low (mostly N. American freshwater, museum) | Museum specimens | Per image, mostly **CC BY-NC** in the dataset's own CSV | ❌ (already excluded in round 1). |
| **Fish4Knowledge** | None (Taiwan reef, 23 species) | Low-res underwater video frames | Unclear | ❌ (already excluded in round 1). |
| **Fishnet Open Images** (The Nature Conservancy / Ai.Fish) | None: longline tuna, billfish, sharks, pelagic bycatch from Pacific vessels | Deck cameras on commercial boats | Not checked, since nothing overlaps | ❌ Irrelevant whatever the licence. |
| **AutoFish** (Aalborg University, WACV workshop 2025) | One: *Trachurus trachurus* (otherwise cod, haddock, whiting, hake from the North Sea) | Conveyor belt, controlled lighting | Not verified | ❌ for v1. One species, unusual domain. Revisit only if chicharro stays empty. |
| **OBIS / EMODnet Biology** | Occurrence records only | No image corpus | OBIS doesn't process multimedia extensions; only `associatedMedia` links per record | ❌ as an image source. ✅ as a **range check** ("is this species plausible in the Canaries?"), e.g. to sanity-check field-set labels or a future location prior. |
| **Roboflow Universe "fish" datasets** | Varies | Usually web-scraped Google/Instagram images | Labelled "CC BY 4.0" by anonymous uploaders, often with no description | 🚩 **Licence laundering: don't touch.** An uploader can't relicense photos they didn't take. |
| **Generic Kaggle/HF "fish species" image sets** | Varies | Often scraped from search engines | Uploader-declared | 🚩 Same rule: only if the publisher took the photos or the per-image licence is traceable. None found that passes. |
| **Flickr CC-BY (via API)** | Some | Mixed, including angler photos | Per photo, but uploads of other people's photos are common | ❌ Out of scope under our "no social-platform harvesting" rule, and the laundering risk is real. |
| **eLasmobranc dataset** (2026, Spanish Med sharks and rays) | Rays only (not in v1) | Mixed | Not checked | ⏳ Revisit if rays become a class. |

## Notes on the two usable ones

### OBSEA (PANGAEA + Zenodo), CC BY 4.0

- **What it is:** a fixed camera at the OBSEA observatory, 20 m deep off
  Vilanova i la Geltrú (Catalonia), photographing every 30 minutes.
  Thousands of frames with bounding boxes per fish.
- **Use:** crop each labelled bounding box (with a 15% margin) as one
  training image. Keep crops ≥ 96 px on the short side; smaller crops are
  too blurry to teach anything.
- **Caps:** ≤ 150 crops per class from OBSEA. The same camera, background and
  lighting repeat endlessly, so more crops add bias, not information.
  Choose crops spread across dates.
- **Grouping:** give *all* OBSEA crops `observer_id = "obsea"`, so they form
  one leakage group and land together in train (or force `split=train`, as
  for Commons). OBSEA images must never be in the iNat test set, or the
  model gets graded on its own camera.
- **Domain:** underwater, so it doesn't help the domain gap. Its value is
  **class coverage**: *Seriola dumerili*, *Dentex*, *Spondyliosoma* and
  *Pagrus* are below the v1 floor on iNat, and OBSEA has them.
- **Attribution:** one line per dataset in `ATTRIBUTION.csv` and the model
  card, using the citation exactly as given on the PANGAEA and Zenodo
  records (authors, year, title, DOI, CC BY 4.0).
- **Check before use:** that the images themselves are inside the licensed
  deposit, not linked from a different server under other terms. On Zenodo
  they're in the archive itself. For PANGAEA, check where the image URLs
  point.

### Ulucan et al. "Large-Scale Fish Dataset": promising, on hold

- **Why it matters:** it's the only candidate found with **dead fish out of
  water** for dorada, lubina, chicharro and salmonete.
- **Why it's on hold:** (1) no licence read from the publisher; (2) the
  dataset description says labels were augmented by flipping and rotating,
  and ~1,000 images per class come from far fewer real fish photographed on
  the same supermarket table. After pHash dedupe (≤ 6), expect a small
  fraction to survive. Count that before deciding.
- **If the licence turns out CC BY 4.0:** use deduped originals only, cap at
  ≤ 100 per class, `observer_id = "ulucan"`, train split only.

## The one GBIF query worth running

This lists every non-iNat publisher with licence-clean images of a species.
The species name comes first, and the `facet=datasetKey` output tells you
which datasets to look at:

```
https://api.gbif.org/v1/occurrence/search
  ?scientificName=Scomber%20colias
  &mediaType=StillImage
  &license=CC0_1_0&license=CC_BY_4_0
  &limit=0&facet=datasetKey&facetLimit=50
```

Subtract the iNat dataset key `50c9509d-22c7-4a22-a47d-8c48425ef4a7` from
the facet list. For each remaining dataset with ≥ 10 records: open its GBIF
page, read the image licence in the multimedia extension (not just the
dataset licence), and record a verdict row here. Run it for the 9 species
at or below the v1 floor first (v1.1 and the pelagics).

## Bottom line

No outside dataset closes the **domain** gap with a clean licence yet. The
only dead-fish candidate (Ulucan) is unverified and heavily augmented.
OBSEA closes part of the **class** gap for four v1.1 species. That leaves
the plan unchanged: our own catch photos (and Commons' "as food" categories)
are the realistic way to get angler-style training data, and the field set
remains the only honest measure of whether any of this works.
