# 01 · Wikimedia Commons mining plan

*Round 2, job 1. Written 12 Dec 2026. Audience: Pal (harvester author) and
Stig (label reviewer).*

> **Status of the counts:** I couldn't get per-species Commons counts this
> round. Both my web-fetch tool and my sandbox were blocked from
> `commons.wikimedia.org`, so **the harvester's first run is the count**.
> It's a cheap `--count-only` pass that writes `data/commons_coverage.csv`
> (per species: files total, by licence bucket, by domain), and the
> "should we bother" call gets made from that table. What I *could* check
> through search results is listed in §1. It's enough to say Commons is
> worth one harvest, not enough to promise numbers.

## 1. What we know about Commons fish photos

- **There are "as food" subcategories, which are exactly our domain.**
  `Category:Sparus aurata` has subcategories including *Sparus aurata as
  food* (62 files) and *Sparus aurata illustrations* (14 files). Food,
  market and catch photos are dead fish out of water, the domain iNat
  lacks. Illustrations must be excluded.
- **Commons already contains iNaturalist imports.** Filenames like
  `Scomber scombrus 536151139.jpg` (trailing iNat photo ID) show up in
  `Category:Scombridae`. Those are duplicates of iNat photos, and some may
  already be in our iNat manifest. They must be detected and deduplicated
  (§5), or they'd leak between Commons-train and iNat-test.
- **CC BY-SA is common on Commons** (for example, Luis Miguel Bugallo
  Sánchez's widely used dorada photo is CC BY-SA 2.5 ES). It's excluded
  under our rule, so expect the licence gate to cut Commons yield
  noticeably.
- **There are Canary-relevant files**, e.g. *Fishes - Port of Playa Blanca
  - Lanzarote* (CC BY 3.0, *Sparus aurata* with *Plectorhinchus
  mediterraneus*). That one has **two species in one image**, so it's
  dropped (or cropped by hand) under §6.
- **Old public-domain plates** (FMIB, BHL engravings) are filed alongside
  photos. They're legally fine but the wrong domain, so drop them as
  `not_a_photo`.

**Expectation, not a measurement:** tens to low hundreds of files per v1
species before the licence gate, and tens after licence, dedupe and review.
The pelagics (caballa, chicharro, bonito, medregal) may do *relatively*
better than reef fish, because they're food fish with market and kitchen
photos. Even 30–60 clean catch-style images per pelagic would be the
difference between no class and a small v1.1 class (with the field set
telling us whether it works).

## 2. Species → Commons category

Commons species categories are named by scientific name
(`Category:Scomber colias`), but synonyms and redirects exist. Resolve via
Wikidata rather than guessing:

```sparql
# https://query.wikidata.org/sparql  (one query for the whole list)
SELECT ?name ?item ?commonscat WHERE {
  VALUES ?name { "Sparus aurata" "Scomber colias" "Trachurus trachurus"
                 "Trachurus picturatus" "Sarda sarda" "Seriola dumerili"
                 "Mycteroperca fusca" "Diplodus sargus" ... }
  ?item wdt:P225 ?name .                  # taxon name
  OPTIONAL { ?item wdt:P373 ?commonscat } # Commons category
}
```

Keep the Wikidata QID too. It's used for the `depicts` search in §3.3.

Harvest list: the 16 v1 species, the 5 v1.1 species, plus *Scomber
colias*, *Trachurus trachurus*, *T. picturatus* and *Sarda sarda*. For
*Trachurus* and *Scomber*, harvest every species in the genus but label at
**genus level** ("Trachurus sp.", "Scomber sp."), as the research note
recommends.

## 3. API queries (MediaWiki Action API, `https://commons.wikimedia.org/w/api.php`)

### 3.1 Walk subcategories (depth ≤ 3)

```
action=query&list=categorymembers&cmtitle=Category:Sparus_aurata
&cmtype=subcat&cmlimit=500&format=json&formatversion=2&maxlag=5
```

Recurse breadth-first with a visited set (category loops exist), max depth 3.

- **Allow** (descend): names containing `as food`, `in markets`, `fishing`,
  `caught`, `in aquaria` (tag only), `underwater`, `by country`/place names,
  `juveniles`.
- **Deny** (don't descend): `illustrations`, `drawings`, `in art`, `on
  stamps`, `stamps`, `coins`, `heraldry`, `maps`, `fossils`, `skeletons`,
  `otoliths`, `scales`, `eggs`, `larvae`, `dishes` (cooked, unrecognisable),
  `sushi`, `canned`, `logos`.
- Log every category visited and its decision to
  `data/commons_categories.csv` so Stig can overrule the pattern list.

### 3.2 Files + licence metadata in one call (generator)

```
action=query&generator=categorymembers&gcmtitle=Category:Sparus_aurata
&gcmtype=file&gcmlimit=50
&prop=imageinfo&iiprop=url|size|mime|sha1|extmetadata&iiurlwidth=800
&iiextmetadatafilter=LicenseShortName|LicenseUrl|Artist|Credit|
 ImageDescription|Copyrighted|AttributionRequired|UsageTerms|Categories|
 DateTimeOriginal
&format=json&formatversion=2&maxlag=5
```

Follow `continue` until exhausted. `iiurlwidth=800` returns a thumbnail URL
(`thumburl`). **Download thumbnails, never originals**: it's faster, kinder
to Commons, and 800 px is plenty for a 224 px model.

### 3.3 Files tagged by structured data (`depicts`)

```
action=query&list=search&srnamespace=6&srlimit=500
&srsearch=haswbstatement:P180=Q<species QID>&format=json&formatversion=2
```

Union these with the category files. Some well-tagged photos aren't in the
species category. Then fetch `imageinfo` for the new titles with
`prop=imageinfo&titles=File:A|File:B|...` (≤50 titles per call).

### 3.4 Etiquette (required, not optional)

- `User-Agent: fishr-id-commons-harvester/0.1
  (https://github.com/stigg86/fishr-id; <contact email>)`. Wikimedia
  requires a UA with contact details and blocks or rate-limits generic
  ones. Identified traffic gets higher limits under the 2026 global API
  limits.
- `maxlag=5` on every request. Requests strictly sequential. Exponential
  backoff on HTTP 429, `ratelimited` or `maxlag` errors.
- Cache every API response on disk (keyed by URL), so re-runs and
  `--count-only` → full harvest cost nothing extra.

## 4. Licence gate (from `extmetadata`)

Normalise `LicenseShortName` (lowercase, strip versions and ports), then:

| Bucket | Matches | Decision |
|---|---|---|
| `cc0` | `cc0`, `cc-zero` | ✅ keep |
| `pd-self` | `public domain` **and** `Copyrighted=False` **and** the author is the uploader ("own work") | ✅ keep (treated like CC0) |
| `cc-by` | `cc by 1.0/2.0/2.5/3.0/4.0`, incl. ported (`cc by 3.0 es`) | ✅ keep, attribution required |
| `cc-by-sa` | any `cc by-sa` | ❌ excluded (ShareAlike), counted for the record |
| `pd-old` | `pd-old`, `pd-us`, `pd-art`, expired-copyright plates | ❌ drop (wrong domain: drawings and plates) |
| `gfdl`, `fal`, `nc`, `nd`, `copyrighted free use`, `attribution` (custom), unknown | — | ❌ drop, counted |

Write the bucket to the manifest. **The coverage table counts every bucket**
so we can see what the SA/GFDL exclusion costs per species.

**Attribution row** per kept file: `file_title`, `file_page_url`, `artist`
(strip HTML from `Artist`), `credit`, `license_short_name`, `license_url`.
These go into `ATTRIBUTION.csv` with `source=commons`. CC BY 2.0/2.5/3.0
require attribution in the form the author requests, so keep `Credit` and
`UsageTerms` verbatim.

## 5. Dedupe (before any human looks at anything)

1. **Exact:** `sha1` from `imageinfo` within Commons.
2. **iNat imports:** a filename ending `\s(\d{6,})\.(jpe?g|png)$` or a
   `Credit`/description containing `inaturalist.org/photos/(\d+)` gives an
   iNat `photo_id`.
   - If that photo is already in our iNat manifest → drop the Commons copy.
   - If not (e.g. it was relicensed on Commons) → keep it only if the
     Commons licence passes §4, but mark `source=commons_inat_import` and
     give it the iNat observer as `observer_id`, so the splitter groups it
     with that photographer.
3. **Visual:** pHash (fishrid.images.phash) against the iNat manifest and
   within Commons. Drop at Hamming ≤ 6, and group (no drop) at ≤ 10.
4. **Field set:** pHash against the field set. Any match aborts the run. The
   training notebook does this for every source.

## 6. Label verification (Commons isn't vetted like iNat research grade)

Four gates, in order. An image must pass all four to be trained on.

**A. Automatic structure checks** (harvester)
- The file sits in exactly **one** of our species categories (or its
  subcategories). Files in two species categories → `multi_species` → drop.
- Description or categories don't mention a second fish species, "catch",
  "market stall", "assorted", "mixed", "fish box" (pile photos) → else
  `needs_review`.
- Not tagged `not_a_photo` by CLIP (job 3) with p ≥ 0.8.

**B. Model disagreement check** (after the first iNat-only model exists)
- Run the v1 model on every Commons candidate. If the Commons label isn't
  in the model's top-3 **and** another class has p ≥ 0.7, flag
  `model_disagrees` and put it first in the review queue. This doesn't
  decide anything on its own: the model is weakest on exactly these photos.

**C. Human review by Stig (all kept files)**
- The harvester writes `review/commons_<species>.html`: a contact sheet with
  thumbnail, title, Commons link, licence, CLIP domain and model top-3, with
  keep / drop / relabel buttons that export `data/commons_review.csv`
  (`file_title, decision, new_label, reviewer, date`). Same pattern as
  `tools/label_domains.html`.
- Expect a few hundred images in total, roughly 30–60 minutes of review.
- **Higher bar for the confusion groups:** the *Diplodus* four, *Epinephelus
  marginatus* vs *Mycteroperca fusca*, and the small silver sparids. If
  Stig isn't sure, drop it. A missing image costs far less than a wrong
  label in these groups.

**D. Where Commons images may go**
- **Train split only.** Commons images never enter val or test. The test
  sets stay iNat research grade plus the field set, so reported accuracy is
  never measured against unvetted labels.
- Grouping: `observer_id = "commons:" + uploader` (or the iNat observer for
  imports), so one uploader's burst of photos stays together.
- The model card reports Commons image counts per class separately.

## 7. Harvester outputs (contract with the training notebook)

`data/commons_manifest.csv`, one row per kept image:

```
file_title, photo_id (= "c" + pageid), label, species, observer_id,
license_bucket, license_short_name, license_url, artist, credit,
file_page_url, thumb_url, sha1, inat_photo_id, domain_top, p_angler,
review_decision, source
```

The training notebook concatenates this onto the iNat manifest **after**
dedupe. It forces `split = train` for `source` starting with `commons`, and
gives them `ANGLER_WEIGHT` like iNat angler-style images. Images are
downloaded from `thumb_url` into the same `{photo_id}.jpg` image folder.

`data/commons_coverage.csv` (written by `--count-only` and by the full run):

```
species, files_found, cc0, pd_self, cc_by, cc_by_sa, other_excluded,
inat_imports, after_dedupe, angler_style, kept_after_review
```

## 8. Order of work

1. `--count-only` for all ~25 species: categories + imageinfo, no
   downloads. Share `commons_coverage.csv` with Stig. **Decision point:** if
   the pelagics have fewer than ~20 clean catch-style images each, Commons
   won't rescue them, and their v1.1 depends on our own photos.
2. Full harvest (thumbnails), dedupe, CLIP tags.
3. Stig reviews the contact sheets.
4. Merge into training from the next notebook run.
