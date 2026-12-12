# 05 · UK species pack (research for the second region)

*Round 3, job 1. Written 12 Dec 2026. Data: `data/uk_species_candidates.csv`
(42 species). Same method as `docs/RESEARCH_NOTE.md` §2.*

> **TL;DR**
> - **UK v1 = 13 classes + "other fish"**: 10 species that clear the
>   ~150-image floor (or sit just under it with a very distinctive shape),
>   two **genus-level groups** (grey mullets, mackerel), and two classes
>   shared with the Canary model (gilthead, triggerfish). Red mullet is an
>   optional third.
> - **Same story as the Canaries: the most-caught fish is the data-poor
>   one.** Atlantic mackerel has 118 usable observations, flounder 123,
>   coalfish 72, whiting 37. iNaturalist is diver- and rock-pooler-heavy, so
>   dogfish, thornback, wrasse and mullet are rich, while the beach and boat
>   catches (gadoids, flatfish) are thin. FISHR's "Contribute catch photos"
>   is again the fix, aimed at UK anglers.
> - **Minimum sizes are not one national table for anglers.** The gov.uk
>   MCRS table is the commercial baseline. Recreational sizes come from
>   **IFCA byelaws by district** (England), the Welsh Government, the
>   Scottish Marine Directorate, DAERA (NI) and the Channel Islands' own
>   rules. Bass is the one UK-wide recreational rule. The app needs a
>   per-region rules file with source and "last checked" date, never one
>   hard-coded list.

## 1. Counts

Research-grade iNaturalist observations with images, worldwide, via GBIF
(dataset `50c9509d-22c7-4a22-a47d-8c48425ef4a7`), pulled 12 Dec 2026, the
same query as round 1. **Usable** = CC0 + CC-BY *observation* licence
(photo licence is re-checked by the pipeline). Commons usable = Pal's
round-2 harvest counts where the species was in it; **TBD** for new UK
species. Run the harvester's `--count-only` on this list next.

### Proposed UK v1 (13 classes + other fish)

| Species | English | Total obs | **Usable** | Commons | Notes |
|---|---|---:|---:|---:|---|
| *Scyliorhinus canicula* | Lesser spotted dogfish | 3,576 | **791** | TBD | vs bull huss |
| *Raja clavata* | Thornback ray | 1,646 | **500** | TBD | other rays stay "other fish" |
| *Dicentrarchus labrax* | Bass | 2,286 | **412** | 92 | **shared with Canary v1** |
| *Chelon* spp. (*labrosus* 280 + *ramada* 31) | Grey mullets | 1,691 | **311** | TBD | **genus label**: see §3 |
| *Symphodus melops* | Corkwing wrasse | 1,154 | **263** | TBD | sexes look different |
| *Labrus bergylta* | Ballan wrasse | 1,071 | **235** | TBD | very variable colour |
| *Scyliorhinus stellaris* | Bull huss | 771 | **232** | TBD | vs LSD |
| *Pollachius pollachius* | Pollack | 629 | **168** | TBD | vs coalfish |
| *Gadus morhua* | Cod | 949 | **149** | TBD | borderline; food fish, Commons should add |
| *Taurulus bubalis* | Long-spined sea scorpion | 839 | **148** | TBD | borderline; LRF/rock-pool staple |
| *Conger conger* | Conger | 1,481 | **135** | TBD | borderline, but nothing else looks like it |
| *Scomber* spp. (*scombrus* 118 + *colias* 24) | Mackerel | 1,209 | **142** | 21 (colias) | **genus label**; top priority for own photos |
| *Sparus aurata* | Gilthead bream | 2,443 | **303** | 75 | **shared Canary class**; SW summer visitor |
| *Balistes capriscus* | Grey triggerfish | 1,554 | **207** | 16 | **shared Canary class**; SW summer visitor |
| *(optional)* *Mullus surmuletus* | Red mullet | 4,273 | 551 | 108 | shared; rarely angler-caught in UK |

### UK v1.1: needs own photos or Commons to clear the floor

| Species | English | Total | Usable | Why it matters |
|---|---|---:|---:|---|
| *Platichthys flesus* | Flounder | 547 | 123 | Commonest estuary/beach flatfish |
| *Ctenolabrus rupestris* | Goldsinny wrasse | 583 | 100 | LRF catch |
| *Spondyliosoma cantharus* | Black bream | 964 | 91 | Big UK boat species; Commons only 8 |
| *Squalus acanthias* | Spurdog | 539 | 79 | |
| *Belone belone* | Garfish | 469 | 76 | Distinctive; may work below the floor |
| *Pollachius virens* | Coalfish | 684 | 72 | Pollack lookalike |
| *Trisopterus luscus* | Pouting | 399 | 68 | Commonest small gadoid |
| *Pleuronectes platessa* | Plaice | 312 | 64 | |
| *Galeorhinus galeus* | Tope | 467 | 59 | Rules matter (§5) |
| *Mustelus* spp. (*mustelus* 42 + *asterias* 16) | Smoothhounds | 302 | 58 | Genus label, as anglers use it |
| *Chelidonichthys lucerna* | Tub gurnard | 445 | 57 | |
| *Zeus faber* | John Dory | 395 | 56 | Distinctive |
| *Merlangius merlangus* | Whiting | 236 | 37 | Winter beach staple |
| *Trachurus* spp. | Scad / horse mackerel | 135 | 20 | Commons 26; genus label |

### Data-poor → "other fish" for now

Undulate ray 51, cuckoo wrasse 46, blonde ray 41, dab 34, poor cod 21,
hake 19, small-eyed ray 18, sole 14, haddock 11, ling 9. Hake, haddock and
ling are offshore and wreck boat fish, so they're unlikely to be FISHR shore
catches anyway.

**Safety exception: lesser weever** (*Echiichthys vipera*, 24 usable). It's
too thin for a class, but it's the one UK shore fish where a wrong ID can
hurt someone (venomous spines). Give it a **discovery card and a
"handle with care" note in the app now**, and make it a class as soon as
data allows. The model shouldn't be the thing telling a beginner whether a
fish is safe to handle.

## 2. Overlap with the Canary list

| Shared species | Canary status | UK status | Note |
|---|---|---|---|
| Bass | v1 | v1 | Same class; UK photos will mostly be angler-style, which helps the Canary model too |
| Gilthead bream | v1 | v1 (shared) | |
| Grey triggerfish | v1 | v1 (shared) | |
| Red mullet | v1 | optional | |
| Black bream | v1.1 | v1.1 | Both regions want it; one data push serves both |
| Horse mackerel / scad | excluded | v1.1 (genus) | Merge *T. trachurus* + *T. picturatus* as *Trachurus* spp. everywhere |
| Mackerel | excluded (*S. colias*) | v1 (genus) | *Scomber* spp. label serves both regions |

**Recommendation:** one model per region (per the README), but **one shared
label space**: the same class name, same genus merges and same "other fish"
definition in both. A bass photo from Cornwall can then train both models,
and the game can mix regions without translating labels.

## 3. Confusion groups (what the game and the model card should watch)

| Group | Members | What separates them | Plan |
|---|---|---|---|
| **Catsharks** | lesser spotted dogfish vs bull huss | Spot size; nasal flaps (joined to mouth in LSD) | Both classes; show nostril close-ups in discovery cards |
| **Pollack vs coalfish** | *P. pollachius* vs *P. virens* | Lateral line curves over pectoral (pollack) vs straight; jaw | Pollack v1, coalfish v1.1; this pair needs expert votes in the game |
| **Small gadoids** | pouting, poor cod, whiting | Barbel, dark pectoral-base spot, body depth | v1.1 as a group effort; consider a "small gadoid" genus-level fallback |
| **Flatfish** | flounder, plaice, dab, sole | Orange spots (plaice), rough lateral line (dab), tubercles (flounder) | v1.1. Dead-on-beach photos are the norm, so the domain gap is smaller here |
| **Grey mullets** | thick-lipped, thin-lipped, golden grey | Lip thickness and papillae, pectoral-fin detail | **Genus label in v1.** Even good anglers argue over these from photos |
| **Smoothhound vs tope** | *Mustelus* spp. vs *Galeorhinus* | Tail shape, teeth, second dorsal size | Smoothhound genus label; tope separate (rules differ) |
| **Rays** | thornback, blonde, undulate, small-eyed, spotted | Thorns, spot pattern, undulating lines | Thornback v1; others stay "other fish" until data |
| **Wrasse** | ballan, corkwing, goldsinny, cuckoo | Colour phases, dark spot on tail stalk (corkwing/goldsinny) | Ballan + corkwing v1; cuckoo males and females look like different fish |
| **Mackerels** | *S. scombrus* vs *S. colias* | Belly spots (colias), dorsal fin spacing | Genus label |

## 4. Recommended UK v1 set and what Stig needs to decide

- **Classes (13):** lesser spotted dogfish, bull huss, thornback ray, bass,
  grey mullets (genus), corkwing wrasse, ballan wrasse, pollack, cod,
  sea scorpion, conger, mackerel (genus), gilthead bream, triggerfish.
  Plus "other fish". (Gilthead and triggerfish are shared, so they count
  but cost nothing.)
- **Decision 1:** cod, sea scorpion and conger are 135–149, just under the
  150 floor. Keep them? I'd say yes: conger is unmistakable, and cod is a
  food fish, so Commons will likely push it over.
- **Decision 2:** mackerel at 142 (genus) is borderline *and* the most
  important UK species for FISHR users. Ship it in v1 with a clear "learning"
  badge, or hold it for own photos? I'd ship and say so on the model card.
- **Decision 3:** whether to include red mullet (free, but rarely caught by
  UK anglers, so it may add confusion more than value).

**Pipeline changes (small):** the training notebook is already region-
agnostic. It needs `data/species_uk.csv` (same columns as
`species_v1.csv`) and **genus-label support** in `fishrid.metadata` (map all
descendants of *Chelon* / *Scomber* / *Trachurus* / *Mustelus* to one
label). A UK geographic box for "other fish" (roughly lat 48–61, lon −11–3)
and a UK field set (photos from UK anglers, frozen before training) complete
it.

## 5. UK rules: minimum sizes, bag limits, protected species

**How it actually works (important for the app):**

- The **gov.uk MCRS table** (Minimum Conservation Reference Sizes in UK
  waters, updated 3 Feb 2026) is the national commercial baseline. Fish
  rows include bass 42 cm, cod 35, haddock 30, hake 27, horse mackerel 15,
  ling 63, mackerel 20 (30 in the North Sea), plaice 27, pollack 30, saithe
  35, sole 24, whiting 27. It also points inshore fishers to the IFCAs,
  DAERA, Marine Scotland and the Welsh Government for additional sizes.
- **For anglers**, Cornwall IFCA explains that EU minimum sizes stopped
  applying to the recreational sector in August 2019, so recreational sizes
  come from **local IFCA byelaws or UK Statutory Instruments**. Bass's 42 cm
  was re-applied to anglers in January 2020. In practice, a recreational
  angler's legal minimum depends on *which IFCA district they're in* (and
  some inherited byelaws don't cover the whole district).
- **Bass (UK-wide, 2026):** 42 cm minimum. From the 2026 regulations:
  **3 bass per angler per day** in January and April–December, and
  **catch-and-release only 1 Feb – 31 Mar**. Shore and boat alike. The
  bag limit rose from 2 to 3 through the Sea Fisheries (Amendment)
  Regulations 2026.
- **Tope (England and Wales):** fishing other than by rod and line is
  prohibited, and **tope caught by rod and line may not be landed**
  (catch-and-release). The gov.uk protected-species page describes it as
  preventing anglers from landing tope caught from a boat.
- **Wrasse (Devon & Severn IFCA):** permit byelaws set slot sizes for
  ballan, corkwing, cuckoo and goldsinny wrasse, and rock cook can't be
  removed. These apply to the permitted fishery; check whether they bind
  anglers before the app says so.
- **Channel Islands** have their own tables (e.g. Jersey's: bass 42, black
  bream 23, cod 35, conger 58, dab 15, flounder 25, mackerel 20, mullet 20,
  among others), so treat each island as its own region in the rules file.
- **Angling Trust** keeps a UK-wide MCRS page, including sizes at sexual
  maturity (useful as *voluntary* "let it grow" sizes, clearly labelled as
  voluntary).

**Sources to wire into the app's rules file** (per region: values, source
URL, last-checked date, "voluntary" flag):

| Region | Source |
|---|---|
| UK national (commercial baseline) | gov.uk "Minimum Conservation Reference Sizes (MCRS) in UK waters" |
| Bass (all UK) | MMO "Bass fishing guidance 2026" (gov.uk); Welsh Government bass guidance 2026 |
| England inshore (×10 districts) | Each IFCA's byelaws/minimum-size page (e.g. NW IFCA, Kent & Essex, Cornwall, Devon & Severn, Eastern, North Eastern) |
| Wales | Welsh Government sea fisheries pages |
| Scotland | Marine Directorate (Scottish Government) |
| Northern Ireland | DAERA |
| Jersey / Guernsey | gov.je / gov.gg minimum size tables |
| Voluntary sizes | Angling Trust MCRS page |

**App rules for rules:** show the size with its region, source and
"last checked" date. Say "check local byelaws" when the user's location is
ambiguous. **Never let a model ID alone decide "keep it"**: if the species
is in a lookalike group with different rules (smoothhound vs tope, bass vs
mullet for juveniles), say so. A yearly review is the minimum. Bass rules
changed mid-2026, so subscribe to the MMO and IFCA news pages.

**Licences for regulation content:** gov.uk content is under the Open
Government Licence v3.0 (reuse with attribution). Sizes and dates are facts,
not creative content, but store the source and link rather than copying
page text. I'm not a lawyer; the point is attribution and accuracy, not
legal risk.

## 6. UK-specific data issues

- **NBN Atlas** (the UK biodiversity data hub) labels every record and image
  CC0, CC-BY, OGL or CC-BY-NC. The first three are open for any purpose; NC
  isn't. **Take its breach policy seriously:** NBN can levy a **fixed charge
  of £500 per data partner** for licence breaches, and *viewing* NC data
  for commercial purposes already counts. Use NBN only with its licence
  filter set to exclude NC. It's most useful for range checks (is this
  species plausible at this UK spot?); for images, check whether any
  CC0/CC-BY/OGL marine image sets exist before planning on it. OGL is
  compatible with our rule (attribution required).
- **UK GDPR for contributed photos:** catch photos often show faces,
  children, car plates and exact marks. Strip EXIF GPS on upload, store
  location coarsened (e.g. 1 km) unless the user opts in, and keep the CC-BY
  consent record with the photo. If the game or app is likely to be used by
  under-18s in the UK, the ICO's Children's Code applies. Check that before
  launch.
- **Anglers guard their marks.** Beyond the law, publishing exact locations
  of good catches will put people off contributing. Coarse location by
  default.

## 7. Next steps

1. Pal: Commons `--count-only` on the 42 UK species → fill the `commons_usable`
   column.
2. Stig: the three decisions in §4, and a review of the v1/v1.1 split (you
   know which of these UK anglers actually catch).
3. Pal: genus-label support + `species_uk.csv`; regions rules-file schema.
4. FISHR: a UK "Contribute catch photos" push aimed at mackerel, flatfish,
   gadoids and black bream, the classes where own photos are the only fix.
