# 06 · ID game: turning guesses into trustworthy labels

*Round 3, job 2. Written 12 Dec 2026. Audience: Pal (implementation) and
Stig (game feel). Builds on the README roadmap: daily 10, worldwide species
mix, difficulty tiers, discovery cards, model guess revealed after the
player's.*

> **The one design decision that makes everything else work: separate the
> shared daily challenge from the labelling.**
>
> - **The Daily 10** is the same for everyone (Wordle-style), shareable on
>   WhatsApp, and built **only from photos whose answer we already know**.
>   It's for fun, streaks and measuring skill. Copying a mate's answers
>   ruins their score, not our data.
> - **Labelling happens in individual rounds** ("Bonus catch", "Mystery
>   fish", "Help the model") that serve **different photos to different
>   players**. Only these votes become training labels, weighted by each
>   player's measured skill.
>
> With that split, the WhatsApp group can share all it likes. Copying can't
> corrupt labels because shared rounds never produce labels.

## 1. Ground rules (inherited from the project constraints)

1. **Game labels are training labels, never test labels.** Test sets stay
   iNat research grade plus the expert-labelled field set. Accuracy of the
   game labels themselves is measured by a separate expert audit (§8).
2. **Only CC0/CC-BY photos in the game**, each shown with its attribution
   line (photographer, licence) on the reveal screen. FISHR contributions
   come in with the CC-BY consent already given.
3. **Field-set photos never appear in the game.** They must stay unseen by
   everyone, the game included.
4. **The model's guess is shown only after the player answers**, and the
   model never votes strongly enough to decide a label on its own (§2.4).
   Otherwise the game just teaches people to copy the model and launders
   its mistakes into training data.

## 2. Consensus: how many votes before a label is accepted

### 2.1 What the evidence says

- Snapshot Serengeti aggregated ~27 volunteer classifications per image with
  a simple plurality vote. That consensus matched experts on 98% of images,
  but **rare species had higher false positive and false negative rates**.
  The median *individual* volunteer was 88.8% accurate, and accuracy rose
  with experience.
- The same method varies by project: Snapshot Serengeti 97.9%, AmazonCam
  Tambopata 93.5%, Wildwatch Kenya 83.4% against experts. So the photo
  conditions matter as much as the crowd.
- iNaturalist's own experiments put Research Grade (≥ 2 identifiers, > 2/3
  agreement) at 95% correct in the first experiment and 97% in the second,
  with Needs-ID at 79%. iNat says the high average reflects a dataset
  skewed towards common, easy species.
- Pl@ntNet weights each user by a trust score estimated recursively from
  correctly identified species, removes unreliable observations, and keeps
  those with a few trusted votes. Estimating skill **from the diversity of a
  user's expertise** improved labels over plain voting.

**Implications for fish:** we'll get far fewer votes per photo than
Serengeti's 27, and our hard cases are systematic lookalikes (pollack vs
coalfish, the *Diplodus* group), not random noise. So we need skill-weighted
votes, a per-group vote requirement, and an expert tie-break, not a fixed
"3 votes".

### 2.2 The rule

A photo's label is **accepted** when all of these hold:

1. **Posterior ≥ 0.97** for the leading species under the weighted model in
   §2.3. Lower it to 0.95 for "easy" groups once the audit (§8) shows they
   stay accurate.
2. **At least N_min independent votes** for the leading answer, with N_min by
   difficulty tier (below). "Independent" means from different players who
   aren't in the same collusion cluster (§4.3).
3. For **confusion-group species** (the lookalike tables in
   `docs/05` §3 and the Canary research note §6), **at least one vote from a
   player rated "trusted" for that group**, or Stig/an expert.
4. **No unresolved flag:** fewer than 2 "not a fish / several species /
   unidentifiable photo" flags.

| Difficulty tier | Examples | N_min | Max votes before expert queue |
|---|---|---:|---:|
| Easy (unmistakable shape) | conger, garfish, John Dory, triggerfish, thornback | 3 | 8 |
| Medium | bass, cod, ballan wrasse, mackerel, LSD | 4 | 12 |
| Hard (lookalike group) | pollack/coalfish, flatfish, small gadoids, *Diplodus*, mero/abade, mullets | 6 + trusted vote | 15 |

### 2.3 Why those numbers (the arithmetic Pal should keep in a test)

Bayes with independent voters of accuracy *p*. *n* = net agreeing votes
(votes for the leader minus votes against it):

| Player accuracy p | 4-option question, errors spread evenly: n for ≥ 0.95 / ≥ 0.99 | Lookalike pair, errors all go to the twin: n for ≥ 0.95 / ≥ 0.99 |
|---|---|---|
| 0.6 | 3 / 4 | **8 / 12** |
| 0.7 | 3 / 3 | 4 / 6 |
| 0.8 | 2 / 3 | 3 / 4 |
| 0.9 | 2 / 2 | 2 / 3 |

The right-hand column is why lookalikes need more votes and skilled
voters. When every mistake lands on the twin species, each vote carries much
less information. At typical casual accuracy (0.6–0.7 on a hard pair),
you'd need 6–12 net votes. That's slow, so the trusted-vote requirement and
the expert queue do the real work for those groups.

### 2.4 Aggregation model

Start simple and upgrade when there's data:

- **Phase 1 (launch):** weighted vote. Weight = log-odds of the player's
  estimated accuracy for that species group, from gold answers (§3),
  shrunk towards the population mean with a Beta(2, 2) prior so a player
  with 3 lucky golds isn't treated as an expert.
- **Phase 2 (≥ ~5k votes):** Dawid–Skene-style EM per **species group**,
  i.e. each player gets a small confusion matrix per group (wrasse, gadoids,
  flatfish...). Fit it on gold *and* accepted labels, Pl@ntNet-style. This
  captures "good at wrasse, hopeless at gadoids", which a single skill
  number can't.
- **The model as a voter:** one vote, weight capped at that of an average
  player, never counted towards N_min. Pl@ntNet reports AI votes help flag
  unreliable observations, and that's the use here: catching disagreements,
  not deciding.

## 3. Gold standards and player skill

**What counts as gold:** photos whose label is known independently of the
game. That means iNat research grade (95–97% correct per iNat's own
experiment, so "silver" really), photos expert-checked by Stig, and game
labels that an expert has since confirmed. Keep a `gold_level` column
(`expert`, `inat_rg`) and only use `expert` gold to *penalise* players.
`inat_rg` misses can be the photo's fault.

**Share of gold** (shown identically to non-gold, so it can't be spotted):

| Player state | Gold share in labelling rounds | Vote weight |
|---|---|---|
| New (< 15 gold answers) | 100% (their first rounds are all known-answer, which is the tutorial) | 0 |
| Calibrating (15–50 gold) | 40% | shrunk estimate |
| Established (> 50 gold) | 15–20% | per-group estimate |
| Drifting (gold accuracy dropped > 15 pts over last 30) | back to 40% | re-estimated |

The Daily 10 is 100% gold by construction, so every daily player is being
measured for free.

**Cold start without killing fun:** new players are *scored* normally
(points, streaks, discovery cards). Only their invisible label weight is
zero. Never tell players their votes "don't count yet". Do show progress
like "your IDs are now helping train the model" once their weight is
non-zero. That's a reward, not a gate.

**Gold pool hygiene:**
- Rotate it. A gold photo shown in a Daily 10 is *burned* for skill
  measurement after that day (answers will be on WhatsApp). Move it to a
  "seen" pool used only for the tutorial.
- Keep per-photo stats: if > 40% of skilled players "miss" an expert-gold
  photo, re-check the gold label. The photo may be ambiguous or mislabelled.

## 4. Anti-gaming (detection and mitigation that keeps it fun)

The core defence is structural: **label weight is earned on hidden gold**,
so anything that doesn't actually know fish (bots, random clickers,
copiers) ends up with near-zero weight. On top of that:

### 4.1 Random clickers and speed-runners
- **Randomise option order every time.** Detect position bias with a
  χ² test on chosen positions over the player's last 50 answers.
- **Time floor:** votes answered in < 1.2 s (tune on real data) still
  score for the player but **carry no label weight**. Speed bonuses only
  pay out on correct answers, and are capped, so racing doesn't pay.
- Gold accuracy near chance (≤ 1/options + 5 pts) over 30 answers →
  label weight 0, quietly. Points stay; nobody gets accused.

### 4.2 Bots
- Rate limits per account and device (a human can't answer 500 photos an
  hour), new-account cool-off before votes count, and the gold gate.
- Optional later: platform integrity checks (Play Integrity / App Attest)
  if there's ever a leaderboard prize worth botting.

### 4.3 Mates copying answers in the WhatsApp group
- **Daily 10 = gold only** (see top). Copying there only inflates your own
  score. The share card is an emoji grid with no species names, like Wordle.
- **Labelling rounds are personalised:** two players never get the same
  unlabelled photo within 48 h if they're linked (same invite link, same
  group code, same device/IP family, or the same "friends" list).
- **Collusion detection:** pairs of players with high agreement **on
  wrong answers** across gold (shared mistakes are the fingerprint). Treat
  a detected cluster as *one* voter: cap the cluster's combined weight at
  1 player's weight and count it once towards N_min.
- Group leaderboards for friends are fine and encouraged. They run on
  Daily-10 scores, which can't affect labels.

### 4.4 Herding
- Don't show the crowd's current answer before voting.
- Give the "helped label it" reward when a photo is **finally accepted**,
  for having voted with the accepted label (delayed, like a notification
  "your call on that pollack was confirmed by 5 others"). Don't reward
  agreeing with the running majority at vote time, which teaches people to
  guess what others guessed.

## 5. Difficulty tiers, the Daily 10, and discovery cards

### 5.1 Ratings
Give photos and players **Elo-style ratings** (a light version of item
response theory). A gold answer updates both; hard photos are ones strong
players miss. Tier = photo rating band. Distractors also set difficulty:

| Tier | Distractors (3 wrong options) |
|---|---|
| Beginner | Different families, different body shapes |
| Angler | Same family or habitat |
| Expert | The species' known lookalikes (from the confusion tables and the model's confusion matrix), juveniles, faded dead fish |

### 5.2 Picking the Daily 10 (same for everyone that day)

All gold. Region comes from the player's chosen "home waters", with a
worldwide default:

| Slots | Content |
|---|---|
| 4 | Home-region common species (the player's own catches) |
| 2 | Home-region less common species |
| 2 | **Worldwide discovery**: species from another region pack, Beginner/Angler tier |
| 1 | **Confusion duel**: one of a lookalike pair, Expert distractors |
| 1 | **Fish of the day**: a hand-picked photo, the one people talk about |

Order easy → hard with the duel at position 9. Never two of the same species.
Seasonal tweak: weight species in season (mackerel in summer, whiting in
winter for UK). Because everyone gets the same 10 per region, regional
groups compare fairly on WhatsApp.

### 5.3 Personal labelling rounds ("Mystery fish")
Offered after the Daily 10 ("Got 2 minutes? Help ID 5 fish nobody's named
yet"). They're optional, scored, and earn discovery cards. Composition per
round of 5: up to 3 unlabelled photos from the active-learning queue (§6),
the rest gold at the player's state-dependent share (§3). That way even
established players keep being measured.

### 5.4 Discovery cards: content and where it may legally come from

| Field | Source | Licence | Notes |
|---|---|---|---|
| Scientific + common names (many languages), family, IUCN status | **Wikidata** | CC0: all structured data in Wikidata's main, property and lexeme namespaces is under CC0 | Pull via SPARQL by taxon name (P225); cache with a "fetched" date |
| Photo | Our CC0/CC-BY images | as licensed | Attribution line on the card is mandatory |
| "Where it lives" map | GBIF occurrence density | per-record CC0/CC-BY/CC-BY-NC | Pre-render from CC0/CC-BY records only, or use a hand-drawn range sketch |
| One fact / ID tip | **Written by Stig/Pal**, checked against a cited source | ours (CC-BY) | Short, angler-voiced, with a source link |
| Local rules (size, bag, release-only) | Regional rules file (`docs/05` §5) | OGL / facts | Region + "last checked" date |
| Safety (weever spines, conger bite, ray stings) | Written by us from gov/NHS-type sources | ours | Show on every card where it applies |

**Avoid:** copying FishBase text (CC-BY-NC), pasting Wikipedia text (CC
BY-SA: cards would inherit ShareAlike; link to Wikipedia instead), and
unverified AI-written facts. Every card fact gets a `source_url` and a
`checked_by` in the content file. That's the "honest" constraint applied to
trivia.

## 6. Active learning: which photos get served

### 6.1 Queue priority for unlabelled photos (labelling rounds only)

```
priority = 0.35 * model_uncertainty      # 1 − (top1 − top2 margin), from current model
         + 0.25 * class_need             # how far the class is below 300 usable images
         + 0.20 * angler_style           # CLIP p_angler: the domain we lack
         + 0.10 * freshness              # new FISHR contributions first (contributors want an answer)
         + 0.10 * vote_disagreement      # partly-voted photos that are split
```

Weights are a starting point. Tune them by how many accepted labels per 100
player-votes each source yields. Caps: ≤ 3 unlabelled photos per round of 5;
≤ 1 photo per species per round; photos flagged "bad photo" twice drop
out.

**Serve photos where the model is unsure**, not where it's confident.
Confident-and-right photos teach the model little, and confident-and-wrong
ones are exactly what the vote should catch. Hence the margin term rather
than raw confidence.

### 6.2 Retirement rules

| Outcome | Rule | Then |
|---|---|---|
| **Accepted** | §2.2 satisfied | Leaves the queue → `game_labels` (train only); may become `expert` gold after Stig confirms |
| **Unresolved** | Max votes for its tier reached without acceptance | Expert queue (Stig/contact-sheet review); marked `hard` |
| **Rejected photo** | ≥ 2 flags of not-a-fish / several species / unidentifiable, confirmed by 1 trusted player | Removed from game and training |
| **Model-disagreement** | Accepted label ≠ model's top-1 with model p ≥ 0.8 | Accepted, but also queued for expert spot-check (either the crowd or the model is systematically wrong: both are worth knowing) |

### 6.3 Back into training
Accepted game labels enter the manifest as `source="game"`, **train split
only**, grouped by the photo's original contributor for the splitter, with
`label_confidence` = posterior. Start by using only posterior ≥ 0.97 labels
(hard labels); try confidence-weighted loss later if it helps on the field
set. The model card reports the count of game-labelled training images per
class and the audit accuracy (§8).

## 7. Data model (for Pal)

```
photo(photo_id, source, license, attribution, species_true NULL,
      gold_level NULL|inat_rg|expert, tier, rating, region, p_angler,
      status queued|accepted|unresolved|rejected|gold|burned)
vote(vote_id, photo_id, player_id, answer_species|dont_know|flag_*,
     options_shown[4], option_position, ms_to_answer, round_type
     daily|labelling|tutorial, created_at)
player(player_id, created_at, home_region, invite_code, device_hash,
       rating, cluster_id NULL)
player_skill(player_id, species_group, n_gold, n_correct,
             confusion_json, weight, updated_at)
label(photo_id, species, posterior, n_votes, n_independent,
      trusted_vote bool, accepted_at, method weighted_v1|ds_v2, audit NULL)
```

Store every raw vote forever: the aggregation method will change, and
re-running it over raw votes is how you check that it improved.

## 8. Realistic accuracy, and how we'll know

- **Expectation (not a promise):** for easy and medium species, accepted
  game labels in the mid-to-high 90s % against experts is plausible. That's
  in line with Snapshot Serengeti (~98%) and iNat Research Grade (95–97%).
  For the hard lookalike groups, expect lower, and expect the expert queue
  to carry them. The Wildwatch Kenya figure (83.4%) is the warning about
  how much photo conditions matter.
- **Measure it, don't assume it:** every quarter (or every 2,000 accepted
  labels) Stig re-labels a **random 100 accepted game labels**, stratified
  by tier, blind to the game's answer. Report accuracy per tier with Wilson
  95% intervals on the model card. If a tier falls below 95%, raise its
  N_min or posterior threshold, and say so.
- Also track: gold accuracy distribution of players, share of votes with
  weight 0 (bots/clickers/clusters), the time from photo upload to accepted
  label, and labels per 100 player-minutes. That last one tells you whether
  the game is efficient enough to matter.

## 9. Build order

1. Gold pool + Daily 10 (all gold), sharing card, discovery cards from
   Wikidata + our own facts. **No labelling yet.** This proves the game is
   fun and measures players.
2. Player skill tables + personal labelling rounds with weighted voting
   (phase 1), retirement rules, expert queue.
3. Collusion detection, Elo tiers, active-learning priority.
4. Dawid–Skene per species group (phase 2) once there are ~5k votes; first
   expert audit.

## Sources

- Swanson, Kosmala, Lintott & Packer (2016), *A generalized approach for
  producing, quantifying, and validating citizen science data from wildlife
  images*, Conservation Biology 30(3). doi:10.1111/cobi.12695
- Comparison of Snapshot Serengeti, Wildwatch Kenya and AmazonCam
  Tambopata volunteer accuracy against expert review, Ecology and Evolution
  (2020), https://pmc.ncbi.nlm.nih.gov/articles/PMC7663993
- iNaturalist blog: *We estimate the accuracy of Research Grade observations
  to be 95% correct* and *A second experiment to learn about the accuracy of
  iNaturalist observations* (2024)
- Lefort et al. (2024/2025), *Cooperative learning of Pl@ntNet's Artificial
  Intelligence algorithm: how does it work and how can we improve it?*,
  Methods in Ecology and Evolution; arXiv:2406.03356
- Zooniverse Caesar retirement rules (e.g. Living with Machines notes)
- Wikidata:Licensing (CC0 for structured data)
