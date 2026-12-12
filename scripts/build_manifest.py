#!/usr/bin/env python3
"""Build the fishr-id v1 training manifest from iNaturalist Open Data.

Pipeline (see docs/RESEARCH_NOTE.md for the reasoning):
  1. Read data/species_v1.csv (the species we care about, all statuses).
  2. Stream taxa.csv.gz      -> map each species name to its taxon_id, plus
                                every descendant taxon (subspecies etc. roll
                                up to species level).
  3. Stream observations.csv.gz -> keep research-grade observations of those
                                taxa only. Everything else is discarded as it
                                streams past; the full table is never loaded.
  4. Stream photos.csv.gz    -> keep photos of the kept observations whose
                                licence is CC0 or CC-BY (commercial-safe only;
                                NC/ND/SA excluded for v1).
  5. Cap photos per observation and per class, then write:
       data/manifest_v1.csv  (one row per training image)
       ATTRIBUTION.csv       (one row per image: photographer + licence)
     and print a coverage table for every species in species_v1.csv.

Metadata source: the individual gzipped tables at the root of the public
bucket s3://inaturalist-open-data/ (no AWS account / signing needed):
    https://inaturalist-open-data.s3.amazonaws.com/{taxa,observations,photos,observers}.csv.gz
Sizes as of 27 Nov 2026 snapshot: taxa 40 MB, observers 18 MB,
observations 13.9 GB, photos 21.5 GB (gzipped). Streaming the two big tables
means downloading them in full even though we keep a tiny fraction, so this
script refuses to start a multi-GB download unless you pass --download, and
prints sizes first. On Kaggle (fast network, 20 GB disk) streaming is fine;
do NOT download the 37 GB metadata tarball, the individual tables are enough.

Column names below were verified against the live snapshot on 12 Dec 2026:
  taxa:         taxon_id, ancestry, rank_level, rank, name, active
  observations: observation_uuid, observer_id, latitude, longitude,
                positional_accuracy, taxon_id, quality_grade, observed_on,
                anomaly_score
  photos:       photo_uuid, photo_id, observation_uuid, observer_id,
                extension, license, width, height, position
  observers:    observer_id, login, name
The script still checks headers at runtime and fails loudly if they change.

Usage:
  # Coverage counts only, via GBIF (fast, no big download):
  python3 scripts/build_manifest.py --coverage-gbif

  # Full manifest from local metadata files:
  python3 scripts/build_manifest.py --metadata-dir /path/to/metadata

  # Full manifest, streaming from S3 (multi-GB download, see above):
  python3 scripts/build_manifest.py --download
"""

import argparse
import csv
import gzip
import io
import json
import os
import sys
import urllib.parse
import urllib.request
from collections import Counter, defaultdict

BUCKET = "https://inaturalist-open-data.s3.amazonaws.com"
TABLES = ["taxa", "observations", "photos", "observers"]
OK_LICENSES = {"CC0", "CC-BY"}          # v1: commercial-safe only
GBIF_DATASET = "50c9509d-22c7-4a22-a47d-8c48425ef4a7"  # iNat research-grade
USER_AGENT = "fishr-id/build_manifest (github.com/stigg86/fishr-id)"


def log(*args):
    print(*args, file=sys.stderr, flush=True)


def open_table(name, metadata_dir, download):
    """Return a text stream for one metadata table (local file or S3)."""
    if metadata_dir:
        for candidate in (f"{name}.csv.gz", f"{name}.csv"):
            path = os.path.join(metadata_dir, candidate)
            if os.path.exists(path):
                log(f"  {name}: {path}")
                if path.endswith(".gz"):
                    return io.TextIOWrapper(
                        gzip.open(path, "rb"), encoding="utf-8", errors="replace")
                return open(path, encoding="utf-8", errors="replace")
        sys.exit(f"error: {name}.csv(.gz) not found in {metadata_dir}")
    if not download:
        sys.exit("error: pass --metadata-dir DIR or --download (see --help); "
                 "observations/photos are multi-GB streams")
    url = f"{BUCKET}/{name}.csv.gz"
    req = urllib.request.Request(url, headers={"User-Agent": USER_AGENT})
    resp = urllib.request.urlopen(req, timeout=60)
    log(f"  {name}: streaming {url}")
    return io.TextIOWrapper(gzip.GzipFile(fileobj=resp),
                            encoding="utf-8", errors="replace")


def table_size_gb(name):
    req = urllib.request.Request(f"{BUCKET}/{name}.csv.gz", method="HEAD",
                                 headers={"User-Agent": USER_AGENT})
    with urllib.request.urlopen(req, timeout=30) as resp:
        return int(resp.headers["Content-Length"]) / 1e9


def dict_reader(stream, table, required):
    reader = csv.DictReader(stream, delimiter="\t")
    missing = [c for c in required if c not in (reader.fieldnames or [])]
    if missing:
        sys.exit(f"error: {table} table is missing columns {missing}; "
                 f"got {reader.fieldnames}. Metadata format may have changed.")
    return reader


def load_species(path):
    with open(path, newline="", encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    if not rows:
        sys.exit(f"error: no species in {path}")
    return rows


def map_taxa(species_rows, metadata_dir, download):
    """species scientific_name -> set of taxon_ids (species + descendants)."""
    wanted = {r["scientific_name"] for r in species_rows}
    species_id = {}          # name -> taxon_id
    ancestry_of = {}         # taxon_id -> ancestry string (only kept taxa)
    stream = open_table("taxa", metadata_dir, download)
    reader = dict_reader(stream, "taxa",
                         ["taxon_id", "ancestry", "rank", "name"])
    # Two passes would need the file twice; instead remember every taxon's
    # ancestry only if it could descend from a wanted species. We don't know
    # the species ids until we see them, so keep (taxon_id, ancestry) for all
    # taxa below species level is still large. Compromise: store ancestry for
    # every taxon in a dict of strings (~1.7M rows, a few hundred MB worst
    # case is too much) -> store only id->parent chain tail. Simpler and
    # safe: first collect species ids, then re-stream taxa for descendants.
    # taxa.csv.gz is only ~40 MB, so streaming twice is cheap.
    for row in reader:
        if row["name"] in wanted and row["rank"] == "species":
            species_id[row["name"]] = row["taxon_id"]
    stream.close()
    missing = wanted - set(species_id)
    if missing:
        log(f"  WARNING: not found in taxa table: {sorted(missing)}")
    id_to_name = {v: k for k, v in species_id.items()}
    taxon_to_species = dict(id_to_name)   # taxon_id -> scientific_name
    stream = open_table("taxa", metadata_dir, download)
    reader = dict_reader(stream, "taxa", ["taxon_id", "ancestry", "name"])
    for row in reader:
        if row["taxon_id"] in taxon_to_species:
            continue
        # ancestry is a slash-separated chain of ancestor taxon_ids
        for ancestor in (row["ancestry"] or "").split("/"):
            if ancestor in id_to_name:
                taxon_to_species[row["taxon_id"]] = id_to_name[ancestor]
                break
    stream.close()
    log(f"  taxa: {len(species_id)} species matched, "
        f"{len(taxon_to_species)} taxon_ids incl. subspecies/descendants")
    return taxon_to_species


def collect_observations(taxon_to_species, metadata_dir, download):
    """observation_uuid -> dict(species, observer_id, lat, lon)."""
    kept = {}
    stream = open_table("observations", metadata_dir, download)
    reader = dict_reader(stream, "observations",
                         ["observation_uuid", "observer_id", "taxon_id",
                          "quality_grade"])
    seen = 0
    for row in reader:
        seen += 1
        if row["quality_grade"] != "research":
            continue
        species = taxon_to_species.get(row["taxon_id"])
        if species is None:
            continue
        kept[row["observation_uuid"]] = {
            "scientific_name": species,
            "observer_id": row["observer_id"],
            "latitude": row.get("latitude", ""),
            "longitude": row.get("longitude", ""),
        }
        if seen % 20_000_000 == 0:
            log(f"  observations: {seen:,} scanned, {len(kept):,} kept")
    stream.close()
    log(f"  observations: {seen:,} scanned, {len(kept):,} research-grade "
        f"observations of listed species kept")
    return kept


def collect_photos(observations, metadata_dir, download,
                   photos_per_obs, cap_per_class, include_status, species_rows):
    status_of = {r["scientific_name"]: r["status"] for r in species_rows}
    per_obs = Counter()
    candidates = defaultdict(list)   # species -> [photo row dicts]
    licence_seen = Counter()
    stream = open_table("photos", metadata_dir, download)
    reader = dict_reader(stream, "photos",
                         ["photo_id", "observation_uuid", "observer_id",
                          "extension", "license", "position"])
    seen = 0
    for row in reader:
        seen += 1
        obs = observations.get(row["observation_uuid"])
        if obs is None:
            continue
        licence_seen[row["license"]] += 1
        if row["license"] not in OK_LICENSES:
            continue
        if per_obs[row["observation_uuid"]] >= photos_per_obs:
            continue
        per_obs[row["observation_uuid"]] += 1
        candidates[obs["scientific_name"]].append({
            "photo_id": row["photo_id"],
            "observation_uuid": row["observation_uuid"],
            "observer_id": row["observer_id"] or obs["observer_id"],
            "extension": row["extension"],
            "license": row["license"],
            "position": row["position"],
            "latitude": obs["latitude"],
            "longitude": obs["longitude"],
        })
        if seen % 50_000_000 == 0:
            log(f"  photos: {seen:,} scanned")
    stream.close()
    log(f"  photos: {seen:,} scanned; licences among listed-species photos: "
        f"{dict(licence_seen)}")

    manifest = []
    for species, photos in sorted(candidates.items()):
        if status_of.get(species) not in include_status:
            continue
        # Prefer first photo of each observation, then cap the class.
        photos.sort(key=lambda p: (int(p["position"] or 0), p["photo_id"]))
        for p in photos[:cap_per_class]:
            p = dict(p)
            p["scientific_name"] = species
            p["image_url"] = (f"{BUCKET}/photos/{p['photo_id']}/"
                              f"medium.{p['extension']}")
            manifest.append(p)
    return manifest, candidates


def add_observer_names(manifest, metadata_dir, download):
    needed = {p["observer_id"] for p in manifest}
    names = {}
    if not needed:
        return names
    stream = open_table("observers", metadata_dir, download)
    reader = dict_reader(stream, "observers", ["observer_id", "login", "name"])
    for row in reader:
        if row["observer_id"] in needed:
            names[row["observer_id"]] = (row["login"], row["name"])
            if len(names) == len(needed):
                break
    stream.close()
    return names


def write_outputs(manifest, observer_names, manifest_path, attribution_path):
    fields = ["photo_id", "scientific_name", "observation_uuid", "observer_id",
              "license", "extension", "position", "latitude", "longitude",
              "image_url"]
    with open(manifest_path, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=fields, extrasaction="ignore")
        w.writeheader()
        w.writerows(sorted(manifest,
                           key=lambda p: (p["scientific_name"], p["photo_id"])))
    with open(attribution_path, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["photo_id", "scientific_name", "observer_id",
                    "observer_login", "observer_name", "license",
                    "attribution"])
        for p in sorted(manifest, key=lambda p: p["photo_id"]):
            login, name = observer_names.get(p["observer_id"], ("", ""))
            who = name or login or f"observer {p['observer_id']}"
            if p["license"] == "CC0":
                text = f"{who}, no rights reserved (CC0)"
            else:
                text = f"© {who}, some rights reserved ({p['license']})"
            w.writerow([p["photo_id"], p["scientific_name"], p["observer_id"],
                        login, name, p["license"], text])
    log(f"wrote {manifest_path} ({len(manifest)} images) and "
        f"{attribution_path}")


def print_coverage(species_rows, candidates, manifest):
    in_manifest = Counter(p["scientific_name"] for p in manifest)
    print(f"\n{'species':28} {'status':9} {'CC0+CC-BY photos':>16} "
          f"{'in manifest':>11}")
    print("-" * 68)
    for r in species_rows:
        name = r["scientific_name"]
        print(f"{name:28} {r['status']:9} "
              f"{len(candidates.get(name, [])):>16,} "
              f"{in_manifest.get(name, 0):>11,}")


def coverage_gbif(species_rows, out_path):
    """Fast coverage counts via GBIF (observation licence, images present).

    Reproduces the research-note numbers. Note these count observations by
    observation licence; the manifest pipeline filters by photo licence,
    which is usually but not always the same.
    """
    def count(name, licences):
        q = [("dataset_key", GBIF_DATASET), ("scientific_name", name),
             ("media_type", "StillImage"), ("limit", "0")]
        q += [("license", lic) for lic in licences]
        url = "https://api.gbif.org/v1/occurrence/search?" + \
            urllib.parse.urlencode(q)
        req = urllib.request.Request(url, headers={"User-Agent": USER_AGENT})
        with urllib.request.urlopen(req, timeout=60) as resp:
            return json.load(resp)["count"]

    rows = []
    print(f"{'species':28} {'status':9} {'total obs':>10} {'CC0+CC-BY':>10}")
    print("-" * 61)
    for r in species_rows:
        total = count(r["scientific_name"], [])
        cc = count(r["scientific_name"], ["CC0_1_0", "CC_BY_4_0"])
        rows.append({**r, "gbif_total_obs_with_image": total,
                     "gbif_cc0_ccby_obs": cc})
        print(f"{r['scientific_name']:28} {r['status']:9} "
              f"{total:>10,} {cc:>10,}")
    if out_path:
        fields = ["scientific_name", "english_name", "canarian_name", "status",
                  "gbif_total_obs_with_image", "gbif_cc0_ccby_obs"]
        with open(out_path, "w", newline="", encoding="utf-8") as f:
            w = csv.DictWriter(f, fieldnames=fields, extrasaction="ignore")
            w.writeheader()
            w.writerows(rows)
        log(f"wrote {out_path}")


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--species", default="data/species_v1.csv")
    ap.add_argument("--metadata-dir",
                    help="directory containing taxa/observations/photos/"
                         "observers .csv or .csv.gz files")
    ap.add_argument("--download", action="store_true",
                    help="stream metadata tables from S3 (multi-GB; sizes "
                         "are printed first)")
    ap.add_argument("--coverage-gbif", action="store_true",
                    help="only print/write GBIF coverage counts and exit")
    ap.add_argument("--coverage-out", default="data/coverage_counts.csv")
    ap.add_argument("--manifest-out", default="data/manifest_v1.csv")
    ap.add_argument("--attribution-out", default="ATTRIBUTION.csv")
    ap.add_argument("--cap-per-class", type=int, default=1000)
    ap.add_argument("--photos-per-obs", type=int, default=2)
    ap.add_argument("--include-status", default="v1",
                    help="comma-separated statuses to put in the manifest "
                         "(coverage is printed for all species regardless)")
    args = ap.parse_args()

    species_rows = load_species(args.species)
    log(f"{len(species_rows)} species in {args.species}")

    if args.coverage_gbif:
        coverage_gbif(species_rows, args.coverage_out)
        return

    if args.download and not args.metadata_dir:
        total = 0.0
        for table in TABLES:
            size = table_size_gb(table)
            total += size
            log(f"  {table}.csv.gz: {size:.2f} GB")
        log(f"Streaming will download ~{total:.1f} GB in total. "
            f"Ctrl-C now if that is not intended.")
        # taxa is streamed twice but it is only ~40 MB.

    taxon_to_species = map_taxa(species_rows, args.metadata_dir, args.download)
    observations = collect_observations(taxon_to_species, args.metadata_dir,
                                        args.download)
    include = {s.strip() for s in args.include_status.split(",")}
    manifest, candidates = collect_photos(
        observations, args.metadata_dir, args.download,
        args.photos_per_obs, args.cap_per_class, include, species_rows)
    observer_names = add_observer_names(manifest, args.metadata_dir,
                                        args.download)
    write_outputs(manifest, observer_names, args.manifest_out,
                  args.attribution_out)
    print_coverage(species_rows, candidates, manifest)


if __name__ == "__main__":
    main()
