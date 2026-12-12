"""Stream iNaturalist Open Data metadata tables into a training manifest.

Same filtering rules as ``scripts/build_manifest.py`` (research grade, photo
licence CC0 / CC-BY only, subspecies rolled up to species), plus:

* an **"other fish"** class: research-grade CC0/CC-BY photos of *any other*
  ray-finned fish or elasmobranch species observed in the NE Atlantic /
  Mediterranean / Macaronesia box, capped per species so no single species
  dominates it;
* pandas chunked reading (C parser) instead of ``csv.DictReader``, which is
  several times faster on the 13.9 GB / 21.5 GB gzipped tables;
* the same code reads local ``.csv.gz`` files, so it is unit-testable on tiny
  fixtures (see ``tests/``).

Nothing here loads a whole big table into memory: observations and photos are
streamed chunk by chunk and only matching rows are kept.
"""

from __future__ import annotations

import csv
import gzip
import os
import sys
import time
import urllib.request
from dataclasses import dataclass, field

import numpy as np
import pandas as pd

BUCKET = "https://inaturalist-open-data.s3.amazonaws.com"
USER_AGENT = "fishr-id (github.com/stigg86/fishr-id)"
OK_LICENSES = frozenset({"CC0", "CC-BY"})  # v1: commercial-safe only
OTHER_LABEL = "other fish"

# Taxa whose descendants count as "fish" for the other-fish class.
FISH_ROOTS = ("Actinopterygii", "Elasmobranchii")

# Geographic box for other-fish candidates: NE Atlantic, Mediterranean,
# Macaronesia, NW Africa. (lat_min, lat_max, lon_min, lon_max)
OTHER_BOX = (10.0, 62.0, -35.0, 42.0)
# Canaries + Madeira + Selvagens: preferred when sampling under a cap.
MACARONESIA_BOX = (26.5, 33.5, -19.5, -12.5)

TAXA_COLS = ["taxon_id", "ancestry", "rank_level", "rank", "name", "active"]
OBS_COLS = ["observation_uuid", "observer_id", "latitude", "longitude",
            "taxon_id", "quality_grade"]
PHOTO_COLS = ["photo_id", "observation_uuid", "observer_id", "extension",
              "license", "position"]
OBSERVER_COLS = ["observer_id", "login", "name"]


def log(*args):
    print(*args, file=sys.stderr, flush=True)


# --------------------------------------------------------------------------
# Table access
# --------------------------------------------------------------------------

def _open_source(name: str, metadata_dir: str | None):
    """Return (filepath_or_buffer, compression) for pandas.read_csv."""
    if metadata_dir:
        for cand in (f"{name}.csv.gz", f"{name}.csv"):
            path = os.path.join(metadata_dir, cand)
            if os.path.exists(path):
                return path, ("gzip" if path.endswith(".gz") else None)
        raise FileNotFoundError(f"{name}.csv(.gz) not found in {metadata_dir}")
    url = f"{BUCKET}/{name}.csv.gz"
    req = urllib.request.Request(url, headers={"User-Agent": USER_AGENT})
    resp = urllib.request.urlopen(req, timeout=120)
    log(f"  streaming {url}")
    return gzip.GzipFile(fileobj=resp), None


def read_table_chunks(name, usecols, metadata_dir=None, chunksize=2_000_000):
    """Yield DataFrame chunks (all columns as str) of one metadata table."""
    src, compression = _open_source(name, metadata_dir)
    reader = pd.read_csv(
        src, sep="\t", usecols=lambda c: c in set(usecols), dtype=str,
        chunksize=chunksize, compression=compression, quoting=csv.QUOTE_NONE,
        keep_default_na=False, na_filter=False, on_bad_lines="warn",
        encoding_errors="replace")
    first = True
    for chunk in reader:
        if first:
            missing = [c for c in usecols if c not in chunk.columns]
            if missing:
                raise ValueError(f"{name}: missing columns {missing}; got "
                                 f"{list(chunk.columns)} (format changed?)")
            first = False
        yield chunk


def table_size_gb(name: str) -> float:
    req = urllib.request.Request(f"{BUCKET}/{name}.csv.gz", method="HEAD",
                                 headers={"User-Agent": USER_AGENT})
    with urllib.request.urlopen(req, timeout=30) as resp:
        return int(resp.headers["Content-Length"]) / 1e9


# --------------------------------------------------------------------------
# Taxa
# --------------------------------------------------------------------------

@dataclass
class TaxonMap:
    """taxon_id -> class label, and taxon_id -> species-level key."""
    label: dict = field(default_factory=dict)        # taxon_id -> label
    species_key: dict = field(default_factory=dict)  # taxon_id -> species name
    class_names: list = field(default_factory=list)  # in output order
    missing: list = field(default_factory=list)


def _has_ancestor(ancestry: pd.Series, ancestor_id: str) -> pd.Series:
    pat = rf"(?:^|/){ancestor_id}(?:/|$)"
    return ancestry.str.contains(pat, regex=True)


def build_taxon_map(taxa: pd.DataFrame, class_species: list[str],
                    include_other: bool = True) -> TaxonMap:
    """Map taxon ids to training labels.

    class_species: scientific names that become their own class.
    Every descendant (subspecies, forms) of a class species gets that label.
    If include_other, every other fish taxon at species rank or below gets
    OTHER_LABEL, keyed by its species-level name for per-species capping.
    """
    taxa = taxa.copy()
    taxa["rank_level_f"] = pd.to_numeric(taxa["rank_level"], errors="coerce")
    tm = TaxonMap(class_names=list(class_species))

    species_rows = taxa[(taxa["rank"] == "species")
                        & taxa["name"].isin(class_species)]
    # Prefer active taxa when a name appears more than once.
    species_rows = species_rows.sort_values(
        "active", key=lambda s: s.str.lower() != "true")
    species_id = {}
    for name, grp in species_rows.groupby("name", sort=False):
        species_id[name] = grp.iloc[0]["taxon_id"]
    tm.missing = sorted(set(class_species) - set(species_id))
    if tm.missing:
        log(f"  WARNING: class species not found in taxa: {tm.missing}")
    id_to_name = {v: k for k, v in species_id.items()}
    for tid, name in id_to_name.items():
        tm.label[tid] = name
        tm.species_key[tid] = name

    # Descendants of class species (infraspecific taxa).
    below = taxa[taxa["rank_level_f"] < 10]
    for tid, anc in zip(below["taxon_id"], below["ancestry"]):
        for a in (anc or "").split("/"):
            if a in id_to_name:
                tm.label[tid] = id_to_name[a]
                tm.species_key[tid] = id_to_name[a]
                break

    if not include_other:
        return tm

    roots = taxa[taxa["name"].isin(FISH_ROOTS)
                 & (taxa["rank_level_f"] > 10)]["taxon_id"].tolist()
    if not roots:
        log("  WARNING: fish root taxa not found; no other-fish class")
        return tm
    is_fish = np.zeros(len(taxa), dtype=bool)
    for r in roots:
        is_fish |= _has_ancestor(taxa["ancestry"].fillna(""), r).to_numpy()
    fish = taxa[is_fish & (taxa["rank_level_f"] <= 10)]
    fish_species_name = dict(zip(
        fish.loc[fish["rank"] == "species", "taxon_id"],
        fish.loc[fish["rank"] == "species", "name"]))
    for tid, anc, rank, name in zip(fish["taxon_id"], fish["ancestry"],
                                    fish["rank"], fish["name"]):
        if tid in tm.label:
            continue
        if any(a in id_to_name for a in (anc or "").split("/")):
            continue  # descendant of a class species, handled above
        if rank == "species":
            key = name
        else:
            key = next((fish_species_name[a] for a in
                        reversed((anc or "").split("/"))
                        if a in fish_species_name), name)
        tm.label[tid] = OTHER_LABEL
        tm.species_key[tid] = key
    tm.class_names = list(class_species) + [OTHER_LABEL]
    return tm


def load_taxa(metadata_dir=None) -> pd.DataFrame:
    parts = list(read_table_chunks("taxa", TAXA_COLS, metadata_dir))
    taxa = pd.concat(parts, ignore_index=True)
    log(f"  taxa: {len(taxa):,} rows")
    return taxa


# --------------------------------------------------------------------------
# Observations and photos
# --------------------------------------------------------------------------

def _in_box(lat: pd.Series, lon: pd.Series, box) -> pd.Series:
    la = pd.to_numeric(lat, errors="coerce")
    lo = pd.to_numeric(lon, errors="coerce")
    return la.between(box[0], box[1]) & lo.between(box[2], box[3])


def collect_observations(tm: TaxonMap, metadata_dir=None,
                         other_box=OTHER_BOX,
                         chunksize=2_000_000) -> pd.DataFrame:
    """Research-grade observations of mapped taxa (other fish: in box only)."""
    keep, scanned, t0 = [], 0, time.time()
    taxon_ids = set(tm.label)
    for chunk in read_table_chunks("observations", OBS_COLS, metadata_dir,
                                   chunksize):
        scanned += len(chunk)
        c = chunk[(chunk["quality_grade"] == "research")
                  & chunk["taxon_id"].isin(taxon_ids)]
        if len(c):
            lab = c["taxon_id"].map(tm.label)
            other = lab == OTHER_LABEL
            if other.any():
                ok = ~other | _in_box(c["latitude"], c["longitude"], other_box)
                c, lab = c[ok], lab[ok]
            c = c.assign(label=lab.values,
                         species=c["taxon_id"].map(tm.species_key).values)
            keep.append(c)
        if scanned % (10 * chunksize) < chunksize:
            n = sum(len(k) for k in keep)
            log(f"  observations: {scanned:,} scanned, {n:,} kept "
                f"({time.time() - t0:,.0f}s)")
    obs = (pd.concat(keep, ignore_index=True) if keep
           else pd.DataFrame(columns=OBS_COLS + ["label", "species"]))
    log(f"  observations: {scanned:,} scanned, {len(obs):,} kept")
    return obs


def collect_photos(obs: pd.DataFrame, metadata_dir=None,
                   licenses=OK_LICENSES, chunksize=4_000_000):
    """Licence-filtered photos of kept observations + licence tally."""
    uuids = set(obs["observation_uuid"])
    keep, tally, scanned, t0 = [], {}, 0, time.time()
    for chunk in read_table_chunks("photos", PHOTO_COLS, metadata_dir,
                                   chunksize):
        scanned += len(chunk)
        c = chunk[chunk["observation_uuid"].isin(uuids)]
        if len(c):
            for lic, n in c["license"].value_counts().items():
                tally[lic] = tally.get(lic, 0) + int(n)
            c = c[c["license"].isin(licenses)]
            if len(c):
                keep.append(c)
        if scanned % (10 * chunksize) < chunksize:
            log(f"  photos: {scanned:,} scanned ({time.time() - t0:,.0f}s)")
    photos = (pd.concat(keep, ignore_index=True) if keep
              else pd.DataFrame(columns=PHOTO_COLS))
    log(f"  photos: {scanned:,} scanned, {len(photos):,} licence-clean; "
        f"licences among candidate photos: {tally}")
    return photos, tally


def load_observer_names(observer_ids, metadata_dir=None) -> dict:
    need, names = set(observer_ids), {}
    for chunk in read_table_chunks("observers", OBSERVER_COLS, metadata_dir):
        c = chunk[chunk["observer_id"].isin(need)]
        for oid, login, name in zip(c["observer_id"], c["login"], c["name"]):
            names[oid] = (login, name)
    return names


# --------------------------------------------------------------------------
# Sampling -> manifest
# --------------------------------------------------------------------------

def build_manifest(obs: pd.DataFrame, photos: pd.DataFrame, *,
                   photos_per_obs=2, cap_per_class=1000,
                   other_cap_per_species=25, other_cap_total=1200,
                   seed=0) -> pd.DataFrame:
    """Join photos to observations and apply per-observation/class caps.

    Under a cap, Macaronesian observations are taken first, then a seeded
    random order, so the sample is reproducible.
    """
    rng = np.random.default_rng(seed)
    obs_cols = ["observation_uuid", "observer_id", "latitude", "longitude",
                "taxon_id", "label", "species"]
    df = photos.merge(obs[obs_cols], on="observation_uuid", how="inner",
                      suffixes=("", "_obs"))
    df["observer_id"] = df["observer_id"].where(df["observer_id"] != "",
                                                df["observer_id_obs"])
    df = df.drop(columns=["observer_id_obs"])
    df["position_i"] = pd.to_numeric(df["position"], errors="coerce").fillna(0)
    df = df.sort_values(["observation_uuid", "position_i", "photo_id"])
    df = df.groupby("observation_uuid", sort=False).head(photos_per_obs)

    df["macaronesia"] = _in_box(df["latitude"], df["longitude"],
                                MACARONESIA_BOX).to_numpy()
    df["rand"] = rng.random(len(df))
    df = df.sort_values(["macaronesia", "rand"], ascending=[False, True])

    is_other = df["label"] == OTHER_LABEL
    cls = df[~is_other].groupby("label", sort=False).head(cap_per_class)
    oth = df[is_other].groupby("species", sort=False).head(
        other_cap_per_species)
    oth = oth.head(other_cap_total)  # already Macaronesia-first, then random
    out = pd.concat([cls, oth], ignore_index=True)
    out["image_url"] = (BUCKET + "/photos/" + out["photo_id"] + "/medium."
                        + out["extension"])
    out["source"] = "inat"
    cols = ["photo_id", "label", "species", "observation_uuid", "observer_id",
            "license", "extension", "position", "latitude", "longitude",
            "macaronesia", "image_url", "source"]
    return out[cols].sort_values(["label", "photo_id"]).reset_index(drop=True)


def attribution_table(manifest: pd.DataFrame, names: dict) -> pd.DataFrame:
    rows = []
    for pid, sp, oid, lic in zip(manifest["photo_id"], manifest["species"],
                                 manifest["observer_id"], manifest["license"]):
        login, name = names.get(oid, ("", ""))
        who = name or login or f"observer {oid}"
        text = (f"{who}, no rights reserved (CC0)" if lic == "CC0"
                else f"© {who}, some rights reserved ({lic})")
        rows.append((pid, sp, oid, login, name, lic, text,
                     f"https://www.inaturalist.org/photos/{pid}"))
    return pd.DataFrame(rows, columns=[
        "photo_id", "scientific_name", "observer_id", "observer_login",
        "observer_name", "license", "attribution", "source_url"])


def coverage_table(manifest: pd.DataFrame, photos_obs: pd.DataFrame,
                   class_names: list) -> pd.DataFrame:
    avail = photos_obs.groupby("label").size()
    used = manifest.groupby("label").size()
    obsr = manifest.groupby("label")["observer_id"].nunique()
    mac = manifest.groupby("label")["macaronesia"].sum()
    return pd.DataFrame({
        "label": class_names,
        "licence_clean_photos": [int(avail.get(c, 0)) for c in class_names],
        "in_manifest": [int(used.get(c, 0)) for c in class_names],
        "photographers": [int(obsr.get(c, 0)) for c in class_names],
        "macaronesia": [int(mac.get(c, 0)) for c in class_names],
    })


def run(species_csv: str, out_dir: str, metadata_dir: str | None = None,
        include_status=("v1",), include_other=True, **caps):
    """Full metadata stage. Returns (manifest, attribution, coverage)."""
    species = pd.read_csv(species_csv, dtype=str)
    class_species = species.loc[species["status"].isin(include_status),
                                "scientific_name"].tolist()
    log(f"{len(class_species)} class species: {class_species}")
    taxa = load_taxa(metadata_dir)
    tm = build_taxon_map(taxa, class_species, include_other=include_other)
    del taxa
    obs = collect_observations(tm, metadata_dir)
    photos, tally = collect_photos(obs, metadata_dir)
    manifest = build_manifest(obs, photos, **caps)
    names = load_observer_names(manifest["observer_id"].unique(), metadata_dir)
    attribution = attribution_table(manifest, names)
    photos_obs = photos.merge(obs[["observation_uuid", "label"]],
                              on="observation_uuid")
    coverage = coverage_table(manifest, photos_obs, tm.class_names)
    os.makedirs(out_dir, exist_ok=True)
    manifest.to_csv(os.path.join(out_dir, "manifest_v1.csv"), index=False)
    attribution.to_csv(os.path.join(out_dir, "ATTRIBUTION.csv"), index=False)
    coverage.to_csv(os.path.join(out_dir, "coverage_manifest.csv"),
                    index=False)
    pd.Series(tally, name="photos").to_csv(
        os.path.join(out_dir, "licence_tally.csv"))
    return manifest, attribution, coverage
