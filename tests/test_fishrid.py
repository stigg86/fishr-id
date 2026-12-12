"""Unit tests for the TensorFlow-free parts of fishrid.

Run:  python -m pytest tests/ -q     (or: python tests/test_fishrid.py)
Uses tiny synthetic metadata tables shaped like the iNaturalist open-data
files, so no network or big downloads are needed.
"""

import gzip
import os
import sys
import tempfile

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from fishrid import calib, images, metadata, metrics, splits  # noqa: E402


def _write_tsv_gz(path, header, rows):
    with gzip.open(path, "wt", encoding="utf-8") as f:
        f.write("\t".join(header) + "\n")
        for r in rows:
            f.write("\t".join(str(x) for x in r) + "\n")


def make_fixture(d):
    # taxon ids: 1 Life / 47178 Actinopterygii / 100 Sparidae / 200 Diplodus
    # 201 D. sargus (class) / 2011 D. s. cadenati (subsp -> class)
    # 202 D. annularis (other fish) / 300 Sparus / 301 S. aurata (class)
    # 900 Mollusca / 901 Octopus vulgaris (not fish)
    taxa = [
        (1, "", 100, "stateofmatter", "Life", "true"),
        (47178, "1", 50, "class", "Actinopterygii", "true"),
        (100, "1/47178", 30, "family", "Sparidae", "true"),
        (200, "1/47178/100", 20, "genus", "Diplodus", "true"),
        (201, "1/47178/100/200", 10, "species", "Diplodus sargus", "true"),
        (2011, "1/47178/100/200/201", 5, "subspecies",
         "Diplodus sargus cadenati", "true"),
        (202, "1/47178/100/200", 10, "species", "Diplodus annularis", "true"),
        (300, "1/47178/100", 20, "genus", "Sparus", "true"),
        (301, "1/47178/100/300", 10, "species", "Sparus aurata", "true"),
        (900, "1", 60, "phylum", "Mollusca", "true"),
        (901, "1/900", 10, "species", "Octopus vulgaris", "true"),
    ]
    _write_tsv_gz(f"{d}/taxa.csv.gz", metadata.TAXA_COLS, taxa)
    obs = [
        # uuid, observer, lat, lon, taxon, grade
        ("o1", "u1", 28.4, -16.3, 201, "research"),     # Tenerife sargo
        ("o2", "u2", 43.0, 5.0, 2011, "research"),      # subspecies -> sargus
        ("o3", "u3", 28.1, -15.4, 301, "research"),
        ("o4", "u3", 28.1, -15.4, 301, "needs_id"),     # dropped: grade
        ("o5", "u4", 36.0, 14.0, 202, "research"),      # other fish, in box
        ("o6", "u5", -30.0, 150.0, 202, "research"),    # other fish, out of box
        ("o7", "u6", 28.0, -16.0, 901, "research"),     # not a fish
        ("o8", "u7", 28.3, -16.5, 200, "research"),     # genus-level: dropped
    ]
    _write_tsv_gz(f"{d}/observations.csv.gz", metadata.OBS_COLS, obs)
    photos = [
        # photo_id, obs uuid, observer, ext, licence, position
        (11, "o1", "u1", "jpg", "CC-BY", 0),
        (12, "o1", "u1", "jpg", "CC-BY", 1),
        (13, "o1", "u1", "jpg", "CC-BY", 2),        # 3rd photo: per-obs cap
        (21, "o2", "u2", "jpeg", "CC0", 0),
        (31, "o3", "u3", "jpg", "CC-BY-NC", 0),     # NC: excluded
        (32, "o3", "u3", "jpg", "CC-BY", 1),
        (41, "o4", "u3", "jpg", "CC0", 0),
        (51, "o5", "u4", "png", "CC-BY", 0),
        (61, "o6", "u5", "jpg", "CC-BY", 0),
        (71, "o7", "u6", "jpg", "CC0", 0),
        (81, "o8", "u7", "jpg", "CC0", 0),
    ]
    _write_tsv_gz(f"{d}/photos.csv.gz", metadata.PHOTO_COLS, photos)
    _write_tsv_gz(f"{d}/observers.csv.gz", metadata.OBSERVER_COLS,
                  [("u1", "pepe", "Pepe Pérez"), ("u2", "anon", ""),
                   ("u3", "x", "X"), ("u4", "y", "Y")])
    pd.DataFrame({
        "scientific_name": ["Diplodus sargus", "Sparus aurata",
                            "Scomber colias"],
        "status": ["v1", "v1", "excluded"]}).to_csv(f"{d}/species.csv",
                                                     index=False)


def test_metadata_pipeline():
    with tempfile.TemporaryDirectory() as d:
        make_fixture(d)
        man, att, cov = metadata.run(f"{d}/species.csv", f"{d}/out",
                                     metadata_dir=d)
        got = dict(zip(man["photo_id"], man["label"]))
        assert got == {"11": "Diplodus sargus", "12": "Diplodus sargus",
                       "21": "Diplodus sargus", "32": "Sparus aurata",
                       "51": metadata.OTHER_LABEL}, got
        assert set(man["license"]) <= metadata.OK_LICENSES
        assert man.loc[man["photo_id"] == "11", "macaronesia"].item()
        assert man.loc[man["photo_id"] == "51", "image_url"].item().endswith(
            "/photos/51/medium.png")
        a = att.set_index("photo_id")
        assert a.loc["11", "attribution"] == \
            "© Pepe Pérez, some rights reserved (CC-BY)"
        assert a.loc["21", "attribution"] == "anon, no rights reserved (CC0)"
        assert list(cov["label"]) == ["Diplodus sargus", "Sparus aurata",
                                      metadata.OTHER_LABEL]


def test_chunked_reading_matches():
    with tempfile.TemporaryDirectory() as d:
        make_fixture(d)
        whole = pd.concat(metadata.read_table_chunks(
            "photos", metadata.PHOTO_COLS, d, chunksize=1000))
        small = pd.concat(metadata.read_table_chunks(
            "photos", metadata.PHOTO_COLS, d, chunksize=2))
        pd.testing.assert_frame_equal(whole.reset_index(drop=True),
                                      small.reset_index(drop=True))


def test_other_cap_per_species():
    obs = pd.DataFrame({
        "observation_uuid": [f"o{i}" for i in range(60)],
        "observer_id": [f"u{i}" for i in range(60)],
        "latitude": "40", "longitude": "0", "taxon_id": "1",
        "label": metadata.OTHER_LABEL,
        "species": ["A"] * 50 + ["B"] * 10})
    ph = pd.DataFrame({
        "photo_id": [str(i) for i in range(60)],
        "observation_uuid": [f"o{i}" for i in range(60)],
        "observer_id": "", "extension": "jpg", "license": "CC0",
        "position": "0"})
    man = metadata.build_manifest(obs, ph, other_cap_per_species=25,
                                  other_cap_total=30)
    assert len(man) == 30
    assert (man["species"] == "A").sum() <= 25
    assert (man["observer_id"] != "").all()  # filled from observations


def test_phash_and_near_duplicates():
    rng = np.random.default_rng(0)
    base = (rng.random((200, 300, 3)) * 255).astype(np.uint8)
    base = cv_blur(base)
    resaved = np.clip(base.astype(int) + rng.integers(-3, 4, base.shape),
                      0, 255).astype(np.uint8)
    other = cv_blur((rng.random((200, 300, 3)) * 255).astype(np.uint8))
    h = np.array([images.phash(base), images.phash(resaved),
                  images.phash(other)], dtype=np.uint64)
    i, j = images.near_duplicate_pairs(h, max_dist=6)
    assert list(zip(i, j)) == [(0, 1)]
    i2, j2 = images.near_duplicate_pairs(h[:1], h[1:], max_dist=6)
    assert list(zip(i2, j2)) == [(0, 0)]


def cv_blur(a):
    import cv2
    return cv2.GaussianBlur(a, (0, 0), 6)


def test_pad_and_preprocess_contract():
    img = np.full((100, 300, 3), 200, np.uint8)
    sq = images.pad_to_square(img)
    assert sq.shape == (300, 300, 3)
    assert (sq[0, 0] == images.PAD_VALUE).all()
    assert (sq[150, 150] == 200).all()
    x = images.preprocess_for_model(img)
    assert x.shape == (224, 224, 3) and x.dtype == np.uint8


def test_groups_and_splits_no_leak():
    rng = np.random.default_rng(1)
    n = 3000
    labels = rng.integers(0, 6, n)
    observers = rng.integers(0, 400, n)
    di = rng.integers(0, n, 50)
    dj = rng.integers(0, n, 50)
    g = splits.leakage_groups(observers, di, dj)
    for a, b in zip(di, dj):
        assert g[a] == g[b]
    s = splits.assign_splits(labels, g, seed=3)
    df = pd.DataFrame({"label": labels, "split": s, "group": g,
                       "observer_id": observers})
    rep = splits.split_report(df)
    frac = rep["test"].sum() / n
    assert 0.09 < frac < 0.21, frac
    # no observer in two splits
    assert (df.groupby("observer_id")["split"].nunique() == 1).all()


def test_drop_duplicates_keep_one():
    keep = splits.drop_duplicates_keep_one(5, [0, 1, 3], [1, 2, 4],
                                           priority=[5, 1, 9, 0, 0])
    assert keep.tolist() == [False, True, False, True, False]


def test_temperature_scaling_recovers_temperature():
    rng = np.random.default_rng(2)
    n, k = 4000, 8
    true_logits = rng.normal(0, 2.0, (n, k))
    p = calib.probs_from_logits(true_logits)
    y = np.array([rng.choice(k, p=pi) for pi in p])
    overconfident = true_logits * 2.5
    t = calib.fit_temperature(overconfident, y)
    assert 2.1 < t < 2.9, t
    ece_before = calib.expected_calibration_error(
        calib.probs_from_logits(overconfident), y)
    ece_after = calib.expected_calibration_error(
        calib.probs_from_logits(overconfident, t), y)
    assert ece_after < ece_before


def test_abstain_threshold_and_metrics():
    rng = np.random.default_rng(3)
    n, k = 2000, 5
    y = rng.integers(0, k, n)
    logits = rng.normal(0, 1, (n, k))
    logits[np.arange(n), y] += rng.normal(1.5, 1.0, n)
    p = calib.probs_from_logits(logits)
    thr = calib.choose_abstain_threshold(p, y, 0.80, other_idx=4)
    assert thr["selective_accuracy"] >= 0.80 or "note" in thr
    r = metrics.evaluate(p, y, [f"c{i}" for i in range(k)],
                         thr["threshold"], other_idx=4)
    assert 0 <= r["top1"] <= r["top3"] <= 1
    assert r["top1_ci95"][0] <= r["top1"] <= r["top1_ci95"][1]
    assert sum(sum(row) for row in r["confusion"]) == n
    assert len(metrics.top_confusions(r, 3)) == 3


def test_commons_attribution_and_guard():
    from fishrid import attribution as attr
    cm = pd.DataFrame({
        "photo_id": ["c1", "c2", "c3"], "species": ["Sparus aurata"] * 3,
        "artist": ['<a href="//commons.wikimedia.org/wiki/User:Lmbuga">'
                   'Lmbuga</a>', "", ""],
        "credit": ["Own work", "Foto &amp; Co", ""],
        "license_short_name": ["CC BY 3.0", "CC0", None],
        "license_bucket": ["cc_by", "cc0", "pd_self"],
        "license_url": ["https://creativecommons.org/licenses/by/3.0", "", ""],
        "file_page_url": ["u1", "u2", "u3"], "source": "commons"})
    rows = attr.commons_rows(cm).set_index("photo_id")
    assert rows.loc["c1", "attribution"] == \
        "© Lmbuga, CC BY 3.0, via Wikimedia Commons"
    assert rows.loc["c2", "author"] == "Foto & Co"
    assert "no rights reserved" in rows.loc["c3", "attribution"]
    inat = attr.inat_rows(pd.DataFrame({
        "photo_id": ["1"], "scientific_name": ["Sparus aurata"],
        "observer_login": ["pepe"], "observer_name": [""],
        "license": ["CC-BY"], "attribution": ["© pepe, some rights reserved "
                                              "(CC-BY)"],
        "source_url": ["https://www.inaturalist.org/photos/1"]}))
    assert inat.loc[0, "author"] == "pepe"
    fin = attr.final_attribution(["1", "c1"], inat, attr.commons_rows(cm))
    assert list(fin["photo_id"]) == ["c1", "1"]
    try:
        attr.final_attribution(["1", "c9"], inat, attr.commons_rows(cm))
        raise AssertionError("missing attribution not caught")
    except RuntimeError as e:
        assert "c9" in str(e)


def test_halve_val_by_group():
    rng = np.random.default_rng(5)
    n = 2000
    labels = rng.integers(0, 4, n)
    groups = rng.integers(0, 300, n)
    s = splits.assign_splits(labels, groups, seed=1)
    h = splits.halve_val(s, groups, labels, seed=1)
    assert set(h) == {"train", "val_stop", "val_cal", "test"}
    assert (h[s != "val"] == s[s != "val"]).all()
    df = pd.DataFrame({"g": groups, "s": h})
    assert (df.groupby("g")["s"].nunique() == 1).all()
    a, b = (h == "val_stop").sum(), (h == "val_cal").sum()
    assert 0.3 < a / (a + b) < 0.7


def test_extend_frozen_split():
    frozen = pd.DataFrame({
        "photo_id": ["1", "2", "3"], "observer_id": ["a", "b", "c"],
        "group": [0, 1, 2], "split": ["train", "test", "val_cal"],
        "phash": ["1", "255", str(2 ** 40)]})
    df = pd.DataFrame({
        "photo_id": ["1", "2", "4", "5", "6", "7"],
        "observer_id": ["a", "b", "b", "z", "y", "a"],
        "phash": ["1", "255", "9", "254", str(2 ** 50 + 2 ** 51 + 2 ** 52), "3"]})
    h = [np.uint64(int(x)) for x in df["phash"]]
    fh = [np.uint64(int(x)) for x in frozen["phash"]]
    out, rep = splits.extend_frozen_split(df, frozen, h, fh, max_dist=2)
    got = dict(zip(out["photo_id"], out["split"]))
    # 4: same photographer as a test image -> dropped
    # 5: near-duplicate of test photo 2 (255 vs 254) -> dropped
    # 6: unrelated new -> train; 7: photographer only in train -> train
    assert got == {"1": "train", "2": "test", "6": "train", "7": "train"}, got
    assert rep == {"kept_frozen": 2, "missing_from_manifest": 1,
                   "new_to_train": 2, "new_dropped_leak_risk": 2}


def test_wilson_interval_known_value():
    lo, hi = metrics.wilson_interval(81, 100)
    assert abs(lo - 0.7222) < 1e-3 and abs(hi - 0.8749) < 1e-3


if __name__ == "__main__":
    for name, fn in list(globals().items()):
        if name.startswith("test_"):
            fn()
            print("ok ", name)
