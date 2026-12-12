"""Leak-free train/val/test splits.

Two images may never sit in different splits if they share a photographer
(``observer_id``) or are near-duplicates (pHash). Both relations are merged
with union-find into groups; groups are then assigned to splits with
scikit-learn's StratifiedGroupKFold so class proportions stay close to the
target in every split.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedGroupKFold


class UnionFind:
    def __init__(self, n: int):
        self.parent = np.arange(n)

    def find(self, x: int) -> int:
        p = self.parent
        root = x
        while p[root] != root:
            root = p[root]
        while p[x] != root:  # path compression
            p[x], x = root, p[x]
        return root

    def union(self, a: int, b: int):
        ra, rb = self.find(a), self.find(b)
        if ra != rb:
            self.parent[max(ra, rb)] = min(ra, rb)

    def labels(self) -> np.ndarray:
        return np.array([self.find(i) for i in range(len(self.parent))])


def leakage_groups(observer_ids, dup_i=(), dup_j=()) -> np.ndarray:
    """Group id per image: connected components of same-observer and
    near-duplicate links."""
    obs = pd.Series(observer_ids).astype(str).to_numpy()
    n = len(obs)
    uf = UnionFind(n)
    first = {}
    for idx, o in enumerate(obs):
        if o in first:
            uf.union(first[o], idx)
        else:
            first[o] = idx
    for i, j in zip(dup_i, dup_j):
        uf.union(int(i), int(j))
    return uf.labels()


def drop_duplicates_keep_one(n: int, dup_i, dup_j, priority=None) -> np.ndarray:
    """Boolean keep-mask keeping one image per near-duplicate cluster.

    priority: optional array, lower = preferred to keep (e.g. CC0 first).
    """
    uf = UnionFind(n)
    for i, j in zip(dup_i, dup_j):
        uf.union(int(i), int(j))
    comp = uf.labels()
    pr = np.zeros(n) if priority is None else np.asarray(priority, float)
    order = np.lexsort((np.arange(n), pr, comp))
    keep = np.zeros(n, bool)
    seen = set()
    for idx in order:
        if comp[idx] not in seen:
            keep[idx] = True
            seen.add(comp[idx])
    return keep


def assign_splits(labels, groups, test_frac=0.15, val_frac=0.15,
                  seed=0) -> np.ndarray:
    """Return array of 'train' / 'val' / 'test' per image.

    Uses StratifiedGroupKFold with k = round(1/test_frac): fold 0 -> test,
    fold 1 -> val (val_frac is approximated by the same fold size).
    """
    labels = np.asarray(labels)
    groups = np.asarray(groups)
    k = max(3, int(round(1 / test_frac)))
    if abs(1 / k - val_frac) > 0.05:
        raise ValueError("val_frac must be close to test_frac (same fold "
                         "size); got %.2f vs %.2f" % (val_frac, test_frac))
    sgkf = StratifiedGroupKFold(n_splits=k, shuffle=True, random_state=seed)
    split = np.full(len(labels), "train", dtype=object)
    folds = list(sgkf.split(np.zeros(len(labels)), labels, groups))
    split[folds[0][1]] = "test"
    split[folds[1][1]] = "val"
    return split


def halve_val(split, groups, labels, seed=0) -> np.ndarray:
    """Split 'val' into 'val_stop' (early stopping) and 'val_cal'
    (temperature + abstain threshold), by whole groups, stratified.

    So no single set of images both picks the checkpoint and calibrates it.
    """
    split = np.asarray(split, dtype=object).copy()
    idx = np.nonzero(split == "val")[0]
    if len(idx) == 0:
        return split
    sgkf = StratifiedGroupKFold(n_splits=2, shuffle=True, random_state=seed)
    lab = np.asarray(labels)[idx]
    grp = np.asarray(groups)[idx]
    try:
        a, b = next(sgkf.split(np.zeros(len(idx)), lab, grp))
    except ValueError:  # fewer than 2 groups (tiny smoke runs)
        a, b = np.arange(len(idx)), np.array([], int)
    split[idx[a]] = "val_stop"
    split[idx[b]] = "val_cal"
    return split


def extend_frozen_split(df: pd.DataFrame, frozen: pd.DataFrame,
                        hashes=None, frozen_hashes=None, max_dist=10):
    """Apply a frozen split to a manifest that may contain new rows.

    Rows in ``frozen`` keep their split and group. New rows go to 'train',
    unless their photographer or a near-duplicate (pHash <= max_dist) is in
    a frozen non-train split, in which case they are dropped. Nothing is
    silently lost: returns (df_with_split, report dict).
    """
    from .images import near_duplicate_pairs
    fz = frozen.set_index("photo_id")
    df = df.copy()
    known = df["photo_id"].isin(fz.index)
    df.loc[known, "split"] = df.loc[known, "photo_id"].map(fz["split"])
    df.loc[known, "group"] = df.loc[known, "photo_id"].map(fz["group"])
    new = ~known
    held = frozen[frozen["split"] != "train"]
    held_observers = set(held["observer_id"].astype(str))
    drop = new & df["observer_id"].astype(str).isin(held_observers)
    if hashes is not None and frozen_hashes is not None and new.any():
        held_mask = frozen["split"].ne("train").to_numpy()
        hn = np.asarray(hashes, dtype=np.uint64)[new.to_numpy()]
        hh = np.asarray(frozen_hashes, dtype=np.uint64)[held_mask]
        if len(hn) and len(hh):
            i, _ = near_duplicate_pairs(hn, hh, max_dist=max_dist)
            new_pos = np.nonzero(new.to_numpy())[0]
            drop.iloc[new_pos[np.unique(i)]] = True
    df.loc[new & ~drop, "split"] = "train"
    next_group = int(pd.to_numeric(frozen["group"]).max()) + 1 \
        if len(frozen) else 0
    df.loc[new & ~drop, "group"] = np.arange(
        next_group, next_group + int((new & ~drop).sum()))
    report = {"kept_frozen": int(known.sum()),
              "missing_from_manifest": int((~fz.index.isin(df["photo_id"]))
                                           .sum()),
              "new_to_train": int((new & ~drop).sum()),
              "new_dropped_leak_risk": int(drop.sum())}
    return df[~drop].reset_index(drop=True), report


def split_report(df: pd.DataFrame, label_col="label",
                 split_col="split", group_col="group") -> pd.DataFrame:
    tab = pd.crosstab(df[label_col], df[split_col])
    for s in ("train", "test"):
        if s not in tab:
            tab[s] = 0
    tab = tab[[c for c in ("train", "val", "val_stop", "val_cal", "test")
               if c in tab]]
    tab["test_photographers"] = (df[df[split_col] == "test"]
                                 .groupby(label_col)["observer_id"].nunique())
    tab = tab.fillna(0).astype(int)
    # Hard guarantee: no group spans two splits.
    spans = df.groupby(group_col)[split_col].nunique()
    assert (spans <= 1).all(), "a leakage group spans more than one split"
    return tab
