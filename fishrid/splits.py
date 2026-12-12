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


def split_report(df: pd.DataFrame, label_col="label",
                 split_col="split", group_col="group") -> pd.DataFrame:
    tab = pd.crosstab(df[label_col], df[split_col])
    for s in ("train", "val", "test"):
        if s not in tab:
            tab[s] = 0
    tab = tab[["train", "val", "test"]]
    tab["test_photographers"] = (df[df[split_col] == "test"]
                                 .groupby(label_col)["observer_id"].nunique())
    tab = tab.fillna(0).astype(int)
    # Hard guarantee: no group spans two splits.
    spans = df.groupby(group_col)[split_col].nunique()
    assert (spans <= 1).all(), "a leakage group spans more than one split"
    return tab
