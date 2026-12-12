"""Attribution rows for every training image, whatever its source.

One schema for all sources so the released ATTRIBUTION.csv is complete:

    photo_id, source, scientific_name, author, license, attribution,
    source_url, license_url

``final_attribution`` is called by the notebook after dedupe/splits and
raises if any image that will be trained on has no row: a missing credit
stops the run rather than shipping an unattributed model.
"""

from __future__ import annotations

import html
import re

import pandas as pd

COLUMNS = ["photo_id", "source", "scientific_name", "author", "license",
           "attribution", "source_url", "license_url"]

_TAG = re.compile(r"<[^>]+>")


def strip_html(s) -> str:
    if s is None or (isinstance(s, float) and pd.isna(s)):
        return ""
    return re.sub(r"\s+", " ", html.unescape(_TAG.sub("", str(s)))).strip()


def inat_rows(att: pd.DataFrame) -> pd.DataFrame:
    """Convert metadata.attribution_table output to the common schema."""
    who = att["observer_name"].where(att["observer_name"].fillna("") != "",
                                     att["observer_login"])
    return pd.DataFrame({
        "photo_id": att["photo_id"].astype(str),
        "source": "inat",
        "scientific_name": att["scientific_name"],
        "author": who.fillna(""),
        "license": att["license"],
        "attribution": att["attribution"],
        "source_url": att["source_url"],
        "license_url": att["license"].map({
            "CC0": "https://creativecommons.org/publicdomain/zero/1.0/",
            "CC-BY": "https://creativecommons.org/licenses/by/4.0/"}),
    })


def commons_rows(cm: pd.DataFrame) -> pd.DataFrame:
    """Rows for reviewed Commons images (columns per docs/01 §7)."""
    author = cm["artist"].map(strip_html)
    author = author.where(author != "", cm["credit"].map(strip_html))
    author = author.where(author != "", "unknown author")
    lic = cm["license_short_name"].fillna(cm["license_bucket"])
    pd_like = cm["license_bucket"].isin(["cc0", "pd_self"])
    text = [(f"{a}, no rights reserved ({l})" if p
             else f"© {a}, {l}, via Wikimedia Commons")
            for a, l, p in zip(author, lic, pd_like)]
    return pd.DataFrame({
        "photo_id": cm["photo_id"].astype(str),
        "source": cm.get("source", "commons"),
        "scientific_name": cm["species"],
        "author": author,
        "license": lic,
        "attribution": text,
        "source_url": cm["file_page_url"],
        "license_url": cm.get("license_url", ""),
    })[COLUMNS]


def final_attribution(used_photo_ids, *tables: pd.DataFrame) -> pd.DataFrame:
    """Rows for exactly the images used; raise if any image lacks one."""
    allrows = pd.concat([t[COLUMNS] for t in tables if len(t)],
                        ignore_index=True)
    allrows = allrows.drop_duplicates("photo_id")
    used = pd.Index(pd.Series(list(used_photo_ids)).astype(str).unique())
    missing = used.difference(allrows["photo_id"])
    if len(missing):
        raise RuntimeError(
            f"{len(missing)} training images have no attribution row, e.g. "
            f"{list(missing[:5])}. Refusing to continue.")
    bad = allrows[allrows["photo_id"].isin(used)
                  & (allrows["attribution"].fillna("") == "")]
    if len(bad):
        raise RuntimeError(f"{len(bad)} attribution rows are empty")
    return (allrows[allrows["photo_id"].isin(used)]
            .sort_values(["source", "photo_id"]).reset_index(drop=True))
