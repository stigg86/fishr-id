#!/usr/bin/env python3
"""Wikimedia Commons harvester for fishr-id (docs/01_COMMONS_MINING.md).

Walks each species category (depth <= 3, deny-list), fetches file +
extmetadata via the MediaWiki Action API, keeps only CC0 / PD-self /
CC-BY photos, excludes iNaturalist imports, illustrations and non-photo
filetypes, and writes:

  data/commons_manifest.csv   (§7 columns, review_decision=pending)
  data/commons_coverage.csv   (§7 coverage columns)
  data/commons_categories.csv (every category visited + decision)
  data/commons_thumbs/        (512px thumbnails, gitignored)
  review/commons_<species>.html (contact sheets for Stig's label review)
  review/index.html

Etiquette: descriptive User-Agent, sequential requests, maxlag=5,
exponential backoff on 429/maxlag, on-disk response cache so re-runs
cost Commons nothing. Stdlib only.

Usage:
  python3 scripts/commons_harvest.py [--count-only] [--no-thumbs]
                                     [--cap 150] [--species "Sparus aurata"]
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import html
import json
import os
import re
import sys
import time
import urllib.error
import urllib.parse
import urllib.request

API = "https://commons.wikimedia.org/w/api.php"
UA = ("fishr-id-commons-harvester/0.1 "
      "(https://github.com/stigg86/fishr-id; fish ID model dataset)")
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
CACHE = os.path.join(ROOT, "data", "commons_cache")

DENY = ["illustration", "drawing", "in art", "on stamps", "stamps",
        "coins", "heraldry", "maps", "fossil", "skeleton", "otolith",
        "scales", "eggs", "larvae", "dishes", "sushi", "canned",
        "logos", "diagram", "engraving", "painting", "etching",
        "lithograph", "woodcut", "anatomy", "x-ray", "radiograph"]
ALLOW_HINTS = ["as food", "in markets", "fishing", "caught", "in aquaria",
               "underwater", "juvenile", "in the ", "by country"]
PHOTO_MIMES = {"image/jpeg", "image/png"}
INAT_FILE_RE = re.compile(r"\s(\d{6,})\.(jpe?g|png)$", re.I)
INAT_URL_RE = re.compile(r"inaturalist\.org/(?:photos|observations)/(\d+)")
MIXED_RE = re.compile(
    r"\b(assorted|mixed|fish box|market stall|catch of|various fish|"
    r"pile of fish)\b", re.I)
TAG_RE = re.compile(r"<[^>]+>")

MANIFEST_COLS = ["file_title", "photo_id", "label", "species",
                 "observer_id", "license_bucket", "license_short_name",
                 "license_url", "artist", "credit", "file_page_url",
                 "thumb_url", "sha1", "inat_photo_id", "domain_top",
                 "p_angler", "review_decision", "source"]
COVERAGE_COLS = ["species", "files_found", "cc0", "pd_self", "cc_by",
                 "cc_by_sa", "other_excluded", "inat_imports",
                 "after_dedupe", "angler_style", "kept_after_review"]


def strip_html(s: str) -> str:
    return re.sub(r"\s+", " ", html.unescape(TAG_RE.sub("", s or ""))).strip()


def api(params: dict) -> dict:
    """One sequential, cached, maxlag-aware API call."""
    params = {**params, "format": "json", "formatversion": "2",
              "maxlag": "5"}
    url = API + "?" + urllib.parse.urlencode(params)
    os.makedirs(CACHE, exist_ok=True)
    key = hashlib.sha256(url.encode()).hexdigest()
    cache_file = os.path.join(CACHE, key + ".json")
    if os.path.exists(cache_file):
        with open(cache_file) as f:
            return json.load(f)
    delay = 2.0
    for attempt in range(6):
        req = urllib.request.Request(url, headers={"User-Agent": UA})
        try:
            with urllib.request.urlopen(req, timeout=60) as r:
                data = json.load(r)
        except urllib.error.HTTPError as e:
            if e.code in (429, 503) and attempt < 5:
                print(f"  HTTP {e.code}, backing off {delay:.0f}s",
                      file=sys.stderr)
                time.sleep(delay)
                delay *= 2
                continue
            raise
        err = data.get("error", {})
        if err.get("code") in ("maxlag", "ratelimited") and attempt < 5:
            print(f"  {err.get('code')}, backing off {delay:.0f}s",
                  file=sys.stderr)
            time.sleep(delay)
            delay *= 2
            continue
        with open(cache_file, "w") as f:
            json.dump(data, f)
        time.sleep(0.15)  # be polite between live requests
        return data
    raise RuntimeError(f"API kept failing: {url}")


def subcategories(cat: str) -> list[str]:
    out, cont = [], {}
    while True:
        d = api({"action": "query", "list": "categorymembers",
                 "cmtitle": "Category:" + cat, "cmtype": "subcat",
                 "cmlimit": "500", **cont})
        out += [m["title"].removeprefix("Category:")
                for m in d.get("query", {}).get("categorymembers", [])]
        if "continue" not in d:
            return out
        cont = d["continue"]


def walk_categories(species: str, log: list) -> list[str]:
    """BFS from the species category, depth <= 3, deny-list applied."""
    visited, queue = [], [(species, 0)]
    seen = {species}
    while queue:
        cat, depth = queue.pop(0)
        visited.append(cat)
        if depth >= 3:
            continue
        for sub in subcategories(cat):
            low = sub.lower()
            if any(d in low for d in DENY):
                log.append([species, sub, depth + 1, "deny"])
                continue
            # Descend only into plausibly-relevant subcategories: name
            # mentions the species/genus or an allow hint (food, fishing…)
            genus = species.split()[0].lower()
            if genus in low or any(h in low for h in ALLOW_HINTS):
                if sub not in seen:
                    seen.add(sub)
                    queue.append((sub, depth + 1))
                    log.append([species, sub, depth + 1, "descend"])
            else:
                log.append([species, sub, depth + 1, "skip-unrelated"])
    return visited


def category_files(cat: str) -> list[dict]:
    out, cont = [], {}
    while True:
        d = api({
            "action": "query", "generator": "categorymembers",
            "gcmtitle": "Category:" + cat, "gcmtype": "file",
            "gcmlimit": "50", "prop": "imageinfo",
            "iiprop": "url|size|mime|sha1|user|extmetadata",
            "iiurlwidth": "512",
            "iiextmetadatafilter": (
                "LicenseShortName|LicenseUrl|Artist|Credit|"
                "ImageDescription|Copyrighted|AttributionRequired|"
                "UsageTerms|Categories|DateTimeOriginal"),
            **cont})
        out += d.get("query", {}).get("pages", [])
        if "continue" not in d:
            return out
        cont = d["continue"]


def license_bucket(ext: dict, uploader: str) -> str:
    """Bucket per docs/01 §4. pd_self requires author == uploader."""
    def val(k):
        return str(ext.get(k, {}).get("value", "")).strip()
    name = val("LicenseShortName").lower()
    if name in ("cc0", "cc-zero") or name.startswith("cc0 "):
        return "cc0"
    if "public domain" in name:
        copyrighted = val("Copyrighted").lower()
        artist = strip_html(val("Artist")).lower()
        credit = strip_html(val("Credit")).lower()
        own = ("own work" in credit or "own work" in artist
               or (uploader and artist == uploader.lower())
               or (uploader and uploader.lower() in artist))
        if copyrighted == "false" and own:
            return "pd_self"
        return "pd_other"
    if re.match(r"cc[ -]by[ -]sa\b", name) or "cc by-sa" in name:
        return "cc_by_sa"
    if re.match(r"cc[ -]by\b", name) and "nc" not in name and "nd" not in name:
        return "cc_by"
    return "other"


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--count-only", action="store_true")
    ap.add_argument("--no-thumbs", action="store_true")
    ap.add_argument("--cap", type=int, default=150)
    ap.add_argument("--species", action="append",
                    help="limit to species (repeatable)")
    args = ap.parse_args()

    with open(os.path.join(ROOT, "data", "species_v1.csv")) as f:
        species_rows = list(csv.DictReader(f))
    if args.species:
        species_rows = [r for r in species_rows
                        if r["scientific_name"] in args.species]

    cat_log: list = []
    coverage: dict[str, dict] = {}
    candidates: list[dict] = []   # kept rows before multi-species/dedupe
    page_species: dict[int, set] = {}

    for row in species_rows:
        sp = row["scientific_name"]
        cov = {c: 0 for c in COVERAGE_COLS}
        cov["species"] = sp
        cov["angler_style"] = ""       # filled by CLIP tagging later
        cov["kept_after_review"] = ""  # filled after Stig's review
        cats = walk_categories(sp, cat_log)
        seen_pages = set()
        for cat in cats:
            for page in category_files(cat):
                pid = page.get("pageid")
                if pid in seen_pages:
                    continue
                seen_pages.add(pid)
                page_species.setdefault(pid, set()).add(sp)
                ii = (page.get("imageinfo") or [{}])[0]
                ext = ii.get("extmetadata", {})
                cov["files_found"] += 1
                title = page.get("title", "")
                uploader = ii.get("user", "")
                bucket = license_bucket(ext, uploader)
                if bucket in ("cc0", "pd_self", "cc_by", "cc_by_sa"):
                    cov[bucket] += 1
                else:
                    cov["other_excluded"] += 1
                # iNaturalist import detection (§5.2)
                credit_raw = str(ext.get("Credit", {}).get("value", ""))
                desc_raw = str(ext.get("ImageDescription", {})
                               .get("value", ""))
                m = INAT_FILE_RE.search(title) or \
                    INAT_URL_RE.search(credit_raw + desc_raw)
                inat_id = m.group(1) if m else ""
                if inat_id:
                    cov["inat_imports"] += 1
                if bucket not in ("cc0", "pd_self", "cc_by"):
                    continue
                if inat_id:
                    continue  # excluded: dedupe vs iNat manifest
                if ii.get("mime") not in PHOTO_MIMES:
                    cov["other_excluded"] += 1
                    continue
                cats_meta = str(ext.get("Categories", {})
                                .get("value", "")).lower()
                if any(d in cats_meta for d in
                       ("illustration", "drawing", "diagram", "map")):
                    cov["other_excluded"] += 1
                    continue
                desc = strip_html(desc_raw)
                decision = ("needs_review" if MIXED_RE.search(desc)
                            else "pending")
                candidates.append({
                    "file_title": title,
                    "photo_id": f"c{pid}",
                    "label": sp,
                    "species": sp,
                    "observer_id": "commons:" + uploader,
                    "license_bucket": bucket,
                    "license_short_name": str(
                        ext.get("LicenseShortName", {}).get("value", "")),
                    "license_url": str(
                        ext.get("LicenseUrl", {}).get("value", "")),
                    "artist": strip_html(
                        str(ext.get("Artist", {}).get("value", ""))),
                    "credit": strip_html(credit_raw),
                    "file_page_url": ii.get("descriptionurl", ""),
                    "thumb_url": ii.get("thumburl", ii.get("url", "")),
                    "sha1": ii.get("sha1", ""),
                    "inat_photo_id": inat_id,
                    "domain_top": "",
                    "p_angler": "",
                    "review_decision": decision,
                    "source": "commons",
                    "_pageid": pid,
                })
        coverage[sp] = cov
        print(f"{sp}: {cov['files_found']} files, "
              f"usable buckets cc0={cov['cc0']} pd_self={cov['pd_self']} "
              f"cc_by={cov['cc_by']} sa={cov['cc_by_sa']} "
              f"inat={cov['inat_imports']}")

    # Multi-species files (§6A) and exact-sha1 dedupe (§5.1)
    multi = {pid for pid, sps in page_species.items() if len(sps) > 1}
    kept, seen_sha = [], set()
    for c in candidates:
        if c["_pageid"] in multi:
            continue
        if c["sha1"] and c["sha1"] in seen_sha:
            continue
        seen_sha.add(c["sha1"])
        kept.append(c)
    # Per-species cap
    per_sp: dict[str, int] = {}
    capped = []
    for c in kept:
        n = per_sp.get(c["species"], 0)
        if n >= args.cap:
            continue
        per_sp[c["species"]] = n + 1
        capped.append(c)
    for sp, cov in coverage.items():
        cov["after_dedupe"] = per_sp.get(sp, 0)

    os.makedirs(os.path.join(ROOT, "data"), exist_ok=True)
    with open(os.path.join(ROOT, "data", "commons_coverage.csv"),
              "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=COVERAGE_COLS)
        w.writeheader()
        w.writerows(coverage.values())
    with open(os.path.join(ROOT, "data", "commons_categories.csv"),
              "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["species", "category", "depth", "decision"])
        w.writerows(cat_log)
    if args.count_only:
        print("count-only: coverage written, no manifest/thumbs")
        return 0

    with open(os.path.join(ROOT, "data", "commons_manifest.csv"),
              "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=MANIFEST_COLS,
                           extrasaction="ignore")
        w.writeheader()
        w.writerows(capped)
    print(f"manifest: {len(capped)} rows "
          f"({len(candidates)} candidates, {len(multi)} multi-species "
          f"pageids dropped)")

    if not args.no_thumbs:
        download_thumbs(capped)
        write_contact_sheets(capped)
    return 0


def download_thumbs(rows: list[dict]) -> None:
    thumb_dir = os.path.join(ROOT, "data", "commons_thumbs")
    os.makedirs(thumb_dir, exist_ok=True)
    done = skipped = failed = 0
    for r in rows:
        path = os.path.join(thumb_dir, r["photo_id"] + ".jpg")
        if os.path.exists(path) and os.path.getsize(path) > 0:
            skipped += 1
            continue
        req = urllib.request.Request(r["thumb_url"],
                                     headers={"User-Agent": UA})
        try:
            with urllib.request.urlopen(req, timeout=60) as resp, \
                    open(path, "wb") as f:
                f.write(resp.read())
            done += 1
        except Exception as e:  # noqa: BLE001 - report and continue
            failed += 1
            print(f"  thumb failed {r['photo_id']}: {e}", file=sys.stderr)
        time.sleep(0.1)
    print(f"thumbs: {done} downloaded, {skipped} cached, {failed} failed")


def write_contact_sheets(rows: list[dict]) -> None:
    review_dir = os.path.join(ROOT, "review")
    os.makedirs(review_dir, exist_ok=True)
    by_sp: dict[str, list[dict]] = {}
    for r in rows:
        by_sp.setdefault(r["species"], []).append(r)
    index = ["<!doctype html><meta charset=utf-8>"
             "<title>Commons review</title>"
             "<h1>Commons label review</h1><ul>"]
    for sp, rs in sorted(by_sp.items()):
        slug = sp.lower().replace(" ", "_")
        index.append(f'<li><a href="commons_{slug}.html">{sp}</a> '
                     f'({len(rs)})</li>')
        cards = []
        for r in rs:
            cards.append(f"""
<div class="card" data-title="{html.escape(r['file_title'], quote=True)}">
 <img loading="lazy" src="../data/commons_thumbs/{r['photo_id']}.jpg">
 <div class="meta"><a href="{html.escape(r['file_page_url'])}">
  {html.escape(r['file_title'])}</a><br>
  {html.escape(r['license_short_name'])} · {html.escape(r['artist'])}
  <br>decision: <b class="dec">{r['review_decision']}</b></div>
 <div class="btns">
  <button onclick="setDec(this,'keep')">Keep</button>
  <button onclick="setDec(this,'drop')">Drop</button>
  <button onclick="relabel(this)">Relabel</button>
 </div></div>""")
        page = f"""<!doctype html><meta charset=utf-8>
<title>{sp} — Commons review</title>
<style>body{{font-family:system-ui;margin:16px}}
.grid{{display:grid;grid-template-columns:repeat(auto-fill,minmax(240px,1fr));gap:12px}}
.card{{border:1px solid #ccc;border-radius:8px;padding:8px}}
.card img{{width:100%;height:200px;object-fit:cover}}
.meta{{font-size:12px;word-break:break-word;margin:6px 0}}
button{{margin-right:6px;padding:6px 10px}}</style>
<h1>{sp} ({len(rs)} images)</h1>
<p>Keep / drop / relabel each image, then export. Unsure in a confusion
group = drop.</p>
<button onclick="exportCsv()">Export commons_review.csv</button>
<div class="grid">{''.join(cards)}</div>
<script>
const decisions={{}};
function setDec(btn,dec){{const c=btn.closest('.card');
 decisions[c.dataset.title]={{decision:dec,new_label:''}};
 c.querySelector('.dec').textContent=dec;}}
function relabel(btn){{const c=btn.closest('.card');
 const nl=prompt('Correct species (scientific name):'); if(!nl)return;
 decisions[c.dataset.title]={{decision:'relabel',new_label:nl}};
 c.querySelector('.dec').textContent='relabel: '+nl;}}
function exportCsv(){{let csv='file_title,decision,new_label,reviewer,date\\n';
 const today=new Date().toISOString().slice(0,10);
 for(const [t,d] of Object.entries(decisions))
  csv+='"'+t.replaceAll('"','""')+'",'+d.decision+',"'+d.new_label+'",Stig,'+today+'\\n';
 const a=document.createElement('a');
 a.href=URL.createObjectURL(new Blob([csv],{{type:'text/csv'}}));
 a.download='commons_review.csv';a.click();}}
</script>"""
        with open(os.path.join(review_dir, f"commons_{slug}.html"),
                  "w") as f:
            f.write(page)
    index.append("</ul>")
    with open(os.path.join(review_dir, "index.html"), "w") as f:
        f.write("\n".join(index))
    print(f"contact sheets: {len(by_sp)} species in review/")


if __name__ == "__main__":
    sys.exit(main())
