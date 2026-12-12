"""Image download, resizing, perceptual hashing and near-duplicate search.

The preprocessing contract shared by training, evaluation and the app is
defined here (``pad_to_square`` + resize) and written to ``preprocess.json``
on export, so the JavaScript side can copy it exactly.
"""

from __future__ import annotations

import concurrent.futures as cf
import os
import time
import urllib.request

import cv2
import numpy as np
import pandas as pd

USER_AGENT = "fishr-id (github.com/stigg86/fishr-id)"

# ---- Preprocessing contract (app must match) -----------------------------
PAD_VALUE = 114          # grey padding, RGB (114,114,114)
INPUT_SIZE = 224         # model input, square
STORE_LONG_SIDE = 384    # images are stored at this long side for training

PREPROCESS_CONTRACT = {
    "steps": [
        "decode image to RGB uint8 (apply EXIF orientation first)",
        f"pad to a square canvas filled with RGB({PAD_VALUE},{PAD_VALUE},"
        f"{PAD_VALUE}), image centred",
        f"resize square to {INPUT_SIZE}x{INPUT_SIZE} (bilinear, antialiased)",
        "convert to float32 in range 0..255, shape [1,224,224,3], NHWC",
        "do NOT normalise: the model contains its own rescaling",
    ],
    "pad_value": PAD_VALUE,
    "input_size": INPUT_SIZE,
    "input_range": [0, 255],
    "channel_order": "RGB",
    "output": "probabilities (softmax with temperature already applied)",
}


def pad_to_square(img: np.ndarray, value: int = PAD_VALUE) -> np.ndarray:
    h, w = img.shape[:2]
    s = max(h, w)
    top, left = (s - h) // 2, (s - w) // 2
    return cv2.copyMakeBorder(img, top, s - h - top, left, s - w - left,
                              cv2.BORDER_CONSTANT, value=(value,) * 3)


def resize_long_side(img: np.ndarray, long_side: int) -> np.ndarray:
    h, w = img.shape[:2]
    scale = long_side / max(h, w)
    if scale >= 1:
        return img
    return cv2.resize(img, (round(w * scale), round(h * scale)),
                      interpolation=cv2.INTER_AREA)


def preprocess_for_model(img_rgb: np.ndarray) -> np.ndarray:
    """Reference implementation of the contract -> uint8 [224,224,3]."""
    sq = pad_to_square(img_rgb)
    return cv2.resize(sq, (INPUT_SIZE, INPUT_SIZE),
                      interpolation=cv2.INTER_AREA)


def read_rgb(path: str) -> np.ndarray | None:
    # IMREAD_COLOR applies EXIF orientation by default in OpenCV >= 3.1.
    img = cv2.imread(path, cv2.IMREAD_COLOR)
    return None if img is None else cv2.cvtColor(img, cv2.COLOR_BGR2RGB)


# ---- Download --------------------------------------------------------------

def _fetch(url: str, timeout=30, retries=3) -> bytes | None:
    for attempt in range(retries):
        try:
            req = urllib.request.Request(url, headers={"User-Agent":
                                                       USER_AGENT})
            with urllib.request.urlopen(req, timeout=timeout) as r:
                return r.read()
        except Exception:  # noqa: BLE001 - network errors of all kinds
            time.sleep(1.5 * (attempt + 1))
    return None


def _download_one(photo_id, url, out_dir, long_side):
    path = os.path.join(out_dir, f"{photo_id}.jpg")
    if os.path.exists(path) and os.path.getsize(path) > 0:
        return photo_id, "cached"
    data = _fetch(url)
    if data is None:
        return photo_id, "failed"
    arr = cv2.imdecode(np.frombuffer(data, np.uint8), cv2.IMREAD_COLOR)
    if arr is None or min(arr.shape[:2]) < 64:
        return photo_id, "bad_image"
    arr = resize_long_side(arr, long_side)
    cv2.imwrite(path, arr, [cv2.IMWRITE_JPEG_QUALITY, 92])
    return photo_id, "ok"


def download_images(manifest: pd.DataFrame, out_dir: str,
                    long_side=STORE_LONG_SIDE, workers=32) -> pd.Series:
    """Download manifest images to out_dir/{photo_id}.jpg; return status."""
    os.makedirs(out_dir, exist_ok=True)
    status, t0 = {}, time.time()
    jobs = list(zip(manifest["photo_id"], manifest["image_url"]))
    with cf.ThreadPoolExecutor(workers) as ex:
        futs = [ex.submit(_download_one, p, u, out_dir, long_side)
                for p, u in jobs]
        for i, f in enumerate(cf.as_completed(futs), 1):
            pid, st = f.result()
            status[pid] = st
            if i % 2000 == 0:
                print(f"  {i:,}/{len(jobs):,} images "
                      f"({time.time() - t0:,.0f}s)", flush=True)
    s = pd.Series(status, name="download_status")
    print(s.value_counts().to_string(), flush=True)
    return s


# ---- Perceptual hash and near-duplicates ------------------------------------

def phash(img: np.ndarray) -> np.uint64:
    """64-bit DCT perceptual hash (same idea as imagehash.phash)."""
    g = img if img.ndim == 2 else cv2.cvtColor(img, cv2.COLOR_RGB2GRAY)
    g = cv2.resize(g, (32, 32), interpolation=cv2.INTER_AREA)
    d = cv2.dct(g.astype(np.float32))[:8, :8]
    med = np.median(d.flatten()[1:])
    bits = (d.flatten() > med).astype(np.uint8)
    return np.uint64(int("".join(map(str, bits)), 2))


def phash_file(path: str) -> np.uint64 | None:
    img = cv2.imread(path, cv2.IMREAD_GRAYSCALE)
    return None if img is None else phash(img)


def _popcount64(x: np.ndarray) -> np.ndarray:
    if hasattr(np, "bitwise_count"):
        return np.bitwise_count(x)
    b = x.view(np.uint8).reshape(*x.shape, 8)
    lut = np.array([bin(i).count("1") for i in range(256)], np.uint8)
    return lut[b].sum(-1)


def near_duplicate_pairs(hashes_a: np.ndarray, hashes_b: np.ndarray | None =
                         None, max_dist: int = 6, block: int = 1024):
    """All (i, j) with Hamming(hash_a[i], hash_b[j]) <= max_dist.

    If hashes_b is None, compares a against itself and returns i < j only.
    O(n*m) in blocks; 20k x 20k takes a few seconds with NumPy >= 2.
    """
    a = np.asarray(hashes_a, dtype=np.uint64)
    same = hashes_b is None
    b = a if same else np.asarray(hashes_b, dtype=np.uint64)
    out_i, out_j = [], []
    for s in range(0, len(a), block):
        blk = a[s:s + block]
        dist = _popcount64(blk[:, None] ^ b[None, :])
        ii, jj = np.nonzero(dist <= max_dist)
        ii = ii + s
        if same:
            keep = ii < jj
            ii, jj = ii[keep], jj[keep]
        out_i.append(ii)
        out_j.append(jj)
    if not out_i:
        return np.empty(0, int), np.empty(0, int)
    return np.concatenate(out_i), np.concatenate(out_j)
