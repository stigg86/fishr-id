#!/usr/bin/env python3
"""Tag training candidates by photo domain with zero-shot CLIP.

Domains: underwater / in_hand / on_surface / boat_deck / market_kitchen /
aquarium / not_a_photo (see fishrid/domain_prompts.py). The training notebook
uses the output to oversample angler-style photos 2-3x and to report results
separately for out-of-water test images. Design and validation protocol:
docs/03_CLIP_DOMAIN_FILTER.md.

Model: OpenCLIP ViT-L-14, laion2B-s32B-b82K weights (MIT licence on the
Hugging Face model card). Used offline as a sorting tool only; it is never
shipped and none of its weights end up in the fishr-id model.

Usage (Kaggle GPU, internet on):
    pip install -q open_clip_torch
    python scripts/clip_domain_tag.py \
        --manifest out/manifest_v1.csv --images out/images \
        --out out/domain_tags.csv

    # after hand-labelling a sample (tools/label_domains.html):
    python scripts/clip_domain_tag.py --manifest ... --images ... \
        --out out/domain_tags.csv --labels data/domain_labels.csv --probe

Outputs:
    domain_tags.csv  photo_id, p_<domain> x7, top_domain, p_angler,
                     angler_style (bool, thresholded), [probe columns]
    domain_emb.npy   L2-normalised image embeddings (float16), row order =
                     domain_tags.csv, for the linear probe / re-thresholding
"""

import argparse
import json
import os
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from fishrid.domain_prompts import ANGLER_STYLE, DOMAINS, PROMPTS  # noqa: E402

MODEL = "ViT-L-14"
PRETRAINED = "laion2b_s32b_b82k"


def load_model(device):
    import open_clip
    import torch
    model, _, preprocess = open_clip.create_model_and_transforms(
        MODEL, pretrained=PRETRAINED, device=device)
    model.eval()
    tok = open_clip.get_tokenizer(MODEL)
    with torch.no_grad():
        class_emb = []
        for d in DOMAINS:
            t = model.encode_text(tok(PROMPTS[d]).to(device)).float()
            t = t / t.norm(dim=-1, keepdim=True)
            m = t.mean(0)
            class_emb.append(m / m.norm())
        text = torch.stack(class_emb)  # [7, D]
    return model, preprocess, text


def embed_images(paths, model, preprocess, device, batch=64):
    import torch
    from PIL import Image
    feats = []
    for s in range(0, len(paths), batch):
        ims = []
        for p in paths[s:s + batch]:
            try:
                ims.append(preprocess(Image.open(p).convert("RGB")))
            except Exception:  # noqa: BLE001
                ims.append(preprocess(Image.new("RGB", (224, 224))))
        x = torch.stack(ims).to(device)
        with torch.no_grad(), torch.autocast(device_type=device,
                                             enabled=device == "cuda"):
            f = model.encode_image(x).float()
        feats.append((f / f.norm(dim=-1, keepdim=True)).cpu().numpy())
        if (s // batch) % 20 == 0:
            print(f"  {s + len(ims):,}/{len(paths):,}", flush=True)
    return np.concatenate(feats)


def zero_shot(emb, text, logit_scale=100.0):
    logits = logit_scale * emb @ text.T
    logits -= logits.max(1, keepdims=True)
    p = np.exp(logits)
    return p / p.sum(1, keepdims=True)


def summarise(df, probs, prefix="p_"):
    for i, d in enumerate(DOMAINS):
        df[f"{prefix}{d}"] = probs[:, i].round(4)
    df[f"{prefix}top"] = [DOMAINS[i] for i in probs.argmax(1)]
    ang = [DOMAINS.index(d) for d in ANGLER_STYLE]
    df[f"{prefix}angler"] = probs[:, ang].sum(1).round(4)
    return df


def fit_probe(emb, df, labels_csv):
    """Logistic-regression probe on CLIP embeddings, 5-fold CV report."""
    from sklearn.linear_model import LogisticRegression
    from sklearn.metrics import classification_report
    from sklearn.model_selection import cross_val_predict
    lab = pd.read_csv(labels_csv, dtype=str)
    lab = lab[lab["domain"].isin(DOMAINS)]
    pos = {p: i for i, p in enumerate(df["photo_id"].astype(str))}
    lab = lab[lab["photo_id"].isin(pos)]
    X = emb[[pos[p] for p in lab["photo_id"]]].astype(np.float32)
    y = np.array([DOMAINS.index(d) for d in lab["domain"]])
    clf = LogisticRegression(C=2.0, max_iter=2000, class_weight="balanced")
    cv = cross_val_predict(clf, X, y, cv=5)
    present = sorted(set(y))
    print(classification_report(y, cv, labels=present,
                                target_names=[DOMAINS[i] for i in present],
                                zero_division=0))
    clf.fit(X, y)
    full = np.zeros((len(emb), len(DOMAINS)))
    full[:, clf.classes_] = clf.predict_proba(emb.astype(np.float32))
    return full


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--manifest", required=True)
    ap.add_argument("--images", required=True,
                    help="directory with {photo_id}.jpg")
    ap.add_argument("--out", required=True)
    ap.add_argument("--angler-threshold", type=float, default=0.5,
                    help="p_angler >= this -> angler_style (set from the "
                         "validation sample, see docs/03)")
    ap.add_argument("--labels", help="hand-labelled CSV photo_id,domain")
    ap.add_argument("--probe", action="store_true",
                    help="fit a linear probe on --labels and use it")
    ap.add_argument("--batch", type=int, default=64)
    args = ap.parse_args()

    import torch
    device = "cuda" if torch.cuda.is_available() else "cpu"
    man = pd.read_csv(args.manifest, dtype=str)
    paths = [os.path.join(args.images, f"{p}.jpg") for p in man["photo_id"]]
    ok = [os.path.exists(p) for p in paths]
    man = man[ok].reset_index(drop=True)
    paths = [p for p, k in zip(paths, ok) if k]
    print(f"{len(paths):,} images, device={device}, model={MODEL}/"
          f"{PRETRAINED}")

    model, preprocess, text = load_model(device)
    emb_path = (os.path.splitext(args.out)[0].replace("_tags", "_emb")
                + ".npy")
    emb = None
    if os.path.exists(emb_path) and os.path.exists(args.out):
        old = pd.read_csv(args.out, dtype=str)
        if list(old["photo_id"]) == list(man["photo_id"].astype(str)):
            emb = np.load(emb_path).astype(np.float32)
            print(f"reusing embeddings from {emb_path}")
    if emb is None:
        emb = embed_images(paths, model, preprocess, device, args.batch)
    zs = zero_shot(emb, text.cpu().numpy())
    df = summarise(man[["photo_id", "label"]].copy(), zs)
    used = "p_"
    if args.probe:
        if not args.labels:
            sys.exit("--probe needs --labels")
        pr = fit_probe(emb, df, args.labels)
        df = summarise(df, pr, prefix="probe_")
        used = "probe_"
    df["angler_style"] = df[f"{used}angler"] >= args.angler_threshold
    df["drop_not_photo"] = df[f"{used}not_a_photo"] >= 0.8
    df.to_csv(args.out, index=False)
    np.save(emb_path, emb.astype(np.float16))
    summary = (df.groupby("label")[f"{used}top"].value_counts()
               .unstack(fill_value=0))
    print(summary.to_string())
    print(json.dumps({"angler_style_fraction":
                      float(df["angler_style"].mean()),
                      "flagged_not_photo": int(df["drop_not_photo"].sum()),
                      "scores_from": used}, indent=1))


if __name__ == "__main__":
    main()
