# ---
# fishr-id training notebook (Kaggle). Source of truth for
# notebooks/train_kaggle.ipynb: edit this file, then run
#     python tools/py2ipynb.py notebooks/train_kaggle.py
# Cells are separated by "# %%" lines; "# %% [markdown]" cells are prose.
# ---

# %% [markdown]
# # fishr-id: train the v1 fish ID model (Kaggle, T4 GPU, internet on)
#
# This notebook covers the whole run: **iNaturalist metadata → manifest →
# images → dedupe → domain tags → leak-free splits → MobileNetV3-Large →
# temperature scaling → honest evaluation → TF.js float16 export → parity
# cases**. Reasoning for each step: `docs/RESEARCH_NOTE.md` and
# `docs/04_TRAINING_NOTEBOOK.md`.
#
# **Before the first run**
# 1. Kaggle settings: *Accelerator* = GPU T4 (one is enough), *Internet* = on.
# 2. Optional inputs (*Add Input* → your datasets):
#    - `fishr-field-set`: **private** dataset of Stig's catch photos
#      (`images/field_0001_mero.jpg`, ...). Labels come from the repo. It is
#      only ever used for evaluation.
#    - `fishr-id-cache`: the `out/` folder of a previous run (manifest,
#      images, tags). It skips the ~1 hour metadata stream and the downloads.
# 3. **Session 1 = metadata only** (`STAGES = ["metadata"]`), then save
#    `out/` as the `fishr-id-cache` dataset. `SMOKE_TEST = True` *refuses to
#    run* without that cache, so a smoke test never starts a ~35 GB stream.
# 4. Session 2: attach the cache, `SMOKE_TEST = True` (≈10 min). That
#    exercises every stage on a few images before you spend GPU hours.
#
# **Licence rule enforced here:** only CC0 and CC-BY photos (plus reviewed
# CC0/PD/CC-BY Commons images). Every training image must have a row in
# `ATTRIBUTION_final.csv`, or the run stops before training.

# %%
# ---------------------------------------------------------------- config ---
ARCH = "mnv3l"            # "mnv3l" (MobileNetV3-Large) or "effb0" (EfficientNet-B0)
SMOKE_TEST = False        # True: 3 classes x 40 images, 1+1 epochs, full pipeline
STAGES = ["metadata", "images", "dedupe", "domains", "split", "train",
          "calibrate", "evaluate", "export"]
INCLUDE_STATUS = ("v1",)  # species_v1.csv statuses that become classes
INCLUDE_OTHER = True      # add the "other fish" class
SEED = 42

# sampling caps (see fishrid.metadata.build_manifest)
CAPS = dict(photos_per_obs=2, cap_per_class=1000, other_cap_per_species=25,
            other_cap_total=1200, seed=SEED)

# domain oversampling: weight for photos CLIP tags as angler-style
ANGLER_WEIGHT = 2.5
DROP_NOT_PHOTO = False    # only set True after docs/03 validation passes

# training
BATCH = 64
HEAD_EPOCHS, HEAD_LR = 6, 1e-3
FT_EPOCHS, FT_LR = 25, 1e-4
UNFREEZE_FRACTION = 0.5
CLASS_BALANCE_ALPHA = 0.5   # 1 = natural frequencies, 0 = uniform classes
PATIENCE = 5
ABSTAIN_TARGET_ACC = 0.90   # chosen on val_cal; the app says "not sure" below it
TFJS_VERSION = "4.22.0"     # converter pin; parity/package.json pins the same runtime

REPO_URL = "https://github.com/stigg86/fishr-id"
WORK = "/kaggle/working"
REPO_DIR = f"{WORK}/fishr-id"
OUT = f"{WORK}/out"
IMG_DIR = f"{OUT}/images"
CACHE_IN = "/kaggle/input/fishr-id-cache"
FIELD_IN = "/kaggle/input/fishr-field-set"

# %%
import os, subprocess, sys, json, shutil, time
if not os.path.exists(REPO_DIR):
    subprocess.run(["git", "clone", "--depth", "1", REPO_URL, REPO_DIR],
                   check=True)
sys.path.insert(0, REPO_DIR)
os.makedirs(OUT, exist_ok=True)

# Reuse a previous run's outputs if attached (manifest, images, tags).
if os.path.isdir(CACHE_IN):
    for name in os.listdir(CACHE_IN):
        src, dst = f"{CACHE_IN}/{name}", f"{OUT}/{name}"
        if not os.path.exists(dst):
            (shutil.copytree if os.path.isdir(src) else shutil.copy)(src, dst)
    print("cache restored:", sorted(os.listdir(OUT)))

import numpy as np
import pandas as pd
import tensorflow as tf
import keras
print("TF", tf.__version__, "| Keras", keras.__version__,
      "| GPUs", tf.config.list_physical_devices("GPU"))
keras.utils.set_random_seed(SEED)

from fishrid import metadata, images, splits, calib, metrics
from fishrid import tfmodel as tfm
from fishrid.domain_prompts import ANGLER_STYLE

def stage(name):
    on = name in STAGES
    print(f"\n=== {name}: {'RUN' if on else 'skip'} ===")
    return on

# %% [markdown]
# ## 1 · Metadata → manifest (streams ~35 GB, roughly an hour; cached afterwards)
#
# It streams `taxa`, `observations` (13.9 GB gz) and `photos` (21.5 GB gz)
# straight from the public bucket and keeps only research-grade
# observations of our taxa with CC0/CC-BY photos. Nothing big is written to
# disk. When it finishes, **Save Version** and turn `out/` into the
# `fishr-id-cache` dataset so later runs skip this.

# %%
MANIFEST = f"{OUT}/manifest_v1.csv"
if SMOKE_TEST and not os.path.exists(MANIFEST):
    raise RuntimeError(
        "SMOKE_TEST needs a cached manifest (attach fishr-id-cache). Run a "
        "metadata-only session first: STAGES=['metadata'], SMOKE_TEST=False.")
if stage("metadata") and not os.path.exists(MANIFEST):
    for t in ("taxa", "observations", "photos", "observers"):
        print(f"  {t}.csv.gz: {metadata.table_size_gb(t):.1f} GB")
    t0 = time.time()
    manifest, attribution, coverage = metadata.run(
        f"{REPO_DIR}/data/species_v1.csv", OUT, include_status=INCLUDE_STATUS,
        include_other=INCLUDE_OTHER, **CAPS)
    print(f"metadata stage: {(time.time()-t0)/60:.0f} min")
manifest = pd.read_csv(MANIFEST, dtype=str)
manifest["macaronesia"] = manifest["macaronesia"].map({"True": True, "False": False})
print(pd.read_csv(f"{OUT}/coverage_manifest.csv").to_string(index=False))

# Optional reviewed Wikimedia Commons images (docs/01). Train split only.
COMMONS = f"{REPO_DIR}/data/commons_manifest.csv"
if os.path.exists(COMMONS):
    cm_ = pd.read_csv(COMMONS, dtype=str)
    cm_ = cm_[(cm_["review_decision"] == "keep")
              & cm_["license_bucket"].isin(["cc0", "pd_self", "cc_by"])]
    cm_ = cm_[cm_["label"].isin(manifest["label"].unique())]
    cm_ = cm_.assign(license=cm_["license_bucket"], image_url=cm_["thumb_url"],
                     macaronesia=False, position="0")
    manifest = pd.concat([manifest, cm_[[c for c in manifest.columns
                                         if c in cm_.columns]]],
                         ignore_index=True)
    print(f"+ {len(cm_)} reviewed Commons images (train only)")
manifest["source"] = manifest["source"].fillna("inat")

if SMOKE_TEST:
    keep = manifest["label"].value_counts().index[:3]
    manifest = (manifest[manifest["label"].isin(keep)]
                .groupby("label").head(40).reset_index(drop=True))
    HEAD_EPOCHS, FT_EPOCHS = 1, 1
    print("SMOKE TEST:", manifest["label"].value_counts().to_dict())

# %% [markdown]
# ## 2 · Images (about 17k × ~60 KB at 384 px long side, a few minutes)

# %%
if stage("images"):
    status = images.download_images(manifest, IMG_DIR)
    manifest = manifest[manifest["photo_id"].map(status).isin(["ok", "cached"])]
manifest["path"] = IMG_DIR + "/" + manifest["photo_id"] + ".jpg"
manifest = manifest[manifest["path"].map(os.path.exists)].reset_index(drop=True)
print(f"{len(manifest):,} images on disk")

# %% [markdown]
# ## 3 · Near-duplicate removal + field-set leakage check
#
# pHash with Hamming ≤ 6 catches re-uploads, crops and resaves. Within a
# cluster we keep one image, preferring CC0 and then the first photo of the
# observation. **If a cluster carries two different labels, every image in it
# is dropped**, because that's label noise. The field set is then checked
# against *all* training candidates, so a catch photo that Stig also posted
# to iNaturalist can't leak in.

# %%
FIELD_LABELS = f"{REPO_DIR}/eval/field_set/labels.csv"
field = pd.DataFrame()
if os.path.isdir(f"{FIELD_IN}/images") and os.path.exists(FIELD_LABELS):
    from PIL import Image, ImageOps
    field = pd.read_csv(FIELD_LABELS, dtype=str)
    src = f"{FIELD_IN}/images/" + field["filename"]
    field = field[src.map(os.path.exists)].reset_index(drop=True)
    # Phone photos carry EXIF rotation that tf.io.decode_jpeg ignores:
    # bake orientation in (browsers apply it automatically in the app).
    FIELD_DIR = "/tmp/field_oriented"   # NOT under out/: private photos never
                                        # end up in saved outputs or the cache
    os.makedirs(FIELD_DIR, exist_ok=True)
    paths = []
    for fn in field["filename"]:
        dst = f"{FIELD_DIR}/{os.path.splitext(fn)[0]}.jpg"
        if not os.path.exists(dst):
            im = ImageOps.exif_transpose(Image.open(f"{FIELD_IN}/images/{fn}")).convert("RGB")
            im.thumbnail((images.STORE_LONG_SIDE, images.STORE_LONG_SIDE))
            im.save(dst, quality=92)
        paths.append(dst)
    field["path"] = paths
print(f"field set: {len(field)} photos attached")

if stage("dedupe"):
    hl = [images.phash_file(p) for p in manifest["path"]]
    unreadable = np.array([x is None for x in hl])
    if unreadable.any():   # never let failed reads share a fake hash
        print(f"  dropping {int(unreadable.sum())} unreadable images")
        manifest = manifest[~unreadable].reset_index(drop=True)
        hl = [x for x in hl if x is not None]
    h = np.array(hl, dtype=np.uint64)
    di, dj = images.near_duplicate_pairs(h, max_dist=6)
    print(f"  near-duplicate pairs: {len(di):,}")
    uf = splits.UnionFind(len(manifest))
    for a, b in zip(di, dj):
        uf.union(int(a), int(b))
    comp = uf.labels()
    lab_per_comp = pd.Series(manifest["label"].values).groupby(comp).nunique()
    conflict = np.isin(comp, lab_per_comp[lab_per_comp > 1].index)
    prio = (manifest["license"] != "CC0").astype(int) * 10 + \
        pd.to_numeric(manifest["position"], errors="coerce").fillna(9)
    keep = splits.drop_duplicates_keep_one(len(manifest), di, dj, prio.values)
    keep &= ~conflict
    print(f"  dropped {int((~keep).sum()):,} images "
          f"({int(conflict.sum())} in label-conflict clusters)")
    manifest = manifest[keep].reset_index(drop=True)
    manifest["phash"] = h[keep].astype(str)

    if len(field):
        fhl = [images.phash_file(p) for p in field["path"]]
        if any(x is None for x in fhl):
            raise RuntimeError("unreadable field-set photo: "
                               f"{list(field['filename'][[x is None for x in fhl]])}")
        fh = np.array(fhl, dtype=np.uint64)
        fi, fj = images.near_duplicate_pairs(fh, h, max_dist=8)
        if len(fi):
            leaks = pd.DataFrame({"field": field["filename"].values[fi]})
            raise RuntimeError(f"FIELD-SET LEAK: {len(fi)} field photos match "
                               f"training candidates:\n{leaks}")
        print("  field-set leakage check: clean")

# %% [markdown]
# ## 4 · Domain tags (CLIP zero-shot; see docs/03)
#
# The tagger's output drives two things: angler-style photos get
# `ANGLER_WEIGHT`× oversampling, and the iNat test set is also reported for
# out-of-water images only. Before trusting the tags, label `domain_sample.csv`
# with `tools/label_domains.html` and check the numbers in docs/03.

# %%
TAGS = f"{OUT}/domain_tags.csv"
if stage("domains") and not os.path.exists(TAGS):
    subprocess.run([sys.executable, "-m", "pip", "install", "-q",
                    "open_clip_torch"], check=True)
    manifest.to_csv(f"{OUT}/manifest_dedup.csv", index=False)
    subprocess.run([sys.executable, f"{REPO_DIR}/scripts/clip_domain_tag.py",
                    "--manifest", f"{OUT}/manifest_dedup.csv",
                    "--images", IMG_DIR, "--out", TAGS], check=True)

if os.path.exists(TAGS):
    tags = pd.read_csv(TAGS, dtype={"photo_id": str})
    manifest = manifest.merge(tags[["photo_id", "p_top", "p_angler",
                                    "angler_style", "drop_not_photo"]],
                              on="photo_id", how="left")
    manifest["angler_style"] = manifest["angler_style"].fillna(False).astype(bool)
    if DROP_NOT_PHOTO:
        manifest = manifest[~manifest["drop_not_photo"].fillna(False).astype(bool)]
    # 600-image validation sample: 300 random + 300 spread over p_angler deciles
    if not os.path.exists(f"{OUT}/domain_sample.csv") and len(manifest) > 600:
        rnd = manifest.sample(300, random_state=SEED)
        rest = manifest.drop(rnd.index)
        rest = rest.assign(dec=pd.qcut(rest["p_angler"].rank(method="first"),
                                       10, labels=False))
        strat = rest.groupby("dec").sample(n=30, random_state=SEED)
        sample = pd.concat([rnd.assign(sampling="random"),
                            strat.assign(sampling="decile")])
        sample[["photo_id", "label", "sampling", "p_top", "p_angler",
                "image_url"]].sample(frac=1, random_state=SEED).to_csv(
            f"{OUT}/domain_sample.csv", index=False)
    print(manifest.groupby("label")["angler_style"].mean().round(2).to_string())
else:
    manifest["angler_style"] = False
    print("no domain tags: no oversampling, no out-of-water test subset")

# %% [markdown]
# ## 5 · Leak-free splits (photographer + near-duplicate groups)

# %%
SPLITS = f"{OUT}/splits_v1.csv"
if stage("split"):
    # Group by photographer AND by looser visual similarity (Hamming <= 10)
    # across photographers, so near-identical shots can't straddle splits.
    gi, gj = [], []
    if "phash" in manifest:
        hh = np.array([np.uint64(int(s)) for s in manifest["phash"]], dtype=np.uint64)
        gi, gj = images.near_duplicate_pairs(hh, max_dist=10)
        print(f"  similarity links for grouping: {len(gi):,}")
    groups = splits.leakage_groups(manifest["observer_id"].values, gi, gj)
    manifest["group"] = groups
    manifest["split"] = splits.assign_splits(manifest["label"].values, groups,
                                             test_frac=0.15, val_frac=0.15,
                                             seed=SEED)
    # Non-iNat images (Commons) are train-only: a group with no iNat member
    # goes to train; a Commons image grouped with iNat val/test is dropped.
    ext = manifest["source"] != "inat"
    if ext.any():
        inat_split = (manifest[~ext].groupby("group")["split"].first())
        drop = ext & manifest["group"].map(inat_split).isin(["val", "test"])
        manifest.loc[ext & ~drop, "split"] = "train"
        print(f"  external images: {int((ext & ~drop).sum())} train, "
              f"{int(drop.sum())} dropped (grouped with iNat val/test)")
        manifest = manifest[~drop].reset_index(drop=True)
    # Val does two jobs, so halve it by group: val_stop picks the checkpoint,
    # val_cal fits temperature + abstain threshold. Neither is test data.
    manifest["split"] = splits.halve_val(manifest["split"].values,
                                         manifest["group"].values,
                                         manifest["label"].values, seed=SEED)
    rep = splits.split_report(manifest)
    print(rep.to_string())
    cols = ["photo_id", "label", "observer_id", "group", "split"] + \
        (["phash"] if "phash" in manifest else [])
    manifest[cols].to_csv(SPLITS, index=False)
    small = rep[rep["test"] < 20]
    if len(small):
        print("\nWARNING: <20 test images for:", list(small.index),
              "-> wide confidence intervals; say so on the model card.")
else:  # reuse the frozen split; new rows -> train unless they'd leak
    frozen = pd.read_csv(SPLITS, dtype={"photo_id": str, "observer_id": str,
                                        "phash": str})
    has_h = "phash" in manifest and "phash" in frozen
    manifest, rep = splits.extend_frozen_split(
        manifest, frozen,
        hashes=[np.uint64(int(s)) for s in manifest["phash"]] if has_h else None,
        frozen_hashes=[np.uint64(int(s)) for s in frozen["phash"]] if has_h else None)
    print("frozen split reused:", rep)

# Every image that will be trained on must have an attribution row.
from fishrid import attribution as attr
att_tables = [attr.inat_rows(pd.read_csv(f"{OUT}/ATTRIBUTION.csv", dtype=str))]
if os.path.exists(COMMONS):
    att_tables.append(attr.commons_rows(cm_))
final_att = attr.final_attribution(manifest["photo_id"], *att_tables)
final_att.to_csv(f"{OUT}/ATTRIBUTION_final.csv", index=False)
print(f"attribution: {len(final_att):,} rows ->",
      final_att["source"].value_counts().to_dict())

CLASS_NAMES = sorted(c for c in manifest["label"].unique()
                     if c != metadata.OTHER_LABEL)
if (manifest["label"] == metadata.OTHER_LABEL).any():
    CLASS_NAMES.append(metadata.OTHER_LABEL)
OTHER_IDX = (CLASS_NAMES.index(metadata.OTHER_LABEL)
             if metadata.OTHER_LABEL in CLASS_NAMES else None)
cidx = {c: i for i, c in enumerate(CLASS_NAMES)}
manifest["y"] = manifest["label"].map(cidx)
tr = manifest[manifest["split"] == "train"]
va = manifest[manifest["split"] == "val_stop"]   # early stopping / checkpoint
vc = manifest[manifest["split"] == "val_cal"]    # temperature + abstain
if len(vc) == 0:                                 # tiny smoke runs only
    vc = va
te = manifest[manifest["split"] == "test"]
print(len(CLASS_NAMES), "classes |", len(tr), "train", len(va), "val_stop",
      len(vc), "val_cal", len(te), "test")

# %% [markdown]
# ## 6 · Datasets + augmentation smoke check

# %%
weights = np.where(tr["angler_style"].values, ANGLER_WEIGHT, 1.0)
train_ds, steps = tfm.balanced_train_dataset(
    tr["path"].values, tr["y"].values, len(CLASS_NAMES), BATCH,
    alpha=CLASS_BALANCE_ALPHA, seed=SEED, repeat_weights=weights)
val_ds = tfm.eval_dataset(va["path"].values, va["y"].values, len(CLASS_NAMES), BATCH)
test_ds = tfm.eval_dataset(te["path"].values, te["y"].values, len(CLASS_NAMES), BATCH)

xb, yb = next(iter(train_ds))
print("batch", xb.shape, xb.dtype, "range", float(tf.reduce_min(xb)),
      float(tf.reduce_max(xb)))
import matplotlib.pyplot as plt
fig, axs = plt.subplots(2, 8, figsize=(16, 4.5))
for ax, im, y in zip(axs.flat, xb[:16].numpy(), yb[:16].numpy()):
    ax.imshow(im.astype("uint8")); ax.set_title(CLASS_NAMES[y.argmax()][:18], fontsize=7)
    ax.axis("off")
plt.tight_layout(); plt.savefig(f"{OUT}/augment_examples.png", dpi=80); plt.show()

# %% [markdown]
# ## 7 · Train: head only, then fine-tune the top of the backbone

# %%
BEST = f"{OUT}/best_{ARCH}.keras"
if stage("train"):
    model, base = tfm.build_model(ARCH, len(CLASS_NAMES))
    base.trainable = False
    tfm.compile_model(model, HEAD_LR)
    model.fit(train_ds, steps_per_epoch=steps, epochs=HEAD_EPOCHS,
              validation_data=val_ds, verbose=2)
    # Head-only model is the fallback checkpoint: fine-tuning must beat it
    # on val_stop macro-F1 to replace it (and a crash mid-fine-tune still
    # leaves a usable BEST on disk).
    from sklearn.metrics import f1_score
    head_f1 = float(f1_score(va["y"].values,
                             model.predict(val_ds, verbose=0).argmax(1),
                             average="macro", zero_division=0))
    model.save(BEST)
    print(f"head-only val_stop macro-F1 = {head_f1:.4f} (saved as fallback)")

    n_tr = tfm.set_finetune(base, UNFREEZE_FRACTION)
    print(f"fine-tuning {n_tr:,} backbone params")
    total = steps * FT_EPOCHS
    tfm.compile_model(model, tfm.cosine_with_warmup(FT_LR, total, steps))
    cbs = [tfm.MacroF1Callback(val_ds, va["y"].values),
           keras.callbacks.ModelCheckpoint(BEST, monitor="val_macro_f1",
                                           mode="max", save_best_only=True,
                                           initial_value_threshold=head_f1),
           keras.callbacks.EarlyStopping(monitor="val_macro_f1", mode="max",
                                         patience=PATIENCE,
                                         restore_best_weights=True),
           keras.callbacks.CSVLogger(f"{OUT}/train_log_{ARCH}.csv")]
    t0 = time.time()
    model.fit(train_ds, steps_per_epoch=steps, epochs=FT_EPOCHS,
              validation_data=val_ds, callbacks=cbs, verbose=2)
    print(f"fine-tune: {(time.time()-t0)/60:.1f} min")
model = keras.models.load_model(BEST)

# %% [markdown]
# ## 8 · Temperature scaling + abstain threshold (`val_cal` only)
#
# `val_cal` is a separate half of validation from the `val_stop` half that
# chose the checkpoint, so the same images don't both select and calibrate
# the model. (Smoke runs with too few groups fall back to `val_stop`.)

# %%
cal_ds = tfm.eval_dataset(vc["path"].values, vc["y"].values, len(CLASS_NAMES), BATCH)
val_logits = tfm.predict_logits(model, cal_ds)
yv = vc["y"].values
T = calib.fit_temperature(val_logits, yv)
pv = calib.probs_from_logits(val_logits, T)
thr = calib.choose_abstain_threshold(pv, yv, ABSTAIN_TARGET_ACC, OTHER_IDX)
print(f"temperature T={T:.3f} | ECE before "
      f"{calib.expected_calibration_error(calib.probs_from_logits(val_logits), yv):.3f}"
      f" after {calib.expected_calibration_error(pv, yv):.3f}")
print("abstain:", thr)

# %% [markdown]
# ## 9 · Evaluation: iNat held-out, iNat out-of-water, **field set**
#
# The field set is the headline number. Field photos of species outside the
# class list count as correct only if the model says "other fish".

# %%
def eval_frame(df, name):
    if len(df) == 0:
        print(f"{name}: no images"); return None
    ds = tfm.eval_dataset(df["path"].values, df["y"].values, len(CLASS_NAMES), BATCH)
    p = calib.probs_from_logits(tfm.predict_logits(model, ds), T)
    r = metrics.evaluate(p, df["y"].values, CLASS_NAMES, thr["threshold"], OTHER_IDX)
    r["top_confusions"] = metrics.top_confusions(r)
    print(f"{name:28s} n={r['n']:5d} top1={r['top1']:.3f} "
          f"[{r['top1_ci95'][0]:.3f}-{r['top1_ci95'][1]:.3f}] top3={r['top3']:.3f} "
          f"macroF1={r['macro_f1']:.3f} ECE={r['ece']:.3f}")
    return r

results = {"arch": ARCH, "temperature": T, "abstain": thr,
           "classes": CLASS_NAMES, "seed": SEED, "smoke_test": SMOKE_TEST,
           "train_images": int(len(tr)), "val_stop_images": int(len(va)),
           "val_cal_images": int(len(vc))}
if stage("evaluate"):
    results["inat_test_all"] = eval_frame(te, "iNat test (all)")
    results["inat_test_out_of_water"] = eval_frame(
        te[te["angler_style"]], "iNat test (out-of-water)")
    if len(field):
        f = field.copy()
        f["label"] = f["species_scientific"].where(
            f["species_scientific"].isin(CLASS_NAMES), metadata.OTHER_LABEL)
        f = f[f["label"].isin(CLASS_NAMES)]
        f["y"] = f["label"].map(cidx)
        results["field_set"] = eval_frame(f, "FIELD SET (headline)")
    with open(f"{OUT}/eval_results_{ARCH}.json", "w") as fh:
        json.dump(results, fh, indent=1)
    r = results["inat_test_all"]
    cm = np.array(r["confusion"], float)
    cm = cm / np.maximum(cm.sum(1, keepdims=True), 1)
    plt.figure(figsize=(9, 8)); plt.imshow(cm, cmap="Blues", vmin=0, vmax=1)
    plt.xticks(range(len(CLASS_NAMES)), CLASS_NAMES, rotation=90, fontsize=7)
    plt.yticks(range(len(CLASS_NAMES)), CLASS_NAMES, fontsize=7)
    plt.title(f"iNat test, row-normalised ({ARCH})"); plt.colorbar()
    plt.tight_layout(); plt.savefig(f"{OUT}/confusion_{ARCH}.png", dpi=110); plt.show()
    print(pd.DataFrame(r["top_confusions"]).to_string(index=False))

# %% [markdown]
# ## 10 · Export: SavedModel → TF.js graph model (float16) + app files + parity cases
#
# The converter runs in its own virtualenv because `pip install
# tensorflowjs` can replace Kaggle's TensorFlow. Temperature and softmax are
# baked into the exported graph, so the app gets calibrated probabilities
# directly.

# %%
WEB = f"{OUT}/web_model_{ARCH}"
SAVED = f"{OUT}/savedmodel_{ARCH}"
if stage("export"):
    exp = tfm.build_export_model(model, ARCH, len(CLASS_NAMES), T)
    exp.export(SAVED)  # Keras 3 -> TF SavedModel
    sigs = list(tf.saved_model.load(SAVED).signatures.keys())
    SIG = "serving_default" if "serving_default" in sigs else sigs[0]
    print("SavedModel signatures:", sigs, "-> using", SIG)
    venv = "/tmp/tfjs_env"
    if not os.path.exists(f"{venv}/bin/tensorflowjs_converter"):
        subprocess.run([sys.executable, "-m", "venv", venv], check=True)
        subprocess.run([f"{venv}/bin/pip", "install", "-q",
                        f"tensorflowjs=={TFJS_VERSION}"],
                       check=True)
    shutil.rmtree(WEB, ignore_errors=True)
    subprocess.run([f"{venv}/bin/tensorflowjs_converter",
                    "--input_format=tf_saved_model",
                    "--output_format=tfjs_graph_model",
                    f"--signature_name={SIG}",
                    "--saved_model_tags=serve",
                    "--quantize_float16=*", SAVED, WEB], check=True)
    tfm.write_app_files(WEB, CLASS_NAMES, T, thr["threshold"],
                        images.PREPROCESS_CONTRACT,
                        {"arch": ARCH, "abstain_val_coverage": thr["coverage"]})
    size_mb = sum(os.path.getsize(f"{WEB}/{f}") for f in os.listdir(WEB)) / 1e6
    print(f"web model: {size_mb:.1f} MB -> {sorted(os.listdir(WEB))}")

    # Parity cases: 40 test images, input rounded to uint8 so Python and JS
    # see bit-identical tensors; probabilities from the SavedModel itself.
    sm = tf.saved_model.load(SAVED)
    fn = sm.signatures[SIG]
    pick = te.sample(min(40, len(te)), random_state=SEED)
    xs = np.stack([np.round(tfm.eval_preprocess(p).numpy()).astype(np.uint8)
                   for p in pick["path"]])
    out = fn(tf.constant(xs.astype(np.float32)))
    probs = list(out.values())[0].numpy()
    keras_probs = exp.predict(xs.astype(np.float32), verbose=0)
    print("SavedModel vs Keras max |Δp|:", float(np.abs(probs - keras_probs).max()))
    xs.tofile(f"{OUT}/parity_inputs_{ARCH}.bin")
    with open(f"{OUT}/parity_cases_{ARCH}.json", "w") as fh:
        json.dump({"input_shape": [224, 224, 3], "dtype": "uint8",
                   "inputs_file": f"parity_inputs_{ARCH}.bin",
                   "class_names": CLASS_NAMES,
                   "cases": [{"photo_id": pid, "probs": pr.round(6).tolist()}
                             for pid, pr in zip(pick["photo_id"], probs)]},
                  fh)
    print("parity cases written; run parity/parity_node.mjs locally (docs/04)")

# %% [markdown]
# ## 11 · Summary for the model card
#
# Paste this block into MODEL_CARD.md, then commit `out/splits_v1.csv`,
# `out/eval_results_*.json`, `out/coverage_manifest.csv` and
# `out/licence_tally.csv` to the repo. **Don't commit** images, metadata or
# model weights (they're released separately). `ATTRIBUTION_final.csv` ships with
# the released model.

# %%
def line(r, name):
    if not r: return f"| {name} | 0 | – | – | – |"
    return (f"| {name} | {r['n']} | {r['top1']:.1%} "
            f"({r['top1_ci95'][0]:.0%}–{r['top1_ci95'][1]:.0%}) | "
            f"{r['top3']:.1%} | {r['macro_f1']:.3f} |")
if "inat_test_all" in results:
    print("| Test set | n | Top-1 (95% CI) | Top-3 | Macro-F1 |\n|---|---:|---:|---:|---:|")
    print(line(results.get("inat_test_all"), "iNat held-out (all)"))
    print(line(results.get("inat_test_out_of_water"), "iNat held-out (out-of-water)"))
    print(line(results.get("field_set"), "**Field set (real catches)**"))
    print(f"\nT={T:.3f}; abstain below {thr['threshold']:.2f} "
          f"(val coverage {thr['coverage']:.0%}, accuracy when answering "
          f"{thr['selective_accuracy']:.0%})")
if SMOKE_TEST:
    print("\nSMOKE TEST RUN: these numbers mean nothing. Set SMOKE_TEST=False.")
