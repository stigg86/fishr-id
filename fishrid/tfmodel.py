"""TensorFlow / Keras 3 parts: input pipeline, augmentation, model, export.

Only imported by the Kaggle notebook. Images are float32 in 0..255
throughout; both backbones contain their own rescaling layers.

NOT unit-tested in CI (no TensorFlow there). The notebook's smoke-test cell
runs every function here on a few images before the long training run.
"""

from __future__ import annotations

import json
import math
import os

import numpy as np
import tensorflow as tf
import keras
from keras import layers

from .images import INPUT_SIZE, PAD_VALUE

AUTOTUNE = tf.data.AUTOTUNE


# ---------------------------------------------------------------------------
# Decoding + the preprocessing contract
# ---------------------------------------------------------------------------

def load_image(path):
    raw = tf.io.read_file(path)
    img = tf.io.decode_jpeg(raw, channels=3)
    return tf.cast(img, tf.float32)


def pad_to_square_tf(img):
    h, w = tf.shape(img)[0], tf.shape(img)[1]
    s = tf.maximum(h, w)
    top, left = (s - h) // 2, (s - w) // 2
    # pad with PAD_VALUE: shift so padding (zeros) lands on PAD_VALUE
    img = tf.image.pad_to_bounding_box(img - PAD_VALUE, top, left, s, s)
    return img + PAD_VALUE


def eval_preprocess(path):
    img = pad_to_square_tf(load_image(path))
    img = tf.image.resize(img, (INPUT_SIZE, INPUT_SIZE), method="area")
    return tf.clip_by_value(img, 0.0, 255.0)


# ---------------------------------------------------------------------------
# Augmentation (training only)
# ---------------------------------------------------------------------------

def _maybe(p, fn, x):
    return tf.cond(tf.random.uniform([]) < p, lambda: fn(x), lambda: x)


def _random_resized_crop(img, area=(0.45, 1.0), ratio=(0.75, 1.333)):
    begin, size, _ = tf.image.sample_distorted_bounding_box(
        tf.shape(img), bounding_boxes=tf.constant([[[0.0, 0.0, 1.0, 1.0]]]),
        min_object_covered=0.0, aspect_ratio_range=ratio, area_range=area,
        max_attempts=20, use_image_if_no_bounding_boxes=True)
    img = tf.slice(img, begin, size)
    return tf.image.resize(img, (INPUT_SIZE, INPUT_SIZE), method="bilinear",
                           antialias=True)


def _rot90_vertical_hold(img):
    # Held-by-the-jaw catch photos are often vertical: rotate +-90 deg.
    k = tf.where(tf.random.uniform([]) < 0.5, 1, 3)
    return tf.image.rot90(img, k)


def _post_mortem_fade(x01):
    # Dead fish: patterns/colours fade, contrast drops, slight dulling.
    gray = tf.image.rgb_to_grayscale(x01)
    a = tf.random.uniform([], 0.2, 0.55)
    x01 = x01 * (1 - a) + gray * a
    mean = tf.reduce_mean(x01)
    c = tf.random.uniform([], 0.7, 0.9)
    return (x01 - mean) * c + mean + tf.random.uniform([], -0.05, 0.03)


def _white_balance(x01):
    gains = tf.random.uniform([3], 0.88, 1.12)
    return x01 * gains


def _gaussian_blur(x01):
    sigma = tf.random.uniform([], 0.6, 1.6)
    r = tf.range(-2.0, 3.0)
    k = tf.exp(-(r ** 2) / (2 * sigma ** 2))
    k = k / tf.reduce_sum(k)
    k2 = tf.tensordot(k, k, axes=0)[:, :, None, None]
    k2 = tf.tile(k2, [1, 1, 3, 1])
    out = tf.nn.depthwise_conv2d(x01[None], k2, [1, 1, 1, 1], "SAME")
    return out[0]


def _jpeg(x01):
    q = tf.random.uniform([], 35, 95, dtype=tf.int32)
    return tf.image.adjust_jpeg_quality(tf.clip_by_value(x01, 0, 1), q)


def _random_erase(x01):
    h = tf.cast(INPUT_SIZE, tf.float32)
    area = tf.random.uniform([], 0.02, 0.12) * h * h
    ar = tf.random.uniform([], 0.4, 2.5)
    eh = tf.cast(tf.minimum(h - 1, tf.sqrt(area * ar)), tf.int32)
    ew = tf.cast(tf.minimum(h - 1, tf.sqrt(area / ar)), tf.int32)
    y0 = tf.random.uniform([], 0, INPUT_SIZE - eh, dtype=tf.int32)
    x0 = tf.random.uniform([], 0, INPUT_SIZE - ew, dtype=tf.int32)
    yy, xx = tf.meshgrid(tf.range(INPUT_SIZE), tf.range(INPUT_SIZE),
                         indexing="ij")
    m = ((yy >= y0) & (yy < y0 + eh) & (xx >= x0) & (xx < x0 + ew))
    m = tf.cast(m, tf.float32)[..., None]
    fill = tf.random.uniform([1, 1, 3], 0.2, 0.9)  # flat patch: hand/finger
    return x01 * (1 - m) + fill * m


def train_augment(path):
    img = pad_to_square_tf(load_image(path))
    img = _random_resized_crop(img)
    img = _maybe(0.30, _rot90_vertical_hold, img)
    img = tf.image.random_flip_left_right(img)
    x = img / 255.0
    x = tf.image.random_brightness(x, 0.18)
    x = tf.image.random_contrast(x, 0.75, 1.25)
    x = tf.clip_by_value(x, 0, 1)
    x = tf.image.random_saturation(x, 0.6, 1.2)
    x = tf.image.random_hue(x, 0.03)
    x = _maybe(0.30, _post_mortem_fade, x)
    x = _maybe(0.30, _white_balance, x)
    x = tf.clip_by_value(x, 0, 1)
    x = _maybe(0.15, _gaussian_blur, x)
    x = _maybe(0.30, _jpeg, x)
    x = _maybe(0.25, _random_erase, x)
    x = tf.clip_by_value(x, 0, 1)
    x = tf.reshape(x, (INPUT_SIZE, INPUT_SIZE, 3))
    return x * 255.0


def small_rotation_layer(max_deg=25):
    # Applied per batch; fill with the pad grey so it looks like padding.
    return layers.RandomRotation(max_deg / 360.0, fill_mode="constant",
                                 fill_value=float(PAD_VALUE))


# ---------------------------------------------------------------------------
# Datasets
# ---------------------------------------------------------------------------

def balanced_train_dataset(paths, labels, n_classes, batch_size=64,
                           alpha=0.5, seed=0, repeat_weights=None):
    """Class-balanced sampling: P(class c) proportional to n_c ** alpha.

    alpha=1 -> natural frequencies, alpha=0 -> uniform. repeat_weights
    (per image, e.g. 2.5 for angler-style photos) oversamples within a class
    by repeating rows (fractional part handled stochastically, seeded).
    """
    rng = np.random.default_rng(seed)
    paths = np.asarray(paths)
    labels = np.asarray(labels)
    if repeat_weights is not None:
        w = np.asarray(repeat_weights, float)
        reps = np.floor(w).astype(int) + (rng.random(len(w)) < (w % 1))
        reps = np.maximum(reps, 1)
        paths = np.repeat(paths, reps)
        labels = np.repeat(labels, reps)
    per_class, counts = [], []
    for c in range(n_classes):
        idx = np.nonzero(labels == c)[0]
        if len(idx) == 0:
            continue
        ds = tf.data.Dataset.from_tensor_slices(
            (paths[idx], np.full(len(idx), c, np.int32)))
        ds = ds.shuffle(len(idx), seed=seed + c,
                        reshuffle_each_iteration=True).repeat()
        per_class.append(ds)
        counts.append(len(idx))
    weights = np.array(counts, float) ** alpha
    weights = (weights / weights.sum()).tolist()
    ds = tf.data.Dataset.sample_from_datasets(per_class, weights=weights,
                                              seed=seed)
    rot = small_rotation_layer()

    def _load(p, y):
        return train_augment(p), tf.one_hot(y, n_classes)

    ds = ds.map(_load, num_parallel_calls=AUTOTUNE)
    ds = ds.batch(batch_size, drop_remainder=True)
    ds = ds.map(lambda x, y: (rot(x, training=True), y),
                num_parallel_calls=AUTOTUNE)
    steps = math.ceil(len(paths) / batch_size)
    return ds.prefetch(AUTOTUNE), steps


def eval_dataset(paths, labels, n_classes, batch_size=64):
    ds = tf.data.Dataset.from_tensor_slices(
        (np.asarray(paths), np.asarray(labels, np.int32)))
    ds = ds.map(lambda p, y: (eval_preprocess(p), tf.one_hot(y, n_classes)),
                num_parallel_calls=AUTOTUNE)
    return ds.batch(batch_size).prefetch(AUTOTUNE)


# ---------------------------------------------------------------------------
# Model
# ---------------------------------------------------------------------------

def build_model(arch: str, n_classes: int, dropout=0.3, weights="imagenet"):
    shape = (INPUT_SIZE, INPUT_SIZE, 3)
    if arch == "mnv3l":
        base = keras.applications.MobileNetV3Large(
            input_shape=shape, include_top=False, weights=weights,
            pooling="avg", include_preprocessing=True)
    elif arch == "effb0":
        base = keras.applications.EfficientNetB0(
            input_shape=shape, include_top=False, weights=weights,
            pooling="avg")
    else:
        raise ValueError(f"unknown arch {arch!r} (use 'mnv3l' or 'effb0')")
    inp = keras.Input(shape, name="image")
    # training=False keeps BatchNorm in inference mode even when unfrozen.
    x = base(inp, training=False)
    x = layers.Dropout(dropout)(x)
    out = layers.Dense(n_classes, dtype="float32", name="logits")(x)
    return keras.Model(inp, out, name=f"fishrid_{arch}"), base


def set_finetune(base, unfreeze_fraction=0.5):
    """Unfreeze the top fraction of backbone layers; BatchNorm stays frozen."""
    base.trainable = True
    n = len(base.layers)
    cut = int(n * (1 - unfreeze_fraction))
    for i, lyr in enumerate(base.layers):
        if isinstance(lyr, layers.BatchNormalization):
            lyr.trainable = False
        else:
            lyr.trainable = i >= cut
    return sum(int(np.prod(w.shape)) for w in base.trainable_weights)


def compile_model(model, lr_schedule, weight_decay=1e-4, label_smoothing=0.1):
    model.compile(
        optimizer=keras.optimizers.AdamW(learning_rate=lr_schedule,
                                         weight_decay=weight_decay),
        loss=keras.losses.CategoricalCrossentropy(
            from_logits=True, label_smoothing=label_smoothing),
        metrics=[keras.metrics.CategoricalAccuracy(name="acc"),
                 keras.metrics.TopKCategoricalAccuracy(k=3, name="top3")])


def cosine_with_warmup(peak_lr, total_steps, warmup_steps):
    return keras.optimizers.schedules.CosineDecay(
        initial_learning_rate=peak_lr / 100, decay_steps=max(
            1, total_steps - warmup_steps), alpha=0.01,
        warmup_target=peak_lr, warmup_steps=warmup_steps)


class MacroF1Callback(keras.callbacks.Callback):
    """Adds val_macro_f1 to logs (put it FIRST in the callbacks list)."""

    def __init__(self, val_ds, val_labels):
        super().__init__()
        self.val_ds = val_ds
        self.val_labels = np.asarray(val_labels)

    def on_epoch_end(self, epoch, logs=None):
        from sklearn.metrics import f1_score
        pred = self.model.predict(self.val_ds, verbose=0).argmax(1)
        f1 = f1_score(self.val_labels, pred, average="macro",
                      zero_division=0)
        if logs is not None:
            logs["val_macro_f1"] = float(f1)
        print(f"  val_macro_f1={f1:.4f}")


def predict_logits(model, ds):
    return model.predict(ds, verbose=0)


# ---------------------------------------------------------------------------
# Export
# ---------------------------------------------------------------------------

def build_export_model(trained_model, arch, n_classes, temperature):
    """Float32 copy of the model with temperature + softmax baked in.

    Rebuilt under the float32 policy so no float16 ops reach TF.js (TF.js
    has no float16 tensors), whatever policy training used.
    """
    prev = keras.mixed_precision.global_policy().name
    keras.mixed_precision.set_global_policy("float32")
    try:
        clean, _ = build_model(arch, n_classes, weights=None)
        clean.set_weights(trained_model.get_weights())
        inp = keras.Input((INPUT_SIZE, INPUT_SIZE, 3), name="image")
        logits = clean(inp, training=False)
        scaled = layers.Rescaling(1.0 / float(temperature),
                                  name="temperature")(logits)
        probs = layers.Softmax(name="probs")(scaled)
        return keras.Model(inp, probs, name="fishrid_export")
    finally:
        keras.mixed_precision.set_global_policy(prev)


def write_app_files(out_dir, class_names, temperature, threshold, contract,
                    extra_meta=None):
    os.makedirs(out_dir, exist_ok=True)
    with open(os.path.join(out_dir, "labels.json"), "w") as f:
        json.dump(class_names, f, indent=1, ensure_ascii=False)
    with open(os.path.join(out_dir, "preprocess.json"), "w") as f:
        json.dump(contract, f, indent=1)
    with open(os.path.join(out_dir, "thresholds.json"), "w") as f:
        json.dump({"temperature_baked_in": temperature,
                   "abstain_below_top1_prob": threshold,
                   "abstain_if_top1_is": "other fish",
                   **(extra_meta or {})}, f, indent=1)
