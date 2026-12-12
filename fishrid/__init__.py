"""fishr-id helper package.

Pure-Python/NumPy modules (no TensorFlow import at package level) so the data
pipeline, splits, dedupe, calibration and metrics can be unit-tested anywhere:

    metadata  stream iNaturalist open-data tables -> training manifest
    images    download/resize images, perceptual hashing, near-duplicate search
    splits    photographer + near-duplicate grouped, stratified splits
    calib     temperature scaling, expected calibration error, abstain threshold
    metrics   top-k, macro-F1, per-class recall, Wilson intervals

TensorFlow-specific code lives in ``fishrid.tfmodel`` and is only imported by
the Kaggle notebook.
"""

__version__ = "0.2.0"
