"""Compact these GPR payloads by rebuilding their Cholesky factor on load.

Rebuilding preserves uncertainty prediction, but can introduce small floating
point differences compared with the original saved factor. Use a fully saved
model when bit-for-bit identical uncertainty predictions are required.
"""

from pathlib import Path

import joblib
import numpy as np
from scipy.linalg import cholesky


FORMAT = "gpr-restore-cholesky-v1"


def save_rebuildable_model(source, destination):
    """Save a separate compact copy; leave the source model unchanged."""
    destination = Path(destination)
    if destination.exists():
        raise FileExistsError(destination)
    payload = joblib.load(source)
    gpr = payload["pipeline"].steps[-1][1].regressor_
    del gpr.L_
    payload["_compact_gpr"] = {
        "format": FORMAT,
        "source_file": Path(source).name,
        "rebuild": "L_ = cholesky(kernel_(X_train_) + diag(alpha))",
        "note": "Uncertainty predictions may differ by floating point roundoff.",
    }
    joblib.dump(payload, destination, compress=("zlib", 3))


def load_gpr_payload(filename):
    """Load an original payload or restore a compact payload for full prediction.

    For a compact payload, this allocates the same full-size L_ matrix as the
    original model. The saving applies to disk space, not runtime model memory.
    As with joblib.load, only load model files from trusted sources.
    """
    payload = joblib.load(filename)
    if payload.get("_compact_gpr", {}).get("format") == FORMAT:
        gpr = payload["pipeline"].steps[-1][1].regressor_
        kernel_matrix = gpr.kernel_(gpr.X_train_)
        kernel_matrix[np.diag_indices_from(kernel_matrix)] += gpr.alpha
        gpr.L_ = cholesky(kernel_matrix, lower=True, check_finite=False)
    return payload


def predict_gpr(payload, features, *, return_std=False, return_cov=False):
    """Predict in physical target units, including optional uncertainty.

    This helper is for the supplied single-output pipelines, whose input and
    target transforms are StandardScaler. The target wrapper's predict method
    cannot directly inverse-transform the (mean, uncertainty) tuple from GPR.
    """
    pipeline = payload["pipeline"]
    if not return_std and not return_cov:
        return pipeline.predict(features)
    target = pipeline.steps[-1][1]
    mean, uncertainty = target.regressor_.predict(
        pipeline[:-1].transform(features),
        return_std=return_std,
        return_cov=return_cov,
    )
    physical_mean = target.transformer_.inverse_transform(
        mean.reshape(-1, 1)
    ).ravel()
    target_scale = float(target.transformer_.scale_[0])
    uncertainty_scale = abs(target_scale) if return_std else target_scale**2
    return physical_mean, uncertainty * uncertainty_scale


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source")
    parser.add_argument("destination")
    args = parser.parse_args()
    save_rebuildable_model(args.source, args.destination)
