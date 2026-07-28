from __future__ import annotations

from typing import Any

import numpy as np
import pytest

try:
    import fitsio  # noqa: F401
    import scipy  # noqa: F401
    import tensorflow as tf

    from zlbg.contrastive import ContrastiveLearning
    from zlbg.ingestor import LBGIngestor

    IMPORT_ERROR: str | None = None
except ImportError as exc:
    tf = None
    ContrastiveLearning = None
    LBGIngestor = None
    # Report the actual failure: a silent "missing optional dep" skip has already
    # hidden a genuinely absent runtime dependency once.
    IMPORT_ERROR = f"{type(exc).__name__}: {exc}"

pytestmark = pytest.mark.skipif(
    IMPORT_ERROR is not None,
    reason=f"Requires the full runtime stack ({IMPORT_ERROR}).",
)


def _build_dummy_model() -> Any:
    if tf is None:
        raise RuntimeError("TensorFlow is required to build the dummy model.")
    return tf.keras.Sequential(
        [
            tf.keras.layers.Input(shape=(4, 1)),
            tf.keras.layers.Flatten(),
            tf.keras.layers.Dense(2),
        ]
    )


def test_compute_relationships_uses_off_diagonal_class_weights() -> None:
    """Off-diagonal weight-matrix entries should set the cross-class affinity."""
    ingestor = LBGIngestor(classification="VI_spectype")
    contrastive = ContrastiveLearning(
        model=_build_dummy_model(),
        ingestor=ingestor,
        temperature=0.3,
        seed=0,
    )

    spectra_types = ingestor.spectra_types
    lbg_index = spectra_types.index("LBG")
    lae_index = spectra_types.index("LAE")

    weight_matrix = np.eye(len(spectra_types), dtype=np.float32)
    weight_matrix[lbg_index, lae_index] = 0.7
    weight_matrix[lae_index, lbg_index] = 0.7

    relationships = contrastive.compute_relationships(
        labels=tf.constant([lbg_index, lae_index], dtype=tf.int32),
        z=tf.constant([2.5, 2.5], dtype=tf.float32),
        delta_z=None,
        sigma_z=None,
        weight_matrix=weight_matrix,
    )

    np.testing.assert_allclose(
        relationships.numpy(),
        np.array([[0.0, 0.7], [0.7, 0.0]], dtype=np.float32),
    )


def test_compute_relationships_defaults_to_same_class_without_weight_matrix() -> None:
    """Without a weight matrix only same-class pairs should be positives."""
    ingestor = LBGIngestor(classification="VI_spectype")
    contrastive = ContrastiveLearning(
        model=_build_dummy_model(),
        ingestor=ingestor,
        temperature=0.3,
        seed=0,
    )

    spectra_types = ingestor.spectra_types
    lbg_index = spectra_types.index("LBG")
    lae_index = spectra_types.index("LAE")

    relationships = contrastive.compute_relationships(
        labels=tf.constant([lbg_index, lae_index, lbg_index], dtype=tf.int32),
        z=tf.constant([2.5, 2.5, 2.6], dtype=tf.float32),
        delta_z=None,
        sigma_z=None,
        weight_matrix=None,
    )

    np.testing.assert_allclose(
        relationships.numpy(),
        np.array(
            [
                [0.0, 0.0, 1.0],
                [0.0, 0.0, 0.0],
                [1.0, 0.0, 0.0],
            ],
            dtype=np.float32,
        ),
    )
