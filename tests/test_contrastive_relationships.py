from __future__ import annotations

import unittest
from typing import Any

import numpy as np

try:
    import fitsio  # noqa: F401
    import scipy  # noqa: F401
    import tensorflow as tf

    from zlbg.contrastive import ContrastiveLearning
    from zlbg.ingestor import LBGIngestor

    HAS_CONTRASTIVE_TEST_DEPS = True
except ImportError:
    tf = None
    ContrastiveLearning = None
    LBGIngestor = None
    HAS_CONTRASTIVE_TEST_DEPS = False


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


@unittest.skipUnless(
    HAS_CONTRASTIVE_TEST_DEPS,
    "Requires fitsio, scipy, and tensorflow.",
)
class TestContrastiveRelationships(unittest.TestCase):
    """Regression tests for the batch relationship matrix."""

    def test_compute_relationships_uses_off_diagonal_class_weights(self) -> None:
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

    def test_compute_relationships_defaults_to_same_class_without_weight_matrix(
        self,
    ) -> None:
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
