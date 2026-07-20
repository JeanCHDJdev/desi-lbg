from __future__ import annotations

import unittest
from pathlib import Path

import numpy as np

from tests.support import cleanup_out_dir, load_stubbed_ingestor_module, make_out_dir


class TestAugmentationIvar(unittest.TestCase):
    """Smoke tests for the ivar augmentation path."""

    def test_augment_dataset_ivar_smoke(self) -> None:
        """The ivar augmentation backend should return consistent augmented rows."""
        out_dir = make_out_dir(self._testMethodName)
        self.addCleanup(cleanup_out_dir, out_dir)
        module = load_stubbed_ingestor_module(out_dir)
        ingestor = module.LBGIngestor(
            l_min=3600.0,
            l_max=3648.0,
            dl=8,
            classification="VI_spectype",
            random_state=123,
        )

        X = np.array([[1.0, 1.4, 1.8, 2.2, 2.6, 3.0]])
        Y = ingestor.labels_to_one_hot(["LBG"])
        z = np.array([3.2], dtype=float)
        depth = np.array(["1x"], dtype=object)
        ivar = np.array([[4.0, 4.0, 0.0, 4.0, 4.0, 4.0]])
        tids = np.array([42])
        wl_template = ingestor.wave / (1.0 + 3.0)
        templates = np.vstack([np.linspace(0.5, 1.0, ingestor.wave.size)])

        result = ingestor.augment_dataset(
            X=X,
            Y=Y,
            z=z,
            depth=depth,
            ivar=ivar,
            tids=tids,
            templates=templates,
            wl_template=wl_template,
            redshift_range=(2.8, 3.0),
            n_augment=2,
            shuffle=False,
            do_zscore=False,
            sigma_clip_level=None,
            blend_window=8.0,
            method="ivar",
            blue_cut_aug=3616.0,
        )

        X_out, Y_out, z_out, tids_out, is_augmented, depth_out, ivar_out, X_orig_out = result

        self.assertEqual(X_out.shape, (2, ingestor.wave.size))
        self.assertEqual(Y_out.shape, (2, len(ingestor.spectra_types)))
        self.assertEqual(z_out.shape, (2,))
        np.testing.assert_array_equal(tids_out, np.array([42, 42]))
        np.testing.assert_array_equal(is_augmented, np.array([False, True]))
        np.testing.assert_array_equal(depth_out, np.array(["1x", "1x"], dtype=object))
        np.testing.assert_array_equal(ivar_out[0], ivar[0])
        np.testing.assert_array_equal(ivar_out[1], ivar[0])
        self.assertTrue(np.all(np.isfinite(X_out)))
        self.assertFalse(np.allclose(X_out[1], X[0]))
        # Dead pixel (ivar==0 at index 2) must have flux zeroed in the masked output.
        self.assertEqual(X_out[0, 2], 0.0)
        # X_orig_out preserves the pre-masking flux at the dead pixel.
        self.assertEqual(X_orig_out[0, 2], X[0, 2])
