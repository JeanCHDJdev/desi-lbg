from __future__ import annotations

from typing import Any

import numpy as np

# Index of the single dead pixel injected into the toy spectrum.
DEAD_PIXEL = 20


def test_augment_dataset_ivar_smoke(ingestor_module: Any) -> None:
    """The ivar augmentation backend should return consistent augmented rows."""
    # 3600-3920 A at dl=8 gives 40 pixels, wide enough for the default 200 A
    # ivar smoothing window (25 pixels) to fit inside the grid.
    ingestor = ingestor_module.LBGIngestor(
        l_min=3600.0,
        l_max=3920.0,
        dl=8,
        classification="VI_spectype",
        random_state=123,
    )
    n_wave = ingestor.wave.size

    X = np.linspace(1.0, 3.0, n_wave)[None, :]
    Y = ingestor.labels_to_one_hot(["LBG"])
    z = np.array([3.2], dtype=float)
    depth = np.array(["1x"], dtype=object)
    # One dead pixel; the surrounding pixels set the background ivar level.
    # High ivar keeps the fill noise (1/sqrt(ivar) = 0.1) well below the continuum,
    # so the fill assertion below can distinguish a repaired pixel from a zeroed one.
    background_ivar = 100.0
    ivar = np.full((1, n_wave), background_ivar)
    ivar[0, DEAD_PIXEL] = 0.0
    tids = np.array([42])
    wl_template = ingestor.wave / (1.0 + 3.0)
    templates = np.vstack([np.linspace(0.5, 1.0, n_wave)])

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
        blue_cut_aug=3650.0,
    )

    X_out, Y_out, z_out, tids_out, is_augmented, depth_out, ivar_out, X_orig_out = result

    assert X_out.shape == (2, n_wave)
    assert Y_out.shape == (2, len(ingestor.spectra_types))
    assert z_out.shape == (2,)
    np.testing.assert_array_equal(tids_out, np.array([42, 42]))
    np.testing.assert_array_equal(is_augmented, np.array([False, True]))
    np.testing.assert_array_equal(depth_out, np.array(["1x", "1x"], dtype=object))
    assert np.all(np.isfinite(X_out))
    assert not np.allclose(X_out[1], X[0])

    # Masking runs before augmentation, so the original row carries the repaired
    # ivar: the dead pixel is filled with the smoothed background level (the
    # median of the surrounding pixels), never left at zero.
    np.testing.assert_array_equal(ivar_out[0], np.full(n_wave, background_ivar))

    # Live pixels of the original row are passed through untouched.
    live = np.delete(np.arange(n_wave), DEAD_PIXEL)
    np.testing.assert_array_equal(X_out[0, live], X[0, live])

    # The dead pixel is replaced by continuum-connected Gaussian noise: drawn
    # from N(baseline, 1/sqrt(ivar_smooth)) with the baseline interpolated from
    # the neighbouring live pixels, not zeroed and not left at its input value.
    sigma = 1.0 / np.sqrt(background_ivar)
    neighbours = X[0, [DEAD_PIXEL - 1, DEAD_PIXEL + 1]]
    assert X_out[0, DEAD_PIXEL] != 0.0
    assert X_out[0, DEAD_PIXEL] != X[0, DEAD_PIXEL]
    assert neighbours.min() - 5 * sigma <= X_out[0, DEAD_PIXEL] <= neighbours.max() + 5 * sigma

    # The augmented row inherits the repaired ivar, so it carries no dead pixels.
    assert np.all(ivar_out[1] > 0.0)

    # X_orig_out preserves the pre-masking flux of the original row.
    np.testing.assert_array_equal(X_orig_out[0], X[0])
