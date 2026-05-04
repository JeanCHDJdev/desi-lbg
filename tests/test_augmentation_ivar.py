from __future__ import annotations

import importlib.util
import sys
import types
from pathlib import Path

import numpy as np


REPO_ROOT = Path(__file__).resolve().parents[1]
INGESTOR_PATH = REPO_ROOT / "zlbg" / "ingestor.py"
CONSTANTS_PATH = REPO_ROOT / "zlbg" / "constants.py"


def _load_ingestor_module(monkeypatch, out_dir: Path):
    """Load ``zlbg.ingestor`` with lightweight stubs for heavy imports."""
    tf_module = types.ModuleType("tensorflow")
    fitsio_module = types.ModuleType("fitsio")

    astropy_pkg = types.ModuleType("astropy")
    astropy_io = types.ModuleType("astropy.io")
    astropy_fits = types.ModuleType("astropy.io.fits")
    astropy_table = types.ModuleType("astropy.table")
    astropy_table.Table = object
    astropy_stats = types.ModuleType("astropy.stats")
    astropy_stats.sigma_clip = lambda arr, *args, **kwargs: arr

    scipy_pkg = types.ModuleType("scipy")
    scipy_interpolate = types.ModuleType("scipy.interpolate")

    def interp1d(x, y, bounds_error=False, fill_value=-1):
        x_arr = np.asarray(x, dtype=float)
        y_arr = np.asarray(y, dtype=float)
        if np.isscalar(fill_value):
            left = right = fill_value
        else:
            left, right = fill_value

        def _call(x_new):
            return np.interp(np.asarray(x_new, dtype=float), x_arr, y_arr, left=left, right=right)

        return _call

    scipy_interpolate.interp1d = interp1d

    zlbg_pkg = types.ModuleType("zlbg")
    zfile_module = types.ModuleType("zlbg.files")
    zfile_module.get_datasets_dir = lambda: out_dir / "datasets"

    const_spec = importlib.util.spec_from_file_location("zlbg.constants", CONSTANTS_PATH)
    constants_module = importlib.util.module_from_spec(const_spec)
    assert const_spec is not None and const_spec.loader is not None
    const_spec.loader.exec_module(constants_module)

    monkeypatch.setitem(sys.modules, "tensorflow", tf_module)
    monkeypatch.setitem(sys.modules, "fitsio", fitsio_module)
    monkeypatch.setitem(sys.modules, "astropy", astropy_pkg)
    monkeypatch.setitem(sys.modules, "astropy.io", astropy_io)
    monkeypatch.setitem(sys.modules, "astropy.io.fits", astropy_fits)
    monkeypatch.setitem(sys.modules, "astropy.table", astropy_table)
    monkeypatch.setitem(sys.modules, "astropy.stats", astropy_stats)
    monkeypatch.setitem(sys.modules, "scipy", scipy_pkg)
    monkeypatch.setitem(sys.modules, "scipy.interpolate", scipy_interpolate)
    monkeypatch.setitem(sys.modules, "zlbg", zlbg_pkg)
    monkeypatch.setitem(sys.modules, "zlbg.files", zfile_module)
    monkeypatch.setitem(sys.modules, "zlbg.constants", constants_module)

    module_name = "desi_lbg_test_ingestor"
    sys.modules.pop(module_name, None)
    spec = importlib.util.spec_from_file_location(module_name, INGESTOR_PATH)
    module = importlib.util.module_from_spec(spec)
    assert spec is not None and spec.loader is not None
    spec.loader.exec_module(module)
    return module


def test_augment_dataset_ivar_smoke(monkeypatch, out_dir: Path) -> None:
    """The ivar augmentation backend should return consistent augmented rows."""
    module = _load_ingestor_module(monkeypatch, out_dir)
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
        return_ivar=True,
        blue_cut_aug=3616.0,
    )

    X_out, Y_out, z_out, tids_out, is_augmented, depth_out, ivar_out = result

    assert X_out.shape == (2, ingestor.wave.size)
    assert Y_out.shape == (2, len(ingestor.spectra_types))
    assert z_out.shape == (2,)
    assert np.array_equal(tids_out, np.array([42, 42]))
    assert np.array_equal(is_augmented, np.array([False, True]))
    assert np.array_equal(depth_out, np.array(["1x", "1x"], dtype=object))
    assert np.array_equal(ivar_out[0], ivar[0])
    assert np.array_equal(ivar_out[1], ivar[0])
    assert np.all(np.isfinite(X_out))
    assert not np.allclose(X_out[1], X[0])