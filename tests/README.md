# Tests
--------

This directory contains the lightweight pytest coverage for `desi-lbg`.

These tests are intentionally fast smoke tests. They exercise the main training entrypoints and backend without requiring long model runs.

## What is covered

### `test_train_zlbg.py`

Checks that `scripts/train.py::main(...)` runs end-to-end for a toy zlbg run (`--backend zlbg`) and writes the expected core artifacts.

The test verifies:

- the entrypoint exits 0
- the contrastive training path is called
- the downstream KNN and classifier stages are called
- the expected model, training, and summary-figure files are written

### `test_train_lbgnet.py`

Checks that `scripts/train.py::main(...)` runs end-to-end with `--backend quasarnet`, using stubbed TensorFlow and QuasarNET components, and writes the expected lbgnet artifacts.

The test verifies:

- the entrypoint exits 0
- the fit path is called
- validation data is passed to training
- the expected callbacks are configured
- the expected backend, training, and summary-figure files are written

### `test_augmentation_ivar.py`

Exercises `zlbg.ingestor` ivar-augmentation.

The test verifies:

- output shapes remain consistent
- tids and augmentation flags are correct
- dead pixels (`ivar == 0`) are repaired to the smoothed background ivar rather than left at zero
- live pixels pass through untouched and the filled pixel is drawn from the documented noise model
- `X_orig` preserves the pre-masking flux
- the augmented spectrum is finite and differs from the original one

### `test_contrastive_relationships.py`

Regression tests for `ContrastiveLearning.compute_relationships`. Skipped when the full runtime stack (fitsio, scipy, tensorflow, tqdm) is unavailable; the skip reason reports the actual import failure.

### `support.py` and `conftest.py`

`support.py` builds the stub module bundles; `conftest.py` exposes them as the `train_bundle` and `ingestor_module` fixtures, each backed by pytest's `tmp_path`.

## Running the tests

From the repository root:

```bash
pixi run test
```

Or directly in an activated environment:

```bash
pytest
```

To run individual tests:

```bash
pytest tests/test_train_zlbg.py
pytest tests/test_augmentation_ivar.py -k dead_pixel
```

## CI

GitHub Actions runs the same suite from `.github/workflows/tests.yml` with `pytest`.

The workflow installs a small test dependency set in a `lbg` conda environment and uses `MPLBACKEND=Agg`. TensorFlow is not installed there, so `test_contrastive_relationships.py` skips in CI and runs locally.
