# Tests
--------

This directory contains the lightweight unittest coverage for `desi-lbg`.

These tests are intentionally fast smoke tests. They exercise the main training entrypoints and the ivar augmentation backend without requiring a full DESI training setup or long model runs.

## What is covered

### `test_train_zlbg.py`

Checks that `scripts/train.py::train_contrastive_runs(...)` runs end-to-end with stubbed heavy dependencies and writes the expected core artifacts for a toy zlbg run.

The test verifies:

- the contrastive training path is called
- the downstream KNN and classifier stages are called
- the expected model, training, and summary-figure files are written

### `test_train_lbgnet.py`

Checks that `scripts/train.py::train_quasarnet_runs(...)` runs end-to-end with stubbed TensorFlow and QuasarNET components and writes the expected lbgnet artifacts.

The test verifies:

- the fit path is called
- validation data is passed to training
- the expected callbacks are configured
- the expected backend, training, and summary-figure files are written

### `test_augmentation_ivar.py`

Exercises the real `zlbg.ingestor` ivar augmentation path with lightweight import stubs for heavy optional dependencies.

The test verifies:

- output shapes remain consistent
- tids and augmentation flags are correct
- the returned ivar stays aligned with the input ivar
- the augmented spectrum is finite and differs from the original one

### `support.py`

Provides the shared helpers and stubs used by the smoke tests.

In particular:

- heavy training dependencies are replaced with small in-memory test doubles
- temporary outputs are written under the repository-level `out/` directory
- each test gets its own isolated temporary output directory

## What these tests do not try to do

These tests are not full integration tests. They do not validate scientific performance, real TensorFlow training behavior, or end-to-end DESI environment integration.

Their role is to catch regressions in:

- training-entrypoint wiring
- expected artifact creation
- callback/validation setup
- ivar augmentation output consistency

## Running the tests

From the repository root:

```bash
conda activate lbg-down
python -m unittest discover -s tests -t .
```

On NERSC, if the shell environment is shadowing the intended conda environment, use the environment Python directly:

```bash
/global/cfs/projectdirs/desi/users/jchdj/conda/envs/lbg-down/bin/python -m unittest discover -s tests -t .
```

Run individual files if you only want one slice:

```bash
python -m unittest tests.test_train_zlbg -q
python -m unittest tests.test_train_lbgnet -q
python -m unittest tests.test_augmentation_ivar -q
```

## CI

GitHub Actions runs the same suite from `.github/workflows/tests.yml` with:

```bash
python -m unittest discover -s tests -t .
```

The workflow installs a small test dependency set in a `lbg-down` conda environment and uses `MPLBACKEND=Agg` for headless plotting.