# zlbg
-------

This guide explains how to launch the desi-lbg training pipeline from the
command line. It assumes the software is already installed, including:

- a synced `pixi` environment for this repository (or another compatible environment)
- `desi-lbg` installed in that environment
- `QuasarNET` installed in that environment

See README.md for additional installation instructions.

## Before starting
------------------

From the repository root:

```bash
cd /path/to/your/repository/desi-lbg/
pixi shell
```

All examples below assume you run the command from the repository root, `desi-lbg/`
The main entrypoint is:

```bash
python scripts/train.py
# alternatively, one can use:
desi-lbg-train
```

The training set and test sets as well as configurations necessary to run a pipeline are all stored under a `data/data_{number}` directory, with `{number}` tagging the version of the data. If on NERSC and a member of DESI, notebooks [nb/1_training_set.ipynb](./nb/1_training_set.ipynb) and [nb/2_test_set.ipynb](./nb/2_test_set.ipynb). Notebook [3_data_plots.ipynb](./nb/3_data_plots.ipynb) is there to characterize the data in the training and test sets before running by generating diagnostic figures.

## Executing `train.py`
-----------------------

The training script launches one or both backends using an existing saved data
split:

- `zlbg`: contrastive encoder, KNN redshift regressor, and classifier
- `quasarnet`: QuasarNET / lbgnet backend
- `both`: run both backends for the same experiment

The command reads data from:

```text
data/data_{number}
```

or, if `--data-number` is omitted:

```text
data/data_fiducial
```

Outputs are written under:

```text
models/model_{index}/
```

with one subdirectory per backend and run name.

## Key Arguments

The most important CLI flags are:

- `--backend {zlbg,quasarnet,both}`: choose which backend to train
- `--model-index N`: output experiment index under `models/model_N`
- `--data-number N`: input split index under `data/data_N`
- `--run-name ...`: one or more shared run definitions to execute
- `--overwrite`: retrain even if artefacts already exist
- `--cpu`: force CPU-only execution
- `--nproc N`: set TensorFlow and OMP thread counts
- `--train encoder knn classifier`: optional subset of zlbg stages

## Default Run Names

The repository defines these shared run names by default:

- `aug`
- `aug_merge_val_with_train`
- `no_aug`
- `no_aug_merge_val_with_train`
- `no_aug_mimic_vi_merge_val_with_train`

In practice, the most common subset is:

```text
aug no_aug aug_merge_val_with_train no_aug_merge_val_with_train
```

## Minimal Example

Run both backends on an existing split and save the outputs to the matching
model index:

```bash
python scripts/train.py \
  --data-number 1 \
  --model-index 1 \
  --backend both \
  --run-name aug no_aug aug_merge_val_with_train no_aug_merge_val_with_train \
  --overwrite
```

## Repeating The Same Pattern For One Run Number

If you want `data-number` and `model-index` to match (usually, this should be the case), use a shell variable:

```bash
RUN_NUMBER=8

echo "Running data and model ${RUN_NUMBER}"
python scripts/train.py \
  --data-number "${RUN_NUMBER}" \
  --model-index "${RUN_NUMBER}" \
  --backend both \
  --run-name aug no_aug aug_merge_val_with_train no_aug_merge_val_with_train \
  --overwrite
```

## Batch Loop Example

To iterate over several saved splits:

```bash
for RUN_NUMBER in 0 1 2 3 4 5 6 7; do
  echo "Running data and model ${RUN_NUMBER}"
  python scripts/train.py \
    --data-number "${RUN_NUMBER}" \
    --model-index "${RUN_NUMBER}" \
    --backend both \
    --run-name aug no_aug aug_merge_val_with_train no_aug_merge_val_with_train \
    --overwrite
done
```

## Outputs
--------------

For each `run_name`, the script creates outputs like:

```text
models/model_{index}/
  zlbg/{run_name}/
  lbgnet/{run_name}/
```

Typical files include:

- `training.log`
- backend model weights under `backend/`
- YAML configs and metadata under `training/` and at root level
- zlbg redshift models under `redshifts/`
- zlbg classifier outputs under `classifier/`

A more verbose description can be found in [TRAINING_STRUCTURE.md](`./TRAINING_STRUCTURE.md`)
