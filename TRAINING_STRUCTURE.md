# Training Layout

The shared training entrypoint is [zlbg/train.py](/global/cfs/projectdirs/desi/users/jchdj/desi-lbg/zlbg/train.py).
Use the installed script `desi-lbg-train` or `python -m zlbg.train`.

## Directory tree

```text
desi-lbg/
├── data/
│   └── <data_dir>/             ← user-specified; defaults to data_fiducial
│       ├── data_train.parquet
│       ├── data_val.parquet
│       ├── data_test.parquet
│       ├── data_ext_test.parquet
│       ├── augmentation_config.yaml
│       ├── ingestor_config.yaml
│       └── ids_description.npz
└── models/
    └── <model_dir>/            ← user-specified (e.g. fiducial, model_dl2A)
        ├── training_config.yaml
        ├── data_configs/
        │   ├── ingestor_config.yaml
        │   └── augmentation_config.yaml
        ├── zlbg/
        │   └── <run_name>/     ← aug | no_aug | … (from DEFAULT_SHARED_TRAINING_CONFIGS)
        │       ├── training.log
        │       ├── backend/
        │       │   └── model.keras
        │       ├── training/
        │       │   ├── training_config.yaml
        │       │   ├── training_losses.npz
        │       │   ├── data_info.yaml
        │       │   └── ids_description.npz
        │       ├── redshifts/
        │       │   └── knn_regressor.joblib
        │       └── classifier/
        │           ├── classifier.keras
        │           ├── classifier_history.npz
        │           └── classifier_config.yaml
        └── lbgnet/
            └── <run_name>/
                ├── training.log
                ├── backend/
                │   ├── quasarnet.keras
                │   └── quasarnet_history.npz
                └── training/
                    ├── quasarnet_config.yaml
                    └── data_info.yaml
```

## Notes

- Run names (`aug`, `no_aug`, `aug_merge_val_with_train`, …) are defined in `zlbg.constants.DEFAULT_SHARED_TRAINING_CONFIGS`. Model-specific `training_config.yaml` files only need `zlbg` and `quasarnet` hyperparameter sections; run definitions are loaded from constants automatically when no `runs` key is present.
- `<data_dir>` defaults to `data_fiducial` and is set with `--data` when calling `scripts/train.py`.
- `<model_dir>` is set with `--model-dir` (e.g. `models/fiducial`).
- `models/<model_dir>/zlbg/<run_name>` groups outputs by purpose: `backend/` for the contrastive encoder, `redshifts/` for the KNN regressor, `classifier/` for the MLP head, and `training/` for configs and metadata.
- `models/<model_dir>/lbgnet/<run_name>` follows the same convention: `backend/` for the QuasarNET model and history, `training/` for configs and metadata.