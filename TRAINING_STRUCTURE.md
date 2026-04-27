# Training Layout

The shared training entrypoint is [zlbg/train.py](/global/cfs/projectdirs/desi/users/jchdj/desi-lbg/zlbg/train.py).
Use the installed script `desi-lbg-train` or `python -m zlbg.train`.

## Directory tree

```text
desi-lbg/
├── data/
│   ├── data_{number}/
│   │   ├── data_train.parquet
│   │   ├── data_val.parquet
│   │   ├── data_test.parquet
│   │   ├── data_ext_test.parquet
│   │   ├── augmentation_config.yaml
│   │   ├── ingestor_config.yaml
│   │   └── ids_description.npz
|   └── data_fiducial/
|       └── ...
└── models/
    └── model_{number}/
        ├── zlbg/
        │   └── {run_name}/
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
            └── {run_name}/
                ├── training.log
                ├── backend/
                │   ├── quasarnet.keras
                │   └── quasarnet_history.npz
                └── training/
                    ├── quasarnet_config.yaml
                    └── data_info.yaml
```

## Notes

- `data/data_{number}` is the canonical split directory for a shared experiment index.
- `models/model_{number}/zlbg/{run_name}` groups outputs by purpose: `backend/` for the contrastive encoder, `redshifts/` for the KNN regressor, `classifier/` for the MLP head, and `training/` for configs and metadata.
- `models/model_{number}/lbgnet/{run_name}` follows the same convention: `backend/` for the QuasarNET model and history, `training/` for configs and metadata.