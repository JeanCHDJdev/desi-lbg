from __future__ import annotations


def test_train_contrastive_runs_smoke(train_bundle) -> None:
    """The zlbg entrypoint should run end-to-end and write core artefacts."""
    module, state, model_root = train_bundle

    module.train_contrastive_runs(
        model_index=3,
        data_number=3,
        run_configs={
            "toy": {
                "no_aug_train": False,
                "no_aug_val": False,
                "no_aug_test": True,
                "mimic_vi_densities": False,
                "mimic_vi_use_unique_tids": False,
                "merge_val_with_train": False,
                "random_state": 123,
            }
        },
        overwrite=True,
    )

    run_root = model_root / "zlbg" / "toy"
    assert state["contrastive_train_calls"]
    assert state["knn_calls"]
    assert state["classifier_calls"]
    assert (run_root / "backend" / "model.keras").exists()
    assert (run_root / "training" / "training_losses.npz").exists()
    assert (run_root / "training" / "training_config.yaml").exists()
    assert (run_root / "training" / "data_info.yaml").exists()
    assert (run_root / "training" / "ids_description.npz").exists()
    assert (run_root / "figures" / "training_summary.png").exists()