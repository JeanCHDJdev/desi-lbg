from __future__ import annotations


def test_train_quasarnet_runs_smoke(train_bundle) -> None:
    """The lbgnet entrypoint should run end-to-end and write core artefacts."""
    module, state, model_root = train_bundle

    module.train_quasarnet_runs(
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

    run_root = model_root / "lbgnet" / "toy"
    assert state["quasarnet_fit_calls"]
    fit_call = state["quasarnet_fit_calls"][0]
    assert fit_call["validation_data"] is not None
    assert len(fit_call["callbacks"]) == 2
    assert (run_root / "backend" / "quasarnet.keras").exists()
    assert (run_root / "backend" / "quasarnet_best.keras").exists()
    assert (run_root / "backend" / "quasarnet_history.npz").exists()
    assert (run_root / "training" / "quasarnet_config.yaml").exists()
    assert (run_root / "training" / "data_info.yaml").exists()
    assert (run_root / "figures" / "training_summary.png").exists()