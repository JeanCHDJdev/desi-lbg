from __future__ import annotations

from pathlib import Path
from typing import Any


def test_train_contrastive_runs_smoke(train_bundle: tuple[Any, dict[str, Any], Path]) -> None:
    """The zlbg entrypoint should run end-to-end and write core artefacts."""
    module, state, model_root = train_bundle

    exit_code = module.main(["--model-dir", str(model_root), "--run", "toy", "--backend", "zlbg", "--overwrite"])

    assert exit_code == 0
    run_root = model_root / "zlbg" / "toy"
    assert state["contrastive_train_calls"]
    assert state["knn_calls"]
    assert state["classifier_calls"]
    for expected_path in (
        run_root / "backend" / "model.keras",
        run_root / "training" / "training_losses.npz",
        run_root / "training" / "training_config.yaml",
        run_root / "training" / "data_info.yaml",
        run_root / "training" / "ids_description.npz",
        run_root / "figures" / "training_summary.png",
    ):
        assert expected_path.exists()
