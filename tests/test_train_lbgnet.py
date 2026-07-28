from __future__ import annotations

from pathlib import Path
from typing import Any


def test_train_quasarnet_runs_smoke(train_bundle: tuple[Any, dict[str, Any], Path]) -> None:
    """The lbgnet entrypoint should run end-to-end and write core artefacts."""
    module, state, model_root = train_bundle

    exit_code = module.main(["--model-dir", str(model_root), "--run", "toy", "--backend", "quasarnet", "--overwrite"])

    assert exit_code == 0
    run_root = model_root / "lbgnet" / "toy"
    assert state["quasarnet_fit_calls"]
    fit_call = state["quasarnet_fit_calls"][0]
    assert fit_call["validation_data"] is not None
    assert len(fit_call["callbacks"]) == 2
    for expected_path in (
        run_root / "backend" / "quasarnet.keras",
        run_root / "backend" / "quasarnet_best.keras",
        run_root / "backend" / "quasarnet_history.npz",
        run_root / "training" / "quasarnet_config.yaml",
        run_root / "training" / "data_info.yaml",
        run_root / "figures" / "training_summary.png",
    ):
        assert expected_path.exists()
