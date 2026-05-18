from __future__ import annotations

import unittest

from tests.support import build_toy_run_configs, prepare_train_smoke_case


class TestTrainContrastiveRuns(unittest.TestCase):
    """Smoke tests for the contrastive training entrypoint."""

    def test_train_contrastive_runs_smoke(self) -> None:
        """The zlbg entrypoint should run end-to-end and write core artefacts."""
        module, state, model_root = prepare_train_smoke_case(self)

        module.train_contrastive_runs(
            model_index=3,
            data_number=3,
            run_configs=build_toy_run_configs(),
            overwrite=True,
        )

        run_root = model_root / "zlbg" / "toy"
        self.assertTrue(state["contrastive_train_calls"])
        self.assertTrue(state["knn_calls"])
        self.assertTrue(state["classifier_calls"])
        for expected_path in (
            run_root / "backend" / "model.keras",
            run_root / "training" / "training_losses.npz",
            run_root / "training" / "training_config.yaml",
            run_root / "training" / "data_info.yaml",
            run_root / "training" / "ids_description.npz",
            run_root / "figures" / "training_summary.png",
        ):
            self.assertTrue(expected_path.exists())
