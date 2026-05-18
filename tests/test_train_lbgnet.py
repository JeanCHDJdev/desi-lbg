from __future__ import annotations

import unittest

from tests.support import build_toy_run_configs, prepare_train_smoke_case


class TestTrainQuasarNETRuns(unittest.TestCase):
    """Smoke tests for the QuasarNET training entrypoint."""

    def test_train_quasarnet_runs_smoke(self) -> None:
        """The lbgnet entrypoint should run end-to-end and write core artefacts."""
        module, state, model_root = prepare_train_smoke_case(self)

        module.train_quasarnet_runs(
            model_index=3,
            data_number=3,
            run_configs=build_toy_run_configs(),
            overwrite=True,
        )

        run_root = model_root / "lbgnet" / "toy"
        self.assertTrue(state["quasarnet_fit_calls"])
        fit_call = state["quasarnet_fit_calls"][0]
        self.assertIsNotNone(fit_call["validation_data"])
        self.assertEqual(len(fit_call["callbacks"]), 2)
        for expected_path in (
            run_root / "backend" / "quasarnet.keras",
            run_root / "backend" / "quasarnet_best.keras",
            run_root / "backend" / "quasarnet_history.npz",
            run_root / "training" / "quasarnet_config.yaml",
            run_root / "training" / "data_info.yaml",
            run_root / "figures" / "training_summary.png",
        ):
            self.assertTrue(expected_path.exists())
