from __future__ import annotations

import unittest

from tests.support import cleanup_out_dir, load_stubbed_train_bundle, make_out_dir


class TestTrainContrastiveRuns(unittest.TestCase):
    """Smoke tests for the contrastive training entrypoint."""

    def test_train_contrastive_runs_smoke(self) -> None:
        """The zlbg entrypoint should run end-to-end and write core artefacts."""
        out_dir = make_out_dir(self._testMethodName)
        self.addCleanup(cleanup_out_dir, out_dir)
        module, state, model_root = load_stubbed_train_bundle(out_dir)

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
        self.assertTrue(state["contrastive_train_calls"])
        self.assertTrue(state["knn_calls"])
        self.assertTrue(state["classifier_calls"])
        self.assertTrue((run_root / "backend" / "model.keras").exists())
        self.assertTrue((run_root / "training" / "training_losses.npz").exists())
        self.assertTrue((run_root / "training" / "training_config.yaml").exists())
        self.assertTrue((run_root / "training" / "data_info.yaml").exists())
        self.assertTrue((run_root / "training" / "ids_description.npz").exists())
        self.assertTrue((run_root / "figures" / "training_summary.png").exists())
