from __future__ import annotations

import importlib
import sys
import types
from pathlib import Path
from typing import Any
from unittest.mock import MagicMock

import numpy as np
import pytest
import yaml

STUBBED = ("tensorflow", "tensorflow.keras", "quasarnet", "quasarnet.models", "quasarnet.utils_lbg", "fitsio", "joblib",
           "coruscant", "coruscant.plots")  # fmt: skip
CLASS_NAMES = ["UNKNOWN", "BAD", "ELG", "QSO", "LBG", "LBGEA", "LAE", "STAR"]


@pytest.fixture
def figures_module(monkeypatch: pytest.MonkeyPatch) -> Any:
    """``zlbg.figures`` (and ``zlbg.files``) imported with the heavy dependencies stubbed."""
    for name in STUBBED:
        monkeypatch.setitem(sys.modules, name, MagicMock(name=name))
    package = importlib.import_module("zlbg")
    for name in ("files", "diagnostics", "figures"):
        monkeypatch.delitem(sys.modules, f"zlbg.{name}", raising=False)
        monkeypatch.delattr(package, name, raising=False)
    module = importlib.import_module("zlbg.figures")
    yield module
    for name in ("files", "diagnostics", "figures"):
        sys.modules.pop(f"zlbg.{name}", None)
        if hasattr(package, name):
            delattr(package, name)


def test_lbgnet_uses_best_epoch_when_saved(figures_module: Any, tmp_path: Path) -> None:
    zfile = figures_module.zfile
    (tmp_path / "quasarnet.keras").touch()
    assert zfile.get_qnet_model_path(tmp_path).name == "quasarnet.keras"  # no validation set: last epoch
    (tmp_path / "quasarnet_best.keras").touch()
    assert zfile.get_qnet_model_path(tmp_path).name == "quasarnet_best.keras"

    zfile.load_qnet_model(tmp_path)
    assert zfile.tf.keras.models.load_model.call_args.args == (tmp_path / "quasarnet_best.keras",)


@pytest.mark.parametrize("passed", [CLASS_NAMES, CLASS_NAMES[::-1]])
def test_zlbg_score_uses_the_class_order_of_the_classifier(
    figures_module: Any, tmp_path: Path, monkeypatch: pytest.MonkeyPatch, passed: list[str]
) -> None:
    """The label order passed by the caller must not change the score."""
    config_path = tmp_path / "zlbg" / "aug" / "classifier" / "classifier_config.yaml"
    config_path.parent.mkdir(parents=True)
    config_path.write_text(yaml.safe_dump({"class_names": CLASS_NAMES}))

    probabilities = np.array([[0.0, 0.0, 0.1, 0.2, 0.3, 0.25, 0.15, 0.0]])
    classifier = MagicMock()
    classifier.predict.return_value = probabilities
    figures_module.zfile.tf.keras.models.load_model.return_value = classifier
    knn = MagicMock()
    knn.predict.return_value = np.array([3.0])
    monkeypatch.setattr(figures_module, "load_knn_regressor", lambda *_: knn)
    monkeypatch.setattr(figures_module, "compute_zlbg_qz_flag", lambda *_, **__: (np.zeros(1), np.ones(1)))
    training = types.ModuleType("zlbg.training")
    training.embed_spectra = lambda *_, **__: np.zeros((1, 2))
    monkeypatch.setitem(sys.modules, "zlbg.training", training)

    out = figures_module.evaluate_zlbg_run(
        tmp_path, "aug", np.zeros((1, 4)), class_labels=passed, metric_name="default", score_transform="default",
        width=0.025, scale_z_by_1pz=True,
    )  # fmt: skip
    assert out["class_labels"] == CLASS_NAMES
    np.testing.assert_allclose(out["scores_class"], 0.3 + 0.25 + 0.15)
