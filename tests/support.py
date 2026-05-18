from __future__ import annotations

import importlib.util
import shutil
import sys
import tempfile
import types
from pathlib import Path
from typing import Any
from unittest import TestCase
from unittest.mock import patch

import numpy as np
import pandas as pd
import yaml


REPO_ROOT = Path(__file__).resolve().parents[1]
TRAIN_PATH = REPO_ROOT / "scripts" / "train.py"
OUT_ROOT = REPO_ROOT / "out"
INGESTOR_PATH = REPO_ROOT / "zlbg" / "ingestor.py"
CONSTANTS_PATH = REPO_ROOT / "zlbg" / "constants.py"


def make_out_dir(prefix: str) -> Path:
    """Create an isolated temporary output directory for a test."""
    OUT_ROOT.mkdir(parents=True, exist_ok=True)
    return Path(tempfile.mkdtemp(prefix=f"{prefix}-", dir=OUT_ROOT))


def cleanup_out_dir(path: Path) -> None:
    """Remove a test output directory if it still exists."""
    shutil.rmtree(path, ignore_errors=True)


def build_toy_run_configs(random_state: int = 123) -> dict[str, dict[str, Any]]:
    """Build the shared toy run configuration used by smoke tests."""
    return {
        "toy": {
            "no_aug_train": False,
            "no_aug_val": False,
            "no_aug_test": True,
            "mimic_vi_densities": False,
            "mimic_vi_use_unique_tids": False,
            "merge_val_with_train": False,
            "random_state": random_state,
        }
    }


def prepare_train_smoke_case(test_case: TestCase) -> tuple[Any, dict[str, Any], Path]:
    """Create an isolated train.py test bundle and register cleanup."""
    out_dir = make_out_dir(test_case._testMethodName)
    test_case.addCleanup(cleanup_out_dir, out_dir)
    return load_stubbed_train_bundle(out_dir)


def _make_split_frame(size: int, start_tid: int) -> pd.DataFrame:
    """Create a tiny split frame for smoke tests."""
    return pd.DataFrame(
        {
            "tids": np.arange(start_tid, start_tid + size),
            "gal_type": ["LBG"] * size,
            "is_aug": np.zeros(size, dtype=bool),
        }
    )


def _load_module(module_name: str, module_path: Path) -> Any:
    """Load a module from a file path under a temporary module name."""
    sys.modules.pop(module_name, None)
    spec = importlib.util.spec_from_file_location(module_name, module_path)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _build_train_stub_modules(
    out_dir: Path,
) -> tuple[dict[str, Any], Path, dict[str, Any]]:
    """Build stub modules used to import ``scripts/train.py`` cheaply."""
    state: dict[str, Any] = {
        "contrastive_train_calls": [],
        "quasarnet_fit_calls": [],
        "knn_calls": [],
        "classifier_calls": [],
        "save_model_calls": [],
    }

    def ensure_parent(path: str | Path) -> Path:
        resolved = Path(path)
        resolved.parent.mkdir(parents=True, exist_ok=True)
        return resolved

    class DummyHistory:
        def __init__(self, history: dict[str, list[float]]) -> None:
            self.history = history

    class DummyEncoder:
        def __init__(
            self,
            input_shape: tuple[int, ...] | None = None,
            reg_conv: float | None = None,
            proj_dim: int | None = None,
            verbosity: bool | None = None,
        ) -> None:
            self.input_shape = input_shape
            self.reg_conv = reg_conv
            self.proj_dim = proj_dim
            self.verbosity = verbosity

    class DummyContrastiveLearning:
        def __init__(
            self,
            model: DummyEncoder,
            ingestor: Any,
            temperature: float,
            seed: int,
            logger: Any = None,
        ) -> None:
            self.model = model
            self.ingestor = ingestor
            self.temperature = temperature
            self.seed = seed
            self.logger = logger

        def train(self, **kwargs: Any) -> dict[str, list[float]]:
            state["contrastive_train_calls"].append(kwargs)
            return {
                "train_loss": [1.0, 0.8],
                "val_loss": [1.1, 0.9],
            }

    class DummyAdam:
        def __init__(self, *args: Any, **kwargs: Any) -> None:
            self.args = args
            self.kwargs = kwargs

    class DummyModelCheckpoint:
        def __init__(self, filepath: str, **kwargs: Any) -> None:
            self.filepath = filepath
            self.kwargs = kwargs

    class DummyEarlyStopping:
        def __init__(self, **kwargs: Any) -> None:
            self.kwargs = kwargs

    class DummyQuasarNET:
        def __init__(self, input_shape: Any, nlines: int, boxes: int) -> None:
            self.input_shape = input_shape
            self.nlines = nlines
            self.boxes = boxes
            self.compile_kwargs: dict[str, Any] = {}

        def compile(self, **kwargs: Any) -> None:
            self.compile_kwargs = kwargs

        def fit(
            self,
            x: Any,
            y: Any,
            epochs: int,
            batch_size: int,
            sample_weight: Any,
            validation_data: Any,
            callbacks: list[Any],
            verbose: int,
        ) -> DummyHistory:
            state["quasarnet_fit_calls"].append(
                {
                    "epochs": epochs,
                    "batch_size": batch_size,
                    "validation_data": validation_data,
                    "callbacks": callbacks,
                    "verbose": verbose,
                }
            )
            for callback in callbacks:
                filepath = getattr(callback, "filepath", None)
                if filepath is not None:
                    ensure_parent(filepath).write_text("best-model", encoding="utf-8")
            history = {"loss": [1.3, 1.1], "val_loss": [1.4, 1.0]}
            return DummyHistory(history)

    def save_model(
        model: Any,
        path: str | Path,
        overwrite: bool = True,
        **kwargs: Any,
    ) -> None:
        del model, overwrite, kwargs
        output_path = ensure_parent(path)
        output_path.write_text("saved-model", encoding="utf-8")
        state["save_model_calls"].append(str(output_path))

    def load_model(path: str | Path, safe_mode: bool = False) -> DummyEncoder:
        del path, safe_mode
        return DummyEncoder()

    tf_module = types.ModuleType("tensorflow")
    tf_module.keras = types.SimpleNamespace(
        optimizers=types.SimpleNamespace(Adam=DummyAdam),
        callbacks=types.SimpleNamespace(
            Callback=object,
            ModelCheckpoint=DummyModelCheckpoint,
            EarlyStopping=DummyEarlyStopping,
        ),
        models=types.SimpleNamespace(save_model=save_model, load_model=load_model),
    )
    tf_module.config = types.SimpleNamespace(
        threading=types.SimpleNamespace(
            set_intra_op_parallelism_threads=lambda n: None,
            set_inter_op_parallelism_threads=lambda n: None,
        )
    )

    quasarnet_pkg = types.ModuleType("quasarnet")
    quasarnet_io = types.ModuleType("quasarnet.io_lbg")
    quasarnet_models = types.ModuleType("quasarnet.models")

    def objective(
        z: np.ndarray, y: np.ndarray, lines: list[str], nboxes: int
    ) -> tuple[list[np.ndarray], list[np.ndarray]]:
        del y
        n_samples = len(z)
        targets = [np.zeros((n_samples, nboxes), dtype=float) for _ in lines]
        weights = [np.ones(n_samples, dtype=float) for _ in lines]
        return targets, weights

    quasarnet_io.objective = objective
    quasarnet_models.QuasarNET = DummyQuasarNET
    quasarnet_models.custom_loss = object()
    quasarnet_pkg.io_lbg = quasarnet_io
    quasarnet_pkg.models = quasarnet_models

    zlbg_pkg = types.ModuleType("zlbg")
    zchar_module = types.ModuleType("zlbg.characteristics")
    zcon_module = types.ModuleType("zlbg.contrastive")
    zfile_module = types.ModuleType("zlbg.files")
    zing_module = types.ModuleType("zlbg.ingestor")
    ztrain_module = types.ModuleType("zlbg.training")
    zconst_module = types.ModuleType("zlbg.constants")

    model_root = out_dir / "models" / "model_3"
    data_dir = out_dir / "data" / "data_3"
    split_frames = {
        "train": _make_split_frame(6, 100),
        "val": _make_split_frame(3, 200),
        "test": _make_split_frame(2, 300),
    }
    base_config = {
        "ingestor": {"classification": "VI_spectype", "random_state": 123},
        "zlbg": {
            "temperature": 0.1,
            "seed": 123,
            "reg_conv": 0.0,
            "proj_dim": 128,
            "epochs": 2,
            "batch_size": 4,
            "learning_rate": 1e-3,
            "early_stopping_patience": 2,
            "balanced_batches": False,
            "balanced_n_zbins": 4,
            "classifier": {},
            "knn": {},
        },
        "quasarnet": {
            "nb_boxes": 4,
            "epochs": 2,
            "batch_size": 4,
            "early_stopping_patience": 2,
        },
    }

    class DummyIngestor:
        def __init__(self) -> None:
            self.lbg_lines = ["LYA", "CIV"]
            self.spectra_types = ["LBG", "LAE", "LBGEA", "QSO", "ELG"]

    def create_ingestor_from_config(config: dict[str, Any]) -> DummyIngestor:
        del config
        return DummyIngestor()

    def build_split_arrays(
        split_frames_arg: dict[str, pd.DataFrame],
        ingestor: Any,
        contract_labels: bool,
    ) -> dict[str, tuple[np.ndarray, ...]]:
        del ingestor, contract_labels
        arrays: dict[str, tuple[np.ndarray, ...]] = {}
        for split_name, frame in split_frames_arg.items():
            n_rows = len(frame)
            x = np.arange(n_rows * 8, dtype=float).reshape(n_rows, 8)
            y = np.zeros((n_rows, 5), dtype=float)
            if n_rows > 0:
                y[:, 0] = 1.0
            z = np.linspace(2.0, 3.0, n_rows, dtype=float)
            depth = np.full(n_rows, "1x", dtype=object)
            arrays[split_name] = (
                frame["tids"].to_numpy(),
                x,
                y,
                z,
                depth,
                np.zeros(n_rows, dtype=bool),
            )
        return arrays

    def get_model_input_array(model: Any, x: np.ndarray) -> np.ndarray:
        del model
        return x

    def build_contrastive_training_config(
        base_config_arg: dict[str, Any],
        shared_train_config: dict[str, Any],
    ) -> dict[str, Any]:
        del shared_train_config
        return {"train": base_config_arg["zlbg"]}

    def train_knn_regressors(**kwargs: Any) -> None:
        state["knn_calls"].append(kwargs)
        Path(kwargs["run_dir"]).mkdir(parents=True, exist_ok=True)

    def train_embedding_classifier(**kwargs: Any) -> None:
        state["classifier_calls"].append(kwargs)
        Path(kwargs["run_dir"]).mkdir(parents=True, exist_ok=True)

    def build_data_info(
        data_dir_arg: Path,
        data_number: int | None,
        split_frames_arg: dict[str, pd.DataFrame],
        shared_train_config: dict[str, Any],
        split_metadata: dict[str, Any],
    ) -> dict[str, Any]:
        del shared_train_config, split_metadata
        return {
            "data_dir": str(data_dir_arg),
            "data_number": data_number,
            "splits": list(split_frames_arg),
        }

    def maybe_contract_ingestor(ingestor: Any, contract_labels: bool) -> None:
        del ingestor, contract_labels

    def get_experiment_paths(model_index: int, data_number: int | None = None) -> dict[str, Path]:
        del model_index, data_number
        return {
            "data_dir": data_dir,
            "model_root": model_root,
            "zlbg_root": model_root / "zlbg",
            "lbgnet_root": model_root / "lbgnet",
        }

    def load_source_artifacts(
        data_number: int | None = None,
    ) -> tuple[Path, dict[str, Any], dict[str, np.ndarray]]:
        del data_number
        return data_dir, base_config, {"base": np.array([1, 2, 3])}

    def load_saved_split_frames(_data_dir: Path) -> dict[str, pd.DataFrame]:
        return split_frames

    def make_trainset_qnet(
        train_config: dict[str, Any],
        df_train: pd.DataFrame,
        df_val: pd.DataFrame,
        df_test: pd.DataFrame,
        ingestor: Any,
    ) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, dict[str, int]]:
        del train_config, ingestor
        metadata = {
            "n_train_final": len(df_train),
            "n_val_final": len(df_val),
            "n_test_final": len(df_test),
        }
        return df_train.copy(), df_val.copy(), df_test.copy(), metadata

    def save_yaml(payload: dict[str, Any], output_path: Path) -> None:
        output_path.parent.mkdir(parents=True, exist_ok=True)
        with open(output_path, "w", encoding="utf-8") as handle:
            yaml.safe_dump(payload, handle, sort_keys=False)

    def build_ids_description(
        base_ids_description: dict[str, np.ndarray],
        split_frames_arg: dict[str, pd.DataFrame],
    ) -> dict[str, int]:
        del base_ids_description
        return {
            "n_train": len(split_frames_arg["train"]),
            "n_val": len(split_frames_arg["val"]),
        }

    def save_ids_description(payload: dict[str, Any], output_path: Path) -> None:
        output_path.parent.mkdir(parents=True, exist_ok=True)
        np.savez(output_path, **payload)

    def plot_training_summary(
        split_frames: dict[str, pd.DataFrame],
        losses: dict[str, list[float]],
        run_name: str,
        save_path: Path,
    ) -> None:
        del split_frames, losses, run_name
        ensure_parent(save_path).touch()

    zchar_module.plot_training_summary = plot_training_summary
    zcon_module.twin_encoder = DummyEncoder
    zcon_module.ContrastiveLearning = DummyContrastiveLearning
    zfile_module.get_experiment_paths = get_experiment_paths
    zfile_module.load_source_artifacts = load_source_artifacts
    zfile_module.load_saved_split_frames = load_saved_split_frames
    zfile_module.make_trainset_qnet = make_trainset_qnet
    zfile_module.save_yaml = save_yaml
    zfile_module.build_ids_description = build_ids_description
    zfile_module.save_ids_description = save_ids_description
    zing_module.create_ingestor_from_config = create_ingestor_from_config
    ztrain_module.build_split_arrays = build_split_arrays
    ztrain_module.get_model_input_array = get_model_input_array
    ztrain_module.build_contrastive_training_config = build_contrastive_training_config
    ztrain_module.train_knn_regressors = train_knn_regressors
    ztrain_module.train_embedding_classifier = train_embedding_classifier
    ztrain_module.build_data_info = build_data_info
    ztrain_module.maybe_contract_ingestor = maybe_contract_ingestor
    zconst_module.DEFAULT_ZLBG_CONFIG = {
        "temperature": 0.1,
        "seed": 123,
        "reg_conv": 0.0,
        "proj_dim": 128,
        "epochs": 2,
        "batch_size": 4,
        "learning_rate": 1e-3,
        "early_stopping_patience": 2,
        "balanced_batches": False,
        "balanced_n_zbins": 4,
    }
    zconst_module.DEFAULT_QUASARNET_CONFIG = {
        "nb_boxes": 4,
        "epochs": 2,
        "batch_size": 4,
        "early_stopping_patience": 2,
        "seed": 123,
    }
    zconst_module.DEFAULT_SHARED_TRAINING_CONFIGS = {
        **build_toy_run_configs(),
    }
    zconst_module.ZLBG_TRAIN_STAGES = ("encoder", "knn", "classifier")

    module_overrides = {
        "tensorflow": tf_module,
        "quasarnet": quasarnet_pkg,
        "quasarnet.io_lbg": quasarnet_io,
        "quasarnet.models": quasarnet_models,
        "zlbg": zlbg_pkg,
        "zlbg.characteristics": zchar_module,
        "zlbg.contrastive": zcon_module,
        "zlbg.files": zfile_module,
        "zlbg.ingestor": zing_module,
        "zlbg.training": ztrain_module,
        "zlbg.constants": zconst_module,
    }
    return state, model_root, module_overrides


def load_stubbed_train_bundle(out_dir: Path) -> tuple[Any, dict[str, Any], Path]:
    """Load ``scripts/train.py`` with stubbed heavy dependencies."""
    state, model_root, module_overrides = _build_train_stub_modules(out_dir)
    with patch.dict(sys.modules, module_overrides):
        module = _load_module("desi_lbg_test_train", TRAIN_PATH)
    return module, state, model_root


def load_stubbed_ingestor_module(out_dir: Path) -> Any:
    """Load ``zlbg.ingestor`` with lightweight dependency stubs."""
    tf_module = types.ModuleType("tensorflow")
    fitsio_module = types.ModuleType("fitsio")

    astropy_pkg = types.ModuleType("astropy")
    astropy_io = types.ModuleType("astropy.io")
    astropy_fits = types.ModuleType("astropy.io.fits")
    astropy_table = types.ModuleType("astropy.table")
    astropy_table.Table = object
    astropy_stats = types.ModuleType("astropy.stats")
    astropy_stats.sigma_clip = lambda arr, *args, **kwargs: arr

    scipy_pkg = types.ModuleType("scipy")
    scipy_interpolate = types.ModuleType("scipy.interpolate")

    def interp1d(
        x: np.ndarray,
        y: np.ndarray,
        bounds_error: bool = False,
        fill_value: float | tuple[float, float] = -1,
    ):
        del bounds_error
        x_arr = np.asarray(x, dtype=float)
        y_arr = np.asarray(y, dtype=float)
        if np.isscalar(fill_value):
            left = right = float(fill_value)
        else:
            left, right = fill_value

        def _call(x_new: np.ndarray) -> np.ndarray:
            return np.interp(
                np.asarray(x_new, dtype=float),
                x_arr,
                y_arr,
                left=left,
                right=right,
            )

        return _call

    scipy_interpolate.interp1d = interp1d

    zlbg_pkg = types.ModuleType("zlbg")
    zfile_module = types.ModuleType("zlbg.files")
    zfile_module.get_datasets_dir = lambda: out_dir / "datasets"

    constants_module = _load_module("desi_lbg_test_constants", CONSTANTS_PATH)
    module_overrides = {
        "tensorflow": tf_module,
        "fitsio": fitsio_module,
        "astropy": astropy_pkg,
        "astropy.io": astropy_io,
        "astropy.io.fits": astropy_fits,
        "astropy.table": astropy_table,
        "astropy.stats": astropy_stats,
        "scipy": scipy_pkg,
        "scipy.interpolate": scipy_interpolate,
        "zlbg": zlbg_pkg,
        "zlbg.files": zfile_module,
        "zlbg.constants": constants_module,
    }
    with patch.dict(sys.modules, module_overrides):
        return _load_module("desi_lbg_test_ingestor", INGESTOR_PATH)
