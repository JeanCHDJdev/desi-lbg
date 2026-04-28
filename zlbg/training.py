"""Training utilities shared by the contrastive (zlbg) and lbgnet backends.

Helpers for embedding, weight-matrix construction, split-array conversion,
and the downstream KNN / classifier heads live here so that
``scripts/train.py`` stays slim.
"""

from __future__ import annotations

import copy
import logging
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import tensorflow as tf
import pandas as pd
from sklearn.neighbors import KNeighborsRegressor
from tensorflow.keras import callbacks, layers, models, regularizers

import zlbg.files as zfile
import zlbg.ingestor as zing
from zlbg.constants import LBG_LIKE_TYPES, CONTRACTED_SPECTRA_TYPES

logger = logging.getLogger(__name__)


def get_model_input_array(model: tf.keras.Model, X: np.ndarray) -> np.ndarray:
    """Match a spectra array to the Keras model input rank."""
    input_shape = model.input_shape
    if isinstance(input_shape, list):
        input_shape = input_shape[0]
    if input_shape is None:
        return X
    expected_rank = len(input_shape)
    if expected_rank == 3 and X.ndim == 2:
        return X[..., None]
    if expected_rank == 2 and X.ndim == 3 and X.shape[-1] == 1:
        return X[..., 0]
    return X


def embed_spectra(model: tf.keras.Model, X: np.ndarray) -> np.ndarray:
    """Run a saved contrastive encoder on a spectra matrix."""
    model_input = get_model_input_array(model, X)
    embeddings = model.predict(model_input, verbose=0)
    if hasattr(embeddings, "numpy"):
        return embeddings.numpy()
    return np.asarray(embeddings)


def build_split_arrays(
    split_frames: dict[str, pd.DataFrame],
    ingestor: zing.LBGIngestor,
    contract_labels: bool,
) -> dict[
    str, tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]
]:
    """Convert split DataFrames to the standard array tuples."""
    arrays: dict[str, tuple] = {}
    for split_name, frame in split_frames.items():
        arrays[split_name] = zfile.dataframe_to_split_arrays(
            frame,
            ingestor=ingestor,
            contract_labels=contract_labels,
        )
    return arrays


def maybe_contract_ingestor(
    ingestor: zing.LBGIngestor,
    contract_labels: bool,
) -> None:
    """Align the ingestor metadata with the contracted QuasarNET label set."""
    if contract_labels:
        ingestor.classification = "VI_CLASS"
        ingestor.spectra_types = CONTRACTED_SPECTRA_TYPES.copy()


def build_weight_matrix(
    spectra_types: list[str],
    contract_labels: bool,
    relationships: list | dict | None = None,
) -> list[list[float]]:
    """Build the class-relationship weight matrix.

    Defaults to the identity matrix. If ``relationships`` is provided, applies
    symmetric off-diagonal weights between named spectra classes.

    Args:
        spectra_types: Ordered list of class names (matches ingestor).
        contract_labels: If True, returns the identity matrix unconditionally.
        relationships: Optional user-defined off-diagonal weights. Accepted forms:
            - list of triples: ``[[name_a, name_b, weight], ...]``
            - dict keyed by tuple: ``{(name_a, name_b): weight, ...}``

    Returns:
        Symmetric weight matrix as a nested list.
    """
    weight_matrix = np.eye(len(spectra_types), dtype=float)
    if contract_labels or not relationships:
        return weight_matrix.tolist()

    if isinstance(relationships, dict):
        items = [(a, b, w) for (a, b), w in relationships.items()]
    else:
        items = [tuple(item) for item in relationships]

    for left_name, right_name, value in items:
        assert left_name in spectra_types, (
            f"Relationship class '{left_name}' not in spectra_types {spectra_types}"
        )
        assert right_name in spectra_types, (
            f"Relationship class '{right_name}' not in spectra_types {spectra_types}"
        )
        left = spectra_types.index(left_name)
        right = spectra_types.index(right_name)
        weight_matrix[left, right] = float(value)
        weight_matrix[right, left] = float(value)

    return weight_matrix.tolist()


def build_contrastive_training_config(
    base_config: dict[str, Any],
    shared_train_config: dict[str, Any],
) -> dict[str, Any]:
    """Create the saved ``training_config.yaml`` payload for a contrastive run."""
    zlbg_config = copy.deepcopy(base_config.get("zlbg", {}))
    train_config = copy.deepcopy(base_config.get("train", {}))
    ingestor_config = copy.deepcopy(base_config.get("ingestor", {}))

    contract_labels = bool(ingestor_config.get("contract_labels", False))
    ingestor_obj = zing.create_ingestor_from_config(ingestor_config)
    train_config.setdefault(
        "weight_matrix",
        build_weight_matrix(
            ingestor_obj.spectra_types,
            contract_labels=contract_labels,
            relationships=zlbg_config.get("relationships"),
        ),
    )

    _ZLBG_TRAIN_KEYS = (
        "epochs", "batch_size", "learning_rate",
        "early_stopping_patience", "delta_z", "sigma_z",
    )
    for key in _ZLBG_TRAIN_KEYS:
        if key in zlbg_config:
            train_config.setdefault(key, zlbg_config[key])

    return {
        "backend": "zlbg",
        "temperature": zlbg_config.get("temperature", 0.1),
        "seed": zlbg_config.get("seed", 123),
        "train": train_config,
        "ingestor": ingestor_config,
        "zlbg": zlbg_config,
        "shared_train_config": copy.deepcopy(shared_train_config),
    }


def train_knn_regressors(
    model: tf.keras.Model,
    ingestor: zing.LBGIngestor,
    train_arrays: tuple[np.ndarray, ...],
    run_dir: Path,
    run_logger: logging.Logger,
) -> None:
    """Train the single KNN redshift regressor used downstream."""
    _, X_train, Y_train, z_train, _, _ = train_arrays
    is_lbg_like = ingestor.which_type(Y_train, LBG_LIKE_TYPES)
    X_lbg = X_train[is_lbg_like]
    z_lbg = z_train[is_lbg_like]

    if X_lbg.size == 0:
        raise ValueError("No LBG-like rows are available to fit the KNN regressor.")

    embeddings = embed_spectra(model, X_lbg)
    # SupCon embeddings live on (or near) the unit sphere -> cosine metric is
    # geometrically consistent. Distance weighting amplifies near neighbours.
    knn = KNeighborsRegressor(n_neighbors=40, weights="distance", metric="cosine")
    knn.fit(embeddings, z_lbg)
    run_dir.mkdir(parents=True, exist_ok=True)
    out_path = run_dir / "knn_regressor.joblib"
    joblib.dump(knn, out_path)
    run_logger.info("Saved global KNN regressor to %s", out_path)


def train_embedding_classifier(
    model: tf.keras.Model,
    ingestor: zing.LBGIngestor,
    train_arrays: tuple[np.ndarray, ...],
    val_arrays: tuple[np.ndarray, ...] | None,
    test_arrays: tuple[np.ndarray, ...],
    run_dir: Path,
    run_logger: logging.Logger,
) -> None:
    """Train the MLP classifier head used during zlbg validation."""
    _, X_train, Y_train, _, _, _ = train_arrays
    _, X_test, Y_test, _, _, _ = test_arrays

    X_train_emb = embed_spectra(model, X_train)
    X_test_emb = embed_spectra(model, X_test)
    y_train = np.argmax(Y_train, axis=1)
    y_test = np.argmax(Y_test, axis=1)

    X_val_emb: np.ndarray | None = None
    y_val: np.ndarray | None = None
    if val_arrays is not None:
        _, X_val, Y_val, _, _, _ = val_arrays
        if len(X_val) > 0:
            X_val_emb = embed_spectra(model, X_val)
            y_val = np.argmax(Y_val, axis=1)

    num_classes = len(ingestor.spectra_types)
    # Small head on top of contrastive embeddings (effectively a regularized
    # linear probe). A single hidden layer keeps generalisation tied to the
    # quality of the embeddings rather than to head capacity.
    classifier = models.Sequential(
        [
            layers.Input(shape=(X_train_emb.shape[1],)),
            layers.Dense(
                64, activation="gelu", kernel_regularizer=regularizers.l2(1e-4)
            ),
            layers.Dropout(0.3),
            layers.Dense(num_classes, activation="softmax"),
        ]
    )
    classifier.compile(
        optimizer=tf.keras.optimizers.Adam(learning_rate=1e-3),
        loss="sparse_categorical_crossentropy",
        metrics=["accuracy"],
    )

    classes_present, _ = np.unique(y_train, return_counts=True)
    assert classes_present.min() >= 0 and classes_present.max() < num_classes, (
        f"y_train labels {classes_present} fall outside [0, {num_classes}); "
        f"ingestor.spectra_types ({list(ingestor.spectra_types)}) and label "
        f"encoding are misaligned."
    )

    clf_config = {
        "epochs": 30,
        "batch_size": 256,
        "learning_rate": 1e-3,
        "num_classes": num_classes,
        "class_names": list(ingestor.spectra_types),
        "early_stopping_patience": 5,
    }
    fit_kwargs: dict[str, Any] = {
        "x": X_train_emb,
        "y": y_train,
        "epochs": clf_config["epochs"],
        "batch_size": clf_config["batch_size"],
        "verbose": 1,
    }
    callback_list: list[callbacks.Callback] = []
    if X_val_emb is not None and y_val is not None:
        fit_kwargs["validation_data"] = (X_val_emb, y_val)
        callback_list.append(
            callbacks.EarlyStopping(
                monitor="val_loss",
                patience=clf_config["early_stopping_patience"],
                restore_best_weights=True,
            )
        )
    if callback_list:
        fit_kwargs["callbacks"] = callback_list

    history = classifier.fit(**fit_kwargs)
    test_loss, test_acc = classifier.evaluate(X_test_emb, y_test, verbose=0)
    run_logger.info("Classifier test accuracy: %.4f", test_acc)

    run_dir.mkdir(parents=True, exist_ok=True)
    model_path = run_dir / "classifier.keras"
    tf.keras.models.save_model(classifier, model_path, overwrite=True)
    np.savez(run_dir / "classifier_history.npz", **history.history)
    zfile.save_yaml(
        {**clf_config, "test_loss": float(test_loss), "test_accuracy": float(test_acc)},
        run_dir / "classifier_config.yaml",
    )
    run_logger.info("Saved classifier model to %s", model_path)


def build_data_info(
    data_dir: Path,
    data_number: int | None,
    split_frames: dict[str, pd.DataFrame],
    shared_train_config: dict[str, Any],
    split_metadata: dict[str, Any],
) -> dict[str, Any]:
    """Build the ``data_info.yaml`` payload logged per run."""
    info: dict[str, Any] = {
        "data_directory": str(data_dir),
        "data_number": data_number if data_number is not None else "fiducial",
        "shared_train_config": copy.deepcopy(shared_train_config),
        "split_metadata": copy.deepcopy(split_metadata),
        "splits": {},
    }
    for name, frame in split_frames.items():
        counts = frame["gal_type"].astype(str).value_counts().to_dict()
        info["splits"][name] = {
            "n_rows": int(len(frame)),
            "n_unique_tids": int(frame["tids"].nunique()),
            "class_counts": {k: int(v) for k, v in counts.items()},
        }
    return info
