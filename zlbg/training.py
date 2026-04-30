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
from zlbg.constants import (
    LBG_LIKE_TYPES,
    CONTRACTED_SPECTRA_TYPES,
    DEFAULT_KNN_CONFIG,
    DEFAULT_CLASSIFIER_CONFIG,
)

logger = logging.getLogger(__name__)


@tf.keras.utils.register_keras_serializable(package="zlbg")
class SparseFocalLoss(tf.keras.losses.Loss):
    """Sparse focal loss (Lin et al. 2017): ``-(1 - p_t)^gamma * log(p_t)``.

    Targets are integer class ids (sparse), predictions are softmax probabilities.
    Compatible with Keras ``class_weight`` (multiplied on top by ``fit``).
    """

    def __init__(self, gamma: float = 2.0, name: str = "sparse_focal_loss", **kwargs):
        super().__init__(name=name, **kwargs)
        self.gamma = float(gamma)

    def call(self, y_true, y_pred):  # type: ignore[override]
        y_true = tf.cast(tf.reshape(y_true, [-1]), tf.int32)
        p_t = tf.gather(y_pred, y_true[:, None], batch_dims=1)[:, 0]
        p_t = tf.clip_by_value(p_t, 1e-7, 1.0 - 1e-7)
        return -tf.pow(1.0 - p_t, self.gamma) * tf.math.log(p_t)

    def get_config(self) -> dict:  # type: ignore[override]
        return {**super().get_config(), "gamma": self.gamma}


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


def embed_spectra(
    model: tf.keras.Model,
    X: np.ndarray,
    which: str = "repr",
) -> np.ndarray:
    """Run a saved contrastive encoder on a spectra matrix.

    Parameters
    ----------
    model : tf.keras.Model
        Contrastive encoder. Its main output is the L2-normalized projection
        used by the SupCon loss.
    X : np.ndarray
        Input spectra (rank 2 or 3).
    which : {"repr", "proj"}
        ``"repr"`` (default) extracts the *representation* (post-BN,
        post-ReLU activation of the backbone, before the projection head).
        This is the recommended input for downstream classifiers / kNN per
        SimCLR/SupCon best practice. ``"proj"`` returns the L2-normalized
        projection embedding (the model's main output).
    """
    assert which in ("repr", "proj"), f"which must be 'repr' or 'proj', got {which!r}"
    model_input = get_model_input_array(model, X)
    if which == "repr":
        # Lazily build a sub-model that exposes the representation. Imported
        # here to avoid a hard import-time dependency in modules that only
        # need ``embed_spectra(..., which='proj')``.
        from zlbg.contrastive import get_representation_model

        repr_model = get_representation_model(model)
        embeddings = repr_model.predict(model_input, verbose=0)
    else:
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
        "balanced_batches", "balanced_n_zbins",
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
    knn_config: dict[str, Any] | None = None,
) -> None:
    """Train the single KNN redshift regressor used downstream.

    Args:
        knn_config: Optional overrides. Keys (with defaults):
            ``n_neighbors`` (40), ``weights`` ("distance"),
            ``metric`` ("cosine"), ``algorithm`` ("auto"),
            ``leaf_size`` (30), ``p`` (2).
    """
    cfg: dict[str, Any] = copy.deepcopy(DEFAULT_KNN_CONFIG)
    if knn_config:
        cfg.update(knn_config)

    _, X_train, Y_train, z_train, _, _ = train_arrays
    is_lbg_like = ingestor.which_type(Y_train, LBG_LIKE_TYPES)
    X_lbg = X_train[is_lbg_like]
    z_lbg = z_train[is_lbg_like]

    if X_lbg.size == 0:
        raise ValueError("No LBG-like rows are available to fit the KNN regressor.")

    embeddings = embed_spectra(model, X_lbg, which=str(cfg.get("embed_layer", "repr")))
    # SupCon embeddings live on (or near) the unit sphere -> cosine metric is
    # geometrically consistent by default. Distance weighting amplifies near
    # neighbours.
    knn = KNeighborsRegressor(
        n_neighbors=int(cfg["n_neighbors"]),
        weights=str(cfg["weights"]),
        metric=str(cfg["metric"]),
        algorithm=str(cfg["algorithm"]),
        leaf_size=int(cfg["leaf_size"]),
        p=int(cfg["p"]),
    )
    knn.fit(embeddings, z_lbg)
    run_dir.mkdir(parents=True, exist_ok=True)
    out_path = run_dir / "knn_regressor.joblib"
    joblib.dump(knn, out_path)
    zfile.save_yaml(
        {**cfg, "n_train": int(X_lbg.shape[0]), "embedding_dim": int(embeddings.shape[1])},
        run_dir / "knn_config.yaml",
    )
    run_logger.info("Saved global KNN regressor to %s", out_path)


def train_embedding_classifier(
    model: tf.keras.Model,
    ingestor: zing.LBGIngestor,
    train_arrays: tuple[np.ndarray, ...],
    val_arrays: tuple[np.ndarray, ...] | None,
    test_arrays: tuple[np.ndarray, ...],
    run_dir: Path,
    run_logger: logging.Logger,
    classifier_config: dict[str, Any] | None = None,
) -> None:
    """Train the MLP classifier head used during zlbg validation.

    Args:
        classifier_config: Optional overrides for the classifier
            architecture and fit. Keys (with defaults):
            ``epochs`` (30), ``batch_size`` (256), ``learning_rate`` (1e-3),
            ``early_stopping_patience`` (5), ``hidden_dims`` ([128, 64]),
            ``dropout`` (0.3), ``l2`` (1e-4),
            ``class_weight_strategy`` ("inverse_freq" | "balanced" | "none"),
            ``class_weight_cap`` (10.0; only used by "inverse_freq").
    """
    cfg: dict[str, Any] = copy.deepcopy(DEFAULT_CLASSIFIER_CONFIG)
    if classifier_config:
        cfg.update(classifier_config)

    _, X_train, Y_train, _, _, _ = train_arrays
    _, X_test, Y_test, _, _, _ = test_arrays

    which = str(cfg.get("embed_layer", "repr"))
    X_train_emb = embed_spectra(model, X_train, which=which)
    X_test_emb = embed_spectra(model, X_test, which=which)
    y_train = np.argmax(Y_train, axis=1)
    y_test = np.argmax(Y_test, axis=1)

    X_val_emb: np.ndarray | None = None
    y_val: np.ndarray | None = None
    if val_arrays is not None:
        _, X_val, Y_val, _, _, _ = val_arrays
        if len(X_val) > 0:
            X_val_emb = embed_spectra(model, X_val, which=which)
            y_val = np.argmax(Y_val, axis=1)

    num_classes = len(ingestor.spectra_types)
    # MLP head on top of the contrastive *representation* (pre-projection).
    # Wider than a strict linear probe because the representation is ~100-d
    # and we need to absorb non-linear class boundaries; depth is kept small
    # so generalisation stays driven by the contrastive features rather than
    # head capacity.
    head_layers: list[Any] = [layers.Input(shape=(X_train_emb.shape[1],))]
    for hidden in cfg["hidden_dims"]:
        head_layers.append(
            layers.Dense(
                int(hidden),
                activation="gelu",
                kernel_regularizer=regularizers.l2(float(cfg["l2"])),
            )
        )
        head_layers.append(layers.Dropout(float(cfg["dropout"])))
    head_layers.append(layers.Dense(num_classes, activation="softmax"))
    classifier = models.Sequential(head_layers)
    loss_type = str(cfg.get("loss_type", "cross_entropy")).lower()
    focal_gamma = float(cfg.get("focal_gamma", 2.0))
    assert loss_type in ("cross_entropy", "focal"), (
        f"Unknown loss_type {loss_type!r}"
    )
    if loss_type == "focal":
        loss_fn = SparseFocalLoss(gamma=focal_gamma)
    else:
        loss_fn = "sparse_categorical_crossentropy"
    classifier.compile(
        optimizer=tf.keras.optimizers.Adam(learning_rate=float(cfg["learning_rate"])),
        loss=loss_fn,
        metrics=["accuracy"],
    )

    classes_present, counts = np.unique(y_train, return_counts=True)
    assert classes_present.min() >= 0 and classes_present.max() < num_classes, (
        f"y_train labels {classes_present} fall outside [0, {num_classes}); "
        f"ingestor.spectra_types ({list(ingestor.spectra_types)}) and label "
        f"encoding are misaligned."
    )

    strategy = str(cfg["class_weight_strategy"]).lower()
    assert strategy in ("inverse_freq", "balanced", "none"), (
        f"Unknown class_weight_strategy {strategy!r}"
    )
    # Keras requires `class_weight` to have keys for every class id in
    # [0, num_classes). Absent classes get weight 1.0 (neutral); they
    # contribute nothing to the loss anyway since no samples carry their id.
    class_weight: dict[int, float] | None
    if strategy == "none":
        class_weight = None
    else:
        # Both branches use the same inverse-frequency formula; the only
        # difference is whether we cap individual weights (avoids letting a
        # tiny class dominate the gradient).
        raw = counts.sum() / (len(classes_present) * counts)
        if strategy == "inverse_freq":
            raw = np.minimum(raw, float(cfg["class_weight_cap"]))
        class_weight = {i: 1.0 for i in range(num_classes)}
        class_weight.update(
            {int(c): float(w) for c, w in zip(classes_present, raw)}
        )
    run_logger.info("Classifier class weights (%s): %s", strategy, class_weight)

    clf_config = {
        "epochs": int(cfg["epochs"]),
        "batch_size": int(cfg["batch_size"]),
        "learning_rate": float(cfg["learning_rate"]),
        "num_classes": num_classes,
        "class_names": list(ingestor.spectra_types),
        "early_stopping_patience": int(cfg["early_stopping_patience"]),
        "hidden_dims": list(cfg["hidden_dims"]),
        "dropout": float(cfg["dropout"]),
        "l2": float(cfg["l2"]),
        "class_weight_strategy": strategy,
        "class_weight_cap": float(cfg["class_weight_cap"]),
        "loss_type": loss_type,
        "focal_gamma": focal_gamma,
    }
    fit_kwargs: dict[str, Any] = {
        "x": X_train_emb,
        "y": y_train,
        "epochs": clf_config["epochs"],
        "batch_size": clf_config["batch_size"],
        "verbose": 1,
    }
    if class_weight is not None:
        fit_kwargs["class_weight"] = class_weight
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
        {
            **clf_config,
            "test_loss": float(test_loss),
            "test_accuracy": float(test_acc),
            "class_weight": class_weight,
        },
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
