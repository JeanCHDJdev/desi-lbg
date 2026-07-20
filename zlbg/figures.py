"""Generate validation figures for trained zlbg and lbgnet models.

This module provides figure-generating functions that operate on saved model
artifacts following the layout in ``TRAINING_STRUCTURE.md``.  Each function
takes a :class:`PlotManager`, a model index, a run name, and pre-loaded
artifacts and produces publication-quality figures under the PlotManager root.

Usage
-----
    from zlbg.figures import ModelFigures
    mf = ModelFigures(model_dir="models/fiducial")
    mf.plot_training_losses("aug")
    mf.plot_classifier_history("aug")
    mf.plot_redshift_hexbin("aug")
    mf.plot_purity_efficiency_curves("aug")
"""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Any, Sequence

import joblib
import numpy as np
import pandas as pd
import yaml

import zlbg.files as zfile
import zlbg.diagnostics as zdiag
from coruscant.plots import PlotManager

from quasarnet.models import custom_loss
from quasarnet.utils_lbg import process_preds

from zlbg.constants import (
    CLASS_LABEL_ALIASES,
    CONTAMINANT_TYPES,
    DEFAULT_RUN_COLORS,
    LBG_LIKE_TYPES,
    METRIC_DEFINITIONS,
    MetricDefinition,
    RUN_LABEL_ALIASES,
)

logger = logging.getLogger(__name__)


def _get_run_colors(run_names: list[str]) -> dict[str, str]:
    """Assign a unique color to each run name."""
    return {name: DEFAULT_RUN_COLORS[i % len(DEFAULT_RUN_COLORS)] for i, name in enumerate(run_names)}


def _format_run_label(run_name: str) -> str:
    """Convert run name into a human-readable plot label."""
    if run_name in RUN_LABEL_ALIASES:
        return RUN_LABEL_ALIASES[run_name]
    return run_name.replace("_", " ").title()


def get_run_dir(model_dir: Path | str, run_name: str, backend: str = "zlbg") -> Path:
    """Return the run directory for a backend and run name.

    Parameters
    ----------
    model_dir : Path | str
        Root directory of the experiment (contains ``training_config.yaml``).
    run_name : str
        Name of the training run variant.
    backend : str
        ``"zlbg"`` or ``"lbgnet"``.

    Returns
    -------
    Path
        Resolved directory path.
    """
    return Path(model_dir) / backend / run_name


def load_training_losses(model_dir: Path | str, run_name: str) -> dict[str, np.ndarray]:
    """Load contrastive training losses from ``training/training_losses.npz``.

    Parameters
    ----------
    model_index : int
        Model experiment index.
    run_name : str
        Run name.

    Returns
    -------
    dict[str, np.ndarray]
        Dictionary with ``train_loss`` and ``val_loss`` arrays.
    """
    path = get_run_dir(model_dir, run_name) / "training" / "training_losses.npz"
    assert path.exists(), f"Missing training losses: {path}"
    with np.load(path) as npz:
        return {k: npz[k] for k in npz.files}


def load_classifier_history(model_dir: Path | str, run_name: str) -> dict[str, np.ndarray]:
    """Load classifier training history from ``classifier/classifier_history.npz``.

    Parameters
    ----------
    model_index : int
        Model experiment index.
    run_name : str
        Run name.

    Returns
    -------
    dict[str, np.ndarray]
        Keys typically include ``loss``, ``accuracy``, ``val_loss``, ``val_accuracy``.
    """
    path = get_run_dir(model_dir, run_name) / "classifier" / "classifier_history.npz"
    assert path.exists(), f"Missing classifier history: {path}"
    with np.load(path) as npz:
        return {k: npz[k] for k in npz.files}


def load_knn_regressor(model_dir: Path | str, run_name: str) -> Any:
    """Load the KNN redshift regressor from ``redshifts/knn_regressor.joblib``.

    Parameters
    ----------
    model_index : int
        Model experiment index.
    run_name : str
        Run name.

    Returns
    -------
    object
        Fitted scikit-learn KNN regressor.
    """
    path = get_run_dir(model_dir, run_name) / "redshifts" / "knn_regressor.joblib"
    assert path.exists(), f"Missing KNN regressor: {path}"
    return joblib.load(path)


def load_classifier_config(model_dir: Path | str, run_name: str) -> dict[str, Any]:
    """Load classifier config from ``classifier/classifier_config.yaml``.

    Parameters
    ----------
    model_index : int
        Model experiment index.
    run_name : str
        Run name.

    Returns
    -------
    dict
        Classifier configuration.
    """
    path = get_run_dir(model_dir, run_name) / "classifier" / "classifier_config.yaml"
    assert path.exists(), f"Missing classifier config: {path}"
    with open(path, "r", encoding="utf-8") as fh:
        return yaml.safe_load(fh) or {}


def load_data_info(model_dir: Path | str, run_name: str) -> dict[str, Any]:
    """Load ``training/data_info.yaml`` for a given run.

    Parameters
    ----------
    model_index : int
        Model experiment index.
    run_name : str
        Run name.

    Returns
    -------
    dict
        Data info payload.
    """
    path = get_run_dir(model_dir, run_name) / "training" / "data_info.yaml"
    assert path.exists(), f"Missing data_info.yaml: {path}"
    with open(path, "r", encoding="utf-8") as fh:
        return yaml.safe_load(fh) or {}


def load_lbgnet_history(model_dir: Path | str, run_name: str) -> dict[str, np.ndarray]:
    """Load lbgnet training history from ``backend/quasarnet_history.npz``.

    Parameters
    ----------
    model_index : int
        Model experiment index.
    run_name : str
        Run name.

    Returns
    -------
    dict[str, np.ndarray]
        Dictionary containing the saved Keras history arrays.
    """
    path = get_run_dir(model_dir, run_name, backend="lbgnet") / "backend" / "quasarnet_history.npz"
    assert path.exists(), f"Missing lbgnet history: {path}"
    with np.load(path) as npz:
        return {k: npz[k] for k in npz.files}


def load_lbgnet_config(model_dir: Path | str, run_name: str) -> dict[str, Any]:
    """Load lbgnet config from ``training/quasarnet_config.yaml``.

    Parameters
    ----------
    model_index : int
        Model experiment index.
    run_name : str
        Run name.

    Returns
    -------
    dict[str, Any]
        Saved QuasarNET training metadata.
    """
    path = get_run_dir(model_dir, run_name, backend="lbgnet") / "training" / "quasarnet_config.yaml"
    assert path.exists(), f"Missing lbgnet config: {path}"
    with open(path, "r", encoding="utf-8") as fh:
        return yaml.safe_load(fh) or {}


def describe_zlbg_metric(metric_name: str = "default") -> str:
    """Return a compact human-readable description of a zlbg score.

    Parameters
    ----------
    metric_name : str
        Named metric definition.

    Returns
    -------
    str
        Short description of the score construction.
    """
    definition = _resolve_metric_definition(metric_name)
    good = ", ".join(definition["good"])
    bad = ", ".join(definition["bad"])
    if definition["score_mode"] == "logsumexp_margin":
        return f"renorm01(logsumexp([{good}]) - logsumexp([{bad}]))"
    if definition["score_mode"] == "max_minus_max":
        return f"0.5 * (1 + max([{good}]) - max([{bad}]))"
    if definition["score_mode"] == "grouped_fraction":
        return f"sum([{good}]) / (sum([{good}]) + sum([{bad}]))"
    if definition["score_mode"] == "sum_minus_max":
        return f"0.5 * (1 + sum([{good}]) - max([{bad}]))"
    return f"max([{good}]) * (1 - max([{bad}]))"


def _logsumexp_probability_extreme(n_terms: int, *, maximize: bool) -> float:
    """Return an extremal logsumexp value for a probability group.

    Under normalized class probabilities, a group's logsumexp is minimized when
    all entries are zero and maximized when one entry is one and the rest are
    zero.
    """
    if n_terms <= 0:
        return 0.0

    values = np.zeros(n_terms, dtype=float)
    if maximize:
        values[0] = 1.0
    return float(np.logaddexp.reduce(values))


def compute_zlbg_metric(
    y_pred_probs: np.ndarray,
    class_labels: Sequence[str],
    metric_name: str = "default",
) -> np.ndarray:
    """Build a scalar zlbg confidence score from classifier probabilities.

    Parameters
    ----------
    y_pred_probs : np.ndarray
        Array of shape ``(n_samples, n_classes)`` containing classifier scores.
    class_labels : Sequence[str]
        Labels matching the classifier output columns.
    metric_name : str
        Named metric definition. ``"default"`` uses LBG-like classes as good
        and contaminants as bad. ``"exclude_lbg"`` and aliases keep only LAE
        and LBGEA as good while treating LBG as bad. ``"default_max_minus_max"``
        and its ``exclude_lbg`` / ``no_lbg`` variants use
        ``renorm01(max(good) - max(bad))``. ``"default_grouped_fraction"`` and
        its ``exclude_lbg`` / ``no_lbg`` variants compute the good-group share
        within the explicitly modeled good-plus-bad mass. ``"sum_good_minus_max_bad"``
        sums the LBG-like classes, subtracts the strongest contaminant, and
        rescales the resulting margin to ``[0, 1]``. ``"logsumexp_margin"``
        takes a logsumexp difference between target and contaminant groups and
        rescales that margin to ``[0, 1]``.

    Returns
    -------
    np.ndarray
        Per-object score in ``[0, 1]``.
    """
    probabilities = np.asarray(y_pred_probs)
    if probabilities.ndim != 2:
        raise ValueError("y_pred_probs must be a 2D array with shape (n_samples, n_classes).")

    definition = _resolve_metric_definition(metric_name)
    canonical_labels = [_normalize_classifier_label(label) for label in class_labels]
    good_indices = [idx for idx, label in enumerate(canonical_labels) if label in definition["good"]]
    bad_indices = [idx for idx, label in enumerate(canonical_labels) if label in definition["bad"]]

    if not good_indices:
        raise ValueError(f"Metric '{metric_name}' could not find any good classes in {list(class_labels)}.")

    if bad_indices:
        bad_max = np.max(probabilities[:, bad_indices], axis=1)
    else:
        bad_max = np.zeros(len(probabilities), dtype=probabilities.dtype)

    score_mode = definition["score_mode"]
    if score_mode == "max_times_inverse_max":
        good = np.max(probabilities[:, good_indices], axis=1)
        score = good * (1.0 - bad_max)
    elif score_mode == "max_minus_max":
        good = np.max(probabilities[:, good_indices], axis=1)
        raw_margin = good - bad_max
        score = 0.5 * (raw_margin + 1.0)
    elif score_mode == "grouped_fraction":
        # Promote the grouped-fraction arithmetic to float64 so tiny
        # contaminant mass does not round away and saturate the score at 1.
        grouped_probabilities = probabilities.astype(np.float64, copy=False)
        good = np.sum(grouped_probabilities[:, good_indices], axis=1)
        bad = np.sum(grouped_probabilities[:, bad_indices], axis=1)
        denominator = good + bad
        score = np.divide(
            good,
            denominator,
            out=np.full_like(good, 0.5),
            where=denominator > 0.0,
        )
    elif score_mode == "sum_minus_max":
        good = np.sum(probabilities[:, good_indices], axis=1)
        raw_margin = good - bad_max
        score = 0.5 * (raw_margin + 1.0)
    elif score_mode == "logsumexp_margin":
        good = np.logaddexp.reduce(probabilities[:, good_indices], axis=1)
        if bad_indices:
            bad = np.logaddexp.reduce(probabilities[:, bad_indices], axis=1)
        else:
            bad = np.zeros(len(probabilities), dtype=probabilities.dtype)

        raw_margin = good - bad
        raw_min = _logsumexp_probability_extreme(len(good_indices), maximize=False) - _logsumexp_probability_extreme(
            len(bad_indices), maximize=True
        )
        raw_max = _logsumexp_probability_extreme(len(good_indices), maximize=True) - _logsumexp_probability_extreme(
            len(bad_indices), maximize=False
        )
        score = (raw_margin - raw_min) / (raw_max - raw_min)
    else:
        raise ValueError(f"Metric '{metric_name}' uses unsupported score mode '{score_mode}'.")
    return score


def compute_lbgnet_confidence(
    predictions: Sequence[np.ndarray],
    lines: Sequence[str],
    confidence_rank: int = 5,
) -> tuple[np.ndarray, np.ndarray]:
    """Extract the lbgnet confidence level and best redshift.

    Parameters
    ----------
    predictions : Sequence[np.ndarray]
        Raw QuasarNET outputs returned by ``model.predict``.
    lines : Sequence[str]
        Line names matching the QuasarNET outputs.
    confidence_rank : int
        Rank of the descending line confidence to use.

    Returns
    -------
    tuple[np.ndarray, np.ndarray]
        ``(scores, z_pred)`` arrays.
    """
    c_line, _, z_pred = process_preds(list(predictions), list(lines))
    sorted_confidences = -np.sort(-c_line.T, axis=1)
    if confidence_rank < 1 or confidence_rank > sorted_confidences.shape[1]:
        raise ValueError("confidence_rank must be between 1 and the number of available lines.")
    scores = sorted_confidences[:, confidence_rank - 1]
    return scores, np.asarray(z_pred)


def compute_zlbg_sigma_z(
    knn: Any,
    embeddings: np.ndarray,
) -> np.ndarray:
    """Estimate local redshift scatter from the zlbg KNN neighbourhood."""
    embedding_array = np.asarray(embeddings)
    if embedding_array.ndim != 2:
        raise ValueError("embeddings must be a 2D array with shape (n_samples, n_features).")

    fitted_redshifts = np.asarray(knn._y)
    resolved_neighbors = getattr(knn, "n_neighbors")
    if resolved_neighbors < 1:
        raise ValueError("n_neighbors must be at least 1.")

    distances, indices = knn.kneighbors(embedding_array, n_neighbors=resolved_neighbors, return_distance=True)
    neighbor_redshifts = fitted_redshifts[indices]

    assert np.all(distances > 0.0), (
        "Distances must be positive to compute local scatter."
        "=> 0 distance means this comes from the fitted training set."
    )
    weights = 1.0 / distances
    weights /= np.sum(weights, axis=1, keepdims=True)

    local_mean = np.sum(weights * neighbor_redshifts, axis=1)
    sigma_z = np.sqrt(np.sum(weights * (neighbor_redshifts - local_mean[:, None]) ** 2, axis=1))
    return sigma_z


def compute_zlbg_qz_flag(
    knn: Any,
    embeddings: np.ndarray,
    width,
    z_pred,
    scale_z_by_1pz,
) -> tuple[np.ndarray, np.ndarray]:
    """Return the local KNN scatter and the associated zlbg redshift-quality flag.

    Parameters
    ----------
    knn : fitted KNeighborsRegressor
    embeddings : np.ndarray, shape (n, d)
    width : float
        Tolerance used in the Gaussian prior (or ell_z when *scale_z_by_1pz*).
    z_pred : np.ndarray | None
        Predicted redshifts; required when *scale_z_by_1pz* is True.
    scale_z_by_1pz : bool
        If True, the per-object tolerance is ``width * (1 + z_pred)``.
    """
    sigma_z = compute_zlbg_sigma_z(knn, embeddings)
    if scale_z_by_1pz:
        if z_pred is None:
            raise ValueError("z_pred must be provided when scale_z_by_1pz=True")
        tol = width * (1.0 + np.asarray(z_pred, dtype=float))
    else:
        tol = width
    return sigma_z, np.exp(-0.5 * (np.asarray(sigma_z, dtype=float) / tol) ** 2)


def evaluate_zlbg_run(
    model_dir: Path | str,
    run_name: str,
    X_test: np.ndarray,
    class_labels: Sequence[str],
    metric_name: str,
    score_transform: str,
    width: float,
    scale_z_by_1pz: bool,
) -> dict[str, Any]:
    """Load a zlbg run and evaluate it on an input array.

    Parameters
    ----------
    model_dir : Path | str
        Directory containing the model files.
    run_name : str
        Run name.
    X_test : np.ndarray
        Input spectra array.
    class_labels : Sequence[str] | None
        Fallback class labels when the classifier config omits them.
    metric_name : str
        Named scalar score to compute from the classifier outputs.
    score_transform : str
        Either ``"default"`` (default) to use ``classification_score * qz_flag``,
        ``"classification_score"`` to keep the classification metric, or
        ``"qz_flag"`` to use only the redshift-quality flag.
    width : float
        Redshift tolerance (or ell_z when *scale_z_by_1pz* is True) used when
        constructing the ``qz_flag``, matching the Redrock prior convention.
    scale_z_by_1pz : bool
        If True, the per-object qz_flag tolerance is ``width * (1 + z_pred)``.

    Returns
    -------
    dict[str, Any]
        Dictionary with predicted redshifts, classifier probabilities, class
        labels, and the derived scalar score.
    """
    import tensorflow as tf
    from tensorflow.keras import backend as K

    run_dir = get_run_dir(model_dir, run_name)
    with tf.keras.utils.custom_object_scope({"K": K}):
        encoder = tf.keras.models.load_model(
            run_dir / "backend" / "model.keras",
            safe_mode=False,
        )
    knn = load_knn_regressor(model_dir, run_name)
    classifier = tf.keras.models.load_model(
        run_dir / "classifier" / "classifier.keras",
        safe_mode=False,
    )
    classifier_config = load_classifier_config(model_dir, run_name)
    resolved_labels = classifier_config.get("class_labels", class_labels)
    if resolved_labels is None:
        raise ValueError("class_labels must be provided when classifier_config.yaml has no class_labels.")

    from zlbg.training import embed_spectra

    embeddings = embed_spectra(encoder, np.asarray(X_test), which="repr")
    z_pred = knn.predict(embeddings)
    y_pred_probs = classifier.predict(embeddings, verbose=0)
    raw_scores = compute_zlbg_metric(
        y_pred_probs=y_pred_probs,
        class_labels=resolved_labels,
        metric_name=metric_name,
    )
    sigma_knnz, qz_flag = compute_zlbg_qz_flag(
        knn, embeddings, width=width, z_pred=z_pred, scale_z_by_1pz=scale_z_by_1pz
    )
    if score_transform == "default":
        scores = raw_scores * qz_flag
    elif score_transform == "classification_score":
        scores = raw_scores
    elif score_transform == "qz_flag":
        scores = qz_flag
    else:
        raise ValueError(
            f"Unknown score_transform '{score_transform}'. Must be 'default', 'classification_score', or 'qz_flag'."
        )

    return {
        "z_pred": np.asarray(z_pred),
        "scores_redshift": np.asarray(scores),
        "scores_class": np.asarray(raw_scores),
        "sigma_knnz": np.asarray(sigma_knnz),
        "qz_flag": np.asarray(qz_flag),
        "score_transform": np.asarray(score_transform),
        "y_pred_probs": np.asarray(y_pred_probs),
        "class_labels": list(resolved_labels),
        "metric_formula": describe_zlbg_metric(metric_name),
    }


def evaluate_lbgnet_run(
    model_dir: Path | str,
    run_name: str,
    X_test: np.ndarray,
    lines: Sequence[str],
    confidence_rank: int = 5,
) -> dict[str, Any]:
    """Load an lbgnet run and evaluate it on an input array.

    Parameters
    ----------
    model_dir : Path | str
        Directory containing the model files.
    run_name : str
        Run name.
    X_test : np.ndarray
        Input spectra array.
    lines : Sequence[str]
        LBG line list used to decode QuasarNET outputs.
    confidence_rank : int
        Rank of the line confidence used as scalar CL.

    Returns
    -------
    dict[str, Any]
        Dictionary with predicted redshifts and scalar CL scores.
    """
    model = zfile.load_qnet_model(get_run_dir(model_dir, run_name, backend="lbgnet") / "backend")
    predictions = model.predict(X_test[:, :, None], verbose=0)
    scores, z_pred = compute_lbgnet_confidence(
        predictions=predictions,
        lines=lines,
        confidence_rank=confidence_rank,
    )
    return {
        "z_pred": z_pred,
        "scores": scores,
        "confidence_rank": confidence_rank,
    }


def _normalize_classifier_label(label: str) -> str:
    """Map classifier labels to the canonical spectral-type vocabulary."""
    normalized = label.strip().upper().replace(" ", "").replace("-", "").replace("_", "")
    return CLASS_LABEL_ALIASES.get(normalized, label.strip().upper())


def _resolve_metric_definition(metric_name: str) -> MetricDefinition:
    """Return the good/bad class definition for a named zlbg metric."""
    key = metric_name.strip().lower()
    if key not in METRIC_DEFINITIONS:
        available = ", ".join(sorted(METRIC_DEFINITIONS))
        raise ValueError(f"Unknown metric '{metric_name}'. Available metrics: {available}.")
    return METRIC_DEFINITIONS[key]


def plot_training_losses(
    pm: PlotManager,
    model_dir: Path | str,
    run_names: str | list[str],
    *,
    prefix: str = "",
) -> None:
    """Plot contrastive encoder training and validation loss curves.

    Parameters
    ----------
    pm : PlotManager
        PlotManager instance for saving the figure.
    model_index : int
        Model experiment index.
    run_names : str | list[str]
        Single run name or list of run names to overlay.
    prefix : str
        Optional prefix prepended to the figure file name.
    """
    if isinstance(run_names, str):
        run_names = [run_names]

    colors = _get_run_colors(run_names)
    fig_label = "-".join(run_names)
    fig_name = f"{prefix}training_losses_{fig_label}" if prefix else f"training_losses_{fig_label}"
    fig_name = f"training_losses/{fig_name}"

    with pm.make_plot(fig_name, figsize=(8, 5)) as (fig, ax):
        for run_name in run_names:
            color = colors[run_name]
            run_label = _format_run_label(run_name)
            losses = load_training_losses(model_dir, run_name)
            train_loss = losses["train_loss"]
            val_loss = losses["val_loss"]
            epochs = np.arange(1, len(train_loss) + 1)
            ax.plot(
                epochs,
                train_loss,
                "-o",
                color=color,
                label=f"{run_label} train",
                markersize=4,
            )
            if len(val_loss) > 0:
                ax.plot(
                    epochs,
                    val_loss,
                    "--s",
                    color=color,
                    label=f"{run_label} val",
                    markersize=4,
                    alpha=0.7,
                )
        ax.set_xlabel("Epoch")
        ax.set_ylabel("Loss")
        ax.set_title("Contrastive training")
        ax.legend()

    logger.info("Saved training loss figure: %s", fig_name)


def plot_contrastive_diagnostics(
    pm: PlotManager,
    model_dir: Path | str,
    run_names: str | list[str],
    *,
    prefix: str = "",
) -> None:
    """Plot per-epoch contrastive batch-composition diagnostics.

    Visualises the three statistics produced by
    :meth:`zlbg.contrastive.ContrastiveLearning._relationship_stats` and
    stored alongside the loss arrays in ``training_losses.npz``:

    * ``valid_frac`` -- fraction of anchors with at least one in-batch
      positive (anchors with no positives are dropped from the SupCon loss,
      so a low / fluctuating value directly causes loss noise).
    * ``mean_pos_count`` -- mean number of strict positives per valid anchor.
    * ``mean_pos_weight`` -- mean sum of soft-positive weights per valid
      anchor (relevant when ``sigma_z`` or ``weight_matrix`` make the
      relationship matrix non-binary).

    Train and val series are overlaid per run; runs missing diagnostic keys
    are skipped silently.

    Parameters
    ----------
    pm : PlotManager
        PlotManager instance for saving the figure.
    model_index : int
        Model experiment index.
    run_names : str | list[str]
        Single run name or list of run names to overlay.
    prefix : str
        Optional prefix prepended to the figure file name.
    """
    if isinstance(run_names, str):
        run_names = [run_names]

    metrics = [
        ("valid_frac", "Valid anchor fraction"),
        ("mean_pos_count", "Mean # positives / anchor"),
        ("mean_pos_weight", "Mean soft pos. weight / anchor"),
        ("alignment", "Alignment"),
        ("uniformity", "Uniformity"),
    ]
    colors = _get_run_colors(run_names)
    fig_label = "-".join(run_names)
    fig_name = f"{prefix}contrastive_diagnostics_{fig_label}" if prefix else f"contrastive_diagnostics_{fig_label}"
    fig_name = f"training_losses/{fig_name}"

    with pm.make_plot(fig_name, figsize=(15, 8), nrows=2, ncols=3) as (fig, axes):
        flat_axes = axes.flat if hasattr(axes, "flat") else axes
        ax_list = list(flat_axes)
        for ax, (key, ylabel) in zip(ax_list, metrics):
            for run_name in run_names:
                color = colors[run_name]
                run_label = _format_run_label(run_name)
                losses = load_training_losses(model_dir, run_name)
                train_key = f"train_{key}"
                val_key = f"val_{key}"
                if train_key not in losses:
                    logger.warning("Run %s has no '%s' diagnostic; skipping.", run_name, train_key)
                    continue
                train_series = np.asarray(losses[train_key])
                epochs = np.arange(1, len(train_series) + 1)
                ax.plot(
                    epochs,
                    train_series,
                    "-o",
                    color=color,
                    label=f"{run_label} train",
                    markersize=4,
                )
                if val_key in losses:
                    val_series = np.asarray(losses[val_key])
                    if len(val_series) > 0:
                        ax.plot(
                            epochs[: len(val_series)],
                            val_series,
                            "--s",
                            color=color,
                            label=f"{run_label} val",
                            markersize=4,
                            alpha=0.7,
                        )
            ax.set_xlabel("Epoch")
            ax.set_ylabel(ylabel)
            ax.grid(alpha=0.3)
        ax_list[0].set_ylim(0.0, 1.05)
        ax_list[0].legend(fontsize=9)
        for ax in ax_list[len(metrics) :]:
            ax.set_visible(False)

    logger.info("Saved contrastive diagnostics figure: %s", fig_name)


def plot_classifier_history(
    pm: PlotManager,
    model_dir: Path | str,
    run_names: str | list[str],
    *,
    prefix: str = "",
) -> None:
    """Plot classifier loss and accuracy training curves.

    Parameters
    ----------
    pm : PlotManager
        PlotManager instance.
    model_index : int
        Model experiment index.
    run_names : str | list[str]
        Single run name or list of run names to overlay.
    prefix : str
        Optional figure name prefix.
    """
    if isinstance(run_names, str):
        run_names = [run_names]

    colors = _get_run_colors(run_names)
    fig_label = "-".join(run_names)
    fig_name = f"{prefix}classifier_history_{fig_label}" if prefix else f"classifier_history_{fig_label}"
    fig_name = f"classifier_history/{fig_name}"

    with pm.make_plot(fig_name, figsize=(12, 5), nrows=1, ncols=2) as (fig, axes):
        for run_name in run_names:
            color = colors[run_name]
            run_label = _format_run_label(run_name)
            history = load_classifier_history(model_dir, run_name)
            epochs = np.arange(1, len(history["loss"]) + 1)
            axes[0].plot(
                epochs,
                history["loss"],
                "-o",
                color=color,
                label=f"{run_label} train",
                markersize=4,
            )
            if "val_loss" in history:
                axes[0].plot(
                    epochs,
                    history["val_loss"],
                    "--s",
                    color=color,
                    label=f"{run_label} val",
                    markersize=4,
                    alpha=0.7,
                )
            axes[1].plot(
                epochs,
                history["accuracy"],
                "-o",
                color=color,
                label=f"{run_label} train",
                markersize=4,
            )
            if "val_accuracy" in history:
                axes[1].plot(
                    epochs,
                    history["val_accuracy"],
                    "--s",
                    color=color,
                    label=f"{run_label} val",
                    markersize=4,
                    alpha=0.7,
                )
        axes[0].set_xlabel("Epoch")
        axes[0].set_ylabel("Loss")
        axes[0].set_title("Classifier loss")
        axes[0].legend(fontsize=9)

        axes[1].set_xlabel("Epoch")
        axes[1].set_ylabel("Accuracy")
        axes[1].set_title("Classifier accuracy")
        axes[1].legend(fontsize=9)

    logger.info("Saved classifier history figure: %s", fig_name)


def plot_redshift_hexbin(
    pm: PlotManager,
    z_true: np.ndarray,
    z_pred: np.ndarray,
    selection: np.ndarray,
    is_lbg: np.ndarray,
    *,
    net_label: str = "zlbg",
    run_name: str = "",
    width: float,
    scale_z_by_1pz: bool,
    prefix: str = "",
) -> None:
    """Plot a true-vs-predicted redshift hexbin with outlier/efficiency annotations.

    Parameters
    ----------
    pm : PlotManager
        PlotManager instance.
    z_true : np.ndarray
        True redshifts.
    z_pred : np.ndarray
        Predicted redshifts.
    selection : np.ndarray
        Boolean mask of selected objects.
    is_lbg : np.ndarray
        Boolean mask identifying true LBG-like objects.
    net_label : str
        Network label used in annotations.
    run_name : str
        Run name for the figure file name.
    width : float
        Redshift tolerance (or ell_z when *scale_z_by_1pz* is True).
    scale_z_by_1pz : bool
        If True, the per-object tolerance is ``width * (1 + z_true)``.
    prefix : str
        Optional figure name prefix.
    """
    n_total = len(z_true)
    n_sel = int(np.sum(selection))
    n_lbg_sel = int(np.sum(selection & is_lbg))

    if n_lbg_sel > 0:
        sel_lbg = selection & is_lbg
        tol = width * (1.0 + z_true[sel_lbg]) if scale_z_by_1pz else width
        outlier_rate = np.sum(np.abs(z_true[sel_lbg] - z_pred[sel_lbg]) > tol) / n_lbg_sel * 100.0
    else:
        outlier_rate = 0.0

    _dz_metrics = zdiag.eval_purity_efficiency_z(
        selection,
        z_pred=z_pred,
        z_true=z_true,
        is_lbg=is_lbg,
        width=width,
        scale_z_by_1pz=scale_z_by_1pz,
    )
    efficiency, purity = _dz_metrics["efficiency"], _dz_metrics["purity"]

    fig_name = f"{prefix}redshift_hexbin_{run_name}" if prefix else f"redshift_hexbin_{run_name}"
    fig_name = f"redshift_hexbin/{fig_name}"
    run_label = _format_run_label(run_name)
    with pm.make_plot(fig_name, figsize=(7, 6)) as (fig, ax):
        hb = ax.hexbin(
            z_true[selection],
            z_pred[selection],
            gridsize=70,
            cmap="plasma",
            mincnt=1,
        )
        fig.colorbar(hb, ax=ax, label="N")
        z_range = np.array([2.0, 4.5])
        ax.plot(z_range, z_range, color="cyan", linestyle="--", alpha=0.5, linewidth=1)
        if scale_z_by_1pz:
            ax.plot(
                z_range,
                (1.0 + width) * z_range + width,
                color="cyan",
                linestyle="--",
                alpha=0.5,
                linewidth=0.7,
            )
            ax.plot(
                z_range,
                (1.0 - width) * z_range - width,
                color="cyan",
                linestyle="--",
                alpha=0.5,
                linewidth=0.7,
            )
        else:
            ax.plot(
                z_range,
                z_range + width,
                color="cyan",
                linestyle="--",
                alpha=0.5,
                linewidth=0.7,
            )
            ax.plot(
                z_range,
                z_range - width,
                color="cyan",
                linestyle="--",
                alpha=0.5,
                linewidth=0.7,
            )
        ax.set_xlim(2.0, 4.5)
        ax.set_ylim(2.0, 4.5)
        ax.set_xlabel("True redshift")
        ax.set_ylabel(f"{net_label} redshift")
        ax.set_title(f"{net_label} — {run_label}")

        textstr = "\n".join(
            (
                f"{zdiag.get_label(net_label, 'outlier_rate', metric_type='dz', width=width)}: {outlier_rate:.2f} %",
                f"{zdiag.get_label(net_label, 'efficiency', metric_type='LBG', width=width)}: {efficiency:.2f} %",
                f"{zdiag.get_label(net_label, 'purity', metric_type='LBG', width=width)}: {purity:.2f} %",
            )
        )
        ax.text(
            0.05,
            0.95,
            textstr,
            transform=ax.transAxes,
            fontsize=11,
            va="top",
            ha="left",
        )

        summary = "\n".join(
            (
                f"Total: {n_total}",
                f"Accepted: {n_sel}",
                f"Rejected: {n_total - n_sel}",
            )
        )
        ax.text(
            0.95,
            0.05,
            summary,
            transform=ax.transAxes,
            fontsize=11,
            va="bottom",
            ha="right",
        )

    logger.info("Saved redshift hexbin figure: %s", fig_name)


def plot_purity_efficiency_curves(
    pm: PlotManager,
    scores_classification: np.ndarray,
    scores_redshift: np.ndarray,
    z_pred: np.ndarray,
    z_true: np.ndarray,
    is_lbg: np.ndarray,
    width,
    scale_z_by_1pz,
    *,
    net_label: str = "zlbg",
    run_name: str = "",
    prefix: str = "",
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Plot purity/efficiency vs threshold and the ROC-like curve.

    Parameters
    ----------
    pm : PlotManager
        PlotManager instance.
    scores_classification : np.ndarray
        Per-object classification scores used for contaminant thresholding.
    scores_redshift : np.ndarray
        Per-object score used for redshift thresholding.
    z_pred : np.ndarray
        Predicted redshifts.
    z_true : np.ndarray
        True redshifts.
    is_lbg : np.ndarray
        Boolean mask for true LBG-like objects.
    net_label : str
        Network label for annotations.
    run_name : str
        Run name for the file name.
    width : float
        Redshift tolerance.
    scale_z_by_1pz : bool
        If True, the per-object tolerance is ``width * (1 + z_pred)``.
    prefix : str
        Optional figure name prefix.

    Returns
    -------
    tuple[pd.DataFrame, pd.DataFrame]
        Redshift-performance and contaminant-selection DataFrames.
    """
    thresholds = zdiag.score_thresholds(np.asarray(scores_classification), np.asarray(scores_redshift))
    df_dz, df_lbg = zdiag.build_purity_efficiency_frames(
        scores_classification=np.asarray(scores_classification),
        scores_redshift=np.asarray(scores_redshift),
        z_best=z_pred,
        z_true=z_true,
        is_lbg=is_lbg,
        thresholds=thresholds,
        width=width,
        scale_z_by_1pz=scale_z_by_1pz,
    )

    fig_name = f"{prefix}purity_efficiency_{run_name}" if prefix else f"purity_efficiency_{run_name}"
    fig_name = f"purity_efficiency/{fig_name}"
    run_label = _format_run_label(run_name)
    with pm.make_plot(fig_name, figsize=(14, 5), nrows=1, ncols=2, sharey=True) as (
        fig,
        axes,
    ):
        axes[0].plot(
            df_dz["cl_th"],
            df_dz["efficiency"],
            "-",
            color="cornflowerblue",
            label=f"Efficiency ({zdiag.get_label(net_label, 'efficiency', 'dz', width)})",
            linewidth=2,
            alpha=0.8,
        )
        axes[0].plot(
            df_dz["cl_th"],
            df_dz["purity"],
            ":",
            color="cornflowerblue",
            label=f"Purity ({zdiag.get_label(net_label, 'purity', 'dz', width)})",
            linewidth=2,
            alpha=0.8,
        )
        axes[0].plot(
            df_lbg["cl_th"],
            df_lbg["efficiency"],
            "-",
            color="crimson",
            label=f"Efficiency ({zdiag.get_label(net_label, 'efficiency', 'LBG', width)})",
            linewidth=2,
            alpha=0.8,
        )
        axes[0].plot(
            df_lbg["cl_th"],
            df_lbg["purity"],
            ":",
            color="crimson",
            label=f"Purity ({zdiag.get_label(net_label, 'purity', 'LBG', width)})",
            linewidth=2,
            alpha=0.8,
        )

        axes[0].set_xlabel("Score threshold")
        axes[0].set_ylabel("Percentage [%]")
        axes[0].set_title(f"{net_label} — {run_label}")
        axes[0].set_ylim(50, 101)
        axes[0].set_xlim(0.0, 1.0)
        axes[0].legend(fontsize=10, loc="lower left")
        axes[0].grid(True, which="both", alpha=0.3)

        df_dz_sorted = df_dz.sort_values("efficiency")
        df_lbg_sorted = df_lbg.sort_values("efficiency")
        axes[1].plot(
            df_dz_sorted["efficiency"],
            df_dz_sorted["purity"],
            color="cornflowerblue",
            label="Redshift performance",
            linewidth=2,
            alpha=0.8,
        )
        axes[1].plot(
            df_lbg_sorted["efficiency"],
            df_lbg_sorted["purity"],
            color="crimson",
            label="Contaminant selection",
            linewidth=2,
            alpha=0.8,
        )

        axes[1].set_xlabel("Efficiency [%]")
        axes[1].set_ylabel("Purity [%]")
        axes[1].set_title(f"{net_label} — {run_label}")
        axes[1].set_ylim(50, 101)
        axes[1].legend(fontsize=10, loc="lower left")
        axes[1].grid(True, which="both", alpha=0.3)

    logger.info("Saved purity/efficiency figure: %s", fig_name)
    return df_dz, df_lbg


def plot_purity_efficiency_grid(
    pm: PlotManager,
    run_curves: dict[str, dict[str, pd.DataFrame]],
    *,
    run_names: list[str] | None = None,
    width: float,
    classification_threshold_label: str = "Classification score threshold",
    redshift_threshold_label: str = "Redshift score threshold",
    prefix: str = "",
    fig_name: str | None = None,
) -> None:
    """Plot a 2x2 purity-efficiency comparison grid for multiple runs.

    Uses :func:`zlbg.diagnostics.plot_named_efficiency_purity_grid` to draw
    the grid with consistent labeling across runs.

    Parameters
    ----------
    pm : PlotManager
        PlotManager instance.
    run_curves : dict[str, dict[str, pd.DataFrame]]
        Mapping from run name to ``{"df_dz": ..., "df_lbg": ...}`` DataFrames
        as returned by :func:`zdiag.build_purity_efficiency_frames`.
    run_names : list[str] | None
        Subset of keys in *run_curves* to plot (and in what order).  If
        ``None``, all keys are plotted.
    width : float
        Redshift tolerance for labels.
    classification_threshold_label : str
        X-axis label for the contaminant-selection threshold panel.
    redshift_threshold_label : str
        X-axis label for the redshift-performance threshold panel.
    prefix : str
        Optional figure name prefix.
    fig_name : str | None
        Override for the file name.  Defaults to
        ``"purity_efficiency_grid_<run1>_<run2>_..."``.
    """
    if run_names is None:
        run_names = list(run_curves.keys())

    colors = _get_run_colors(run_names)
    if fig_name is None:
        fig_label = "-".join(run_names)
        fig_name = f"{prefix}purity_efficiency_grid_{fig_label}" if prefix else f"purity_efficiency_grid_{fig_label}"
    fig_name = f"purity_efficiency_grid/{fig_name}"

    selected_curves = {_format_run_label(name): run_curves[name] for name in run_names}
    selected_colors = {_format_run_label(name): colors[name] for name in run_names}

    with pm.make_plot(fig_name, figsize=(14, 11), nrows=2, ncols=2) as (fig, axes):
        zdiag.plot_named_efficiency_purity_grid(
            axes=axes,
            run_curves=selected_curves,
            colors=selected_colors,
        )
        axes[0, 0].set_xlabel(classification_threshold_label, fontsize=15)
        axes[1, 0].set_xlabel(redshift_threshold_label, fontsize=15)
        fig.suptitle("Purity / Efficiency comparison", fontsize=16, y=1.01)

    logger.info("Saved purity/efficiency grid figure: %s", fig_name)


def plot_data_composition(
    pm: PlotManager,
    data_info: dict[str, Any],
    *,
    run_name: str = "",
    prefix: str = "",
) -> None:
    """Bar chart of class counts per split from ``data_info``.

    Parameters
    ----------
    pm : PlotManager
        PlotManager instance.
    data_info : dict
        Loaded ``data_info.yaml`` payload.
    run_name : str
        Run name for the file name.
    prefix : str
        Optional figure name prefix.
    """
    splits_info = data_info.get("splits", {})
    if not splits_info:
        logger.warning("No split information found in data_info for run '%s'", run_name)
        return

    split_names = list(splits_info.keys())
    all_classes: set[str] = set()
    for split_data in splits_info.values():
        all_classes.update(split_data.get("class_counts", {}).keys())
    all_classes_sorted = sorted(all_classes)

    x = np.arange(len(all_classes_sorted))
    bar_width = 0.8 / max(len(split_names), 1)
    colors = {"train": "cornflowerblue", "val": "seagreen", "test": "crimson"}

    fig_name = f"{prefix}data_composition_{run_name}" if prefix else f"data_composition_{run_name}"
    fig_name = f"data_composition/{fig_name}"
    run_label = _format_run_label(run_name)
    with pm.make_plot(fig_name, figsize=(10, 5)) as (fig, ax):
        for i, split_name in enumerate(split_names):
            split_data = splits_info[split_name]
            counts = split_data.get("class_counts", {})
            n_rows = split_data.get("n_rows", sum(counts.values()))
            n_unique = split_data.get("n_unique_tids")
            values = [counts.get(cls, 0) for cls in all_classes_sorted]
            color = colors.get(split_name, f"C{i}")
            bars = ax.bar(
                x + i * bar_width,
                values,
                bar_width,
                label=split_name,
                color=color,
                alpha=0.8,
            )

            for rect, val in zip(bars, values):
                if val == 0:
                    continue
                pct = val / n_rows * 100.0
                ax.text(
                    rect.get_x() + rect.get_width() / 2,
                    rect.get_height(),
                    f"{val}\n({pct:.1f}%)",
                    ha="center",
                    va="bottom",
                    fontsize=7,
                )

            uid_str = f" / {n_unique} unique" if n_unique is not None else ""
            ax.bar([], [], color=color, alpha=0.8, label=f"  └ {n_rows} total{uid_str}")

        ax.set_xlabel("Class")
        ax.set_ylabel("Count")
        ax.set_title(f"Data composition — {run_label}")
        ax.set_xticks(x + bar_width * (len(split_names) - 1) / 2)
        ax.set_xticklabels(all_classes_sorted, rotation=30, ha="right")
        ax.legend(fontsize=9)

    logger.info("Saved data composition figure: %s", fig_name)


class ModelFigures:
    """Convenience wrapper that ties a model directory to a PlotManager."""

    def __init__(
        self,
        model_dir: Path | str,
        figures_dir: Path | str | None = None,
        overwrite: bool = True,
        show: bool = True,
    ) -> None:
        self.model_dir = Path(model_dir)
        self.model_root = self.model_dir
        assert self.model_root.exists(), f"Model directory not found: {self.model_root}"

        if figures_dir is None:
            figures_dir = self.model_root / "figures"
        self.pm = PlotManager(root=str(figures_dir), overwrite=overwrite, show=show)

        logger.info("ModelFigures: model_dir=%s, figures_dir=%s", self.model_dir, self.pm.root)

    @property
    def available_zlbg_runs(self) -> list[str]:
        """List available zlbg run names for this model."""
        zlbg_root = self.model_root / "zlbg"
        if not zlbg_root.exists():
            return []
        return sorted(d.name for d in zlbg_root.iterdir() if d.is_dir() and (d / "training").is_dir())

    @property
    def available_lbgnet_runs(self) -> list[str]:
        """List available lbgnet run names for this model."""
        lbgnet_root = self.model_root / "lbgnet"
        if not lbgnet_root.exists():
            return []
        return sorted(d.name for d in lbgnet_root.iterdir() if d.is_dir() and (d / "backend").is_dir())

    def plot_training_losses(self, run_names: str | list[str], **kwargs: Any) -> None:
        """Generate contrastive training loss figure.

        Parameters
        ----------
        run_names : str | list[str]
            Single run name or list of run names to overlay.
        """
        plot_training_losses(self.pm, self.model_dir, run_names, **kwargs)

    def plot_contrastive_diagnostics(self, run_names: str | list[str], **kwargs: Any) -> None:
        """Generate contrastive batch-composition diagnostics figure.

        Parameters
        ----------
        run_names : str | list[str]
            Single run name or list of run names to overlay.
        """
        plot_contrastive_diagnostics(self.pm, self.model_dir, run_names, **kwargs)

    def plot_classifier_history(self, run_names: str | list[str], **kwargs: Any) -> None:
        """Generate classifier history figure.

        Parameters
        ----------
        run_names : str | list[str]
            Single run name or list of run names to overlay.
        """
        plot_classifier_history(self.pm, self.model_dir, run_names, **kwargs)

    def plot_data_composition(self, run_name: str, **kwargs: Any) -> None:
        """Generate data composition bar chart for a run."""
        info = load_data_info(self.model_dir, run_name)
        plot_data_composition(self.pm, info, run_name=run_name, **kwargs)

    def plot_redshift_hexbin(
        self,
        run_name: str,
        z_true: np.ndarray,
        z_pred: np.ndarray,
        selection: np.ndarray,
        is_lbg: np.ndarray,
        **kwargs: Any,
    ) -> None:
        """Generate redshift hexbin figure."""
        plot_redshift_hexbin(
            self.pm,
            z_true,
            z_pred,
            selection,
            is_lbg,
            run_name=run_name,
            **kwargs,
        )

    def plot_purity_efficiency_curves(
        self,
        run_name: str,
        scores_classification: np.ndarray,
        scores_redshift: np.ndarray,
        z_pred: np.ndarray,
        z_true: np.ndarray,
        is_lbg: np.ndarray,
        **kwargs: Any,
    ) -> tuple[pd.DataFrame, pd.DataFrame]:
        """Generate purity/efficiency figure."""
        return plot_purity_efficiency_curves(
            self.pm,
            scores_classification,
            scores_redshift,
            z_pred,
            z_true,
            is_lbg,
            run_name=run_name,
            **kwargs,
        )

    def plot_purity_efficiency_grid(
        self,
        run_curves: dict[str, dict[str, pd.DataFrame]],
        *,
        run_names: list[str] | None = None,
        **kwargs: Any,
    ) -> None:
        """Generate the 2x2 purity-efficiency comparison grid.

        Parameters
        ----------
        run_curves : dict[str, dict[str, pd.DataFrame]]
            Mapping from run name to ``{"df_dz": ..., "df_lbg": ...}``.
        run_names : list[str] | None
            Subset/order of runs to plot.  Defaults to all.
        """
        plot_purity_efficiency_grid(
            self.pm,
            run_curves,
            run_names=run_names,
            **kwargs,
        )
