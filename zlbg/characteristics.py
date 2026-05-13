"""Training-time diagnostic plots for dataset characterisation and loss tracking.

Complements :mod:`zlbg.diagnostics` (which focuses on post-training metrics)
with visualisations that are useful *during* or *right after* training:

* Dataset composition histograms (total vs unique TARGETIDs per split/type)
* Redshift distributions per split and spectral type
* Loss curves (training and validation)
* Augmentation fraction summaries
"""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Any

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

logger = logging.getLogger(__name__)

# Default spectral types shown in the per-type histogram
_DEFAULT_TYPES_TO_PLOT = ["LBG", "LAE", "LBGEA", "QSO", "ELG"]


def plot_split_composition(
    split_frames: dict[str, pd.DataFrame],
    ax: plt.Axes | None = None,
    title: str = "Dataset splits",
) -> plt.Axes:
    """Bar chart comparing total samples vs unique TARGETIDs per split.

    Parameters
    ----------
    split_frames : dict[str, pd.DataFrame]
        Mapping ``{"train": df, "val": df, "test": df}`` with at least
        ``tids``, ``gal_type``, and ``is_aug`` columns.
    ax : plt.Axes, optional
        Axes to draw on. Created if *None*.
    title : str
        Plot title.

    Returns
    -------
    plt.Axes
    """
    if ax is None:
        _, ax = plt.subplots(figsize=(7, 4.5))

    split_names = list(split_frames.keys())
    x = np.arange(len(split_names))
    width = 0.35

    totals = [len(df) for df in split_frames.values()]
    uniques = [df["tids"].nunique() for df in split_frames.values()]

    bar_total = ax.bar(
        x - width / 2,
        totals,
        width,
        label="Total (incl. augmented)",
        color="skyblue",
        edgecolor="steelblue",
        linewidth=0.8,
    )
    bar_unique = ax.bar(
        x + width / 2,
        uniques,
        width,
        label="Unique TARGETIDs",
        color="salmon",
        edgecolor="firebrick",
        linewidth=0.8,
    )

    for rect, val in zip(bar_total, totals):
        ax.text(
            rect.get_x() + rect.get_width() / 2,
            rect.get_height(),
            f"{val}",
            ha="center",
            va="bottom",
            fontsize=9,
        )
    for rect, val in zip(bar_unique, uniques):
        ax.text(
            rect.get_x() + rect.get_width() / 2,
            rect.get_height(),
            f"{val}",
            ha="center",
            va="bottom",
            fontsize=9,
        )

    lbg_types = {"LBG", "LAE", "LBGEA"}
    for i, name in enumerate(split_names):
        df = split_frames[name]
        n_lbg_unique = df.loc[df["gal_type"].isin(lbg_types), "tids"].nunique()
        ax.text(
            x[i] + width / 2,
            uniques[i] * 0.8,
            f"LBGs: {n_lbg_unique}",
            ha="center",
            va="top",
            fontsize=8,
            fontstyle="italic",
        )

    ax.set_xticks(x)
    ax.set_xticklabels([s.capitalize() for s in split_names])
    ax.set_ylabel("Number of spectra")
    ax.set_title(title, fontsize=14)
    ax.legend(fontsize=10)
    ax.grid(axis="y", alpha=0.3)
    return ax


def plot_type_composition(
    split_frames: dict[str, pd.DataFrame],
    types_to_plot: list[str] | None = None,
    ax: plt.Axes | None = None,
    title: str = "Composition by spectral type",
) -> plt.Axes:
    """Grouped bar chart of total and unique counts per spectral type and split.

    Parameters
    ----------
    split_frames : dict[str, pd.DataFrame]
        Same as :func:`plot_split_composition`.
    types_to_plot : list[str], optional
        Spectral types to include. Defaults to LBG, LAE, LBGEA, QSO, ELG.
    ax : plt.Axes, optional
        Axes to draw on.
    title : str
        Plot title.

    Returns
    -------
    plt.Axes
    """
    if types_to_plot is None:
        types_to_plot = _DEFAULT_TYPES_TO_PLOT
    if ax is None:
        _, ax = plt.subplots(figsize=(10, 4.5))

    split_names = list(split_frames.keys())
    n_types = len(types_to_plot)
    n_splits = len(split_names)
    bar_width = 0.8 / n_splits
    split_colors = {
        "train": ("skyblue", "steelblue"),
        "val": ("lightgreen", "seagreen"),
        "test": ("salmon", "firebrick"),
    }
    x = np.arange(n_types)

    for i_split, split_name in enumerate(split_names):
        df = split_frames[split_name]
        light, dark = split_colors.get(split_name, ("grey", "black"))
        totals, uniques = [], []
        for stype in types_to_plot:
            mask = df["gal_type"] == stype
            totals.append(int(mask.sum()))
            uniques.append(int(df.loc[mask, "tids"].nunique()))

        offset = (i_split - n_splits / 2 + 0.5) * bar_width
        ax.bar(
            x + offset,
            totals,
            bar_width,
            color=light,
            alpha=0.55,
            edgecolor=dark,
            linewidth=0.6,
        )
        bars_unique = ax.bar(
            x + offset,
            uniques,
            bar_width,
            color=dark,
            alpha=0.85,
            edgecolor="black",
            linewidth=1.0,
            label=split_name.capitalize() if i_split == 0 or True else None,
        )
        for rect, val in zip(bars_unique, uniques):
            if val > 0:
                ax.text(
                    rect.get_x() + rect.get_width() / 2,
                    rect.get_height(),
                    str(val),
                    ha="center",
                    va="bottom",
                    fontsize=7,
                    rotation=45,
                )

    ax.set_xticks(x)
    ax.set_xticklabels(types_to_plot, fontsize=11)
    ax.set_ylabel("Count")
    ax.set_title(title, fontsize=14)
    ax.legend(fontsize=10, loc="upper right")
    ax.grid(axis="y", alpha=0.3)
    return ax


def plot_redshift_distributions(
    split_frames: dict[str, pd.DataFrame],
    spectra_types: list[str] | None = None,
    bins: np.ndarray | None = None,
    axes: np.ndarray | None = None,
    figsize: tuple[float, float] = (18, 3.5),
) -> np.ndarray:
    """Step histograms of redshift per spectral type for each split.

    Parameters
    ----------
    split_frames : dict[str, pd.DataFrame]
        Standard split mapping with ``z`` and ``gal_type`` columns.
    spectra_types : list[str], optional
        Types to show. Defaults to all unique ``gal_type`` values found.
    bins : np.ndarray, optional
        Histogram bin edges. Defaults to ``np.arange(0, 5, 0.05)``.
    axes : np.ndarray, optional
        Pre-allocated axes array of length ``len(split_frames)``.
    figsize : tuple
        Figure size when axes are created.

    Returns
    -------
    np.ndarray
        Array of axes used.
    """
    if bins is None:
        bins = np.arange(0, 5, 0.05)

    split_names = list(split_frames.keys())
    n_panels = len(split_names)
    if axes is None:
        _, axes = plt.subplots(1, n_panels, figsize=figsize, sharey=True, sharex=True)
    if n_panels == 1:
        axes = np.array([axes])

    if spectra_types is None:
        spectra_types = sorted(set().union(*(df["gal_type"].unique() for df in split_frames.values())))
    cmap = plt.get_cmap("jet_r")
    colours = {t: cmap(i / max(len(spectra_types) - 1, 1)) for i, t in enumerate(spectra_types)}

    for ax, split_name in zip(axes.flat, split_names):
        df = split_frames[split_name]
        for stype in spectra_types:
            z_sub = df.loc[df["gal_type"] == stype, "z"].to_numpy()
            if len(z_sub) == 0:
                continue
            ax.hist(
                z_sub,
                bins=bins,
                histtype="step",
                linewidth=1.4,
                color=colours[stype],
                label=f"{stype} ({len(z_sub):.0f})",
            )
        ax.set_xlabel("Redshift")
        ax.set_title(split_name.capitalize(), fontsize=13)
        ax.legend(fontsize=8, loc="upper right")
        ax.set_yscale("log")
        ax.grid(alpha=0.3)

    axes[0].set_ylabel("Count")
    return axes


def plot_loss_curves(
    losses: dict[str, list[float] | np.ndarray],
    ax: plt.Axes | None = None,
    title: str = "Training loss",
) -> plt.Axes:
    """Plot training and (optionally) validation loss curves.

    Parameters
    ----------
    losses : dict
        Must contain ``"train_loss"``; optionally ``"val_loss"``.
        Values are sequences of per-epoch losses.
    ax : plt.Axes, optional
        Axes to draw on.
    title : str
        Plot title.

    Returns
    -------
    plt.Axes
    """
    if ax is None:
        _, ax = plt.subplots(figsize=(7, 4))

    train_loss = np.asarray(losses["train_loss"])
    epochs = np.arange(1, len(train_loss) + 1)

    ax.plot(epochs, train_loss, label="Train", color="steelblue", linewidth=2)

    val_loss = losses.get("val_loss")
    if val_loss is not None:
        val_loss = np.asarray(val_loss)
        if len(val_loss) > 0:
            ax.plot(
                epochs[: len(val_loss)],
                val_loss,
                label="Validation",
                color="firebrick",
                linewidth=2,
                linestyle="--",
            )

    ax.set_xlabel("Epoch")
    ax.set_ylabel("Loss")
    ax.set_title(title, fontsize=14)
    ax.legend(fontsize=11)
    ax.grid(alpha=0.3)
    return ax


def plot_loss_curves_from_file(
    loss_path: str | Path,
    ax: plt.Axes | None = None,
    title: str = "Training loss",
) -> plt.Axes:
    """Load an ``.npz`` file and plot loss curves.

    Parameters
    ----------
    loss_path : str or Path
        Path to an ``.npz`` file containing ``train_loss`` (and optionally
        ``val_loss``) arrays.
    ax : plt.Axes, optional
        Axes to draw on.
    title : str
        Plot title.

    Returns
    -------
    plt.Axes
    """
    data = np.load(loss_path)
    losses = {key: data[key] for key in data.files}
    return plot_loss_curves(losses, ax=ax, title=title)


def plot_augmentation_fraction(
    split_frames: dict[str, pd.DataFrame],
    ax: plt.Axes | None = None,
    title: str = "Augmentation fraction per split",
) -> plt.Axes:
    """Stacked bar chart showing original vs augmented spectra per split.

    Parameters
    ----------
    split_frames : dict[str, pd.DataFrame]
        Standard split mapping with an ``is_aug`` boolean column.
    ax : plt.Axes, optional
        Axes to draw on.
    title : str
        Plot title.

    Returns
    -------
    plt.Axes
    """
    if ax is None:
        _, ax = plt.subplots(figsize=(6, 4))

    split_names = list(split_frames.keys())
    x = np.arange(len(split_names))

    originals = [int((~df["is_aug"]).sum()) for df in split_frames.values()]
    augmented = [int(df["is_aug"].sum()) for df in split_frames.values()]

    ax.bar(
        x,
        originals,
        label="Original",
        color="steelblue",
        edgecolor="black",
        linewidth=0.6,
    )
    ax.bar(
        x,
        augmented,
        bottom=originals,
        label="Augmented",
        color="orange",
        edgecolor="black",
        linewidth=0.6,
    )

    for i in range(len(split_names)):
        total = originals[i] + augmented[i]
        if total > 0:
            frac = augmented[i] / total * 100
            ax.text(i, total, f"{frac:.0f}%", ha="center", va="bottom", fontsize=9)

    ax.set_xticks(x)
    ax.set_xticklabels([s.capitalize() for s in split_names])
    ax.set_ylabel("Number of spectra")
    ax.set_title(title, fontsize=14)
    ax.legend(fontsize=10)
    ax.grid(axis="y", alpha=0.3)
    return ax


def _plot_class_centroid_sim(ax: plt.Axes, batch: dict) -> None:
    """Heatmap of cosine similarity between per-class embedding centroids.

    Embeddings are already L2-normalized by the model, so a histogram of
    their norms is uninformative (all ~1.0). Instead we summarise the
    geometry of the batch by computing the mean L2-normalized embedding
    per class, renormalising it to unit length, and showing the
    pairwise cosine-similarity matrix. Diagonal is ~1; off-diagonal
    reveals which classes the encoder still confuses.
    """
    emb = np.asarray(batch.get("embeddings", []))
    labels = np.asarray(batch.get("labels", []), dtype=int)
    class_names = list(batch.get("class_names", []))
    if emb.size == 0 or labels.size == 0 or not class_names:
        ax.text(0.5, 0.5, "no embeddings", ha="center", va="center", transform=ax.transAxes)
        ax.set_axis_off()
        return

    n_cls = len(class_names)
    centroids = np.full((n_cls, emb.shape[1]), np.nan, dtype=float)
    present = np.zeros(n_cls, dtype=bool)
    for c in range(n_cls):
        mask = labels == c
        if mask.any():
            v = emb[mask].mean(axis=0)
            nrm = np.linalg.norm(v)
            if nrm > 0:
                centroids[c] = v / nrm
                present[c] = True

    sim = np.full((n_cls, n_cls), np.nan, dtype=float)
    idx = np.where(present)[0]
    if idx.size:
        sub = centroids[idx]
        sim_sub = np.clip(sub @ sub.T, -1.0, 1.0)
        sim[np.ix_(idx, idx)] = sim_sub

    im = ax.imshow(sim, vmin=-1.0, vmax=1.0, cmap="RdBu_r", aspect="auto")
    ax.set_xticks(np.arange(n_cls))
    ax.set_yticks(np.arange(n_cls))
    ax.set_xticklabels(class_names, rotation=30, ha="right", fontsize=9)
    ax.set_yticklabels(class_names, fontsize=9)
    ax.set_title("Class centroid cosine similarity (train)", fontsize=11)
    for i in range(n_cls):
        for j in range(n_cls):
            v = sim[i, j]
            if np.isfinite(v):
                ax.text(
                    j,
                    i,
                    f"{v:.2f}",
                    ha="center",
                    va="center",
                    fontsize=7,
                    color="white" if abs(v) > 0.5 else "black",
                )
    plt.colorbar(im, ax=ax, fraction=0.046, pad=0.04)


def _plot_batch_composition(
    ax: plt.Axes,
    train_batch: dict,
    val_batch: dict | None,
) -> None:
    """Per-batch class-composition diagnostic.

    Shows the count of each class actually drawn into the most recent
    training (and optionally validation) batch -- the natural sanity check
    on the balanced sampler. When the sampler is enabled, all classes
    should be represented at roughly equal heights; when it's off, the
    distribution mirrors the empirical class frequencies.

    A small inset on the right axis overlays the redshift histogram of
    LBG-like rows in the training batch (for the class+z-bin sampler).
    """
    labels = np.asarray(train_batch.get("labels", []), dtype=int)
    class_names = list(train_batch.get("class_names", []))
    if labels.size == 0 or not class_names:
        ax.text(
            0.5,
            0.5,
            "no labels in batch",
            ha="center",
            va="center",
            transform=ax.transAxes,
        )
        ax.set_axis_off()
        return

    n_cls = len(class_names)
    bins = np.arange(n_cls + 1) - 0.5
    train_counts, _ = np.histogram(labels, bins=bins)

    x = np.arange(n_cls)
    width = 0.4
    ax.bar(
        x - width / 2,
        train_counts,
        width,
        color="steelblue",
        edgecolor="black",
        linewidth=0.6,
        label=f"train (B={labels.size})",
    )
    for i, c in enumerate(train_counts):
        if c > 0:
            ax.text(i - width / 2, c, str(int(c)), ha="center", va="bottom", fontsize=8)

    if val_batch is not None and "labels" in val_batch:
        v_labels = np.asarray(val_batch["labels"], dtype=int)
        val_counts, _ = np.histogram(v_labels, bins=bins)
        ax.bar(
            x + width / 2,
            val_counts,
            width,
            color="firebrick",
            edgecolor="black",
            linewidth=0.6,
            alpha=0.7,
            label=f"val (B={v_labels.size})",
        )
        for i, c in enumerate(val_counts):
            if c > 0:
                ax.text(i + width / 2, c, str(int(c)), ha="center", va="bottom", fontsize=8)

    ax.set_xticks(x)
    ax.set_xticklabels(class_names, rotation=30, ha="right", fontsize=9)
    ax.set_ylabel("Count in batch")
    ax.set_title("Per-class batch composition", fontsize=11)
    ax.legend(fontsize=8, loc="upper left")
    ax.grid(axis="y", alpha=0.3)

    # Twin axis: redshift histogram of LBG-like rows in the train batch.
    is_lbg = np.asarray(train_batch.get("is_lbg", []), dtype=bool)
    z = np.asarray(train_batch.get("z", []), dtype=float)
    if is_lbg.size and is_lbg.any():
        ax2 = ax.twinx()
        z_lbg = z[is_lbg]
        ax2.hist(
            z_lbg,
            bins=20,
            histtype="step",
            color="orange",
            linewidth=1.6,
            label=f"LBG-like z (n={z_lbg.size})",
        )
        ax2.set_ylabel("LBG-like z count", color="orange", fontsize=9)
        ax2.tick_params(axis="y", labelcolor="orange")
        ax2.legend(fontsize=8, loc="upper right")


def plot_epoch_diagnostics(
    save_path: str | Path,
    epoch: int,
    train_batch: dict,
    val_batch: dict | None = None,
) -> None:
    """Save a per-epoch contrastive diagnostics figure.

    Three panels:

    * **soft-positive weight distribution** (off-diagonal entries of the
      relationship matrix where ``rel > 0``).
    * **cosine similarity** between L2-normalized embeddings, split into
      *positive* (``rel > 0``) and *negative* (``rel == 0``) pairs.
    * **embedding norm distribution** (pre-L2 sanity check).

    Train and val curves are overlaid.

    Parameters
    ----------
    save_path : str or Path
        Destination ``.png`` path.
    epoch : int
        1-based epoch index (used in the figure title).
    train_batch : dict
        Must contain ``embeddings`` (np.ndarray ``[B, D]``) and
        ``relationships`` (np.ndarray ``[B, B]``).
    val_batch : dict, optional
        Same structure as ``train_batch``; overlaid if provided.
    """
    save_path = Path(save_path)
    save_path.parent.mkdir(parents=True, exist_ok=True)

    def _extract(batch: dict) -> dict:
        emb = np.asarray(batch["embeddings"])
        rel = np.asarray(batch["relationships"])
        n = emb.shape[0]
        off = ~np.eye(n, dtype=bool)
        norms = np.linalg.norm(emb, axis=1)
        emb_n = emb / norms[:, None]
        # Cosine similarity is mathematically in [-1, 1]; clip the float
        # rounding overshoot so it lands cleanly inside fixed plot bins.
        sim = np.clip(emb_n @ emb_n.T, -1.0, 1.0)
        is_lbg = np.asarray(batch["is_lbg"]).astype(bool)
        lbg_pair = is_lbg[:, None] & is_lbg[None, :]
        pos = off & (rel > 0)
        neg = off & (rel == 0)
        return {
            "weights_lbg": rel[pos & lbg_pair],
            "weights_other": rel[pos & ~lbg_pair],
            "sim_pos_lbg": sim[pos & lbg_pair],
            "sim_pos_other": sim[pos & ~lbg_pair],
            "sim_neg": sim[neg],
            "norms": norms,
        }

    tr = _extract(train_batch)
    vl = _extract(val_batch) if val_batch is not None else None

    def _hist(ax, arr: np.ndarray, bins, **kwargs) -> None:
        # Plot raw counts, not density, so an all-NaN or out-of-range
        # subarray can never trigger numpy's density=True divide-by-zero.
        # The .size guard still skips legitimately empty subarrays
        # (e.g. no LBG-LBG pairs in this batch).
        if arr.size:
            ax.hist(arr, bins=bins, **kwargs)

    fig, axes = plt.subplots(2, 2, figsize=(15, 9))
    axes = axes.flatten()

    # rel = weight_matrix[c_i, c_j] is built in [0, 1].
    weight_bins = np.linspace(0.0, 1.0, 50)
    ax = axes[0]
    _hist(
        ax,
        tr["weights_lbg"],
        weight_bins,
        alpha=0.6,
        label="train LBG-LBG",
        color="steelblue",
    )
    _hist(
        ax,
        tr["weights_other"],
        weight_bins,
        alpha=0.6,
        label="train other",
        color="lightsteelblue",
    )
    if vl is not None:
        _hist(
            ax,
            vl["weights_lbg"],
            weight_bins,
            alpha=0.8,
            label="val LBG-LBG",
            color="firebrick",
            histtype="step",
            linewidth=1.5,
        )
        _hist(
            ax,
            vl["weights_other"],
            weight_bins,
            alpha=0.8,
            label="val other",
            color="salmon",
            histtype="step",
            linewidth=1.5,
        )
    ax.set_xlabel("Soft positive weight (rel > 0)")
    ax.set_ylabel("Count")
    ax.legend(fontsize=8)
    ax.grid(alpha=0.3)

    sim_bins = np.linspace(-1.0, 1.0, 60)
    ax = axes[1]
    _hist(
        ax,
        tr["sim_pos_lbg"],
        sim_bins,
        alpha=0.5,
        label="train pos LBG",
        color="steelblue",
    )
    _hist(
        ax,
        tr["sim_pos_other"],
        sim_bins,
        alpha=0.5,
        label="train pos other",
        color="lightsteelblue",
    )
    _hist(ax, tr["sim_neg"], sim_bins, alpha=0.4, label="train neg", color="gray")
    if vl is not None:
        _hist(
            ax,
            vl["sim_pos_lbg"],
            sim_bins,
            label="val pos LBG",
            color="firebrick",
            histtype="step",
            linewidth=1.5,
        )
        _hist(
            ax,
            vl["sim_pos_other"],
            sim_bins,
            label="val pos other",
            color="salmon",
            histtype="step",
            linewidth=1.5,
        )
        _hist(
            ax,
            vl["sim_neg"],
            sim_bins,
            label="val neg",
            color="black",
            histtype="step",
            linewidth=1.0,
        )
    ax.set_xlabel("Cosine similarity")
    ax.set_ylabel("Count")
    ax.legend(fontsize=7)
    ax.grid(alpha=0.3)

    ax = axes[2]
    _plot_class_centroid_sim(ax, train_batch)

    # 4th panel: per-class batch composition + redshift coverage among LBG-likes.
    # Diagnoses balanced-sampler effectiveness and class imbalance per batch.
    ax = axes[3]
    _plot_batch_composition(ax, train_batch, val_batch)

    fig.suptitle(f"Epoch {epoch}", fontsize=12)
    fig.tight_layout()
    fig.savefig(save_path, dpi=110, bbox_inches="tight")
    plt.close(fig)


def plot_training_summary(
    split_frames: dict[str, pd.DataFrame],
    losses: dict[str, list[float] | np.ndarray] | None = None,
    spectra_types: list[str] | None = None,
    run_name: str = "",
    save_path: str | Path | None = None,
) -> plt.Figure:
    """Produce a multi-panel summary figure for a training run.

    Panels:
    1. Split composition (total vs unique)
    2. Per-type composition
    3. Augmentation fraction
    4. Loss curves (if *losses* provided)

    Parameters
    ----------
    split_frames : dict[str, pd.DataFrame]
        Standard split DataFrames.
    losses : dict, optional
        Loss dict with ``train_loss`` and optionally ``val_loss``.
    spectra_types : list[str], optional
        Types for the per-type panel.
    run_name : str
        Run name used in the figure suptitle.
    save_path : str or Path, optional
        If given, the figure is saved to this path.

    Returns
    -------
    plt.Figure
    """
    n_cols = 4 if losses is not None else 3
    fig, axes = plt.subplots(1, n_cols, figsize=(6 * n_cols, 4.5))

    plot_split_composition(split_frames, ax=axes[0])
    plot_type_composition(split_frames, types_to_plot=spectra_types, ax=axes[1])
    plot_augmentation_fraction(split_frames, ax=axes[2])
    if losses is not None:
        plot_loss_curves(losses, ax=axes[3])

    suptitle = "Training summary"
    if run_name:
        suptitle += f"  —  {run_name}"
    fig.suptitle(suptitle, fontsize=16, y=1.02)
    fig.tight_layout()

    if save_path is not None:
        save_path = Path(save_path)
        save_path.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(save_path, dpi=150, bbox_inches="tight")
        logger.info("Saved training summary to %s", save_path)

    return fig
