"""
diagnostics script to generate plots and metrics
for evaluating classification performance
"""

from typing import Sequence

import numpy as np
import matplotlib.pyplot as plt
import pandas as pd
from matplotlib.image import AxesImage
from astropy.io import fits
from astropy.stats import binom_conf_interval
from sklearn.metrics import confusion_matrix

from zlbg.constants import CLASS_LABEL_ALIASES


def plot_templates(
    template_file="/global/cfs/cdirs/desi/users/cmv/lbglae/RRTemplates/lbgV33sp-templates/rrtemplate-lbgV33sp.fits",
):
    """
    Plot LBG templates from a FITS file.
    Parameters:
    -----------
    template_file : str
        Path to the FITS file containing LBG templates.
    Returns:
    --------
    templates : ndarray
        Array of LBG templates.
    lamb_rf : ndarray
        Rest-frame wavelengths corresponding to the templates.
    """
    hdu_list = fits.open(template_file)
    fig_1 = plt.figure(1, figsize=(8, 3.6))

    hdr = hdu_list["BASIS_VECTORS"].header
    lamb_rf = np.asarray(hdr["CRVAL1"] + hdr["CDELT1"] * np.arange(hdr["NAXIS1"]), dtype=np.float64)
    color_list = ["red", "blue", "violet", "green"]
    label_list = [
        "LBGa",
        "LBGme1",
        "LBGme2",
        "LBGse",
    ]

    templates = []
    mask_nan = np.ones_like(lamb_rf, dtype=bool)
    for itemp in range(4):
        te = hdu_list[0].data[itemp]
        templates.append(te)
        mask_nan &= np.isfinite(te)

        plt.plot(lamb_rf, te, color=color_list[itemp], lw=0.3, label=label_list[itemp])
    templates = np.array(templates)

    lamb_rf = lamb_rf[mask_nan]
    templates = templates[:, mask_nan]

    plt.xlim(600, 2800.0)
    plt.ylim(5e-3, 2)
    plt.xlabel("REST-FRAME WAVELENGTH [A]")
    plt.ylabel("FLUX [arbitrary units]")
    plt.title("LBG templates")
    plt.grid()
    plt.legend(loc="upper right", fontsize=12)
    plt.yscale("log")
    plt.show()

    return templates, lamb_rf


def plot_pca_comparison(
    coeffs=(0, 1),
    original_coeffs=None,
    augmented_coeffs=None,
    z_train_ori_lbg=None,
    z_train_lbg=None,
    n_augs=1,
    xbds=(-50, 50),
    ybds=(-50, 50),
):
    """
    Plot PCA comparison between original and augmented spectra.
    Parameters:
    -----------
    coeffs : tuple
        Indices of the PCA components to plot.
    original_coeffs : ndarray
        PCA coefficients of the original spectra.
    augmented_coeffs : ndarray
        PCA coefficients of the augmented spectra.
    z_train_ori_lbg : ndarray
        Redshifts of the original LBG training spectra.
    z_train_lbg : ndarray
        Redshifts of the augmented LBG training spectra.
    n_augs : int
        Number of augmentations per original spectrum.
    """
    plt.figure(2, figsize=(6, 3.8))
    scatter1 = plt.scatter(
        original_coeffs[:, coeffs[0]],
        original_coeffs[:, coeffs[1]],
        c=z_train_ori_lbg,
        cmap="viridis",
        alpha=0.6,
        s=10,
        marker="s",
        label="Original",
        vmin=2,
        vmax=4.5,
    )

    scatter2 = plt.scatter(
        augmented_coeffs[:, coeffs[0]],
        augmented_coeffs[:, coeffs[1]],
        c=z_train_lbg[1::n_augs],
        cmap="plasma",
        alpha=0.6,
        s=10,
        marker="o",
        label="Augmented",
        vmin=2,
        vmax=4.5,
    )

    cbar1 = plt.colorbar(scatter1, ax=plt.gca(), pad=0.02, aspect=30)
    cbar1.set_label("Redshift (Original)", fontsize=12)

    plt.legend(fontsize=16, loc="best", markerscale=3)
    plt.xlabel(f"PCA {coeffs[0]}", fontsize=14)
    plt.ylabel(f"PCA {coeffs[1]}", fontsize=14)
    plt.title("PCA space (colored by redshift)", fontsize=16)
    plt.grid(alpha=0.4)
    if xbds is not None:
        plt.xlim(xbds)
    if ybds is not None:
        plt.ylim(ybds)
    if xbds is not None or ybds is not None:
        print("Setting axis limits.")
    plt.show()


def plot_pca_eigenvalues(lbg_ingestor, pca):
    """
    Plot PCA components.
    Parameters:
    -----------
    lbg_ingestor : LBGIngestor object
        Ingestor containing LBG spectra.
    pca : PCA object
        Fitted PCA object.
    """
    plt.figure(3, figsize=(10, 4.5))
    n_c = 5
    colors = plt.get_cmap("plasma")(np.linspace(0, 1, n_c))
    for i in range(n_c):
        plt.plot(
            lbg_ingestor.wave,
            pca.components_[i] + 0.3 * i,
            lw=2,
            label=f"PC {i}, explained var: {pca.explained_variance_ratio_[i]:.3f}",
        )
        plt.axhline(0.3 * i, color="gray", lw=1, ls="--")
    cam_edges = [(3600, 5930), (5600, 7720), (7470, 9800)]
    cam_colors = ["blue", "green", "red"]
    for i_cam in range(3):
        plt.axvspan(cam_edges[i_cam][0], cam_edges[i_cam][1], color=cam_colors[i_cam], alpha=0.1)

    plt.grid()
    plt.legend(loc="upper right", ncols=2)
    plt.ylim(-0.2, 1.5)
    plt.title("PCA components")
    plt.xlabel("Wavelength [A]")
    plt.ylabel("Flux [arbitrary units]")


def get_label(net, statistic, metric_type="LBG", width=0.1):
    """
    Generate LaTeX labels for network performance statistics.

    Parameters:
    -----------
    network : str
        Network name ('cnn' or 'zlbg')
    statistic : str
        Statistic type ('efficiency', 'purity', or 'outlier_rate')
    width : float
        Redshift tolerance for outlier rate (default: 0.1)

    Returns:
    --------
    str : LaTeX formatted label
    """
    assert metric_type in ["LBG", "dz"], "metric_type must be 'LBG' or 'dz'"
    assert statistic in [
        "efficiency",
        "purity",
        "outlier_rate",
    ], "statistic must be 'efficiency', 'purity', or 'outlier_rate'"

    if metric_type == "dz":
        metric_type = "Δz"
    labels = {
        "efficiency": rf"$\varepsilon_{{\mathrm{{{net}}}}}"
        rf"=\frac{{{{\rm N}}^{{\mathrm{{{metric_type}}}}}_{{\mathrm{{{net}}}}}}}"
        rf"{{{{\rm N}}^{{\mathrm{{{metric_type}}}}}_{{\mathrm{{VI}}}}}}$",
        "purity": rf"$\pi_{{\mathrm{{{net}}}}}"
        rf"=\frac{{{{\rm N}}^{{\mathrm{{{metric_type}}}}}_{{\mathrm{{{net}}}}}}}"
        rf"{{{{\rm N}}_{{\mathrm{{{net}}}}}}}$",
        "outlier_rate": rf"$\eta_{{\mathrm{{{net}}}}}"
        rf"=\frac{{{{\rm N}}^{{\mathrm{{LBG}}}}_{{|\Delta z|>{width}}}}}"
        rf"{{{{\rm N}}^{{\mathrm{{{metric_type}}}}}_{{\mathrm{{{net}}}}}}}$",
    }

    return labels[statistic]


def eval_purity_efficiency_z(
    sel_cl: np.ndarray,
    z_pred: np.ndarray,
    z_true: np.ndarray,
    is_lbg: np.ndarray,
    width: float = 0.1,
    scale_z_by_1pz: bool = False,
) -> dict[str, int | float]:
    """Evaluate redshift-based purity and efficiency.

    A selected object counts as a success if it is a true LBG-like **and**
    its predicted redshift is within *width* of the truth.

    Parameters
    ----------
    sel_cl : np.ndarray
        Boolean selection mask (e.g. ``scores > threshold``).
    z_pred : np.ndarray
        Predicted redshifts (same length as *sel_cl*).
    z_true : np.ndarray
        True redshifts.
    is_lbg : np.ndarray
        Boolean mask for LBG-like objects.
    width : float
        Redshift tolerance (or ell_z when *scale_z_by_1pz* is True).
    scale_z_by_1pz : bool
        If True, the per-object tolerance is ``width * (1 + z_true)``,
        matching the physical velocity convention used by Redrock priors.

    Returns
    -------
    dict[str, int | float]
        ``k`` (successes), ``n_selected``, ``n_lbg_selected``,
        ``n_total`` (total LBG-like), ``efficiency`` [%], ``purity`` [%],
        ``z_success_rate`` [%] (fraction of selected LBGs with good *z*).
    """
    n_selected = int(np.sum(sel_cl))
    n_total = int(np.sum(is_lbg))
    n_lbg_selected = int(np.sum(sel_cl & is_lbg))
    tol = width * (1.0 + np.asarray(z_true, dtype=float)) if scale_z_by_1pz else width
    k = int(np.sum((np.abs(z_true - z_pred) <= tol) & is_lbg & sel_cl))

    efficiency = (k / n_total * 100.0) if n_total > 0 else 100.0
    purity = (k / n_selected * 100.0) if n_selected > 0 else 100.0
    z_success_rate = (k / n_lbg_selected * 100.0) if n_lbg_selected > 0 else 100.0
    return {
        "k": k,
        "n_selected": n_selected,
        "n_lbg_selected": n_lbg_selected,
        "n_total": n_total,
        "efficiency": efficiency,
        "purity": purity,
        "z_success_rate": z_success_rate,
    }


def eval_purity_efficiency_lbg(
    sel_cl: np.ndarray,
    is_lbg: np.ndarray,
) -> dict[str, int | float]:
    """Evaluate contaminant-selection purity and efficiency.

    A selected object counts as a success if it is a true LBG-like,
    regardless of redshift accuracy.

    Parameters
    ----------
    sel_cl : np.ndarray
        Boolean selection mask.
    is_lbg : np.ndarray
        Boolean mask for LBG-like objects.

    Returns
    -------
    dict[str, int | float]
        ``k`` (LBGs selected), ``n_selected``, ``n_total`` (total LBG-like),
        ``efficiency`` [%], ``purity`` [%].
    """
    n_selected = int(np.sum(sel_cl))
    n_total = int(np.sum(is_lbg))
    k = int(np.sum(is_lbg & sel_cl))

    efficiency = (k / n_total * 100.0) if n_total > 0 else 0.0
    purity = (k / n_selected * 100.0) if n_selected > 0 else 100.0
    return {
        "k": k,
        "n_selected": n_selected,
        "n_total": n_total,
        "efficiency": efficiency,
        "purity": purity,
    }


def score_thresholds(*score_arrays: np.ndarray) -> np.ndarray:
    """Return sorted unique score values, e.g. the only points where curves change.

    Parameters
    ----------
    *score_arrays : np.ndarray
        One or more score arrays. All values are pooled before deduplication.

    Returns
    -------
    np.ndarray
        Sorted unique values from all input arrays.
    """
    combined = np.concatenate([np.asarray(s).ravel() for s in score_arrays])
    return np.unique(combined)


def build_purity_efficiency_frames(
    scores_classification: np.ndarray,
    scores_redshift: np.ndarray,
    z_best: np.ndarray,
    z_true: np.ndarray,
    is_lbg: np.ndarray,
    thresholds: np.ndarray,
    width: float,
    scale_z_by_1pz: bool,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Build redshift and contaminant purity-efficiency curves over thresholds.

    Parameters
    ----------
    scores_classification : np.ndarray
        Confidence score used for thresholding classification.
    scores_redshift : np.ndarray
        Confidence score used for thresholding redshift predictions.
    z_best : np.ndarray
        Predicted redshift values.
    z_true : np.ndarray
        Ground-truth redshift values.
    is_lbg : np.ndarray
        Boolean mask for LBG-like targets.
    thresholds : np.ndarray
        Threshold grid used to evaluate the curves.
    width : float, optional
        Redshift tolerance (or ell_z when *scale_z_by_1pz* is True).
    scale_z_by_1pz : bool, optional
        If True, the per-object tolerance is ``width * (1 + z_true)``.

    Returns
    -------
    tuple[pandas.DataFrame, pandas.DataFrame]
        DataFrames for redshift-performance and contaminant-selection curves.
        The redshift-performance frame includes ``efficiency``,
        ``z_success_rate``, and ``purity``.
    """
    results_dz = []
    results_lbg = []

    for threshold in thresholds:
        selected_classification = scores_classification > threshold
        selected_redshift = scores_redshift > threshold

        dz = eval_purity_efficiency_z(
            selected_redshift,
            z_pred=z_best,
            z_true=z_true,
            is_lbg=is_lbg,
            width=width,
            scale_z_by_1pz=scale_z_by_1pz,
        )
        lbg = eval_purity_efficiency_lbg(selected_classification, is_lbg)

        row_dz: dict[str, float] = {
            "cl_th": threshold,
            "efficiency": dz["efficiency"],
            "z_success_rate": dz["z_success_rate"],
            "purity": dz["purity"],
        }
        row_lbg: dict[str, float] = {
            "cl_th": threshold,
            "efficiency": lbg["efficiency"],
            "purity": lbg["purity"],
        }

        results_dz.append(row_dz)
        results_lbg.append(row_lbg)

    df_dz = pd.DataFrame(results_dz).sort_values("efficiency", ascending=False)
    df_lbg = pd.DataFrame(results_lbg).sort_values("efficiency", ascending=False)
    return df_dz, df_lbg


def purity_efficiency_curve(
    frame: pd.DataFrame,
    *,
    x_column: str = "efficiency",
    y_column: str = "purity",
) -> pd.DataFrame:
    """Return a deduplicated purity-efficiency envelope.

    Multiple score thresholds can yield the same efficiency (same number of
    true-positives) while achieving different purity levels (different numbers
    of contaminants selected).  For each unique efficiency value we keep the
    row with the *highest* purity — i.e. the most selective threshold that
    achieves that efficiency. This avoids the zigzag artefact that arises when
    an arbitrary duplicate is kept and the next step shows a spurious purity
    increase.

    Note
    ----
    This function only resolves duplicates at fixed ``x_column``. It is not a
    full 2D Pareto-dominance filter across all points.

    Parameters
    ----------
    frame : pandas.DataFrame
        Output of :func:`build_purity_efficiency_frames`.
    x_column : str
        Column to use as the x-axis (default ``"efficiency"``).
    y_column : str
        Column to use as the y-axis (default ``"purity"``).

    Returns
    -------
    pandas.DataFrame
        Sorted envelope with columns ``["cl_th", x_column, y_column]``,
        one row per unique ``x_column`` value.
    """
    return (
        frame.loc[:, ["cl_th", x_column, y_column]]
        .groupby(x_column, as_index=False)
        .agg(**{y_column: (y_column, "max"), "cl_th": ("cl_th", "max")})
        .sort_values(x_column)
        .reset_index(drop=True)
    )


def auc_from_curve(
    curve: pd.DataFrame,
    *,
    x_column: str = "efficiency",
    y_column: str = "purity",
) -> float:
    """Compute the AUC of a purity-efficiency curve in fractional units.

    Parameters
    ----------
    curve : pandas.DataFrame
        A deduplicated curve DataFrame, e.g. from :func:`purity_efficiency_curve`.
    x_column : str
        Column to integrate along (default ``"efficiency"``).
    y_column : str
        Column to integrate (default ``"purity"``).

    Returns
    -------
    float
        Trapezoidal AUC in [0, 1].
    """
    return float(
        np.trapz(
            curve[y_column].to_numpy() / 100.0,
            curve[x_column].to_numpy() / 100.0,
        )
    )


def eval_joint_purity_efficiency(
    selected: np.ndarray,
    z_pred: np.ndarray,
    z_true: np.ndarray,
    is_lbg: np.ndarray,
    *,
    width: float = 0.1,
    scale_z_by_1pz: bool = False,
    extra_success: np.ndarray | None = None,
) -> dict[str, int | float]:
    """Evaluate a joint selection + redshift success criterion.

    A selected object counts as a success if it is a true LBG-like object,
    its predicted redshift is within ``width`` of the truth, and the optional
    ``extra_success`` is also true. The latter is intended for downstream
    checks such as Redrock agreement. ``efficiency`` is normalized by the
    full evaluated sample size so contaminant selection is penalized directly
    in the frontier.
    """
    selected = np.asarray(selected, dtype=bool)
    z_pred = np.asarray(z_pred, dtype=np.float64)
    z_true = np.asarray(z_true, dtype=np.float64)
    is_lbg = np.asarray(is_lbg, dtype=bool)

    if not (selected.shape == z_pred.shape == z_true.shape == is_lbg.shape):
        raise ValueError("selected, z_pred, z_true, and is_lbg must share the same shape")

    tol = width * (1.0 + z_true) if scale_z_by_1pz else width
    success_mask = selected & is_lbg & (np.abs(z_true - z_pred) <= tol)

    if extra_success is not None:
        extra_success = np.asarray(extra_success, dtype=bool)
        if extra_success.shape != selected.shape:
            raise ValueError("extra_success must share the same shape as the inputs")
        success_mask &= extra_success

    n_selected = int(np.sum(selected))
    n_total = int(selected.size)
    n_lbg_selected = int(np.sum(selected & is_lbg))
    k = int(np.sum(success_mask))

    efficiency = (k / n_total * 100.0) if n_total > 0 else 0.0
    purity = (k / n_selected * 100.0) if n_selected > 0 else 100.0
    joint_success_rate = (k / n_lbg_selected * 100.0) if n_lbg_selected > 0 else 100.0

    return {
        "k": k,
        "n_selected": n_selected,
        "n_lbg_selected": n_lbg_selected,
        "n_total": n_total,
        "efficiency": efficiency,
        "purity": purity,
        "joint_success_rate": joint_success_rate,
    }


def build_joint_purity_efficiency_frame(
    scores_classification: np.ndarray,
    scores_redshift: np.ndarray,
    z_best: np.ndarray,
    z_true: np.ndarray,
    is_lbg: np.ndarray,
    thresholds: np.ndarray,
    *,
    width: float = 0.1,
    scale_z_by_1pz: bool = False,
    extra_success: np.ndarray | None = None,
) -> pd.DataFrame:
    """Build a joint purity-efficiency curve over a shared threshold grid.

    Parameters
    ----------
    scores_classification : np.ndarray
        Score used for the LBG-selection threshold.
    scores_redshift : np.ndarray
        Score used for the redshift-selection threshold.
    z_best : np.ndarray
        Predicted redshifts associated with the same spectra.
    z_true : np.ndarray
        Ground-truth redshifts.
    is_lbg : np.ndarray
        Boolean mask for true LBG-like targets.
    thresholds : np.ndarray
        Threshold grid applied to both score arrays.
    width : float, optional
        Redshift tolerance (or ell_z when *scale_z_by_1pz* is True).
    scale_z_by_1pz : bool, optional
        If True, the per-object tolerance is ``width * (1 + z_true)``.
    extra_success : np.ndarray | None, optional
        Optional boolean mask applied on top of the redshift success criterion.
        This is useful for downstream checks such as successful Redrock fits.

    Returns
    -------
    pandas.DataFrame
        DataFrame containing ``cl_th``, counts, ``efficiency``, ``purity``,
        and ``joint_success_rate``.
    """
    scores_classification = np.asarray(scores_classification, dtype=np.float64)
    scores_redshift = np.asarray(scores_redshift, dtype=np.float64)
    z_best = np.asarray(z_best, dtype=np.float64)
    z_true = np.asarray(z_true, dtype=np.float64)
    is_lbg = np.asarray(is_lbg, dtype=bool)
    thresholds = np.asarray(thresholds, dtype=np.float64)

    if scores_classification.shape != scores_redshift.shape:
        raise ValueError("scores_classification and scores_redshift must share the same shape")
    if not (scores_classification.shape == z_best.shape == z_true.shape == is_lbg.shape):
        raise ValueError("scores_classification, scores_redshift, z_best, z_true, and is_lbg must share the same shape")

    if extra_success is not None:
        extra_success = np.asarray(extra_success, dtype=bool)
        if extra_success.shape != scores_classification.shape:
            raise ValueError("extra_success must share the same shape as the inputs")

    results = []
    for threshold in thresholds:
        selected = (scores_classification > threshold) & (scores_redshift > threshold)
        metrics = eval_joint_purity_efficiency(
            selected,
            z_pred=z_best,
            z_true=z_true,
            is_lbg=is_lbg,
            width=width,
            scale_z_by_1pz=scale_z_by_1pz,
            extra_success=extra_success,
        )
        results.append(
            {
                "cl_th": float(threshold),
                "k": int(metrics["k"]),
                "n_selected": int(metrics["n_selected"]),
                "n_lbg_selected": int(metrics["n_lbg_selected"]),
                "n_total": int(metrics["n_total"]),
                "efficiency": float(metrics["efficiency"]),
                "purity": float(metrics["purity"]),
                "joint_success_rate": float(metrics["joint_success_rate"]),
            }
        )

    return pd.DataFrame(results).sort_values("efficiency", ascending=False)


def summarize_binned_relation(
    x: np.ndarray,
    y: np.ndarray,
    mask: np.ndarray,
    edges: np.ndarray,
    min_count: int = 8,
) -> pd.DataFrame:
    """Summarize the conditional distribution of y in bins of x."""
    x_sel = np.asarray(x)[mask]
    y_sel = np.asarray(y)[mask]
    rows = []

    for left, right in zip(edges[:-1], edges[1:]):
        if np.isclose(right, edges[-1]):
            in_bin = (x_sel >= left) & (x_sel <= right)
        else:
            in_bin = (x_sel >= left) & (x_sel < right)

        if int(np.sum(in_bin)) < min_count:
            continue

        y_bin = y_sel[in_bin]
        rows.append(
            {
                "x_center": 0.5 * (left + right),
                "y_median": float(np.median(y_bin)),
                "y_lo": float(np.percentile(y_bin, 16)),
                "y_hi": float(np.percentile(y_bin, 84)),
                "count": int(y_bin.size),
            }
        )

    return pd.DataFrame(rows)


def corrcoeff(x, y):
    x = np.asarray(x)
    y = np.asarray(y)
    if x.size < 2 or y.size < 2:
        return np.nan
    if np.allclose(x, x[0]) or np.allclose(y, y[0]):
        return np.nan
    return float(np.corrcoef(x, y)[0, 1])


def format_corr(value):
    return "NaN" if not np.isfinite(value) else f"{value:.3f}"


def _wilson_ci_row(
    k_eff: int,
    n_eff: int,
    k_pur: int,
    n_pur: int,
    confidence_level: float = 0.68,
) -> dict[str, float]:
    """Compute Wilson CI bounds for efficiency and purity.

    Parameters
    ----------
    k_eff : int
        Number of successes for efficiency.
    n_eff : int
        Number of trials for efficiency.
    k_pur : int
        Number of successes for purity.
    n_pur : int
        Number of trials for purity.
    confidence_level : float
        Confidence level for the interval.

    Returns
    -------
    dict[str, float]
        Dictionary with ``efficiency_lo/hi`` and ``purity_lo/hi`` in percent.
    """
    result: dict[str, float] = {}
    for prefix, k, n in [("efficiency", k_eff, n_eff), ("purity", k_pur, n_pur)]:
        if n > 0:
            lo, hi = binom_conf_interval(k, n, confidence_level=confidence_level, interval="wilson")
            result[f"{prefix}_lo"] = float(lo) * 100.0
            result[f"{prefix}_hi"] = float(hi) * 100.0
        else:
            result[f"{prefix}_lo"] = 100.0
            result[f"{prefix}_hi"] = 100.0
    return result


def populate_efficiency_purity_grid(
    axes: np.ndarray,
    df_lbgnet: pd.DataFrame,
    df_lbg_lbgnet: pd.DataFrame,
    df_contrast: pd.DataFrame,
    df_lbg_contrast: pd.DataFrame,
    width: float = 0.1,
    lbgnet_label: str = "lbgnet",
    contrast_label: str = "zlbg",
) -> None:
    """Populate a 2x2 efficiency-purity comparison grid.

    Parameters
    ----------
    axes : np.ndarray
        A ``(2, 2)`` array of matplotlib axes.
    df_lbgnet : pandas.DataFrame
        Redshift-performance curve for the QuasarNET run.
    df_lbg_lbgnet : pandas.DataFrame
        Contaminant-selection curve for the QuasarNET run.
    df_contrast : pandas.DataFrame
        Redshift-performance curve for the zlbg baseline.
    df_lbg_contrast : pandas.DataFrame
        Contaminant-selection curve for the zlbg baseline.
    width : float, optional
        Redshift tolerance used in labels.
    lbgnet_label : str, optional
        Label for the QuasarNET run.
    contrast_label : str, optional
        Label for the contrastive baseline.
    """
    for ax in axes.flatten():
        ax.grid(True, which="both", alpha=0.3)
        ax.axhline(100, color="black", linestyle="--", alpha=1, linewidth=0.9)
        ax.yaxis.set_major_locator(plt.MultipleLocator(10))
        ax.yaxis.set_minor_locator(plt.MultipleLocator(2))

    axes[0, 0].plot(
        df_lbg_lbgnet["cl_th"],
        df_lbg_lbgnet["efficiency"],
        linestyle="-",
        color="cornflowerblue",
        label=(f"Efficiency ({lbgnet_label}) " f"{get_label('lbgnet', 'efficiency', metric_type='LBG', width=width)}"),
        linewidth=2,
        alpha=0.8,
    )
    axes[0, 0].plot(
        df_lbg_lbgnet["cl_th"],
        df_lbg_lbgnet["purity"],
        linestyle=":",
        color="cornflowerblue",
        label=(f"Purity ({lbgnet_label}) " f"{get_label('lbgnet', 'purity', metric_type='LBG', width=width)}"),
        linewidth=2,
        alpha=0.8,
    )
    axes[0, 0].plot(
        df_lbg_contrast["cl_th"],
        df_lbg_contrast["efficiency"],
        linestyle="-",
        color="firebrick",
        label=(f"Efficiency ({contrast_label}) " f"{get_label('zlbg', 'efficiency', metric_type='LBG', width=width)}"),
        linewidth=2,
        alpha=0.8,
    )
    axes[0, 0].plot(
        df_lbg_contrast["cl_th"],
        df_lbg_contrast["purity"],
        linestyle=":",
        color="firebrick",
        label=(f"Purity ({contrast_label}) " f"{get_label('zlbg', 'purity', metric_type='LBG', width=width)}"),
        linewidth=2,
        alpha=0.8,
    )

    axes[0, 0].set_xlabel("Confidence level " + r"$\tau$", fontsize=15)
    axes[0, 0].set_ylabel("Percentage [%]", fontsize=15)
    axes[0, 0].set_ylim(40, 102)
    axes[0, 0].set_xlim(0, 1.0)
    axes[0, 0].set_title("Contaminant Selection", fontsize=15)
    axes[0, 0].legend(fontsize=12, loc="lower left")
    axes[0, 0].xaxis.set_major_locator(plt.MultipleLocator(0.1))
    axes[0, 0].xaxis.set_minor_locator(plt.MultipleLocator(0.02))

    df_lbg_lbgnet_sorted = df_lbg_lbgnet.sort_values("efficiency")
    df_lbg_contrast_sorted = df_lbg_contrast.sort_values("efficiency")

    axes[0, 1].plot(
        df_lbg_lbgnet_sorted["efficiency"],
        df_lbg_lbgnet_sorted["purity"],
        color="cornflowerblue",
        label=lbgnet_label,
        linewidth=2,
        alpha=0.8,
    )
    axes[0, 1].plot(
        df_lbg_contrast_sorted["efficiency"],
        df_lbg_contrast_sorted["purity"],
        color="firebrick",
        label=contrast_label,
        linewidth=2,
        alpha=0.8,
    )

    axes[0, 1].set_xlabel("Efficiency [%]", fontsize=15)
    axes[0, 1].set_ylabel("Purity [%]", fontsize=15)
    axes[0, 1].set_title("Contaminant Selection", fontsize=15)
    axes[0, 1].legend(fontsize=12, loc="lower left")
    axes[0, 1].xaxis.set_major_locator(plt.MultipleLocator(10))
    axes[0, 1].xaxis.set_minor_locator(plt.MultipleLocator(2))
    axes[0, 1].set_ylim(70, 102)
    axes[0, 1].set_xlim(40, 102)

    axes[1, 0].plot(
        df_lbgnet["cl_th"],
        df_lbgnet["efficiency"],
        "-",
        color="cornflowerblue",
        label=(f"Efficiency ({lbgnet_label}) " f"{get_label('lbgnet', 'efficiency', metric_type='dz', width=width)}"),
        linewidth=2,
        alpha=0.8,
    )
    axes[1, 0].plot(
        df_lbgnet["cl_th"],
        df_lbgnet["purity"],
        ":",
        color="cornflowerblue",
        label=(f"Purity ({lbgnet_label}) " f"{get_label('lbgnet', 'purity', metric_type='dz', width=width)}"),
        linewidth=2,
        alpha=0.8,
    )
    axes[1, 0].plot(
        df_contrast["cl_th"],
        df_contrast["efficiency"],
        "-",
        color="firebrick",
        label=(f"Efficiency ({contrast_label}) " f"{get_label('zlbg', 'efficiency', metric_type='dz', width=width)}"),
        linewidth=2,
        alpha=0.8,
    )
    axes[1, 0].plot(
        df_contrast["cl_th"],
        df_contrast["purity"],
        ":",
        color="firebrick",
        label=(f"Purity ({contrast_label}) " f"{get_label('zlbg', 'purity', metric_type='dz', width=width)}"),
        linewidth=2,
        alpha=0.8,
    )

    axes[1, 0].set_xlabel("Confidence level " + r"$\tau$", fontsize=15)
    axes[1, 0].set_ylabel("Percentage [%]", fontsize=15)
    axes[1, 0].set_ylim(40, 102)
    axes[1, 0].set_xlim(0, 1.0)
    axes[1, 0].set_title("Redshift Performance", fontsize=15)
    axes[1, 0].legend(fontsize=12, loc="lower left")
    axes[1, 0].xaxis.set_major_locator(plt.MultipleLocator(0.1))

    axes[1, 0].xaxis.set_minor_locator(plt.MultipleLocator(0.02))

    df_lbgnet_sorted = df_lbgnet.sort_values("efficiency")
    df_contrast_sorted = df_contrast.sort_values("efficiency")

    axes[1, 1].plot(
        df_lbgnet_sorted["efficiency"],
        df_lbgnet_sorted["purity"],
        color="cornflowerblue",
        label=lbgnet_label,
        linewidth=2,
        alpha=0.8,
    )
    axes[1, 1].plot(
        df_contrast_sorted["efficiency"],
        df_contrast_sorted["purity"],
        color="firebrick",
        label=contrast_label,
        linewidth=2,
        alpha=0.8,
    )

    axes[1, 1].set_xlabel("Efficiency [%]", fontsize=15)
    axes[1, 1].set_ylabel("Purity [%]", fontsize=15)
    axes[1, 1].set_title("Redshift Performance", fontsize=15)
    axes[1, 1].legend(fontsize=12, loc="lower left")
    axes[1, 1].xaxis.set_major_locator(plt.MultipleLocator(10))
    axes[1, 1].xaxis.set_minor_locator(plt.MultipleLocator(2))
    axes[1, 1].set_ylim(70, 102)
    axes[1, 1].set_xlim(40, 102)


def canonicalize_class_label(label: str) -> str:
    """Map classifier labels onto a canonical uppercase representation."""
    normalized = str(label).strip().upper()
    return CLASS_LABEL_ALIASES.get(normalized, normalized)


def remap_class_labels(
    labels: Sequence[str],
    rename_map: dict[str, str] | None = None,
) -> np.ndarray:
    """Canonicalize and optionally rename a sequence of class labels."""
    remapped: list[str] = []
    for label in labels:
        canonical = canonicalize_class_label(label)
        if rename_map is not None:
            canonical = rename_map.get(canonical, canonical)
        remapped.append(canonical)
    return np.asarray(remapped, dtype=object)


def build_classification_matrix(
    y_true: Sequence[str],
    y_pred: Sequence[str],
    labels: Sequence[str],
) -> tuple[np.ndarray, np.ndarray]:
    """Return count and row-normalized confusion matrices for ordered labels."""
    ordered_labels = [canonicalize_class_label(label) for label in labels]
    true_labels = remap_class_labels(y_true)
    pred_labels = remap_class_labels(y_pred)

    counts = confusion_matrix(true_labels, pred_labels, labels=ordered_labels)
    row_totals = counts.sum(axis=1, keepdims=True)
    fractions = np.divide(
        counts,
        row_totals,
        out=np.zeros_like(counts, dtype=float),
        where=row_totals > 0,
    )
    return counts, fractions


def classification_matrix_text_color(
    value: float,
    image: AxesImage,
    luminance_threshold: float = 0.55,
) -> str:
    """Choose a readable annotation colour from the rendered colormap value."""
    red, green, blue, _ = image.cmap(image.norm(value))
    luminance = 0.299 * red + 0.587 * green + 0.114 * blue
    return "black" if luminance > luminance_threshold else "white"


def plot_classification_matrix(
    ax: plt.Axes,
    y_true: Sequence[str],
    y_pred: Sequence[str],
    labels: Sequence[str],
    cmap: str | object,
    display_labels: Sequence[str] | None = None,
    xlabel: str | None = "Predicted class",
    ylabel: str | None = "True class",
    add_colorbar: bool = True,
    annotation_fontsize: float = 20,
    label_fontsize: float = 16,
) -> tuple[np.ndarray, np.ndarray]:
    """Plot an annotated, row-normalized classification matrix.

    Parameters
    ----------
    ax : plt.Axes
        Target axes.
    y_true : Sequence[str]
        Ground-truth labels.
    y_pred : Sequence[str]
        Predicted labels.
    labels : Sequence[str]
        Ordered internal labels to include.
    cmap : str | object
        Matplotlib-compatible colormap.
    display_labels : Sequence[str] | None, optional
        Optional tick labels shown on the axes.
    xlabel : str | None, optional
        X-axis label. If None or empty, no label is drawn.
    ylabel : str | None, optional
        Y-axis label. If None or empty, no label is drawn.
    add_colorbar : bool, optional
        Whether to add a colorbar anchored to *ax*.
    annotation_fontsize : float, optional
        Font size used for the in-cell numeric annotations.
    label_fontsize : float, optional
        Font size used for the axis tick labels and axis labels.

    Returns
    -------
    tuple[np.ndarray, np.ndarray]
        ``(counts, fractions)`` for the plotted matrix.
    """
    counts, fractions = build_classification_matrix(y_true=y_true, y_pred=y_pred, labels=labels)
    shown_labels = (
        list(display_labels) if display_labels is not None else [canonicalize_class_label(label) for label in labels]
    )

    image = ax.imshow(fractions, vmin=0.0, vmax=1.0, cmap=cmap)
    ax.set_xticks(np.arange(len(shown_labels)), labels=shown_labels, rotation=45, ha="right")
    ax.set_yticks(np.arange(len(shown_labels)), labels=shown_labels)
    ax.set_xticklabels(ax.get_xticklabels(), fontsize=label_fontsize)
    ax.set_yticklabels(ax.get_yticklabels(), fontsize=label_fontsize)

    if xlabel:
        ax.set_xlabel(xlabel, fontsize=label_fontsize)
    else:
        ax.set_xlabel("")
    if ylabel:
        ax.set_ylabel(ylabel, fontsize=label_fontsize)
    else:
        ax.set_ylabel("")

    for row_index in range(fractions.shape[0]):
        for col_index in range(fractions.shape[1]):
            fraction = fractions[row_index, col_index]
            count = counts[row_index, col_index]
            text_color = classification_matrix_text_color(fraction, image)
            ax.text(
                col_index,
                row_index,
                f"{fraction:.2f}\n({count})",
                ha="center",
                va="center",
                color=text_color,
                fontsize=annotation_fontsize,
            )

    ax.set_xlim(-0.5, len(shown_labels) - 0.5)
    ax.set_ylim(len(shown_labels) - 0.5, -0.5)

    if add_colorbar:
        plt.colorbar(image, ax=ax, pad=0.04, label="Fraction of true class")

    return counts, fractions


def plot_named_efficiency_purity_grid(
    axes: np.ndarray,
    run_curves: dict[str, dict[str, pd.DataFrame]],
    colors: dict[str, object],
    contrast_curves: dict[str, pd.DataFrame] | None = None,
    contrast_label: str = "zlbg",
    contrast_color: str = "crimson",
) -> None:
    """Plot purity-efficiency grids for multiple named methods.

    Parameters
    ----------
    axes : np.ndarray
        A ``(2, 2)`` array of matplotlib axes.
    run_curves : dict[str, dict[str, pandas.DataFrame]]
        Mapping from run name to curve DataFrames. Each entry must contain the
        keys ``df_dz`` and ``df_lbg``.
    colors : dict[str, object]
        Mapping from run name to matplotlib-compatible colors.
    contrast_curves : dict[str, pandas.DataFrame] | None, optional
        Optional baseline curves with ``df_dz`` and ``df_lbg`` entries.
    contrast_label : str, optional
        Label used for the baseline method.
    contrast_color : str, optional
        Color used for the baseline method.
    """
    for ax in axes.flatten():
        ax.grid(True, which="both", alpha=0.3)
        ax.yaxis.set_major_locator(plt.MultipleLocator(10))
        ax.yaxis.set_minor_locator(plt.MultipleLocator(2))

    legend_handles = []
    legend_labels = []

    for run_name, run_data in run_curves.items():
        color = colors[run_name]
        df_dz = run_data["df_dz"]
        df_lbg = run_data["df_lbg"]
        df_dz_sorted = df_dz.sort_values("efficiency")
        df_lbg_sorted = df_lbg.sort_values("efficiency")

        axes[0, 0].plot(
            df_lbg["cl_th"],
            df_lbg["efficiency"],
            linestyle="-",
            color=color,
            linewidth=2,
            alpha=0.95,
        )
        axes[0, 0].plot(
            df_lbg["cl_th"],
            df_lbg["purity"],
            linestyle=":",
            color=color,
            linewidth=2,
            alpha=0.95,
        )
        (line_lbg,) = axes[0, 1].plot(
            df_lbg_sorted["efficiency"],
            df_lbg_sorted["purity"],
            color=color,
            linewidth=2.2,
            alpha=0.95,
        )
        legend_handles.append(line_lbg)
        legend_labels.append(run_name)

        axes[1, 0].plot(
            df_dz["cl_th"],
            df_dz["efficiency"],
            linestyle="-",
            color=color,
            linewidth=2,
            alpha=0.95,
        )
        axes[1, 0].plot(
            df_dz["cl_th"],
            df_dz["purity"],
            linestyle=":",
            color=color,
            linewidth=2,
            alpha=0.95,
        )
        axes[1, 1].plot(
            df_dz_sorted["efficiency"],
            df_dz_sorted["purity"],
            color=color,
            linewidth=2.2,
            alpha=0.95,
        )

    if contrast_curves is not None:
        df_contrast_dz = contrast_curves["df_dz"].sort_values("efficiency")
        df_contrast_lbg = contrast_curves["df_lbg"].sort_values("efficiency")

        axes[0, 0].plot(
            contrast_curves["df_lbg"]["cl_th"],
            contrast_curves["df_lbg"]["efficiency"],
            linestyle="-",
            color=contrast_color,
            linewidth=2.2,
            alpha=0.95,
        )
        axes[0, 0].plot(
            contrast_curves["df_lbg"]["cl_th"],
            contrast_curves["df_lbg"]["purity"],
            linestyle=":",
            color=contrast_color,
            linewidth=2.2,
            alpha=0.95,
        )
        (line_contrast,) = axes[0, 1].plot(
            df_contrast_lbg["efficiency"],
            df_contrast_lbg["purity"],
            color=contrast_color,
            linewidth=2.8,
            alpha=1.0,
            zorder=6,
        )
        legend_handles.append(line_contrast)
        legend_labels.append(contrast_label)

        axes[1, 0].plot(
            contrast_curves["df_dz"]["cl_th"],
            contrast_curves["df_dz"]["efficiency"],
            linestyle="-",
            color=contrast_color,
            linewidth=2.2,
            alpha=0.95,
        )
        axes[1, 0].plot(
            contrast_curves["df_dz"]["cl_th"],
            contrast_curves["df_dz"]["purity"],
            linestyle=":",
            color=contrast_color,
            linewidth=2.2,
            alpha=0.95,
        )
        axes[1, 1].plot(
            df_contrast_dz["efficiency"],
            df_contrast_dz["purity"],
            color=contrast_color,
            linewidth=2.8,
            alpha=1.0,
            zorder=6,
        )

    axes[0, 0].set_xlabel("Confidence level " + r"$\tau$", fontsize=15)
    axes[0, 0].set_ylabel("Percentage [%]", fontsize=15)
    axes[0, 0].set_ylim(40, 102)
    axes[0, 0].set_xlim(0, 1.0)
    axes[0, 0].set_title("Contaminant Selection", fontsize=15)
    axes[0, 0].xaxis.set_major_locator(plt.MultipleLocator(0.1))
    axes[0, 0].xaxis.set_minor_locator(plt.MultipleLocator(0.02))
    axes[0, 0].text(
        0.98,
        0.08,
        "solid = efficiency, dotted = purity",
        transform=axes[0, 0].transAxes,
        ha="right",
        fontsize=10,
    )

    axes[0, 1].set_xlabel("Efficiency [%]", fontsize=15)
    axes[0, 1].set_ylabel("Purity [%]", fontsize=15)
    axes[0, 1].set_title("Contaminant Selection", fontsize=15)
    axes[0, 1].xaxis.set_major_locator(plt.MultipleLocator(10))
    axes[0, 1].xaxis.set_minor_locator(plt.MultipleLocator(2))
    axes[0, 1].set_ylim(70, 102)
    axes[0, 1].set_xlim(40, 106)
    axes[0, 1].legend(legend_handles, legend_labels, fontsize=11, loc="lower right")

    axes[1, 0].set_xlabel("Confidence level " + r"$\tau$", fontsize=15)
    axes[1, 0].set_ylabel("Percentage [%]", fontsize=15)
    axes[1, 0].set_ylim(40, 102)
    axes[1, 0].set_xlim(0, 1.0)
    axes[1, 0].set_title("Redshift Performance", fontsize=15)
    axes[1, 0].xaxis.set_major_locator(plt.MultipleLocator(0.1))
    axes[1, 0].xaxis.set_minor_locator(plt.MultipleLocator(0.02))
    axes[1, 0].text(
        0.98,
        0.08,
        "solid = efficiency, dotted = purity",
        transform=axes[1, 0].transAxes,
        ha="right",
        fontsize=10,
    )

    axes[1, 1].set_xlabel("Efficiency [%]", fontsize=15)
    axes[1, 1].set_ylabel("Purity [%]", fontsize=15)
    axes[1, 1].set_title("Redshift Performance", fontsize=15)
    axes[1, 1].xaxis.set_major_locator(plt.MultipleLocator(10))
    axes[1, 1].xaxis.set_minor_locator(plt.MultipleLocator(2))
    axes[1, 1].set_ylim(70, 102)
    axes[1, 1].set_xlim(40, 106)


def plot_aug_method_comparison(
    lbg_ingestor,
    X_legacy,
    X_ivar,
    z_legacy,
    z_ivar,
    Y_legacy,
    tids_legacy,
    n_augment,
    ivar_source,
    ivar_ivar=None,
    n_examples: int = 3,
    rng=None,
    blue_cut_aug=None,
    save_path=None,
    mask_color: str = "orange",
):
    """Side-by-side legacy vs ivar augmentation comparison on shared sources.

    Both inputs are expected to be the **outputs** of ``augment_dataset`` with
    ``shuffle=False`` and the same ``n_augment``, so that pair indices align.
    Each example produces two stacked rows: the top row shows the original /
    shifted / augmented flux for legacy (left) and ivar (right) methods; the
    bottom row shows the corresponding ivar curves before vs after the shift,
    with masked pixels (``ivar == 0``) highlighted as coloured bands.

    Parameters
    ----------
    lbg_ingestor : LBGIngestor
        Source of the wavelength grid and label metadata.
    X_legacy, X_ivar : np.ndarray
        Augmented spectra arrays from each method. Shape ``(N, nwave)``.
    z_legacy, z_ivar : np.ndarray
        Redshift arrays aligned with the spectra arrays.
    Y_legacy : np.ndarray
        One-hot labels from the legacy run (used to filter LBG-likes).
    tids_legacy : np.ndarray
        TARGETID array aligned with the legacy run.
    n_augment : int
        ``n_augment`` value used when calling ``augment_dataset``.
    ivar_source : np.ndarray
        Per-row source ivar array (the original ivar for each anchor row).
        Shape ``(N, nwave)``. Anchor rows of either method work; the function
        only reads ``ivar_source[anchor]`` for ``anchor % n_augment == 0``.
    ivar_ivar : np.ndarray, optional
        Per-row ivar array returned by the ivar method. If given, used to
        plot the augmented-row 1-sigma envelope and the post-shift ivar curve.
    n_examples : int, optional
        Number of randomly sampled example sources.
    rng : np.random.Generator, optional
        Random generator for reproducibility. Defaults to ``np.random.default_rng()``.
    blue_cut_aug : float, optional
        If provided, draws a vertical blue-cutoff line on each panel.
    save_path : pathlib.Path or str, optional
        If given, the figure is saved at this path.
    mask_color : str, optional
        Colour used to highlight masked (``ivar == 0``) pixel runs.

    Returns
    -------
    matplotlib.figure.Figure
        The created figure.
    """
    if rng is None:
        rng = np.random.default_rng()

    is_lbg = lbg_ingestor.which_type(Y_legacy, ["LBG", "LAE", "LBGEA"])
    idx_lbg = np.flatnonzero(is_lbg)
    # Restrict to source-anchor indices (n == 0 within each augmentation block).
    idx_anchor = idx_lbg[idx_lbg % n_augment == 0]
    if idx_anchor.size == 0:
        raise ValueError("No LBG-like anchor rows found in legacy outputs.")

    chosen = rng.choice(idx_anchor, size=min(n_examples, idx_anchor.size), replace=False)

    n_rows = 2 * len(chosen)
    fig, axes = plt.subplots(
        n_rows,
        2,
        figsize=(13, 2.6 * n_rows),
        sharex=True,
        gridspec_kw={"height_ratios": [3, 1] * len(chosen)},
    )
    if n_rows == 1:
        axes = axes.reshape(1, 2)

    wave = lbg_ingestor.wave

    def _highlight_mask(ax, mask: np.ndarray, label: str | None = None) -> None:
        """Shade contiguous runs of ``mask == True`` with ``mask_color``."""
        if not np.any(mask):
            return
        m = mask.astype(int)
        edges = np.diff(np.r_[0, m, 0])
        starts = np.flatnonzero(edges == 1)
        ends = np.flatnonzero(edges == -1)
        first = True
        for s, e in zip(starts, ends):
            ax.axvspan(
                wave[s],
                wave[min(e, len(wave) - 1)],
                color=mask_color,
                alpha=0.15,
                label=label if first else None,
            )
            first = False

    for ex_idx, anchor in enumerate(chosen):
        # The first augmented row in the block is anchor + 1.
        aug = anchor + 1
        spec_type = lbg_ingestor.spectra_types[int(np.argmax(Y_legacy[anchor]))]
        z0 = float(z_legacy[anchor])
        za_legacy = float(z_legacy[aug])
        za_ivar = float(z_ivar[aug])

        rf_legacy = (1.0 + za_legacy) / (1.0 + z0)
        rf_ivar = (1.0 + za_ivar) / (1.0 + z0)

        ivar_src = ivar_source[anchor]
        mask_src = ivar_src <= 0.0

        flux_row = 2 * ex_idx
        ivar_row = 2 * ex_idx + 1

        for col_idx, (rf, za, X_aug, ivar_aug_row, label) in enumerate(
            [
                (rf_legacy, za_legacy, X_legacy, None, "legacy"),
                (
                    rf_ivar,
                    za_ivar,
                    X_ivar,
                    None if ivar_ivar is None else ivar_ivar[aug],
                    "ivar",
                ),
            ]
        ):
            ax_flux = axes[flux_row, col_idx]
            ax_ivar = axes[ivar_row, col_idx]

            ax_flux.plot(
                wave,
                X_legacy[anchor] - 10.0,
                color="royalblue",
                lw=0.7,
                label=rf"original $z_0$={z0:.3f}",
            )
            ax_flux.plot(
                wave * rf,
                X_legacy[anchor],
                color="steelblue",
                lw=0.7,
                label=rf"shifted to $z={za:.3f}$",
            )
            ax_flux.plot(
                wave,
                X_aug[aug] + 10.0,
                color="crimson",
                lw=0.7,
                label=rf"{label} aug. $z={za:.3f}$",
            )
            if ivar_aug_row is not None:
                sigma = np.zeros_like(wave, dtype=float)
                pos = ivar_aug_row > 0
                sigma[pos] = 1.0 / np.sqrt(ivar_aug_row[pos])
                ax_flux.fill_between(
                    wave,
                    X_aug[aug] + 10.0 - sigma,
                    X_aug[aug] + 10.0 + sigma,
                    color="crimson",
                    alpha=0.2,
                    label=r"$\pm\sigma$",
                )
            _highlight_mask(ax_flux, mask_src, label="source mask")
            for x in (wave[0] * rf, wave[-1] * rf):
                ax_flux.axvline(x, color="limegreen", lw=1.5, ls="--", alpha=0.5)
            if blue_cut_aug is not None:
                ax_flux.axvline(
                    blue_cut_aug,
                    color="navy",
                    lw=1.5,
                    ls=":",
                    alpha=0.7,
                    label=rf"blue cut {blue_cut_aug:.0f} A",
                )
            ax_flux.axhline(-10, color="gray", lw=1, ls="--")
            ax_flux.axhline(0, color="gray", lw=1, ls="--")
            ax_flux.axhline(10, color="gray", lw=1, ls="--")
            ax_flux.set_xlim(lbg_ingestor.l_min, lbg_ingestor.l_max)
            ax_flux.grid(alpha=0.3)
            if ex_idx == 0:
                ax_flux.set_title(f"{label} method", fontsize=14)
            if col_idx == 0:
                ax_flux.set_ylabel("Flux [arb]", fontsize=12)
            ax_flux.legend(
                loc="upper right",
                fontsize=8,
                title=f"TID {tids_legacy[anchor]} ({spec_type})",
                ncols=2,
            )

            ax_ivar.plot(
                wave,
                ivar_src,
                color="royalblue",
                lw=0.7,
                label="source ivar (detector)",
            )
            if ivar_aug_row is not None:
                ax_ivar.plot(
                    wave,
                    ivar_aug_row,
                    color="crimson",
                    lw=0.7,
                    ls="--",
                    label="augmented ivar",
                )
                _highlight_mask(ax_ivar, ivar_aug_row <= 0.0, label="aug. mask")
            else:
                _highlight_mask(ax_ivar, mask_src, label="source mask")
            if blue_cut_aug is not None:
                ax_ivar.axvline(
                    blue_cut_aug,
                    color="navy",
                    lw=1.5,
                    ls=":",
                    alpha=0.7,
                )
            ax_ivar.set_xlim(lbg_ingestor.l_min, lbg_ingestor.l_max)
            ax_ivar.set_yscale("log")
            ax_ivar.grid(alpha=0.3, which="both")
            if col_idx == 0:
                ax_ivar.set_ylabel("ivar", fontsize=12)
            ax_ivar.legend(loc="upper right", fontsize=8, ncols=2)
            ax_ivar.set_xlabel("WAVELENGTH [A]", fontsize=12)

    fig.tight_layout()
    if save_path is not None:
        fig.savefig(save_path, dpi=200, bbox_inches="tight")
    return fig
