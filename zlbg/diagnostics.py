"""
diagnostics script to generate plots and metrics
for evaluating classification performance
"""

import numpy as np
import matplotlib.pyplot as plt
from astropy.io import fits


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
    lamb_rf = np.asarray(
        hdr["CRVAL1"] + hdr["CDELT1"] * np.arange(hdr["NAXIS1"]), dtype=np.float64
    )
    color_list = ["red", "blue", "violet", "green"]
    label_list = [
        "LBG (no LAE)",
        "LBGEA (small LAE)",
        "LBGEA (medium LAE)",
        "LAE",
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
    plt.yscale('log')
    plt.show()

    return templates, lamb_rf


def plot_pca_comparison(
    coeffs=(0, 1),
    original_coeffs=None,
    augmented_coeffs=None,
    z_train_ori_lbg=None,
    z_train_lbg=None,
    n_augs=1,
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
    plt.tight_layout()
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
        plt.axvspan(
            cam_edges[i_cam][0], cam_edges[i_cam][1], color=cam_colors[i_cam], alpha=0.1
        )

    plt.grid()
    plt.legend(loc="upper right", ncols=2)
    plt.ylim(-0.2, 1.5)
    plt.title("PCA components")
    plt.xlabel("Wavelength [A]")
    plt.ylabel("Flux [arbitrary units]")


def get_label(net, statistic, metric_type='LBG', width=0.1):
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
    assert metric_type in ['LBG', 'dz'], "metric_type must be 'LBG' or 'dz'"
    assert statistic in ['efficiency', 'purity', 'outlier_rate'], "statistic must be 'efficiency', 'purity', or 'outlier_rate'"

    if metric_type == 'dz':
        metric_type = 'Δz'
    labels = {
        "efficiency": 
            rf"$\varepsilon_{{\mathrm{{{net}}}}}"
            rf"=\frac{{{{\rm N}}^{{\mathrm{{{metric_type}}}}}_{{\mathrm{{{net}}}}}}}"
            rf"{{{{\rm N}}^{{\mathrm{{{metric_type}}}}}_{{\mathrm{{VI}}}}}}$",

        "purity":
            rf"$\pi_{{\mathrm{{{net}}}}}"
            rf"=\frac{{{{\rm N}}^{{\mathrm{{{metric_type}}}}}_{{\mathrm{{{net}}}}}}}"
            rf"{{{{\rm N}}_{{\mathrm{{{net}}}}}}}$",

        "outlier_rate":
            rf"$\eta_{{\mathrm{{{net}}}}}"
            rf"=\frac{{{{\rm N}}^{{\mathrm{{LBG}}}}_{{|\Delta z|>{width}}}}}"
            rf"{{{{\rm N}}^{{\mathrm{{{metric_type}}}}}_{{\mathrm{{{net}}}}}}}$",
    }

    return labels[statistic]


def evaluate_purity_efficiency(sel_cl, z_b, z_t, is_lbg, width=0.1):
    """
    Returns (efficiency, purity) for z_best matching
    """
    #sel_cl = conf_lvl > conf_lvl_threshold

    n_net = np.sum(sel_cl) # maybe is_lbg as well ?
 
    if n_net == 0:
        return 1, 1

    is_good_redshift = (np.abs(z_t[sel_cl] - z_b[sel_cl]) <= width) & is_lbg[sel_cl]
    
    n_lbg_good_redshift = np.sum(is_good_redshift)
    n_lbg_vi = np.sum(is_lbg)

    # fraction of all samples that are selected
    efficiency = (n_lbg_good_redshift / n_lbg_vi) * 100.0

    # number of redshifts that are good among the selected ones
    purity = (n_lbg_good_redshift / n_net) * 100.0

    return efficiency, purity


def evaluate_purity_efficiency_LBG(sel_cl, is_lbg):
    """
    Returns (efficiency_LBG, purity_LBG) for true LBGs
    Efficiency_LBG = N_lbg_cnn / N_lbg_vi (fraction of LBGs recovered)
    Purity_LBG = N_lbg_cnn / N_cnn (fraction of accepted that are LBGs)
    """
    #sel_cl = conf_lvl > conf_lvl_threshold

    n_net = np.sum(sel_cl)
    n_lbg_net = np.sum(is_lbg & sel_cl)
    n_lbg_vi = np.sum(is_lbg)

    if n_lbg_vi == 0 or n_net == 0:
        return 0.0, 0.0

    efficiency_LBG = (n_lbg_net / n_lbg_vi) * 100.0
    purity_LBG = (n_lbg_net / n_net) * 100.0
    return efficiency_LBG, purity_LBG
