"""
Stores the LBG ingestor class.
"""

import numpy as np
import pandas as pd
import fitsio
import astropy.io.fits as fits
import tensorflow as tf
import yaml

from pathlib import Path
from astropy.table import Table
from scipy.interpolate import interp1d
from astropy.stats import sigma_clip

from zlbg.files import get_base_dir, get_data_dir

class LBGIngestor:
    """
    A class to read and process LBG (Lyman Break Galaxy) spectra and associated truth data.
    """

    def __init__(
        self,
        l_min=3600.0,
        l_max=9800.0,
        dl=8,
        classification="VI_spectype",
        random_state=1,
    ) -> None:
        """
        Initialize the LBGReader utility class.

        Parameters
        ----------
        l_min : float
            Minimum wavelength for the wavelength grid. Default is 3600.0.
        l_max : float
            Maximum wavelength for the wavelength grid. Default is 9800.0.
        dl : float
            Wavelength bin size for the wavelength grid. Default is 8.0. (Angstroms)
        classification : str
            The column name in the truth table that contains the object classification. Default is 'VI_spectype'.
        Returns
        -------
        None
        """
        self.rng = np.random.default_rng(random_state)

        # linear grid
        self.l_min = l_min
        self.l_max = l_max
        self.dl = dl  # 10 DESI bins per QuasaNet bin
        self.nbins_lin = int((self.l_max - self.l_min) / self.dl)
        self.wave = self.l_min + np.arange(self.nbins_lin) * self.dl

        self.data_root = get_data_dir()
        self.classification = classification

        if self.classification == "VI_spectype":
            self.spectra_types = [
                "UNKNOWN",
                "BAD",
                "ELG",
                "QSO",
                "LBG",
                "LBGEA",
                "LAE",
                "STAR",
            ]
            self.map_to_spectra_class = {
                "GALAXY": "ELG",
                "ELG": "ELG",
                "QSO": "QSO",
                "LBG": "LBG",
                "LAE": "LAE",
                "LBGEA": "LBGEA",
                "STAR": "STAR",
                "TBD": "UNKNOWN",
                "NOISE": "BAD",
                "WEAKCONT": "UNKNOWN",
            }
            self.with_z_crit = ["ELG", "GALAXY", "QSO", "LBG", "LAE", "LBGEA"]
        elif self.classification == "VI_CLASS":
            self.spectra_types = ["UNKNOWN", "ELG", "QSO", "LBG", "BAD"]
            self.map_to_spectra_class = {
                "UNKNOWN": "UNKNOWN",
                "ELG": "ELG",
                "QSO": "QSO",
                "LBG": "LBG",
                "BAD": "BAD",
            }
            self.with_z_crit = ["ELG", "QSO", "LBG"]
        elif self.classification is None:
            self.spectra_types = None
            self.map_to_spectra_class = {}
            self.with_z_crit = None

        if self.spectra_types is not None:
            self.original_spectra_types = self.spectra_types.copy()
        else:
            self.original_spectra_types = None

        self.lbg_lines = [
            "LYB",
            "CIII(1175)",
            "SiII(1190)",
            "SiIII(1207)",
            "LYA",
            "LYA(em)",
            "SiII(1260)",
            "OI(1302)",
            "SiII(1304)",
            "CII(1335)",
            "SiIV(1394)",
            "SiIV(1403)",
            "SiII(1527)",
            "CIV(1548)",
            "AlII(1671)",
            "CIII(1909)",
        ]

        self.absorber_IGM = {
            "Halpha": 6562.8,
            "OIII(5007)": 5006.843,  # change value compared to QuasarNet
            "OIII(4959)": 4958.911,  # change value compared to QuasarNet
            "Hbeta": 4862.68,
            "OII(doublet)": 3726.032,
            "MgI(2853)": 2852.96,
            "MgII(2804)": 2803.5324,
            "MgII(2796)": 2796.3511,
            "FeII(2600)": 2600.1724835,
            "FeII(2587)": 2586.6495659,
            "MnII(2577)": 2576.877,
            "FeII(2383)": 2382.7641781,
            "FeII(2374)": 2374.4603294,
            "FeII(2344)": 2344.2129601,
            "CIII(1909)": 1908.734,
            "AlIII(1863)": 1862.79113,
            "AlIII(1855)": 1854.71829,
            "AlII(1671)": 1670.7886,
            "FeII(1608)": 1608.4511,
            "CIV(1551)": 1550.77845,
            "CIV(eff)": 1549.06,
            "CIV(1548)": 1548.2049,
            "SiII(1527)": 1526.70698,
            "SiIV(1403)": 1402.77291,
            "SiIV(1394)": 1393.76018,
            "CII(1335)": 1334.5323,
            "SiII(1304)": 1304.3702,
            "OI(1302)": 1302.1685,
            "SiII(1260)": 1260.4221,
            "NV(1243)": 1242.804,
            "NV(1239)": 1238.821,
            "LYA(em)": 1217.5,  # LBG line partially absorbed
            "LYA": 1215.67,
            "SiIII(1207)": 1206.500,
            "NI(1200)": 1200.0,
            "SiII(1193)": 1193.2897,
            "SiII(1190)": 1190.4158,
            "CIII(1175)": 1175.0,  # to be updated with exact value....
            "OI(1039)": 1039.230,
            "OVI(1038)": 1037.613,
            "OVI(1032)": 1031.912,
            "LYB": 1025.72,
        }
        # from the templates reading, see diagnostics.py
        self.template_id_to_index = {
            "LBG": [0],
            "LBGEA": [1, 2],
            "LAE": [3],
        }

    def regrid(self, old_grid):
        """Generate the mapping from the old wavelength grid to the QuasarNet grid.

        Parameters
        ----------
        old_grid : numpy.ndarray
            The old wavelength grid.

        Returns
        -------
        bins : numpy.ndarray
            Array of length `len(old_grid)` where each element is the bin number
            in the new grid that the old wavelength bin is assigned to.
        w : numpy.ndarray
            Array of length `len(old_grid)` where each element is True if the old
            wavelength bin is contained within the new grid boundaries and False if
            it is not.
        """
        # log linear
        # bins = np.floor((np.log10(old_grid) - l_min) / dl).astype(int)
        # w = (bins >= 0) & (bins < nbins)
        # linear
        bins = np.floor((old_grid - self.l_min) / self.dl).astype(int)
        w = (bins >= 0) & (bins < self.nbins_lin)

        return bins, w

    def rebin(self, flux, ivar, w_grid):
        """Rebin flux to the QuasarNet wavelength grid.

        The process for rebinning flux is as follows. First, the flux is multiplied
        by the ivar. Then, each bin from the old wavelength grid is assigned to
        a new bin on the new grid. The `flux*ivar` assigned to each new bin
        is summed and stored. The `ivar` assigned to each bin is also summed and
        stored. These rebinned values are then returned.

        Parameters
        ----------
        flux : numpy.ndarray
            Input flux array of shape `(nspec, len(w_grid))`.
        ivar : numpy.ndarray
            Input ivar array of shape `(nspec, len(w_grid))`.
        w_grid: numpy.ndarray
            Input wavelength grid.

        Returns
        -------
        flux_out : numpy.ndarray
            Input flux rebinned onto the QuasarNet wavelength grid.
        ivar_out : numpy.ndarray
            Input ivar rebinned onto the QuasarNet wavelength grid.

        See Also
        --------
        regrid : Function that converts the old wavelength grid to the new grid.
        """
        new_grid, w = self.regrid(w_grid)

        fl_iv = flux * ivar

        # len(flux) will give number of spectra,
        # len(new_grid) will give number of output bins
        flux_out = np.zeros((len(flux), self.nbins_lin))
        ivar_out = np.zeros_like(flux_out)

        # These lines are necessary for SDSS spectra. For DESI
        # spectra nothing will change here, since the entire DESI grid is contained
        # within the QuasarNET one, but for BOSS/eBOSS the grid can extend out
        # past the QuasarNET grid and give negative bin values. I have tests that
        # confirm this still works on DESI data, don't worry.
        fl_iv = fl_iv[:, w]
        new_grid = new_grid[w]
        ivar_temp = ivar[:, w]

        for i in range(len(flux)):
            c = np.bincount(new_grid, weights=fl_iv[i, :])
            flux_out[i, : len(c)] += c
            c = np.bincount(new_grid, weights=ivar_temp[i, :])
            ivar_out[i, : len(c)] += c

        return flux_out, ivar_out

    @staticmethod
    def renormalize(flux, ivar):
        """Renormalize the flux for processing with QuasarNet.

        The process for renormalizing flux is as follows. First, the weighted mean
        of the flux is calculated, with the ivar as weights. Then the weighted root
        mean squared value of the flux minus the mean is computed, once again using
        the ivar as weights. The renormalized flux is the initial flux minus the
        weighted mean and then divided by the rms value.

        Parameters
        ----------
        flux : numpy.ndarray
            Input flux array of shape `(nspec, len(w_grid))`.
        ivar : numpy.ndarray
            Input ivar array of shape `(nspec, len(w_grid))`.

        Returns
        -------
        flux_out : numpy.ndarray
            Input flux renormalized for use with QuasarNet.
        """

        # axis=1 corresponds to the rebinned spectral axis
        # Finding the weighted mean both for normalization and for the rms
        mean = np.average(flux, axis=1, weights=ivar)[:, None]
        rms = np.sqrt(np.average((flux - mean) ** 2, axis=1, weights=ivar))[:, None]

        # Normalize by subtracting the weighted mean and dividing by the rms
        # as prescribed in the original QuasarNet paper.
        return (flux - mean) / rms

    def load_desi_coadd(self, filename, rows=None):
        """
        Load and renormalize a DESI coadded spectrographic exposure.

        This method will load a coadd file and renormalize as follows. First,
        spectra are rebinned to the QuasarNet wavelength grid. Rebinned spectra
        are divided by the rebinned IVAR to reweight the spectra. Next, rebinned
        spectra are normalized by subtracting the weighted mean of the spectra and
        then dividing the resultant spectra by its weighted rms. The rebinned IVAR
        is used for weighting. Any spectra where the IVAR is 0 for the entire
        wavelength grid is discarded.

        Parameters
        ----------
        filename : str
            Full path and filename of the coadd file to load.
        rows : numpy.ndarray, optional.
            Boolean array indicating whether each row should be loaded. True
            if the row should be loaded, False otherwise. Defaults to None, which
            loads all rows.

        Returns
        -------
        X_out : numpy.ndarray
            Renormalized and rebinned spectra. Output spectra will have shape
            `(nspectra, nbins)` where `nbins=443` for the QuasarNet wavelength grid.
        w : numpy.ndarray
            Array of length `sum(rows == True)` where each element is True if
            the spectra was kept in `camsX_out` and False if the spectra was discarded.

        See Also
        --------
        load_desi_daily : Load a daily exposure.
        """
        cams = ["B", "R", "Z"]
        with fitsio.FITS(filename) as h:
            # Load each cam sequentially, then rebin and merge
            # We will be rebinning down to 443, the input size of QuasarNet
            if rows is None:
                nfibers = len(h["B_FLUX"].read())
                rows = np.ones(nfibers, dtype="bool")
            else:
                nfibers = np.sum(rows > 0)
            # X_out = np.zeros((nfibers, 443))
            X_out = np.zeros((nfibers, self.nbins_lin))
            # ivar_out is the weights out, we use this for normalization
            # Use zeros_like so we only have to change one
            ivar_out = np.zeros_like(X_out)
            for c in cams:
                fluxname = f"{c}_FLUX"
                ivarname = f"{c}_IVAR"
                wname = f"{c}_WAVELENGTH"

                flux = h[fluxname].read()[rows, :]
                ivar = h[ivarname].read()[rows, :]
                w_grid = h[wname].read()

                new_flux, new_ivar = self.rebin(flux, ivar, w_grid)

                X_out += new_flux
                ivar_out += new_ivar

        non_zero = ivar_out != 0
        X_out[non_zero] /= ivar_out[non_zero]

        nonzero_weights = np.sum(ivar_out, axis=1) != 0

        X_out = X_out[nonzero_weights]
        ivar_out = ivar_out[nonzero_weights]

        X_out = self.renormalize(X_out, ivar_out)
        return X_out, np.where(nonzero_weights)[0], ivar_out

    def read_data_desi(self, filename, truth=None, z_lim=2.1, verbose=False):

        X, w, ivar = self.load_desi_coadd(filename)
        with fitsio.FITS(filename) as h:
            tids = h["FIBERMAP"].read(columns=["TARGETID"])

        tids = tids[w]
        tids = np.asarray([t[0] for t in tids])

        # Read the specially joined truth table and get each of the three
        # columns we're going to need.
        truth_data = Table.read(truth)

        truth_tids = truth_data["TARGETID"][:]
        z_conf = truth_data["VI_QUALITY"][:]
        z_truth = truth_data["VI_Z"]
        if self.classification is not None:
            objclass = truth_data[self.classification][:]

        # Remove any items that don't have a matching truth entry.
        in_truth = np.isin(tids, truth_tids)
        if verbose:
            print(f"{len(in_truth) - np.sum(in_truth)} spectra not in truth.")
        tids = tids[in_truth]
        X = X[in_truth]
        ivar = ivar[in_truth]

        # Making these dicts for easier access when we pass them off to labelize
        z_conf_dict = {t: z_conf[i] for i, t in enumerate(truth_tids)}
        z_dict = {t: z_truth[i] for i, t in enumerate(truth_tids)}

        if self.classification is not None:
            obj_dict = {t: objclass[i] for i, t in enumerate(truth_tids)}
            objclass = np.asarray([obj_dict[t] for t in tids])
        else:
            objclass = None

        z_conf = np.asarray([z_conf_dict[t] for t in tids])
        z = np.asarray([z_dict[t] for t in tids])

        if tids.size:
            Y = self.labelize(objclass, z, z_conf)
        else:
            Y = [[], [], [], [], [], []]

        return tids, X, Y, z, ivar

    def read_one_pixel_desi(self, prefix, suffix, pixel, truth=None):

        filename_spectra = prefix + str(pixel) + suffix

        if Path(filename_spectra).is_file():
            tids_p, X_p, Y_p, z_p, ivar_p = self.read_data_desi(
                filename=filename_spectra, truth=truth
            )
        else:
            raise FileNotFoundError(f"{filename_spectra} not found")

        tids = np.array(tids_p)
        X = np.array(X_p)
        Y = np.array(Y_p)
        z = np.array(z_p)
        ivar = np.array(ivar_p)

        return tids, X, Y, z, ivar

    def read_pixels_desi(self, prefix, suffix, pixel_list, truth):

        one_pixel = False
        for pix in pixel_list:
            tids_p, X_p, Y_p, z_p, ivar_p = self.read_one_pixel_desi(
                prefix=prefix, suffix=suffix, pixel=pix, truth=truth
            )
            if not one_pixel:
                tids = np.array(tids_p)
                X = np.array(X_p)
                Y = np.array(Y_p)
                z = np.array(z_p)
                ivar = np.array(ivar_p)
                one_pixel = True
            else:
                tids = np.concatenate((tids_p, tids), axis=0)
                X = np.concatenate((X_p, X), axis=0)
                Y = np.concatenate((Y_p, Y), axis=0)
                z = np.concatenate((z_p, z), axis=0)
                ivar = np.concatenate((ivar_p, ivar), axis=0)

        return tids, X, Y, z, ivar

    def read_one_tile_desi(self, prefix, suffix, truth=None):

        one_petal = 0
        for p in range(10):
            filename_spectra = prefix + str(p) + suffix
            if Path(filename_spectra).is_file():
                tids_p, X_p, Y_p, z_p, ivar_p = self.read_data_desi(
                    filename=filename_spectra,
                    truth=truth,
                )
            else:
                print(f"{filename_spectra} not found")
            if tids_p.size != 0:
                if one_petal == 0:
                    tids = np.array(tids_p)
                    X = np.array(X_p)
                    Y = np.array(Y_p)
                    z = np.array(z_p)
                    ivar = np.array(ivar_p)
                    one_petal = 1
                else:
                    tids = np.concatenate((tids_p, tids), axis=0)
                    X = np.concatenate((X_p, X), axis=0)
                    Y = np.concatenate((Y_p, Y), axis=0)
                    z = np.concatenate((z_p, z), axis=0)
                    ivar = np.concatenate((ivar_p, ivar), axis=0)

        return tids, X, Y, z, ivar

    def read_tiles_desi(self, prefix_list, suffix_list, truth_list):

        one_tile = 0
        for p, s, t in zip(prefix_list, suffix_list, truth_list):
            tids_p, X_p, Y_p, z_p, ivar_p = self.read_one_tile_desi(prefix=p, suffix=s, truth=t)
            if one_tile == 0:
                tids = np.array(tids_p)
                X = np.array(X_p)
                Y = np.array(Y_p)
                z = np.array(z_p)
                ivar = np.array(ivar_p)
                one_tile = 1
            else:
                tids = np.concatenate((tids_p, tids), axis=0)
                X = np.concatenate((X_p, X), axis=0)
                Y = np.concatenate((Y_p, Y), axis=0)
                z = np.concatenate((z_p, z), axis=0)
                ivar = np.concatenate((ivar_p, ivar), axis=0)

        return tids, X, Y, z, ivar

    def which_type(self, Y, types):
        """
        Return a boolean array indicating which samples belong to any of the specified types.
        Parameters
        ----------
        Y : numpy.ndarray
            One-hot encoded label matrix of shape (nsamples, nspectra_types).
        types : list of str
            List of spectral types to check for (e.g., ["LBG", "LAE", "LBGEA"]).
        """
        # check if Y is an array of "argmax" from the 1 hot labels
        if Y.ndim == 1:
            idx = [
                self.spectra_types.index(t) for t in types if t in self.spectra_types
            ]
            return np.isin(Y, idx)

        # else, Y is the one-hot encoded labels
        if Y.shape[1] != len(self.spectra_types):
            raise ValueError("Y does not have the correct number of columns")
        idx = [self.spectra_types.index(t) for t in types if t in self.spectra_types]
        return (Y[:, idx] == 1).any(axis=1)

    def labels_to_one_hot(
        self,
        labels: list[str] | np.ndarray,
        use_original_spectra_types: bool = False,
    ) -> np.ndarray:
        """Convert class labels to a one-hot matrix.

        Parameters
        ----------
        labels : list[str] | np.ndarray
            Sequence of class labels.
        use_original_spectra_types : bool, optional
            If True, use the original pre-contracted label set.

        Returns
        -------
        np.ndarray
            One-hot encoded labels with shape ``(nsamples, nclasses)``.
        """
        if use_original_spectra_types and self.original_spectra_types is not None:
            spectra_types = self.original_spectra_types
        else:
            spectra_types = self.spectra_types

        if spectra_types is None:
            raise ValueError("spectra_types is not defined for this ingestor")

        labels_array = np.asarray(labels, dtype=str)
        one_hot = np.zeros((labels_array.size, len(spectra_types)), dtype=float)
        label_to_index = {label: index for index, label in enumerate(spectra_types)}

        for index, label in enumerate(labels_array):
            if label not in label_to_index:
                raise ValueError(f"Unknown label '{label}' for spectra types {spectra_types}")
            one_hot[index, label_to_index[label]] = 1.0

        return one_hot

    def contract_labels(self, Y: np.ndarray, update_ingestor: bool = False) -> np.ndarray:
        """Contract the full label matrix into the QuasarNET label set.

        Parameters
        ----------
        Y : np.ndarray
            One-hot encoded label matrix in the original ``VI_spectype`` space.
        update_ingestor : bool, optional
            If True, update the ingestor classification metadata to reflect the
            contracted labels.

        Returns
        -------
        np.ndarray
            Contracted one-hot label matrix.
        """
        if self.original_spectra_types is None:
            raise ValueError("original_spectra_types is not defined")
        if Y.shape[1] != len(self.original_spectra_types):
            raise ValueError("Y does not have the correct number of columns")

        Y_contracted = np.zeros((Y.shape[0], 5), dtype=Y.dtype)
        label_map = {
            "UNKNOWN": 0,
            "ELG": 1,
            "QSO": 2,
            "LBG": 3,
            "LAE": 3,
            "LBGEA": 3,
            "BAD": 4,
        }
        for index, label in enumerate(self.original_spectra_types):
            if label in label_map:
                Y_contracted[:, label_map[label]] += Y[:, index]
        assert np.all(
            Y_contracted.sum(axis=1) == 1
        ), "Each sample must belong to exactly one contracted class"

        if update_ingestor:
            self.classification = "VI_CLASS"
            self.spectra_types = ["UNKNOWN", "ELG", "QSO", "LBG", "BAD"]

        return Y_contracted

    def reclassify(self, Y):
        ## kind of a hardcoded method to contract labels into unknown, bad, lbg, elg, qso
        """
        Contract the one-hot encoded label matrix into a smaller set of labels:
        - UNKNOWN
        - ELG
        - QSO
        - LBG (includes LBG, LAE, LBGEA)
        - BAD
        from the original set of labels (spectra_types).
        only works for VI_spectype classification for now.
        """
        if self.classification != "VI_spectype":
            raise ValueError(
                "contract_labels only works for VI_spectype classification"
            )
        return self.contract_labels(Y, update_ingestor=True)

    def reset_rng(self, random_state):
        """
        Reset the random number generator with a new seed.
        Parameters
        ----------
        random_state : int
            The new seed for the random number generator.
        """
        self.rng = np.random.default_rng(random_state)

    def labelize(self, objclass, z, z_conf):
        """
        Labelize dataset as a one-hot encoding matrix based on the configured classification type.
        Parameters
        ----------
        objclass : numpy.ndarray
            Array of object classifications corresponding to each spectra.
        z : numpy.ndarray
            Array of redshifts corresponding to each spectra.
        z_conf : numpy.ndarray
            Array of confidence values corresponding to each spectra.
        """
        if self.classification is None:
            # hardcoded number of labels for shaping, doesnt matter really
            return np.full((len(z), 5), 0, dtype=int)

        objclass_upper = np.char.upper(objclass)
        mapped_classes = np.array(
            [
                self.map_to_spectra_class.get(cls, "UNKNOWN").upper()
                for cls in objclass_upper
            ]
        )
        mask_z_conf = z_conf >= 2.5

        labels = self.spectra_types
        label_to_index = {label: idx for idx, label in enumerate(labels)}
        self.label_to_index = label_to_index
        Y = np.zeros((len(objclass), len(labels)), dtype=int)

        # Setup sets for classification logic
        bad_types = {"BAD", "NOISE"}
        unknown_types = {"UNKNOWN", "TBD", "WEAKCONT"}
        z_sensitive_types = set(label.upper() for label in self.with_z_crit)

        for i, cls in enumerate(mapped_classes):
            if cls in unknown_types:
                label = "UNKNOWN"
            elif cls in bad_types or cls not in z_sensitive_types or not mask_z_conf[i]:
                label = "BAD" if "BAD" in label_to_index else "UNKNOWN"
            elif cls in label_to_index:
                label = cls
            else:
                label = "UNKNOWN"
            Y[i, label_to_index[label]] = 1

        assert np.all(
            Y.sum(axis=1) == 1
        ), "Each sample must belong to exactly one class"
        return Y

    def train_test_split(
        self, no_train_tids_lbgs, tids, Y, test_size=0.25, val_size=0.15
    ):
        """
        Split dataset into train/validation/test sets.

        Rules:
        - LBGs listed in `no_train_tids_lbgs` are held out for testing.
        - Bad/Unknown labeled objects always go to the test set.
        - Contaminants are split randomly with probability `test_size` on the unique TIDS.
        - If val_size > 0, validation set is taken from the training set (after test split).
        """
        label_names = self.spectra_types
        idx_lbgs = [
            label_names.index(n) for n in ["LBG", "LAE", "LBGEA"] if n in label_names
        ]
        idx_bad_unknown = [
            label_names.index(n) for n in ["BAD", "UNKNOWN"] if n in label_names
        ]
        idx_contaminants = [
            label_names.index(n) for n in ["ELG", "QSO", "STAR"] if n in label_names
        ]

        is_lbg = (Y[:, idx_lbgs] == 1).any(axis=1)
        is_bad_or_unknown = (Y[:, idx_bad_unknown] == 1).any(axis=1)
        is_contaminant = (Y[:, idx_contaminants] == 1).any(axis=1)
        assert np.all(
            is_lbg | is_bad_or_unknown | is_contaminant
        ), "Some objects are neither LBG, bad/unknown, or contaminants!"

        print(
            f"Total objects: {len(tids)}, LBGs: {np.sum(is_lbg)}, bad/unknown: {np.sum(is_bad_or_unknown)}, contaminants: {np.sum(is_contaminant)}, no_train LBGs: {len(no_train_tids_lbgs)}"
        )

        is_lbg_train = is_lbg & ~np.isin(tids, no_train_tids_lbgs)

        unique_contam_tids = np.unique(tids[is_contaminant])
        random_split_unique = self.rng.random(len(unique_contam_tids))
        contam_test_tids = unique_contam_tids[random_split_unique < test_size]

        is_contaminant_test = is_contaminant & np.isin(tids, contam_test_tids)
        is_contaminant_train = is_contaminant & ~is_contaminant_test

        is_test = (
            is_bad_or_unknown | is_contaminant_test | np.isin(tids, no_train_tids_lbgs)
        )
        is_train_initial = is_lbg_train | is_contaminant_train

        if val_size > 0:
            unique_train_tids = np.unique(tids[is_train_initial])
            random_val_split = self.rng.random(len(unique_train_tids))
            val_tids = unique_train_tids[random_val_split < val_size]

            is_validate = is_train_initial & np.isin(tids, val_tids)
            is_train = is_train_initial & ~is_validate
        else:
            is_train = is_train_initial
            is_validate = np.zeros(len(tids), dtype=bool)

        train_mask = is_train
        test_mask = is_test
        val_mask = is_validate

        assert np.all(~(is_train & is_test)), "Training and test sets overlap!"
        if val_size > 0:
            assert np.all(
                ~(is_train & is_validate)
            ), "Training and validation sets overlap!"
            assert np.all(~(is_test & is_validate)), "Test and validation sets overlap!"
            assert np.all(
                is_train | is_test | is_validate
            ), "Some objects are in none of the sets!"
            assert (
                np.intersect1d(tids[is_train], tids[is_validate]).size == 0
            ), "Train and validation share TIDs!"
            assert (
                np.intersect1d(tids[is_train], tids[is_test]).size == 0
            ), "Train and test share TIDs!"
            assert (
                np.intersect1d(tids[is_validate], tids[is_test]).size == 0
            ), "Validation and test share TIDs!"
        else:
            assert np.all(
                is_train | is_test
            ), "Some objects are neither in training nor test sets!"

        assert (
            np.intersect1d(tids[is_train], no_train_tids_lbgs).size == 0
        ), "Some train IDs are in the no-train list."
        assert np.all(
            is_bad_or_unknown <= is_test
        ), "Some bad/unknown objects are in the training set!"
        assert (
            np.intersect1d(np.unique(tids[is_contaminant_train]), contam_test_tids).size
            == 0
        ), "Some contaminant TIDs are in both training and test sets!"

        ## also check that each dataset has at least one of each class
        for split_name, split_mask in zip(
            ["train", "test", "val"], [train_mask, test_mask, val_mask]
        ):
            split_Y = Y[split_mask]
            for i in range(Y.shape[1]):
                if i not in idx_bad_unknown or i not in [label_names.index("STAR")]:
                    n_class = np.sum(split_Y[:, i] == 1)
                    if n_class == 0:
                        print(
                            f"Warning: no objects of class {label_names[i]} in {split_name} set."
                        )

        return train_mask, test_mask, val_mask

    @staticmethod
    def pixel_to_spectype(pixel):
        """
        Map pixel index to spectrum type for simulated LBGs.
        """
        # specific method for simulated LBGs
        if pixel == 0:
            return "LAE"
        if pixel == 1:
            return "LBG"
        if pixel == 2:
            return "LBGEA"
        if pixel == 3:
            return "LBGEA"

    def show_categories(self, Y):
        """
        Print the number of samples in each category.
        """
        if self.spectra_types is None:
            raise ValueError("galaxy_types is not defined")

        for i, g in enumerate(self.spectra_types):
            print(f"number of {g}s: ", np.sum((Y[:, i] == 1)))

    def request_sample(self, sample="VI", depths=None):
        """
        Request a specific sample from the datasets.
        Available samples are:
        - "VI": Visual Inspection sample of LBGs from tile 80871.
        - "ELG": ELG sample from deep-fuji.
        - "QSO": QSO sample from deep-fuji.
        - "Sim LBG": Simulated LBG sample (all, odd or even)
        - "t26_SUPRIME": Independent sample of LBGs from Tertiary 26 SUPRIME selection.
        - "XMM": Independent sample of LBGs from XMM field tertiary 15 (NOTE: redshift defintion is different).

        Parameters
        ----------
        sample : str
            The sample to request. Must be one of "VI", "ELG", "QSO", "Sim LBG",
            "t26_SUPRIME", or "XMM".
        depth : str, optional
            Optionally, a specific observation depth (depends on the chosen sample).
        """
        avb_samples = ["VI", "ELG", "QSO", "t26_SUPRIME", "XMM"]
        if sample not in avb_samples and "Sim LBG" not in sample:
            raise ValueError(
                f"sample must be one of {avb_samples} or include 'Sim LBG'"
            )

        def format_depth(depths, accepted_depths):
            if depths is None:
                depths = accepted_depths
            if isinstance(depths, str):
                depths = [depths]
            for d in depths:
                if d not in accepted_depths:
                    raise ValueError(f"depth must be one of {accepted_depths}")
            assert depths is not None, "Depths must not be None"
            assert len(depths) > 0, "No depths specified"
            return depths

        vi_dir = get_data_dir()

        prefix_list = []
        suffix_list = []
        truth_list = []

        if sample == "VI":
            depths = format_depth(depths, accepted_depths=["max", "120min", "60min"])

            if "max" in depths:
                #### tile 80871 with VI (deep-fuji)
                prefix_list.append(
                    "/global/cfs/cdirs/desi/spectro/redux/deep-fuji/tiles/cumulative/80871/20210430/coadd-"
                )
                suffix_list.append("-80871-thru20210430.fits")
                truth_list.append(self.data_root / "80871_VI.fits")  # TMG and BXU

                #### tile 80871 with VI (loa)
                prefix_list.append(
                    "/global/cfs/cdirs/desi/spectro/redux/loa/tiles/cumulative/80871/20210430/coadd-"
                )
                suffix_list.append("-80871-thru20210430.fits")
                truth_list.append(self.data_root / "80871_VI.fits")  # TMG and BXU

            if "120min" in depths:
                #### tile 80871 with VI (deep-fuji) - 120 minutes
                for subset in range(1, 2):
                    prefix_list.append(
                        "/global/cfs/cdirs/desi/users/raichoor/laelbg/deep-fuji/tiles/120min/80871/"
                        + str(subset)
                        + "/coadd-"
                    )
                    suffix_list.append("-80871-120min" + str(subset) + ".fits")
                    truth_list.append(self.data_root / "80871_VI.fits")  # TMG and BXU

            if "60min" in depths:
                #### tile 80871 with VI (deep-fuji) - 60 minutes
                for subset in range(1, 5):
                    prefix_list.append(
                        "/global/cfs/cdirs/desi/users/raichoor/laelbg/deep-fuji/tiles/60min/80871/"
                        + str(subset)
                        + "/coadd-"
                    )
                    suffix_list.append("-80871-60min" + str(subset) + ".fits")
                    truth_list.append(self.data_root / "80871_VI.fits")  # TMG and BXU

        elif sample == "t26_SUPRIME":
            # Independent sample of LBGs
            # VI Arjun (Tertiary 26) SUPRIME selection
            # Warning : definition of redshifts is a bit different here
            prefix = "/global/cfs/cdirs/desi/users/raichoor/laelbg/loa/healpix/tertiary26-thru20230416-loa/coadd-"
            suffix = ".fits"
            truth = self.data_root / "t26_lbg_suprime_VI.fits"

            pixel_list = [27245, 27247, 27256, 27257, 27258, 27259, 27344]

            return self.read_pixels_desi(prefix, suffix, pixel_list, truth)

        elif sample == "XMM":
            # Independent sample of LBGs
            # XMM 300 objects VIed by Vanina
            # Coadd helpix XMM field  tertiary 15
            prefix = "/global/cfs/cdirs/desi/users/raichoor/laelbg/loa/healpix/tertiary15-thru20221216-loa/coadd-"
            suffix = ".fits"
            truth = self.data_root / "xmm_tertiary15_VI.fits"

            pixel_list = [17677, 17679, 17682, 17686, 17688, 17689, 17690, 17691]

            return self.read_pixels_desi(prefix, suffix, pixel_list, truth)

        elif sample == "ELG":
            depths = format_depth(depths, accepted_depths=["4x", "1x"])
            # ELG sample

            if "4x" in depths:
                ### fuji 4x depth
                prefix_list.append(
                    "/global/cfs/cdirs/desi/spectro/redux/fuji/tiles/4x_depth/80606/1/coadd-"
                )
                suffix_list.append("-80606-4xsubset1.fits")
                truth_list.append(self.data_root / "VI_ELG_for_CNN_LBG.fits")

                prefix_list.append(
                    "/global/cfs/cdirs/desi/spectro/redux/fuji/tiles/4x_depth/80608/1/coadd-"
                )
                suffix_list.append("-80608-4xsubset1.fits")
                truth_list.append(self.data_root / "VI_ELG_for_CNN_LBG.fits")

                prefix_list.append(
                    "/global/cfs/cdirs/desi/spectro/redux/fuji/tiles/4x_depth/80608/2/coadd-"
                )
                suffix_list.append("-80608-4xsubset2.fits")
                truth_list.append(self.data_root / "VI_ELG_for_CNN_LBG.fits")

                prefix_list.append(
                    "/global/cfs/cdirs/desi/spectro/redux/fuji/tiles/4x_depth/80608/3/coadd-"
                )
                suffix_list.append("-80608-4xsubset3.fits")
                truth_list.append(self.data_root / "VI_ELG_for_CNN_LBG.fits")

            if "1x" in depths:
                #### tile 80606 loa 1x depth
                for subset in range(1, 3):
                    prefix_list.append(
                        "/global/cfs/cdirs/desi/spectro/redux/loa/tiles/1x_depth/80606/"
                        + str(subset)
                        + "/coadd-"
                    )
                    suffix_list.append("-80606-1x_depth-" + str(subset) + ".fits")
                    truth_list.append(self.data_root / "VI_ELG_for_CNN_LBG.fits")

                #### tile 80608 loa 1x depth
                for subset in range(1, 6):
                    prefix_list.append(
                        "/global/cfs/cdirs/desi/spectro/redux/loa/tiles/1x_depth/80608/"
                        + str(subset)
                        + "/coadd-"
                    )
                    suffix_list.append("-80608-1x_depth-" + str(subset) + ".fits")
                    truth_list.append(self.data_root / "VI_ELG_for_CNN_LBG.fits")

        elif sample == "QSO":
            depths = format_depth(depths, accepted_depths=["4x", "1x"])

            if "4x" in depths:
                # QSO sample
                prefix_list.append(
                    "/global/cfs/cdirs/desi/spectro/redux/fuji/tiles/4x_depth/80605/1/coadd-"
                )
                suffix_list.append("-80605-4xsubset1.fits")
                truth_list.append(self.data_root / "VI_QSO_for_CNN_LBG.fits")

                prefix_list.append(
                    "/global/cfs/cdirs/desi/spectro/redux/fuji/tiles/4x_depth/80607/1/coadd-"
                )
                suffix_list.append("-80607-4xsubset1.fits")
                truth_list.append(self.data_root / "VI_QSO_for_CNN_LBG.fits")

                prefix_list.append(
                    "/global/cfs/cdirs/desi/spectro/redux/fuji/tiles/4x_depth/80607/2/coadd-"
                )
                suffix_list.append("-80607-4xsubset2.fits")
                truth_list.append(self.data_root / "VI_QSO_for_CNN_LBG.fits")

            if "1x" in depths:
                #### tile 80605 loa 1x depth
                for subset in range(1, 5):
                    prefix_list.append(
                        "/global/cfs/cdirs/desi/spectro/redux/loa/tiles/1x_depth/80605/"
                        + str(subset)
                        + "/coadd-"
                    )
                    suffix_list.append("-80605-1x_depth-" + str(subset) + ".fits")
                    truth_list.append(self.data_root / "VI_QSO_for_CNN_LBG.fits")

                #### tile 80607 loa 1x depth
                for subset in range(1, 5):
                    prefix_list.append(
                        "/global/cfs/cdirs/desi/spectro/redux/loa/tiles/1x_depth/80607/"
                        + str(subset)
                        + "/coadd-"
                    )
                    suffix_list.append("-80607-1x_depth-" + str(subset) + ".fits")
                    truth_list.append(self.data_root / "VI_QSO_for_CNN_LBG.fits")

        elif "Sim LBG" in sample:
            if "all" in sample:
                sample = "even odd"
            pixel_list = [0, 1, 2, 3]
            prefix_list.append(
                "/global/cfs/cdirs/desi/users/raichoor/laelbg/simulated_LBGs/coadd-"
            )
            prefix = str(vi_dir / "simu_coadd_new/coadd-lbg-")
            suffix = "-120min-22.5mag24.5-dmag0.5-2.0z4.5.fits"
            tids_even, tids_odd = None, None
            if "even" in sample:
                truth = str(vi_dir / "simu_coadd_new/lbg_0_even_100_300.fits")
                tids_even, X_even, Y_even, z_even = self.read_pixels_desi(
                    prefix, suffix, pixel_list, truth
                )
            if "odd" in sample:
                pixel_list = [0, 1, 2, 3]
                truth = str(vi_dir / "simu_coadd_new/lbg_0_odd_100_300.fits")
                tids_odd, X_odd, Y_odd, z_odd = self.read_pixels_desi(
                    prefix, suffix, pixel_list, truth
                )
            if tids_even is not None and tids_odd is not None:
                tids = np.concatenate((tids_even, tids_odd), axis=0)
                X = np.concatenate((X_even, X_odd), axis=0)
                Y = np.concatenate((Y_even, Y_odd), axis=0)
                z = np.concatenate((z_even, z_odd), axis=0)
            elif tids_even is not None:
                tids, X, Y, z = tids_even, X_even, Y_even, z_even
            elif tids_odd is not None:
                tids, X, Y, z = tids_odd, X_odd, Y_odd, z_odd
            return tids, X, Y, z, np.ones_like(z)  # dummy ivar since we dont have it for the simulated LBGs

        return self.read_tiles_desi(prefix_list, suffix_list, truth_list)

    @staticmethod
    def zscore_spectra(flux, sigma_clip_level=None):
        """
        Z-score normalize an array of spectra with optional sigma clipping.

        Parameters
        ----------
        flux : np.ndarray
            Array of flux values. Can be 1D (single spectrum) or 2D (multiple spectra).
            If 2D, shape should be (n_spectra, n_wavelength).
        sigma_clip_level : float, optional
            If provided, sigma-clip outliers at this level before computing statistics.
            Typical values: 2-3. If None, no clipping is applied.

        Returns
        -------
        normalized : np.ndarray
            Z-score normalized spectrum/spectra with same shape as input.
            Each spectrum will have mean ≈ 0 and std ≈ 1.
        """
        flux = np.asarray(flux)
        is_1d = flux.ndim == 1

        if is_1d:
            flux = flux.reshape(1, -1)

        if sigma_clip_level is not None:
            clipped = sigma_clip(flux, sigma=sigma_clip_level, axis=1, maxiters=5)
            mean = np.ma.mean(clipped, axis=1, keepdims=True)
            std = np.ma.std(clipped, axis=1, keepdims=True)
            normalized = (flux - mean.data) / std.data
        else:
            mean = np.mean(flux, axis=1, keepdims=True)
            std = np.std(flux, axis=1, keepdims=True)

            assert np.all(
                std > 0
            ), "Standard deviation is zero for at least one spectrum."
            normalized = (flux - mean) / std

        if is_1d:
            return normalized.squeeze()

        return normalized

    def augment_dataset(
        self,
        X,
        Y,
        z,
        depth,
        ivar,
        tids,
        templates,
        wl_template,
        redshift_range=(2, 4.5),
        n_windows=5,
        n_augment=2,
        shuffle=True,
        do_zscore=False,
        sigma_clip_level=None,
        blend_window=50,
    ):
        """
        Augment the dataset by shifting the redshift of LBG spectra and completing
        missing wavelength coverage using templates.

        Parameters
        ----------
        X : np.ndarray
            Original spectra array of shape (nsamples, nwavelengths).
        Y : np.ndarray
            One-hot encoded labels array of shape (nsamples, nspectra_types).
        z : np.ndarray
            Redshift array of shape (nsamples,).
        tids : np.ndarray
            TARGETID array of shape (nsamples,).
        depth : np.ndarray
            Observation depth array of shape (nsamples,).
        ivar : np.ndarray
            Inverse variance array of shape (nsamples, nwavelengths).
        templates : np.ndarray
            Template spectra array of shape (ntemplates, ntemplate_wavelengths).
        wl_template : np.ndarray
            Wavelength array corresponding to the templates of shape (ntemplate_wavelengths,).
        redshift_range : tuple, optional
            Range of redshifts to sample from for augmentation (min_z, max_z).
        n_windows : int, optional
            Number of wavelength windows to use for noise/amplitude estimation.
        n_augment : int, optional
            Number of augmented samples to create per original LBG spectrum.
        shuffle : bool, optional
            Whether to shuffle the final augmented dataset.
        do_zscore : bool, optional
            Whether to z-score normalize spectra before augmentation.
        sigma_clip_level : float, optional
            Sigma clipping level for z-score normalization if do_zscore is True.

        Returns
        -------
        X_aug : np.ndarray
            Augmented spectra array.
        Y_aug : np.ndarray
            Augmented one-hot encoded labels array.
        z_aug : np.ndarray
            Augmented redshift array.
        tids_aug : np.ndarray
            Augmented TARGETID array.
        is_augmented : np.ndarray
            Boolean array indicating which samples are augmented (True) vs original (False).
        depth_aug : np.ndarray
            Augmented observation depth array.
        """

        if n_augment == 1:
            ## z-score dataset if needed
            if do_zscore:
                X_zs = self.zscore_spectra(X, sigma_clip_level=sigma_clip_level)
            else:
                X_zs = X
            return X_zs, Y, z, tids, np.zeros(len(tids), dtype=bool), depth

        #### here we do the data augmentation in redshift. The data augmentation is already done in noise / photometry by subsampling
        # exposures. Our goal here is to shift the local redshift of sources and complete the spectrum to match the wavelength coverage
        # of DESI. This augmentation is only done on the LBGs, LAEs, and LBGEAs. We complete the spectrum with templates on the wavelengths
        # we do not have data for, since they shift out of frame.

        # simple argument checks
        assert len(redshift_range) == 2, "redshift_range must be a tuple of length 2"
        assert (
            redshift_range[0] < redshift_range[1]
        ), "redshift_range[0] must be less than redshift_range[1]"
        assert n_windows > 0, "n_windows must be greater than 0"
        assert n_augment >= 1, "n_augment must be at least 1"

        assert (
            len(wl_template) == templates.shape[1]
        ), "wl_template must match templates data shape"

        ## z_score both X and templates to be consistent
        # if do_zscore:
        #    X = self.zscore_spectra(X, sigma_clip_level=sigma_clip_level)
        #   templates = self.zscore_spectra(templates, sigma_clip_level=sigma_clip_level)

        # split the dataset into contaminants and non-contaminants as only the LBG spectra will be augmented
        is_lbg = self.which_type(Y, types=["LBG", "LAE", "LBGEA"])
        tids_no_contam = tids[is_lbg]
        X_no_contam = X[is_lbg]
        z_no_contam = z[is_lbg]
        Y_no_contam = Y[is_lbg]
        depth_no_contam = depth[is_lbg]
        ## store the contaminants for later
        tids_contam = tids[~is_lbg]
        X_contam = X[~is_lbg]
        z_contam = z[~is_lbg]
        Y_contam = Y[~is_lbg]
        depth_contam = depth[~is_lbg]

        # in order to compute average noise and amplitude in the window where we must prolongate the spectrum
        # we split up the wavelength range in n_windows windows
        wavelength_window = (self.l_max - self.l_min) / n_windows

        # create a new empty training set. we will add the lbg from the original training set in later.
        X_lbg_aug = np.zeros((len(tids_no_contam) * n_augment, X.shape[1]))
        z_lbg_aug = np.zeros(len(tids_no_contam) * n_augment, dtype=float)

        z_draw = self.rng.uniform(
            redshift_range[0], redshift_range[1], size=len(tids_no_contam) * (n_augment)
        )

        # tags and ids are kept on augmented spectra
        Y_lbg_aug = np.repeat(Y_no_contam, n_augment, axis=0)
        tids_lbg_aug = np.repeat(tids_no_contam, n_augment, axis=0)
        depth_lbg_aug = np.repeat(depth_no_contam, n_augment, axis=0)
        is_augmented = np.zeros(len(tids_no_contam) * n_augment, dtype=bool)

        for i in range(len(tids_no_contam)):
            for n in range(n_augment):
                spec_index = i * n_augment + n

                if n == 0:
                    is_augmented[spec_index] = False
                    X_lbg_aug[spec_index, :] = X_no_contam[i, :]
                    z_lbg_aug[spec_index] = z_no_contam[i]

                    if do_zscore:
                        X_lbg_aug[spec_index, :] = self.zscore_spectra(
                            X_lbg_aug[spec_index, :],
                            sigma_clip_level=sigma_clip_level,
                        )
                else:
                    is_augmented[spec_index] = True
                    spec_type = self.spectra_types[np.argmax(Y_no_contam[i])]
                    assert spec_type in [
                        "LBG",
                        "LAE",
                        "LBGEA",
                    ], "spec_type must be LBG, LAE, or LBGEA"
                    z_old = z_no_contam[i]
                    z_new = z_draw[spec_index]
                    z_lbg_aug[spec_index] = z_new

                    spec_template = templates[
                        # when we have multiple templates for a given type, we randomly choose one
                        self.rng.choice(self.template_id_to_index[spec_type])
                    ]

                    new_flux = self._augment_redshift(
                        flux_orig=X_no_contam[i, :],
                        wave_orig=self.wave,
                        spec_template=spec_template,
                        z_old=z_old,
                        z_new=z_new,
                        wavelength_window=wavelength_window,
                        lamb_rf=wl_template,
                        do_zscore=do_zscore,
                        sigma_clip_level=sigma_clip_level,
                        blend_window=blend_window,
                    )

                    if do_zscore:
                        new_flux = self.zscore_spectra(
                            new_flux, sigma_clip_level=sigma_clip_level
                        )

                    X_lbg_aug[spec_index, :] = new_flux

        ### now formulate the datasets back to include the contaminants as well
        X_final = np.vstack((X_lbg_aug, X_contam))
        z_final = np.concatenate((z_lbg_aug, z_contam))
        Y_final = np.vstack((Y_lbg_aug, Y_contam))
        tids_final = np.concatenate((tids_lbg_aug, tids_contam))
        depths_final = np.concatenate((depth_lbg_aug, depth_contam))

        ## recreate is_augmented to include the contaminants (non-augmented)
        is_augmented_final = np.concatenate(
            (is_augmented, np.zeros(len(tids_contam), dtype=bool))
        )

        # shuffle data if requested
        if shuffle:
            shuffler = self.rng.permutation(len(tids_final))

            is_augmented_final = is_augmented_final[shuffler]
            X_final = X_final[shuffler, :]
            z_final = z_final[shuffler]
            Y_final = Y_final[shuffler, :]
            tids_final = tids_final[shuffler]
            depths_final = depths_final[shuffler]

        return X_final, Y_final, z_final, tids_final, is_augmented_final, depths_final

    def _resample_flux(self, all_wave, all_flux, target_wave):
        """
        Resample the combined flux onto the target wavelength grid using linear interpolation.
        """
        sort_idx = np.argsort(all_wave)
        interp_func = interp1d(
            all_wave[sort_idx],
            all_flux[sort_idx],
            kind="linear",
            bounds_error=False,
            fill_value=0.0,
        )
        return interp_func(target_wave)

    def _augment_redshift(
        self,
        flux_orig,
        wave_orig,
        spec_template,
        z_old,
        z_new,
        wavelength_window,
        lamb_rf,
        dl=0.1,
        do_zscore=False,
        sigma_clip_level=None,
        blend_window=50.0,
    ):
        """
        Augment the spectrum by shifting it to a new redshift and completing it with a template.
        Optionally blend linearly between the observed and template regions to avoid seams.
        """
        redshift_factor = (1 + z_new) / (1 + z_old)
        new_wave = wave_orig * redshift_factor

        if redshift_factor <= 1:
            wave_edge = np.max(new_wave)
            edge_window_start = wave_edge - wavelength_window
            edge_window_end = wave_edge
            wave_to_add = np.arange(wave_edge, self.l_max + dl, dl)
        else:
            wave_edge = np.min(new_wave)
            edge_window_start = wave_edge
            edge_window_end = wave_edge + wavelength_window
            wave_to_add = np.arange(self.l_min, wave_edge + dl, dl)

        indexes = np.where(
            (wave_orig >= edge_window_start) & (wave_orig < edge_window_end)
        )[0]
        if len(indexes) == 0:
            raise ValueError("No data in the edge window to compute mean flux")

        template_wave = lamb_rf * (1 + z_new)
        template_interp = interp1d(
            template_wave,
            spec_template,
            kind="linear",
            bounds_error=False,
            fill_value=0.0,
        )

        template_edge = template_interp(wave_orig[indexes])

        edge_flux = flux_orig[indexes]
        edge_flux_pos = edge_flux[edge_flux > 0]
        if len(edge_flux_pos) == 0 and not do_zscore:
            raise ValueError("No positive flux in edge window")

        edge_median = np.median(edge_flux_pos)
        flux_std = np.std(edge_flux)

        template_edge_pos = template_edge[template_edge > 0]
        if len(template_edge_pos) == 0 and not do_zscore:
            raise ValueError("No positive template flux in edge window")

        template_median = np.median(template_edge_pos)
        rescale_flux = edge_median / template_median if not do_zscore else 1.0
        assert rescale_flux > 0, "Rescale factor must be positive"

        flux_to_add = rescale_flux * template_interp(wave_to_add)
        noise = self.rng.normal(
            0.0, flux_std if not do_zscore else 1, size=len(wave_to_add)
        )
        flux_to_add += noise

        # --- z-score
        if do_zscore:
            flux_to_add = self.zscore_spectra(
                flux_to_add, sigma_clip_level=sigma_clip_level
            )
            flux_orig = self.zscore_spectra(
                flux_orig, sigma_clip_level=sigma_clip_level
            )

        if blend_window > 0:
            if redshift_factor <= 1:
                blend_start = wave_edge - blend_window
                blend_end = wave_edge
            else:
                blend_start = wave_edge
                blend_end = wave_edge + blend_window

            obs_mask = (new_wave >= blend_start) & (new_wave <= blend_end)
            tpl_mask = (wave_to_add >= blend_start) & (wave_to_add <= blend_end)

            if np.any(obs_mask) and np.any(tpl_mask):
                obs_w = new_wave[obs_mask]
                tpl_w = wave_to_add[tpl_mask]

                w_obs = 0.5 * (
                    1
                    + np.cos(np.pi * (obs_w - blend_start) / (blend_end - blend_start))
                )
                w_tpl = 1 - w_obs

                blended_flux_obs = w_obs * flux_orig[obs_mask] + w_tpl * np.interp(
                    obs_w, tpl_w, flux_to_add[tpl_mask]
                )
                flux_orig[obs_mask] = blended_flux_obs

                blended_flux_tpl = np.interp(tpl_w, obs_w, blended_flux_obs)
                flux_to_add[tpl_mask] = blended_flux_tpl

        if redshift_factor <= 1:
            combined_wave = np.concatenate((new_wave, wave_to_add))
            combined_flux = np.concatenate((flux_orig, flux_to_add))
        else:
            combined_wave = np.concatenate((wave_to_add, new_wave))
            combined_flux = np.concatenate((flux_to_add, flux_orig))

        return self._resample_flux(combined_wave, combined_flux, wave_orig)

    def box_offset(self, z, line="LYA", nboxes=13):
        """ "
        Compute box and offset for a given absorption line at redshift z.
        """
        wave_to_i = interp1d(
            self.wave, np.arange(len(self.wave)), bounds_error=False, fill_value=-1
        )
        wave_line = (1 + z) * self.absorber_IGM[line]
        pos = wave_to_i(wave_line) / len(self.wave) * nboxes
        ipos = np.floor(pos).astype(int)

        box = np.zeros((len(z), nboxes))
        offset = np.zeros((len(z), nboxes))

        w = ipos >= 0
        box[w, ipos[w]] = 1
        offset[w, ipos[w]] = (pos - ipos)[w]
        weights = np.ones(len(z))
        weights[~w] = 0

        return box, offset, weights

    def objective(self, z, Y, lines=["LYA"], nboxes=13):
        """
        Compute the objective function for IGM absorption lines.
        """
        box = []
        sample_weight = []
        for l in lines:
            box_line, offset_line, _ = self.box_offset(z, line=l, nboxes=nboxes)

            # first method with features only for LBGs
            w = Y.argmax(axis=1) == 3
            ## set to zero where object is not a LBG
            ## (the line confidence should be zero)
            box_line[~w] = 0

            box.append(np.concatenate([box_line, offset_line], axis=-1))
            sample_weight.append(np.ones(Y.shape[0]))

        return box, sample_weight

    @staticmethod
    def export_data(fout, tids, data):
        """
        Export data and TARGETID to a FITS file.
        """
        h = fitsio.FITS(fout, "rw", clobber=True)
        h.write(data, extname="DATA")
        tids = np.array(tids)
        h.write([tids], names=["TARGETID"], extname="METADATA")
        h.close()
