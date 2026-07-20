"""
Stores the LBG ingestor class.
"""

import logging
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import fitsio
import astropy.io.fits as fits
import tensorflow as tf
import yaml
from astropy.table import Table
from scipy.interpolate import interp1d
from astropy.stats import sigma_clip

from zlbg.files import get_datasets_dir
from zlbg.constants import (
    LBG_LIKE_TYPES,
    CONTRACTED_SPECTRA_TYPES,
    VI_SPECTYPE_TYPES,
    VI_SPECTYPE_MAP,
    VI_SPECTYPE_WITH_Z,
    VI_CLASS_MAP,
    VI_CLASS_WITH_Z,
    LBG_LINES,
    ABSORBER_IGM,
    TEMPLATE_ID_TO_INDEX,
)

logger = logging.getLogger(__name__)


def create_ingestor_from_config(config: dict[str, Any]) -> "LBGIngestor":
    """Construct an :class:`LBGIngestor` from an ingestor config dict.

    Parameters
    ----------
    config : dict
        Must contain ``l_min``, ``l_max``, ``dl``, and ``classification``.
    """
    return LBGIngestor(
        l_min=config["l_min"],
        l_max=config["l_max"],
        dl=config["dl"],
        classification=config["classification"],
        random_state=config.get("random_state", 1),
    )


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

        self.data_root = get_datasets_dir()
        self.classification = classification

        if self.classification == "VI_spectype":
            self.spectra_types = VI_SPECTYPE_TYPES.copy()
            self.map_to_spectra_class = VI_SPECTYPE_MAP.copy()
            self.with_z_crit = VI_SPECTYPE_WITH_Z.copy()
        elif self.classification == "VI_CLASS":
            self.spectra_types = CONTRACTED_SPECTRA_TYPES.copy()
            self.map_to_spectra_class = VI_CLASS_MAP.copy()
            self.with_z_crit = VI_CLASS_WITH_Z.copy()
        elif self.classification is None:
            self.spectra_types = None
            self.map_to_spectra_class = {}
            self.with_z_crit = None

        if self.spectra_types is not None:
            self.original_spectra_types = self.spectra_types.copy()
        else:
            self.original_spectra_types = None

        self.lbg_lines = LBG_LINES.copy()

        self.absorber_IGM = ABSORBER_IGM.copy()

        # from the templates reading, see diagnostics.py
        self.template_id_to_index = {k: list(v) for k, v in TEMPLATE_ID_TO_INDEX.items()}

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
        """Rebin flux and inverse variance to the wavelength grid.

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
        rms : numpy.ndarray
            Per-spectrum rms used for normalization, shape ``(nspec, 1)``.
            To keep ivar consistent with ``flux_out`` units, multiply the
            input ivar by ``rms ** 2``.
        """

        # axis=1 corresponds to the rebinned spectral axis
        # Finding the weighted mean both for normalization and for the rms
        mean = np.average(flux, axis=1, weights=ivar)[:, None]
        rms = np.sqrt(np.average((flux - mean) ** 2, axis=1, weights=ivar))[:, None]

        # Normalize by subtracting the weighted mean and dividing by the rms
        # as prescribed in the original QuasarNet paper.
        return (flux - mean) / rms, rms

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

        X_out, rms = self.renormalize(X_out, ivar_out)
        # Scale ivar so its units match the renormalized flux:
        # X_renorm = (X - mean) / rms  =>  Var(X_renorm) = 1 / (ivar * rms^2)
        ivar_out = ivar_out * (rms**2)
        return X_out, np.where(nonzero_weights)[0], ivar_out

    def read_data_desi(self, filename, truth=None, verbose=False):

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
            tids_p, X_p, Y_p, z_p, ivar_p = self.read_data_desi(filename=filename_spectra, truth=truth)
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
                continue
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
            idx = [self.spectra_types.index(t) for t in types if t in self.spectra_types]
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
        assert np.all(Y_contracted.sum(axis=1) == 1), "Each sample must belong to exactly one contracted class"

        if update_ingestor:
            self.classification = "VI_CLASS"
            self.spectra_types = CONTRACTED_SPECTRA_TYPES.copy()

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
            raise ValueError("contract_labels only works for VI_spectype classification")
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
        mapped_classes = np.array([self.map_to_spectra_class.get(cls, "UNKNOWN").upper() for cls in objclass_upper])

        ## VI mask for z_conf >= 2.5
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

        assert np.all(Y.sum(axis=1) == 1), "Each sample must belong to exactly one class"
        return Y

    def train_test_split(self, no_train_tids_lbgs, tids, Y, test_size=0.25, val_size=0.15):
        """
        Split dataset into train/validation/test sets.

        Rules:
        - LBGs listed in `no_train_tids_lbgs` are held out for testing.
        - Bad/Unknown labeled objects always go to the test set.
        - Contaminants are split randomly with probability `test_size` on the unique TIDS.
        - If val_size > 0, validation set is taken from the training set (after test split).
        """
        label_names = self.spectra_types
        idx_lbgs = [label_names.index(n) for n in ["LBG", "LAE", "LBGEA"] if n in label_names]
        idx_bad_unknown = [label_names.index(n) for n in ["BAD", "UNKNOWN"] if n in label_names]
        idx_contaminants = [label_names.index(n) for n in ["ELG", "QSO", "STAR"] if n in label_names]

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

        is_test = is_bad_or_unknown | is_contaminant_test | np.isin(tids, no_train_tids_lbgs)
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
            assert np.all(~(is_train & is_validate)), "Training and validation sets overlap!"
            assert np.all(~(is_test & is_validate)), "Test and validation sets overlap!"
            assert np.all(is_train | is_test | is_validate), "Some objects are in none of the sets!"
            assert np.intersect1d(tids[is_train], tids[is_validate]).size == 0, "Train and validation share TIDs!"
            assert np.intersect1d(tids[is_train], tids[is_test]).size == 0, "Train and test share TIDs!"
            assert np.intersect1d(tids[is_validate], tids[is_test]).size == 0, "Validation and test share TIDs!"
        else:
            assert np.all(is_train | is_test), "Some objects are neither in training nor test sets!"

        assert np.intersect1d(tids[is_train], no_train_tids_lbgs).size == 0, "Some train IDs are in the no-train list."
        assert np.all(is_bad_or_unknown <= is_test), "Some bad/unknown objects are in the training set!"
        assert (
            np.intersect1d(np.unique(tids[is_contaminant_train]), contam_test_tids).size == 0
        ), "Some contaminant TIDs are in both training and test sets!"

        ## also check that each dataset has at least one of each class
        for split_name, split_mask in zip(["train", "test", "val"], [train_mask, test_mask, val_mask]):
            split_Y = Y[split_mask]
            for i in range(Y.shape[1]):
                if i not in idx_bad_unknown or i not in [label_names.index("STAR")]:
                    n_class = np.sum(split_Y[:, i] == 1)
                    if n_class == 0:
                        print(f"Warning: no objects of class {label_names[i]} in {split_name} set.")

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

    def request_sample(self, sample="VI", depths=None, subsets=None, return_paths: bool = False):
        """
        Request a specific sample from the datasets.
        Available samples are:
        - "VI": Visual Inspection sample of LBGs from tile 80871.
        - "ELG": ELG sample from deep-fuji.
        - "QSO": QSO sample from deep-fuji.
        - "Sim LBG": Simulated LBG sample (all, odd or even)
        - "t26_SUPRIME": Independent sample of LBGs from Tertiary 26 SUPRIME selection.
        - "XMM": Independent sample of LBGs from XMM field tertiary 15
        (NOTE: redshift defintion is different for XMM).

        Parameters
        ----------
        sample : str
            The sample to request. Must be one of "VI", "ELG", "QSO", "Sim LBG",
            "t26_SUPRIME", or "XMM".
        depths : str | list[str], optional
            Optionally, one or more observation depths (depends on the chosen sample).
        subsets : int | list[int], optional
            Optional deep-fuji subset selection for ``sample="VI"``. Supported only
            for single-depth ``120min`` or ``60min`` requests. If omitted, all
            available subsets for the requested VI depth are used.
        return_paths : bool, optional
            If True, return the list of coadd FITS file paths that would be read
            for this sample instead of loading spectra.  Useful for building
            TID→(RA, DEC) maps via ``zfile.collect_tid_radec``.
            Not supported for ``sample="Sim LBG"``.  Default: False.

        Returns
        -------
        list[str]
            (only when ``return_paths=True``) Coadd FITS paths for this sample.
        tids : numpy.ndarray
            Array of target IDs for the requested sample.
        X : numpy.ndarray
            Array of rebinned and renormalized spectra for the requested sample.
        Y : numpy.ndarray
            One-hot encoded label matrix for the requested sample.
        z : numpy.ndarray
            Array of redshifts for the requested sample.
        ivar : numpy.ndarray
            Array of inverse variances for the requested sample.
        """
        avb_samples = ["VI", "ELG", "QSO", "t26_SUPRIME", "XMM"]
        if sample not in avb_samples and "Sim LBG" not in sample:
            raise ValueError(f"sample must be one of {avb_samples} or include 'Sim LBG'")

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

        def format_subsets(subsets, accepted_subsets):
            if subsets is None:
                return accepted_subsets
            if isinstance(subsets, (int, np.integer)):
                subsets = [int(subsets)]

            normalized_subsets = []
            for subset in subsets:
                subset_int = int(subset)
                if subset_int not in accepted_subsets:
                    raise ValueError(f"subset must be one of {accepted_subsets}")
                if subset_int not in normalized_subsets:
                    normalized_subsets.append(subset_int)

            assert len(normalized_subsets) > 0, "No subsets specified"
            return normalized_subsets

        if subsets is not None and sample != "VI":
            raise ValueError("subsets is only supported for sample='VI'")

        vi_dir = get_datasets_dir()

        prefix_list = []
        suffix_list = []
        truth_list = []

        if sample == "VI":
            depths = format_depth(depths, accepted_depths=["max", "120min", "60min"])
            if subsets is not None and len(depths) != 1:
                raise ValueError("subsets can only be specified when requesting a single VI depth")
            if subsets is not None and "max" in depths:
                raise ValueError("subsets is not supported for VI depth='max'")

            if "max" in depths:
                #### tile 80871 with VI (deep-fuji)
                prefix_list.append(
                    "/global/cfs/cdirs/desi/spectro/redux/deep-fuji/tiles/cumulative/80871/20210430/coadd-"
                )
                suffix_list.append("-80871-thru20210430.fits")
                truth_list.append(self.data_root / "80871_VI.fits")  # TMG and BXU

                #### tile 80871 with VI (loa)
                prefix_list.append("/global/cfs/cdirs/desi/spectro/redux/loa/tiles/cumulative/80871/20210430/coadd-")
                suffix_list.append("-80871-thru20210430.fits")
                truth_list.append(self.data_root / "80871_VI.fits")  # TMG and BXU

            if "120min" in depths:
                #### tile 80871 with VI (deep-fuji) - 120 minutes
                vi_120min_subsets = format_subsets(subsets, accepted_subsets=[1, 2])
                for subset in vi_120min_subsets:
                    prefix_list.append(
                        "/global/cfs/cdirs/desi/users/raichoor/laelbg/deep-fuji/tiles/120min/80871/"
                        + str(subset)
                        + "/coadd-"
                    )
                    suffix_list.append("-80871-120min" + str(subset) + ".fits")
                    truth_list.append(self.data_root / "80871_VI.fits")  # TMG and BXU

            if "60min" in depths:
                #### tile 80871 with VI (deep-fuji) - 60 minutes
                vi_60min_subsets = format_subsets(subsets, accepted_subsets=[1, 2, 3, 4])
                for subset in vi_60min_subsets:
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
            truth = self.data_root / "t26_lbg_suprime_VI_v2.fits"

            pixel_list = [27245, 27247, 27256, 27257, 27258, 27259, 27344]

            if return_paths:
                return [prefix + str(px) + suffix for px in pixel_list]
            return self.read_pixels_desi(prefix, suffix, pixel_list, truth)

        elif sample == "XMM":
            # Independent sample of LBGs
            # XMM 300 objects VIed by Vanina
            # Coadd helpix XMM field  tertiary 15
            prefix = "/global/cfs/cdirs/desi/users/raichoor/laelbg/loa/healpix/tertiary15-thru20221216-loa/coadd-"
            suffix = ".fits"
            truth = self.data_root / "xmm_tertiary15_VI.fits"

            pixel_list = [17677, 17679, 17682, 17686, 17688, 17689, 17690, 17691]

            if return_paths:
                return [prefix + str(px) + suffix for px in pixel_list]
            return self.read_pixels_desi(prefix, suffix, pixel_list, truth)

        elif sample == "ELG":
            depths = format_depth(depths, accepted_depths=["4x", "1x"])
            # ELG sample

            if "4x" in depths:
                ### fuji 4x depth
                prefix_list.append("/global/cfs/cdirs/desi/spectro/redux/fuji/tiles/4x_depth/80606/1/coadd-")
                suffix_list.append("-80606-4xsubset1.fits")
                truth_list.append(self.data_root / "VI_ELG_for_CNN_LBG.fits")

                prefix_list.append("/global/cfs/cdirs/desi/spectro/redux/fuji/tiles/4x_depth/80608/1/coadd-")
                suffix_list.append("-80608-4xsubset1.fits")
                truth_list.append(self.data_root / "VI_ELG_for_CNN_LBG.fits")

                prefix_list.append("/global/cfs/cdirs/desi/spectro/redux/fuji/tiles/4x_depth/80608/2/coadd-")
                suffix_list.append("-80608-4xsubset2.fits")
                truth_list.append(self.data_root / "VI_ELG_for_CNN_LBG.fits")

                prefix_list.append("/global/cfs/cdirs/desi/spectro/redux/fuji/tiles/4x_depth/80608/3/coadd-")
                suffix_list.append("-80608-4xsubset3.fits")
                truth_list.append(self.data_root / "VI_ELG_for_CNN_LBG.fits")

            if "1x" in depths:
                #### tile 80606 loa 1x depth
                for subset in range(1, 3):
                    prefix_list.append(
                        "/global/cfs/cdirs/desi/spectro/redux/loa/tiles/1x_depth/80606/" + str(subset) + "/coadd-"
                    )
                    suffix_list.append("-80606-1x_depth-" + str(subset) + ".fits")
                    truth_list.append(self.data_root / "VI_ELG_for_CNN_LBG.fits")

                #### tile 80608 loa 1x depth
                for subset in range(1, 6):
                    prefix_list.append(
                        "/global/cfs/cdirs/desi/spectro/redux/loa/tiles/1x_depth/80608/" + str(subset) + "/coadd-"
                    )
                    suffix_list.append("-80608-1x_depth-" + str(subset) + ".fits")
                    truth_list.append(self.data_root / "VI_ELG_for_CNN_LBG.fits")

        elif sample == "QSO":
            depths = format_depth(depths, accepted_depths=["4x", "1x"])

            if "4x" in depths:
                # QSO sample
                prefix_list.append("/global/cfs/cdirs/desi/spectro/redux/fuji/tiles/4x_depth/80605/1/coadd-")
                suffix_list.append("-80605-4xsubset1.fits")
                truth_list.append(self.data_root / "VI_QSO_for_CNN_LBG.fits")

                prefix_list.append("/global/cfs/cdirs/desi/spectro/redux/fuji/tiles/4x_depth/80607/1/coadd-")
                suffix_list.append("-80607-4xsubset1.fits")
                truth_list.append(self.data_root / "VI_QSO_for_CNN_LBG.fits")

                prefix_list.append("/global/cfs/cdirs/desi/spectro/redux/fuji/tiles/4x_depth/80607/2/coadd-")
                suffix_list.append("-80607-4xsubset2.fits")
                truth_list.append(self.data_root / "VI_QSO_for_CNN_LBG.fits")

            if "1x" in depths:
                #### tile 80605 loa 1x depth
                for subset in range(1, 5):
                    prefix_list.append(
                        "/global/cfs/cdirs/desi/spectro/redux/loa/tiles/1x_depth/80605/" + str(subset) + "/coadd-"
                    )
                    suffix_list.append("-80605-1x_depth-" + str(subset) + ".fits")
                    truth_list.append(self.data_root / "VI_QSO_for_CNN_LBG.fits")

                #### tile 80607 loa 1x depth
                for subset in range(1, 5):
                    prefix_list.append(
                        "/global/cfs/cdirs/desi/spectro/redux/loa/tiles/1x_depth/80607/" + str(subset) + "/coadd-"
                    )
                    suffix_list.append("-80607-1x_depth-" + str(subset) + ".fits")
                    truth_list.append(self.data_root / "VI_QSO_for_CNN_LBG.fits")

        elif "Sim LBG" in sample:
            if return_paths:
                raise NotImplementedError("return_paths is not supported for sample='Sim LBG'")
            if "all" in sample:
                sample = "even odd"
            pixel_list = [0, 1, 2, 3]
            prefix_list.append("/global/cfs/cdirs/desi/users/raichoor/laelbg/simulated_LBGs/coadd-")
            prefix = str(vi_dir / "simu_coadd_new/coadd-lbg-")
            suffix = "-120min-22.5mag24.5-dmag0.5-2.0z4.5.fits"
            tids_even, tids_odd = None, None
            if "even" in sample:
                truth = str(vi_dir / "simu_coadd_new/lbg_0_even_100_300.fits")
                tids_even, X_even, Y_even, z_even = self.read_pixels_desi(prefix, suffix, pixel_list, truth)
            if "odd" in sample:
                pixel_list = [0, 1, 2, 3]
                truth = str(vi_dir / "simu_coadd_new/lbg_0_odd_100_300.fits")
                tids_odd, X_odd, Y_odd, z_odd = self.read_pixels_desi(prefix, suffix, pixel_list, truth)
            if tids_even is not None and tids_odd is not None:
                tids = np.concatenate((tids_even, tids_odd), axis=0)
                X = np.concatenate((X_even, X_odd), axis=0)
                Y = np.concatenate((Y_even, Y_odd), axis=0)
                z = np.concatenate((z_even, z_odd), axis=0)
            elif tids_even is not None:
                tids, X, Y, z = tids_even, X_even, Y_even, z_even
            elif tids_odd is not None:
                tids, X, Y, z = tids_odd, X_odd, Y_odd, z_odd
            return (
                tids,
                X,
                Y,
                z,
                np.ones_like(z),
            )  # dummy ivar since we dont have it for the simulated LBGs

        if return_paths:
            return [pfx + str(p) + sfx for pfx, sfx in zip(prefix_list, suffix_list) for p in range(10)]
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

            assert np.all(std > 0), "Standard deviation is zero for at least one spectrum."
            normalized = (flux - mean) / std

        if is_1d:
            return normalized.squeeze()

        return normalized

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
        blend_window=300,
        method: str = "legacy",
        blue_cut_aug: float | None = None,
        ivar_spike_clip: float | None = None,
        ivar_spike_smooth_window: float = 200.0,
        ivar_spike_replacement_half_width: float = 5.0,
        ivar_spike_max_width: float | None = None,
        camera_overlap_windows: list[tuple[float, float]] | None = None,
        redshift_delta_augmentation: float | None = None,
    ):
        """
        Augment the dataset by shifting the redshift of LBG spectra and completing
        missing wavelength coverage using templates.

        The ``method`` argument selects between augmentation backends:

        - ``"legacy"`` (default): the original window-based augmentation kept for
          backward compatibility. ``ivar`` and ``blue_cut_aug`` are ignored.
        - ``"ivar"``: ivar-aware augmentation. The shifted observed flux is
          kept untouched (it already carries the right detector noise); the
          template-fill region receives Gaussian noise with std
          ``1 / sqrt(ivar)`` drawn directly from the source's observed-frame
          ivar. Masked pixels (``ivar == 0``) stay at zero flux and zero ivar,
          so the augmented spectrum reproduces the source's observed-frame
          mask. Template amplitude is fit by ivar-weighted least squares on
          the seam edge window. An optional sharp blue-edge cutoff
          (``blue_cut_aug``, in Angstroms) zeros source flux+ivar below that
          wavelength before shifting.

        Both methods return an 8-tuple
        ``(X, Y, z, tids, is_aug, depth, ivar, X_orig)``.
        For the legacy method ``ivar`` and ``X_orig`` are filled with NaN.

        ``ivar_spike_clip``, if set, enables per-spectrum spike suppression
        before augmentation (ivar method only): narrow local minima in the ivar
        curve (pixels that are anomalously noisy relative to their neighbours)
        are detected and their flux is replaced with Gaussian noise drawn from
        the local background ivar level. ``ivar_spike_smooth_window`` controls
        the median-filter width (Angstroms) used to estimate that background.

        ``camera_overlap_windows``, if set, unconditionally masks the supplied
        wavelength windows (list of (lo_Å, hi_Å) tuples) with continuum-
        connected Gaussian noise using the same fill procedure as spike
        suppression.  Intended for DESI camera-overlap bands where the ivar is
        unreliable regardless of per-pixel ratio.  Applied after spike clipping
        (ivar method only).

        ``redshift_delta_augmentation``, if set, constrains each augmented spectrum to a
        redshift drawn from a local window [z_orig − delta, z_orig + delta]
        clamped to ``redshift_range``.  When ``None`` (default) the target
        redshift is drawn uniformly from the full ``redshift_range``.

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
            Total number of LBG-like output samples to keep per original
            spectrum, including the unchanged original copy. This therefore
            adds ``n_augment - 1`` new augmented spectra per original
            LBG/LAE/LBGEA source.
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

        if method == "ivar":
            return self._augment_dataset_ivar(
                X=X,
                Y=Y,
                z=z,
                depth=depth,
                ivar=ivar,
                tids=tids,
                templates=templates,
                wl_template=wl_template,
                redshift_range=redshift_range,
                n_augment=n_augment,
                shuffle=shuffle,
                do_zscore=do_zscore,
                sigma_clip_level=sigma_clip_level,
                blend_window=blend_window,
                blue_cut_aug=blue_cut_aug,
                ivar_spike_clip=ivar_spike_clip,
                ivar_spike_smooth_window=ivar_spike_smooth_window,
                ivar_spike_replacement_half_width=ivar_spike_replacement_half_width,
                ivar_spike_max_width=ivar_spike_max_width,
                camera_overlap_windows=camera_overlap_windows,
                redshift_delta_augmentation=redshift_delta_augmentation,
            )
        elif method == "legacy":
            return self._augment_dataset_legacy(
                X=X,
                Y=Y,
                z=z,
                depth=depth,
                ivar=ivar,
                tids=tids,
                templates=templates,
                wl_template=wl_template,
                redshift_range=redshift_range,
                n_windows=n_windows,
                n_augment=n_augment,
                shuffle=shuffle,
                do_zscore=do_zscore,
                sigma_clip_level=sigma_clip_level,
                blend_window=blend_window,
                redshift_delta_augmentation=redshift_delta_augmentation,
            )

    def _augment_dataset_legacy(
        self,
        X,
        Y,
        z,
        depth,
        ivar,
        tids,
        templates,
        wl_template,
        redshift_range,
        n_windows,
        n_augment,
        shuffle,
        do_zscore,
        sigma_clip_level,
        blend_window,
        redshift_delta_augmentation=None,
    ):
        if n_augment == 1:
            X_zs = self.zscore_spectra(X, sigma_clip_level=sigma_clip_level) if do_zscore else X
            ivar_nan = np.full_like(X_zs, np.nan)
            return X_zs, Y, z, tids, np.zeros(len(tids), dtype=bool), depth, ivar_nan, X_zs.copy()

        #### here we do the data augmentation in redshift. The data augmentation is already done in noise / photometry by subsampling
        # exposures. Our goal here is to shift the local redshift of sources and complete the spectrum to match the wavelength coverage
        # of DESI. This augmentation is only done on the LBGs, LAEs, and LBGEAs. We complete the spectrum with templates on the wavelengths
        # we do not have data for, since they shift out of frame.

        # simple argument checks
        assert len(redshift_range) == 2, "redshift_range must be a tuple of length 2"
        assert redshift_range[0] < redshift_range[1], "redshift_range[0] must be less than redshift_range[1]"
        assert n_windows > 0, "n_windows must be greater than 0"
        assert n_augment >= 1, "n_augment must be at least 1"

        assert len(wl_template) == templates.shape[1], "wl_template must match templates data shape"

        # split the dataset into contaminants and non-contaminants as only the LBG spectra will be augmented
        is_lbg = self.which_type(Y, types=["LBG", "LAE", "LBGEA"])
        tids_no_contam = tids[is_lbg]
        X_no_contam = X[is_lbg]
        z_no_contam = z[is_lbg]
        Y_no_contam = Y[is_lbg]
        depth_no_contam = depth[is_lbg]
        # store the contaminants for later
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

        if redshift_delta_augmentation is not None:
            z_lo = np.clip(z_no_contam - redshift_delta_augmentation, redshift_range[0], redshift_range[1])
            z_hi = np.clip(z_no_contam + redshift_delta_augmentation, redshift_range[0], redshift_range[1])
            z_draw = np.concatenate(
                [self.rng.uniform(z_lo[i], z_hi[i], size=n_augment) for i in range(len(tids_no_contam))]
            )
        else:
            z_draw = self.rng.uniform(redshift_range[0], redshift_range[1], size=len(tids_no_contam) * n_augment)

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

                    new_flux = self._augment_redshift_legacy(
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
                        new_flux = self.zscore_spectra(new_flux, sigma_clip_level=sigma_clip_level)

                    X_lbg_aug[spec_index, :] = new_flux

        # now formulate the datasets back to include the contaminants as well
        X_final = np.vstack((X_lbg_aug, X_contam))
        z_final = np.concatenate((z_lbg_aug, z_contam))
        Y_final = np.vstack((Y_lbg_aug, Y_contam))
        tids_final = np.concatenate((tids_lbg_aug, tids_contam))
        depths_final = np.concatenate((depth_lbg_aug, depth_contam))

        # recreate is_augmented to include the contaminants (non-augmented)
        is_augmented_final = np.concatenate((is_augmented, np.zeros(len(tids_contam), dtype=bool)))

        if shuffle:
            shuffler = self.rng.permutation(len(tids_final))

            is_augmented_final = is_augmented_final[shuffler]
            X_final = X_final[shuffler, :]
            z_final = z_final[shuffler]
            Y_final = Y_final[shuffler, :]
            tids_final = tids_final[shuffler]
            depths_final = depths_final[shuffler]

        ivar_nan = np.full_like(X_final, np.nan)
        return X_final, Y_final, z_final, tids_final, is_augmented_final, depths_final, ivar_nan, X_final.copy()

    def _augment_redshift_legacy(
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

        indexes = np.where((wave_orig >= edge_window_start) & (wave_orig < edge_window_end))[0]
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
        noise = self.rng.normal(0.0, flux_std if not do_zscore else 1, size=len(wave_to_add))
        flux_to_add += noise

        if do_zscore:
            flux_to_add = self.zscore_spectra(flux_to_add, sigma_clip_level=sigma_clip_level)
            flux_orig = self.zscore_spectra(flux_orig, sigma_clip_level=sigma_clip_level)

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

                w_obs = 0.5 * (1 + np.cos(np.pi * (obs_w - blend_start) / (blend_end - blend_start)))
                w_tpl = 1 - w_obs

                blended_flux_obs = w_obs * flux_orig[obs_mask] + w_tpl * np.interp(obs_w, tpl_w, flux_to_add[tpl_mask])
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

    def _augment_redshift_ivar(
        self,
        flux_orig: np.ndarray,
        ivar_orig: np.ndarray,
        spec_template: np.ndarray,
        wl_template: np.ndarray,
        z_old: float,
        z_new: float,
        blend_window: float,
        blue_cut_aug: float | None = None,
        tid: int | None = None,
    ) -> tuple[np.ndarray, np.ndarray]:
        """Shift the flux in redshift and stitch a noiseless template at the seam.

        ``ivar_orig`` is treated as a detector property and is **not** shifted
        nor altered: it is returned as the output ivar. The shifted flux is
        stitched to the template (rescaled to match the seam-window median
        amplitude) via a cosine blend, and Gaussian noise drawn from
        ``1/sqrt(ivar_orig)`` is added on the template-only side so the
        synthetic region has the same per-pixel noise as the detector.

        Parameters
        ----------
        flux_orig, ivar_orig : np.ndarray
            Source flux and ivar on ``self.wave``.
        spec_template, wl_template : np.ndarray
            Noiseless rest-frame template and its wavelength grid.
        z_old, z_new : float
            Source redshift before / after the augmentation.
        blend_window : float
            Width (Angstroms) of the cosine seam blend (also used for the
            amplitude match).
        blue_cut_aug : float, optional
            If set, zero source flux+ivar below this wavelength before
            shifting; the cut region is filled by template+noise.
        """
        wave = self.wave
        factor = (1.0 + z_new) / (1.0 + z_old)
        new_wave = wave * factor

        if blue_cut_aug is not None:
            # Mask only the flux so the noisy bluest pixels don't pollute the
            # seam LS fit nor the shifted-flux interpolation. ivar is a
            # detector property and stays untouched.
            flux_orig = np.where(wave < blue_cut_aug, 0.0, flux_orig)

        # Shifted observed flux on the target grid; template on the same grid.
        shifted_flux = np.interp(wave, new_wave, flux_orig, left=0.0, right=0.0)

        # Effective observed-frame edges: the shifted blue cut becomes the
        # blue edge of the "valid" (observed) region, so the [wave[0],
        # blue_cut_aug*factor] range is filled with template instead of zero.
        blue_edge = float(new_wave[0])
        red_edge = float(new_wave[-1])
        if blue_cut_aug is not None:
            blue_edge = max(blue_edge, float(blue_cut_aug) * factor)
        valid = (wave >= blue_edge) & (wave <= red_edge)

        template = np.interp(wave, wl_template * (1.0 + z_new), spec_template, left=0.0, right=0.0)

        # Build seam masks: a blue seam exists if there is any template-only
        # below blue_edge; a red seam if there is any above red_edge.
        seams = []
        if blue_edge > wave[0]:
            lo, hi = blue_edge, blue_edge + blend_window
            seams.append(("blue", lo, hi, valid & (wave >= lo) & (wave <= hi)))
        if red_edge < wave[-1]:
            lo, hi = red_edge - blend_window, red_edge
            seams.append(("red", lo, hi, valid & (wave >= lo) & (wave <= hi)))

        # Amplitude match: single ivar-weighted LS fit of template to shifted
        # flux using all seam pixels combined.
        if seams:
            seam_union = np.zeros_like(valid)
            for _, _, _, m in seams:
                seam_union |= m
            w_seam = ivar_orig[seam_union]
            f_seam = shifted_flux[seam_union]
            t_seam = template[seam_union]
            denom = float(np.sum(w_seam * t_seam * t_seam))
            scale = float(np.sum(w_seam * f_seam * t_seam) / denom) if denom > 0.0 else 1.0
            template = template * scale

        sigma = np.zeros_like(wave)
        ok = ivar_orig > 0.0
        if not np.all(ok):
            print(
                f"[TARGETID={tid}] {np.sum(~ok)} pixels with zero ivar will be "
                "filled with zero flux and zero ivar in the augmented spectrum"
            )
        sigma[ok] = 1.0 / np.sqrt(ivar_orig[ok])
        fill = template + self.rng.normal(0.0, 1.0, size=wave.shape) * sigma
        fill[~ok] = 0.0

        new_flux = np.where(valid, shifted_flux, fill)
        if blend_window > 0.0:
            for side, lo, hi, m in seams:
                t = (wave[m] - lo) / blend_window
                # w_obs goes 0 (template side) -> 1 (observed side).
                if side == "red":
                    w_obs = 0.5 * (1.0 + np.cos(np.pi * t))
                else:  # blue seam: lo is the observed-side edge
                    w_obs = 0.5 * (1.0 - np.cos(np.pi * t))
                blended = w_obs * shifted_flux[m] + (1.0 - w_obs) * fill[m]
                # The cosine blend mixes two independent noise realizations
                # (source noise in shifted_flux, freshly drawn noise in fill),
                # giving a per-pixel variance of (w^2 + (1-w)^2) * sigma^2,
                # which is < sigma^2 inside the seam
                # (e.g for w=0.5 we have a variance of 0.5sigma^2 instead of sigma^2).
                # Add an independent compensating term so total variance matches
                # 1/ivar_orig and stays consistent with the (untouched) output ivar.
                comp_var = (2.0 * w_obs * (1.0 - w_obs)) * (sigma[m] ** 2)
                blended = blended + self.rng.normal(0.0, 1.0, size=blended.shape) * np.sqrt(comp_var)
                new_flux[m] = blended

        return new_flux, ivar_orig.copy()

    def _fill_pixel_mask(
        self,
        flux: np.ndarray,
        ivar: np.ndarray,
        ivar_smooth: np.ndarray,
        mask: np.ndarray,
        edge_px: int,
    ) -> None:
        """Fill contiguous masked runs with continuum-connected Gaussian noise.

        For each labeled run in *mask*:

        1. Estimate a linear flux baseline from ``edge_px``-wide bands just
           outside each run edge.
        2. Draw ``N(0, 1/sqrt(ivar_smooth))`` noise and add it to the baseline.
        3. Write the result into *flux* and set *ivar* to ``ivar_smooth`` within
           the run.

        Modifies *flux* and *ivar* in place.

        Parameters
        ----------
        flux, ivar : np.ndarray, shape (nwave,)
        ivar_smooth : np.ndarray, shape (nwave,)
            Background ivar used as the noise level and written to *ivar* inside
            each run.
        mask : np.ndarray of bool, shape (nwave,)
        edge_px : int
            Width of the averaging band used to estimate the continuum at each
            run edge.
        """
        from scipy.ndimage import label

        if not mask.any():
            return

        n = len(flux)
        labeled, n_runs = label(mask)
        for rid in range(1, n_runs + 1):
            win = np.where(labeled == rid)[0]
            lo, hi = int(win[0]), int(win[-1])
            win_len = hi - lo + 1

            left_start = max(0, lo - edge_px)
            left_val = (
                float(np.mean(flux[left_start:lo])) if lo > 0 else float(np.mean(flux[hi + 1 : hi + 1 + edge_px]))
            )
            right_end = min(n, hi + 1 + edge_px)
            right_val = float(np.mean(flux[hi + 1 : right_end])) if hi < n - 1 else left_val

            baseline = np.linspace(left_val, right_val, win_len)
            _ivar_win = ivar_smooth[lo : hi + 1]
            sigma = np.where(
                _ivar_win > 0.0,
                1.0 / np.sqrt(np.where(_ivar_win > 0.0, _ivar_win, 1.0)),
                0.0,
            )
            flux[lo : hi + 1] = baseline + self.rng.normal(0.0, 1.0, size=win_len) * sigma
            ivar[lo : hi + 1] = _ivar_win

    def _mask_wavelength_windows(
        self,
        flux: np.ndarray,
        ivar: np.ndarray,
        ivar_smooth: np.ndarray,
        windows: list[tuple[float, float]],
        edge_px: int,
    ) -> None:
        """Replace fixed wavelength windows with continuum-connected Gaussian noise.

        Builds a pixel mask from *windows* then delegates to
        :meth:`_fill_pixel_mask`.  Modifies *flux* and *ivar* in place.

        Parameters
        ----------
        flux, ivar : np.ndarray, shape (nwave,)
        ivar_smooth : np.ndarray, shape (nwave,)
        windows : list of (lo_Å, hi_Å)
        edge_px : int
        """
        n = len(flux)
        mask = np.zeros(n, dtype=bool)
        for lo_ang, hi_ang in windows:
            lo_px = int(np.searchsorted(self.wave, lo_ang))
            hi_px = int(np.searchsorted(self.wave, hi_ang, side="right")) - 1
            hi_px = min(hi_px, n - 1)
            if lo_px <= hi_px:
                mask[lo_px : hi_px + 1] = True
        self._fill_pixel_mask(flux, ivar, ivar_smooth, mask, edge_px=edge_px)

    def _clip_ivar_spikes(
        self,
        flux: np.ndarray,
        ivar: np.ndarray,
        ivar_smooth: np.ndarray,
        spike_threshold: float,
        half_px: int,
        max_spike_px: int | None = None,
    ) -> None:
        """Detect ivar spikes, expand flagged runs, and fill with Gaussian noise.

        Flags pixels where ``ivar_smooth / ivar > spike_threshold``, expands
        each contiguous run by ``±half_px``, then delegates filling to
        :meth:`_fill_pixel_mask`.  Modifies *flux* and *ivar* in place.

        Parameters
        ----------
        flux, ivar : np.ndarray, shape (nwave,)
        ivar_smooth : np.ndarray, shape (nwave,)
            Pre-computed median-filtered ivar background.
        spike_threshold : float
            Ratio ``ivar_smooth / ivar`` above which a pixel is flagged.
        half_px : int
            Expansion half-width (pixels) around each flagged run; also used
            as the edge averaging band for baseline estimation.
        max_spike_px : int | None
            Optional width gate: discard flagged runs wider than this many
            pixels before expansion.  ``None`` disables the gate.
        """
        from scipy.ndimage import label

        ratio_flag = ivar_smooth > spike_threshold * ivar
        if not ratio_flag.any():
            return

        if max_spike_px is not None:
            labeled, n_feat = label(ratio_flag)
            spike = np.zeros(len(flux), dtype=bool)
            for rid in range(1, n_feat + 1):
                region = labeled == rid
                if int(region.sum()) <= max_spike_px:
                    spike |= region
        else:
            spike = ratio_flag

        if not spike.any():
            return

        n = len(flux)
        labeled_spike, n_runs = label(spike)
        replacement_mask = np.zeros(n, dtype=bool)
        for rid in range(1, n_runs + 1):
            idxs = np.where(labeled_spike == rid)[0]
            lo = max(0, int(idxs[0]) - half_px)
            hi = min(n - 1, int(idxs[-1]) + half_px)
            replacement_mask[lo : hi + 1] = True

        self._fill_pixel_mask(flux, ivar, ivar_smooth, replacement_mask, edge_px=half_px)

    def mask_spectra_areas(
        self,
        X: np.ndarray,
        ivar: np.ndarray,
        ivar_spike_clip: float | None = None,
        ivar_spike_smooth_window: float = 200.0,
        ivar_spike_replacement_half_width: float = 5.0,
        ivar_spike_max_width: float | None = None,
        camera_overlap_windows: list[tuple[float, float]] | None = None,
    ) -> tuple[np.ndarray, np.ndarray]:
        """Apply spectral masking steps to a batch of spectra.

        The smoothed ivar (median filter of width ``ivar_spike_smooth_window``)
        is computed once per spectrum and asserted to be strictly positive
        everywhere.  All three masking steps share this smooth curve as the
        noise model and as the replacement ivar value.

        Steps applied in order per spectrum:

        1. **Dead pixels** (``ivar == 0``): replaced with continuum-connected
           Gaussian noise drawn from the smoothed ivar.
        2. **ivar spike suppression** (if ``ivar_spike_clip`` is set): pixels
           where ``ivar_smooth / ivar > ivar_spike_clip`` are replaced.
        3. **Camera-overlap masking** (if ``camera_overlap_windows`` is set):
           fixed wavelength windows unconditionally replaced.

        Parameters
        ----------
        X : np.ndarray, shape (nspec, nwave)
        ivar : np.ndarray, shape (nspec, nwave)
        ivar_spike_clip : float | None
            Ratio threshold for spike detection; ``None`` disables.
        ivar_spike_smooth_window : float
            Median-filter width (Å) for the background ivar.
        ivar_spike_replacement_half_width : float
            Half-width (Å) of replacement windows around spike runs and the
            edge-averaging band used for all baseline estimates.
        ivar_spike_max_width : float | None
            Optional width gate for spike runs (Å); ``None`` disables.
        camera_overlap_windows : list of (lo_Å, hi_Å) | None
            Wavelength windows to unconditionally mask; ``None`` disables.

        Returns
        -------
        X_out, ivar_out : np.ndarray
            Masked copies of the inputs (inputs are never mutated).
        """
        from scipy.ndimage import median_filter

        X_out = X.copy()
        ivar_out = ivar.copy()
        smooth_px = max(1, round(ivar_spike_smooth_window / self.dl))
        half_px = max(1, round(ivar_spike_replacement_half_width / self.dl))
        max_spike_px = max(1, round(ivar_spike_max_width / self.dl)) if ivar_spike_max_width is not None else None

        for i in range(len(X_out)):
            ivar_sm = median_filter(ivar_out[i].astype(np.float64), size=smooth_px, mode="reflect")
            assert np.all(ivar_sm > 0.0), (
                f"Spectrum {i}: smoothed ivar has non-positive entries "
                f"({int((ivar_sm <= 0).sum())} pixels). "
                "Too many consecutive dead pixels for the median window to bridge."
            )

            # Step 1: dead pixels → Gaussian noise + baseline.
            self._fill_pixel_mask(X_out[i], ivar_out[i], ivar_sm, ivar_out[i] == 0.0, edge_px=half_px)

            # Step 2: ivar spike suppression.
            if ivar_spike_clip is not None:
                self._clip_ivar_spikes(
                    X_out[i],
                    ivar_out[i],
                    ivar_sm,
                    spike_threshold=ivar_spike_clip,
                    half_px=half_px,
                    max_spike_px=max_spike_px,
                )

            # Step 3: camera-overlap window masking.
            if camera_overlap_windows is not None:
                self._mask_wavelength_windows(
                    X_out[i],
                    ivar_out[i],
                    ivar_sm,
                    windows=camera_overlap_windows,
                    edge_px=half_px,
                )

        return X_out, ivar_out

    def _augment_dataset_ivar(
        self,
        X,
        Y,
        z,
        depth,
        ivar,
        tids,
        templates,
        wl_template,
        redshift_range=(2.0, 4.5),
        n_augment=2,
        shuffle=True,
        do_zscore=False,
        sigma_clip_level=None,
        blend_window=300.0,
        blue_cut_aug: float | None = None,
        ivar_spike_clip: float | None = None,
        ivar_spike_smooth_window: float = 200.0,
        ivar_spike_replacement_half_width: float = 5.0,
        ivar_spike_max_width: float | None = None,
        camera_overlap_windows: list[tuple[float, float]] | None = None,
        redshift_delta_augmentation: float | None = None,
    ):
        """ivar-aware augmentation backend. See :meth:`augment_dataset`."""
        assert (
            len(redshift_range) == 2 and redshift_range[0] < redshift_range[1]
        ), "redshift_range must be (z_min, z_max) with z_min < z_max"
        assert n_augment >= 1, "n_augment must be >= 1"
        assert len(wl_template) == templates.shape[1], "wl_template must match templates data shape"
        assert (
            ivar is not None and ivar.shape == X.shape
        ), "ivar must be supplied with the same shape as X for method='ivar'"

        # Apply all spectral masking (dead pixels, spike suppression, camera
        # overlap) before any augmentation so both the original (n=0) copies
        # and all augmented rows see the cleaned spectra.
        # X_unmasked keeps the pre-masking input for the spectra_orig column.
        X_unmasked = X
        X, ivar = self.mask_spectra_areas(
            X,
            ivar,
            ivar_spike_clip=ivar_spike_clip,
            ivar_spike_smooth_window=ivar_spike_smooth_window,
            ivar_spike_replacement_half_width=ivar_spike_replacement_half_width,
            ivar_spike_max_width=ivar_spike_max_width,
            camera_overlap_windows=camera_overlap_windows,
        )

        if n_augment == 1:
            X_out = self.zscore_spectra(X, sigma_clip_level=sigma_clip_level) if do_zscore else X
            return X_out, Y, z, tids, np.zeros(len(tids), dtype=bool), depth, ivar, X_unmasked

        is_lbg = self.which_type(Y, types=["LBG", "LAE", "LBGEA"])
        # LBG-like rows are augmented; contaminants are passed through.
        idx_lbg = np.flatnonzero(is_lbg)
        n_lbg = idx_lbg.size

        n_total_lbg = n_lbg * n_augment
        X_lbg_out = np.zeros((n_total_lbg, X.shape[1]), dtype=X.dtype)
        X_lbg_orig_out = np.zeros_like(X_lbg_out)
        ivar_lbg_out = np.zeros_like(X_lbg_out)
        z_lbg_out = np.zeros(n_total_lbg, dtype=float)
        Y_lbg_out = np.repeat(Y[idx_lbg], n_augment, axis=0)
        tids_lbg_out = np.repeat(tids[idx_lbg], n_augment, axis=0)
        depth_lbg_out = np.repeat(depth[idx_lbg], n_augment, axis=0)
        is_aug = np.zeros(n_total_lbg, dtype=bool)

        if redshift_delta_augmentation is not None:
            z_src = z[idx_lbg]
            z_lo = np.clip(z_src - redshift_delta_augmentation, redshift_range[0], redshift_range[1])
            z_hi = np.clip(z_src + redshift_delta_augmentation, redshift_range[0], redshift_range[1])
            z_draw = np.concatenate([self.rng.uniform(z_lo[i], z_hi[i], size=n_augment) for i in range(n_lbg)])
        else:
            z_draw = self.rng.uniform(redshift_range[0], redshift_range[1], size=n_total_lbg)

        for i, src in enumerate(idx_lbg):
            spec_type = self.spectra_types[int(np.argmax(Y[src]))]
            assert spec_type in ("LBG", "LAE", "LBGEA")
            for n in range(n_augment):
                k = i * n_augment + n
                if n == 0:
                    is_aug[k] = False
                    X_lbg_out[k] = X[src]
                    X_lbg_orig_out[k] = X_unmasked[src]
                    ivar_lbg_out[k] = ivar[src]
                    z_lbg_out[k] = z[src]
                    continue
                is_aug[k] = True
                z_lbg_out[k] = z_draw[k]
                template = templates[self.rng.choice(self.template_id_to_index[spec_type])]
                new_flux, new_ivar = self._augment_redshift_ivar(
                    flux_orig=X[src],
                    ivar_orig=ivar[src],
                    spec_template=template,
                    wl_template=wl_template,
                    z_old=float(z[src]),
                    z_new=float(z_draw[k]),
                    blend_window=blend_window,
                    blue_cut_aug=blue_cut_aug,
                    tid=tids[src],
                )
                X_lbg_out[k] = new_flux
                X_lbg_orig_out[k] = new_flux  # augmented: no separate pre-masking version
                ivar_lbg_out[k] = new_ivar

        # Reassemble with contaminants.
        idx_contam = np.flatnonzero(~is_lbg)
        X_final = np.vstack((X_lbg_out, X[idx_contam]))
        X_orig_final = np.vstack((X_lbg_orig_out, X_unmasked[idx_contam]))
        ivar_final = np.vstack((ivar_lbg_out, ivar[idx_contam]))
        z_final = np.concatenate((z_lbg_out, z[idx_contam]))
        Y_final = np.vstack((Y_lbg_out, Y[idx_contam]))
        tids_final = np.concatenate((tids_lbg_out, tids[idx_contam]))
        depth_final = np.concatenate((depth_lbg_out, depth[idx_contam]))
        is_aug_final = np.concatenate((is_aug, np.zeros(idx_contam.size, dtype=bool)))

        if do_zscore:
            X_final = self.zscore_spectra(X_final, sigma_clip_level=sigma_clip_level)

        if shuffle:
            order = self.rng.permutation(len(tids_final))
            X_final = X_final[order]
            X_orig_final = X_orig_final[order]
            ivar_final = ivar_final[order]
            z_final = z_final[order]
            Y_final = Y_final[order]
            tids_final = tids_final[order]
            depth_final = depth_final[order]
            is_aug_final = is_aug_final[order]

        return X_final, Y_final, z_final, tids_final, is_aug_final, depth_final, ivar_final, X_orig_final

    def box_offset(self, z, line="LYA", nboxes=13):
        """ "
        Compute box and offset for a given absorption line at redshift z.
        """
        wave_to_i = interp1d(self.wave, np.arange(len(self.wave)), bounds_error=False, fill_value=-1)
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
