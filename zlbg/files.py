"""
Store pathing utilities, such as fetching files in the repository.
"""

import numpy as np
import fitsio
import astropy.io.fits as fits

from pathlib import Path
from astropy.table import Table
from scipy.interpolate import interp1d


def get_base_dir() -> Path:
    return Path(__file__).resolve().parent.parent


def get_data_dir() -> Path:
    return get_base_dir() / "datasets"


class LBGIngestor:
    """
    A class to read and process LBG (Lyman Break Galaxy) spectra and associated truth data.
    """

    def __init__(
        self, l_min=3600.0, l_max=9800.0, dl=8, classification="VI_spectype", random_state=1
    ) -> None:
        """
        Initialize the LBGReader utility class.

        Parameters
        ----------
        l_min : float
            Minimum wavelength for the wavelength grid. Default is 3600.0.
        l_max : float
            Maximum wavelength for the wavelength grid. Default is 10000.0.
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
            self.spectra_types = ["UNKNOWN", "BAD", "ELG", "QSO", "LBG", "LBGEA", "LAE", "STAR"] #,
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
            self.spectra_types = ["UNKNOWN", "BAD", "ELG", "QSO", "LBG"] 
            self.map_to_spectra_class = {
                "UNKNOWN": "UNKNOWN",
                "BAD": "BAD",
                "ELG": "ELG",
                "QSO": "QSO",
                "LBG": "LBG",
            }
            self.with_z_crit = ["ELG", "QSO", "LBG"]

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
        self.template_id_to_index = {
            'LBG' : [0],
            'LBGEA' : [1, 2],
            'LAE' : [3],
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
        return X_out, np.where(nonzero_weights)[0]

    def read_data_desi(self, filename, truth=None, z_lim=2.1, verbose=False):

        X, w = self.load_desi_coadd(filename)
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
        objclass = truth_data[self.classification][:]

        # Remove any items that don't have a matching truth entry.
        in_truth = np.isin(tids, truth_tids)
        if verbose:
            print(f"{len(in_truth) - np.sum(in_truth)} spectra not in truth.")
        tids = tids[in_truth]
        X = X[in_truth]

        # Making these dicts for easier access when we pass them off to labelize
        z_conf_dict = {t: z_conf[i] for i, t in enumerate(truth_tids)}
        z_dict = {t: z_truth[i] for i, t in enumerate(truth_tids)}
        obj_dict = {t: objclass[i] for i, t in enumerate(truth_tids)}

        objclass = np.asarray([obj_dict[t] for t in tids])
        z_conf = np.asarray([z_conf_dict[t] for t in tids])
        z = np.asarray([z_dict[t] for t in tids])

        if tids.size:
            Y = self.labelize(objclass, z, z_conf)
        else:
            Y = [[], [], [], [], [], []]

        return tids, X, Y, z

    def read_one_pixel_desi(self, prefix, suffix, pixel, truth=None):

        filename_spectra = prefix + str(pixel) + suffix

        if Path(filename_spectra).is_file():
            tids_p, X_p, Y_p, z_p = self.read_data_desi(
                filename=filename_spectra, truth=truth
            )
        else:
            raise FileNotFoundError(f"{filename_spectra} not found")

        tids = np.array(tids_p)
        X = np.array(X_p)
        Y = np.array(Y_p)
        z = np.array(z_p)

        return tids, X, Y, z

    def read_pixels_desi(self, prefix, suffix, pixel_list, truth):

        one_pixel = False
        for pix in pixel_list:
            tids_p, X_p, Y_p, z_p = self.read_one_pixel_desi(
                prefix=prefix, suffix=suffix, pixel=pix, truth=truth
            )
            if not one_pixel:
                tids = np.array(tids_p)
                X = np.array(X_p)
                Y = np.array(Y_p)
                z = np.array(z_p)
                one_pixel = True
            else:
                tids = np.concatenate((tids_p, tids), axis=0)
                X = np.concatenate((X_p, X), axis=0)
                Y = np.concatenate((Y_p, Y), axis=0)
                z = np.concatenate((z_p, z), axis=0)

        return tids, X, Y, z

    def read_one_tile_desi(self, prefix, suffix, truth=None):

        one_petal = 0
        for p in range(10):
            filename_spectra = prefix + str(p) + suffix
            if Path(filename_spectra).is_file():
                tids_p, X_p, Y_p, z_p = self.read_data_desi(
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
                    one_petal = 1
                else:
                    tids = np.concatenate((tids_p, tids), axis=0)
                    X = np.concatenate((X_p, X), axis=0)
                    Y = np.concatenate((Y_p, Y), axis=0)
                    z = np.concatenate((z_p, z), axis=0)

        return tids, X, Y, z

    def read_tiles_desi(self, prefix_list, suffix_list, truth_list):

        one_tile = 0
        for p, s, t in zip(prefix_list, suffix_list, truth_list):
            tids_p, X_p, Y_p, z_p = self.read_one_tile_desi(prefix=p, suffix=s, truth=t)
            if one_tile == 0:
                tids = np.array(tids_p)
                X = np.array(X_p)
                Y = np.array(Y_p)
                z = np.array(z_p)
                one_tile = 1
            else:
                tids = np.concatenate((tids_p, tids), axis=0)
                X = np.concatenate((X_p, X), axis=0)
                Y = np.concatenate((Y_p, Y), axis=0)
                z = np.concatenate((z_p, z), axis=0)

        return tids, X, Y, z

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
        if Y.shape[1] != len(self.spectra_types):
            raise ValueError("Y does not have the correct number of columns")
        assert np.all(np.isin(types, self.spectra_types)), "types not in spectra_types"
        idx = [self.spectra_types.index(t) for t in types]
        return (Y[:, idx] == 1).any(axis=1)
    
    def labelize(self, objclass, z, z_conf):
        """
        Labelize dataset as a one-hot encoding matrix based on the configured classification type.
        """
        if self.classification is None:
            raise ValueError("classification is not defined")

        objclass_upper = np.char.upper(objclass)
        mapped_classes = np.array([
            self.map_to_spectra_class.get(cls, "UNKNOWN").upper()
            for cls in objclass_upper
        ])
        mask_z_conf = z_conf >= 2.5

        labels = self.spectra_types
        label_to_index = {label: idx for idx, label in enumerate(labels)}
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

    def train_test_split(self, no_train_tids_lbgs, tids, Y, test_size=0.2):
        """
        Split the dataset into training and testing sets based on provided TARGETIDs.
        """
        label_names = self.spectra_types
        idx_lbgs = [label_names.index(n) for n in ["LBG", "LAE", "LBGEA"]]
        idx_bad_unknown = [label_names.index(n) for n in ["BAD", "UNKNOWN"]]
        idx_contaminants = [label_names.index(n) for n in ["ELG", "QSO", "STAR"]]

        is_lbg = (Y[:, idx_lbgs] == 1).any(axis=1)
        is_bad_or_unknown = (Y[:, idx_bad_unknown] == 1).any(axis=1)
        is_contaminant = (Y[:, idx_contaminants] == 1).any(axis=1)
        assert np.all(is_lbg | is_bad_or_unknown | is_contaminant), "Some objects are neither LBG, bad/unknown, or contaminants!"

        is_lbg_train = is_lbg & ~np.isin(tids, no_train_tids_lbgs)

        random_split = self.rng.random(len(tids))
        is_contaminant_test = is_contaminant & (random_split < test_size)
        is_contaminant_train = is_contaminant & ~is_contaminant_test

        is_test = is_bad_or_unknown | is_contaminant_test | np.isin(tids, no_train_tids_lbgs)
        is_train = is_lbg_train | is_contaminant_train

        assert np.all(~(is_train & is_test)), "Training and test sets overlap!"
        assert np.all(is_train | is_test), "Some objects are neither in training nor test sets!"

        return is_train, is_test

    def pixel_to_spectype(self, pixel):
        if pixel == 0:
            return "LAE"
        if pixel == 1:
            return "LBG"
        if pixel == 2:
            return "LBGEA"
        if pixel == 3:
            return "LBGEA"
        

    def show_categories(self, Y):

        if self.spectra_types is None:
            raise ValueError("galaxy_types is not defined")

        for i, g in enumerate(self.spectra_types):
            print(f"number of {g}s: ", np.sum((Y[:, i] == 1)))

        return

    def request_sample(self, sample="VI"):
        """
        Request a specific sample from the datasets.
        """
        vi_dir = get_data_dir()

        prefix_list = []
        suffix_list = []
        truth_list = []

        if sample == "VI":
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

            #### tile 80871 with VI (deep-fuji) - 120 minutes
            for subset in range(1, 2):
                prefix_list.append(
                    "/global/cfs/cdirs/desi/users/raichoor/laelbg/deep-fuji/tiles/120min/80871/"
                    + str(subset)
                    + "/coadd-"
                )
                suffix_list.append("-80871-120min" + str(subset) + ".fits")
                truth_list.append(self.data_root / "80871_VI.fits")  # TMG and BXU

            #### tile 80871 with VI (deep-fuji) - 60 minutes
            for subset in range(1, 5):
                prefix_list.append(
                    "/global/cfs/cdirs/desi/users/raichoor/laelbg/deep-fuji/tiles/60min/80871/"
                    + str(subset)
                    + "/coadd-"
                )
                suffix_list.append("-80871-60min" + str(subset) + ".fits")
                truth_list.append(self.data_root / "80871_VI.fits")  # TMG and BXU

        elif sample == "QSO":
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
        
        elif 'Sim LBG' in sample:
            if 'all' in sample:
                sample = 'even odd'
            pixel_list = [0, 1, 2, 3]
            prefix_list.append('/global/cfs/cdirs/desi/users/raichoor/laelbg/simulated_LBGs/coadd-')
            prefix = str(vi_dir / "simu_coadd_new/coadd-lbg-")
            suffix = "-120min-22.5mag24.5-dmag0.5-2.0z4.5.fits"
            tids_even, tids_odd = None, None
            if 'even' in sample:
                truth = str(vi_dir / "simu_coadd_new/lbg_0_even_100_300.fits")
                tids_even, X_even, Y_even, z_even = self.read_pixels_desi(
                    prefix, suffix, pixel_list, truth
                )
            if 'odd' in sample:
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
            return tids, X, Y, z

        return self.read_tiles_desi(prefix_list, suffix_list, truth_list)
    
    def augment_dataset(self, X, Y, z, tids, redshift_range=(2, 4.5), n_windows=5, n_augment=2, shuffle=True):
        #### here we do the data augmentation in redshift. The data augmentation is already done in noise / photometry by subsampling
        # exposures. Our goal here is to shift the local redshift of sources and complete the spectrum to match the wavelength coverage
        # of DESI. This augmentation is only done on the LBGs, LAEs, and LBGEAs. We complete the spectrum with templates on the wavelengths
        # we do not have data for.

        hdu_list = fits.open('/global/cfs/cdirs/desi/users/raichoor/laelbg/templates/lbg/rrtemplate-lbg.fits')
        templates = hdu_list[0]
        hdr = hdu_list["BASIS_VECTORS"].header
        lamb_rf = np.asarray( hdr["CRVAL1"] + hdr["CDELT1"] * np.arange(hdr["NAXIS1"]), dtype=np.float64)

        redshift_range = (2.0, 4.5)
        
        # split the dataset into contaminants and non-contaminants as only the LBG spectra will be augmented
        is_lbg = self.which_type(Y, types=['LBG', 'LAE', 'LBGEA'])
        tids_no_contam = tids[is_lbg]
        X_no_contam = X[is_lbg]
        z_no_contam = z[is_lbg]
        Y_no_contam = Y[is_lbg]
        ## store the contaminants for later
        tids_contam = tids[~is_lbg]
        X_contam = X[~is_lbg]
        z_contam = z[~is_lbg]
        Y_contam = Y[~is_lbg]

        # in order to compute average noise and amplitude in the window where we must prolongate the spectrum
        # we split up the wavelength range in N=25 windows
        wavelength_window = (self.l_max - self.l_min) / n_windows

        # create a new training set with augmented spectra
        X_lbg_aug = np.zeros((len(tids_no_contam) * n_augment, X.shape[1]))
        z_lbg_aug = np.zeros(len(tids_no_contam) * n_augment, dtype=float)

        z_draw = self.rng.uniform(redshift_range[0], redshift_range[1], size=len(tids_no_contam) * (n_augment))

        # tags and ids are kept on augmented spectra
        Y_lbg_aug = np.repeat(Y_no_contam, n_augment, axis=0)
        tids_lbg_aug = np.repeat(tids_no_contam, n_augment, axis=0)

        for i in range(len(tids_no_contam)):
            for n in range(n_augment): 
                # keep the original spectrum
                spec_index = i*n_augment + n
                if n == 0:
                    X_lbg_aug[spec_index, :] = X_no_contam[i, :]
                    z_lbg_aug[spec_index] = z_no_contam[i]
                else:
                    spec_type = self.spectra_types[np.argmax(Y_no_contam[i])]
                    if spec_type in ['LBG', 'LAE', 'LBGEA']:
                        # augment the spectrum
                        z_new = z_draw[spec_index]
                        z_old = z_no_contam[i] 
                        z_lbg_aug[spec_index] = z_new


                        template_possible_ids = self.template_id_to_index[spec_type]

                        spec_template = templates.data[self.rng.choice(template_possible_ids)] 
                        
                        wave_orig = self.wave # observed wavelength of the non-augmented spectrum (already redshifted)
                        # divide by 1+z_old to rest-frame, then redshift back
                        redshift_factor = (1 + z_new) / (1 + z_old) 
                        new_wave = wave_orig * redshift_factor

                        flux_orig = X_no_contam[i, :] 
                        new_flux = np.zeros(len(wave_orig))

                        if redshift_factor <= 1:
                            # we have to complete the spectrum to the right side because our shifted spectrum is redder
                            wave_max = np.max(new_wave)
                            assert wave_max < self.l_max, "No need to augment the spectrum on the right side"
                            index_max = int((wave_max - self.l_min) / wavelength_window)
                            assert index_max >= 0, "Index max should not be negative"
                            assert index_max < n_windows, "Index max should be less than number of windows"

                            wave_to_add = np.arange(wave_max, self.l_max + 0.5, 0.5)
                            indexes_in_window = np.where(
                                (wave_orig >= (self.l_min + index_max * wavelength_window)) & 
                                (wave_orig < (self.l_min + (index_max + 1) * wavelength_window))
                            )[0]
                            if len(indexes_in_window) > 0:
                                mean_flux = np.mean(flux_orig[indexes_in_window][flux_orig[indexes_in_window] > 0])
                                flux_std = np.std(flux_orig[indexes_in_window])
                            else:
                                raise ValueError("No data in the window to compute mean flux and noise")
                            # get the template amplitude on the same window after shifting it to observed frame
                            template_wave = lamb_rf * (1 + z_new)
                            template_interp_func = interp1d(template_wave, spec_template, kind='linear', bounds_error=False, fill_value=0.0)
                            template_flux_in_window = template_interp_func(
                                np.linspace(
                                    self.l_min + index_max * wavelength_window,
                                    self.l_min + (index_max + 1) * wavelength_window,
                                    num=100
                                )
                            )
                            mean_template_flux = np.mean(template_flux_in_window[template_flux_in_window > 0])
                            rescale_factor = mean_flux / mean_template_flux
                            assert rescale_factor > 0, "Rescale factor should be positive"

                            flux_to_add = rescale_factor * template_interp_func(wave_to_add)
                            # perturb the added flux with noise at the level of the last window of the original spectrum
                            noise_to_add = self.rng.normal(0.0, flux_std, size=len(wave_to_add))
                            flux_to_add += noise_to_add
                    
                            new_flux = np.concatenate((flux_orig, flux_to_add))
                            all_wave = np.concatenate((new_wave, wave_to_add))
                            sort_idx = np.argsort(all_wave)
                            all_wave = all_wave[sort_idx]
                            new_flux = new_flux[sort_idx]
                            # resample on the original wavelength grid
                            interp_func = interp1d(all_wave, new_flux, kind='linear', bounds_error=False, fill_value=0.0)
                            new_flux = interp_func(wave_orig)

                            # store the new spectrum
                            X_lbg_aug[spec_index, :] = new_flux

                        else:
                            # we have to complete the spectrum to the left side because our shifted spectrum is bluer
                            wave_min = np.min(new_wave)
                            assert wave_min > self.l_min, "No need to augment the spectrum on the left side"
                            index_max = int((self.l_max - wave_min) / wavelength_window)
                            assert index_max >= 0, "Index max should not be negative"
                            assert index_max < n_windows, "Index max should be less than number of windows"

                            wave_to_add = np.arange(self.l_min, wave_min + 0.5, 0.5)

                            indexes_in_window = np.where(
                                (wave_orig >= (self.l_min + index_max * wavelength_window)) & 
                                (wave_orig < (self.l_min + (index_max + 1) * wavelength_window))
                            )[0]
                            if len(indexes_in_window) > 0:
                                mean_flux = np.mean(flux_orig[indexes_in_window][flux_orig[indexes_in_window] > 0])
                                flux_std = np.std(flux_orig[indexes_in_window])
                            else:
                                raise ValueError("No data in the window to compute mean flux and noise")
                            # get the template amplitude on the same window
                            template_wave = lamb_rf * (1 + z_new)
                            template_interp_func = interp1d(template_wave, spec_template, kind='linear', bounds_error=False, fill_value=0.0)
                            template_flux_in_window = template_interp_func(
                                np.linspace(
                                    self.l_min + index_max * wavelength_window,
                                    self.l_min + (index_max + 1) * wavelength_window,
                                    num=100
                                )
                            )
                            mean_template_flux = np.mean(template_flux_in_window[template_flux_in_window > 0])
                            rescale_factor = mean_flux / mean_template_flux
                            assert rescale_factor > 0, "Rescale factor should be positive"

                            flux_to_add = rescale_factor * template_interp_func(wave_to_add)
                            # perturb the added flux with noise at the level of the last window of the original spectrum
                            noise_to_add = self.rng.normal(0.0, flux_std, size=len(wave_to_add))
                            flux_to_add += noise_to_add

                            new_flux = np.concatenate((flux_to_add, flux_orig))
                            all_wave = np.concatenate((wave_to_add, new_wave))

                            sort_idx = np.argsort(all_wave)
                            all_wave = all_wave[sort_idx]
                            new_flux = new_flux[sort_idx]
                            
                            # resample on the original wavelength grid
                            interp_func = interp1d(all_wave, new_flux, kind='linear', bounds_error=False, fill_value=0.0)
                            new_flux = interp_func(wave_orig)

                            # store the new spectrum
                            X_lbg_aug[i*n_augment + n, :] = new_flux

        ### now formulate the datasets back to include the contaminants as well
        X_lbg_final = np.vstack((X_lbg_aug, X_contam))
        z_lbg_final = np.concatenate((z_lbg_aug, z_contam))
        Y_lbg_final = np.vstack((Y_lbg_aug, Y_contam))
        tids_lbg_final = np.concatenate((tids_lbg_aug, tids_contam))
        # shuffle for good measure
        if shuffle:
            shuffler = self.rng.permutation(len(tids_lbg_final))
            X_lbg_final = X_lbg_final[shuffler, :]
            z_lbg_final = z_lbg_final[shuffler]
            Y_lbg_final = Y_lbg_final[shuffler, :]
            tids_lbg_final = tids_lbg_final[shuffler]

        return X_lbg_final, Y_lbg_final, z_lbg_final, tids_lbg_final

    def box_offset(self, z, line="LYA", nboxes=13):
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

        box = []
        sample_weight = []
        for l in lines:
            box_line, offset_line, weight_line = self.box_offset(
                z, line=l, nboxes=nboxes
            )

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
        h = fitsio.FITS(fout, "rw", clobber=True)
        h.write(data, extname="DATA")
        tids = np.array(tids)
        h.write([tids], names=["TARGETID"], extname="METADATA")
        h.close()
