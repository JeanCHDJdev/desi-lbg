"""
Store pathing utilities, such as fetching files in the repository.
"""

import numpy as np
import fitsio

from pathlib import Path
from astropy.table import Table
from scipy.interpolate import interp1d


def get_base_dir() -> Path:
    return Path(__file__).resolve().parent.parent


def get_data_dir() -> Path:
    return get_base_dir() / "data"


def get_vi_dir() -> Path:
    return get_base_dir() / "datasets"


class LBGIngestor:
    """
    A class to read and process LBG (Lyman Break Galaxy) spectra and associated truth data.
    """

    def __init__(
        self, l_min=3600.0, l_max=10000.0, dl=0.8 * 10, classification="VI_spectype"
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
            Wavelength bin size for the wavelength grid. Default is 8.0.
        classification : str
            The column name in the truth table that contains the object classification. Default is 'VI_spectype'.
        Returns
        -------
        None
        """

        # linear grid
        self.l_min = l_min
        self.l_max = l_max
        self.dl = dl  # 10 DESI bins per QuasaNet bin
        self.nbins_lin = int((self.l_max - self.l_min) / self.dl)
        self.wave = self.l_min + np.arange(self.nbins_lin) * self.dl

        self.galaxy_types = [
            "GALAXY",
            "ELG",
            "QSO",
            "LBG",
            "STAR",
            "TBD",
            "NOISE",
            "weakcont",
        ]
        self.data_root = get_vi_dir()
        self.classification = classification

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
        """Load and renormalize a DESI coadded spectrographic exposure.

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

        classification = self.classification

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
        objclass = truth_data[classification][:]

        self.classification = classification
        self.galaxy_types = list(set(objclass))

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

        tids = np.array(tids_p)
        X = np.array(X_p)
        Y = np.array(Y_p)
        z = np.array(z_p)

        return tids, X, Y, z

    def read_pixels_desi(self, prefix, suffix, pixel_list, truth):

        one_pixel = 0
        for pix in pixel_list:
            tids_p, X_p, Y_p, z_p = self.read_one_pixel_desi(
                prefix=prefix, suffix=suffix, pixel=pix, truth=truth
            )
            if one_pixel == 0:
                tids = np.array(tids_p)
                X = np.array(X_p)
                Y = np.array(Y_p)
                z = np.array(z_p)
                one_pixel = 1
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

    def labelize(self, objclass, z, z_conf):
        """
        Labelize the data into {galaxy_types} classes.
        Returns labels Y of shape (N, n_classes)
        """
        elements = list(set(objclass))
        assert set(elements).issubset(
            set(self.galaxy_types)
        ), "objclass contains unknown galaxy types"

        type_with_z_crit = ["GALAXY", "ELG", "QSO", "LAE", "LBG", "LBGEA"]
        bad_types = ["NOISE", "BAD", "STAR"]
        unknown_types = ["WEAKCONT", "TBD", "UNKNOWN"]

        elements_with_z_crit = list(
            set([g.upper() for g in self.galaxy_types if g.upper() in type_with_z_crit])
        )
        types = ["UNKNOWN", "BAD"] + elements_with_z_crit
        Y = np.zeros((objclass.shape[0], len(types)))

        objclass_upper = np.char.upper(objclass)
        mask_z_conf = z_conf >= 2.5

        # UNKNOWN sources
        mask_unknown = np.isin(objclass_upper, unknown_types)
        Y[mask_unknown, 0] = 1

        # BAD sources
        mask_bad_type = np.isin(objclass_upper, bad_types)
        mask_low_conf = ~mask_z_conf
        mask_bad = mask_bad_type | mask_low_conf & ~mask_unknown
        Y[mask_bad, 1] = 1

        # z_conf ≥ 2.5
        for label in elements_with_z_crit:
            idx = types.index(label)
            mask_type = objclass_upper == label
            mask = mask_type & mask_z_conf & ~mask_bad & ~mask_unknown
            Y[mask, idx] = 1

        assert np.all(
            Y.sum(axis=1) == 1
        ), "Some samples were labeled more than once or not at all"
        return Y

    def show_categories(self, Y):

        if self.galaxy_types is None:
            raise ValueError("galaxy_types is not defined")

        for i, g in enumerate(self.galaxy_types):
            print(f"number of {g}s: ", np.sum((Y[:, i] == 1)))

        return

    def request_sample(self, sample="VI", dataset="", path_lists=False):
        """
        Request a specific sample from the datasets
        """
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

        if path_lists:
            return (prefix_list, suffix_list, truth_list)
        return self.read_tiles_desi(prefix_list, suffix_list, truth_list)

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
