import numpy as np
import fitsio
import matplotlib.pyplot as plt
import time

from logging import Logger
from keras.optimizers import Adam
from keras.models import load_model, save_model
from astropy.io import ascii
from astropy.table import Table
from scipy import stats

from quasarnet.models import QuasarNET, custom_loss
from quasarnet.io_lbg import (
    read_tiles_desi,
    wave,
    objective,
    show_categories,
    read_pixels_desi,
)
from quasarnet.utils_lbg import process_preds, absorber_IGM
from quasarnet.models_lbg import twin_network, contrastive_loss, accuracy
from zlbg.files import get_data_dir

# list of lines used in the model
lines = [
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

nb_boxes = 40
data_dir = get_data_dir()
datetime_tag = time.strftime("%d_%H_%M_%S")


def create_list_of_pairs(filename_truth, list_of_spectra):

    number_same = 0
    number_twins = 0
    number_not_twins = 0

    X_pairs = []
    Y_pairs = []

    for pix in pixel_list:

        cat = fitsio.read(filename_truth, ext=1)

        l_max = cat["TRUE_Z"].size

        z_simu = cat["TRUE_Z"]
        r = cat["MAG_R"]
        targetid = cat["TARGETID"]
        sky_targetid = cat["SKY_TARGETID"]
        lbg_type = np.ones(l_max, dtype=int) * pix

        for z_1, tid_1, sky_tid_1, lbg_1, spectrum_1 in zip(
            z_simu, targetid, sky_targetid, lbg_type, list_of_spectra
        ):
            for z_2, tid_2, sky_tid_2, lbg_2, spectrum_2 in zip(
                z_simu, targetid, sky_targetid, lbg_type, list_of_spectra
            ):

                if (tid_1 == tid_2) and (lbg_1 == lbg_2):
                    number_same += 1
                elif (
                    (tid_1 != tid_2)
                    and (lbg_1 == lbg_2)
                    and (sky_tid_1 == sky_tid_2)
                    # and (abs(z_1 - z_2) < 0.1)
                ):
                    number_twins += 1
                    Y_pairs.append([1])
                    X_pairs.append([spectrum_1, spectrum_2])
                else:
                    number_not_twins += 1
                    Y_pairs.append([0])
                    X_pairs.append([spectrum_1, spectrum_2])

    Y_pairs = np.array(Y_pairs)
    X_pairs = np.array(X_pairs)

    print("number_same =", number_same)
    print("number of twins =", number_twins)
    print("fraction of twins =", number_twins / (l_max * len(pixel_list)) ** 2)
    print("number of not twins =", number_not_twins)

    return X_pairs, Y_pairs


if __name__ == "__main__":
    logger = Logger(name="pairs.log")
    logger.info("Read spectra")
    pixel_list = [0, 1, 2, 3]

    prefix = str(data_dir / "simu_coadd_new/coadd-lbg-")
    suffix = "-120min-22.5mag24.5-dmag0.5-2.0z4.5.fits"
    # ------------------------
    logger.info("Training sample")
    truth = str(data_dir / "simu_coadd_new/lbg_0_even_100_300.fits")
    tids_train_all, X_train_all, Y_train_all, z_train_all = read_pixels_desi(
        prefix, suffix, pixel_list, truth
    )
    show_categories(Y_train_all)
    # ------------------------
    logger.info("Test sample")
    truth = str(data_dir / "simu_coadd_new/lbg_0_odd_100_300.fits")
    tids_test_all, X_test_all, Y_test_all, z_test_all = read_pixels_desi(
        prefix, suffix, pixel_list, truth
    )
    show_categories(Y_test_all)
    # ------------------------
    logger.info("Training")
    ntrain = tids_train_all.size

    nbins = X_train_all.shape[1]
    model = QuasarNET((nbins, 1), nlines=len(lines), boxes=nb_boxes)
    optimizer = Adam()
    loss = [custom_loss] * (len(lines))
    model.compile(optimizer=optimizer, loss=loss)

    model.summary()

    objective, sample_weight = objective(
        z_train_all[:ntrain], Y_train_all[:ntrain], lines=lines, nboxes=nb_boxes
    )
    loss_history = model.fit(
        X_train_all[:ntrain, :, None],
        objective,
        epochs=10,
        batch_size=32,
        sample_weight=sample_weight,
    )
    # ------------------------
    logger.info("QuasarNET CNN")
    prefix = str(data_dir / "simu_coadd_new/coadd-lbg-")
    suffix = "-120min-22.5mag24.5-dmag0.5-2.0z4.5.fits"
    truth = str(data_dir / "simu_coadd_new/lbg_0_odd_100_300.fits")
    pixel_list = [0]
    tids_test, X_test, Y_test, z_test = read_pixels_desi(
        prefix, suffix, pixel_list, truth
    )

    logger.info("Test sample")
    show_categories(Y_test)

    logger.info("calculating predictions")
    p_test = model.predict(X_test[:, :, None])
    logger.info("done")
    c_line, z_line, zbest = process_preds(p_test, lines)

    # z of LY-alpha line
    lines = np.array(lines)
    indices = np.where(lines == "LYA(em)")
    index_lya = indices[0][0]
    z_lya = z_line[index_lya, np.arange(np.size(c_line, 1))]

    # CL of the fith line
    c_line_sorted = -np.sort(-c_line.T, axis=1)
    CL = c_line_sorted.T[4]

    # A least 5 lines with a confidence level > cl_min
    cl_min = 0.8  # loose selection
    cl_min = 0.95  # tight selection
    sel = CL > cl_min

    cat = fitsio.read(
        data_dir / "simu_coadd_new" / "lbg_0_truth_odd_100_300.fits", ext=1
    )
    z_simu = cat["TRUE_Z"]
    r = cat["MAG_R"]
    targetid = cat["TARGETID"]
    sel_z = (z_simu >= 2.0) & (z_simu <= 4.5)
    logger.info(f"number of selected {np.sum(sel)}")

    fig_1 = plt.figure(1, figsize=(8.0, 5.0))
    plt.hist(
        CL, bins=100, color="red", range=(0.0, 1.0), histtype="step", label="Template 0"
    )
    plt.yscale("log")
    plt.xlim((0.0, 1.0))
    plt.legend(loc="upper left", fontsize=15)
    plt.xlabel("Confidence Level CNN ", fontsize=15)
    plt.savefig(data_dir / "models" / "plots" / f"confidence_level_{datetime_tag}.png")

    ### plot redshift
    fig_3 = plt.figure(3, figsize=(8.0, 5.0))
    lbg_ref = (r <= 25.0) & sel_z
    sel_lbg = (CL > 0.95) & lbg_ref
    plt.plot(
        z_simu[sel_lbg],
        zbest[sel_lbg],
        "b.",
        markersize=5,
        label="LBGs with CL>0.95",
    )

    plt.xlabel(" Simulation Redshift", size=20)
    plt.ylabel(" CNN Redshift ", size=20)
    plt.xlim((2.0, 4.5))
    plt.ylim((2.0, 4.5))
    plt.grid()
    plt.savefig(data_dir / "models" / "plots" / f"redshift_{datetime_tag}.png")

    ###################################
    fig_4 = plt.figure(4, figsize=(8.0, 4.0))
    fig_4.suptitle(" Simulation, 2.0<z<4.5, 2 hours ", fontsize="xx-large")
    lbg_ref = (r <= 24.5) & sel_z
    sel_lbg = (CL > 0.95) & lbg_ref

    plt.subplots_adjust(left=0.15)
    plt.subplots_adjust(top=0.95)
    plt.subplots_adjust(bottom=0.15)
    plt.subplots_adjust(right=0.97)

    diff = zbest[sel_lbg] - z_simu[sel_lbg]
    plt.hist(
        diff,
        bins=50,
        color="red",
        range=(-0.05, 0.05),
        histtype="step",
        density=True,
        label="Template 0",
    )
    plt.grid()
    plt.legend(loc="upper right", fontsize=12)
    plt.xlabel("Redshift CNN - true redshift ", size=17)
    plt.legend(loc="upper right", fontsize=15)
    plt.tight_layout()
    plt.savefig(data_dir / "models" / "plots" / f"simulated_{datetime_tag}.png")

    logger.info(f"Template {0}")
    logger.info(f"Number of LBGs {np.sum(lbg_ref)}")
    logger.info(f"Number of LBGs with cl>0.95 {np.sum(sel_lbg)}")
    logger.info(f"Effi {np.sum(sel_lbg) / np.sum(lbg_ref)}")

    logger.info("Creating pairs for contrastive learning")

    logger.info("Training sample")
    X_pairs_train, Y_pairs_train = create_list_of_pairs(
        filename_truth=str(
            data_dir / "simu_coadd_new" / "lbg_0_truth_even_100_300.fits"
        ),
        list_of_spectra=X_train_all,
    )
    logger.info("\ndouble check")
    logger.info(f"number of twins = {np.sum((Y_pairs_train == 1))}")
    logger.info(f"number of not twins = {np.sum((Y_pairs_train == 0))}")
    logger.info(f"number of pairs = {Y_pairs_train.size}")
    logger.info(f"number of spectra = {X_pairs_train.size / 800}")

    logger.info("Test sample")
    X_pairs_test, Y_pairs_test = create_list_of_pairs(
        filename_truth=str(
            data_dir / "simu_coadd_new" / "lbg_0_truth_odd_100_300.fits"
        ),
        list_of_spectra=X_test_all,
    )
    logger.info("\ndouble check")
    logger.info(f"number of twins = {np.sum((Y_pairs_test == 1))}")
    logger.info(f"number of not twins = {np.sum((Y_pairs_test == 0))}")
    logger.info(f"number of pairs = {Y_pairs_test.size}")
    logger.info(f"number of spectra = {X_pairs_test.size / 800}")

    logger.info("Train Contrastive Learning")
    nbins = X_train_all.shape[1]
    model = twin_network(input_shape=(nbins, 1))
    model.compile(loss=contrastive_loss, optimizer="adam", metrics=[accuracy])
    model.summary()
    history = model.fit(
        x=[X_pairs_train[:, 0], X_pairs_train[:, 1]],
        y=Y_pairs_train[:],
        batch_size=32,
        epochs=5,
    )
    save_model(
        model=model,
        filepath=data_dir
        / "models"
        / "contrastive_learning_model"
        / f"model_{datetime_tag}.keras",
    )
    # model = load_model('contrastive_learning_model',custom_objects={'contrastive_loss':contrastive_loss})
    predictions = 1.0 - model.predict([X_pairs_test[:, 0], X_pairs_test[:, 1]])
    good_pairs = Y_pairs_test == 1
    bad_pairs = Y_pairs_test == 0

    ### plot outputs
    fig_10 = plt.figure(10, figsize=(8.0, 5.0))
    plt.hist(
        predictions[good_pairs],
        bins=100,
        color="red",
        range=(0.0, 1.0),
        histtype="step",
        label="twin pairs",
    )
    plt.hist(
        predictions[bad_pairs],
        bins=100,
        color="blue",
        range=(0.0, 1.0),
        histtype="step",
        label="not twin pairs",
    )
    plt.yscale("log")
    plt.xlim((0.0, 1.0))
    plt.legend(loc="upper right", fontsize=15)
    plt.xlabel("Contrastive learning output ", fontsize=15)
    plt.savefig(data_dir / "models" / "plots" / f"predictions_{datetime_tag}.png")
    plt.show()
