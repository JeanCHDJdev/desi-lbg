import numpy as np
import fitsio
import matplotlib.pyplot as plt
import time
import umap
import tensorflow as tf

from tqdm import tqdm
from logging import Logger
from keras.optimizers import Adam
from keras.models import save_model

from quasarnet.models import QuasarNET, custom_loss
from quasarnet.io_lbg import (
    read_tiles_desi,
    wave,
    objective,
    show_categories,
    read_pixels_desi,
)
from quasarnet.utils_lbg import process_preds, absorber_IGM
from quasarnet.models_lbg import accuracy
from zlbg.files import get_data_dir
from zlbg.contrastive import ContrastiveLearning, twin_encoder, create_list_of_pairs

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
        spectra_list=X_train_all,
        pixel_list=pixel_list,
        # downsample=True,
    )

    logger.info("Test sample")
    X_pairs_test, Y_pairs_test = create_list_of_pairs(
        filename_truth=str(
            data_dir / "simu_coadd_new" / "lbg_0_truth_odd_100_300.fits"
        ),
        spectra_list=X_test_all,
        pixel_list=pixel_list,
        # downsample=True,
    )

    logger.info("Train Contrastive Learning")
    nbins = X_train_all.shape[1]

    encoder = twin_encoder(input_shape=(nbins, 1))
    encoder.summary()

    contrastive = ContrastiveLearning(temperature=0.1, loss_type="simclr")

    X1_train = X_pairs_train[:, 0][:, :, np.newaxis]
    X2_train = X_pairs_train[:, 1][:, :, np.newaxis]

    def train_contrastive_model(model, x1, x2, labels, epochs=8, batch_size=32):
        optimizer = tf.keras.optimizers.Adam(learning_rate=0.001)
        losses = []
        n_samples = len(labels)
        n_batches = n_samples // batch_size

        for epoch in range(epochs):
            print(f"\nEpoch {epoch+1}/{epochs}")
            epoch_losses = []

            indices = np.random.permutation(n_samples)
            x1_shuffled = x1[indices]
            x2_shuffled = x2[indices]
            labels_shuffled = labels[indices]

            with tqdm(total=n_batches, desc=f"Training") as pbar:
                for i in range(n_batches):
                    start_idx = i * batch_size
                    end_idx = start_idx + batch_size

                    batch_x1 = x1_shuffled[start_idx:end_idx]
                    batch_x2 = x2_shuffled[start_idx:end_idx]
                    batch_labels = labels_shuffled[start_idx:end_idx]

                    with tf.GradientTape() as tape:
                        z1 = model(batch_x1, training=True)
                        z2 = model(batch_x2, training=True)

                        # Stack all embeddings and create corresponding labels
                        embeddings = tf.concat([z1, z2], axis=0)

                        batch_size_actual = tf.shape(z1)[0]
                        labels_z1 = tf.range(batch_size_actual)
                        labels_z2 = tf.where(
                            tf.cast(batch_labels, tf.bool),
                            labels_z1,
                            labels_z1 + batch_size_actual,
                        )
                        combined_labels = tf.concat([labels_z1, labels_z2], axis=0)

                        loss = contrastive.compute_loss(embeddings, combined_labels)

                    gradients = tape.gradient(loss, model.trainable_variables)
                    optimizer.apply_gradients(zip(gradients, model.trainable_variables))

                    epoch_losses.append(float(loss))
                    pbar.set_postfix({"loss": f"{float(loss):.4f}"})
                    pbar.update(1)

            avg_loss = np.mean(epoch_losses)
            losses.append(avg_loss)
            logger.info(f"Epoch {epoch+1} - Average Loss: {avg_loss:.4f}")

        return losses

    logger.info("Starting contrastive learning training")
    history = train_contrastive_model(
        encoder, X1_train, X2_train, Y_pairs_train, epochs=10, batch_size=32
    )

    save_model(
        model=encoder,
        filepath=data_dir
        / "models"
        / "contrastive_learning"
        / f"model_{datetime_tag}.keras",
    )

    def calculate_similarity(model, x1, x2):
        z1 = model(x1)
        z2 = model(x2)
        z1_norm = tf.nn.l2_normalize(z1, axis=1)
        z2_norm = tf.nn.l2_normalize(z2, axis=1)
        return tf.reduce_sum(z1_norm * z2_norm, axis=1)

    X1_test = X_pairs_test[:, 0][:, :, np.newaxis]
    X2_test = X_pairs_test[:, 1][:, :, np.newaxis]
    predictions = calculate_similarity(encoder, X1_test, X2_test).numpy()

    good_pairs = Y_pairs_test == 1
    bad_pairs = Y_pairs_test == 0

    # Calculate statistics for annotations
    n_positive = np.sum(good_pairs)
    n_negative = np.sum(bad_pairs)
    n_total = len(Y_pairs_test)

    # Calculate separation metrics
    pos_sim_mean = np.mean(predictions[good_pairs]) if n_positive > 0 else 0
    neg_sim_mean = np.mean(predictions[bad_pairs]) if n_negative > 0 else 0
    separation = pos_sim_mean - neg_sim_mean

    fig_10 = plt.figure(10, figsize=(10.0, 6.0))
    plt.hist(
        predictions[good_pairs],
        bins=100,
        color="red",
        range=(0.0, 1.0),
        histtype="step",
        linewidth=2,
        label=f"Positive pairs (n={n_positive:,})",
    )
    plt.hist(
        predictions[bad_pairs],
        bins=100,
        color="blue",
        range=(0.0, 1.0),
        histtype="step",
        linewidth=2,
        label=f"Negative pairs (n={n_negative:,})",
    )

    plt.yscale("log")
    plt.xlim((0.0, 1.0))
    plt.legend(loc="upper right", fontsize=12)
    plt.xlabel("Contrastive learning output (cosine similarity)", fontsize=15)
    plt.ylabel("Count", fontsize=15)
    plt.title("Similarity Distribution for Test Pairs", fontsize=16)

    stats_text = f"""Statistics:
        Total pairs: {n_total:,}
        Positive pairs: {n_positive:,} ({100*n_positive/n_total:.1f}%)
        Negative pairs: {n_negative:,} ({100*n_negative/n_total:.1f}%)

        Mean similarities:
        Positive: {pos_sim_mean:.3f}
        Negative: {neg_sim_mean:.3f}
        Separation: {separation:.3f}
    """

    plt.text(
        0.02,
        0.98,
        stats_text,
        transform=plt.gca().transAxes,
        verticalalignment="top",
        bbox=dict(boxstyle="round", facecolor="white", alpha=0.8),
        fontsize=10,
        fontfamily="monospace",
    )

    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig(
        data_dir / "models" / "plots" / f"predictions_{datetime_tag}.png", dpi=300
    )
    plt.show()

    logger.info("Creating UMAP visualization of embeddings")

    z1_test = encoder(X1_test).numpy()
    z2_test = encoder(X2_test).numpy()

    # Create pair representations instead of individual embeddings
    # Option 1: Element-wise difference (z1 - z2)
    # pair_embeddings_diff = z1_test - z2_test
    # Option 2: Concatenated pairs [z1, z2]
    # pair_embeddings_concat = np.concatenate([z1_test, z2_test], axis=1)
    pair_embeddings = z1_test - z2_test  # np.concatenate([z1_test, z2_test], axis=1)

    logger.info(f"Running UMAP on {len(pair_embeddings)} pair embeddings...")
    logger.info(f"Pair embedding dimension: {pair_embeddings.shape[1]}")

    reducer = umap.UMAP(n_neighbors=12, min_dist=0.5, n_components=2, metric="cosine")

    embedding_2d = reducer.fit_transform(pair_embeddings)

    pair_labels = np.where(Y_pairs_test == 1, "Positive", "Negative")

    fig_12 = plt.figure(12, figsize=(12, 8))
    pos_mask = Y_pairs_test == 1
    neg_mask = Y_pairs_test == 0

    plt.scatter(
        embedding_2d[pos_mask, 0],
        embedding_2d[pos_mask, 1],
        c="red",
        alpha=0.7,
        s=5,
        label=f"Positive pairs (n={np.sum(pos_mask):,})",
    )

    plt.scatter(
        embedding_2d[neg_mask, 0],
        embedding_2d[neg_mask, 1],
        c="blue",
        alpha=0.4,
        s=5,
        label=f"Negative pairs (n={np.sum(neg_mask):,})",
    )

    plt.xlabel("UMAP 1", fontsize=15)
    plt.ylabel("UMAP 2", fontsize=15)
    plt.title("UMAP Visualization of Pair Embeddings (z1 - z2)", fontsize=16)
    plt.legend(fontsize=12)
    plt.grid(True, alpha=0.3)

    stats_text = f"""Pair Statistics:
    Positive pairs: {np.sum(pos_mask):,}
    Negative pairs: {np.sum(neg_mask):,}
    Avg similarity (pos): {pos_sim_mean:.3f}
    Avg similarity (neg): {neg_sim_mean:.3f}
    Separation: {separation:.3f}"""

    plt.text(
        0.02,
        0.98,
        stats_text,
        transform=plt.gca().transAxes,
        verticalalignment="top",
        bbox=dict(boxstyle="round", facecolor="white", alpha=0.8),
        fontsize=10,
        fontfamily="monospace",
    )

    plt.tight_layout()
    plt.savefig(
        data_dir / "models" / "plots" / f"umap_pairs_{datetime_tag}.png", dpi=300
    )
    plt.show()

    logger.info("Creating UMAP of individual galaxies in latent space")
    cat_test = fitsio.read(
        data_dir / "simu_coadd_new" / "lbg_0_truth_odd_100_300.fits", ext=1
    )
    pixel_list = [1, 2, 3, 4]
    n_galaxies_per_pixel = len(cat_test)
    n_pixels = len(pixel_list)

    # Repeat catalog properties for each template
    z_simu_test = np.tile(cat_test["TRUE_Z"], n_pixels)
    r_mag_test = np.tile(cat_test["MAG_R"], n_pixels)
    targetid_test = np.tile(cat_test["TARGETID"], n_pixels)
    sky_targetid_test = np.tile(cat_test["SKY_TARGETID"], n_pixels)

    pixel_labels = np.repeat(pixel_list, n_galaxies_per_pixel)

    logger.info(f"Computing embeddings for {len(X_test_all)} galaxies...")
    galaxy_embeddings = encoder(X_test_all[:, :, np.newaxis]).numpy()

    reducer_galaxies = umap.UMAP(
        n_neighbors=12,
        min_dist=0.7,
        n_components=2,
        metric="cosine",
    )

    galaxy_embedding_2d = reducer_galaxies.fit_transform(galaxy_embeddings)

    # Create a 2x2 grid instead of 2x3
    fig_13 = plt.figure(13, figsize=(16, 12))

    # Plot 1: Color by redshift
    plt.subplot(2, 2, 1)
    scatter1 = plt.scatter(
        galaxy_embedding_2d[:, 0],
        galaxy_embedding_2d[:, 1],
        c=z_simu_test,
        cmap="viridis",
        s=3,
        alpha=0.7,
    )
    plt.colorbar(scatter1, label="Redshift")
    plt.xlabel("UMAP 1")
    plt.ylabel("UMAP 2")
    plt.title("Galaxies Colored by Redshift")
    plt.grid(True, alpha=0.3)

    # Plot 2: Color by r-band magnitude
    plt.subplot(2, 2, 2)
    scatter2 = plt.scatter(
        galaxy_embedding_2d[:, 0],
        galaxy_embedding_2d[:, 1],
        c=r_mag_test,
        cmap="plasma",
        s=3,
        alpha=0.7,
    )
    plt.colorbar(scatter2, label="r-band Magnitude")
    plt.xlabel("UMAP 1")
    plt.ylabel("UMAP 2")
    plt.title("Galaxies Colored by Magnitude")
    plt.grid(True, alpha=0.3)

    # Plot 3: Color by LBG template type
    plt.subplot(2, 2, 3)
    colors_template = ["red", "blue", "green", "purple"]
    for i, pix in enumerate(pixel_list):
        mask = pixel_labels == pix
        plt.scatter(
            galaxy_embedding_2d[mask, 0],
            galaxy_embedding_2d[mask, 1],
            c=colors_template[i % len(colors_template)],
            s=3,
            alpha=0.7,
            label=f"Template {pix} (n={np.sum(mask)})",
        )
    plt.xlabel("UMAP 1")
    plt.ylabel("UMAP 2")
    plt.title("Galaxies Colored by Template Type")
    plt.legend(fontsize=8)
    plt.grid(True, alpha=0.3)

    # Plot 4: NEW - Show positive pairs connected by lines
    plt.subplot(2, 2, 4)

    # Plot all galaxies as background
    plt.scatter(
        galaxy_embedding_2d[:, 0],
        galaxy_embedding_2d[:, 1],
        c="lightgray",
        s=2,
        alpha=0.3,
        label="All galaxies",
    )

    # For the pair connections, we need to map pair indices back to galaxy indices
    # This is tricky because pairs were created from X_test_all, but we need to find
    # which galaxies in galaxy_embedding_2d correspond to each pair

    # Get embeddings for the pairs used in testing
    z1_test_pairs = encoder(X1_test).numpy()
    z2_test_pairs = encoder(X2_test).numpy()

    # Find positive pairs
    pos_pair_indices = np.where(Y_pairs_test == 1)[0]

    # Sample some positive pairs to avoid overcrowding
    n_pairs_to_show = min(100, len(pos_pair_indices))
    sampled_pos_pairs = np.random.choice(
        pos_pair_indices, n_pairs_to_show, replace=False
    )

    # For each sampled positive pair, find the closest matches in galaxy_embedding_2d
    from sklearn.metrics.pairwise import cosine_similarity

    for pair_idx in sampled_pos_pairs:
        # Get embeddings for this pair
        z1_pair = z1_test_pairs[pair_idx : pair_idx + 1]  # Shape: (1, 128)
        z2_pair = z2_test_pairs[pair_idx : pair_idx + 1]  # Shape: (1, 128)

        # Find closest matches in galaxy_embeddings
        sim1 = cosine_similarity(z1_pair, galaxy_embeddings)[0]
        sim2 = cosine_similarity(z2_pair, galaxy_embeddings)[0]

        idx1 = np.argmax(sim1)
        idx2 = np.argmax(sim2)

        # Only draw line if we found good matches and they're different points
        if sim1[idx1] > 0.99 and sim2[idx2] > 0.99 and idx1 != idx2:
            plt.plot(
                [galaxy_embedding_2d[idx1, 0], galaxy_embedding_2d[idx2, 0]],
                [galaxy_embedding_2d[idx1, 1], galaxy_embedding_2d[idx2, 1]],
                "red",
                alpha=0.4,
                linewidth=0.8,
            )

            # Highlight the connected points
            plt.scatter(
                galaxy_embedding_2d[idx1, 0],
                galaxy_embedding_2d[idx1, 1],
                c="red",
                s=15,
                alpha=0.8,
            )
            plt.scatter(
                galaxy_embedding_2d[idx2, 0],
                galaxy_embedding_2d[idx2, 1],
                c="darkred",
                s=15,
                alpha=0.8,
            )

    plt.xlabel("UMAP 1")
    plt.ylabel("UMAP 2")
    plt.title(f"Positive Pairs Connected by Lines (n={n_pairs_to_show})")
    plt.legend(["All galaxies", "Positive pairs"], fontsize=8)
    plt.grid(True, alpha=0.3)

    plt.tight_layout()
    plt.savefig(
        data_dir / "models" / "plots" / f"umap_galaxies_{datetime_tag}.png", dpi=300
    )
    plt.show()

    logger.info("=" * 50)
    logger.info("CONTRASTIVE LEARNING SUMMARY")
    logger.info("=" * 50)
    logger.info(f"Total test pairs: {n_total:,}")
    logger.info(f"Positive pairs: {n_positive:,} ({100*n_positive/n_total:.1f}%)")
    logger.info(f"Negative pairs: {n_negative:,} ({100*n_negative/n_total:.1f}%)")
    logger.info(f"Average similarity - Positive: {pos_sim_mean:.3f}")
    logger.info(f"Average similarity - Negative: {neg_sim_mean:.3f}")
    logger.info(f"Separation gap: {separation:.3f}")
    logger.info("=" * 50)


def create_list_of_pairs(filename_truth, spectra_list, pixel_list, ratio_neg_pos=2.0):
    """
    Create pairs for contrastive learning.
    Positive pairs: same template type (lbg_type), redshift can differ
    Negative pairs: everything else
    """
    X_pos, Y_pos = [], []
    X_neg, Y_neg = [], []

    cat = fitsio.read(filename_truth, ext=1)
    z_simu = np.tile(cat["TRUE_Z"], len(pixel_list))
    lbg_type = np.repeat(np.array(pixel_list), cat["TRUE_Z"].size)
    l_max = z_simu.size
    r = np.tile(cat["MAG_R"], len(pixel_list))
    targetid = np.tile(cat["TARGETID"], len(pixel_list))
    sky_targetid = np.tile(cat["SKY_TARGETID"], len(pixel_list))

    assert len(spectra_list) == l_max, "Spectra list length mismatch."
    assert len(z_simu) == l_max, "Redshift array length mismatch."
    assert len(lbg_type) == l_max, "LBG type array length mismatch."
    assert len(targetid) == l_max, "Target ID array length mismatch."
    assert len(sky_targetid) == l_max, "Sky Target ID array length mismatch."

    total_comparisons = l_max * l_max

    with tqdm(total=total_comparisons, desc="Creating pairs") as pbar:

        for z_1, tid_1, sky_tid_1, lbg_1, spectrum_1 in zip(
            z_simu, targetid, sky_targetid, lbg_type, spectra_list
        ):
            for z_2, tid_2, sky_tid_2, lbg_2, spectrum_2 in zip(
                z_simu, targetid, sky_targetid, lbg_type, spectra_list
            ):
                pbar.update(1)
                # skip identical spectra
                if tid_1 == tid_2:
                    continue
                # + pair: same sky_targetid and same lbg_type
                if (
                    (tid_1 != tid_2)  # should already be verified
                    and (sky_tid_1 == sky_tid_2)
                    and (lbg_1 == lbg_2)
                ):
                    Y_pos.append(1)
                    X_pos.append([spectrum_1, spectrum_2])
                # - pair: different sky_targetid or different lbg_type
                elif lbg_1 != lbg_2:
                    Y_neg.append(0)
                    X_neg.append([spectrum_1, spectrum_2])

    X_pos = np.array(X_pos)
    Y_pos = np.array(Y_pos)
    X_neg = np.array(X_neg)
    Y_neg = np.array(Y_neg)
    assert len(X_pos) > 0, "No positive pairs found."
    assert len(X_neg) > 0, "No negative pairs found."

    n_pos = len(Y_pos)
    n_neg = len(Y_neg)

    if ratio_neg_pos is not None:
        # one can tune here the number of pairs provided
        max_samples = min(int(ratio_neg_pos * n_pos), n_neg)

        if n_pos > max_samples:
            indices = np.random.choice(n_pos, max_samples, replace=False)
            X_pos = X_pos[indices]
            Y_pos = Y_pos[indices]

        if n_neg > max_samples:
            indices = np.random.choice(n_neg, max_samples, replace=False)
            X_neg = X_neg[indices]
            Y_neg = Y_neg[indices]

    X_all = np.concatenate([X_pos, X_neg], axis=0)
    Y_all = np.concatenate([Y_pos, Y_neg], axis=0)

    indices = np.random.permutation(len(Y_all))
    X_all = X_all[indices]
    Y_all = Y_all[indices]

    print(f"number of positive pairs = {len(Y_pos)}")
    print(f"number of negative pairs = {len(Y_neg)}")
    print(
        f"final counts: positives = {np.sum(Y_all)}, negatives = {len(Y_all) - np.sum(Y_all)}"
    )

    return X_all, Y_all
