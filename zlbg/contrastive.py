import tensorflow as tf
import numpy as np
import fitsio
import zlbg.files as zfile

from collections import defaultdict
from itertools import combinations
from tqdm import tqdm
from tensorflow.keras.layers import (
    Input,
    Dense,
    Activation,
    BatchNormalization,
    Flatten,
    Conv1D,
    concatenate,
    Lambda,
    GlobalAveragePooling1D,
    MaxPooling1D,
    Dropout,
)
from tensorflow.keras.models import Model
from tensorflow.keras.initializers import glorot_uniform
from tensorflow.keras import regularizers
from tensorflow.keras.optimizers import Adam
from tensorflow.keras.losses import MeanSquaredError


class ContrastiveLearning:
    def __init__(
        self,
        model,
        ingestor: zfile.LBGIngestor,
        temperature=0.1,
        loss_type="supcon",
        seed=42,
    ):

        assert model is not None, "A model must be provided"
        self.model = model
        self.ingestor = (
            ingestor  # this is mostly for type references and mapping labels
        )
        self.temperature = temperature
        self.loss_type = loss_type
        self.seed = seed
        self.rng = np.random.Generator(np.random.PCG64DXSM(seed))

    def compute_loss(self, embeddings, labels, weight_matrix=None):
        """Compute loss based on specified type"""
        if self.loss_type == "supcon":
            return self.supcon_loss(embeddings, labels, weight_matrix=weight_matrix)
        else:
            raise ValueError(f"Unknown loss type: {self.loss_type}")

    def cosine_similarity(self, z1, z2):
        """
        Compute cosine similarity between embeddings
        Parameters:
        z1, z2: [batch_size, embedding_dim]
        """
        z1_norm = tf.nn.l2_normalize(z1, axis=1)
        z2_norm = tf.nn.l2_normalize(z2, axis=1)
        return tf.reduce_sum(z1_norm * z2_norm, axis=1) / self.temperature

    def supcon_loss_lsup_out(self, embeddings, labels, weight_matrix=None):
        """
        Supervised contrastive loss, allowing for multiple positives per anchor.
        Args :
            embeddings: [batch_size, embedding_dim]
            labels: [batch_size]
            weight_matrix: [num_classes, num_classes] optional weight matrix for class relationships
        """
        batch_size = tf.shape(embeddings)[0]
        embeddings = tf.nn.l2_normalize(embeddings, axis=1)
        similarity_matrix = (
            tf.matmul(embeddings, embeddings, transpose_b=True) / self.temperature
        )

        labels = tf.reshape(labels, [-1, 1])
        extra_diag = 1 - tf.eye(batch_size)
        mask_pos = (
            tf.cast(tf.equal(labels, tf.transpose(labels)), tf.float32) * extra_diag
        )

        exp_matrix = tf.exp(similarity_matrix)
        exp_sim = exp_matrix * extra_diag
        pos_sim = exp_matrix * mask_pos

        pos_sum = tf.reduce_sum(pos_sim, axis=1)
        total_sum = tf.reduce_sum(exp_sim, axis=1)
        pos_sum = tf.maximum(pos_sum, 1e-8)
        total_sum = tf.maximum(total_sum, 1e-8)

        loss = -tf.math.log(pos_sum / total_sum)
        has_positive = tf.reduce_sum(mask_pos, axis=1) > 0
        loss = tf.where(has_positive, loss, 0.0)

        return tf.reduce_mean(loss)

    def supcon_loss(self, embeddings, labels, weight_matrix=None):
        """
        Implements Equation (2) from Khosla et al. (2020): SupCon with averaging outside the log,
        optionally using a class-wise weight matrix [num_classes x num_classes] to control attraction strength.

        Args:
            embeddings: [batch_size, embedding_dim]
            labels: [batch_size] int32
            weight_matrix: [num_classes, num_classes] optional float32 matrix.
                        weight_matrix[i, j] = weight for anchor of class i and positive of class j.
                        is a float32 tensor.
        Returns:
            Scalar loss.
        """
        temperature = self.temperature
        batch_size = tf.shape(embeddings)[0]
        embeddings = tf.math.l2_normalize(embeddings, axis=1)

        # [B, B] similarity matrix
        sim_matrix = tf.matmul(embeddings, embeddings, transpose_b=True) / temperature
        self_mask = 1.0 - tf.eye(batch_size)
        sim_matrix_no_self = sim_matrix * self_mask

        # positive pair mask
        labels = tf.reshape(labels, [-1, 1])  # [B, 1]
        mask_pos = tf.cast(tf.equal(labels, tf.transpose(labels)), tf.float32)
        mask_pos = mask_pos * self_mask  # [B, B]

        exp_sim = tf.exp(sim_matrix_no_self)
        denom = tf.reduce_sum(exp_sim, axis=1, keepdims=True) + 1e-9  # [B, 1]
        log_prob = sim_matrix - tf.math.log(denom)  # [B, B]

        if weight_matrix is not None:  # [C, C]
            anchor_labels = tf.squeeze(labels, axis=1)  # [B]
            positive_labels = tf.squeeze(tf.transpose(labels), axis=0)  # [B]

            anchor_weights = tf.gather(weight_matrix, anchor_labels)  # [B, C]
            pairwise_weights = tf.gather(
                anchor_weights, positive_labels, axis=1
            )  # [B, B]
        else:
            pairwise_weights = tf.ones_like(log_prob)

        loss_matrix = -log_prob * mask_pos * pairwise_weights  # [B, B]
        num_positives = tf.reduce_sum(mask_pos, axis=1)  # [B]
        loss_per_sample = tf.reduce_sum(loss_matrix, axis=1) / (num_positives + 1e-9)

        # Average only over samples with positives
        n_pos_mask = tf.cast(num_positives > 0, tf.float32)
        loss = tf.reduce_sum(loss_per_sample * n_pos_mask) / tf.reduce_sum(n_pos_mask)

        return loss

    def train(
        self,
        x,
        y,
        z,
        epochs=10,
        batch_size=128,
        learning_rate=0.001,
        weight_matrix=None,
        alpha=1.0,
        should_predict_redshift=["LBG", "LBGEA", "LAE"],
    ):
        """
        Train the contrastive learning model using SupCon + redshift regression.
        Args:
            x: [N_samples, ...] input spectra
            y: [N_samples * N_labels] (one hot) or [N_samples] (int) array of class labels
            z: [N_samples] redshift values
            alpha: float, weight for redshift MSE loss
        """
        model = self.model
        optimizer = Adam(learning_rate=learning_rate)
        losses = []

        if len(y.shape) > 1:
            y = tf.argmax(y, axis=1)

        n_samples = len(x)
        n_batches = n_samples // batch_size
        spectra_types = self.ingestor.spectra_types

        weight_matrix = (
            tf.convert_to_tensor(weight_matrix, dtype=tf.float32)
            if weight_matrix is not None
            else None
        )

        for epoch in range(epochs):
            print(f"\nEpoch {epoch+1}/{epochs}")

            if epoch < 5:
                al = 0.0  # warm-up phase, only contrastive loss
            else:
                al = alpha  # use provided alpha
            epoch_losses = []

            indices = self.rng.permutation(n_samples)
            x_shuffle = x[indices]
            y_shuffle = y.numpy()[indices]
            z_shuffle = z[indices]

            with tqdm(total=n_batches, desc="Training") as pbar:
                for i in range(n_batches):
                    start_idx = i * batch_size
                    end_idx = (i + 1) * batch_size

                    batch_x = x_shuffle[start_idx:end_idx]
                    batch_y = y_shuffle[start_idx:end_idx]
                    batch_z = z_shuffle[start_idx:end_idx]

                    with tf.GradientTape() as tape:
                        embeddings, redshift_pred = model(batch_x, training=True)

                        loss_contrastive = self.compute_loss(
                            embeddings, batch_y, weight_matrix=weight_matrix
                        )
                        # mask out certain types when doing redshift inference (e.g if tagged as a contaminant, do not try to predict z)
                        # compute only on LBG, LBGEA, LAE. batch_y is one hot encoded. Columns correspond to the index from ingestor.label_to_index
                        if (
                            should_predict_redshift is None
                            or len(should_predict_redshift) == 0
                        ):
                            loss_redshift = MeanSquaredError()(batch_z, redshift_pred)
                        else:
                            mask = tf.reduce_any(
                                tf.equal(
                                    tf.expand_dims(batch_y, axis=-1),
                                    [
                                        spectra_types.index(s)
                                        for s in should_predict_redshift
                                    ],
                                ),
                                axis=-1,
                            )

                            maskf = tf.reshape(tf.cast(mask, tf.float32), [-1, 1])
                            batch_z = tf.reshape(tf.cast(batch_z, tf.float32), [-1, 1])

                            m_batch_z = batch_z * maskf
                            m_pred_z = redshift_pred * maskf

                            non_zero_mask = tf.not_equal(m_batch_z, 0.0)
                            m_batch_z = tf.boolean_mask(m_batch_z, non_zero_mask)
                            m_pred_z = tf.boolean_mask(m_pred_z, non_zero_mask)

                            loss_redshift = tf.keras.losses.MeanSquaredError()(
                                m_batch_z, m_pred_z
                            )

                        loss = loss_contrastive + al * loss_redshift

                    gradients = tape.gradient(loss, model.trainable_variables)
                    optimizer.apply_gradients(zip(gradients, model.trainable_variables))

                    epoch_losses.append(float(loss))
                    pbar.set_postfix(
                        {
                            "loss": f"{float(loss):.4f}",
                            "supcon": f"{float(loss_contrastive):.4f}",
                            "z_mse": f"{float(loss_redshift):.4f}",
                        }
                    )
                    pbar.update(1)

            avg_loss = np.mean(epoch_losses)
            losses.append(avg_loss)

        return losses

    def create_augmented_data(self, spectras, tids, n_augment=1):
        """
        TODO :
        For each spectra, create n_augment augmented versions with redshift shifts.
        These spectra will have the same t_id, by default declaring them as positives.

        NB : this needs more complex implementation because redshift shifts are not trivial.
        Right now this does nothing if n_augment=1
        """
        augmented_spectras = []
        augmented_tids = []

        for spec, tid in zip(spectras, tids):
            augmented_spectras.append(spec)
            augmented_tids.append(tid)
            for _ in range(n_augment):
                aug_spec = self.augment(spec)

                augmented_spectras.append(aug_spec)
                augmented_tids.append(tid)

        return np.array(augmented_spectras), np.array(augmented_tids)

    def augment(self, spectra):
        """
        TODO : Augment the spectra with redshift shifts.
        For now, this does nothing.
        """
        return spectra

    def prepare_data(
        self,
        spectras,
        tids,
        labels,
        ratio_neg_pos=None,
        downsample=1,
        ignore_labels=[0, 1],
    ):
        """
        Prepares data for contrastive learning (SupCon).

        Args:
            spectras: array of input spectra
            tids: list/array of source IDs (used to map augmented samples)
            labels: list/array of class labels corresponding to tids
            ratio_neg_pos: float or None, number of negative pairs per positive pair (e.g., 1.0 means 1:1)
            downsample: float in (0, 1], fraction of pairs to keep
            ignore_labels: list of labels to ignore when creating pairs (e.g., [0, 1] for UNKNOWN, BAD). These will be excluded
            from the dataset in training.

        Returns:
            aug_spectra: array of augmented spectra
            aug_tids: array of augmented tids
            pairs: [N_pairs, 2] array of (i, j) index pairs
            pair_labels: [N_pairs] array of 0/1 labels (1 = positive pair)
        """
        aug_spectra_all, aug_tids_all = self.create_augmented_data(
            spectras, tids, n_augment=1
        )
        aug_tids_all = np.array(aug_tids_all)

        tid_to_label = {tid: label for tid, label in zip(tids, labels)}
        aug_labels_all = np.array([tid_to_label[tid] for tid in aug_tids_all])

        mask_ignore = np.all(aug_labels_all[:, ignore_labels] == 0, axis=1)
        aug_spectra = aug_spectra_all[mask_ignore]
        aug_tids = aug_tids_all[mask_ignore]
        aug_labels = aug_labels_all[mask_ignore]

        i_indices, j_indices = np.triu_indices(len(aug_tids), k=1)

        eq_tids = aug_tids[i_indices] == aug_tids[j_indices]
        eq_labels = np.all(aug_labels[i_indices] == aug_labels[j_indices], axis=1)

        pair_labels = (eq_tids & eq_labels).astype(int)
        pairs = np.stack([i_indices, j_indices], axis=1)

        if ratio_neg_pos is not None and np.isfinite(ratio_neg_pos):

            pos_mask = pair_labels == 1
            neg_mask = pair_labels == 0

            pos_pairs = pairs[pos_mask]
            pos_labels = pair_labels[pos_mask]

            neg_pairs = pairs[neg_mask]
            neg_labels = pair_labels[neg_mask]

            n_neg_wanted = int(ratio_neg_pos * len(pos_pairs))

            if n_neg_wanted < len(neg_pairs):
                selected_idx = self.rng.choice(
                    len(neg_pairs), n_neg_wanted, replace=False
                )
                neg_pairs = neg_pairs[selected_idx]
                neg_labels = neg_labels[selected_idx]

            pairs = np.concatenate([pos_pairs, neg_pairs], axis=0)
            pair_labels = np.concatenate([pos_labels, neg_labels], axis=0)

        if downsample < 1:
            selected_idx = self.rng.choice(
                len(pairs), int(downsample * len(pairs)), replace=False
            )
            pairs = pairs[selected_idx]
            pair_labels = pair_labels[selected_idx]

        return aug_spectra, aug_tids, pairs, pair_labels


def twin_encoder(input_shape, reg_conv=0.0, reg_fc=0, verbose=False) -> Model:
    """
    Encoder model for contrastive learning.
    """
    X_input = Input(input_shape)
    X = X_input

    nlayers = 4
    nfilters_max = 100
    filter_size = 10
    strides = 2
    for stage in range(nlayers):
        nfilters = 100
        X = Conv1D(
            nfilters,
            filter_size,
            strides=strides,
            name=f"conv_{stage+1}",
            kernel_initializer=glorot_uniform(),
            kernel_regularizer=regularizers.l2(reg_conv),
        )(X)
        X = BatchNormalization(axis=-1)(X)
        X = Activation("relu")(X)

    X = Flatten()(X)
    X = Dense(nfilters_max, activation="linear", name="fc_common")(X)
    X = BatchNormalization()(X)
    X = Activation("relu", name="fc_activation")(X)

    embeddings = Dense(256, activation=None)(X)
    redshift = Dense(1, activation="linear", name="redshift")(X)

    model = Model(inputs=X_input, outputs=[embeddings, redshift], name="Encoder")

    if verbose:
        model.summary()

    return model


def twin_encoder_v2(
    input_shape, reg_conv=1e-3, reg_fc=5e-3, dropout_rate=0.2, verbose=False
) -> Model:
    X_input = Input(input_shape)
    X = X_input

    nlayers = 4
    nfilters_max = 100
    filter_size = 10
    strides = 2
    for stage in range(nlayers):
        X = Conv1D(
            nfilters_max,
            filter_size,
            strides=strides,
            name=f"conv_{stage+1}",
            kernel_initializer=glorot_uniform(),
            kernel_regularizer=regularizers.l2(reg_conv),
        )(X)
        X = BatchNormalization(axis=-1)(X)
        X = Activation("relu")(X)

    X = Flatten()(X)
    X = Dense(nfilters_max, activation="linear", name="fc_common")(X)
    X = BatchNormalization()(X)
    X = Activation("relu", name="fc_activation")(X)

    # Task-specific branches
    # Classification branch
    cls_features = Dense(
        256, activation="relu", kernel_regularizer=regularizers.l2(reg_fc)
    )(X)
    cls_features = Dropout(dropout_rate)(cls_features)
    embeddings = Dense(256, activation=None, name="embeddings")(cls_features)

    # Redshift branch
    reg_features = Dense(
        128, activation="relu", kernel_regularizer=regularizers.l2(reg_fc)
    )(X)
    reg_features = Dropout(dropout_rate)(reg_features)
    redshift = Dense(1, activation="linear", name="redshift")(reg_features)

    model = Model(inputs=X_input, outputs=[embeddings, redshift])
    if verbose:
        model.summary()

    return model


def twin_encoder_v3(
    input_shape, reg_conv=1e-3, reg_fc=5e-3, dropout_rate=0.2, verbose=False
):
    """
    Improved twin encoder with:
    - Balanced feature capacity between branches
    - Explicit noise robustness in redshift branch
    - Better separation of classification and regression features
    """
    X_input = Input(input_shape)
    X = X_input

    # Shared backbone (encoder)
    nlayers = 4
    nfilters_max = 100
    filter_size = 10
    strides = 2
    for stage in range(nlayers):
        X = Conv1D(
            nfilters_max,
            filter_size,
            strides=strides,
            name=f"conv_{stage+1}",
            kernel_initializer=glorot_uniform(),
            kernel_regularizer=regularizers.l2(reg_conv),
        )(X)
        X = BatchNormalization(axis=-1)(X)
        X = Activation("relu")(X)

    X = Flatten()(X)
    X = Dense(nfilters_max, activation="linear", name="fc_common")(X)
    X = BatchNormalization()(X)
    
    shared_features = Activation("relu", name="fc_activation")(X)

    # ==================== Redshift Branch ==========================
    reg_features = Dense(
        256,
        activation="relu",
        kernel_regularizer=regularizers.l2(reg_fc),
        name="reg_fc1",
    )(shared_features)
    reg_features = BatchNormalization()(reg_features)
    reg_features = Dropout(dropout_rate)(reg_features)

    reg_features = Dense(
        128,
        activation="relu",
        kernel_regularizer=regularizers.l2(reg_fc),
        name="reg_fc2",
    )(reg_features)
    reg_features = Dropout(dropout_rate)(reg_features)

    redshift = Dense(1, activation="linear", name="redshift")(reg_features)

    model = Model(inputs=X_input, outputs=[embeddings, redshift])
    if verbose:
        model.summary()

    return model


def create_pairs(
    filename_truth, spectra_list, pixel_list, ratio_neg_pos=2.0, downsample=1, seed=42
):
    """
    Create pairs for contrastive learning in the case of a simulated dataset.

    Positive pairs: same template type (lbg_type), redshift can differ
    Negative pairs: everything else
    """
    genran = np.random.Generator(np.random.PCG64DXSM(seed))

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

    indices = np.arange(l_max)
    pair_indices = np.array(
        list(combinations(indices, 2))
    )  # all unique pairs (i,j) with i<j

    if downsample < 1:
        pair_indices = pair_indices[genran.random(len(pair_indices)) < downsample]

    idx1, idx2 = pair_indices[:, 0], pair_indices[:, 1]
    print(f"Total pairs generated: {len(pair_indices)}")

    same_lbg_type = lbg_type[idx1] == lbg_type[idx2]
    different_targetid = (
        targetid[idx1] != targetid[idx2]
    )  # should always be true for combinations

    pos_mask = same_lbg_type & different_targetid
    neg_mask = ~same_lbg_type

    assert not np.any(
        pos_mask & neg_mask
    ), "Overlap between positive and negative masks."

    pos_indices = pair_indices[pos_mask]
    X_pos = [[spectra_list[i], spectra_list[j]] for i, j in pos_indices]
    Y_pos = np.ones(len(X_pos), dtype=int)

    neg_indices = pair_indices[neg_mask]
    X_neg = [[spectra_list[i], spectra_list[j]] for i, j in neg_indices]
    Y_neg = np.zeros(len(X_neg), dtype=int)
    print(f"Positive pairs: {len(Y_pos)}, Negative pairs: {len(Y_neg)}")

    X_pos = np.array(X_pos)
    X_neg = np.array(X_neg)

    assert len(X_pos) > 0, "No positive pairs found."
    assert len(X_neg) > 0, "No negative pairs found."

    n_pos = len(Y_pos)
    n_neg = len(Y_neg)

    if ratio_neg_pos is not None:
        # one can tune here the number of pairs to keep
        max_samples = min(int(ratio_neg_pos * n_pos), n_neg)

        if n_pos > max_samples:
            indices = genran.choice(n_pos, max_samples, replace=False)
            X_pos = X_pos[indices]
            Y_pos = Y_pos[indices]

        if n_neg > max_samples:
            indices = genran.choice(n_neg, max_samples, replace=False)
            X_neg = X_neg[indices]
            Y_neg = Y_neg[indices]

    X_all = np.concatenate([X_pos, X_neg], axis=0)
    Y_all = np.concatenate([Y_pos, Y_neg], axis=0)

    indices = genran.permutation(len(Y_all))
    X_all = X_all[indices]
    Y_all = Y_all[indices]

    print(f"number of positive pairs = {len(Y_pos)}")
    print(f"number of negative pairs = {len(Y_neg)}")
    print(
        f"final counts: positives = {np.sum(Y_all)}, negatives = {len(Y_all) - np.sum(Y_all)}"
    )

    return X_all, Y_all


def similarity(model, x1, x2):
    z1 = model(x1)
    z2 = model(x2)
    z1_norm = tf.nn.l2_normalize(z1, axis=1)
    z2_norm = tf.nn.l2_normalize(z2, axis=1)
    return tf.reduce_sum(z1_norm * z2_norm, axis=1)


"""
    def train_contrastive_model(
        self, x, pairs, pair_labels, epochs=10, batch_size=32, learning_rate=0.001, weight_matrix=None
    ):
        ### This function is closer to InfoNCE or NT-Xent loss where we consider pairs of samples
        ### rather than the full batch as in SupCon loss.
        model = self.model
        x1 = x[pairs[:, 0]] 
        x2 = x[pairs[:, 1]]

        optimizer = Adam(learning_rate=learning_rate)
        losses = []
        n_samples = len(pair_labels)
        n_batches = n_samples // batch_size

        weight_matrix = tf.convert_to_tensor(weight_matrix, dtype=tf.float32) if weight_matrix is not None else None

        for epoch in range(epochs):
            print(f"\nEpoch {epoch+1}/{epochs}")
            epoch_losses = []

            indices = self.rng.permutation(n_samples)
            x1_shuffle = x1[indices]
            x2_shuffle = x2[indices]
            labels_shuffle = pair_labels[indices]

            with tqdm(total=n_batches, desc=f"Training") as pbar:
                for i in range(n_batches):
                    start_idx = i * batch_size
                    end_idx = start_idx + batch_size

                    batch_x1 = x1_shuffle[start_idx:end_idx]
                    batch_x2 = x2_shuffle[start_idx:end_idx]
                    batch_y = labels_shuffle[start_idx:end_idx]

                    with tf.GradientTape() as tape:
                        z1 = model(batch_x1, training=True)  # encoded spectra
                        z2 = model(batch_x2, training=True)  # encoded spectra

                        embeddings = tf.concat([z1, z2], axis=0)

                        batch_size_actual = tf.shape(z1)[0]
                        labels_z1 = tf.range(batch_size_actual)
                        labels_z2 = tf.where(
                            tf.cast(batch_y, tf.bool),
                            labels_z1,
                            labels_z1 + batch_size_actual,
                        )
                        combined_labels = tf.concat([labels_z1, labels_z2], axis=0)

                        loss = self.compute_loss(embeddings, combined_labels, weight_matrix=weight_matrix)

                    gradients = tape.gradient(loss, model.trainable_variables)
                    optimizer.apply_gradients(zip(gradients, model.trainable_variables))

                    epoch_losses.append(float(loss))
                    pbar.set_postfix({"loss": f"{float(loss):.4f}"})
                    pbar.update(1)

            avg_loss = np.mean(epoch_losses)
            losses.append(avg_loss)

        return losses
"""
