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
from tensorflow.keras import backend as K
from tensorflow.keras.losses import Huber

from tensorflow.keras.callbacks import EarlyStopping, ReduceLROnPlateau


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

    def compute_loss(self, embeddings, labels, mask_positives, weight_matrix=None):
        """Compute loss based on specified type"""
        if self.loss_type == "supcon":
            return self.supcon_loss(
                embeddings, labels, mask_positives, weight_matrix=weight_matrix
            )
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

    def supcon_loss(self, embeddings, relationships):
        """
        SupCon loss using a relationships matrix with optional weights.
        Args:
            embeddings: [B, D] normalized embeddings
            relationships: [B, B] matrix indicating pairwise relationship strengths (0=neg, 1=pos)
        Returns:
            Scalar loss.
        """
        batch_size = tf.shape(embeddings)[0]
        embeddings = tf.math.l2_normalize(embeddings, axis=1)

        sim_matrix = (
            tf.matmul(embeddings, embeddings, transpose_b=True) / self.temperature
        )

        # mask self-similarity
        self_mask = 1.0 - tf.eye(batch_size)
        sim_matrix_no_self = sim_matrix * self_mask

        exp_sim = tf.exp(sim_matrix_no_self)
        denom = tf.reduce_sum(exp_sim, axis=1, keepdims=True) + 1e-9
        log_prob = sim_matrix - tf.math.log(denom)  # [B, B]

        # apply relationships as pairwise weights
        weighted_log_prob = -log_prob * relationships

        num_positives = tf.reduce_sum(relationships, axis=1)  # [B]
        loss_per_sample = tf.reduce_sum(weighted_log_prob, axis=1) / (
            num_positives + 1e-9
        )

        # average only over samples with positives
        n_pos_mask = tf.cast(num_positives > 0, tf.float32)
        loss = tf.reduce_sum(loss_per_sample * n_pos_mask) / tf.reduce_sum(n_pos_mask)

        return loss

    def compute_relationships(self, labels, z, delta_z, sigma_z, weight_matrix=None):
        """
        Compute relationships matrix for a batch.
        Args:
            labels: [B] integer labels
            z: [B] redshift values
            delta_z: float redshift difference threshold
            weight_matrix: optional [C, C] class weights
        Returns:
            [B, B] relationships matrix
        """
        # shape: [B], dtype bool
        is_lbg = self.ingestor.which_type(labels, types=["LBG", "LBGEA", "LAE"])
        labels = tf.reshape(labels, [-1, 1])  # [B, 1]
        base_rel = tf.cast(tf.equal(labels, tf.transpose(labels)), tf.float32)

        # --- CLASS WEIGHTS --------------------------------------
        if weight_matrix is not None:
            anchor_labels = tf.squeeze(labels, axis=1)
            positive_labels = tf.squeeze(tf.transpose(labels), axis=0)
            anchor_weights = tf.gather(weight_matrix, anchor_labels)
            pairwise_weights = tf.gather(anchor_weights, positive_labels, axis=1)
            base_rel *= pairwise_weights

        # --- REDSHIFT FILTERING ----------
        if z is not None and delta_z is not None:
            # |z_i - z_j|
            z = tf.reshape(z, [-1, 1])
            dz = tf.abs(z - tf.transpose(z))  # [B, B]

            # shape: [B, B]
            is_lbg_pair = tf.cast(is_lbg[:, None] & is_lbg[None, :], tf.float32)
            redshift_mask = tf.exp(-0.5 * (dz / sigma_z) ** 2)
            # (1 - is_lbg_pair)  -> for non-LBG pairs, multiplier = 1
            # is_lbg_pair * redshift_mask -> for LBG-LBG pairs, apply redshift filter
            base_rel *= 1.0 - is_lbg_pair + is_lbg_pair * redshift_mask

        # --- REMOVE SELF-PAIRS ----------------------------------
        self_mask = 1.0 - tf.eye(tf.shape(labels)[0])
        relationships = base_rel * self_mask
        return relationships

    def supcon_loss_prev(self, embeddings, labels, weight_matrix):
        """
        Implements Equation (2) from Khosla et al. (2020): SupCon with averaging outside the log,
        optionally using a class-wise weight matrix [num_classes x num_classes] to control attraction strength.

        Args:
            embeddings: [batch_size, embedding_dim]
            relationships: [batch_size, batch_size] 0-1 array indicating weights (0 is pure negatives, 1 is positives)
        Returns:
            Scalar loss.
        """
        batch_size = tf.shape(embeddings)[0]
        embeddings = tf.math.l2_normalize(embeddings, axis=1)

        sim_matrix = (
            tf.matmul(embeddings, embeddings, transpose_b=True) / self.temperature
        )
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
            pairwise_weights = tf.gather(anchor_weights, positive_labels, axis=1)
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
        x_val=None,
        y_val=None,
        z_val=None,
        epochs=10,
        batch_size=128,
        learning_rate=0.001,
        weight_matrix=None,
        delta_z=0.1,
        sigma_z=0.05,
        alpha=1.0,
        should_predict_redshift=["LBG", "LBGEA", "LAE"],
        warmup_epochs=10,
        early_stopping_patience=5,
    ):
        """
        Trains the model using contrastive learning with redshift predictions.
        Parameters:
            x: Input features.
            y: Labels.
            z: Redshifts.
            x_val: Validation input features.
            y_val: Validation labels.
            z_val: Validation redshifts.
            epochs: Number of training epochs.
            batch_size: Batch size for training.
            learning_rate: Learning rate for the optimizer.
            weight_matrix: Weight matrix for class relationships (optional, default is None).
            delta_z: Redshift difference threshold for positive pairs (default is 0.1).
            sigma_z: Redshift standard deviation for Gaussian weighting (default is 0.05).
            alpha: Weighting factor for the redshift loss component (0 to 1) : if 1, no supcon is applied.
            should_predict_redshift: List of classes to predict redshifts for (default is all).
            warmup_epochs: Number of epochs to warm up the alpha parameter (default is 10).
            early_stopping_patience: Patience for early stopping (default is 5).
        Returns:
            losses: List of loss values per epoch (dictionary with keys 'loss', 'supcon', 'z_loss', 'val_loss').
        """
        x = x.astype(np.float32)
        y = y.astype(np.float32)
        z = z.astype(np.float32)
        if len(y.shape) > 1:
            y = tf.argmax(y, axis=1)
        if x_val is not None:
            x_val = x_val.astype(np.float32)
            y_val = y_val.astype(np.float32)
            z_val = z_val.astype(np.float32)
            if len(y_val.shape) > 1:
                y_val = tf.argmax(y_val, axis=1)

        model = self.model
        optimizer = Adam(learning_rate=learning_rate)
        losses = []

        best_val_loss = np.inf
        patience_counter = 0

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
            al = (
                alpha * ((epoch + 1) / warmup_epochs)
                if epoch < warmup_epochs
                else alpha
            )
            epoch_losses = {"loss": [], "supcon": [], "z_loss": [], "alpha": al, "val_loss": []}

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
                        batch_y = tf.cast(batch_y, tf.int32)

                        relationships = self.compute_relationships(
                            labels=batch_y,
                            z=batch_z,
                            delta_z=delta_z,
                            sigma_z=sigma_z,
                            weight_matrix=weight_matrix,
                        )
                        loss_contrastive = self.supcon_loss(embeddings, relationships)

                        if not should_predict_redshift:
                            loss_redshift = Huber(delta=delta_z)(batch_z, redshift_pred)
                        else:
                            allowed = tf.constant(
                                [
                                    spectra_types.index(s)
                                    for s in should_predict_redshift
                                ],
                                dtype=tf.int32,
                            )
                            mask = tf.reduce_any(
                                tf.equal(batch_y[:, None], allowed[None, :]), axis=1
                            )
                            m_batch_z = tf.boolean_mask(batch_z, mask)
                            m_pred_z = tf.boolean_mask(redshift_pred, mask)
                            loss_redshift = Huber(delta=delta_z)(m_batch_z, m_pred_z)

                        loss = (1 - al) * loss_contrastive + al * loss_redshift

                    gradients = tape.gradient(loss, model.trainable_variables)
                    optimizer.apply_gradients(zip(gradients, model.trainable_variables))

                    epoch_losses["loss"].append(float(loss))
                    epoch_losses["supcon"].append(float(loss_contrastive))
                    epoch_losses["z_loss"].append(float(loss_redshift))

                    pbar.set_postfix(
                        {
                            "loss": f"{float(loss):.4f}",
                            "supcon": f"{float(loss_contrastive):.4f}",
                            "z_loss": f"{float(loss_redshift):.4f}",
                        }
                    )
                    pbar.update(1)

                print(f"Epoch loss: {np.mean(epoch_losses['loss']):.4f}, " + f"Alpha: {al:.4f}")
                print(f"  SupCon loss: {np.mean(epoch_losses['supcon']):.4f}")
                print(f"  Redshift loss: {np.mean(epoch_losses['z_loss']):.4f}")

            if x_val is not None:
                kwargs = {
                    "delta_z": delta_z,
                    "sigma_z": sigma_z,
                    "weight_matrix": weight_matrix,
                    "should_predict_redshift": should_predict_redshift,
                }
                val_loss, val_supcon, val_z = self.compute_validation_loss(
                    x_val, y_val, z_val, al, kwargs
                )
                print(f"Validation loss: {val_loss:.4f}")
                print(f"  Val SupCon: {val_supcon:.4f}")
                print(f"  Val Redshift: {val_z:.4f}\n")

                if val_loss < best_val_loss:
                    best_val_loss = val_loss
                    patience_counter = 0
                else:
                    patience_counter += 1
                    if patience_counter >= early_stopping_patience:
                        print(
                            f"Early stopping triggered after {epoch+1} epochs. "
                            f"Best validation loss: {best_val_loss:.4f}"
                        )
                        break
                epoch_losses["val_loss"].append(float(val_loss))

            losses.append(epoch_losses)
        return losses


    def compute_validation_loss(self, x_val, y_val, z_val, al, kwargs):
        embeddings, redshift_pred = self.model(x_val, training=False)
        y_val = tf.cast(y_val, tf.int32)

        delta_z = kwargs.get("delta_z", 0.1)
        sigma_z = kwargs.get("sigma_z", 0.05)
        weight_matrix = kwargs.get("weight_matrix", None)
        should_predict_redshift = kwargs.get("should_predict_redshift", None)

        relationships = self.compute_relationships(
            labels=y_val,
            z=z_val,
            delta_z=delta_z,
            sigma_z=sigma_z,
            weight_matrix=weight_matrix,
        )
        val_supcon = self.supcon_loss(embeddings, relationships)

        if should_predict_redshift is None:
            val_redshift = Huber(delta=delta_z)(z_val, redshift_pred)
        else:
            allowed = tf.constant(
                [
                    self.ingestor.spectra_types.index(s)
                    for s in should_predict_redshift
                ],
                dtype=tf.int32,
            )
            mask = tf.reduce_any(tf.equal(y_val[:, None], allowed[None, :]), axis=1)
            val_redshift = Huber(delta=delta_z)(
                tf.boolean_mask(z_val, mask), tf.boolean_mask(redshift_pred, mask)
            )

        return (1 - al) * val_supcon + al * val_redshift, val_supcon, val_redshift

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
    Encoder model for contrastive learning with separate regularized branch for redshift.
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
    X = Dropout(0.4)(X)

    X_shared = X  # Used by both branches

    # ---- Contrastive Embedding Head (improved) ----
    h = Dense(512, activation="relu", name="proj_fc1")(X_shared)
    embeddings = Dense(256, activation=None, name="proj_fc2")(h)
    embeddings = Lambda(lambda x: K.l2_normalize(x, axis=1), name="embeddings")(embeddings)

    # ---- Redshift Regression Head (improved) ----
    X_redshift = Dense(
        128,
        activation="gelu",        # smoother than ReLU
        kernel_regularizer=regularizers.l2(1e-4),
        name="redshift_dense1",
    )(X_shared)

    X_redshift = Dropout(0.3)(X_redshift)

    X_redshift = Dense(
        64,
        activation="gelu",
        kernel_regularizer=regularizers.l2(1e-4),
        name="redshift_dense2",
    )(X_redshift)

    X_redshift = Dropout(0.3)(X_redshift)

    redshift = Dense(1, activation="linear", name="redshift")(X_redshift)

    model = Model(inputs=X_input, outputs=[embeddings, redshift], name="Encoder")

    if verbose:
        model.summary()

    return model


def get_callbacks(patience=15, min_delta=0.0001):
    """
    Returns callbacks for training with early stopping and learning rate reduction.

    Args:
        patience: Number of epochs to wait before stopping if no improvement
        min_delta: Minimum change to qualify as improvement
    """
    callbacks = [
        # Early stopping on validation redshift loss
        EarlyStopping(
            monitor="val_redshift_loss",
            patience=patience,
            restore_best_weights=True,
            verbose=1,
            min_delta=min_delta,
        ),
        # Reduce learning rate when validation loss plateaus
        ReduceLROnPlateau(
            monitor="val_redshift_loss",
            factor=0.5,
            patience=patience // 2,
            min_lr=1e-7,
            verbose=1,
        ),
    ]
    return callbacks


def twin_encoder_v2(
    input_shape, reg_conv=1e-3, reg_fc=5e-3, dropout_rate=0.2, verbose=False
) -> Model:
    """
    Encoder model with separate branches for embeddings and redshift.
    Redshift branch splits BEFORE embedding normalization to avoid constraining features.
    """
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

    # Redshift branch
    z = Dense(256, activation="relu")(X)
    z = Dropout(0.4)(z)
    z = Dense(128, activation="relu")(z)
    z = Dense(1, activation="linear", name="redshift")(z)
    redshift = Lambda(lambda x: x * 1.0 + 0.0, name="redshift_calib")(z)

    # Classification/embedding branch
    cls_features = Dense(
        256, activation="relu", kernel_regularizer=regularizers.l2(reg_fc)
    )(X)
    cls_features = Dropout(dropout_rate)(cls_features)
    embeddings = Dense(256, activation=None)(cls_features)
    embeddings = Lambda(lambda x: K.l2_normalize(x, axis=1), name="embeddings")(
        embeddings
    )

    model = Model(inputs=X_input, outputs=[embeddings, redshift])
    if verbose:
        model.summary()

    return model


def similarity(model, x1, x2):
    z1 = model(x1)
    z2 = model(x2)
    z1_norm = tf.nn.l2_normalize(z1, axis=1)
    z2_norm = tf.nn.l2_normalize(z2, axis=1)
    return tf.reduce_sum(z1_norm * z2_norm, axis=1)
