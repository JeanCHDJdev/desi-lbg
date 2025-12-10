import tensorflow as tf
import numpy as np
import fitsio
import zlbg.files as zfile
import yaml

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

from quasarnet.models import QuasarNET, custom_loss
from quasarnet.io_lbg import (
    read_tiles_desi,
    objective,
)
from quasarnet.utils_lbg import process_preds


class ContrastiveLearning:
    def __init__(
        self,
        model,
        ingestor: zfile.LBGIngestor,
        temperature=0.1,
        seed=123,
    ):

        assert model is not None, "A model must be provided"
        self.model = model
        self.ingestor = (
            ingestor  # this is mostly for type references and mapping labels
        )
        self.temperature = temperature
        self.seed = seed
        self.rng = np.random.Generator(np.random.PCG64DXSM(seed))
        self.wave = self.ingestor.wave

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

    def train(
        self,
        x,
        y,
        z,
        x_val=None,
        y_val=None,
        z_val=None,
        epochs=10,
        batch_size=256,
        learning_rate=1e-3,
        weight_matrix=None,
        delta_z=0.1,
        sigma_z=0.03,
        alpha=1.0,
        should_predict_redshift=["LBG", "LBGEA", "LAE"],
        warmup_epochs=10,
        early_stopping_patience=5,
        verbose=True,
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
            verbose: Whether to print training progress (default is True).
        Returns:
            losses: List of loss values per epoch
            (dictionary with keys 'loss', 'supcon', 'z_loss', 'val_loss', 'val_supcon', 'val_z_loss').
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
        losses = {
            "train_loss": [],
            "train_supcon": [],
            "train_z_loss": [],
            "val_loss": [],
            "val_supcon": [],
            "val_z_loss": [],
        }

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
            epoch_losses = {
                "train_loss": [],
                "train_supcon": [],
                "train_z_loss": [],
                "val_loss": [],
                "val_supcon": [],
                "val_z_loss": [],
            }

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

                    epoch_losses["train_loss"].append(float(loss))
                    epoch_losses["train_supcon"].append(float(loss_contrastive))
                    epoch_losses["train_z_loss"].append(float(loss_redshift))

                    pbar.set_postfix(
                        {
                            "train_loss": f"{float(loss):.4f}",
                            "train_supcon": f"{float(loss_contrastive):.4f}",
                            "train_z_loss": f"{float(loss_redshift):.4f}",
                        }
                    )
                    pbar.update(1)

            if x_val is not None:
                kwargs = {
                    "delta_z": delta_z,
                    "sigma_z": sigma_z,
                    "weight_matrix": weight_matrix,
                    "should_predict_redshift": should_predict_redshift,
                    "batch_size": batch_size,
                }
                val_loss, val_supcon, val_z = self.compute_validation_loss(
                    x_val, y_val, z_val, al, kwargs
                )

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
                epoch_losses["val_supcon"].append(float(val_supcon))
                epoch_losses["val_z_loss"].append(float(val_z))

            for key in losses.keys():
                if isinstance(epoch_losses[key], list) and len(epoch_losses[key]) > 0:
                    mloss = np.mean(epoch_losses[key])
                    losses[key].append(mloss)
                elif not isinstance(epoch_losses[key], list):
                    mloss = epoch_losses[key]
                    losses[key].append(mloss)
                if verbose:
                    print(f"Epoch {epoch+1} {key}: {mloss:.4f}")

        return losses

    def compute_validation_loss(self, x_val, y_val, z_val, al, kwargs, batch_size=256):
        """
        Compute validation loss over batches to avoid memory issues with large validation sets.
        
        Args:
            x_val: Validation input features
            y_val: Validation labels
            z_val: Validation redshifts
            al: Alpha parameter for loss weighting
            kwargs: Dictionary containing delta_z, sigma_z, weight_matrix, should_predict_redshift
            batch_size: Batch size for validation (default: 256)
        
        Returns:
            Tuple of (total_loss, supcon_loss, redshift_loss) averaged over all batches
        """
        delta_z = kwargs.get("delta_z", 0.1)
        sigma_z = kwargs.get("sigma_z", 0.05)
        weight_matrix = kwargs.get("weight_matrix", None)
        should_predict_redshift = kwargs.get("should_predict_redshift", None)
        
        n_samples = len(x_val)
        n_batches = (n_samples + batch_size - 1) // batch_size  # ceil division
        
        val_losses = []
        val_supcon_losses = []
        val_redshift_losses = []
        
        with tqdm(total=n_batches, desc="Validation") as pbar:
            for i in range(n_batches):
                start_idx = i * batch_size
                end_idx = min((i + 1) * batch_size, n_samples)
                
                batch_x = x_val[start_idx:end_idx]
                batch_y = y_val[start_idx:end_idx]
                batch_z = z_val[start_idx:end_idx]
                
                embeddings, redshift_pred = self.model(batch_x, training=False)
                batch_y = tf.cast(batch_y, tf.int32)
                
                relationships = self.compute_relationships(
                    labels=batch_y,
                    z=batch_z,
                    delta_z=delta_z,
                    sigma_z=sigma_z,
                    weight_matrix=weight_matrix,
                )
                val_supcon = self.supcon_loss(embeddings, relationships)
                
                if should_predict_redshift is None:
                    val_redshift = Huber(delta=delta_z)(batch_z, redshift_pred)
                else:
                    allowed = tf.constant(
                        [self.ingestor.spectra_types.index(s) for s in should_predict_redshift],
                        dtype=tf.int32,
                    )
                    mask = tf.reduce_any(tf.equal(batch_y[:, None], allowed[None, :]), axis=1)
                    m_batch_z = tf.boolean_mask(batch_z, mask)
                    m_pred_z = tf.boolean_mask(redshift_pred, mask)
                    val_redshift = Huber(delta=delta_z)(m_batch_z, m_pred_z)
                
                val_loss = (1 - al) * val_supcon + al * val_redshift
                
                val_losses.append(float(val_loss))
                val_supcon_losses.append(float(val_supcon))
                val_redshift_losses.append(float(val_redshift))
                
                pbar.set_postfix(
                    {
                        "val_loss": f"{float(val_loss):.4f}",
                        "val_supcon": f"{float(val_supcon):.4f}",
                        "val_z_loss": f"{float(val_redshift):.4f}",
                    }
                )
                pbar.update(1)

        return (
            np.mean(val_losses),
            np.mean(val_supcon_losses),
            np.mean(val_redshift_losses)
        )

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

    ## factory method to regenerate a contrastive model based on the saved config
    @staticmethod
    def from_config(config, model):
        #read yaml
        with open(config, "r") as f:
            config = yaml.safe_load(f)
        
        ingestor = zfile.LBGIngestor(
            l_min=config['ingestor']['l_min'],
            l_max=config['ingestor']['l_max'],
            dl=config['ingestor']['dl'],
            classification=config['ingestor']['classification'],
            random_state=config['ingestor']['random_state'],
        )
        return ContrastiveLearning(
            model=model,
            ingestor=ingestor,
            temperature=config.get("temperature", 0.1),
            seed=config.get("seed", 123),
        )


def twin_encoder(input_shape, reg_conv=2e-4, verbose=False) -> Model:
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
    X = Activation("gelu", name="fc_activation")(X)

    h = Dense(256, activation=None, name="proj_fc1")(X)
    h = BatchNormalization()(h)
    h = Activation("gelu")(h)

    embeddings = Dense(128, activation=None, name="proj_fc3")(h)
    embeddings = Lambda(lambda x: K.l2_normalize(x, axis=1), name="embeddings")(embeddings)

    redshift = Dense(
        64,
        activation="gelu",
        kernel_regularizer=regularizers.l2(1e-4),
        name="redshift_dense2",
    )(X)

    redshift = Dropout(0.3)(redshift)
    redshift = Dense(1, activation="linear", name="redshift")(redshift)

    model = Model(inputs=X_input, outputs=[embeddings, redshift], name="Encoder")

    if verbose:
        model.summary()

    return model

    outputs = []
    X_box = []
    for i in range(nlines):
        X_box_aux = Dense(boxes, activation='sigmoid', 
                name='fc_box_{}'.format(i), 
                kernel_initializer=glorot_uniform())(X)
        X_offset_aux = Dense(boxes, activation='sigmoid',
        #X_offset_aux = Dense(boxes, activation='linear',
                name='fc_offset_{}'.format(i), 
                kernel_initializer=glorot_uniform())(X)
        ## rescale the offsets to output between -0.1 and 1.1
        X_offset_aux = Lambda(lambda x:-0.1+1.2*x)(X_offset_aux)
        X_box_aux = concatenate([X_box_aux, X_offset_aux], 
                name="conc_box_{}".format(i))
        X_box.append(X_box_aux)
    
    for b in X_box:
        outputs.append(b)

    model = Model(inputs=X_input, outputs=outputs, name='QuasarNET')

def qnet_loss(y_true, y_pred):
    """
    Adapted from QuasarNET
    """

    assert y_pred.shape[1] % 2 == 0

    nboxes = y_pred.get_shape().as_list()[1] // 2

    N1 = tf.math.reduce_sum(y_true[..., 0:nboxes], axis=1) + K.epsilon()
    N2 = tf.math.reduce_sum((1 - y_true[..., 0:nboxes]), axis=1) + K.epsilon()
    loss_class = (
        -tf.math.reduce_sum(
            y_true[..., 0:nboxes]
            * tf.math.log(K.clip(y_pred[..., 0:nboxes], K.epsilon(), 1 - K.epsilon())),
            axis=1,
        )
        / N1
    )
    loss_class -= (
        tf.math.reduce_sum(
            (1 - y_true[..., 0:nboxes])
            * tf.math.log(
                K.clip(1 - y_pred[..., 0:nboxes], K.epsilon(), 1 - K.epsilon())
            ),
            axis=1,
        )
        / N2
    )

    offset_true = y_true[..., nboxes:]

    offset_pred = y_pred[..., nboxes:]
    doffset = tf.math.subtract(offset_true, offset_pred)
    loss_offset = (
        tf.math.reduce_sum(y_true[..., 0:nboxes] * tf.math.square(doffset), axis=1) / N1
    )

    return tf.math.add(loss_class, loss_offset)


def similarity(model, x1, x2):
    z1 = model(x1)
    z2 = model(x2)
    z1_norm = tf.nn.l2_normalize(z1, axis=1)
    z2_norm = tf.nn.l2_normalize(z2, axis=1)
    return tf.reduce_sum(z1_norm * z2_norm, axis=1)

"""
    def train_lines(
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
        alpha=0.98,
        should_predict_redshift=["LBG", "LBGEA", "LAE"],
        warmup_epochs=10,
        early_stopping_patience=5,
    ):
        # convert inputs to float32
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
            epoch_losses = {
                "loss": [],
                "supcon": [],
                "z_loss": [],
                "alpha": al,
                "val_loss": [],
            }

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

                print(
                    f"Epoch loss: {np.mean(epoch_losses['loss']):.4f}, "
                    + f"Alpha: {al:.4f}"
                )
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
"""