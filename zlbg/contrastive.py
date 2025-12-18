import tensorflow as tf
import numpy as np
import zlbg.files as zfile
import yaml
import logging

from tqdm import tqdm
from tensorflow.keras.layers import (
    Input,
    Dense,
    Activation,
    BatchNormalization,
    Flatten,
    Conv1D,
    Lambda,
    GlobalAveragePooling1D,
    GlobalMaxPooling1D,
    MaxPooling1D,
    Dropout,
    SpatialDropout1D,
)
from tensorflow.keras.models import Model
from tensorflow.keras.initializers import glorot_uniform
from tensorflow.keras import regularizers
from tensorflow.keras.optimizers import Adam
from tensorflow.keras import backend as K


class ContrastiveLearning:
    def __init__(
        self,
        model,
        ingestor: zfile.LBGIngestor,
        temperature=0.1,
        seed=123,
        logger=None,
    ):

        assert model is not None, "A model must be provided"
        self.model = model
        # this is mostly for type references and mapping labels
        self.ingestor = ingestor
        self.temperature = temperature
        self.seed = seed
        self.rng = np.random.Generator(np.random.PCG64DXSM(seed))
        self.wave = self.ingestor.wave

        if logger is None:
            self.logger = logging.getLogger(self.__class__.__name__)
            if not self.logger.handlers:
                handler = logging.StreamHandler()
                formatter = logging.Formatter(
                    "%(asctime)s - %(name)s - %(levelname)s - %(message)s"
                )
                handler.setFormatter(formatter)
                self.logger.addHandler(handler)
                self.logger.setLevel(logging.INFO)
        else:
            self.logger = logger

    def cosine_similarity_matrix(self, z):
        z = tf.math.l2_normalize(z, axis=1)
        return tf.matmul(z, z, transpose_b=True) / self.temperature

    def supcon_loss_old(self, embeddings, relationships):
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

    def supcon_loss(self, embeddings, relationships):
        """
        Weighted supervised contrastive loss.

        Args:
            embeddings: [B, D] embeddings (will be normalized)
            relationships: [B, B] non-negative weights
                        (0 = negative, >0 = positive strength)

        Returns:
            Scalar loss
        """
        B = tf.shape(embeddings)[0]
        z = tf.math.l2_normalize(embeddings, axis=1)
        sim = tf.matmul(z, z, transpose_b=True) / self.temperature

        # mask self-similarity
        mask = 1.0 - tf.eye(B)

        # numerical stability
        sim = (sim - tf.reduce_max(sim, axis=1, keepdims=True)) * mask

        # log-softmax over non-self samples
        exp_sim = tf.exp(sim)
        log_prob = sim - tf.math.log(
            tf.reduce_sum(exp_sim, axis=1, keepdims=True) + 1e-9
        )

        # apply relationship weights
        rel = relationships * mask
        rel_sum = tf.reduce_sum(rel, axis=1, keepdims=True)
        rel = rel / (rel_sum + 1e-9)

        loss_per_sample = -tf.reduce_sum(rel * log_prob, axis=1)

        # ignore anchors with no positives
        valid = tf.squeeze(rel_sum > 0)
        loss = tf.reduce_mean(tf.boolean_mask(loss_per_sample, valid))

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
        is_lbg = self.ingestor.which_type(labels, types=["LBG", "LBGEA", "LAE"])
        is_lbg = tf.cast(is_lbg, tf.bool)

        labels = tf.reshape(labels, [-1, 1])  # [B, 1]
        base_rel = tf.cast(tf.equal(labels, tf.transpose(labels)), tf.float32)

        if weight_matrix is not None:
            anchor_labels = tf.squeeze(labels, axis=1)
            positive_labels = tf.squeeze(tf.transpose(labels), axis=0)
            anchor_weights = tf.gather(weight_matrix, anchor_labels)
            pairwise_weights = tf.gather(anchor_weights, positive_labels, axis=1)
            base_rel *= pairwise_weights

        if z is not None and (delta_z is not None or sigma_z is not None):
            # |z_i - z_j|
            z = tf.reshape(z, [-1, 1])
            dz = tf.abs(z - tf.transpose(z))  # [B, B]

            # shape: [B, B]
            is_lbg_pair = tf.cast(is_lbg[:, None] & is_lbg[None, :], tf.float32)
            if sigma_z is None:
                # binary mask
                redshift_mask = tf.cast(dz < delta_z, tf.float32)
            else:
                # gaussian mask
                redshift_mask = tf.exp(-0.5 * (dz / sigma_z) ** 2)
            # (1 - is_lbg_pair)  -> for non-LBG pairs, multiplier = 1
            # is_lbg_pair * redshift_mask
            # => for LBG-like<->LBG-like pairs, apply redshift filter
            base_rel *= 1.0 - is_lbg_pair + is_lbg_pair * redshift_mask

        # removing identity relationships
        self_mask = 1.0 - tf.eye(tf.shape(labels)[0])
        relationships = base_rel * self_mask

        ## assert the relationship matrix is symmetric and square
        # assert relationships.shape[0] == relationships.shape[1], "Relationships matrix must be square"
        # diff = tf.reduce_max(tf.abs(relationships - tf.transpose(relationships)))
        # assert diff < 1e-5, f"Relationships matrix must be symmetric (max diff = {diff})"

        return relationships

    def train(
        self,
        ## training data
        x,
        y,
        z,
        ## validation data
        x_val=None,
        y_val=None,
        z_val=None,
        ## learning parameters
        epochs=10,
        batch_size=256,
        learning_rate=1e-3,
        early_stopping_patience=5,
        ## relationship parameters
        weight_matrix=None,
        delta_z=None,
        sigma_z=None,
        ## debug
        verbosity=True,
    ) -> dict:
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
            early_stopping_patience: Patience for early stopping (default is 5).
            verbosity: Verbosity level.
        Returns:
            losses: List of loss values per epoch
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
            "val_loss": [],
        }

        ## artificial model checkpointing for best validation loss
        # to fallback on the best model after early stopping
        best_weights = None
        best_val_loss = np.inf
        patience_counter = 0

        n_samples = len(x)
        n_batches = n_samples // batch_size

        weight_matrix = (
            tf.convert_to_tensor(weight_matrix, dtype=tf.float32)
            if weight_matrix is not None
            else None
        )

        if delta_z is not None and sigma_z is not None:
            raise ValueError(
                "Only None, or one of delta_z or sigma_z should be provided."
            )
        elif verbosity:
            if delta_z is not None:
                self.logger.info(
                    f"Using $\\Delta z = {delta_z}$ for redshift relationships."
                )
            elif sigma_z is not None:
                self.logger.info(
                    f"Using $\\sigma_z = {sigma_z}$ for redshift relationships."
                )
            else:
                self.logger.info("No redshift weighting will be applied.")

        for epoch in range(epochs):
            self.logger.info(f"\nEpoch {epoch+1}/{epochs}")
            epoch_losses = {
                "train_loss": [],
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
                        embeddings = model(batch_x, training=True)
                        batch_y = tf.cast(batch_y, tf.int32)

                        relationships = self.compute_relationships(
                            labels=batch_y,
                            z=batch_z,
                            delta_z=delta_z,
                            sigma_z=sigma_z,
                            weight_matrix=weight_matrix,
                        )
                        loss = self.supcon_loss(embeddings, relationships)

                    gradients = tape.gradient(loss, model.trainable_variables)
                    optimizer.apply_gradients(zip(gradients, model.trainable_variables))

                    epoch_losses["train_loss"].append(float(loss))

                    pbar.set_postfix(
                        {
                            "train_loss": f"{float(loss):.4f}",
                        }
                    )
                    pbar.update(1)

            if x_val is not None:
                kwargs = {
                    "delta_z": delta_z,
                    "sigma_z": sigma_z,
                    "weight_matrix": weight_matrix,
                    "batch_size": batch_size,
                }
                val_loss = self.compute_validation_loss(x_val, y_val, z_val, kwargs)

                if val_loss < best_val_loss:
                    best_val_loss = val_loss
                    patience_counter = 0
                    best_weights = self.model.get_weights()
                else:
                    patience_counter += 1
                    if patience_counter >= early_stopping_patience:
                        if verbosity:
                            self.logger.info(
                                f"Early stopping triggered after {epoch+1} epochs. "
                                f"Best validation loss: {best_val_loss:.4f}"
                            )
                        break
                epoch_losses["val_loss"].append(float(val_loss))

            for key in losses.keys():
                if isinstance(epoch_losses[key], list) and len(epoch_losses[key]) > 0:
                    mloss = np.mean(epoch_losses[key])
                    losses[key].append(mloss)
                elif not isinstance(epoch_losses[key], list):
                    mloss = epoch_losses[key]
                    losses[key].append(mloss)
                if verbosity:
                    self.logger.info(f"Epoch {epoch+1} {key}: {mloss:.4f}")

        if best_weights is not None:
            self.model.set_weights(best_weights)
            if verbosity:
                self.logger.info(f"Restored best model (val_loss={best_val_loss:.4f})")

        return losses

    def compute_validation_loss(self, x_val, y_val, z_val, kwargs):
        """
        Compute validation loss over batches to avoid memory issues with large validation sets.

        Args:
            x_val: Validation input features
            y_val: Validation labels
            z_val: Validation redshifts
            al: Alpha parameter for loss weighting
            kwargs: Dictionary containing delta_z, sigma_z, weight_matrix
            batch_size: Batch size for validation (default: 256)

        Returns:
            Tuple of (total_loss, supcon_loss, redshift_loss) averaged over all batches
        """
        delta_z = kwargs.get("delta_z", 0.1)
        sigma_z = kwargs.get("sigma_z", 0.05)
        weight_matrix = kwargs.get("weight_matrix", None)
        batch_size = kwargs.get("batch_size", 256)

        n_samples = len(x_val)
        n_batches = (n_samples + batch_size - 1) // batch_size  # ceil division

        val_losses = []

        permutation = self.rng.permutation(n_samples)

        x_val_shuffled = x_val[permutation]
        y_val_shuffled = y_val.numpy()[permutation]
        z_val_shuffled = z_val[permutation]

        with tqdm(total=n_batches, desc="validation") as pbar:
            for i in range(n_batches):
                start_idx = i * batch_size
                end_idx = min((i + 1) * batch_size, n_samples)

                batch_x = x_val_shuffled[start_idx:end_idx]
                batch_y = y_val_shuffled[start_idx:end_idx]
                batch_z = z_val_shuffled[start_idx:end_idx]

                embeddings = self.model(batch_x, training=False)
                batch_y = tf.cast(batch_y, tf.int32)

                relationships = self.compute_relationships(
                    labels=batch_y,
                    z=batch_z,
                    delta_z=delta_z,
                    sigma_z=sigma_z,
                    weight_matrix=weight_matrix,
                )
                val_loss = self.supcon_loss(embeddings, relationships)
                val_losses.append(float(val_loss))

                pbar.set_postfix(
                    {
                        "val_loss": f"{float(val_loss):.4f}",
                    }
                )
                pbar.update(1)

        return np.mean(val_losses)

    ## factory method to regenerate a contrastive model based on the saved config
    @staticmethod
    def from_config(config, model):
        # read yaml
        with open(config, "r") as f:
            config = yaml.safe_load(f)

        ingestor = zfile.LBGIngestor(
            l_min=config["ingestor"]["l_min"],
            l_max=config["ingestor"]["l_max"],
            dl=config["ingestor"]["dl"],
            classification=config["ingestor"]["classification"],
            random_state=config["ingestor"]["random_state"],
        )
        return ContrastiveLearning(
            model=model,
            ingestor=ingestor,
            temperature=config.get("temperature", 0.1),
            seed=config.get("seed", 123),
        )


def twin_encoder(input_shape, reg_conv=1e-3, verbosity=False) -> Model:
    """
    Encoder model for contrastive learning with separate regularized branch for redshift.
    """
    X_input = Input(input_shape)
    X = X_input

    nlayers = 4
    nfilters_max = 100
    filter_size = 10  # before: 10
    strides = 2
    for stage in range(nlayers):
        nfilters = 100
        X = Conv1D(
            nfilters,  # before: nfilters
            filter_size,
            strides=strides,
            name=f"conv_{stage+1}",
            kernel_initializer=glorot_uniform(),
            kernel_regularizer=regularizers.l2(reg_conv),
        )(X)
        X = BatchNormalization(axis=-1)(X)
        X = Activation("relu")(X)

    X = Flatten()(X)
    X = Dense(
        nfilters_max,
        activation="gelu",
        name="fc_common",
        kernel_regularizer=regularizers.l2(reg_conv),
    )(X)
    X = BatchNormalization()(X)
    X = Activation("gelu", name="fc_activation")(X)
    X = Dropout(0.3)(X)

    # h = Dense(128, activation=None, name="proj_fc1", kernel_regularizer=regularizers.l2(reg_conv))(X)
    # h = BatchNormalization()(h)
    # h = Activation("gelu")(h)

    embeddings = Dense(
        128,
        activation=None,
        name="proj_fc3",
        kernel_regularizer=regularizers.l2(reg_conv),
    )(X)
    embeddings = Lambda(lambda x: K.l2_normalize(x, axis=1), name="embeddings")(
        embeddings
    )

    model = Model(inputs=X_input, outputs=embeddings, name="Encoder")

    if verbosity:
        model.summary()

    return model


def similarity(model, x1, x2):
    z1 = model(x1)
    z2 = model(x2)
    z1_norm = tf.nn.l2_normalize(z1, axis=1)
    z2_norm = tf.nn.l2_normalize(z2, axis=1)
    return tf.reduce_sum(z1_norm * z2_norm, axis=1)
