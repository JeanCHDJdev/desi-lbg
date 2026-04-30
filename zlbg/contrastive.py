import tensorflow as tf
import numpy as np
import yaml
import logging

from pathlib import Path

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

import zlbg.ingestor as zing
from zlbg.characteristics import plot_epoch_diagnostics


class ContrastiveLearning:
    def __init__(
        self,
        model,
        ingestor: zing.LBGIngestor,
        temperature,
        seed,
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

    @staticmethod
    def _relationship_stats(relationships) -> dict:
        """Per-batch diagnostics on the relationship matrix.

        Useful for diagnosing val-loss instability driven by batch composition.

        Returns
        -------
        dict with keys:
            valid_frac : float
                Fraction of anchors that have at least one positive in the batch.
                Anchors with no positives are dropped from the SupCon loss, so a
                low / fluctuating value directly induces loss noise.
            mean_pos_count : float
                Mean number of positives per valid anchor (count of strictly
                positive entries in the row, excluding the diagonal).
            mean_pos_weight : float
                Mean sum of soft positive weights per valid anchor (relevant
                when ``sigma_z`` or ``weight_matrix`` produce non-binary rels).
        """
        batch_size = tf.shape(relationships)[0]
        mask = 1.0 - tf.eye(batch_size)
        rel = relationships * mask

        pos_count = tf.reduce_sum(tf.cast(rel > 0, tf.float32), axis=1)
        pos_weight = tf.reduce_sum(rel, axis=1)
        valid = pos_weight > 0

        valid_frac = tf.reduce_mean(tf.cast(valid, tf.float32))
        n_valid = tf.reduce_sum(tf.cast(valid, tf.float32))
        safe_n = tf.maximum(n_valid, 1.0)
        mean_pos_count = tf.reduce_sum(tf.where(valid, pos_count, 0.0)) / safe_n
        mean_pos_weight = tf.reduce_sum(tf.where(valid, pos_weight, 0.0)) / safe_n

        return {
            "valid_frac": float(valid_frac),
            "mean_pos_count": float(mean_pos_count),
            "mean_pos_weight": float(mean_pos_weight),
        }

    @staticmethod
    def _alignment_uniformity(embeddings, relationships, t: float = 2.0):
        """Wang & Isola (2020) alignment / uniformity diagnostics.

        Both metrics assume L2-normalized embeddings (true here -- the encoder
        applies a final ``L2Normalize`` layer).

        - alignment = E_pos ||z_i - z_j||^2 averaged over positive pairs
          (off-diagonal, ``relationships > 0``). Lower is better (positives
          cluster).
        - uniformity = log E_all exp(-t * ||z_i - z_j||^2) over all
          off-diagonal pairs. Lower is better (embeddings spread on the
          sphere). Standard ``t = 2``.

        Returns
        -------
        (alignment, uniformity) : tuple[float, float]
            NaN for alignment if no positive pairs are present in the batch.
        """
        emb = embeddings.numpy() if hasattr(embeddings, "numpy") else np.asarray(embeddings)
        rel = relationships.numpy() if hasattr(relationships, "numpy") else np.asarray(relationships)
        n = emb.shape[0]
        if n < 2:
            return float("nan"), float("nan")
        # Embeddings are L2-normalized -> ||a-b||^2 = 2 - 2 a.b
        sq_dists = np.maximum(2.0 - 2.0 * (emb @ emb.T), 0.0)
        eye = np.eye(n, dtype=bool)
        pos_mask = (rel > 0) & ~eye
        alignment = (
            float(np.mean(sq_dists[pos_mask])) if pos_mask.any() else float("nan")
        )
        off_diag = ~eye
        uniformity = float(np.log(np.mean(np.exp(-t * sq_dists[off_diag]))))
        return alignment, uniformity

    def supcon_loss(self, embeddings, relationships):
        """
        Weighted supervised contrastive loss.

        Implementation notes:
        - The diagonal of the similarity matrix is masked to ``-inf`` so it
          contributes zero to ``logsumexp`` (otherwise ``exp(0)=1`` leaks
          into the denominator after a multiplicative mask).
        - We use ``tf.reduce_logsumexp`` for numerical stability instead of
          ``log(sum(exp(.)))``.

        Args:
            embeddings: [B, D] embeddings
            relationships: [B, B] non-negative weights

        Returns:
            Scalar loss
        """
        batch_size = tf.shape(embeddings)[0]
        z = tf.math.l2_normalize(embeddings, axis=1)
        sim = tf.matmul(z, z, transpose_b=True) / self.temperature

        diag_mask = tf.eye(batch_size, dtype=tf.bool)
        neg_inf = tf.fill(tf.shape(sim), tf.cast(-1e9, sim.dtype))
        # exclude self-similarity from logits entirely
        logits = tf.where(diag_mask, neg_inf, sim)

        log_denom = tf.reduce_logsumexp(logits, axis=1, keepdims=True)
        log_prob = logits - log_denom  # diagonal entries -> -inf, killed by rel

        off_diag = 1.0 - tf.cast(diag_mask, sim.dtype)
        rel = relationships * off_diag
        rel_sum = tf.reduce_sum(rel, axis=1, keepdims=True)
        reln = rel / (rel_sum + 1e-10)

        # rel is 0 on the diagonal so the -inf log_prob is masked out.
        loss_per_sample = -tf.reduce_sum(reln * log_prob, axis=1)
        valid = tf.squeeze(rel_sum > 0, axis=1)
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

    def _build_balanced_pools(
        self, y: np.ndarray, z: np.ndarray, n_zbins: int
    ) -> list[np.ndarray]:
        """Group sample indices into (class, z-bin) cells.

        Non-LBG-like classes are kept as single-cell pools (no z-binning) since
        their redshift distributions are unrelated to the contrastive signal.

        Returns
        -------
        list[np.ndarray]
            One array of indices per non-empty cell. Pools are flattened in a
            stable, deterministic order.
        """
        labels = np.argmax(y, axis=1) if y.ndim > 1 else y.astype(int)
        is_lbg = self.ingestor.which_type(labels, types=["LBG", "LBGEA", "LAE"])
        is_lbg = np.asarray(is_lbg).astype(bool)

        z_arr = np.asarray(z, dtype=float)
        # Build z-bins from LBG-like rows only -- contaminants don't have a
        # meaningful redshift in the same range and would skew quantiles.
        if np.any(is_lbg):
            z_lbg = z_arr[is_lbg]
            edges = np.quantile(z_lbg, np.linspace(0.0, 1.0, n_zbins + 1))
            edges[0] = -np.inf
            edges[-1] = np.inf
        else:
            edges = np.array([-np.inf, np.inf])

        pools: list[np.ndarray] = []
        for cls in np.unique(labels):
            cls_mask = labels == cls
            if not is_lbg[cls_mask].any():
                # contaminant class -> single pool
                idx = np.flatnonzero(cls_mask)
                if idx.size > 0:
                    pools.append(idx)
                continue
            # LBG-like class -> one pool per z-bin
            for b in range(len(edges) - 1):
                mask = cls_mask & (z_arr >= edges[b]) & (z_arr < edges[b + 1])
                idx = np.flatnonzero(mask)
                if idx.size > 0:
                    pools.append(idx)
        return pools

    def _iter_balanced_batches(
        self,
        pools: list[np.ndarray],
        batch_size: int,
        n_batches: int,
    ):
        """Yield batches drawing roughly equally from each (class, z-bin) pool.

        Each pool contributes ``batch_size // len(pools)`` indices per batch
        (with replacement when the pool is smaller than that quota); the
        remainder is filled by sampling pools uniformly.
        """
        n_pools = len(pools)
        per_pool = max(1, batch_size // n_pools)
        for _ in range(n_batches):
            chunks = []
            for pool in pools:
                replace = pool.size < per_pool
                chunks.append(self.rng.choice(pool, size=per_pool, replace=replace))
            batch = np.concatenate(chunks)
            if batch.size > batch_size:
                batch = self.rng.choice(batch, size=batch_size, replace=False)
            elif batch.size < batch_size:
                fill = self.rng.integers(0, n_pools, size=batch_size - batch.size)
                extras = np.concatenate(
                    [self.rng.choice(pools[k], size=1) for k in fill]
                )
                batch = np.concatenate([batch, extras])
            self.rng.shuffle(batch)
            yield batch

    def train(
        self,
        ## training data
        x,
        y,
        z,
        ## validation data
        x_val,
        y_val,
        z_val,
        ## learning parameters
        epochs,
        batch_size,
        learning_rate,
        early_stopping_patience,
        ## relationship parameters
        weight_matrix,
        delta_z,
        sigma_z,
        ## sampling
        balanced_batches=False,
        balanced_n_zbins=8,
        ## debug
        verbosity=True,
        diagnostics_dir=None,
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
        n_samples = len(x)
        n_batches = n_samples // batch_size

        base_lr = float(learning_rate)

        # hardcoded warmup
        WARMUP_EPOCHS = 3
        warmup_steps = WARMUP_EPOCHS * n_batches
        if verbosity:
            self.logger.info(
                "LR: linear warmup 0 -> %.2e over %d epochs (%d steps), "
                "then constant (clipnorm=1.0)",
                base_lr, WARMUP_EPOCHS, warmup_steps,
            )
        optimizer = Adam(learning_rate=0.0, clipnorm=1.0)
        global_step = 0
        losses = {
            "train_loss": [],
            "val_loss": [],
            "train_valid_frac": [],
            "train_mean_pos_count": [],
            "train_mean_pos_weight": [],
            "train_alignment": [],
            "train_uniformity": [],
            "val_valid_frac": [],
            "val_mean_pos_count": [],
            "val_mean_pos_weight": [],
            "val_alignment": [],
            "val_uniformity": [],
        }

        ## artificial model checkpointing for best validation loss
        # to fallback on the best model after early stopping
        best_weights = None
        best_val_loss = np.inf
        patience_counter = 0

        weight_matrix = (
            tf.convert_to_tensor(weight_matrix, dtype=tf.float32)
            if weight_matrix is not None
            else None
        )
        if weight_matrix is not None:
            wm_np = weight_matrix.numpy()
            assert wm_np.ndim == 2 and wm_np.shape[0] == wm_np.shape[1], (
                f"weight_matrix must be a square 2D array, got shape {wm_np.shape}"
            )
            sym_diff = float(np.max(np.abs(wm_np - wm_np.T)))
            assert sym_diff < 1e-6, (
                f"weight_matrix must be symmetric (max |W - W.T| = {sym_diff:.2e})"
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

        # Pre-compute per-class / per-(class, z-bin) index pools used by the
        # optional class+z-bin balanced sampler.
        y_np = y.numpy() if hasattr(y, "numpy") else np.asarray(y)
        z_np = z if isinstance(z, np.ndarray) else np.asarray(z)
        balanced_pools = None
        if balanced_batches:
            balanced_pools = self._build_balanced_pools(
                y_np, z_np, n_zbins=balanced_n_zbins
            )
            if verbosity:
                self.logger.info(
                    "Class+z-bin balanced sampler enabled (n_zbins=%d, %d non-empty cells)",
                    balanced_n_zbins,
                    len(balanced_pools),
                )

        for epoch in range(epochs):
            epoch_losses = {
                "train_loss": [],
                "val_loss": [],
                "train_valid_frac": [],
                "train_mean_pos_count": [],
                "train_mean_pos_weight": [],
                "train_alignment": [],
                "train_uniformity": [],
                "val_valid_frac": [],
                "val_mean_pos_count": [],
                "val_mean_pos_weight": [],
                "val_alignment": [],
                "val_uniformity": [],
            }

            if balanced_batches:
                # Each batch is built by drawing roughly ``batch_size /
                # n_pools`` indices from each (class, z-bin) cell with
                # replacement -- guarantees roughly flat (class, z-bin)
                # coverage *per batch*, which stabilises ``valid_frac`` and
                # ``mean_pos_count`` across batches.
                batch_index_iter = self._iter_balanced_batches(
                    pools=balanced_pools,
                    batch_size=batch_size,
                    n_batches=n_batches,
                )
                x_shuffle = x
                y_shuffle = y_np
                z_shuffle = z_np
            else:
                indices = self.rng.permutation(n_samples)
                x_shuffle = x[indices]
                y_shuffle = y_np[indices]
                z_shuffle = z_np[indices]
                batch_index_iter = None

            last_train_batch = None
            with tqdm(total=n_batches, desc="Training") as pbar:
                for i in range(n_batches):
                    if batch_index_iter is not None:
                        idx = next(batch_index_iter)
                        batch_x = x_shuffle[idx]
                        batch_y = y_shuffle[idx]
                        batch_z = z_shuffle[idx]
                    else:
                        start_idx = i * batch_size
                        end_idx = (i + 1) * batch_size
                        batch_x = x_shuffle[start_idx:end_idx]
                        batch_y = y_shuffle[start_idx:end_idx]
                        batch_z = z_shuffle[start_idx:end_idx]

                    with tf.GradientTape() as tape:
                        # Encoder returns a single tensor (the projection /
                        # embeddings). The 'representation' (pre-projection)
                        # is exposed through ``get_representation_model`` for
                        # downstream tasks but is not used by the SupCon loss.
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

                    # Apply warmup LR schedule before stepping.
                    if global_step < warmup_steps:
                        lr_now = base_lr * float(global_step + 1) / float(warmup_steps)
                        optimizer.learning_rate.assign(lr_now)
                    elif global_step == warmup_steps:
                        optimizer.learning_rate.assign(base_lr)

                    gradients = tape.gradient(loss, model.trainable_variables)
                    optimizer.apply_gradients(zip(gradients, model.trainable_variables))
                    global_step += 1

                    epoch_losses["train_loss"].append(float(loss))

                    stats = self._relationship_stats(relationships)
                    epoch_losses["train_valid_frac"].append(stats["valid_frac"])
                    epoch_losses["train_mean_pos_count"].append(stats["mean_pos_count"])
                    epoch_losses["train_mean_pos_weight"].append(stats["mean_pos_weight"])

                    align, unif = self._alignment_uniformity(embeddings, relationships)
                    epoch_losses["train_alignment"].append(align)
                    epoch_losses["train_uniformity"].append(unif)

                    is_lbg_b = self.ingestor.which_type(
                        batch_y, types=["LBG", "LBGEA", "LAE"]
                    )
                    last_train_batch = {
                        "embeddings": embeddings.numpy(),
                        "relationships": relationships.numpy(),
                        "is_lbg": np.asarray(is_lbg_b).astype(bool),
                        "labels": np.asarray(batch_y).astype(int),
                        "z": np.asarray(batch_z, dtype=float),
                        "class_names": list(self.ingestor.spectra_types),
                    }

                    pbar.set_postfix(
                        {
                            "train_loss": f"{float(loss):.4f}",
                            "valid": f"{stats['valid_frac']:.2f}",
                            "n_pos": f"{stats['mean_pos_count']:.1f}",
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
                val_stats = self.compute_validation_loss(x_val, y_val, z_val, kwargs)
                val_loss = val_stats["val_loss"]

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
                epoch_losses["val_valid_frac"].append(val_stats["valid_frac"])
                epoch_losses["val_mean_pos_count"].append(val_stats["mean_pos_count"])
                epoch_losses["val_mean_pos_weight"].append(val_stats["mean_pos_weight"])
                epoch_losses["val_alignment"].append(val_stats["alignment"])
                epoch_losses["val_uniformity"].append(val_stats["uniformity"])

            for key in losses.keys():
                if isinstance(epoch_losses[key], list) and len(epoch_losses[key]) > 0:
                    mloss = np.mean(epoch_losses[key])
                    losses[key].append(mloss)
                elif not isinstance(epoch_losses[key], list):
                    mloss = epoch_losses[key]
                    losses[key].append(mloss)

            if verbosity:
                tr = losses["train_loss"][-1] if losses["train_loss"] else float("nan")
                vl = losses["val_loss"][-1] if losses["val_loss"] else float("nan")
                self.logger.info(
                    f"Epoch {epoch+1}/{epochs} | train={tr:.4f} val={vl:.4f}"
                )

            if diagnostics_dir is not None and last_train_batch is not None:
                fig_path = Path(diagnostics_dir) / f"epoch_{epoch+1:03d}.png"
                try:
                    plot_epoch_diagnostics(
                        save_path=fig_path,
                        epoch=epoch + 1,
                        train_batch=last_train_batch,
                        val_batch=(
                            val_stats["last_batch"]
                            if x_val is not None and "last_batch" in val_stats
                            else None
                        ),
                    )
                except Exception as exc:  # noqa: BLE001
                    self.logger.warning("Failed to save epoch diagnostics: %s", exc)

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
            kwargs: Dictionary containing delta_z, sigma_z, weight_matrix, batch_size

        Returns:
            dict with keys ``val_loss``, ``valid_frac``, ``mean_pos_count``,
            ``mean_pos_weight`` (each averaged over validation batches).
        """
        delta_z = kwargs.get("delta_z", 0.1)
        sigma_z = kwargs.get("sigma_z", 0.05)
        weight_matrix = kwargs.get("weight_matrix", None)
        batch_size = kwargs.get("batch_size", 256)

        n_samples = len(x_val)
        n_batches = (n_samples + batch_size - 1) // batch_size  # ceil division

        val_losses = []
        n_valids = []
        valid_fracs = []
        pos_counts = []
        pos_weights = []
        alignments = []
        uniformities = []

        # Use a fixed permutation across epochs so val_loss measures only the
        # change in model weights, not random changes in batch composition.
        val_perm_rng = np.random.Generator(np.random.PCG64DXSM(self.seed))
        permutation = val_perm_rng.permutation(n_samples)

        x_val_shuffled = x_val[permutation]
        y_val_shuffled = y_val.numpy()[permutation]
        z_val_shuffled = z_val[permutation]

        last_val_batch = None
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

                stats = self._relationship_stats(relationships)
                # Number of valid anchors (those with >=1 positive) in this batch.
                # Used to weight val_loss across batches so the (smaller) last
                # batch doesn't get the same weight as a full one.
                batch_n = int(end_idx - start_idx)
                n_valids.append(stats["valid_frac"] * batch_n)
                valid_fracs.append(stats["valid_frac"])
                pos_counts.append(stats["mean_pos_count"])
                pos_weights.append(stats["mean_pos_weight"])

                align, unif = self._alignment_uniformity(embeddings, relationships)
                alignments.append(align)
                uniformities.append(unif)

                is_lbg_b = self.ingestor.which_type(
                    batch_y, types=["LBG", "LBGEA", "LAE"]
                )
                last_val_batch = {
                    "embeddings": embeddings.numpy(),
                    "relationships": relationships.numpy(),
                    "is_lbg": np.asarray(is_lbg_b).astype(bool),
                    "labels": np.asarray(batch_y).astype(int),
                    "z": np.asarray(batch_z, dtype=float),
                    "class_names": list(self.ingestor.spectra_types),
                }

                pbar.set_postfix(
                    {
                        "val_loss": f"{float(val_loss):.4f}",
                        "valid": f"{stats['valid_frac']:.2f}",
                        "n_pos": f"{stats['mean_pos_count']:.1f}",
                    }
                )
                pbar.update(1)

        total_valid = float(np.sum(n_valids))
        if total_valid > 0:
            weighted_val_loss = float(
                np.sum(np.asarray(val_losses) * np.asarray(n_valids)) / total_valid
            )
        else:
            weighted_val_loss = float(np.mean(val_losses))

        return {
            "val_loss": weighted_val_loss,
            "valid_frac": float(np.mean(valid_fracs)),
            "mean_pos_count": float(np.mean(pos_counts)),
            "mean_pos_weight": float(np.mean(pos_weights)),
            "alignment": float(np.nanmean(alignments)) if len(alignments) else float("nan"),
            "uniformity": float(np.mean(uniformities)) if len(uniformities) else float("nan"),
            "last_batch": last_val_batch,
        }

    ## factory method to regenerate a contrastive model based on the saved config
    @staticmethod
    def from_config(config, model):
        # read yaml
        with open(config, "r") as f:
            config = yaml.safe_load(f)

        zlbg_config = config.get("zlbg", {})

        ingestor = zing.LBGIngestor(
            l_min=config["ingestor"]["l_min"],
            l_max=config["ingestor"]["l_max"],
            dl=config["ingestor"]["dl"],
            classification=config["ingestor"]["classification"],
            random_state=config["ingestor"]["random_state"],
        )
        return ContrastiveLearning(
            model=model,
            ingestor=ingestor,
            temperature=config.get("temperature", zlbg_config.get("temperature", 0.1)),
            seed=config.get("seed", zlbg_config.get("seed", 123)),
        )

def backbone(input_shape, reg_conv=0, verbosity=False) -> Model:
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
    X = Dense(
        nfilters_max,
        activation="linear",
        name="fc_common",
    )(X)
    X = BatchNormalization()(X)
    X = Activation("relu", name="fc_activation")(X)
    return X_input, X

def twin_encoder(input_shape, reg_conv=0, proj_dim=64, verbosity=False) -> Model:
    """
    Encoder model for contrastive learning.

    The body of the network (``backbone``) ends in a layer named
    ``fc_activation`` whose output is the *representation* used downstream
    (kNN regressor, classifier head). On top of it sits a 2-layer MLP
    *projection head* whose L2-normalized output is the model's main output
    -- this is what the SupCon loss operates on.

    To get the pre-projection representation from a built encoder, use
    :func:`get_representation_model`.

    Parameters
    ----------
    input_shape : tuple
        Spectral input shape, e.g. ``(nbins, 1)``.
    reg_conv : float
        L2 regularisation strength on conv / dense kernels.
    proj_dim : int
        Output dimensionality of the projection head (the SupCon embedding).
    """
    X_input, h = backbone(input_shape, reg_conv=reg_conv, verbosity=verbosity)
    # h is the representation (post-BN, post-ReLU) and is named
    # ``fc_activation`` inside ``backbone``. Used for downstream linear/MLP
    # probes and the kNN regressor.

    # 2-layer MLP projection head used only for the contrastive loss.
    z = Dense(
        h.shape[-1],
        activation=None,
        name="proj_fc1",
        kernel_regularizer=regularizers.l2(reg_conv),
    )(h)
    z = BatchNormalization(name="proj_bn")(z)
    z = Activation("relu", name="proj_relu")(z)
    z = Dense(
        proj_dim,
        activation=None,
        name="proj_fc2",
        kernel_regularizer=regularizers.l2(reg_conv),
    )(z)
    embeddings = Lambda(
        lambda t: tf.math.l2_normalize(t, axis=1), name="embeddings"
    )(z)

    model = Model(inputs=X_input, outputs=embeddings, name="Encoder")

    if verbosity:
        model.summary()

    return model


def get_representation_model(encoder: Model) -> Model:
    """Return a sub-model of ``encoder`` that outputs the representation.

    The representation is the activation of the ``fc_activation`` layer
    (post-BN, post-ReLU output of the backbone, before the projection head).
    Use this for downstream classifiers / kNN: it has more information than
    the L2-normalized projection (SimCLR/SupCon-style decoupling).
    """
    repr_layer = encoder.get_layer("fc_activation")
    return Model(inputs=encoder.inputs, outputs=repr_layer.output, name="Representation")

def similarity(model, x1, x2):
    z1 = model(x1)
    z2 = model(x2)
    z1_norm = tf.nn.l2_normalize(z1, axis=1)
    z2_norm = tf.nn.l2_normalize(z2, axis=1)
    return tf.reduce_sum(z1_norm * z2_norm, axis=1)
