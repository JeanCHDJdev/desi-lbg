import tensorflow as tf
import numpy as np
import fitsio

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


class ContrastiveLearning:
    def __init__(self, temperature=0.1, loss_type="supcon"):
        self.temperature = temperature
        self.loss_type = loss_type

    def compute_loss(self, embeddings, labels):
        """Compute loss based on specified type"""
        if self.loss_type == "supcon":
            return self.supcon_loss(embeddings, labels)
        elif self.loss_type == "infonce":
            return self.infonce_loss(embeddings, labels)
        else:
            raise ValueError(f"Unknown loss type: {self.loss_type}")

    def cosine_similarity(self, z1, z2):
        """Compute cosine similarity between normalized embeddings"""
        z1_norm = tf.nn.l2_normalize(z1, axis=1)
        z2_norm = tf.nn.l2_normalize(z2, axis=1)
        return tf.reduce_sum(z1_norm * z2_norm, axis=1) / self.temperature

    def supcon_loss(self, embeddings, labels):
        """
        supcon loss contrastive loss for batch of embeddings
        embeddings: [batch_size, embedding_dim]
        labels: [batch_size] - same label means positive pair
        """
        batch_size = tf.shape(embeddings)[0]
        embeddings = tf.nn.l2_normalize(embeddings, axis=1)
        similarity_matrix = (
            tf.matmul(embeddings, embeddings, transpose_b=True) / self.temperature
        )

        labels = tf.reshape(labels, [-1, 1])
        mask_pos = tf.equal(labels, tf.transpose(labels))
        mask_pos = tf.cast(mask_pos, tf.float32)

        extra_diag = 1 - tf.eye(batch_size)
        mask_pos = mask_pos * extra_diag

        exp_sim = tf.exp(similarity_matrix) * extra_diag
        pos_sim = tf.exp(similarity_matrix) * mask_pos

        pos_sum = tf.reduce_sum(pos_sim, axis=1)
        total_sum = tf.reduce_sum(exp_sim, axis=1)
        pos_sum = tf.maximum(pos_sum, 1e-8)
        total_sum = tf.maximum(total_sum, 1e-8)

        loss = -tf.math.log(pos_sum / total_sum)
        has_positive = tf.reduce_sum(mask_pos, axis=1) > 0
        loss = tf.where(has_positive, loss, 0.0)

        return tf.reduce_mean(loss)

    def infonce_loss(self, embeddings, labels):
        """
        InfoNCE loss implementation
        embeddings: [batch_size, embedding_dim]
        labels: [batch_size] - same label means positive pair

        For each anchor, uses first available positive as k+ and rest as negatives
        """
        batch_size = tf.shape(embeddings)[0]
        embeddings = tf.nn.l2_normalize(embeddings, axis=1)

        similarity_matrix = (
            tf.matmul(embeddings, embeddings, transpose_b=True) / self.temperature
        )

        labels = tf.reshape(labels, [-1, 1])
        mask_pos = tf.equal(labels, tf.transpose(labels))
        mask_pos = tf.cast(mask_pos, tf.float32)
        mask_self = tf.eye(batch_size)
        mask_pos = mask_pos * (1 - mask_self)

        # For each row, find the first positive (if any)
        # This gives us one k+ per anchor q
        pos_indices = tf.argmax(mask_pos, axis=1)
        has_positive = tf.reduce_sum(mask_pos, axis=1) > 0
        if not has_positive.numpy().any():
            return tf.constant(0.0)

        batch_indices = tf.range(batch_size)
        positive_indices = tf.stack([batch_indices, pos_indices], axis=1)
        pos_sim = tf.gather_nd(similarity_matrix, positive_indices)

        exp_sim = tf.exp(similarity_matrix) * (1 - mask_self)
        total_sum = tf.reduce_sum(exp_sim, axis=1)

        # InfoNCE loss: -log(exp(sim(q,k+)) / sum(exp(sim(q,k_i))))
        loss = -pos_sim + tf.math.log(total_sum)
        loss = tf.where(has_positive, loss, 0.0)
        return tf.reduce_mean(loss)

    def train_contrastive_model(self, model, x1, x2, labels, epochs=10, batch_size=32, learning_rate=0.002):

        optimizer = tf.keras.optimizers.Adam(learning_rate=learning_rate)
        losses = []
        n_samples = len(labels)
        n_batches = n_samples // batch_size

        for epoch in range(epochs):
            print(f"\nEpoch {epoch+1}/{epochs}")
            epoch_losses = []

            indices = np.random.permutation(n_samples)
            x1_shuffle = x1[indices]
            x2_shuffle = x2[indices]
            labels_shuffle = labels[indices]

            with tqdm(total=n_batches, desc=f"Training") as pbar:
                for i in range(n_batches):
                    start_idx = i * batch_size
                    end_idx = start_idx + batch_size

                    batch_x1 = x1_shuffle[start_idx:end_idx]
                    batch_x2 = x2_shuffle[start_idx:end_idx]
                    batch_labels = labels_shuffle[start_idx:end_idx]

                    with tf.GradientTape() as tape:
                        z1 = model(batch_x1, training=True) # encoded spectra
                        z2 = model(batch_x2, training=True) # encoded spectra

                        embeddings = tf.concat([z1, z2], axis=0)

                        batch_size_actual = tf.shape(z1)[0]
                        labels_z1 = tf.range(batch_size_actual)
                        labels_z2 = tf.where(
                            tf.cast(batch_labels, tf.bool),
                            labels_z1,
                            labels_z1 + batch_size_actual,
                        )
                        combined_labels = tf.concat([labels_z1, labels_z2], axis=0)

                        loss = self.compute_loss(embeddings, combined_labels)

                    gradients = tape.gradient(loss, model.trainable_variables)
                    optimizer.apply_gradients(zip(gradients, model.trainable_variables))

                    epoch_losses.append(float(loss))
                    pbar.set_postfix({"loss": f"{float(loss):.4f}"})
                    pbar.update(1)

            avg_loss = np.mean(epoch_losses)
            losses.append(avg_loss)

        return losses


def twin_encoder(input_shape=None, reg_conv=0.0, reg_fc=0) -> Model:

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

    outputs = outputs = Dense(128, activation=None)(X)

    model = Model(inputs=X_input, outputs=outputs, name="TwinEncoder")

    return model


class ContrastiveLBG:
    """
    This class implements data augmentation to treat two images as positives.
    """

    def __init__(self, temperature=0.1, loss_type="supcon"):
        self.temperature = temperature
        self.loss_type = loss_type
        assert loss_type in ["supcon", "infonce"], "Not a valid loss function."
        self.loss_function = (
            self.supcon_loss
            if loss_type == "supcon"
            else self.infonce_loss if loss_type == "infonce" else None
        )

    def augment():
        pass

    def similarity_matrix(self, embeddings):
        """
        Compute the similarity matrix for a batch of embeddings.
        """
        embeddings = tf.nn.l2_normalize(embeddings, axis=1)
        similarity_matrix = (
            tf.matmul(embeddings, embeddings, transpose_b=True) / self.temperature
        )
        return similarity_matrix

    def supcon_loss(self, embeddings, labels):
        """
        supcon loss contrastive loss for batch of embeddings
        embeddings: [batch_size, embedding_dim]
        labels: [batch_size] - same label means positive pair
        """
        batch_size = tf.shape(embeddings)[0]
        sim_matrix = self.similarity_matrix(embeddings)

        labels = tf.reshape(labels, [-1, 1])
        mask_pos = tf.equal(labels, tf.transpose(labels))
        mask_pos = tf.cast(mask_pos, tf.float32)

        extra_diag = 1 - tf.eye(batch_size)
        mask_pos = mask_pos * extra_diag

        exp_sim = tf.exp(sim_matrix) * extra_diag
        pos_sim = tf.exp(sim_matrix) * mask_pos

        pos_sum = tf.reduce_sum(pos_sim, axis=1)
        total_sum = tf.reduce_sum(exp_sim, axis=1)
        pos_sum = tf.maximum(pos_sum, 1e-8)
        total_sum = tf.maximum(total_sum, 1e-8)

        loss = -tf.math.log(pos_sum / total_sum)
        #has_positive = tf.reduce_sum(mask_pos, axis=1) > 0
        #loss = tf.where(has_positive, loss, 0.0)

        return tf.reduce_mean(loss)

    def infonce_loss(self, embeddings, labels):
        """
        InfoNCE loss implementation
        embeddings: [batch_size, embedding_dim]
        labels: [batch_size] - same label means positive pair

        For each anchor, uses first available positive as k+ and rest as negatives
        """
        batch_size = tf.shape(embeddings)[0]
        sim_matrix = self.similarity_matrix(embeddings)

        labels = tf.reshape(labels, [-1, 1])
        mask_pos = tf.equal(labels, tf.transpose(labels))
        mask_pos = tf.cast(mask_pos, tf.float32)
        mask_self = tf.eye(batch_size)
        mask_pos = mask_pos * (1 - mask_self)

        # For each row, find the first positive (if any)
        # This gives us one k+ per anchor q
        pos_indices = tf.argmax(mask_pos, axis=1)
        has_positive = tf.reduce_sum(mask_pos, axis=1) > 0
        if not has_positive.numpy().any():
            return tf.constant(0.0)

        # Get positive similarities: sim(q, k+)
        batch_indices = tf.range(batch_size)
        positive_indices = tf.stack([batch_indices, pos_indices], axis=1)
        pos_sim = tf.gather_nd(sim_matrix, positive_indices)

        # Compute denominator: sum over all samples except self
        # This includes k+ and all k- (negatives)
        exp_sim = tf.exp(sim_matrix) * (1 - mask_self)
        total_sum = tf.reduce_sum(exp_sim, axis=1)

        # InfoNCE loss: -log(exp(sim(q,k+)) / sum(exp(sim(q,k_i))))
        loss = -pos_sim + tf.math.log(total_sum)
        loss = tf.where(has_positive, loss, 0.0)
        return tf.reduce_mean(loss)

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
                    (tid_1 != tid_2) # should already be verified
                    and (sky_tid_1 == sky_tid_2)
                    and (lbg_1 == lbg_2)
                ):
                    Y_pos.append(1)
                    X_pos.append([spectrum_1, spectrum_2])
                # - pair: different sky_targetid or different lbg_type
                elif (lbg_1 != lbg_2):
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

def create_pairs(filename_truth, spectra_list, pixel_list, ratio_neg_pos=2.0, downsample=1, seed=42):
    """
    Optimized version: Create pairs for contrastive learning using vectorized operations.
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
    pair_indices = np.array(list(combinations(indices, 2))) # all unique pairs (i,j) with i<j

    if downsample < 1:
        pair_indices = pair_indices[genran.random(len(pair_indices)) < downsample]

    idx1, idx2 = pair_indices[:, 0], pair_indices[:, 1]
    print(f"Total pairs generated: {len(pair_indices)}")
    
    same_sky_targetid = sky_targetid[idx1] == sky_targetid[idx2]
    same_lbg_type = lbg_type[idx1] == lbg_type[idx2]
    different_targetid = targetid[idx1] != targetid[idx2]  # should always be true for combinations

    pos_mask = same_lbg_type & different_targetid
    neg_mask = ~same_lbg_type

    assert not np.any(pos_mask & neg_mask), "Overlap between positive and negative masks."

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