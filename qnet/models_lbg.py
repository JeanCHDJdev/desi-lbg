from __future__ import print_function
import numpy as np

import tensorflow as tf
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
import tensorflow.keras.backend as K
from tensorflow.keras.utils import plot_model
from tensorflow.keras.initializers import glorot_uniform, glorot_uniform
from tensorflow.keras import regularizers
from tensorflow.keras.activations import softmax, relu

from tensorflow.keras import metrics


def norm(features):

    return tf.norm(features[0] - features[1], axis=1, keepdims=True)


def contrastive_loss(y_true, y_pred):
    """
    Computes the contrastive loss introduced by Yann LeCun et al. in the paper
    "Dimensionality Reduction by Learning an Invariant Mapping," 2005.
    """

    margin = 1
    y_true = tf.cast(y_true, y_pred.dtype)

    # The original formula proposed by Yann LeCunn et al. assumes that Y is 0
    # if both images are similar and 1 otherwise. Our implementation (where Y is
    # `y_true`) is the opposite, hence the modification to the formula below.
    loss = y_true / 2 * K.square(y_pred) + (1 - y_true) / 2 * K.square(
        K.maximum(0.0, margin - y_pred)
    )

    return loss


def accuracy(y_true, y_pred):
    """
    Computes the accuracy of the predictions.
    """

    # Notice that `y_true` is 0 whenever two spectra are not the same and 1
    # otherwise, but `y_pred` is the opposite. The closer `y_pred` is to 0,
    # the shorter the distance between both images, therefore the more likely
    # it is that they are the same image. To correctly compute the accuracy we
    # need to substract `y_pred` from 1 so both vectors are comparable.
    return metrics.binary_accuracy(y_true, 1 - y_pred)


def twin_encoder(input_shape=None, reg_conv=0.0, reg_fc=0):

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
            name="conv_{}".format(stage + 1),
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


def twin_network(input_shape=None):

    input1 = Input(input_shape)
    input2 = Input(input_shape)

    twin = twin_encoder(input_shape=input_shape)

    # We can use a Lambda layer to compute the euclidean distance of the
    # embeddings from each image.
    distance = Lambda(norm)([twin(input1), twin(input2)])

    # Our model has two inputs: the first input is for the anchor spectrum and
    # the second input is for the second spectrum of the pair. The output of the
    # model is the euclidean distance between the embeddings from each image.

    model = Model(inputs=[input1, input2], outputs=distance)

    return model
