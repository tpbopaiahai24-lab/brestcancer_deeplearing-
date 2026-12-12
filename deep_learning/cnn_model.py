"""Experimental 1D convolutional network for tabular features.

Convolutions impose a local ordering on columns and may not suit every dataset.
Treat this as an experiment rather than an assumed improvement over the DNN.
"""
from __future__ import annotations

from .dnn_model import _make_optimizer


def build_cnn(input_dim: int, n_classes: int, config: dict):
    import tensorflow as tf

    layers = tf.keras.layers
    model = tf.keras.Sequential(name="tabular_1d_cnn")
    model.add(layers.Input(shape=(input_dim,)))
    model.add(layers.Reshape((input_dim, 1), name="feature_sequence"))
    model.add(layers.Conv1D(32, 3, padding="same", activation=config["activation"], name="conv_1"))
    model.add(layers.BatchNormalization())
    model.add(layers.MaxPooling1D(pool_size=2, padding="same"))
    model.add(layers.Conv1D(64, 3, padding="same", activation=config["activation"], name="conv_2"))
    model.add(layers.BatchNormalization())
    model.add(layers.GlobalAveragePooling1D())
    if float(config["dropout"]) > 0:
        model.add(layers.Dropout(float(config["dropout"]), name="conv_dropout"))
    for index in range(int(config["hidden_layers"])):
        model.add(layers.Dense(int(config["neurons"]), activation=config["activation"],
                               name=f"dense_{index + 1}"))
        if float(config["dropout"]) > 0:
            model.add(layers.Dropout(float(config["dropout"]), name=f"dense_dropout_{index + 1}"))
    if n_classes == 2:
        model.add(layers.Dense(1, activation="sigmoid", name="output"))
        loss = "binary_crossentropy"
    else:
        model.add(layers.Dense(n_classes, activation="softmax", name="output"))
        loss = "sparse_categorical_crossentropy"
    model.compile(optimizer=_make_optimizer(tf, config), loss=loss, metrics=["accuracy"])
    return model
