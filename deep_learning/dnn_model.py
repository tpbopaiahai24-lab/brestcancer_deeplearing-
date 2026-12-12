"""Keras dense network for binary and multiclass tabular classification."""
from __future__ import annotations


def build_dnn(input_dim: int, n_classes: int, config: dict):
    import tensorflow as tf

    layers = tf.keras.layers
    model = tf.keras.Sequential(name="tabular_dnn")
    model.add(layers.Input(shape=(input_dim,)))
    depth = int(config["hidden_layers"])
    width = int(config["neurons"])
    for index in range(depth):
        model.add(layers.Dense(width, activation=None, name=f"dense_{index + 1}"))
        if config.get("batch_normalization", True):
            model.add(layers.BatchNormalization(name=f"batch_norm_{index + 1}"))
        model.add(layers.Activation(config["activation"], name=f"activation_{index + 1}"))
        if float(config["dropout"]) > 0:
            model.add(layers.Dropout(float(config["dropout"]), name=f"dropout_{index + 1}"))
    if n_classes == 2:
        model.add(layers.Dense(1, activation="sigmoid", name="output"))
        loss = "binary_crossentropy"
    else:
        model.add(layers.Dense(n_classes, activation="softmax", name="output"))
        loss = "sparse_categorical_crossentropy"
    optimizer = _make_optimizer(tf, config)
    model.compile(optimizer=optimizer, loss=loss, metrics=["accuracy"])
    return model


def _make_optimizer(tf, config):
    name = config["optimizer"].lower()
    optimizers = {"adam": tf.keras.optimizers.Adam, "rmsprop": tf.keras.optimizers.RMSprop,
                  "sgd": tf.keras.optimizers.SGD}
    return optimizers[name](learning_rate=float(config["learning_rate"]))
