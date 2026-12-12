"""Transfer-learning image classifier factory for breast histopathology research."""
from __future__ import annotations


def build_efficientnet(num_classes: int, image_size: int = 224, learning_rate: float = 1e-4,
                       fine_tune: bool = False):
    try:
        import tensorflow as tf
    except ImportError as exc:
        raise RuntimeError("TensorFlow is required for image model training. Install project requirements first.") from exc
    inputs = tf.keras.Input((image_size, image_size, 3), name="histology_rgb")
    backbone = tf.keras.applications.EfficientNetB0(include_top=False, weights="imagenet",
                                                    input_tensor=inputs)
    backbone.trainable = bool(fine_tune)
    features = tf.keras.layers.GlobalAveragePooling2D(name="image_embedding")(backbone.output)
    x = tf.keras.layers.Dropout(0.35, name="regularization_dropout")(features)
    outputs = tf.keras.layers.Dense(num_classes, activation="softmax", name="class_probability")(x)
    model = tf.keras.Model(inputs, outputs, name="histopathology_efficientnet_b0")
    model.compile(optimizer=tf.keras.optimizers.Adam(learning_rate),
                  loss="sparse_categorical_crossentropy", metrics=["accuracy"])
    embedding_model = tf.keras.Model(inputs, features, name="image_embedding_model")
    return model, embedding_model
