"""Training helpers for patient-grouped histopathology research."""
from __future__ import annotations

import time
import numpy as np


def _dataset(images, labels, indices, batch_size, training=False, seed=42):
    import tensorflow as tf
    ds = tf.data.Dataset.from_tensor_slices((images[indices], labels[indices]))
    if training:
        ds = ds.shuffle(len(indices), seed=seed, reshuffle_each_iteration=True)
    ds = ds.map(lambda x, y: (tf.cast(x, tf.float32), y), num_parallel_calls=tf.data.AUTOTUNE)
    return ds.batch(batch_size).prefetch(tf.data.AUTOTUNE)


def train_image_model(images, labels, splits, class_count, image_size=128, epochs=15,
                      batch_size=16, fine_tune=False, learning_rate=1e-4, seed=42, on_epoch=None):
    """Train EfficientNetB0 and return model, embeddings, history, elapsed seconds."""
    import tensorflow as tf
    from .model import build_efficientnet
    tf.keras.utils.set_random_seed(int(seed))
    model, embedding_model = build_efficientnet(class_count, image_size, learning_rate, fine_tune)
    callbacks = [tf.keras.callbacks.EarlyStopping(monitor="val_loss", patience=4,
                                                   restore_best_weights=True, min_delta=1e-4)]
    if on_epoch:
        class EpochCallback(tf.keras.callbacks.Callback):
            def on_epoch_end(self, epoch, logs=None):
                on_epoch(epoch + 1, epochs, logs or {})
        callbacks.append(EpochCallback())
    x = np.asarray(images)
    y = np.asarray(labels, dtype=np.int32)
    start = time.perf_counter()
    history = model.fit(_dataset(x, y, splits["train"], batch_size, True, seed),
                        validation_data=_dataset(x, y, splits["validation"], batch_size),
                        epochs=epochs, callbacks=callbacks, verbose=0)
    seconds = time.perf_counter() - start
    return model, embedding_model, history.history, seconds


def predict_images(model, images, batch_size=32):
    return np.asarray(model.predict(np.asarray(images), batch_size=batch_size, verbose=0))


def image_embeddings(model, images, batch_size=32):
    return np.asarray(model.predict(np.asarray(images), batch_size=batch_size, verbose=0))


def gradcam_heatmap(model, image, class_index=None):
    """EfficientNetB0 Grad-CAM heatmap; visualization is a review aid, not proof."""
    import tensorflow as tf
    conv_layer = model.get_layer("efficientnetb0").get_layer("top_conv")
    grad_model = tf.keras.Model(model.inputs, [conv_layer.output, model.output])
    batch = tf.convert_to_tensor(np.asarray(image)[None, ...], dtype=tf.float32)
    with tf.GradientTape() as tape:
        conv, predictions = grad_model(batch, training=False)
        index = tf.argmax(predictions[0]) if class_index is None else int(class_index)
        score = predictions[:, index]
    grads = tape.gradient(score, conv)
    weights = tf.reduce_mean(grads, axis=(1, 2), keepdims=True)
    cam = tf.reduce_sum(weights * conv, axis=-1)[0]
    cam = tf.maximum(cam, 0)
    maximum = tf.reduce_max(cam)
    if maximum > 0:
        cam /= maximum
    return cam.numpy()
