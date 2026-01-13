from __future__ import annotations

import logging
from pathlib import Path
from typing import Callable, Dict, Iterable, List, Sequence, Tuple

import numpy as np
import tensorflow as tf
from tensorflow import keras
from tensorflow.keras import layers

from .config import ModalityConfig, TrainingConfig, UnifiedBinaryConfig
from .models import get_preprocessing_fn

LOGGER = logging.getLogger(__name__)
AUTOTUNE = tf.data.AUTOTUNE


def describe_directory(path: Path) -> Dict[str, int]:
    """Return a class → image_count mapping for a directory-of-directories dataset."""
    if not path.exists():
        return {}

    summary: Dict[str, int] = {}
    for class_dir in sorted(path.iterdir()):
        if class_dir.is_dir():
            summary[class_dir.name] = len(list(class_dir.glob("*.*")))
    return summary


def _build_augmenter(name: str) -> keras.Sequential:
    return keras.Sequential(
        [
            layers.RandomFlip("horizontal", seed=1337),
            layers.RandomRotation(0.05, seed=1337),
            layers.RandomZoom(0.1, seed=1337),
            layers.RandomContrast(0.1, seed=1337),
        ],
        name=f"{name.lower()}_augment",
    )


def _prepare_supervised_dataset(
    dataset: tf.data.Dataset,
    *,
    augment: keras.Sequential | None,
    preprocess_fn,
    shuffle: bool,
    seed: int,
    cache: bool,
) -> tf.data.Dataset:
    ds = dataset
    if shuffle:
        ds = ds.shuffle(buffer_size=1024, seed=seed, reshuffle_each_iteration=True)

    if augment is not None:
        ds = ds.map(
            lambda x, y: (augment(x, training=True), y),
            num_parallel_calls=AUTOTUNE,
        )

    ds = ds.map(
        lambda x, y: (preprocess_fn(x), tf.cast(y, tf.float32)),
        num_parallel_calls=AUTOTUNE,
    )

    if cache:
        ds = ds.cache()

    return ds.prefetch(AUTOTUNE)


def _prepare_dict_dataset(
    dataset: tf.data.Dataset,
    *,
    augment: keras.Sequential | None,
    preprocess_fn,
    shuffle: bool,
    seed: int,
    cache: bool,
) -> tf.data.Dataset:
    ds = dataset
    if shuffle:
        ds = ds.shuffle(buffer_size=1024, seed=seed, reshuffle_each_iteration=True)

    def _map(features: Dict[str, tf.Tensor], label: tf.Tensor):
        images = features["image"]
        if augment is not None:
            images = augment(images, training=True)
        images = preprocess_fn(images)
        return {"image": images, "modality": features["modality"]}, tf.cast(
            label, tf.float32
        )

    ds = ds.map(_map, num_parallel_calls=AUTOTUNE)
    if cache:
        ds = ds.cache()
    return ds.prefetch(AUTOTUNE)


def _compute_class_weights(one_hot_labels: Iterable[np.ndarray]) -> Dict[int, float]:
    counts: np.ndarray | None = None
    for batch in one_hot_labels:
        arr = np.asarray(batch)
        if counts is None:
            counts = np.zeros(arr.shape[1], dtype=np.float64)
        counts += arr.sum(axis=0)

    if counts is None or not counts.any():
        return {}

    total = counts.sum()
    weights = total / (len(counts) * counts)
    weights = np.clip(weights, 0.0, 1e6)
    return {idx: float(w) for idx, w in enumerate(weights)}


def _compute_binary_class_weights(labels: Iterable[np.ndarray]) -> Dict[int, float]:
    counts = np.zeros(2, dtype=np.float64)
    for batch in labels:
        arr = np.asarray(batch).astype(np.float64)
        counts[0] += (arr == 0).sum()
        counts[1] += (arr == 1).sum()

    if not counts.any():
        return {}

    total = counts.sum()
    weights = total / (2 * counts)
    weights = np.clip(weights, 0.0, 1e6)
    return {idx: float(w) for idx, w in enumerate(weights)}


def create_image_datasets(
    config: TrainingConfig,
    modality: ModalityConfig,
) -> Tuple[tf.data.Dataset, tf.data.Dataset, List[str], Dict[int, float]]:
    """Create train/validation datasets plus class weights for a modality."""
    preprocess_fn = get_preprocessing_fn(config.base_model)
    augment = _build_augmenter(modality.name)

    common_kwargs = dict(
        directory=str(modality.data_dir),
        labels="inferred",
        label_mode="categorical",
        image_size=config.image_size,
        batch_size=config.batch_size,
        seed=config.seed,
        validation_split=modality.validation_split,
    )

    train_raw = tf.keras.utils.image_dataset_from_directory(
        subset="training",
        shuffle=True,
        **common_kwargs,
    )
    val_raw = tf.keras.utils.image_dataset_from_directory(
        subset="validation",
        shuffle=False,
        **common_kwargs,
    )

    class_names = list(train_raw.class_names)
    weights = _compute_class_weights(
        labels.numpy() for _, labels in train_raw.unbatch().batch(config.batch_size)
    )

    train_ds = _prepare_supervised_dataset(
        train_raw,
        augment=augment,
        preprocess_fn=preprocess_fn,
        shuffle=True,
        seed=config.seed,
        cache=True,
    )

    val_ds = _prepare_supervised_dataset(
        val_raw,
        augment=None,
        preprocess_fn=preprocess_fn,
        shuffle=False,
        seed=config.seed,
        cache=True,
    )

    return train_ds, val_ds, class_names, weights


def _build_binary_mapper(
    *,
    class_names: Sequence[str],
    positive_labels: Sequence[str],
    negative_label: str,
    modality_vector: tf.Tensor,
) -> Callable[[tf.Tensor, tf.Tensor], Tuple[Dict[str, tf.Tensor], tf.Tensor]]:
    positive_ids = [class_names.index(name) for name in positive_labels if name in class_names]
    if not positive_ids:
        raise ValueError("Positive labels absent from dataset.")

    if negative_label not in class_names:
        raise ValueError(f"Negative label '{negative_label}' missing from dataset.")

    positive_ids_tensor = tf.constant(positive_ids, dtype=tf.int32)

    def mapper(images: tf.Tensor, labels: tf.Tensor):
        labels = tf.cast(labels, tf.int32)
        expanded = tf.expand_dims(labels, axis=-1)
        is_positive = tf.reduce_any(
            tf.equal(expanded, positive_ids_tensor), axis=-1
        )
        y = tf.where(is_positive, 1.0, 0.0)
        modality_batch = tf.tile(
            tf.expand_dims(modality_vector, axis=0), [tf.shape(labels)[0], 1]
        )
        return {"image": images, "modality": modality_batch}, y

    return mapper


def create_unified_binary_datasets(
    config: TrainingConfig,
    unified_cfg: UnifiedBinaryConfig | None = None,
) -> Tuple[tf.data.Dataset, tf.data.Dataset, Dict[int, float], int]:
    """Combine modalities into a binary AD vs Non-AD dataset."""
    unified_cfg = unified_cfg or config.unified
    preprocess_fn = get_preprocessing_fn(config.base_model)
    augment = _build_augmenter("unified")

    train_datasets: List[tf.data.Dataset] = []
    val_datasets: List[tf.data.Dataset] = []

    selected_modalities = [
        config.modalities[name]
        for name in unified_cfg.modalities
        if name in config.modalities
    ]

    if not selected_modalities:
        raise ValueError("No valid modalities configured for unified training.")

    # Filter to only modalities that actually exist
    existing_modalities = [m for m in selected_modalities if m.exists()]
    
    for missing in selected_modalities:
        if missing not in existing_modalities:
            LOGGER.warning("Skipping %s: directory not found.", missing.name)

    if not existing_modalities:
        raise ValueError("Unified training requested but no valid modality directories found.")

    # modality_depth is the actual number of modalities that exist
    modality_depth = len(existing_modalities)

    for idx, modality in enumerate(existing_modalities):
        common_kwargs = dict(
            directory=str(modality.data_dir),
            labels="inferred",
            label_mode="int",
            image_size=config.image_size,
            batch_size=config.batch_size,
            seed=config.seed,
            validation_split=unified_cfg.validation_split,
        )

        train_raw = tf.keras.utils.image_dataset_from_directory(
            subset="training",
            shuffle=True,
            **common_kwargs,
        )
        val_raw = tf.keras.utils.image_dataset_from_directory(
            subset="validation",
            shuffle=False,
            **common_kwargs,
        )

        # Use idx (0, 1, 2, ...) for existing modalities with correct modality_depth
        mapper = _build_binary_mapper(
            class_names=train_raw.class_names,
            positive_labels=unified_cfg.positive_labels,
            negative_label=unified_cfg.negative_label,
            modality_vector=tf.one_hot(idx, modality_depth),
        )

        train_datasets.append(train_raw.map(mapper, num_parallel_calls=AUTOTUNE))
        val_datasets.append(val_raw.map(mapper, num_parallel_calls=AUTOTUNE))

    if not train_datasets:
        raise ValueError("Unified training requested but no datasets were created.")

    train_ds = train_datasets[0]
    for ds in train_datasets[1:]:
        train_ds = train_ds.concatenate(ds)

    val_ds = val_datasets[0]
    for ds in val_datasets[1:]:
        val_ds = val_ds.concatenate(ds)

    weights = _compute_binary_class_weights(
        labels.numpy()
        for _, labels in train_ds.unbatch().batch(config.batch_size)
    )

    train_prepared = _prepare_dict_dataset(
        train_ds,
        augment=augment,
        preprocess_fn=preprocess_fn,
        shuffle=True,
        seed=config.seed,
        cache=True,
    )
    val_prepared = _prepare_dict_dataset(
        val_ds,
        augment=None,
        preprocess_fn=preprocess_fn,
        shuffle=False,
        seed=config.seed,
        cache=True,
    )

    return train_prepared, val_prepared, weights, modality_depth


