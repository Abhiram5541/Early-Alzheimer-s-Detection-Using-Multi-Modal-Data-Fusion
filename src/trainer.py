from __future__ import annotations

import json
import logging
from pathlib import Path
from typing import Dict, Tuple

import tensorflow as tf
from tensorflow import keras

from .config import TrainingConfig
from .data_utils import (
    create_image_datasets,
    create_unified_binary_datasets,
    describe_directory,
)
from .models import build_multiclass_model, build_unified_binary_model

LOGGER = logging.getLogger(__name__)


def _make_callbacks(config: TrainingConfig, model_name: str, monitor: str) -> Tuple[list, Path]:
    checkpoint_path = config.output_dir / f"{model_name}_best.keras"
    checkpoint_str = str(checkpoint_path)
    callbacks = [
        keras.callbacks.EarlyStopping(
            monitor=monitor,
            patience=config.patience,
            mode="max" if "accuracy" in monitor or "auc" in monitor else "min",
            restore_best_weights=True,
        ),
        keras.callbacks.ModelCheckpoint(
            checkpoint_str,
            monitor=monitor,
            save_best_only=True,
            mode="max" if "accuracy" in monitor or "auc" in monitor else "min",
        ),
        keras.callbacks.ReduceLROnPlateau(
            monitor="val_loss",
            factor=0.5,
            patience=max(2, config.patience // 2),
            min_lr=1e-7,
        ),
    ]
    return callbacks, checkpoint_path


def _serialize_history(history: keras.callbacks.History, path: Path) -> None:
    history_dict = {
        key: [float(v) for v in values]
        for key, values in history.history.items()
    }
    with path.open("w", encoding="utf-8") as fp:
        json.dump(history_dict, fp, indent=2)


def train_modality(
    config: TrainingConfig,
    modality_name: str,
) -> Dict[str, float]:
    modality = config.modalities[modality_name]
    if not modality.exists():
        LOGGER.warning("Skipping %s: dataset directory missing.", modality.name)
        return {}

    summary = describe_directory(modality.data_dir)
    LOGGER.info("Class distribution for %s: %s", modality.name, summary)

    train_ds, val_ds, class_names, class_weights = create_image_datasets(
        config, modality
    )
    model = build_multiclass_model(
        backbone=config.base_model,
        input_shape=config.input_shape,
        num_classes=len(class_names),
        trainable_layers=config.trainable_layers,
    )

    optimizer = keras.optimizers.Adam(
        learning_rate=config.learning_rate,
        weight_decay=config.weight_decay or 0.0,
    )
    model.compile(
        optimizer=optimizer,
        loss="categorical_crossentropy",
        metrics=["accuracy", keras.metrics.AUC(name="auc"), keras.metrics.Precision(name="precision"), keras.metrics.Recall(name="recall")],
    )

    callbacks, checkpoint_path = _make_callbacks(config, modality.name.lower(), "val_accuracy")
    history = model.fit(
        train_ds,
        validation_data=val_ds,
        epochs=config.epochs,
        callbacks=callbacks,
        class_weight=class_weights or None,
        verbose=1,
    )

    _serialize_history(history, config.history_dir / f"{modality.name.lower()}_history.json")

    best_model = keras.models.load_model(checkpoint_path)
    results = best_model.evaluate(val_ds, verbose=0)
    metrics = {
        name: float(value) for name, value in zip(best_model.metrics_names, results)
    }

    summary_path = config.summaries_dir / f"{modality.name.lower()}_metrics.json"
    with summary_path.open("w", encoding="utf-8") as fp:
        json.dump(
            {
                "class_names": class_names,
                "metrics": metrics,
                "class_weights": class_weights,
            },
            fp,
            indent=2,
        )

    LOGGER.info("%s validation metrics: %s", modality.name, metrics)
    return metrics


def train_unified_binary(config: TrainingConfig) -> Dict[str, float]:
    train_ds, val_ds, class_weights, modality_dim = create_unified_binary_datasets(
        config, config.unified
    )

    model = build_unified_binary_model(
        backbone=config.base_model,
        input_shape=config.input_shape,
        modality_dim=modality_dim,
        trainable_layers=config.trainable_layers,
    )

    optimizer = keras.optimizers.Adam(
        learning_rate=config.learning_rate,
        weight_decay=config.weight_decay or 0.0,
    )
    model.compile(
        optimizer=optimizer,
        loss="binary_crossentropy",
        metrics=["accuracy", keras.metrics.AUC(name="auc"), keras.metrics.Precision(name="precision"), keras.metrics.Recall(name="recall")],
    )

    callbacks, checkpoint_path = _make_callbacks(config, "unified", "val_auc")
    history = model.fit(
        train_ds,
        validation_data=val_ds,
        epochs=config.epochs,
        callbacks=callbacks,
        class_weight=class_weights or None,
        verbose=1,
    )

    _serialize_history(history, config.history_dir / "unified_history.json")

    best_model = keras.models.load_model(checkpoint_path)
    results = best_model.evaluate(val_ds, verbose=0)
    metrics = {
        name: float(value) for name, value in zip(best_model.metrics_names, results)
    }

    summary_path = config.summaries_dir / "unified_metrics.json"
    with summary_path.open("w", encoding="utf-8") as fp:
        json.dump(
            {
                "metrics": metrics,
                "class_weights": class_weights,
                "modalities": config.unified.modalities,
                "positive_labels": config.unified.positive_labels,
                "negative_label": config.unified.negative_label,
            },
            fp,
            indent=2,
        )

    LOGGER.info("Unified model metrics: %s", metrics)
    return metrics


def run_full_pipeline(config: TrainingConfig | None = None) -> Dict[str, Dict[str, float]]:
    config = config or TrainingConfig()
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s - %(levelname)s - %(name)s - %(message)s",
    )

    metrics_summary: Dict[str, Dict[str, float]] = {}

    for modality_name in config.modalities:
        LOGGER.info("==== Training %s modality ====", modality_name)
        metrics_summary[modality_name] = train_modality(config, modality_name)

    if config.unified.enabled:
        LOGGER.info("==== Training unified binary classifier ====")
        metrics_summary["UNIFIED"] = train_unified_binary(config)

    summary_file = config.summaries_dir / "overall_metrics.json"
    with summary_file.open("w", encoding="utf-8") as fp:
        json.dump(metrics_summary, fp, indent=2)

    return metrics_summary


if __name__ == "__main__":
    run_full_pipeline()


