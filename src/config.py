from __future__ import annotations

import os
from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, Tuple


@dataclass
class ModalityConfig:
    """Holds directory specific metadata for each imaging modality."""

    name: str
    data_dir: Path
    validation_split: float = 0.2
    min_samples: int = 32

    def exists(self) -> bool:
        return self.data_dir.exists()


@dataclass
class UnifiedBinaryConfig:
    """Settings for the unified AD vs. Non-AD classifier."""

    enabled: bool = True
    modalities: Tuple[str, ...] = ("CT", "MRI", "PET")
    positive_labels: Tuple[str, ...] = (
        "Mild_Demented",
        "Moderate_Demented",
        "Very_Mild_Demented",
    )
    negative_label: str = "Non_Demented"
    validation_split: float = 0.2


@dataclass
class TrainingConfig:
    """Top-level configuration shared across the training pipeline."""

    project_root: Path = Path(__file__).resolve().parents[1]
    image_size: Tuple[int, int] = (224, 224)
    batch_size: int = int(os.getenv("BATCH_SIZE", 16))
    epochs: int = int(os.getenv("EPOCHS", 30))
    patience: int = int(os.getenv("PATIENCE", 8))
    seed: int = int(os.getenv("SEED", 1345))
    base_model: str = os.getenv("BACKBONE", "resnet50").lower()
    trainable_layers: int = int(os.getenv("TRAINABLE_LAYERS", 20))
    learning_rate: float = float(os.getenv("LEARNING_RATE", 1e-4))
    weight_decay: float = float(os.getenv("WEIGHT_DECAY", 0.0))
    output_dir: Path = project_root / "models"
    history_dir: Path = project_root / "models" / "histories"
    summaries_dir: Path = project_root / "models" / "summaries"
    modalities: Dict[str, ModalityConfig] = field(default_factory=dict)
    unified: UnifiedBinaryConfig = field(default_factory=UnifiedBinaryConfig)

    def __post_init__(self) -> None:
        data_root = Path(os.getenv("DATA_ROOT", self.project_root / "data"))

        if not self.modalities:
            self.modalities = {
                "CT": ModalityConfig(
                    "CT", Path(os.getenv("CT_DIR", data_root / "CT"))
                ),
                "MRI": ModalityConfig(
                    "MRI", Path(os.getenv("MRI_DIR", data_root / "MRI"))
                ),
                "PET": ModalityConfig(
                    "PET", Path(os.getenv("PET_DIR", data_root / "processed_pet"))
                ),
            }

        self.output_dir.mkdir(parents=True, exist_ok=True)
        self.history_dir.mkdir(parents=True, exist_ok=True)
        self.summaries_dir.mkdir(parents=True, exist_ok=True)

    @property
    def input_shape(self) -> Tuple[int, int, int]:
        return (*self.image_size, 3)


