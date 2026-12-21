"""Nightly sleep consolidation: surprise selection, dataset building, and MLX LoRA training."""

from spooning.sleep.build_dataset import write_phase3_dataset
from spooning.sleep.select import SelectedEpisode, SleepSelection, SleepSelectionConfig, select_for_sleep
from spooning.sleep.train_mlx import LoRATrainConfig, TrainResult, train_lora_mlx

__all__ = [
    "LoRATrainConfig",
    "SelectedEpisode",
    "SleepSelection",
    "SleepSelectionConfig",
    "TrainResult",
    "select_for_sleep",
    "train_lora_mlx",
    "write_phase3_dataset",
]
