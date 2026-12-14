"""CPU 1D CNN for canonical IMU windows with fold-local normalization."""

import math
from collections.abc import Sequence
from copy import deepcopy
from pathlib import Path

import numpy as np
import torch
from sklearn.model_selection import GroupShuffleSplit
from torch import nn
from torch.utils.data import DataLoader, TensorDataset

from imu_surface.data_contract import CHANNELS, WINDOW_SIZE
from imu_surface.training.windows import Window

TRANSFORM_VERSION = "imu-channel-zscore-v1"


def window_tensor(windows: Sequence[Window]) -> torch.Tensor:
    """Convert time-major windows to Conv1d input [N, C, T]."""
    values = np.asarray(windows, dtype=np.float32)
    if values.shape != (len(windows), WINDOW_SIZE, len(CHANNELS)):
        raise ValueError(f"expected a batch of {WINDOW_SIZE} × {len(CHANNELS)} windows")
    if not np.isfinite(values).all():
        raise ValueError("CNN input must contain finite values")
    return torch.from_numpy(values).transpose(1, 2).contiguous()


class ChannelNormalizer:
    def __init__(self, mean: torch.Tensor, scale: torch.Tensor):
        self.mean = mean
        self.scale = scale

    @classmethod
    def fit(cls, train: torch.Tensor):
        mean = train.mean(dim=(0, 2), keepdim=True)
        scale = train.std(dim=(0, 2), correction=0, keepdim=True)
        return cls(mean, torch.where(scale > 0, scale, 1.0))

    def transform(self, values: torch.Tensor) -> torch.Tensor:
        return (values - self.mean) / self.scale


def inner_split(labels: Sequence[str], groups: Sequence[int], seed: int):
    groups_by_class: dict[str, set[int]] = {}
    for label, group in zip(labels, groups, strict=True):
        groups_by_class.setdefault(label, set()).add(group)
    # Keep classes represented by a single session in the optimization subset.
    required = set().union(*(items for items in groups_by_class.values() if len(items) == 1))
    group_array = np.asarray(groups)
    eligible = np.flatnonzero(~np.isin(group_array, sorted(required)))
    eligible_groups = group_array[eligible]
    if len(set(eligible_groups)) < 2:
        raise ValueError("CNN early stopping requires at least two eligible groups")
    splitter = GroupShuffleSplit(n_splits=1, test_size=0.2, random_state=seed)
    _, validation = next(splitter.split(eligible, groups=eligible_groups))
    validation = eligible[validation]
    train = np.setdiff1d(np.arange(len(groups)), validation)
    if {labels[index] for index in train} != set(labels):
        raise ValueError("CNN inner train must contain every outer-train class")
    return train, validation


class ImuCNN(nn.Sequential):
    def __init__(self, classes: int, dropout: float):
        super().__init__(
            nn.Conv1d(len(CHANNELS), 32, kernel_size=5, padding=2),
            nn.BatchNorm1d(32),
            nn.ReLU(),
            nn.Conv1d(32, 64, kernel_size=3, padding=1),
            nn.BatchNorm1d(64),
            nn.ReLU(),
            nn.AdaptiveAvgPool1d(1),
            nn.Flatten(start_dim=1),
            nn.Dropout(dropout),
            nn.Linear(64, classes),
        )


class CNNClassifier:
    device = "cpu"
    transform_version = TRANSFORM_VERSION

    def __init__(
        self,
        *,
        seed: int,
        max_epochs: int,
        patience: int,
        batch_size: int,
        learning_rate: float,
        dropout: float,
        thread_count: int,
    ):
        if not 1 <= max_epochs <= 30 or min(patience, batch_size, thread_count) < 1:
            raise ValueError("invalid CNN epochs, patience, batch size or thread count")
        self.seed = seed
        self.max_epochs = max_epochs
        self.patience = patience
        self.batch_size = batch_size
        self.learning_rate = learning_rate
        self.dropout = dropout
        self.thread_count = thread_count
        self.training_history: dict = {"epochs": []}

    def fit(self, windows: Sequence[Window], labels: Sequence[str]) -> None:
        raise ValueError("CNN training requires group-aware fit_grouped")

    def fit_grouped(
        self, windows: Sequence[Window], labels: Sequence[str], groups: Sequence[int]
    ) -> None:
        if len(windows) != len(labels):
            raise ValueError("CNN windows and labels must have equal length")
        train, validation = inner_split(labels, groups, self.seed)
        self.training_history = {
            "epochs": [],
            "train_groups": sorted({groups[index] for index in train}),
            "validation_groups": sorted({groups[index] for index in validation}),
            "train_windows": len(train),
            "validation_windows": len(validation),
        }
        torch.set_num_threads(self.thread_count)
        with torch.random.fork_rng(devices=[]):
            torch.manual_seed(self.seed)
            self._fit(window_tensor(windows), labels, train, validation)

    def _fit(self, values, labels, train, validation) -> None:
        self.classes = tuple(sorted(set(labels)))
        encoding = {label: index for index, label in enumerate(self.classes)}
        targets = torch.tensor([encoding[label] for label in labels], dtype=torch.long)
        self.normalizer = ChannelNormalizer.fit(values[train])
        inputs = self.normalizer.transform(values)
        batches = DataLoader(
            TensorDataset(inputs[train], targets[train]),
            batch_size=self.batch_size,
            shuffle=True,
            generator=torch.Generator().manual_seed(self.seed),
        )
        self.network = ImuCNN(len(self.classes), self.dropout)
        optimizer = torch.optim.AdamW(self.network.parameters(), lr=self.learning_rate)
        criterion = nn.CrossEntropyLoss()
        best_loss = float("inf")
        for epoch in range(1, self.max_epochs + 1):
            self.network.train()
            total_loss = 0.0
            for batch, target in batches:
                optimizer.zero_grad()
                loss = criterion(self.network(batch), target)
                loss.backward()
                optimizer.step()
                total_loss += loss.item() * len(batch)

            self.network.eval()
            with torch.inference_mode():
                logits = self.network(inputs[validation])
                val_loss = criterion(logits, targets[validation]).item()
                val_accuracy = (logits.argmax(dim=1) == targets[validation]).float().mean().item()
            self.training_history["epochs"].append(
                {
                    "epoch": epoch,
                    "train_loss": total_loss / len(train),
                    "validation_loss": val_loss,
                    "validation_accuracy": val_accuracy,
                }
            )
            if not math.isfinite(val_loss) or not math.isfinite(total_loss):
                raise ValueError("CNN training produced a non-finite loss")
            if val_loss < best_loss:
                best_loss = val_loss
                best_epoch = epoch
                best_state = deepcopy(self.network.state_dict())
                self.training_history["best_epoch"] = epoch
            if epoch - best_epoch >= self.patience:
                break
        self.network.load_state_dict(best_state)

    def predict_proba(self, windows: Sequence[Window]):
        if not len(windows):
            return []
        values = self.normalizer.transform(window_tensor(windows))
        with torch.inference_mode():
            return [
                dict(zip(self.classes, row, strict=True))
                for batch in values.split(self.batch_size)
                for row in self.network(batch).softmax(dim=1).tolist()
            ]

    def save(self, payload: Path) -> None:
        torch.save(
            {
                "classes": self.classes,
                "mean": self.normalizer.mean,
                "scale": self.normalizer.scale,
                "state_dict": self.network.state_dict(),
            },
            payload,
        )

    def load(self, payload: Path) -> None:
        torch.set_num_threads(self.thread_count)
        checkpoint = torch.load(payload, map_location=self.device, weights_only=True)
        self.classes = tuple(checkpoint["classes"])
        self.normalizer = ChannelNormalizer(checkpoint["mean"], checkpoint["scale"])
        with torch.random.fork_rng(devices=[]):
            self.network = ImuCNN(len(self.classes), self.dropout)
        self.network.load_state_dict(checkpoint["state_dict"])
        self.network.eval()


def make_model(**kwargs) -> CNNClassifier:
    return CNNClassifier(**kwargs)
