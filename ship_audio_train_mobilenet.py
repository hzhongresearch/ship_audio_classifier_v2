"""Train a model for ship audio recognition."""

import argparse
from typing import Any
import csv
from pathlib import Path
import librosa
import numpy as np
import torch
from torchvision.models import mobilenet_v3_small
import lightning.pytorch as pl
from lightning.pytorch.callbacks import EarlyStopping, ModelCheckpoint
from torch.utils.data import DataLoader, Dataset


# Audio feature and training parameters
WORKERS = 0
# NOTE
# Set the optimal resampling rate based on experiment results
SAMPLE_RATE = 16000
SEGMENT_SECONDS = 5.0
N_FFT = 2048
HOP_LENGTH = 512
N_MELS = 128
BATCH_SIZE = 32
LEARNING_RATE = 1e-3
EARLY_STOPPING_PATIENCE = 20
MIN_EPOCH = 20
# NOTE
# Set the random seed to ensure training reproducibility
SEED = 123
ACCELERATOR = "auto"
NUM_DEVICES = 1


class MobileNetV3Classifier(torch.nn.Module):
    """Single-channel MobileNetV3-Small producing multi-label logits."""

    def __init__(self, num_classes: int) -> None:
        """Initialize model.

        Args:
            num_classes: Number of output sound classes.

        Raises:
            ValueError: If num_classes is nonpositive.
        """
        super().__init__()
        if num_classes <= 0:
            raise ValueError("num_classes must be positive")
        self.network = mobilenet_v3_small(weights=None)
        first = self.network.features[0][0]
        self.network.features[0][0] = torch.nn.Conv2d(
            in_channels=1,
            out_channels=first.out_channels,
            kernel_size=first.kernel_size,
            stride=first.stride,
            padding=first.padding,
            bias=False,
        )
        last = self.network.classifier[-1]
        self.network.classifier[-1] = torch.nn.Linear(
            in_features=last.in_features, out_features=num_classes
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Compute logits from (batch, 1, mel_bins, time_frames) spectrograms.

        Args:
            x: Input float32 spectrogram batch.

        Returns:
            torch.Tensor: Logits of shape (batch, num_classes).
        """
        return self.network(x)


class FeatureDataset(Dataset):
    """CSV-indexed WAV segments with float32 soft labels and log-mel features."""

    METADATA_COLUMNS = {"task_id", "source_audio", "segment_file", "start_s", "end_s"}

    def __init__(
        self,
        csv_path: str,
        class_names: list[str],
        n_fft: int,
        hop_length: int,
        n_mels: int,
        sample_rate: int,
        segment_seconds: float,
    ) -> None:
        """Load the CSV segment index.

        Args:
            csv_path: CSV created by ship_audio_split_data.py.
            class_names: Ordered class columns shared across splits.
            n_fft: FFT size in samples.
            hop_length: STFT hop size in samples.
            n_mels: Number of mel-frequency bins.
            sample_rate: Audio sample rate used for resampling.
            segment_seconds: Fixed audio segment length in seconds.

        Raises:
            ValueError: If CSV fields, targets, or feature settings are invalid.
            FileNotFoundError: If the CSV does not exist.
        """
        if min(n_fft, hop_length, n_mels, sample_rate) <= 0 or segment_seconds <= 0:
            raise ValueError("Feature dimensions must be positive")
        self.n_fft, self.hop_length, self.n_mels = n_fft, hop_length, n_mels
        self.sample_rate = sample_rate
        self.segment_seconds = segment_seconds
        self.csv_path = Path(csv_path).resolve()
        self.rows = []
        with self.csv_path.open(newline="", encoding="utf-8-sig") as file:
            reader = csv.DictReader(f=file)
            missing = ({"segment_file"} | set(class_names)) - set(
                reader.fieldnames or []
            )
            if missing:
                raise ValueError(f"Missing CSV columns: {sorted(missing)}")
            for row in reader:
                labels = np.asarray(
                    a=[float(row[name]) for name in class_names], dtype=np.float32
                )
                if not np.isfinite(labels).all() or np.any((labels < 0) | (labels > 1)):
                    raise ValueError(f"Invalid soft labels for {row['segment_file']}")
                path = Path(row["segment_file"])
                if not path.is_absolute():
                    relative = self.csv_path.parent / path
                    path = relative if relative.exists() else path
                self.rows.append((path, labels))
        if not self.rows:
            raise ValueError(f"Empty dataset: {csv_path}")

    def __len__(self) -> int:
        """Return the number of segments."""
        return len(self.rows)

    def __getitem__(self, idx: int) -> tuple[torch.Tensor, torch.Tensor]:
        """Read a WAV segment and compute a fixed-size log-mel spectrogram.

        Args:
            idx: Row index.

        Returns:
            tuple[torch.Tensor, torch.Tensor]: Float32 spectrogram with shape
                (1, n_mels, time_frames) and float32 soft-label vector.

        Raises:
            IndexError: If idx is outside the dataset.
            FileNotFoundError: If the WAV segment does not exist.
        """
        path, labels = self.rows[idx]
        if not path.is_file():
            raise FileNotFoundError(f"Missing audio segment: {path}")
        audio, _ = librosa.load(path=str(path), sr=self.sample_rate, mono=True)
        length = round(self.sample_rate * self.segment_seconds)
        audio = np.pad(array=audio[:length], pad_width=(0, max(0, length - len(audio))))
        mel = librosa.feature.melspectrogram(
            y=audio,
            sr=self.sample_rate,
            n_fft=self.n_fft,
            hop_length=self.hop_length,
            n_mels=self.n_mels,
        )
        log_mel = librosa.power_to_db(S=mel, ref=1.0).astype(np.float32)
        return torch.from_numpy(log_mel[None]), torch.from_numpy(labels.copy())


class LightningClassifier(pl.LightningModule):
    """Lightning module that manages optimisation for the classifier."""

    def __init__(
        self,
        model: torch.nn.Module,
        learning_rate: float,
        max_epochs: int,
        path: str,
        input_shape: tuple[int, int, int],
    ) -> None:
        """Initialise the Lightning module.

        Args:
            input_dim: Number of input features.
            num_classes: Number of output classes.
            learning_rate: Adam optimizer learning rate.
            max_epochs: Max epochs.
            path: Model save path.
            input_shape: Single-example spectrogram shape (channels, mel, frames).

        Raises:
            ValueError: If learning_rate is not positive.
        """
        super().__init__()
        if learning_rate <= 0:
            raise ValueError("learning_rate must be positive.")
        self.model = model
        self.learning_rate = learning_rate
        self.max_epochs = max_epochs
        self.path = path
        self.input_shape = input_shape

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Compute class logits.

        Args:
            x: Tensor with shape ``(batch_size, input_dim)``.

        Returns:
            Tensor containing unnormalised class logits.
        """
        return self.model(x)

    def training_step(
        self,
        batch: tuple[torch.Tensor, torch.Tensor],
        batch_idx: int,
    ) -> torch.Tensor:
        """Compute and log the loss for one training batch.

        Args:
            batch: Tuple containing feature and target batches.
            batch_idx: Index of the current batch.

        Returns:
            Scalar training loss tensor.
        """
        features, targets = batch
        loss = torch.nn.functional.binary_cross_entropy_with_logits(
            input=self(features), target=targets
        )
        self.log("train_loss", loss, on_step=False, on_epoch=True, prog_bar=True)
        return loss

    def validation_step(
        self,
        batch: tuple[torch.Tensor, torch.Tensor],
        batch_idx: int,
    ) -> torch.Tensor:
        """Compute and log the validation loss for one batch.

        Args:
            batch: Tuple containing feature and target batches.
            batch_idx: Index of the current batch.

        Returns:
            Scalar validation loss tensor.
        """
        features, targets = batch
        loss = torch.nn.functional.binary_cross_entropy_with_logits(
            input=self(features), target=targets
        )
        self.log("val_loss", loss, on_step=False, on_epoch=True, prog_bar=True)
        return loss

    def configure_optimizers(self) -> dict[str, object]:
        """
        Create the training optimizer and learning rate scheduler.

        Returns:
            Dictionary containing the Adam optimizer and cosine annealing
            learning rate scheduler.
        """
        optimizer = torch.optim.Adam(
            params=self.parameters(),
            lr=self.learning_rate,
        )

        scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
            optimizer=optimizer,
            T_max=self.max_epochs,
        )
        return {
            "optimizer": optimizer,
            "lr_scheduler": {
                "scheduler": scheduler,
                "interval": "epoch",
                "frequency": 1,
            },
        }

    def on_train_epoch_end(self) -> None:
        """Run after each training epoch."""
        optimizer = self.optimizers()
        learning_rate = optimizer.param_groups[0]["lr"]
        # NOTE
        # Disable printing of learning rate for now as it clutters the output
        # print(f"Epoch {self.current_epoch + 1}: " f"learning_rate={learning_rate:.8f}")

    def on_train_end(self) -> None:
        """Export the trained classifier with a fixed batch size of 1."""

        classifier = self.model
        classifier.eval()

        first_parameter = next(classifier.parameters())

        example_input = torch.zeros(
            (1, *self.input_shape),
            dtype=first_parameter.dtype,
            device=first_parameter.device,
        )

        exported_program = torch.export.export(
            mod=classifier,
            args=(example_input,),
        )

        torch.export.save(ep=exported_program, f=self.path)


class DelayedEarlyStopping(EarlyStopping):
    """
    Early stopping callback.
    """

    def __init__(self, min_epochs: int, **kwargs: Any) -> None:
        """
        Early stopping callback that is disabled until a minimum number of
        training epochs have completed.

        After the minimum number of epochs is reached, early stopping behaves
        according to the standard PyTorch Lightning EarlyStopping callback.

        Args:
            min_epochs (int): Minimum number of epochs to train before early
                stopping is enabled.
            **kwargs: Additional keyword arguments passed to EarlyStopping.

        Raises:
            ValueError: If min_epochs is less than 1.
        """
        if min_epochs < 1:
            raise ValueError("min_epochs must be at least 1.")

        super().__init__(**kwargs)
        self.min_epochs = min_epochs

    def on_validation_end(
        self,
        trainer: pl.Trainer,
        pl_module: pl.LightningModule,
    ) -> None:
        """
        Check the early stopping condition after validation.

        Early stopping checks are skipped until the minimum number of
        training epochs has been reached.

        Args:
            trainer (Trainer): PyTorch Lightning Trainer instance.
            pl_module (LightningModule): Lightning module being trained.
        """
        if trainer.current_epoch + 1 < self.min_epochs:
            return
        super().on_validation_end(trainer=trainer, pl_module=pl_module)


def train(
    model: torch.nn.Module,
    model_path: str,
    train_csv: str,
    val_csv: str,
    class_names: list[str],
    n_fft: int,
    hop_length: int,
    n_mels: int,
    sample_rate: int,
    segment_seconds: float,
    batch_size: int,
    workers: int,
    learning_rate: float,
    max_epochs: int,
    early_stopping_patience: int,
    min_epoch: int,
    accelerator: str,
    num_devices: int,
) -> None:
    """Train MobileNetV3 using CSV-indexed audio segments and soft targets.

    Args:
        model: Network to train.
        model_path: Exported model destination.
        train_csv: Training CSV path.
        val_csv: Validation CSV path.
        class_names: Ordered class columns in both CSVs.
        n_fft: FFT size.
        hop_length: STFT hop size.
        n_mels: Mel bins.
        sample_rate: Target audio sample rate.
        segment_seconds: Segment duration in seconds.
        batch_size: Training batch size.
        workers: DataLoader workers.
        learning_rate: Adam learning rate.
        max_epochs: Maximum training epochs.
        early_stopping_patience: Early stopping patience.
        min_epoch: Minimum training epochs.
        accelerator: Lightning accelerator.
        num_devices: Number of devices.

    Raises:
        FileNotFoundError: If CSV or audio data is missing.
        ValueError: If configuration or CSV contents are invalid.
        RuntimeError: If training fails.
    """
    training_dataset = FeatureDataset(
        csv_path=train_csv,
        class_names=class_names,
        n_fft=n_fft,
        hop_length=hop_length,
        n_mels=n_mels,
        sample_rate=sample_rate,
        segment_seconds=segment_seconds,
    )
    training_loader = DataLoader(
        training_dataset,
        batch_size=batch_size,
        shuffle=True,
        num_workers=workers,
    )
    validation_dataset = FeatureDataset(
        csv_path=val_csv,
        class_names=class_names,
        n_fft=n_fft,
        hop_length=hop_length,
        n_mels=n_mels,
        sample_rate=sample_rate,
        segment_seconds=segment_seconds,
    )
    validation_loader = DataLoader(
        validation_dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=workers,
    )
    if len(training_dataset) == 0:
        raise ValueError("The training dataset is empty.")
    if max_epochs <= 0:
        raise ValueError("max_epochs must be positive.")
    lightning_model = LightningClassifier(
        model=model,
        learning_rate=learning_rate,
        max_epochs=max_epochs,
        path=model_path,
        input_shape=(1, n_mels, 1 + round(sample_rate * segment_seconds) // hop_length),
    )
    delayed_early_stopping = DelayedEarlyStopping(
        monitor="val_loss",
        patience=early_stopping_patience,
        min_epochs=min_epoch,
        mode="min",
    )
    trainer = pl.Trainer(
        max_epochs=max_epochs,
        accelerator=accelerator,
        devices=num_devices,
        logger=False,
        deterministic=True,
        enable_checkpointing=False,
        callbacks=[delayed_early_stopping],
    )
    print(f"Training {len(training_dataset)} samples.")
    trainer.fit(
        lightning_model,
        train_dataloaders=training_loader,
        val_dataloaders=validation_loader,
    )


def arguments() -> argparse.Namespace:
    """Parse the training, validation, and output paths.

    Returns:
        argparse.Namespace: Parsed command-line arguments.
    """
    parser = argparse.ArgumentParser(description="Train ship audio MobileNetV3")
    parser.add_argument("--model_path", required=True, help="Exported .pt2 model path")
    parser.add_argument("--train_csv", required=True, help="Training segment CSV")
    parser.add_argument("--val_csv", required=True, help="Validation segment CSV")
    parser.add_argument(
        "--max_epochs",
        required=True,
        type=int,
        help="Maximum number of training epochs (positive integer)",
    )
    args = parser.parse_args()
    if args.max_epochs <= 0:
        parser.error("--max_epochs must be a positive integer")
    return args


def main(args: argparse.Namespace) -> None:
    """Train MobileNetV3-Small using CSV-defined soft labels.

    Args:
        args: Parsed CLI arguments.

    Raises:
        ValueError: If the training CSV has no label columns.
    """
    pl.seed_everything(seed=SEED, workers=True)
    with open(file=args.train_csv, newline="", encoding="utf-8-sig") as file:
        columns = csv.DictReader(f=file).fieldnames or []
    class_names = [c for c in columns if c not in FeatureDataset.METADATA_COLUMNS]
    if not class_names:
        raise ValueError("Training CSV has no class columns")
    model = MobileNetV3Classifier(num_classes=len(class_names))
    train(
        model=model,
        model_path=args.model_path,
        train_csv=args.train_csv,
        val_csv=args.val_csv,
        class_names=class_names,
        n_fft=N_FFT,
        hop_length=HOP_LENGTH,
        n_mels=N_MELS,
        sample_rate=SAMPLE_RATE,
        segment_seconds=SEGMENT_SECONDS,
        batch_size=BATCH_SIZE,
        workers=WORKERS,
        learning_rate=LEARNING_RATE,
        max_epochs=args.max_epochs,
        early_stopping_patience=EARLY_STOPPING_PATIENCE,
        min_epoch=MIN_EPOCH,
        accelerator=ACCELERATOR,
        num_devices=NUM_DEVICES,
    )


if __name__ == "__main__":
    main(args=arguments())
