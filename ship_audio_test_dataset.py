"""Evaluate a model for ship audio recognition."""

import argparse
import csv

import torch
from torch.utils.data import DataLoader
import ship_audio_train_mobilenet as train_module
from torchmetrics.classification import (
    MultilabelAccuracy,
    MultilabelAveragePrecision,
    MultilabelF1Score,
    MultilabelPrecision,
    MultilabelRecall,
)


def arguments() -> argparse.Namespace:
    """Parse required model and CSV paths plus evaluation threshold.

    Returns:
        argparse.Namespace: Validated command-line options.
    """
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model_path", required=True, help="Exported .pt2 model")
    parser.add_argument("--test_csv", required=True, help="Segment-level test CSV")
    parser.add_argument(
        "--label_threshold",
        type=float,
        default=0.5,
        help="Fractional occupancy threshold for binary metrics (default: 0.5)",
    )
    args = parser.parse_args()
    if not 0 <= args.label_threshold <= 1:
        parser.error("--label_threshold must be between 0 and 1")
    return args


def evaluate(
    model: torch.nn.Module,
    dataset: train_module.FeatureDataset,
    class_names: list[str],
    label_threshold: float,
    workers: int,
    device: torch.device,
) -> None:
    """Evaluate predictions using soft BCE and thresholded multi-label metrics.

    Args:
        model: Loaded exported model with fixed batch size 1.
        dataset: Segmented-audio test dataset.
        class_names: Ordered class names for reporting.
        label_threshold: Occupancy cutoff for converting targets to binary.
        workers: Number of DataLoader worker processes.
        device: CUDA device when available, otherwise CPU.
    """
    loader = DataLoader(
        dataset=dataset, batch_size=1, shuffle=False, num_workers=workers
    )
    count = len(class_names)
    prediction_threshold = label_threshold
    metrics = {
        "accuracy": MultilabelAccuracy(
            num_labels=count,
            average="macro",
            threshold=prediction_threshold,
        ),
        "precision": MultilabelPrecision(
            num_labels=count,
            average="macro",
            threshold=prediction_threshold,
        ),
        "recall": MultilabelRecall(
            num_labels=count,
            average="macro",
            threshold=prediction_threshold,
        ),
        "f1": MultilabelF1Score(
            num_labels=count,
            average="macro",
            threshold=prediction_threshold,
        ),
        "average_precision": MultilabelAveragePrecision(
            num_labels=count,
            average=None,
        ),
    }
    metrics = {name: metric.to(device=device) for name, metric in metrics.items()}
    total_loss = 0.0
    total = 0
    with torch.inference_mode():
        for features, soft_targets in loader:
            features = features.to(device=device)
            soft_targets = soft_targets.to(device=device)
            logits = model(features)
            if logits.shape != soft_targets.shape:
                raise ValueError(
                    f"Output shape {logits.shape} != labels {soft_targets.shape}"
                )
            probabilities = torch.sigmoid(input=logits)
            binary_targets = (soft_targets >= label_threshold).int()
            total_loss += torch.nn.functional.binary_cross_entropy_with_logits(
                logits, soft_targets, reduction="sum"
            ).item()
            for metric in metrics.values():
                metric.update(probabilities, binary_targets)
            total += soft_targets.shape[0]
    print(f"Test segments: {total}")
    print(f"Soft-label BCE: {total_loss / (total * count):.4f}")
    print(f"Binary target occupancy threshold: {label_threshold:.2f}")
    for name in ("accuracy", "precision", "recall", "f1"):
        print(f"{name}: {metrics[name].compute().item():.4f} (macro)")
    ap = metrics["average_precision"].compute()
    print(f"mAP: {ap.mean().item():.4f}")
    for name, value in zip(class_names, ap):
        print(f"  {name}: AP={value.item():.4f}")


def get_device() -> torch.device:
    """Select the best available PyTorch device.

    Priority:
        1. NVIDIA CUDA
        2. Intel XPU
        3. Apple MPS
        4. CPU

    Returns:
        torch.device: The highest-priority available device.
    """
    if torch.cuda.is_available():
        return torch.device("cuda")
    if hasattr(torch, "xpu") and torch.xpu.is_available():
        return torch.device("xpu")
    if hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def main(args: argparse.Namespace) -> None:
    """Load the test CSV and independent .pt2 model, then report metrics.

    Args:
        args: Parsed command-line arguments.

    Raises:
        ValueError: If the CSV has no class columns.
    """
    with open(file=args.test_csv, newline="", encoding="utf-8-sig") as f:
        columns = csv.DictReader(f=f).fieldnames or []
    class_names = [
        c for c in columns if c not in train_module.FeatureDataset.METADATA_COLUMNS
    ]
    if not class_names:
        raise ValueError("No class columns found in test CSV")
    dataset = train_module.FeatureDataset(
        csv_path=args.test_csv,
        class_names=class_names,
        n_fft=train_module.N_FFT,
        hop_length=train_module.HOP_LENGTH,
        n_mels=train_module.N_MELS,
        sample_rate=train_module.SAMPLE_RATE,
        segment_seconds=train_module.SEGMENT_SECONDS,
    )
    device = get_device()
    print(f"Using device: {device}")
    model = torch.export.load(f=args.model_path).module()
    model = model.to(device=device)
    evaluate(
        model=model,
        dataset=dataset,
        class_names=class_names,
        label_threshold=args.label_threshold,
        workers=train_module.WORKERS,
        device=device,
    )


if __name__ == "__main__":
    main(args=arguments())
