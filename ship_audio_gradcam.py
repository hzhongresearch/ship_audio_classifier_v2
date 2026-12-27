"""Visualise class-specific Grad-CAM and resynthesise weighted ship audio."""

import argparse
from pathlib import Path

import librosa
import librosa.display
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import soundfile as sf
import torch
import torch.nn.functional as F

import ship_audio_train_mobilenet as train_module
import ship_audio_test_dataset as test_module
from ship_audio_convert_dataset import WAV_SUBTYPE


def arguments() -> argparse.Namespace:
    """Parse model, audio, class, and output file paths.

    Returns:
        argparse.Namespace: Parsed command-line arguments.

    Raises:
        SystemExit: If required options are missing or class index is negative.
    """
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--model_path", required=True, type=Path, help="Trained .pt2 model"
    )
    parser.add_argument("--wav_path", required=True, type=Path, help="Input WAV file")
    parser.add_argument(
        "--target_class", required=True, type=int, help="Zero-based class index"
    )
    parser.add_argument(
        "--mel_png", required=True, type=Path, help="Mel spectrogram PNG"
    )
    parser.add_argument(
        "--gradcam_png",
        required=True,
        type=Path,
        help="Standalone Grad-CAM heatmap PNG",
    )
    parser.add_argument(
        "--weighted_mel_png",
        required=True,
        type=Path,
        help="Grad-CAM-weighted mel spectrogram PNG",
    )
    parser.add_argument(
        "--output_wav", required=True, type=Path, help="Weighted audio WAV"
    )
    args = parser.parse_args()
    if args.target_class < 0:
        parser.error("--target_class must be nonnegative")
    return args


def load_model(model_path: Path, device: torch.device) -> torch.nn.Module:
    """Restore an eager MobileNetV3 from the standalone exported model's weights.

    The eager architecture is needed because Grad-CAM requires an intermediate
    activation and its gradient; exported graph modules are not hook-friendly.

    Args:
        model_path: Path to the .pt2 file exported by the training script.
        device: Device for inference and gradient computation.

    Returns:
        torch.nn.Module: Eager classifier in evaluation mode.

    Raises:
        FileNotFoundError: If the exported model does not exist.
        ValueError: If the export lacks the expected classifier weights.
        RuntimeError: If the weights are incompatible with the training model.
    """
    if not model_path.is_file():
        raise FileNotFoundError(model_path)
    program = torch.export.load(f=str(model_path))
    weights = program.state_dict
    key = "network.classifier.3.weight"
    if key not in weights:
        raise ValueError(f"Expected {key!r} in exported MobileNetV3 state_dict")
    num_classes = weights[key].shape[0]
    model = train_module.MobileNetV3Classifier(num_classes=num_classes)
    model.load_state_dict(state_dict=weights, strict=True)
    return model.to(device=device).eval()


def load_features(
    wav_path: Path,
    sample_rate: int,
    segment_seconds: float,
    n_fft: int,
    hop_length: int,
    n_mels: int,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Reproduce FeatureDataset's fixed-length power and log-mel preprocessing.

    Args:
        wav_path: WAV input path.
        sample_rate: Target sampling rate in Hz.
        segment_seconds: Duration of the model's fixed input window.
        n_fft: STFT window size.
        hop_length: STFT hop in samples.
        n_mels: Number of mel bands.

    Returns:
        tuple[np.ndarray, np.ndarray, np.ndarray]: Padded mono waveform,
            linear-power mel spectrogram, and log-mel spectrogram in dB.

    Raises:
        FileNotFoundError: If the input file is missing.
        ValueError: If the WAV is empty.
    """
    if not wav_path.is_file():
        raise FileNotFoundError(wav_path)
    audio, _ = librosa.load(path=str(wav_path), sr=sample_rate, mono=True)
    if audio.size == 0:
        raise ValueError("Input WAV is empty")
    length = round(sample_rate * segment_seconds)
    audio = np.pad(array=audio[:length], pad_width=(0, max(0, length - len(audio))))
    mel = librosa.feature.melspectrogram(
        y=audio,
        sr=sample_rate,
        n_fft=n_fft,
        hop_length=hop_length,
        n_mels=n_mels,
    )
    log_mel = librosa.power_to_db(S=mel, ref=1.0).astype(np.float32)
    return audio, mel, log_mel


def gradcam(
    model: torch.nn.Module,
    log_mel: np.ndarray,
    target_class: int,
    device: torch.device,
) -> tuple[np.ndarray, float]:
    """Compute positive Grad-CAM attribution for a target class logit.

    Args:
        model: Eager MobileNetV3 classifier.
        log_mel: Log-power mel features with shape (mel bins, time frames).
        target_class: Zero-based output class index.
        device: Torch execution device.

    Returns:
        tuple[np.ndarray, float]: Unit-normalised, nonnegative CAM at input
            resolution and the target class sigmoid probability.

    Raises:
        ValueError: If target_class is outside the classifier output range.
        RuntimeError: If the feature layer does not produce spatial activations.
    """
    activations = []
    gradients = []

    def capture_activation(
        module: torch.nn.Module, inputs: tuple, output: torch.Tensor
    ) -> None:
        """Capture layer output and register its gradient for Grad-CAM.

        Args:
            module: Observed convolutional feature block.
            inputs: Inputs supplied to the feature block.
            output: Feature block activation tensor.
        """
        activations.append(output)
        output.register_hook(lambda grad: gradients.append(grad))

    layer = model.network.features[-1]
    handle = layer.register_forward_hook(capture_activation)
    try:
        features = torch.from_numpy(log_mel[None, None]).to(device=device)
        with torch.enable_grad():
            logits = model(features)
            if target_class >= logits.shape[1]:
                raise ValueError(
                    f"Class {target_class} outside valid range 0..{logits.shape[1] - 1}"
                )
            probability = torch.sigmoid(input=logits[0, target_class]).item()
            model.zero_grad(set_to_none=True)
            logits[0, target_class].backward()
        if not activations or not gradients or activations[0].ndim != 4:
            raise RuntimeError("Could not capture spatial activations and gradients")
        weights = gradients[0].mean(dim=(2, 3), keepdim=True)
        cam = torch.relu(input=(weights * activations[0]).sum(dim=1, keepdim=True))
        cam = F.interpolate(
            input=cam, size=log_mel.shape, mode="bilinear", align_corners=False
        )
        cam = cam[0, 0].detach().cpu().numpy()
        peak = float(cam.max())
        if peak > 0:
            cam /= peak
        else:
            print(
                "Warning: target class has no positive Grad-CAM activation; output will be silent"
            )
        return cam, probability
    finally:
        handle.remove()


def save_visualisations(
    mel: np.ndarray,
    log_mel: np.ndarray,
    cam: np.ndarray,
    mel_png: Path,
    gradcam_png: Path,
    weighted_mel_png: Path,
    sample_rate: int,
    hop_length: int,
    target_class: int,
    probability: float,
) -> None:
    """Save original, Grad-CAM, and weighted mel images with aligned axes.

    Args:
        mel: Original mel spectrogram in linear power units.
        log_mel: Log-power mel features in dB.
        cam: Normalised Grad-CAM map aligned with log_mel.
        mel_png: Destination for the unmodified mel image.
        gradcam_png: Destination for the standalone class-attribution heatmap.
        weighted_mel_png: Destination for the Grad-CAM-weighted mel image.
        sample_rate: Sample rate in Hz.
        hop_length: STFT hop in samples.
        target_class: Selected zero-based class index.
        probability: Model's sigmoid score for the target class.

    Raises:
        ValueError: If Grad-CAM and mel spectrogram shapes differ.
    """
    for path in (mel_png, gradcam_png, weighted_mel_png):
        path.parent.mkdir(parents=True, exist_ok=True)

    if cam.shape != log_mel.shape or mel.shape != log_mel.shape:
        raise ValueError("Mel and Grad-CAM arrays must have matching dimensions")

    # Apply the same linear-power mask used by the audio reconstruction.
    weighted_mel = np.maximum(mel * cam, 0.0)
    weighted_log_mel = librosa.power_to_db(S=weighted_mel, ref=1.0, top_db=None)
    weighted_log_mel = np.maximum(weighted_log_mel, float(log_mel.min()))

    # Fixed figure and axes positions ensure identical plot areas in both PNGs.
    # Automatic constrained_layout adjusts axes according to colorbar labels.
    for path, data, cmap, title, colorbar_label, limits in (
        (
            mel_png,
            log_mel,
            "magma",
            "Input log-mel spectrogram",
            "Power (dB)",
            {"vmin": float(log_mel.min()), "vmax": float(log_mel.max())},
        ),
        (
            gradcam_png,
            cam,
            "inferno",
            f"Class {target_class} Grad-CAM (sigmoid={probability:.3f})",
            "Normalised Grad-CAM contribution",
            {"vmin": 0.0, "vmax": 1.0},
        ),
        (
            weighted_mel_png,
            weighted_log_mel,
            "magma",
            f"Class {target_class} Grad-CAM-weighted mel spectrogram",
            "Power (dB)",
            {"vmin": float(log_mel.min()), "vmax": float(log_mel.max())},
        ),
    ):
        fig = plt.figure(figsize=(11, 4.5))
        ax = fig.add_axes((0.09, 0.16, 0.73, 0.72))
        colorbar_ax = fig.add_axes((0.85, 0.16, 0.025, 0.72))
        image = librosa.display.specshow(
            data=data,
            sr=sample_rate,
            hop_length=hop_length,
            x_axis="time",
            y_axis="mel",
            cmap=cmap,
            ax=ax,
            **limits,
        )
        fig.colorbar(mappable=image, cax=colorbar_ax, label=colorbar_label)
        ax.set_title(title)
        fig.savefig(fname=path, dpi=180)
        plt.close(fig)


def save_weighted_audio(
    mel: np.ndarray,
    cam: np.ndarray,
    output_wav: Path,
    sample_rate: int,
    n_fft: int,
    hop_length: int,
    n_mels: int,
    length: int,
    subtype: str,
) -> None:
    """Invert Grad-CAM-weighted linear-power mel bands using Griffin-Lim.

    Args:
        mel: Original mel spectrogram in linear power units.
        cam: Nonnegative, normalised Grad-CAM weights in [0, 1].
        output_wav: Destination WAV file.
        sample_rate: Output sample rate in Hz.
        n_fft: STFT window size.
        hop_length: STFT hop size.
        n_mels: Number of mel bands.
        length: Exact output length in samples.
        subtype: SoundFile WAV encoding subtype.

    Raises:
        OSError: If the output WAV cannot be written.
    """
    weighted_mel = np.maximum(mel * cam, 0.0)
    if not np.any(weighted_mel):
        audio = np.zeros(shape=length, dtype=np.float32)
    else:
        audio = librosa.feature.inverse.mel_to_audio(
            M=weighted_mel,
            sr=sample_rate,
            n_fft=n_fft,
            hop_length=hop_length,
            n_iter=64,
            power=2.0,
            length=length,
            dtype=np.float32,
        )
    output_wav.parent.mkdir(parents=True, exist_ok=True)
    sf.write(file=output_wav, data=audio, samplerate=sample_rate, subtype=subtype)


def main(args: argparse.Namespace) -> None:
    """Generate mel and Grad-CAM images and a class-weighted audio recording.

    Args:
        args: Command-line paths and target class.

    Raises:
        FileNotFoundError: If the model or WAV is absent.
        ValueError: If the WAV is empty or target class is invalid.
        RuntimeError: If the exported model is incompatible or gradients fail.
        OSError: If output files cannot be written.
    """
    device = test_module.get_device()
    model = load_model(model_path=args.model_path, device=device)
    audio, mel, log_mel = load_features(
        wav_path=args.wav_path,
        sample_rate=train_module.SAMPLE_RATE,
        segment_seconds=train_module.SEGMENT_SECONDS,
        n_fft=train_module.N_FFT,
        hop_length=train_module.HOP_LENGTH,
        n_mels=train_module.N_MELS,
    )
    cam, probability = gradcam(
        model=model, log_mel=log_mel, target_class=args.target_class, device=device
    )
    save_visualisations(
        mel=mel,
        log_mel=log_mel,
        cam=cam,
        mel_png=args.mel_png,
        gradcam_png=args.gradcam_png,
        weighted_mel_png=args.weighted_mel_png,
        sample_rate=train_module.SAMPLE_RATE,
        hop_length=train_module.HOP_LENGTH,
        target_class=args.target_class,
        probability=probability,
    )
    save_weighted_audio(
        mel=mel,
        cam=cam,
        output_wav=args.output_wav,
        sample_rate=train_module.SAMPLE_RATE,
        n_fft=train_module.N_FFT,
        hop_length=train_module.HOP_LENGTH,
        n_mels=train_module.N_MELS,
        length=len(audio),
        subtype=WAV_SUBTYPE,
    )
    print(f"Class {args.target_class} sigmoid score: {probability:.4f}")
    print(
        f"Saved: {args.mel_png}, {args.gradcam_png}, "
        f"{args.weighted_mel_png}, {args.output_wav}"
    )


if __name__ == "__main__":
    main(args=arguments())
