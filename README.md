# Ship audio classifier

```bash
# Setup
sudo apt update
sudo apt install python3 python3-pip python3-venv
python3 -m venv env_ship
source env_ship/bin/activate
pip install --upgrade pip
pip install librosa lightning matplotlib torch torchmetrics torchvision soundfile
cd ship_audio_classifier_v2
```

```bash
# convert sample data
python ship_audio_convert_dataset.py --json="sample_label.json" --audio-dir="audio" --output-dir="train" --csv="train.csv" --window=5.0 --step=5.0
python ship_audio_convert_dataset.py --json="sample_label.json" --audio-dir="audio" --output-dir="validation" --csv=validation.csv --window=5.0 --step=5.0
python ship_audio_convert_dataset.py --json="sample_label.json" --audio-dir="audio" --output-dir="test" --csv="test.csv" --window=5.0 --step=5.0
```

```bash
# Train sample classifier
python ship_audio_train_mobilenet.py --train_csv="train.csv" --val_csv="validation.csv" --model_path="mobilenet_v3.pt2" --max_epochs=200
```

```bash
# Test sample classifier
python ship_audio_test_dataset.py --model_path="mobilenet_v3.pt2" --test_csv="test.csv" --label_threshold=0.5
```

```bash
# Grad-CAM visualisation
python ship_audio_gradcam.py --model_path="mobilenet_v3.pt2" --wav_path="test/task131_sample1_0.wav" --target_class=0 --mel_png="mel.png" --gradcam_png="gradcam.png" --weighted_mel_png="weighted_mel.png" --output_wav="weighted_output.wav"
```
