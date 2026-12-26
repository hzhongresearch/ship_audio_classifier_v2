"""Convert Label Studio audio regions into fixed-window WAVs and soft-label CSV."""

import argparse
import csv
import json
import math
from pathlib import Path
from urllib.parse import unquote, urlparse

from typing import Any, TypeAlias

import soundfile as sf

Event: TypeAlias = tuple[float, float, str]
PreparedTask: TypeAlias = tuple[dict[str, Any], Path, list[Event]]

WAV_SUBTYPE = "PCM_16"


def get_events(task: dict[str, Any]) -> list[Event] | None:
    """Extract events from the latest non-cancelled annotation of one task.

    Args:
        task (dict[str, Any]): Label Studio task dictionary containing an
            ``annotations`` list with time ranges and class labels.

    Returns:
        list[Event] | None: Tuples of (start_seconds, end_seconds, label).
            Returns None if no non-cancelled annotation exists; returns an
            empty list when an annotation exists but contains no valid events.

    Raises:
        ValueError: If an event start or end cannot be converted to float.
        TypeError: If the annotation data has incompatible value types.
    """
    annotations = [a for a in task.get("annotations", []) if not a.get("was_cancelled")]
    if not annotations:
        return None
    annotation = max(
        annotations, key=lambda a: (a.get("updated_at") or "", a.get("id") or 0)
    )
    events = []
    for result in annotation.get("result", []):
        value = result.get("value") or {}
        if result.get("type") != "labels" or "start" not in value or "end" not in value:
            continue
        start, end = float(value["start"]), float(value["end"])
        if not (math.isfinite(start) and math.isfinite(end) and 0 <= start < end):
            continue
        for label in value.get("labels", []):
            events.append((start, end, str(label)))
    return events


def occupancy(events: list[Event], label: str, start: float, end: float) -> float:
    """Calculate a class's fractional temporal coverage within a window.

    Intersect event intervals with the window, merge overlapping intervals of
    the same class, and divide their union duration by the window duration.

    Args:
        events (list[Event]): (start_seconds, end_seconds, class_name) tuples.
        label (str): Class name for which coverage is calculated.
        start (float): Inclusive window start time in seconds.
        end (float): Exclusive window end time in seconds; must exceed start.

    Returns:
        float: Coverage fraction between 0.0 and 1.0 inclusive.

    Raises:
        ZeroDivisionError: If start and end are equal.
    """
    intervals = sorted(
        (max(start, s), min(end, e))
        for s, e, c in events
        if c == label and min(end, e) > max(start, s)
    )
    covered = 0.0
    if intervals:
        left, right = intervals[0]
        for a, b in intervals[1:]:
            if a <= right:
                right = max(right, b)
            else:
                covered += right - left
                left, right = a, b
        covered += right - left
    return min(1.0, max(0.0, covered / (end - start)))


def resolve_audio(audio_ref: str, audio_dir: Path) -> Path:
    """Locate a referenced recording by its basename in an audio directory.

    Args:
        audio_ref (str): Label Studio audio filename, relative path, or URL.
        audio_dir (Path): Directory containing the original audio files.

    Returns:
        Path: Existing path to the matching recording.

    Raises:
        FileNotFoundError: If the referenced filename is absent from audio_dir.
    """
    # Label Studio exports may contain filenames, relative paths, or URL paths.
    path = unquote(urlparse(str(audio_ref)).path).replace("\\", "/")
    candidate = audio_dir / Path(path).name
    if not candidate.is_file():
        raise FileNotFoundError(
            f"Cannot find audio for {audio_ref!r}: expected {candidate}"
        )
    return candidate


def parse_arguments() -> argparse.Namespace:
    """Parse CLI options.

    Returns:
        argparse.Namespace: Validated command-line options.

    Raises:
        SystemExit: If required options are missing or window/step is invalid.
    """
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--json", required=True, type=Path, help="Label Studio JSON export"
    )
    parser.add_argument(
        "--audio-dir",
        required=True,
        type=Path,
        help="Directory containing original WAVs",
    )
    parser.add_argument(
        "--output-dir", required=True, type=Path, help="Directory for split WAVs"
    )
    parser.add_argument("--csv", required=True, type=Path, help="Output CSV path")
    parser.add_argument(
        "--window",
        type=float,
        default=5.0,
        help="Window duration in seconds (default: 5)",
    )
    parser.add_argument(
        "--step", type=float, default=5.0, help="Window step in seconds (default: 5)"
    )
    parser.add_argument(
        "--pad-tail",
        action="store_true",
        help="Include last incomplete segment, zero-padded to window size",
    )
    args = parser.parse_args()
    if (
        args.window <= 0
        or args.step <= 0
        or not all(map(math.isfinite, (args.window, args.step)))
    ):
        parser.error("--window and --step must be positive finite numbers")

    return args


def prepare_tasks(
    tasks: list[dict[str, Any]], audio_dir: Path
) -> tuple[list[PreparedTask], list[str]]:
    """Collect annotated recordings and sorted label classes.

    Args:
        tasks (list[dict[str, Any]]): Label Studio tasks.
        audio_dir (Path): Directory containing source WAV files.

    Returns:
        tuple[list[PreparedTask], list[str]]: Resolved tasks and class names.

    Raises:
        FileNotFoundError: If a referenced audio file is missing.
        ValueError: If an annotation time cannot be converted to float.
        TypeError: If annotation values have incompatible types.
    """
    prepared = []
    classes = set()
    for task in tasks:
        events = get_events(task)
        if events is None:
            print(f"Skipping task {task.get('id')}: no completed annotation")
            continue
        audio_ref = task.get("data", {}).get("audio")
        if not audio_ref:
            print(f"Skipping task {task.get('id')}: no data.audio")
            continue
        audio_path = resolve_audio(audio_ref=audio_ref, audio_dir=audio_dir)
        prepared.append((task, audio_path, events))
        classes.update(label for _, _, label in events)

    classes = sorted(classes)
    return prepared, classes


def main() -> None:
    """Parse CLI options, split audio recordings, and export soft-label CSV.

    Command-line arguments:
        --json (Path): Required Label Studio JSON export file.
        --audio-dir (Path): Required directory containing source WAV files.
        --output-dir (Path): Required directory for generated WAV segments.
        --csv (Path): Required destination for the output CSV.
        --window (float): Segment duration in seconds; defaults to 5.0.
        --step (float): Time between segment starts; defaults to 5.0.
        --pad-tail (bool): Include and zero-pad the final partial segment.

    Raises:
        SystemExit: If required CLI arguments are missing or invalid.
        FileNotFoundError: If the JSON file or a referenced audio file is missing.
        json.JSONDecodeError: If the JSON export is malformed.
        OSError: If an input cannot be read or an output cannot be written.
        RuntimeError: If libsndfile cannot decode or encode an audio file.
    """
    args = parse_arguments()
    with args.json.open(encoding="utf-8") as f:
        tasks = json.load(f)
    if isinstance(tasks, dict):
        tasks = tasks.get("tasks", [tasks])

    prepared, classes = prepare_tasks(tasks=tasks, audio_dir=args.audio_dir)
    args.output_dir.mkdir(parents=True, exist_ok=True)
    args.csv.parent.mkdir(parents=True, exist_ok=True)
    count = 0
    with args.csv.open(mode="w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(
            f=f,
            fieldnames=[
                "task_id",
                "source_audio",
                "segment_file",
                "start_s",
                "end_s",
                *classes,
            ],
        )
        writer.writeheader()
        for task, audio_path, events in prepared:
            with sf.SoundFile(audio_path) as source:
                sample_rate = source.samplerate
                frames = len(source)
                channels = source.channels
                duration = frames / sample_rate
                index = 0
                while True:
                    start = index * args.step
                    if start >= duration - 1e-9:
                        break
                    end = start + args.window
                    if end > duration + 1e-9 and not args.pad_tail:
                        break
                    start_frame = round(start * sample_rate)
                    end_frame = round(end * sample_rate)
                    if start_frame >= frames:
                        break
                    source.seek(frames=start_frame)
                    data = source.read(
                        frames=min(end_frame, frames) - start_frame,
                        dtype="float32",
                        always_2d=True,
                    )
                    if args.pad_tail and len(data) < end_frame - start_frame:
                        import numpy as np

                        data = np.pad(
                            array=data,
                            pad_width=(
                                (0, end_frame - start_frame - len(data)),
                                (0, 0),
                            ),
                        )
                    segment_name = (
                        f"task{task.get('id', 'unknown')}_{audio_path.stem}_{index}.wav"
                    )
                    segment_path = args.output_dir / segment_name
                    sf.write(
                        file=segment_path,
                        data=data,
                        samplerate=sample_rate,
                        subtype=WAV_SUBTYPE,
                    )
                    row = {
                        "task_id": task.get("id"),
                        "source_audio": audio_path.name,
                        "segment_file": str(segment_path),
                        "start_s": round(start, 6),
                        "end_s": round(end, 6),
                    }
                    row.update(
                        {
                            label: round(
                                occupancy(
                                    events=events, label=label, start=start, end=end
                                ),
                                6,
                            )
                            for label in classes
                        }
                    )
                    writer.writerow(rowdict=row)
                    count += 1
                    index += 1
    print(f"Wrote {count} segments and CSV: {args.csv}")
    print(f"Class columns: {classes}")
    if not classes:
        print("Warning: no label classes found in completed annotations")


if __name__ == "__main__":
    main()
