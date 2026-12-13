import argparse
import csv
from math import ceil
from pathlib import Path

import numpy as np
import soundfile as sf
import torch
from torchmetrics.functional.audio import nisqa

from src.utils.io_utils import ROOT_PATH


def nisqa_score(audio, sample_rate):
    nisqa.NISQA_DIR = str(ROOT_PATH / "saved" / "nisqa")
    min_length = int(0.16 * sample_rate)
    segments = np.array_split(audio, ceil(len(audio) / (50 * sample_rate)))
    scores = []
    for segment in segments:
        padded = np.pad(segment, (0, max(0, min_length - len(segment))))
        result = nisqa.non_intrusive_speech_quality_assessment(
            torch.from_numpy(padded), sample_rate
        )
        scores.append(result[0].item())
    return float(np.average(scores, weights=[len(segment) for segment in segments]))


def calculate_metrics(files):
    rows = []
    for path in files:
        audio, rate = sf.read(path, dtype="float32", always_2d=True)
        score = nisqa_score(audio.mean(axis=1), rate)
        rows.append((path.stem, score))
        print(f"{path.stem}: {score:.3f}")
    return rows


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("audio_dir", type=Path)
    parser.add_argument("--output", type=Path, default=Path("outputs/nisqa.csv"))
    args = parser.parse_args()
    files = sorted(args.audio_dir.glob("*.wav"))
    if not files:
        parser.error(f"No WAV files in {args.audio_dir}")
    rows = calculate_metrics(files)

    args.output.parent.mkdir(exist_ok=True, parents=True)
    with args.output.open("w", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(["utterance_id", "nisqa_mos"])
        writer.writerows(rows)
    mean_score = np.mean([score for _, score in rows])
    print(f"Mean NISQA MOS ({len(rows)} utterances): {mean_score:.3f}")


if __name__ == "__main__":
    main()
