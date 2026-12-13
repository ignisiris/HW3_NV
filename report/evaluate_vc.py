import csv
from itertools import permutations
from pathlib import Path
from statistics import mean

import soundfile as sf
import torch

from calc_metrics import nisqa_score
from convert import convert_audio, load_converter
from src.datasets.audio import load_audio


def score(path):
    audio, rate = load_audio(path)
    return nisqa_score(audio[0].numpy(), rate)


@torch.inference_mode()
def main():
    model, features, config = load_converter("saved/hifivc_paper/model_best.pth", "cpu")
    rate = config["mel"]["sample_rate"]
    files = sorted(Path("data/course/gt_audio").glob("*.wav"))
    output = Path("results/vc")
    output.mkdir(parents=True, exist_ok=True)
    speakers = {path: features.reference(path) for path in files}
    rows = []
    for source, target in permutations(files, 2):
        audio = convert_audio(model, features, source, target, rate)
        path = output / f"{source.stem}_{target.stem}.wav"
        sf.write(path, audio.numpy(), rate)
        embedding = features.reference(path)
        source_sim = torch.cosine_similarity(embedding, speakers[source]).item()
        target_sim = torch.cosine_similarity(embedding, speakers[target]).item()
        rows.append((source.stem, target.stem, score(path), source_sim, target_sim))

    with (output / "results.csv").open("w", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(["source", "target", "nisqa", "cos_source", "cos_target"])
        writer.writerows(rows)

    print(f"NISQA original: {mean(map(score, files)):.3f}")
    print(f"NISQA converted: {mean(row[2] for row in rows):.3f}")
    print(f"Cosine source: {mean(row[3] for row in rows):.3f}")
    print(f"Cosine target: {mean(row[4] for row in rows):.3f}")
    print(f"Closer to target: {sum(row[4] > row[3] for row in rows)}/{len(rows)}")


if __name__ == "__main__":
    main()
