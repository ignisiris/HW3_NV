import argparse
import csv
from pathlib import Path

import soundfile as sf
import torch
import torch.nn.functional as F
from hydra.utils import instantiate
from omegaconf import OmegaConf

from calc_metrics import nisqa_score
from src.datasets.custom_dir_dataset import CustomDirDataset
from src.model.checkpoint import load_generator
from src.utils.io_utils import ROOT_PATH
from synthesize import save_audio


@torch.inference_mode()
def evaluate(data_dir, output, checkpoints):
    config = OmegaConf.load(ROOT_PATH / "src/configs/inference.yaml")
    models = {}
    for path in checkpoints:
        torch.manual_seed(config.seed)
        model, training_config = load_generator(path, "cpu")
        frontend = instantiate(training_config["mel"]).eval()
        models[path.parent.name] = (model, frontend)
        (output / path.parent.name).mkdir(parents=True, exist_ok=True)

    # в пилотном эксперименте текст подавали без дополнительной нормализации
    acoustic = instantiate(config.acoustic, device="cpu", normalize=False)
    with (output / "scores.csv").open("w", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(["utterance_id", "model", "nisqa_mos", "mel_l1"])
        for item in CustomDirDataset(data_dir):
            mel = acoustic(item["text"])
            for name, (model, frontend) in models.items():
                wave = model(mel).squeeze(1)
                reconstructed = frontend(wave)[..., : mel.size(-1)]
                error = F.l1_loss(reconstructed, mel).item()
                path = output / name / (item["utterance_id"] + ".wav")
                save_audio(path, wave, frontend.sample_rate)
                # чтобы загрузка NISQA не меняла dropout у Tacotron на следующей фразе
                with torch.random.fork_rng(devices=[]):
                    audio, sample_rate = sf.read(path, dtype="float32")
                    score = nisqa_score(audio, sample_rate)
                writer.writerow([item["utterance_id"], name, score, error])


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--data-dir", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--checkpoints", type=Path, nargs="+", required=True)
    args = parser.parse_args()
    evaluate(args.data_dir, args.output, args.checkpoints)
