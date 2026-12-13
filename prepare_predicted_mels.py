import argparse
import zlib
from pathlib import Path

import torch
from hydra.utils import instantiate
from omegaconf import OmegaConf
from tqdm.auto import tqdm

from src.datasets.audio import load_audio
from src.utils.io_utils import ROOT_PATH


@torch.inference_mode()
def prepare(root, device):
    configs = ROOT_PATH / "src/configs"
    acoustic = instantiate(
        OmegaConf.load(configs / "inference.yaml").acoustic, device=device
    ).model
    frontend = instantiate(OmegaConf.load(configs / "mel/ljspeech.yaml")).to(device)
    output = root / "predicted_mels"
    output.mkdir(exist_ok=True)
    for row in tqdm((root / "metadata.csv").read_text().splitlines()):
        utt_id, _, text = row.split("|", 2)
        audio, _ = load_audio(root / "wavs" / f"{utt_id}.wav")
        target = frontend(audio.to(device))
        tokens, length = acoustic.text_to_seq(text)
        # у Tacotron даже при синтезе работает dropout, поэтому у каждой записи свой seed
        torch.manual_seed(zlib.crc32(utt_id.encode()) + 42)
        # подаём предыдущие кадры из записи, чтобы сохранить длину исходной mel
        inputs = (
            torch.tensor([tokens], device=device),
            torch.tensor([length], device=device),
            target,
            target.size(-1),
            torch.tensor([target.size(-1)], device=device),
        )
        _, prediction, _, _ = acoustic.hparams.model(inputs)
        torch.save(prediction[0].cpu(), output / f"{utt_id}.pt")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("data_dir", type=Path)
    parser.add_argument(
        "--device", default="cuda" if torch.cuda.is_available() else "cpu"
    )
    args = parser.parse_args()
    torch.manual_seed(42)
    prepare(args.data_dir, args.device)
