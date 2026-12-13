import argparse
import hashlib
import subprocess
from pathlib import Path
from tempfile import TemporaryDirectory
from zipfile import ZipFile

from omegaconf import OmegaConf

from prepare_demo_dataset import download
from src.utils.io_utils import ROOT_PATH

MODELS_URL = (
    "https://drive.usercontent.google.com/download"
    "?id=1dJdP-xYtAi60ayBUY0XQpBXDEx9raPd8&export=download&confirm=t"
)
MODELS_SHA256 = "e9e9ace515cf43d4b9eff8ddcd8c264c033dcb2e50c056194c1f790624f14931"

VC_URL = ""
ASR_URL = (
    "https://api.ngc.nvidia.com/v2/models/nvidia/nemo/"
    "stt_en_conformer_ctc_large_ls/versions/1.0.0/files/stt_en_conformer_ctc_large_ls.nemo"
)
ASR_SHA256 = "109e1c6036de5eb8caa74efc19efd2b42b7f49f845f34a57246aae2e10bd97f5"


def check_asr(path):
    with path.open("rb") as stream:
        if hashlib.file_digest(stream, "sha256").hexdigest() != ASR_SHA256:
            raise ValueError(f"Не совпала контрольная сумма {path.name}")


def check_vc(path):
    import torch

    from src.model.conditional_hifigan import ConditionalHiFiGAN

    state = torch.load(path, map_location="cpu", weights_only=True)
    config = dict(state["config"]["model"])
    if config.pop("_target_") != "src.model.conditional_hifigan.ConditionalHiFiGAN":
        raise ValueError("Ожидались веса ConditionalHiFiGAN")
    ConditionalHiFiGAN(**config).load_state_dict(state["generator"])


def download_file(url, path, check):
    if path.is_file():
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=path.parent) as tmp:
        target = Path(tmp) / path.name
        download(url, target)
        check(target)
        target.replace(path)


def download_vc():
    config = OmegaConf.load(ROOT_PATH / "src/configs/conversion.yaml")
    checkpoint = ROOT_PATH / config.checkpoint
    if not VC_URL and not checkpoint.is_file():
        print("Веса HiFi-VC пока недоступны")
        return
    download_file(VC_URL, checkpoint, check_vc)
    download_file(ASR_URL, ROOT_PATH / "asr.nemo", check_asr)


def download_vocoder():
    destination = ROOT_PATH / "saved" / "pretrained"
    archive_path = destination / "trained_models.zip"
    destination.mkdir(parents=True, exist_ok=True)
    if not archive_path.exists():
        with TemporaryDirectory(dir=destination) as tmp:
            target = Path(tmp) / archive_path.name
            subprocess.run(["curl", "-fsSL", MODELS_URL, "-o", target], check=True)
            with target.open("rb") as stream:
                if hashlib.file_digest(stream, "sha256").hexdigest() != MODELS_SHA256:
                    raise ValueError("Не совпала контрольная сумма архива моделей")
            target.replace(archive_path)
    with ZipFile(archive_path) as archive:
        for name in archive.namelist():
            if not (destination / name).exists():
                archive.extract(name, destination)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--vc", action="store_true")
    if parser.parse_args().vc:
        download_vc()
        return
    download_vocoder()


if __name__ == "__main__":
    main()
