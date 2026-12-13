import argparse
import hashlib
from pathlib import Path
from tempfile import TemporaryDirectory
from zipfile import ZipFile

from omegaconf import OmegaConf

from src.utils.io_utils import ROOT_PATH, download

MODELS_URL = (
    "https://drive.usercontent.google.com/download"
    "?id=1dJdP-xYtAi60ayBUY0XQpBXDEx9raPd8&export=download&confirm=t"
)
MODELS_SHA256 = "e9e9ace515cf43d4b9eff8ddcd8c264c033dcb2e50c056194c1f790624f14931"

VC_URL = (
    "https://drive.usercontent.google.com/download"
    "?id=10BSXGTt2fuZCFwQBuVzSpiogaPCHkZcW&export=download&confirm=t"
)
VC_SHA256 = "4d3540d7391495de2e198670f5eae97720c3770b75aaab73cff8fc24256c16a0"
ASR_URL = (
    "https://api.ngc.nvidia.com/v2/models/nvidia/nemo/"
    "stt_en_conformer_ctc_large_ls/versions/1.0.0/files/stt_en_conformer_ctc_large_ls.nemo"
)
ASR_SHA256 = "109e1c6036de5eb8caa74efc19efd2b42b7f49f845f34a57246aae2e10bd97f5"


def verify(path, sha256):
    with path.open("rb") as stream:
        if hashlib.file_digest(stream, "sha256").hexdigest() != sha256:
            raise ValueError(f"Не совпала контрольная сумма {path.name}")


def download_file(url, path, sha256):
    if path.is_file():
        verify(path, sha256)
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=path.parent) as tmp:
        target = Path(tmp) / path.name
        download(url, target)
        verify(target, sha256)
        target.replace(path)


def download_vc():
    config = OmegaConf.load(ROOT_PATH / "src/configs/conversion.yaml")
    download_file(VC_URL, ROOT_PATH / config.checkpoint, VC_SHA256)
    download_file(ASR_URL, ROOT_PATH / "asr.nemo", ASR_SHA256)


def download_vocoder():
    destination = ROOT_PATH / "saved" / "pretrained"
    archive_path = destination / "trained_models.zip"
    download_file(MODELS_URL, archive_path, MODELS_SHA256)
    with ZipFile(archive_path) as archive:
        for name in ("full_250k/epoch_308.pth", "full_250k/info.log"):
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
