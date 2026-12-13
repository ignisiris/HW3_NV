import hashlib
import os
from pathlib import Path
from tempfile import TemporaryDirectory
from zipfile import ZipFile

from prepare_demo_dataset import download
from src.utils.io_utils import ROOT_PATH

MODELS_URL = os.environ.get("HW3_MODELS_URL", "")
MODELS_SHA256 = "e9e9ace515cf43d4b9eff8ddcd8c264c033dcb2e50c056194c1f790624f14931"


def download_vocoder():
    destination = ROOT_PATH / "saved" / "pretrained"
    archive_path = destination / "trained_models.zip"
    destination.mkdir(parents=True, exist_ok=True)
    if not archive_path.exists():
        if not MODELS_URL:
            raise ValueError("Укажите ссылку на архив в HW3_MODELS_URL")
        with TemporaryDirectory(dir=destination) as tmp:
            target = Path(tmp) / archive_path.name
            download(MODELS_URL, target)
            with target.open("rb") as stream:
                if hashlib.file_digest(stream, "sha256").hexdigest() != MODELS_SHA256:
                    raise ValueError("Не совпала контрольная сумма архива моделей")
            target.replace(archive_path)
    with ZipFile(archive_path) as archive:
        for name in archive.namelist():
            if not (destination / name).exists():
                archive.extract(name, destination)


if __name__ == "__main__":
    download_vocoder()
