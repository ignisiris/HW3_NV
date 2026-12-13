import argparse
import json
import shutil
import tempfile
from pathlib import Path
from urllib.parse import urlencode, urlparse
from urllib.request import urlopen
from zipfile import ZipFile

from src.utils.io_utils import ROOT_PATH


def download(url, output):
    if urlparse(url).hostname in {
        "yadi.sk",
        "disk.yandex.ru",
        "disk.yandex.com",
        "disk.360.yandex.ru",
    }:
        query = urlencode({"public_key": url})
        url = f"https://cloud-api.yandex.net/v1/disk/public/resources/download?{query}"
    if urlparse(url).hostname == "cloud-api.yandex.net":
        with urlopen(url, timeout=120) as response:
            url = json.load(response)["href"]
    with urlopen(url, timeout=120) as source, output.open("wb") as target:
        shutil.copyfileobj(source, target)


def prepare_dataset(source, output):
    output = Path(output)
    if output.exists() and any(output.iterdir()):
        raise FileExistsError(f"В папке {output} уже есть файлы. Укажите пустую папку")
    output.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=output.parent) as tmp:
        tmp = Path(tmp)
        if urlparse(source).scheme:
            archive = tmp / "dataset.zip"
            download(source, archive)
        else:
            archive = Path(source)
        with ZipFile(archive) as dataset:
            dataset.extractall(tmp / "dataset")
        (root,) = (
            p.parent
            for p in (tmp / "dataset").rglob("transcriptions")
            if "__MACOSX" not in p.parts and any(p.glob("*.txt"))
        )
        shutil.copytree(root, output, dirs_exist_ok=True)
    return output.resolve()


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("source")
    parser.add_argument("--output", type=Path, default=ROOT_PATH / "data/demo_input")
    args = parser.parse_args()
    print(prepare_dataset(args.source, args.output))
