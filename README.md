# HW3 · Neural Vocoder

## Installation

Run from the repository root with Python 3.12.

```bash
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python download_resources.py
```

## Inference

### Dataset

Replace `YANDEX_DISK_URL` with the public link to the dataset ZIP.

```bash
python prepare_demo_dataset.py 'YANDEX_DISK_URL' --output data/course
python synthesize.py datasets.data_dir=data/course output_dir=results/course
```

### Text

```bash
python synthesize.py 'text="The library opens on Monday."' output_dir=results/prompt
```
