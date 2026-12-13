# HW3 · Neural Vocoder

## Installation

Run from the repository root with Python 3.12.

```bash
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
```

Extract [LJSpeech 1.1](https://keithito.com/LJ-Speech-Dataset/) into `data/LJSpeech-1.1/` so that WAV files are in `data/LJSpeech-1.1/wavs/`. Train the vocoder to create the default checkpoint at `saved/hifigan/model_best.pth`.

```bash
python train.py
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
