# HW3 · Neural Vocoder

## Установка

Команды запускаются из корня проекта с Python 3.12.

```bash
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python download_resources.py
```

## Синтез речи

### На датасете

```bash
python prepare_demo_dataset.py 'https://disk.360.yandex.ru/d/Mzh9T9OEZKSsww' --output data/course
python synthesize.py datasets.data_dir=data/course output_dir=results/course
```

### По тексту

```bash
python synthesize.py 'text="The library opens on Monday."' output_dir=results/prompt
```

## Перенос голоса

В `content` укажите запись с нужными словами, в `speaker` — образец голоса.

```bash
python -m pip install -r requirements-vc.txt
python download_resources.py --vc
python convert.py content=data/course/gt_audio/termen.wav speaker=data/course/gt_audio/dla.wav
```
