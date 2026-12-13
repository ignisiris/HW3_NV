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

Вместо `YANDEX_DISK_URL` укажите публичную ссылку на ZIP-архив с датасетом на Яндекс Диске.

```bash
python prepare_demo_dataset.py 'YANDEX_DISK_URL' --output data/course
python synthesize.py datasets.data_dir=data/course output_dir=results/course
```

### По тексту

```bash
python synthesize.py 'text="The library opens on Monday."' output_dir=results/prompt
```
