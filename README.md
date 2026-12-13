# HW3 · Neural Vocoder

[Отчёт в Comet](https://www.comet.com/ignisiris/hw3-neural-vocoder/reports/LaNShj981AdUo1wspEFwkHAa5) · [Демо в Colab](https://colab.research.google.com/github/ignisiris/HW3_NV/blob/example/asr/Demo.ipynb) · [Спектрограммы](report/figures.md)

## Установка

Запускайте команды из корня проекта. Понадобятся Python 3.12 и `curl`.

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
python calc_metrics.py results/course
```

### По тексту

```bash
python synthesize.py 'text="The library opens on Monday."' output_dir=results/prompt
```

## Перенос голоса

Сначала скачайте датасет командой выше. Укажите путь к фразе в `content` и путь к образцу голоса в `speaker`.

```bash
python download_resources.py --vc
python convert.py content=data/course/gt_audio/termen.wav speaker=data/course/gt_audio/dla.wav
```

Для пяти записей курса скрипт ниже создаёт все 20 пар из отчёта и считает NISQA и косинусное сходство эмбеддингов ECAPA.

```bash
python -m report.evaluate_vc
```

Аудио и `results.csv` сохранятся в `results/vc`.

## Обучение

Распакуйте LJSpeech в `data/LJSpeech-1.1`. Для сравнения с полной моделью во втором запуске отключите MPD.

```bash
python train.py trainer.n_epochs=308 trainer.max_steps=250000
python train.py trainer.n_epochs=308 trainer.max_steps=250000 'discriminator.periods=[]' writer.run_name=msd_only
```

Дообучение и контроль начинаются с одного чекпоинта HiFi-GAN. В контрольном запуске меняется только обучающая выборка. Для сравнения в отчёте я брала `checkpoint_last.pth` из `saved/adapted` и `saved/control` после 10 эпох.

```bash
python prepare_predicted_mels.py data/LJSpeech-1.1
python train.py datasets=predicted_mel trainer.init_from=saved/pretrained/full_250k/epoch_308.pth trainer.n_epochs=10 optimizer.lr=0.00005 writer.run_name=adapted
python train.py datasets=predicted_mel datasets.train._target_=src.datasets.LJSpeechDataset trainer.init_from=saved/pretrained/full_250k/epoch_308.pth trainer.n_epochs=10 optimizer.lr=0.00005 writer.run_name=control
```

Для HiFi-VC скачайте веса из раздела «Перенос голоса». Распакуйте VCTK 0.92 в `data/VCTK-Corpus-0.92`. В демо используется 40-я эпоха.

```bash
python prepare_vctk.py device=cuda
python train.py --config-name=vc_paper trainer.n_epochs=40 writer.run_name=vc_train
```

Лог HiFi-GAN лежит в `saved/pretrained/full_250k/info.log` после скачивания весов. [Лог HiFi-VC за 40 эпох](report/hifivc_epoch40.log) входит в репозиторий.
