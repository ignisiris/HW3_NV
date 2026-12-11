# HW3 · Neural vocoder

HiFi-GAN learns to reconstruct LJSpeech waveforms from log-mel spectrograms. For text synthesis, SpeechBrain Tacotron2 predicts the mel input to the trained generator.

## Install and train

From the repository root with Python 3.11 or 3.12:

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
```

Extract LJSpeech 1.1 into `data/LJSpeech-1.1/wavs/` so that WAV files are directly inside `wavs/`. The training config reserves 100 recordings for validation.

```bash
python train.py
python train.py trainer.resume_from=checkpoint_last.pth
```

The V1 run writes its validation-selected generator to `saved/hifigan/model_best.pth`. The last checkpoint, training log and offline Comet files are in the same run directory. To extend training, set `trainer.n_epochs` to the desired total epoch count.

## Synthesize and evaluate

```bash
python synthesize.py 'text="The library opens on Monday."'
python synthesize.py resynthesize=data/LJSpeech-1.1/wavs/LJ001-0001.wav output_dir=outputs/resynth
python prepare_demo_dataset.py ~/Downloads/test_data.zip --output data/course
python synthesize.py datasets.data_dir=data/course output_dir=outputs/course
python calc_metrics.py outputs/course --output outputs/course.csv
```

Run the dataset preparation command once per output directory. It accepts a local ZIP or a public Yandex Disk link. For another run, set `checkpoint=saved/<run_name>/model_best.pth` in the synthesis command.

Based on the [course PyTorch template](https://github.com/Blinorot/pytorch_project_template/tree/example/asr). [MIT license](LICENSE).
