import argparse
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from hydra.utils import instantiate
from omegaconf import OmegaConf
from torchaudio.functional import resample

from src.datasets.audio import load_audio
from src.utils.io_utils import ROOT_PATH


def compare(reference, generated, output):
    frontend = instantiate(OmegaConf.load(ROOT_PATH / "src/configs/mel/ljspeech.yaml"))
    figure, axes = plt.subplots(2, 2, figsize=(12, 6), sharex=True, sharey="row")
    levels = []
    end = 0
    for i, (path, title) in enumerate(
        [(reference, "Original"), (generated, "Synthesized")]
    ):
        audio, rate = load_audio(path)
        wave = audio[0].numpy()
        axes[0, i].plot(np.arange(len(wave)) / rate, wave, linewidth=0.4)
        axes[0, i].set_title(title)
        signal = resample(audio, rate, frontend.sample_rate)
        mel = frontend(signal)[0].numpy()
        duration = len(wave) / rate
        end = max(end, duration)
        levels.append(
            axes[1, i].imshow(
                mel,
                origin="lower",
                aspect="auto",
                interpolation="nearest",
                extent=(0, duration, 0, mel.shape[0]),
                cmap="magma",
            )
        )
        axes[1, i].set_xlabel("Time (s)")
    low = min(im.get_array().min() for im in levels)
    high = max(im.get_array().max() for im in levels)
    for im in levels:
        im.set_clim(low, high)
    axes[0, 0].set_ylabel("Amplitude")
    axes[1, 0].set_ylabel("Mel bin")
    axes[0, 0].set_xlim(0, end)
    figure.suptitle(reference.stem)
    figure.tight_layout()
    output.parent.mkdir(exist_ok=True, parents=True)
    figure.savefig(output, dpi=150)
    plt.close(figure)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("reference", type=Path)
    parser.add_argument("generated", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    compare(args.reference, args.generated, args.output)
