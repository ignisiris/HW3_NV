from pathlib import Path

import hydra
import soundfile as sf
import torch
from hydra.utils import instantiate

from src.model.checkpoint import load_generator


def load_converter(checkpoint, device):
    model, config = load_generator(checkpoint, device)
    features = instantiate(config["voice_features"], device=device)
    return model, features, config


@torch.inference_mode()
def convert_audio(model, features, content_path, speaker_path, sample_rate):
    audio = features.read(content_path, sample_rate)
    conditioning = features.content(audio, sample_rate, model.hop_length)
    converted, _, _ = model(**conditioning, speaker=features.reference(speaker_path))
    return converted[0, 0, : audio.size(-1)].cpu()


@hydra.main(version_base=None, config_path="src/configs", config_name="conversion")
def main(config):
    model, features, trained = load_converter(config.checkpoint, config.device)
    sample_rate = trained["mel"]["sample_rate"]
    converted = convert_audio(
        model, features, config.content, config.speaker, sample_rate
    )
    output = Path(config.output)
    output.parent.mkdir(exist_ok=True, parents=True)
    sf.write(output, converted.numpy(), sample_rate)


if __name__ == "__main__":
    main()
