from pathlib import Path

import hydra
import soundfile as sf
import torch
import torchaudio
from hydra.utils import instantiate

from src.datasets.audio import load_audio
from src.model.checkpoint import load_generator
from src.utils.init_utils import resolve_device


def audio_paths(source):
    source = Path(source)
    if source.is_file():
        return [source]
    root = source / "audio" if (source / "audio").is_dir() else source
    paths = sorted(
        p
        for p in root.iterdir()
        if p.is_file() and p.suffix.lower() in {".wav", ".flac", ".ogg", ".mp3"}
    )
    if not paths:
        raise FileNotFoundError(f"No audio files in {root}")
    if len({p.stem for p in paths}) != len(paths):
        raise ValueError(f"Audio filenames must have unique utterance IDs in {root}")
    return paths


def save_audio(path, audio, sample_rate):
    sf.write(path, audio.reshape(-1).cpu().numpy(), sample_rate)


def generate_audio(generator, frontend, mel, lowpass):
    audio = generator(mel)
    if not lowpass:
        return audio
    rate = frontend.sample_rate
    band_rate = round(2 * frontend.mel.mel_scale.f_max)
    band = torchaudio.functional.resample(audio, rate, band_rate)
    return torchaudio.functional.resample(band, band_rate, rate)[..., : audio.size(-1)]


def resynthesize(generator, frontend, source, output_dir, device, lowpass):
    sample_rate = frontend.sample_rate
    paths = audio_paths(source)
    for path in paths:
        output = output_dir / (path.stem + ".wav")
        if output.resolve() == path.resolve():
            raise ValueError(f"Choose an output directory separate from {path.parent}")
        audio, sr = load_audio(path)
        original_length = audio.size(-1)
        audio = torchaudio.functional.resample(audio, sr, sample_rate)
        mel = frontend(audio.to(device))
        generated = generate_audio(generator, frontend, mel, lowpass)[
            0, :, : audio.size(-1)
        ].cpu()
        generated = torchaudio.functional.resample(generated, sample_rate, sr)
        save_audio(output, generated[..., :original_length], sr)


@hydra.main(version_base=None, config_path="src/configs", config_name="inference")
@torch.inference_mode()
def main(config):
    if config.text is not None and config.resynthesize is not None:
        raise ValueError("Choose either text or resynthesize")
    torch.manual_seed(config.seed)
    device = resolve_device(config.device)

    generator, training_config = load_generator(config.checkpoint, device)

    output_dir = Path(config.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    frontend = instantiate(training_config["mel"]).to(device).eval()
    if config.resynthesize is not None:
        resynthesize(
            generator,
            frontend,
            config.resynthesize,
            output_dir,
            device,
            config.lowpass,
        )
        return

    if config.text is not None:
        dataset = [{"utterance_id": "prompt", "text": str(config.text)}]
    elif config.datasets.data_dir is not None:
        dataset = instantiate(config.datasets)
    else:
        raise ValueError("Specify text, datasets.data_dir or resynthesize")
    acoustic = instantiate(config.acoustic, device=device)
    for item in dataset:
        mel = acoustic(item["text"])
        audio = generate_audio(generator, frontend, mel, config.lowpass)
        save_audio(
            output_dir / (item["utterance_id"] + ".wav"), audio, frontend.sample_rate
        )


if __name__ == "__main__":
    main()
