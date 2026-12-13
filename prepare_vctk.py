from pathlib import Path

import hydra
import torch
from hydra.utils import instantiate
from tqdm import tqdm


@hydra.main(version_base=None, config_path="src/configs", config_name="prepare_vctk")
def main(config):
    source = Path(config.data_dir) / "wav48_silence_trimmed"
    paths = sorted(
        path
        for path in source.glob("*/*")
        if path.suffix.lower() in {".flac", ".wav"} and "_mic2" not in path.stem
    )
    if not paths:
        raise FileNotFoundError(f"No VCTK microphone-one recordings in {source}")
    features = instantiate(config.voice_features, device=config.device)
    output = Path(config.output)
    output.mkdir(parents=True, exist_ok=True)
    embeddings = {}
    for path in tqdm(paths, desc="VCTK"):
        audio = features.read(path, config.mel.sample_rate)
        conditioning = features.content(
            audio, config.mel.sample_rate, config.hop_length
        )
        directory = output / path.parent.name
        directory.mkdir(exist_ok=True)
        torch.save(
            {
                "audio": audio.cpu(),
                "content": conditioning["content"][0].cpu().half(),
                "pitch": conditioning["pitch"][0].cpu(),
            },
            directory / (path.stem + ".pt"),
        )
        embeddings[path.stem] = features.reference(path)[0].cpu()
    torch.save(embeddings, output / "speakers.pt")


if __name__ == "__main__":
    main()
