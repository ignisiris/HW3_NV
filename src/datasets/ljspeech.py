import random
from pathlib import Path

import torchaudio
from torch.utils.data import Dataset

from src.datasets.audio import load_audio, sample_segment


class LJSpeechDataset(Dataset):
    def __init__(
        self, data_dir, split, sample_rate, segment_size, hop_length, val_size, seed
    ):
        paths = sorted((Path(data_dir) / "wavs").glob("*.wav"))
        if not 0 < val_size < len(paths):
            raise ValueError(f"{len(paths)} recordings for val_size={val_size}")
        random.Random(seed).shuffle(paths)
        self.is_train = split == "train"
        self.paths = paths[val_size:] if self.is_train else paths[:val_size]
        self.sample_rate = sample_rate
        self.segment_size = segment_size
        self.hop_length = hop_length

    def __len__(self):
        return len(self.paths)

    def get_segment(self, index):
        path = self.paths[index]
        audio, sr = load_audio(path)
        audio = torchaudio.functional.resample(audio, sr, self.sample_rate)
        segment, frame = sample_segment(
            audio, self.segment_size, self.hop_length, self.is_train
        )
        return {"audio": segment, "utterance_id": path.stem}, frame

    def __getitem__(self, ind):
        item, _ = self.get_segment(ind)
        return item
