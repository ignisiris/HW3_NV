from pathlib import Path

import torch
import torch.nn.functional as F
from torch.utils.data import Dataset

from src.datasets.audio import sample_segment


class VCTKDataset(Dataset):
    def __init__(
        self,
        data_dir,
        split,
        val_speakers,
        segment_size,
        hop_length,
        pitch_per_frame,
        test_speakers=(),
    ):
        root = Path(data_dir)
        self.is_train = split == "train"
        self.hop_length = hop_length
        self.segment_size = segment_size
        if segment_size % hop_length:
            raise ValueError("segment_size must be a multiple of hop_length")
        self.frames = segment_size // hop_length
        self.pitch_per_frame = pitch_per_frame
        self.embeddings = torch.load(root / "speakers.pt", weights_only=True)
        self.items = []
        for directory in sorted(root.iterdir()):
            if not directory.is_dir() or directory.name in test_speakers:
                continue
            speaker_split = "val" if directory.name in val_speakers else "train"
            if speaker_split != split:
                continue
            recordings = sorted(directory.glob("*.pt"))
            for path, reference in zip(recordings, recordings[1:] + recordings[:1]):
                self.items.append((path, reference.stem))

    def __len__(self):
        return len(self.items)

    def __getitem__(self, ind):
        path, reference = self.items[ind]
        sample = torch.load(path, weights_only=True)
        audio, frame = sample_segment(
            sample["audio"], self.segment_size, self.hop_length, self.is_train
        )

        def crop(features, rate=1):
            start = frame * rate
            size = self.frames * rate
            segment = features[:, start : start + size]
            return F.pad(segment, (0, size - segment.size(-1)))

        return {
            "audio": audio,
            "conditioning": {
                "content": crop(sample["content"]).float(),
                "pitch": crop(sample["pitch"], self.pitch_per_frame),
                "speaker": self.embeddings[reference],
            },
            "utterance_id": path.stem,
        }
