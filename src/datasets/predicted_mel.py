from pathlib import Path

import torch
import torch.nn.functional as F

from src.datasets.ljspeech import LJSpeechDataset


class PredictedMelDataset(LJSpeechDataset):
    def __init__(self, data_dir, **kwargs):
        super().__init__(data_dir=data_dir, **kwargs)
        self.mel_dir = Path(data_dir) / "predicted_mels"

    def __getitem__(self, ind):
        item, frame = self.get_segment(ind)
        mel = torch.load(self.mel_dir / f"{item['utterance_id']}.pt", weights_only=True)
        n_frames = self.segment_size // self.hop_length + 1
        crop = mel[:, frame : frame + n_frames]
        item["conditioning"] = {
            "mel": F.pad(crop, (0, n_frames - crop.size(-1)), value=-11.512925)
        }
        return item
