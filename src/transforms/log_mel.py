import torch.nn.functional as F
import torchaudio
from torch import nn


class LogMel(nn.Module):
    def __init__(
        self,
        sample_rate,
        n_mels,
        n_fft,
        win_length,
        hop_length,
        f_min,
        f_max,
        eps,
    ):
        super().__init__()
        self.sample_rate = sample_rate
        self.eps = eps
        self.mel = torchaudio.transforms.MelSpectrogram(
            sample_rate=sample_rate,
            n_mels=n_mels,
            n_fft=n_fft,
            win_length=win_length,
            hop_length=hop_length,
            f_min=f_min,
            f_max=f_max,
            power=1,
            norm="slaney",
            mel_scale="slaney",
        )

    def forward(self, audio):
        length = audio.size(-1)
        if length <= self.mel.n_fft // 2:
            audio = F.pad(audio, (0, self.mel.n_fft // 2 + 1 - length))
        features = self.mel(audio)[..., : length // self.mel.hop_length + 1]
        return features.clamp_min(self.eps).log()
