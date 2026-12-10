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
        features = self.mel(audio)
        return features.clamp_min(self.eps).log()
