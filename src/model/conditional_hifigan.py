from math import prod

import torch
import torch.nn.functional as F
from torch import nn

from src.model.generator import Generator


class PitchEncoder(nn.Module):
    def __init__(self, channels):
        super().__init__()
        layers = []
        in_channels = 2
        for stride in (1, 2, 2):
            layers.extend(
                [
                    nn.Conv1d(in_channels, channels, 3, stride=stride, padding=1),
                    nn.InstanceNorm1d(channels, affine=True),
                    nn.LeakyReLU(0.1),
                ]
            )
            in_channels = channels
        self.layers = nn.Sequential(*layers)

    def forward(self, pitch):
        return self.layers(pitch)


class SpeakerEncoder(nn.Module):
    def __init__(self, input_dim, speaker_dim):
        super().__init__()
        self.layers = nn.ModuleList(nn.Linear(input_dim, input_dim) for _ in range(4))
        self.output = nn.Linear(input_dim, 2 * speaker_dim)

    def forward(self, speaker):
        x = F.layer_norm(speaker, (speaker.size(-1),))
        for layer in self.layers:
            x = x + F.leaky_relu(layer(x), 0.1)
        mean, log_var = self.output(x).chunk(2, dim=1)
        if self.training:
            speaker = mean + torch.randn_like(mean) * (0.5 * log_var).exp()
        else:
            speaker = mean
        return speaker, mean, log_var


class ConditionalHiFiGAN(Generator):
    def __init__(self, feature_dim, pitch_dim, reference_dim, speaker_dim, **generator):
        super().__init__(
            n_mels=feature_dim + pitch_dim,
            speaker_dim=speaker_dim,
            output_bias=False,
            **generator
        )
        self.hop_length = prod(generator["upsample_rates"])
        self.pitch_encoder = PitchEncoder(pitch_dim)
        self.speaker_encoder = SpeakerEncoder(reference_dim, speaker_dim)

    def forward(self, content, pitch, speaker):
        pitch = self.pitch_encoder(pitch)
        speaker, mean, log_var = self.speaker_encoder(speaker)
        audio = super().forward(torch.cat((content, pitch), dim=1), speaker)
        return audio, mean, log_var
