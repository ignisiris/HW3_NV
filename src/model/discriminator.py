import torch.nn.functional as F
from torch import nn
from torch.nn.utils.parametrizations import spectral_norm, weight_norm


class PeriodDiscriminator(nn.Module):
    def __init__(self, period, channels):
        super().__init__()
        self.period = period
        self.layers = nn.ModuleList()
        in_channels = 1
        for index, out_channels in enumerate(channels):
            stride = 1 if index == len(channels) - 1 else 3
            layer = nn.Conv2d(
                in_channels, out_channels, (5, 1), stride=(stride, 1), padding=(2, 0)
            )
            self.layers.append(nn.Sequential(weight_norm(layer), nn.LeakyReLU(0.1)))
            in_channels = out_channels
        self.output_conv = weight_norm(
            nn.Conv2d(in_channels, 1, (3, 1), padding=(1, 0))
        )

    def forward(self, audio):
        batch, channels, length = audio.shape
        pad = -length % self.period
        if pad:
            mode = "reflect" if length > pad else "replicate"
            audio = F.pad(audio, (0, pad), mode=mode)
        x = audio.reshape(batch, channels, -1, self.period)
        features = []
        for layer in self.layers:
            x = layer(x)
            features.append(x)
        return self.output_conv(x).flatten(1), features


class ScaleDiscriminator(nn.Module):
    def __init__(self, channels, groups, normalize):
        super().__init__()
        self.layers = nn.ModuleList()
        in_channels = 1
        kernels = (15, 41, 41, 41, 41, 41, 5)
        strides = (1, 2, 2, 4, 4, 1, 1)
        for width, kernel, stride, group in zip(
            channels, kernels, strides, groups, strict=True
        ):
            layer = nn.Conv1d(
                in_channels,
                width,
                kernel,
                stride=stride,
                padding=kernel // 2,
                groups=group,
            )
            self.layers.append(nn.Sequential(normalize(layer), nn.LeakyReLU(0.1)))
            in_channels = width
        self.output_conv = normalize(nn.Conv1d(in_channels, 1, 3, padding=1))

    def forward(self, audio):
        x = audio
        features = []
        for layer in self.layers:
            x = layer(x)
            features.append(x)
        return self.output_conv(x).flatten(1), features


class Discriminator(nn.Module):
    def __init__(
        self,
        periods=(2, 3, 5, 7, 11),
        period_channels=(32, 128, 512, 1024, 1024),
        scales=3,
        scale_channels=(128, 128, 256, 512, 1024, 1024, 1024),
        scale_groups=(1, 4, 16, 16, 16, 16, 1),
    ):
        super().__init__()
        self.period_blocks = nn.ModuleList(
            [PeriodDiscriminator(period, period_channels) for period in periods]
        )
        self.scale_blocks = nn.ModuleList()
        for index in range(scales):
            normalize = spectral_norm if index == 0 else weight_norm
            self.scale_blocks.append(
                ScaleDiscriminator(scale_channels, scale_groups, normalize)
            )
        self.pool = nn.AvgPool1d(4, stride=2, padding=2)

    def forward(self, audio):
        outputs = [block(audio) for block in self.period_blocks]
        for index, block in enumerate(self.scale_blocks):
            if index:
                audio = self.pool(audio)
            outputs.append(block(audio))
        return outputs
