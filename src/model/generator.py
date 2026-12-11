from torch import nn
from torch.nn.utils.parametrizations import weight_norm


class ResidualBlock(nn.Module):
    def __init__(self, channels, kernel_size, dilations):
        super().__init__()
        self.layers = nn.ModuleList()
        for dilation in dilations:
            self.layers.append(
                nn.Sequential(
                    nn.LeakyReLU(0.1),
                    weight_norm(
                        nn.Conv1d(
                            channels,
                            channels,
                            kernel_size,
                            padding=((kernel_size - 1) // 2) * dilation,
                            dilation=dilation,
                        )
                    ),
                    nn.LeakyReLU(0.1),
                    weight_norm(
                        nn.Conv1d(
                            channels, channels, kernel_size, padding=kernel_size // 2
                        )
                    ),
                )
            )

    def forward(self, x):
        for layer in self.layers:
            x = x + layer(x)
        return x


class UpsamplingBlock(nn.Module):
    def __init__(self, in_channels, out_channels, rate, kernels, dilations):
        super().__init__()
        padding = rate // 2
        self.upsample = nn.Sequential(
            nn.LeakyReLU(0.1),
            weight_norm(
                nn.ConvTranspose1d(
                    in_channels,
                    out_channels,
                    kernel_size=rate + 2 * padding,
                    stride=rate,
                    padding=padding,
                )
            ),
        )
        self.branches = nn.ModuleList(
            [ResidualBlock(out_channels, kernel, dilations) for kernel in kernels]
        )

    def forward(self, x):
        x = self.upsample(x)
        return sum(block(x) for block in self.branches) / len(self.branches)


class Generator(nn.Module):
    def __init__(
        self,
        n_mels=80,
        channels=512,
        upsample_rates=(8, 8, 2, 2),
        residual_kernels=(3, 7, 11),
        dilations=(1, 3, 5),
    ):
        super().__init__()
        self.input_conv = weight_norm(nn.Conv1d(n_mels, channels, 7, padding=3))
        self.blocks = nn.ModuleList()
        for rate in upsample_rates:
            self.blocks.append(
                UpsamplingBlock(
                    channels, channels // 2, rate, residual_kernels, dilations
                )
            )
            channels = channels // 2
        self.output_conv = nn.Sequential(
            nn.LeakyReLU(0.1),
            weight_norm(nn.Conv1d(channels, 1, 7, padding=3)),
            nn.Tanh(),
        )

    def forward(self, mel):
        x = self.input_conv(mel)
        for block in self.blocks:
            x = block(x)
        return self.output_conv(x)
