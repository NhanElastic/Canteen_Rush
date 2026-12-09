import torch
import torch.nn as nn
from training.models.audio_frontend import LogMelExtractor, SpecAugment

class DSConvBlock(nn.Module):
    def __init__(self, channels: int, stride: int = 1, t_dilation: int = 1):
        super().__init__()
        self.depthwise = nn.Sequential(
            nn.Conv2d(channels, channels, kernel_size=3, stride=stride,
                      padding=(1, t_dilation), dilation=(1, t_dilation),
                      groups=channels, bias=False),
            nn.BatchNorm2d(channels),
            nn.ReLU(inplace=True),
        )
        self.pointwise = nn.Sequential(
            nn.Conv2d(channels, channels, kernel_size=1, bias=False),
            nn.BatchNorm2d(channels),
            nn.ReLU(inplace=True),
        )

    def forward(self, x):
        return self.pointwise(self.depthwise(x))


class DSCNN(nn.Module):
    def __init__(self, num_classes: int, channels: int = 128):
        super().__init__()
        self.frontend = LogMelExtractor(use_inst_norm=True)
        self.spec_aug = SpecAugment()
        self.stem = nn.Sequential(
            nn.Conv2d(1, channels, kernel_size=(4, 10), stride=(2, 2), padding=(1, 4), bias=False),
            nn.BatchNorm2d(channels),
            nn.ReLU(inplace=True),
        )
        self.blocks = nn.Sequential(
            DSConvBlock(channels, stride=1, t_dilation=1),
            DSConvBlock(channels, stride=2, t_dilation=1),
            DSConvBlock(channels, stride=1, t_dilation=2),
            DSConvBlock(channels, stride=1, t_dilation=4),
        )
        self.avg = nn.AdaptiveAvgPool2d(1)
        self.max = nn.AdaptiveMaxPool2d(1)
        self.head = nn.Sequential(
            nn.Dropout(0.3),
            nn.Linear(channels * 2, num_classes),
        )

    def forward(self, waveform):
        feat = self.blocks(self.stem(self.spec_aug(self.frontend(waveform))))
        pooled = torch.cat([self.avg(feat), self.max(feat)], dim=1).flatten(1)
        return self.head(pooled)