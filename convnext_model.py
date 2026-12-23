import torch
import torch.nn as nn
from torchvision.models import convnext_tiny


class ConvNeXtSegmentation(nn.Module):

    def __init__(self, pretrained=False):
        super().__init__()

        self.backbone = convnext_tiny(
            weights=None
        ).features

        self.decoder = nn.Sequential(
            nn.Conv2d(768, 256, 3, padding=1),
            nn.BatchNorm2d(256),
            nn.ReLU(inplace=True),

            nn.Upsample(scale_factor=2, mode="bilinear",
                        align_corners=False),

            nn.Conv2d(256, 128, 3, padding=1),
            nn.BatchNorm2d(128),
            nn.ReLU(inplace=True),

            nn.Upsample(scale_factor=2, mode="bilinear",
                        align_corners=False),

            nn.Conv2d(128, 64, 3, padding=1),
            nn.BatchNorm2d(64),
            nn.ReLU(inplace=True),

            nn.Upsample(scale_factor=2, mode="bilinear",
                        align_corners=False),

            nn.Conv2d(64, 32, 3, padding=1),
            nn.BatchNorm2d(32),
            nn.ReLU(inplace=True),

            nn.Upsample(scale_factor=2, mode="bilinear",
                        align_corners=False),

            nn.Conv2d(32, 16, 3, padding=1),
            nn.BatchNorm2d(16),
            nn.ReLU(inplace=True),

            nn.Upsample(scale_factor=2, mode="bilinear",
                        align_corners=False),

            nn.Conv2d(16, 1, 1)
        )

    def forward(self, x):
        x = self.backbone(x)
        x = self.decoder(x)
        return x