"""Small ResNet-18 adapted for CIFAR-10 (32x32 inputs, 10 classes)."""

import torch.nn as nn
from torchvision.models import resnet18


def build_resnet() -> nn.Module:
    """Return a ResNet-18 modified for CIFAR-10.

    Changes from the ImageNet default:
      - conv1: 3x3, stride 1, padding 1 (instead of 7x7, stride 2, padding 3)
      - maxpool removed (replaced with Identity)
      - fc outputs 10 classes
    """
    model = resnet18(weights=None)
    model.conv1 = nn.Conv2d(3, 64, kernel_size=3, stride=1, padding=1, bias=False)
    model.maxpool = nn.Identity()
    model.fc = nn.Linear(512, 10)
    return model
