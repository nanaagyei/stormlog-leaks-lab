"""CIFAR-10 data loading with standard normalization."""

from torch.utils.data import DataLoader
from torchvision import datasets, transforms


CIFAR10_MEAN = (0.4914, 0.4822, 0.4465)
CIFAR10_STD = (0.2470, 0.2435, 0.2616)


def get_loaders(batch_size: int = 64, num_workers: int = 0):
    """Return (train_loader, val_loader) for CIFAR-10.

    Data is downloaded to ./data if not already present.
    num_workers defaults to 0 for deterministic MPS behavior.
    """
    train_transform = transforms.Compose([
        transforms.RandomCrop(32, padding=4),
        transforms.RandomHorizontalFlip(),
        transforms.ToTensor(),
        transforms.Normalize(CIFAR10_MEAN, CIFAR10_STD),
    ])

    val_transform = transforms.Compose([
        transforms.ToTensor(),
        transforms.Normalize(CIFAR10_MEAN, CIFAR10_STD),
    ])

    train_set = datasets.CIFAR10(
        root="./data", train=True, download=True, transform=train_transform,
    )
    val_set = datasets.CIFAR10(
        root="./data", train=False, download=True, transform=val_transform,
    )

    train_loader = DataLoader(
        train_set, batch_size=batch_size, shuffle=True, num_workers=num_workers,
    )
    val_loader = DataLoader(
        val_set, batch_size=batch_size, shuffle=False, num_workers=num_workers,
    )

    return train_loader, val_loader
