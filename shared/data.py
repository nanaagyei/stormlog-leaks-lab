"""CIFAR-10 data loading with standard normalization."""

from torch.utils.data import DataLoader, Subset
from torchvision import datasets, transforms


CIFAR10_MEAN = (0.4914, 0.4822, 0.4465)
CIFAR10_STD = (0.2470, 0.2435, 0.2616)

# Use 10k training samples to keep total wall clock under 10 min.
# This is enough for leaks to be clearly visible in memory profiles.
DEFAULT_TRAIN_SAMPLES = 10000


def get_loaders(
    batch_size: int = 128,
    num_workers: int = 0,
    max_train_samples: int = DEFAULT_TRAIN_SAMPLES,
):
    """Return (train_loader, val_loader) for CIFAR-10.

    Data is downloaded to ./data if not already present.
    num_workers defaults to 0 for deterministic MPS behavior.
    max_train_samples limits training set size (default 10k) to keep
    total wall clock under 10 min across all 9 runs.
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

    if max_train_samples and max_train_samples < len(train_set):
        train_set = Subset(train_set, range(max_train_samples))

    train_loader = DataLoader(
        train_set, batch_size=batch_size, shuffle=True, num_workers=num_workers,
    )
    val_loader = DataLoader(
        val_set, batch_size=batch_size, shuffle=False, num_workers=num_workers,
    )

    return train_loader, val_loader
