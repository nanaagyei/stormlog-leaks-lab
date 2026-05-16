"""Download CIFAR-10 dataset to ./data if not already cached."""

import sys
import os

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from shared.data import get_loaders


def main():
    print("Downloading CIFAR-10 (if not already cached)...")
    train_loader, val_loader = get_loaders()
    print(f"  Train batches: {len(train_loader)}")
    print(f"  Val batches:   {len(val_loader)}")
    print("CIFAR-10 ready in ./data")


if __name__ == "__main__":
    main()
