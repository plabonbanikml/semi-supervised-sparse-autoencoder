import numpy as np
from torch.utils.data import DataLoader, Subset
from torchvision import datasets, transforms


def get_mnist_dataloaders(
    data_dir: str = "./data",
    labeled_per_class: int = 100,
    batch_size: int = 128,
    seed: int = 42,
) -> dict[str, DataLoader]:
    """Load MNIST and create unlabeled, stratified labeled, and test DataLoaders."""
    if labeled_per_class < 1:
        raise ValueError("labeled_per_class must be at least 1")
    if batch_size < 1:
        raise ValueError("batch_size must be at least 1")

    transform = transforms.Compose(
        [
            transforms.ToTensor(),
            transforms.Lambda(lambda x: x.view(-1)),
        ]
    )

    train_dataset = datasets.MNIST(
        root=data_dir, train=True, download=True, transform=transform
    )
    targets = np.asarray(train_dataset.targets)
    class_counts = np.bincount(targets, minlength=10)
    if np.any(class_counts[:10] <= labeled_per_class):
        raise ValueError(
            "labeled_per_class must leave at least one unlabeled example "
            "in every digit class"
        )

    test_dataset = datasets.MNIST(
        root=data_dir, train=False, download=True, transform=transform
    )

    rng = np.random.default_rng(seed)

    labeled_indices: list[int] = []
    unlabeled_indices: list[int] = []

    for digit in range(10):
        digit_idx = np.where(targets == digit)[0]
        rng.shuffle(digit_idx)
        labeled_indices.extend(digit_idx[:labeled_per_class].tolist())
        unlabeled_indices.extend(digit_idx[labeled_per_class:].tolist())

    rng.shuffle(labeled_indices)
    rng.shuffle(unlabeled_indices)

    labeled_subset = Subset(train_dataset, labeled_indices)
    unlabeled_subset = Subset(train_dataset, unlabeled_indices)

    return {
        "unlabeled": DataLoader(unlabeled_subset, batch_size=batch_size, shuffle=True),
        "full_train": DataLoader(train_dataset, batch_size=batch_size, shuffle=True),
        "labeled": DataLoader(labeled_subset, batch_size=64, shuffle=True),
        "test": DataLoader(test_dataset, batch_size=256, shuffle=False),
    }
