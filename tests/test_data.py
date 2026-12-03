import unittest
from unittest.mock import Mock, patch

import numpy as np

from src.data import get_mnist_dataloaders


class _FakeMNIST:
    def __init__(self, targets: np.ndarray) -> None:
        self.targets = targets

    def __len__(self) -> int:
        return len(self.targets)

    def __getitem__(self, index: int) -> tuple[np.ndarray, int]:
        return np.zeros(784), int(self.targets[index])


class GetMNISTDataLoadersTests(unittest.TestCase):
    @patch("src.data.datasets.MNIST")
    def test_rejects_nonpositive_labeled_count_before_download(
        self, mnist: Mock
    ) -> None:
        for labeled_per_class in (0, -1):
            with self.subTest(labeled_per_class=labeled_per_class):
                with self.assertRaisesRegex(ValueError, "at least 1"):
                    get_mnist_dataloaders(labeled_per_class=labeled_per_class)

        mnist.assert_not_called()

    @patch("src.data.datasets.MNIST")
    def test_rejects_nonpositive_batch_size_before_download(
        self, mnist: Mock
    ) -> None:
        with self.assertRaisesRegex(ValueError, "batch_size"):
            get_mnist_dataloaders(batch_size=0)

        mnist.assert_not_called()

    @patch("src.data.datasets.MNIST")
    def test_requires_an_unlabeled_example_for_each_digit(
        self, mnist: Mock
    ) -> None:
        targets = np.repeat(np.arange(10), 2)
        mnist.return_value = _FakeMNIST(targets)

        with self.assertRaisesRegex(ValueError, "unlabeled example"):
            get_mnist_dataloaders(labeled_per_class=2)

        mnist.assert_called_once()


if __name__ == "__main__":
    unittest.main()
