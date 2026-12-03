import argparse
from pathlib import Path
import torch
import torch.nn as nn

from src.data import get_mnist_dataloaders
from src.model import BaselineMLP, SemiSupervisedClassifier, SparseAutoencoder
from src.visualize import plot_model_comparison
from train_autoencoder import train_sae


def evaluate(model: nn.Module, loader: torch.utils.data.DataLoader, device: torch.device) -> float:
    model.eval()
    correct = 0
    total = 0
    with torch.no_grad():
        for x, y in loader:
            x, y = x.to(device), y.to(device)
            logits = model(x)
            preds = logits.argmax(dim=1)
            correct += (preds == y).sum().item()
            total += y.size(0)
    return correct / total


def train_classifier(
    model: nn.Module,
    labeled_loader: torch.utils.data.DataLoader,
    test_loader: torch.utils.data.DataLoader,
    device: torch.device,
    epochs: int = 30,
    lr: float = 1e-3,
    name: str = "Model",
) -> dict[str, list[float]]:
    criterion = nn.CrossEntropyLoss()
    optimizer = torch.optim.Adam(
        filter(lambda p: p.requires_grad, model.parameters()), lr=lr
    )
    history = {"train_loss": [], "test_acc": []}

    for epoch in range(1, epochs + 1):
        model.train()
        running_loss = 0.0
        for x, y in labeled_loader:
            x, y = x.to(device), y.to(device)
            optimizer.zero_grad()
            logits = model(x)
            loss = criterion(logits, y)
            loss.backward()
            optimizer.step()
            running_loss += loss.item() * x.size(0)

        avg_loss = running_loss / len(labeled_loader.dataset)
        test_acc = evaluate(model, test_loader, device)
        history["train_loss"].append(avg_loss)
        history["test_acc"].append(test_acc)

        if epoch % 5 == 0 or epoch == epochs:
            print(f"[{name}] Epoch {epoch:02d}/{epochs} | Loss: {avg_loss:.4f} | Test Acc: {test_acc * 100:.2f}%")

    return history


def main() -> None:
    parser = argparse.ArgumentParser(description="Semi-Supervised Learning Comparison")
    parser.add_argument("--labeled-per-class", type=int, default=100)
    parser.add_argument("--sae-epochs", type=int, default=15)
    parser.add_argument("--epochs", type=int, default=30)
    parser.add_argument("--sparsity", type=float, default=0.1)
    args = parser.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    output_dir = Path("outputs")
    output_dir.mkdir(parents=True, exist_ok=True)

    loaders = get_mnist_dataloaders(labeled_per_class=args.labeled_per_class)
    ckpt_path = output_dir / f"sae_rho_{args.sparsity}.pt"

    sae = SparseAutoencoder(input_dim=784, hidden_dim=196, sparsity_target=args.sparsity).to(device)
    if ckpt_path.exists():
        print(f"Loading pre-trained Sparse Autoencoder from {ckpt_path}")
        sae.load_state_dict(torch.load(ckpt_path, map_location=device))
    else:
        sae = train_sae(sparsity=args.sparsity, epochs=args.sae_epochs, output_dir=output_dir)

    print("\n--- Fine-tuning Semi-Supervised Classifier (SAE Encoder + Softmax) ---")
    semi_model = SemiSupervisedClassifier(sae, num_classes=10, freeze_encoder=False).to(device)
    hist_semi = train_classifier(
        semi_model,
        loaders["labeled"],
        loaders["test"],
        device,
        epochs=args.epochs,
        name="SAE Fine-tuned",
    )

    print("\n--- Training Random-Initialized Baseline MLP ---")
    baseline_model = BaselineMLP(input_dim=784, hidden_dim=196, num_classes=10).to(device)
    hist_base = train_classifier(
        baseline_model,
        loaders["labeled"],
        loaders["test"],
        device,
        epochs=args.epochs,
        name="Random Baseline",
    )

    acc_semi = hist_semi["test_acc"][-1]
    acc_base = hist_base["test_acc"][-1]
    print(f"\nFinal Test Accuracy | SAE Fine-tuned: {acc_semi * 100:.2f}% | Random Baseline: {acc_base * 100:.2f}%")

    plot_model_comparison(
        hist_semi,
        hist_base,
        acc_semi,
        acc_base,
        save_path=output_dir / "semi_supervised_comparison.png",
    )
    print(f"Comparison plot saved to {output_dir / 'semi_supervised_comparison.png'}")


if __name__ == "__main__":
    main()
