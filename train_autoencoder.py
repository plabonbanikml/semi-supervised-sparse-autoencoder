import argparse
from pathlib import Path
import torch

from src.data import get_mnist_dataloaders
from src.model import SparseAutoencoder
from src.visualize import plot_reconstructions, plot_weight_mosaic


def train_sae(
    sparsity: float,
    epochs: int = 15,
    hidden_dim: int = 196,
    beta: float = 3.0,
    lr: float = 1e-3,
    output_dir: Path = Path("outputs"),
) -> SparseAutoencoder:
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    loaders = get_mnist_dataloaders()

    model = SparseAutoencoder(
        input_dim=784,
        hidden_dim=hidden_dim,
        sparsity_target=sparsity,
        beta=beta,
    ).to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=lr)

    print(f"\n--- Training Sparse Autoencoder (rho={sparsity}, device={device}) ---")
    for epoch in range(1, epochs + 1):
        model.train()
        total_loss = 0.0
        for x, _ in loaders["unlabeled"]:
            x = x.to(device)
            optimizer.zero_grad()
            loss, _, _ = model.compute_loss(x)
            loss.backward()
            optimizer.step()
            total_loss += loss.item() * x.size(0)

        avg_loss = total_loss / len(loaders["unlabeled"].dataset)
        print(f"Epoch {epoch:02d}/{epochs} | Loss: {avg_loss:.4f}")

    output_dir.mkdir(parents=True, exist_ok=True)
    plot_weight_mosaic(
        model.encoder.weight,
        title=f"Layer-1 Weight Mosaic (rho={sparsity})",
        save_path=output_dir / f"weights_rho_{sparsity}.png",
    )

    model.eval()
    with torch.no_grad():
        sample_x, _ = next(iter(loaders["test"]))
        sample_x = sample_x.to(device)
        recon_x, _ = model(sample_x)
        plot_reconstructions(
            sample_x,
            recon_x,
            title=f"MNIST Reconstructions (rho={sparsity})",
            save_path=output_dir / f"recon_rho_{sparsity}.png",
        )

    ckpt_path = output_dir / f"sae_rho_{sparsity}.pt"
    torch.save(model.state_dict(), ckpt_path)
    print(f"Saved checkpoint and plots to {output_dir}/")
    return model


def main() -> None:
    parser = argparse.ArgumentParser(description="Train Sparse Autoencoder on MNIST")
    parser.add_argument(
        "--sparsities",
        type=float,
        nargs="+",
        default=[0.01, 0.1, 0.5],
        help="Target sparsity values (rho)",
    )
    parser.add_argument("--epochs", type=int, default=15)
    parser.add_argument("--hidden-dim", type=int, default=196)
    parser.add_argument("--beta", type=float, default=3.0)
    args = parser.parse_args()

    for rho in args.sparsities:
        train_sae(
            sparsity=rho,
            epochs=args.epochs,
            hidden_dim=args.hidden_dim,
            beta=args.beta,
        )


if __name__ == "__main__":
    main()
