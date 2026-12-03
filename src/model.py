import torch
import torch.nn as nn
import torch.nn.functional as F


class SparseAutoencoder(nn.Module):
    """Single-hidden-layer Sparse Autoencoder with KL-divergence sparsity penalty."""

    def __init__(
        self,
        input_dim: int = 784,
        hidden_dim: int = 196,
        sparsity_target: float = 0.1,
        beta: float = 3.0,
    ) -> None:
        super().__init__()
        self.input_dim = input_dim
        self.hidden_dim = hidden_dim
        self.sparsity_target = sparsity_target
        self.beta = beta

        self.encoder = nn.Linear(input_dim, hidden_dim)
        self.decoder = nn.Linear(hidden_dim, input_dim)

    def encode(self, x: torch.Tensor) -> torch.Tensor:
        return torch.sigmoid(self.encoder(x))

    def decode(self, h: torch.Tensor) -> torch.Tensor:
        return torch.sigmoid(self.decoder(h))

    def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        h = self.encode(x)
        x_hat = self.decode(h)
        return x_hat, h

    def kl_divergence_loss(self, h: torch.Tensor) -> torch.Tensor:
        """Compute KL(rho || rho_hat) summed over hidden units."""
        rho_hat = torch.mean(h, dim=0).clamp(min=1e-6, max=1.0 - 1e-6)
        rho = torch.full_like(rho_hat, self.sparsity_target)
        kl = rho * torch.log(rho / rho_hat) + (1.0 - rho) * torch.log(
            (1.0 - rho) / (1.0 - rho_hat)
        )
        return torch.sum(kl)

    def compute_loss(
        self, x: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        x_hat, h = self.forward(x)
        recon_loss = F.mse_loss(x_hat, x)
        sparsity_loss = self.kl_divergence_loss(h)
        total_loss = recon_loss + self.beta * sparsity_loss
        return total_loss, recon_loss, sparsity_loss


class SemiSupervisedClassifier(nn.Module):
    """Classifier initialized from a pre-trained SparseAutoencoder encoder."""

    def __init__(
        self,
        pretrained_sae: SparseAutoencoder,
        num_classes: int = 10,
        freeze_encoder: bool = False,
    ) -> None:
        super().__init__()
        self.encoder = nn.Linear(
            pretrained_sae.input_dim, pretrained_sae.hidden_dim
        )
        self.encoder.load_state_dict(pretrained_sae.encoder.state_dict())

        if freeze_encoder:
            for param in self.encoder.parameters():
                param.requires_grad = False

        self.classifier = nn.Linear(pretrained_sae.hidden_dim, num_classes)

    def set_encoder_trainable(self, trainable: bool = True) -> None:
        for param in self.encoder.parameters():
            param.requires_grad = trainable

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = torch.sigmoid(self.encoder(x))
        return self.classifier(h)


class BaselineMLP(nn.Module):
    """Randomly initialized MLP with the same architecture as SemiSupervisedClassifier."""

    def __init__(
        self,
        input_dim: int = 784,
        hidden_dim: int = 196,
        num_classes: int = 10,
    ) -> None:
        super().__init__()
        self.encoder = nn.Linear(input_dim, hidden_dim)
        self.classifier = nn.Linear(hidden_dim, num_classes)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = torch.sigmoid(self.encoder(x))
        return self.classifier(h)
