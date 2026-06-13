
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import torch
from torch import nn

from .autoencoder import TrainConfig, TrainHistory, _build_mlp


class VAE(nn.Module):
    """Варіаційний автоенкодер із повноз'єднаними шарами."""

    def __init__(
        self,
        input_dim: int,
        latent_dim: int,
        hidden_dims: list[int] | None = None,
        activation: type[nn.Module] = nn.ReLU,
    ):
        super().__init__()
        hidden_dims = hidden_dims or [128, 64]

        self.encoder_body = _build_mlp([input_dim, *hidden_dims], activation)
        self.fc_mu = nn.Linear(hidden_dims[-1], latent_dim)
        self.fc_logvar = nn.Linear(hidden_dims[-1], latent_dim)

        self.decoder = _build_mlp(
            [latent_dim, *reversed(hidden_dims), input_dim], activation
        )

    def encode(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        h = self.encoder_body(x)
        return self.fc_mu(h), self.fc_logvar(h)

    @staticmethod
    def reparameterize(mu: torch.Tensor, logvar: torch.Tensor) -> torch.Tensor:
        """Трюк репараметризації: z = mu + σ·ε (дозволяє навчати через семплінг)."""
        std = torch.exp(0.5 * logvar)
        eps = torch.randn_like(std)
        return mu + eps * std

    def forward(self, x: torch.Tensor):
        mu, logvar = self.encode(x)
        z = self.reparameterize(mu, logvar)
        return self.decoder(z), mu, logvar


def vae_loss(recon, x, mu, logvar, beta: float = 1.0):
    """Сумарна втрата VAE = реконструкція (MSE) + β · KL-дивергенція."""
    recon_loss = nn.functional.mse_loss(recon, x, reduction="mean")
    kl = -0.5 * torch.mean(1 + logvar - mu.pow(2) - logvar.exp())
    return recon_loss + beta * kl, recon_loss, kl


@dataclass
class VAEConfig(TrainConfig):

    beta: float = 1.0


@dataclass
class VAEHistory(TrainHistory):

    kl_loss: list[float] = field(default_factory=list)
    recon_loss: list[float] = field(default_factory=list)


class VAEModel:

    def __init__(self, config: VAEConfig, device: str | None = None):
        self.config = config
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        self.model: VAE | None = None
        self.history = VAEHistory()

    def fit(self, X: np.ndarray, progress_callback=None) -> "VAEModel":
        cfg = self.config
        torch.manual_seed(cfg.seed)
        np.random.seed(cfg.seed)

        X = np.asarray(X, dtype=np.float32)
        n = X.shape[0]

        rng = np.random.default_rng(cfg.seed)
        perm = rng.permutation(n)
        n_val = int(n * cfg.val_split)
        val_idx, train_idx = perm[:n_val], perm[n_val:]

        X_train = torch.from_numpy(X[train_idx]).to(self.device)
        X_val = torch.from_numpy(X[val_idx]).to(self.device) if n_val else None

        self.model = VAE(
            input_dim=X.shape[1],
            latent_dim=cfg.latent_dim,
            hidden_dims=cfg.hidden_dims,
        ).to(self.device)

        optimizer = torch.optim.Adam(self.model.parameters(), lr=cfg.learning_rate)

        dataset = torch.utils.data.TensorDataset(X_train)
        loader = torch.utils.data.DataLoader(
            dataset, batch_size=cfg.batch_size, shuffle=True
        )

        for epoch in range(cfg.epochs):
            self.model.train()
            ep_total = ep_recon = ep_kl = 0.0
            for (batch,) in loader:
                optimizer.zero_grad()
                recon, mu, logvar = self.model(batch)
                loss, rl, kl = vae_loss(recon, batch, mu, logvar, beta=cfg.beta)
                loss.backward()
                optimizer.step()
                bs = batch.size(0)
                ep_total += loss.item() * bs
                ep_recon += rl.item() * bs
                ep_kl += kl.item() * bs

            ntr = len(loader.dataset)
            ep_total, ep_recon, ep_kl = ep_total / ntr, ep_recon / ntr, ep_kl / ntr
            self.history.train_loss.append(ep_total)
            self.history.recon_loss.append(ep_recon)
            self.history.kl_loss.append(ep_kl)

            val_loss = float("nan")
            if X_val is not None:
                self.model.eval()
                with torch.no_grad():
                    recon, mu, logvar = self.model(X_val)
                    val_loss = vae_loss(recon, X_val, mu, logvar, beta=cfg.beta)[0].item()
                self.history.val_loss.append(val_loss)

            if progress_callback is not None:
                progress_callback(epoch + 1, cfg.epochs, ep_total, val_loss)

        return self

    @torch.no_grad()
    def transform(self, X: np.ndarray) -> np.ndarray:
        self.model.eval()
        t = torch.from_numpy(np.asarray(X, dtype=np.float32)).to(self.device)
        mu, _ = self.model.encode(t)
        return mu.cpu().numpy()

    @torch.no_grad()
    def reconstruct(self, X: np.ndarray) -> np.ndarray:
        self.model.eval()
        t = torch.from_numpy(np.asarray(X, dtype=np.float32)).to(self.device)
        recon, _, _ = self.model(t)
        return recon.cpu().numpy()

    @torch.no_grad()
    def generate(self, n: int = 10, seed: int = 0) -> np.ndarray:
        
        self.model.eval()
        g = torch.Generator(device="cpu").manual_seed(seed)
        z = torch.randn(n, self.config.latent_dim, generator=g).to(self.device)
        return self.model.decoder(z).cpu().numpy()
