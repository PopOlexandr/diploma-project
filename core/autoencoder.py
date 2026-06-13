
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import torch
from torch import nn


def _build_mlp(sizes: list[int], activation: type[nn.Module]) -> nn.Sequential:
    
    layers: list[nn.Module] = []
    for i in range(len(sizes) - 1):
        layers.append(nn.Linear(sizes[i], sizes[i + 1]))
        is_last = i == len(sizes) - 2
        if not is_last:
            layers.append(activation())
    return nn.Sequential(*layers)


class Autoencoder(nn.Module):
    

    def __init__(
        self,
        input_dim: int,
        latent_dim: int,
        hidden_dims: list[int] | None = None,
        activation: type[nn.Module] = nn.ReLU,
    ):
        super().__init__()
        hidden_dims = hidden_dims or [128, 64]

        encoder_sizes = [input_dim, *hidden_dims, latent_dim]
        decoder_sizes = [latent_dim, *reversed(hidden_dims), input_dim]

        self.encoder = _build_mlp(encoder_sizes, activation)
        self.decoder = _build_mlp(decoder_sizes, activation)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        z = self.encoder(x)
        return self.decoder(z)


@dataclass
class TrainConfig:

    epochs: int = 50
    batch_size: int = 64
    learning_rate: float = 1e-3
    latent_dim: int = 2
    hidden_dims: list[int] = field(default_factory=lambda: [128, 64])
    val_split: float = 0.15
    seed: int = 42
    linear: bool = False  


@dataclass
class TrainHistory:
    

    train_loss: list[float] = field(default_factory=list)
    val_loss: list[float] = field(default_factory=list)


class AutoencoderModel:
    

    def __init__(self, config: TrainConfig, device: str | None = None):
        self.config = config
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        self.model: Autoencoder | None = None
        self.history = TrainHistory()

    def fit(self, X: np.ndarray, progress_callback=None) -> "AutoencoderModel":
        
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

        self.model = Autoencoder(
            input_dim=X.shape[1],
            latent_dim=cfg.latent_dim,
            hidden_dims=cfg.hidden_dims,
            activation=nn.Identity if cfg.linear else nn.ReLU,
        ).to(self.device)

        optimizer = torch.optim.Adam(self.model.parameters(), lr=cfg.learning_rate)
        loss_fn = nn.MSELoss()

        dataset = torch.utils.data.TensorDataset(X_train)
        loader = torch.utils.data.DataLoader(
            dataset, batch_size=cfg.batch_size, shuffle=True
        )

        for epoch in range(cfg.epochs):
            self.model.train()
            epoch_loss = 0.0
            for (batch,) in loader:
                optimizer.zero_grad()
                recon = self.model(batch)
                loss = loss_fn(recon, batch)
                loss.backward()
                optimizer.step()
                epoch_loss += loss.item() * batch.size(0)
            epoch_loss /= len(loader.dataset)
            self.history.train_loss.append(epoch_loss)

            val_loss = float("nan")
            if X_val is not None:
                self.model.eval()
                with torch.no_grad():
                    val_loss = loss_fn(self.model(X_val), X_val).item()
                self.history.val_loss.append(val_loss)

            if progress_callback is not None:
                progress_callback(epoch + 1, cfg.epochs, epoch_loss, val_loss)

        return self

    @torch.no_grad()
    def transform(self, X: np.ndarray) -> np.ndarray:
        self.model.eval()
        t = torch.from_numpy(np.asarray(X, dtype=np.float32)).to(self.device)
        return self.model.encoder(t).cpu().numpy()

    @torch.no_grad()
    def reconstruct(self, X: np.ndarray) -> np.ndarray:
        self.model.eval()
        t = torch.from_numpy(np.asarray(X, dtype=np.float32)).to(self.device)
        return self.model(t).cpu().numpy()
