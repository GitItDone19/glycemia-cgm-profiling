import numpy as np
import torch
import torch.nn.functional as F
from torch import nn

from common import DEVICE, EPOCHS


class ConvAutoencoder(nn.Module):
    def __init__(self, length=37, channels=16, latent_dim=4):
        super().__init__()
        c = channels
        self.length = length
        sizes = [length]
        for _ in range(3):
            sizes.append((sizes[-1] + 4 - 5) // 2 + 1)
        self.sizes = sizes
        self.encoder = nn.Sequential(
            nn.Conv1d(1, c, 5, stride=2, padding=2),
            nn.GELU(),
            nn.Conv1d(c, 2 * c, 5, stride=2, padding=2),
            nn.GELU(),
            nn.Conv1d(2 * c, 4 * c, 5, stride=2, padding=2),
            nn.GELU(),
        )
        flat = 4 * c * sizes[-1]
        self.to_latent = nn.Linear(flat, latent_dim)
        self.from_latent = nn.Linear(latent_dim, flat)
        self.bottleneck = (4 * c, sizes[-1])
        self.dec1 = nn.Sequential(nn.Upsample(size=sizes[2]), nn.Conv1d(4 * c, 2 * c, 5, padding=2), nn.GELU())
        self.dec2 = nn.Sequential(nn.Upsample(size=sizes[1]), nn.Conv1d(2 * c, c, 5, padding=2), nn.GELU())
        self.dec3 = nn.Sequential(nn.Upsample(size=sizes[0]), nn.Conv1d(c, 1, 5, padding=2))

    def encode(self, x):
        return self.to_latent(self.encoder(x).flatten(1))

    def decode(self, z):
        h = self.from_latent(z).view(-1, *self.bottleneck)
        return self.dec3(self.dec2(self.dec1(h)))

    def forward(self, x):
        z = self.encode(x)
        return self.decode(z), z


def train_autoencoder(X_train, channels, latent_dim, lr, seed, epochs=EPOCHS, batch_size=128, weight_decay=1e-5):
    torch.manual_seed(seed)
    model = ConvAutoencoder(X_train.shape[1], channels, latent_dim).to(DEVICE)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=weight_decay)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs)
    data = torch.as_tensor(np.ascontiguousarray(X_train), device=DEVICE).unsqueeze(1)
    n = data.shape[0]
    gen = torch.Generator()
    gen.manual_seed(seed)
    history = []
    for _ in range(epochs):
        model.train()
        perm = torch.randperm(n, generator=gen).to(DEVICE)
        total = 0.0
        for i in range(0, n, batch_size):
            batch = data[perm[i : i + batch_size]]
            if batch.shape[0] < 2:
                continue
            opt.zero_grad(set_to_none=True)
            loss = F.mse_loss(model(batch)[0], batch)
            loss.backward()
            opt.step()
            total += loss.item() * batch.shape[0]
        sched.step()
        history.append(total / n)
    model.eval()
    model.history = history
    return model


@torch.no_grad()
def encode(model, X):
    model.eval()
    data = torch.as_tensor(np.ascontiguousarray(X), device=DEVICE).unsqueeze(1)
    return model.encode(data).cpu().numpy()


@torch.no_grad()
def reconstruct(model, X):
    model.eval()
    data = torch.as_tensor(np.ascontiguousarray(X), device=DEVICE).unsqueeze(1)
    return model(data)[0].squeeze(1).cpu().numpy()


def reconstruction_mse(model, X):
    return float(np.mean((reconstruct(model, X) - X) ** 2))
