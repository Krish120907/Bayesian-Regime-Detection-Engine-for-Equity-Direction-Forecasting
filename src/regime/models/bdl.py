"""Bayesian Deep Learning models: MC Dropout, Variational Bayes-by-Backprop BNN, and Deep Ensemble."""

from __future__ import annotations

from typing import Any

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, TensorDataset

from regime.utils.logging import get_logger
from regime.utils.seeds import set_all_seeds

logger = get_logger(__name__)


def decompose_uncertainty(sample_probs: np.ndarray, eps: float = 1e-12) -> dict[str, np.ndarray]:
    """Decompose predictive uncertainty into total entropy, aleatoric, and epistemic (MI).

    Parameters
    ----------
    sample_probs : np.ndarray
        Shape ``(S, N, K)`` where S = MC samples / ensemble members.
    """
    p = np.clip(np.asarray(sample_probs, dtype=float), eps, 1.0)
    p = p / p.sum(axis=-1, keepdims=True)
    mean_p = np.mean(p, axis=0)  # (N, K)
    total_entropy = -np.sum(mean_p * np.log(mean_p + eps), axis=-1)
    aleatoric = np.mean(-np.sum(p * np.log(p + eps), axis=-1), axis=0)
    epistemic = np.maximum(0.0, total_entropy - aleatoric)
    return {
        "mean_probs": mean_p,
        "total_entropy": total_entropy,
        "aleatoric": aleatoric,
        "epistemic": epistemic,
    }


def _class_weights_tensor(y_train: np.ndarray, n_classes: int = 5) -> torch.Tensor:
    counts = np.bincount(y_train.astype(int), minlength=n_classes).astype(float)
    counts = np.maximum(counts, 1.0)
    inv = counts.sum() / (n_classes * counts)
    inv = np.clip(inv, 0.25, 5.0)
    return torch.tensor(inv / inv.mean(), dtype=torch.float32)


class MCDropoutMLP(nn.Module):
    """MLP classifier with active test-time dropout for MC Dropout inference."""

    def __init__(self, in_dim: int, hidden_dims: tuple[int, ...] = (64, 32), n_classes: int = 5, dropout: float = 0.25) -> None:
        super().__init__()
        layers: list[nn.Module] = []
        d = in_dim
        for h in hidden_dims:
            layers.extend([nn.Linear(d, h), nn.LayerNorm(h), nn.SiLU(), nn.Dropout(p=dropout)])
            d = h
        layers.append(nn.Linear(d, n_classes))
        self.net = nn.Sequential(*layers)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


class BayesianLinear(nn.Module):
    """Mean-field Gaussian variational linear layer with local reparameterization trick."""

    def __init__(self, in_features: int, out_features: int, prior_sigma: float = 1.0) -> None:
        super().__init__()
        self.in_features = in_features
        self.out_features = out_features
        self.prior_sigma = prior_sigma

        self.w_mu = nn.Parameter(torch.empty(out_features, in_features).normal_(0.0, 0.05))
        self.w_rho = nn.Parameter(torch.full((out_features, in_features), -3.0))
        self.b_mu = nn.Parameter(torch.zeros(out_features))
        self.b_rho = nn.Parameter(torch.full((out_features,), -3.0))

    def _kl_normal(self, mu: torch.Tensor, sigma: torch.Tensor) -> torch.Tensor:
        p_sig = self.prior_sigma
        return torch.sum(
            torch.log(p_sig / sigma) + (sigma ** 2 + mu ** 2) / (2.0 * (p_sig ** 2)) - 0.5
        )

    def forward(self, x: torch.Tensor, sample: bool = True) -> tuple[torch.Tensor, torch.Tensor]:
        w_sigma = F.softplus(self.w_rho)
        b_sigma = F.softplus(self.b_rho)
        if not sample:
            out = F.linear(x, self.w_mu, self.b_mu)
            return out, torch.tensor(0.0, device=x.device)

        # Local reparameterization trick reduces gradient variance dramatically
        act_mu = F.linear(x, self.w_mu, self.b_mu)
        act_var = F.linear(x ** 2, w_sigma ** 2, b_sigma ** 2) + 1e-8
        eps = torch.randn_like(act_mu)
        out = act_mu + torch.sqrt(act_var) * eps
        kl = self._kl_normal(self.w_mu, w_sigma) + self._kl_normal(self.b_mu, b_sigma)
        return out, kl


class VariationalBNN(nn.Module):
    """Variational Bayes-by-Backprop neural network (PyTorch local reparameterization)."""

    def __init__(self, in_dim: int, hidden_dims: tuple[int, ...] = (64, 32), n_classes: int = 5, prior_sigma: float = 1.0) -> None:
        super().__init__()
        dims = [in_dim, *hidden_dims, n_classes]
        self.layers = nn.ModuleList(
            [BayesianLinear(dims[i], dims[i + 1], prior_sigma=prior_sigma) for i in range(len(dims) - 1)]
        )

    def forward(self, x: torch.Tensor, sample: bool = True) -> tuple[torch.Tensor, torch.Tensor]:
        kl_total = torch.tensor(0.0, device=x.device)
        h = x
        for i, layer in enumerate(self.layers):
            h, kl = layer(h, sample=sample)
            kl_total = kl_total + kl
            if i < len(self.layers) - 1:
                h = F.silu(h)
        return h, kl_total


def _chronological_val_split(
    X: np.ndarray,
    y: np.ndarray,
    val_frac: float = 0.15,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Split train window into early-train and chronological validation tail (no shuffling)."""
    n = len(X)
    split = max(32, int((1.0 - val_frac) * n))
    return X[:split], y[:split], X[split:], y[split:]


def fit_mc_dropout(
    X_train: np.ndarray,
    y_train: np.ndarray,
    hidden_dims: tuple[int, ...] = (64, 32),
    dropout: float = 0.25,
    epochs: int = 40,
    batch_size: int = 64,
    lr: float = 1e-3,
    val_frac: float = 0.15,
    n_classes: int = 5,
    seed: int = 42,
) -> MCDropoutMLP:
    """Train MC Dropout MLP with class-weighted cross-entropy and chronological early stopping."""
    set_all_seeds(seed)
    X_tr, y_tr, X_val, y_val = _chronological_val_split(X_train, y_train, val_frac=val_frac)
    cw = _class_weights_tensor(y_tr, n_classes=n_classes)
    criterion = nn.CrossEntropyLoss(weight=cw)

    model = MCDropoutMLP(X_train.shape[1], hidden_dims=hidden_dims, n_classes=n_classes, dropout=dropout)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)
    loader = DataLoader(
        TensorDataset(torch.tensor(X_tr, dtype=torch.float32), torch.tensor(y_tr, dtype=torch.long)),
        batch_size=batch_size,
        shuffle=True,
    )

    best_loss = float("inf")
    best_state = {k: v.clone() for k, v in model.state_dict().items()}
    patience = 7
    bad_epochs = 0

    X_v_t = torch.tensor(X_val, dtype=torch.float32)
    y_v_t = torch.tensor(y_val, dtype=torch.long)

    for _ in range(epochs):
        model.train()
        for xb, yb in loader:
            opt.zero_grad()
            loss = criterion(model(xb), yb)
            loss.backward()
            opt.step()

        model.eval()
        with torch.no_grad():
            val_loss = float(F.cross_entropy(model(X_v_t), y_v_t).item())
        if val_loss < best_loss - 1e-4:
            best_loss = val_loss
            best_state = {k: v.clone() for k, v in model.state_dict().items()}
            bad_epochs = 0
        else:
            bad_epochs += 1
            if bad_epochs >= patience:
                break

    model.load_state_dict(best_state)
    return model


@torch.no_grad()
def predict_mc_dropout(
    model: MCDropoutMLP,
    X: np.ndarray,
    mc_samples: int = 200,
    seed: int = 42,
) -> dict[str, np.ndarray]:
    """Run ``mc_samples`` stochastic forward passes with dropout active."""
    set_all_seeds(seed)
    X_t = torch.tensor(X, dtype=torch.float32)
    model.train()  # Keep dropout layers stochastic
    probs_list = []
    for _ in range(mc_samples):
        logits = model(X_t)
        probs_list.append(F.softmax(logits, dim=-1).cpu().numpy())
    return decompose_uncertainty(np.stack(probs_list, axis=0))


def fit_variational_bnn(
    X_train: np.ndarray,
    y_train: np.ndarray,
    hidden_dims: tuple[int, ...] = (64, 32),
    epochs: int = 50,
    batch_size: int = 64,
    lr: float = 2e-3,
    val_frac: float = 0.15,
    n_classes: int = 5,
    seed: int = 42,
) -> VariationalBNN:
    """Train Variational Bayes-by-Backprop BNN minimizing ELBO (KL weight = 1/N)."""
    set_all_seeds(seed)
    X_tr, y_tr, X_val, y_val = _chronological_val_split(X_train, y_train, val_frac=val_frac)
    n_tr = float(len(X_tr))
    cw = _class_weights_tensor(y_tr, n_classes=n_classes)
    criterion = nn.CrossEntropyLoss(weight=cw)

    model = VariationalBNN(X_train.shape[1], hidden_dims=hidden_dims, n_classes=n_classes)
    opt = torch.optim.Adam(model.parameters(), lr=lr)
    loader = DataLoader(
        TensorDataset(torch.tensor(X_tr, dtype=torch.float32), torch.tensor(y_tr, dtype=torch.long)),
        batch_size=batch_size,
        shuffle=True,
    )

    best_loss = float("inf")
    best_state = {k: v.clone() for k, v in model.state_dict().items()}
    X_v_t = torch.tensor(X_val, dtype=torch.float32)
    y_v_t = torch.tensor(y_val, dtype=torch.long)

    for _ in range(epochs):
        model.train()
        for xb, yb in loader:
            opt.zero_grad()
            logits, kl = model(xb, sample=True)
            loss = criterion(logits, yb) + kl / n_tr
            loss.backward()
            opt.step()

        model.eval()
        with torch.no_grad():
            logits_v, _ = model(X_v_t, sample=False)
            val_loss = float(F.cross_entropy(logits_v, y_v_t).item())
        if val_loss < best_loss:
            best_loss = val_loss
            best_state = {k: v.clone() for k, v in model.state_dict().items()}

    model.load_state_dict(best_state)
    return model


@torch.no_grad()
def predict_variational_bnn(
    model: VariationalBNN,
    X: np.ndarray,
    mc_samples: int = 100,
    seed: int = 42,
) -> dict[str, np.ndarray]:
    set_all_seeds(seed)
    X_t = torch.tensor(X, dtype=torch.float32)
    model.eval()
    probs_list = []
    for _ in range(mc_samples):
        logits, _ = model(X_t, sample=True)
        probs_list.append(F.softmax(logits, dim=-1).cpu().numpy())
    return decompose_uncertainty(np.stack(probs_list, axis=0))


def fit_deep_ensemble(
    X_train: np.ndarray,
    y_train: np.ndarray,
    n_members: int = 10,
    hidden_dims: tuple[int, ...] = (64, 32),
    epochs: int = 35,
    batch_size: int = 64,
    lr: float = 1e-3,
    val_frac: float = 0.15,
    n_classes: int = 5,
    seed: int = 42,
) -> list[MCDropoutMLP]:
    """Train an M-member Deep Ensemble with distinct seeds and mild dropout=0.1."""
    members: list[MCDropoutMLP] = []
    for m in range(n_members):
        model = fit_mc_dropout(
            X_train,
            y_train,
            hidden_dims=hidden_dims,
            dropout=0.10,
            epochs=epochs,
            batch_size=batch_size,
            lr=lr,
            val_frac=val_frac,
            n_classes=n_classes,
            seed=seed + m * 17,
        )
        members.append(model)
    return members


@torch.no_grad()
def predict_deep_ensemble(
    members: list[MCDropoutMLP],
    X: np.ndarray,
) -> dict[str, np.ndarray]:
    X_t = torch.tensor(X, dtype=torch.float32)
    probs_list = []
    for model in members:
        model.eval()
        logits = model(X_t)
        probs_list.append(F.softmax(logits, dim=-1).cpu().numpy())
    return decompose_uncertainty(np.stack(probs_list, axis=0))
