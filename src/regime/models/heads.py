"""Bayesian classification heads and linear probes on frozen foundation embeddings."""

from __future__ import annotations

from typing import Any

import numpy as np
from sklearn.decomposition import PCA
from sklearn.linear_model import Ridge
from sklearn.metrics import r2_score
from sklearn.preprocessing import StandardScaler

from regime.models.bdl import fit_mc_dropout, predict_mc_dropout


def fit_pca_and_head(
    X_emb_train: np.ndarray,
    y_train: np.ndarray,
    X_emb_eval: np.ndarray,
    pca_dims: int = 32,
    epochs: int = 30,
    mc_samples: int = 100,
    seed: int = 42,
) -> dict[str, Any]:
    """Fit StandardScaler + PCA strictly on train embeddings, then train MC Dropout head."""
    n_comp = min(pca_dims, X_emb_train.shape[1], max(2, X_emb_train.shape[0] - 1))
    scaler = StandardScaler()
    Z_tr_raw = scaler.fit_transform(np.nan_to_num(X_emb_train, nan=0.0))
    Z_ev_raw = scaler.transform(np.nan_to_num(X_emb_eval, nan=0.0))

    pca = PCA(n_components=n_comp, random_state=seed)
    Z_tr = pca.fit_transform(Z_tr_raw).astype(np.float32)
    Z_ev = pca.transform(Z_ev_raw).astype(np.float32)

    head = fit_mc_dropout(
        Z_tr,
        y_train,
        hidden_dims=(32, 16),
        dropout=0.25,
        epochs=epochs,
        mc_samples=mc_samples if False else 1,  # unused arg guard
        seed=seed,
    ) if False else fit_mc_dropout(
        Z_tr,
        y_train,
        hidden_dims=(32, 16),
        dropout=0.25,
        epochs=epochs,
        batch_size=64,
        lr=1e-3,
        val_frac=0.15,
        seed=seed,
    )
    pred = predict_mc_dropout(head, Z_ev, mc_samples=mc_samples, seed=seed)
    return {
        "mean_probs": pred["mean_probs"],
        "epistemic": pred["epistemic"],
        "aleatoric": pred["aleatoric"],
        "pca": pca,
        "scaler": scaler,
    }


def evaluate_linear_probe(
    X_emb_train: np.ndarray,
    y_train: np.ndarray,
    X_emb_test: np.ndarray,
    y_test: np.ndarray,
    alpha: float = 10.0,
) -> float:
    """Fit Ridge linear probe on train embeddings and return OOF R^2 on test target."""
    scaler = StandardScaler()
    Z_tr = scaler.fit_transform(np.nan_to_num(X_emb_train, nan=0.0))
    Z_te = scaler.transform(np.nan_to_num(X_emb_test, nan=0.0))
    reg = Ridge(alpha=alpha)
    reg.fit(Z_tr, y_train)
    preds = reg.predict(Z_te)
    return float(r2_score(y_test, preds))
