"""Bayesian Regime-Switching VAR(1) implemented in NumPyro with jax.lax.scan."""

from __future__ import annotations

import inspect
from pathlib import Path
from typing import Any

import arviz as az
import jax
import jax.numpy as jnp
import numpy as np
import numpyro
import numpyro.distributions as dist
from numpyro.infer import MCMC, NUTS, init_to_median
from scipy.special import logsumexp

from regime.utils.logging import get_logger

logger = get_logger(__name__)

RSVAR_COLS = [
    "ret_1d",
    "rvol_21d",
    "breadth_pct_above_50dma",
    "fii_5d_sum",
    "dii_5d_sum",
    "usdinr_ret_5d",
    "gilt10y_chg_21d",
]


def _mvnorm_loglik(
    Y_curr: jnp.ndarray,
    Y_prev: jnp.ndarray,
    c: jnp.ndarray,
    A: jnp.ndarray,
    L_cov: jnp.ndarray,
) -> jnp.ndarray:
    """Compute (T-1, K) Gaussian VAR(1) log emission density for all regimes."""
    # Y_curr: (T-1, D), Y_prev: (T-1, D), c: (K, D), A: (K, D, D), L_cov: (K, D, D)
    # mean[t, k, :] = c[k] + Y_prev[t] @ A[k].T
    means = c[None, :, :] + jnp.einsum("td,kcd->tkc", Y_prev, A)
    return dist.MultivariateNormal(loc=means, scale_tril=L_cov[None, :, :, :]).log_prob(
        Y_curr[:, None, :]
    )


def _rsvar_numpyro_model(
    Y: jnp.ndarray,
    n_states: int = 3,
    dirichlet_diag: float = 10.0,
    dirichlet_off_diag: float = 1.0,
    a_prior_sd: float = 0.2,
    lkj_eta: float = 2.0,
) -> None:
    """NumPyro Regime-Switching VAR(1) with marginalized forward algorithm."""
    n_obs, d = Y.shape
    alpha = jnp.full((n_states, n_states), dirichlet_off_diag) + (
        dirichlet_diag - dirichlet_off_diag
    ) * jnp.eye(n_states)
    start_probs = numpyro.sample("start_probs", dist.Dirichlet(jnp.ones(n_states)))
    trans_probs = numpyro.sample("trans_probs", dist.Dirichlet(alpha))

    # Order regimes along the first variable intercept c[:, 0] (equity return: Risk-Off -> Risk-On)
    c0_z = numpyro.sample("c0_z", dist.Normal(0.0, 1.0))
    dc_z = numpyro.sample("dc_z", dist.HalfNormal(1.0).expand([n_states - 1]).to_event(1))
    c0 = c0_z * 0.3
    c_first = jnp.concatenate([c0[None], c0 + jnp.cumsum(dc_z * 0.3)])  # (K,)
    c_rest = numpyro.sample("c_rest", dist.Normal(0.0, 0.5).expand([n_states, d - 1]).to_event(2))
    c = numpyro.deterministic("c", jnp.concatenate([c_first[:, None], c_rest], axis=1))

    # VAR(1) matrices shrunk toward 0 for stationarity
    A_z = numpyro.sample("A_z", dist.Normal(0.0, 1.0).expand([n_states, d, d]).to_event(3))
    A = numpyro.deterministic("A", A_z * a_prior_sd)

    # Regime-specific covariance via LKJ Cholesky factor
    sigma = numpyro.sample("sigma", dist.HalfNormal(1.0).expand([n_states, d]).to_event(2))
    L_corr = numpyro.sample("L_corr", dist.LKJCholesky(d, concentration=lkj_eta).expand([n_states]).to_event(1))
    L_cov = numpyro.deterministic("L_cov", sigma[:, :, None] * L_corr)

    emit_logp = _mvnorm_loglik(Y[1:], Y[:-1], c, A, L_cov)  # (T-1, K)
    log_trans = jnp.log(jnp.clip(trans_probs, 1e-12, 1.0))

    la0 = jnp.log(jnp.clip(start_probs, 1e-12, 1.0)) + emit_logp[0]
    c0_ll = jax.scipy.special.logsumexp(la0)
    la0_norm = la0 - c0_ll

    def step(carry_la: jnp.ndarray, emit_t: jnp.ndarray) -> tuple[jnp.ndarray, jnp.ndarray]:
        la_t = jax.scipy.special.logsumexp(carry_la[:, None] + log_trans, axis=0) + emit_t
        ct = jax.scipy.special.logsumexp(la_t)
        return la_t - ct, ct

    _, cs = jax.lax.scan(step, la0_norm, emit_logp[1:])
    log_lik_obs = jnp.concatenate([jnp.array([c0_ll]), cs])
    numpyro.factor("rsvar_forward_ll", jnp.sum(log_lik_obs))
    numpyro.deterministic("log_lik_obs", log_lik_obs)


def forward_backward_rsvar(
    Y: np.ndarray,
    start_probs: np.ndarray,
    trans_probs: np.ndarray,
    c: np.ndarray,
    A: np.ndarray,
    L_cov: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    """Compute filtered and smoothed regime probabilities for fixed RS-VAR(1) parameters."""
    Y_curr = Y[1:]
    Y_prev = Y[:-1]
    t_len = len(Y_curr)
    k = c.shape[0]

    emit_logp = np.zeros((t_len, k), dtype=float)
    for j in range(k):
        cov_j = L_cov[j] @ L_cov[j].T + 1e-8 * np.eye(Y.shape[1])
        sign, logdet = np.linalg.slogdet(cov_j)
        inv_cov = np.linalg.inv(cov_j)
        resid = Y_curr - (c[j][None, :] + Y_prev @ A[j].T)
        quad = np.einsum("td,de,te->t", resid, inv_cov, resid)
        emit_logp[:, j] = -0.5 * (Y.shape[1] * np.log(2.0 * np.pi) + logdet + quad)

    log_trans = np.log(np.clip(trans_probs, 1e-12, 1.0))
    log_alpha = np.zeros((t_len, k), dtype=float)
    la = np.log(np.clip(start_probs, 1e-12, 1.0)) + emit_logp[0]
    la -= logsumexp(la)
    log_alpha[0] = la
    for t in range(1, t_len):
        la = logsumexp(la[:, None] + log_trans, axis=0) + emit_logp[t]
        la -= logsumexp(la)
        log_alpha[t] = la
    filtered = np.exp(log_alpha)

    log_beta = np.zeros((t_len, k), dtype=float)
    lb = np.zeros(k, dtype=float)
    for t in range(t_len - 2, -1, -1):
        lb = logsumexp(log_trans + emit_logp[t + 1][None, :] + lb[None, :], axis=1)
        lb -= logsumexp(lb)
        log_beta[t] = lb

    log_gamma = log_alpha + log_beta
    log_gamma -= logsumexp(log_gamma, axis=1, keepdims=True)
    smoothed = np.exp(log_gamma)
    # Prepend initial row to align length with Y
    filtered_full = np.vstack([filtered[0:1], filtered])
    smoothed_full = np.vstack([smoothed[0:1], smoothed])
    return filtered_full, smoothed_full


def compute_regime_irf(
    A_draws: np.ndarray,
    L_cov_draws: np.ndarray,
    shock_var_idx: int,
    shock_sign: float = -1.0,
    horizon: int = 20,
) -> dict[str, np.ndarray]:
    """Compute orthogonalized Cholesky impulse responses per regime across posterior draws.

    Parameters
    ----------
    A_draws : np.ndarray
        Shape ``(S, K, D, D)``.
    L_cov_draws : np.ndarray
        Shape ``(S, K, D, D)`` lower Cholesky factors.
    shock_var_idx : int
        Index of shocked variable (e.g. FII flow column; ``shock_sign=-1.0`` for 1-SD outflow).

    Returns
    -------
    dict with ``mean``, ``q05``, ``q95`` of shape ``(K, horizon + 1, D)``.
    """
    n_draws, k, d, _ = A_draws.shape
    irfs = np.zeros((n_draws, k, horizon + 1, d), dtype=float)
    for s in range(n_draws):
        for j in range(k):
            impact = L_cov_draws[s, j, :, shock_var_idx] * shock_sign
            irfs[s, j, 0] = impact
            cur = impact.copy()
            for h in range(1, horizon + 1):
                cur = A_draws[s, j] @ cur
                irfs[s, j, h] = cur
    return {
        "mean": np.mean(irfs, axis=0),
        "q05": np.quantile(irfs, 0.05, axis=0),
        "q95": np.quantile(irfs, 0.95, axis=0),
    }


def fit_bayesian_rsvar(
    Y_scaled: np.ndarray,
    n_states: int = 3,
    dirichlet_diag: float = 10.0,
    dirichlet_off_diag: float = 1.0,
    a_prior_sd: float = 0.2,
    lkj_eta: float = 2.0,
    num_chains: int = 4,
    num_warmup: int = 600,
    num_samples: int = 600,
    target_accept_prob: float = 0.95,
    seed: int = 42,
    save_nc_path: Path | None = None,
) -> dict[str, Any]:
    """Fit Bayesian RS-VAR(1) via NumPyro NUTS and check ArviZ diagnostics."""
    Y_arr = np.asarray(Y_scaled, dtype=float)
    kernel = NUTS(
        _rsvar_numpyro_model,
        target_accept_prob=target_accept_prob,
        max_tree_depth=8,
        init_strategy=init_to_median(num_samples=15),
    )
    mcmc = MCMC(
        kernel,
        num_warmup=num_warmup,
        num_samples=num_samples,
        num_chains=num_chains,
        chain_method="sequential",
        progress_bar=True,
    )
    mcmc.run(
        jax.random.PRNGKey(seed),
        Y=jnp.asarray(Y_arr),
        n_states=n_states,
        dirichlet_diag=dirichlet_diag,
        dirichlet_off_diag=dirichlet_off_diag,
        a_prior_sd=a_prior_sd,
        lkj_eta=lkj_eta,
    )

    posterior = mcmc.get_samples(group_by_chain=True)
    log_lik_obs = np.asarray(posterior.pop("log_lik_obs"))
    post_dict = {k: np.asarray(v) for k, v in posterior.items()}
    ll_dict = {"y": log_lik_obs}
    ss_dict = {"diverging": np.asarray(mcmc.get_extra_fields(group_by_chain=True)["diverging"])}
    if "data" in inspect.signature(az.from_dict).parameters:
        idata = az.from_dict({"posterior": post_dict, "log_likelihood": ll_dict, "sample_stats": ss_dict})
    else:
        idata = az.from_dict(posterior=post_dict, log_likelihood=ll_dict, sample_stats=ss_dict)

    summary = az.summary(idata, var_names=["c", "sigma", "trans_probs"])
    rhat_col = "r_hat" if "r_hat" in summary.columns else "rhat"
    rhat_max = float(summary[rhat_col].max())
    ess_bulk_min = float(summary["ess_bulk"].min())
    ess_tail_min = float(summary["ess_tail"].min())
    n_divergences = int(np.asarray(idata.sample_stats["diverging"]).sum())

    diag_passed = (
        (rhat_max < 1.01)
        and (ess_bulk_min > 400.0)
        and (ess_tail_min > 400.0)
        and (n_divergences == 0)
    )
    status = "OK" if diag_passed else "DIAGNOSTICS_FAILED"
    logger.info(
        "Bayesian RS-VAR K=%d D=%d: rhat_max=%.4f, ess_bulk=%.1f, ess_tail=%.1f, div=%d -> %s",
        n_states,
        Y_arr.shape[1],
        rhat_max,
        ess_bulk_min,
        ess_tail_min,
        n_divergences,
        status,
    )

    if save_nc_path is not None:
        save_nc_path.parent.mkdir(parents=True, exist_ok=True)
        idata.to_netcdf(str(save_nc_path))

    flat = mcmc.get_samples(group_by_chain=False)
    c_mean = np.mean(np.asarray(flat["c"]), axis=0)
    A_mean = np.mean(np.asarray(flat["A"]), axis=0)
    L_mean = np.mean(np.asarray(flat["L_cov"]), axis=0)
    trans_mean = np.mean(np.asarray(flat["trans_probs"]), axis=0)
    start_mean = np.mean(np.asarray(flat["start_probs"]), axis=0)

    filtered, smoothed = forward_backward_rsvar(Y_arr, start_mean, trans_mean, c_mean, A_mean, L_mean)

    return {
        "idata": idata,
        "summary": summary,
        "diagnostics": {
            "rhat_max": rhat_max,
            "ess_bulk_min": ess_bulk_min,
            "ess_tail_min": ess_tail_min,
            "ess_min": min(ess_bulk_min, ess_tail_min),
            "n_divergences": n_divergences,
        },
        "status": status,
        "c_mean": c_mean,
        "A_mean": A_mean,
        "L_cov_mean": L_mean,
        "trans_mean": trans_mean,
        "start_mean": start_mean,
        "A_draws": np.asarray(flat["A"]),
        "L_cov_draws": np.asarray(flat["L_cov"]),
        "filtered_probs": filtered,
        "smoothed_probs": smoothed,
    }
