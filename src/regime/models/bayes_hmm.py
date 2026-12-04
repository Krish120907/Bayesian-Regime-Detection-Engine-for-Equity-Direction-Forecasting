"""Marginalized Bayesian HMM implemented in NumPyro with jax.lax.scan (no discrete NUTS)."""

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
from numpyro.infer import MCMC, NUTS
from scipy.special import logsumexp

from regime.utils.config import PROJECT_ROOT
from regime.utils.logging import get_logger

logger = get_logger(__name__)


def _forward_log_lik_jax(
    y: jnp.ndarray,
    start_probs: jnp.ndarray,
    trans_probs: jnp.ndarray,
    mu: jnp.ndarray,
    sigma: jnp.ndarray,
) -> tuple[jnp.ndarray, jnp.ndarray]:
    """Compute marginal log-likelihood and per-timestep log predictive increments via jax.lax.scan."""
    log_trans = jnp.log(jnp.clip(trans_probs, 1e-12, 1.0))
    emit_logp = dist.Normal(mu[None, :], sigma[None, :]).log_prob(y[:, None])  # (T, K)

    log_alpha_0 = jnp.log(jnp.clip(start_probs, 1e-12, 1.0)) + emit_logp[0]
    c0 = jax.scipy.special.logsumexp(log_alpha_0)
    log_alpha_0_norm = log_alpha_0 - c0

    def step(carry_log_alpha: jnp.ndarray, emit_t: jnp.ndarray) -> tuple[jnp.ndarray, jnp.ndarray]:
        log_pred = jax.scipy.special.logsumexp(carry_log_alpha[:, None] + log_trans, axis=0)
        log_alpha_t = log_pred + emit_t
        ct = jax.scipy.special.logsumexp(log_alpha_t)
        return log_alpha_t - ct, ct

    _, cs = jax.lax.scan(step, log_alpha_0_norm, emit_logp[1:])
    log_lik_t = jnp.concatenate([jnp.array([c0]), cs])
    return jnp.sum(log_lik_t), log_lik_t


def _bayes_hmm_numpyro_model(
    y: jnp.ndarray,
    n_states: int = 5,
    dirichlet_diag: float = 10.0,
    dirichlet_off_diag: float = 1.0,
    mu_prior_sd: float = 0.02,
    sigma_prior_sd: float = 0.03,
    order_by: str = "mu",
) -> None:
    """NumPyro generative model with marginalized HMM forward likelihood."""
    alpha = jnp.full((n_states, n_states), dirichlet_off_diag) + (dirichlet_diag - dirichlet_off_diag) * jnp.eye(n_states)
    start_probs = numpyro.sample("start_probs", dist.Dirichlet(jnp.ones(n_states)))
    trans_probs = numpyro.sample("trans_probs", dist.Dirichlet(alpha))

    if order_by == "sigma_desc":
        # Order volatility strictly descending (0=Risk-Off highest vol -> K-1=Risk-On lowest vol)
        sig_base_z = numpyro.sample("sig_base_z", dist.HalfNormal(1.0))
        d_sig_z = numpyro.sample("d_sig_z", dist.HalfNormal(1.0).expand([n_states - 1]).to_event(1))
        sig_asc = sig_base_z * (0.3 * sigma_prior_sd) + jnp.concatenate(
            [jnp.array([0.0]), jnp.cumsum(d_sig_z * (0.4 * sigma_prior_sd))]
        )
        sigma = numpyro.deterministic("sigma", sig_asc[::-1] + 1e-4)
        mu_z = numpyro.sample("mu_z", dist.Normal(0.0, 1.0).expand([n_states]).to_event(1))
        mu = numpyro.deterministic("mu", mu_z * mu_prior_sd)
    else:
        # Non-centered ordered means (0=Risk-Off lowest mean -> K-1=Risk-On highest mean)
        mu_0_z = numpyro.sample("mu_0_z", dist.Normal(0.0, 1.0))
        d_mu_z = numpyro.sample("d_mu_z", dist.HalfNormal(1.0).expand([n_states - 1]).to_event(1))
        mu_0 = mu_0_z * mu_prior_sd
        mu = numpyro.deterministic(
            "mu",
            jnp.concatenate([mu_0[None], mu_0 + jnp.cumsum(d_mu_z * mu_prior_sd)]),
        )
        sigma_z = numpyro.sample("sigma_z", dist.HalfNormal(1.0).expand([n_states]).to_event(1))
        sigma = numpyro.deterministic("sigma", sigma_z * sigma_prior_sd + 1e-6)

    total_ll, log_lik_t = _forward_log_lik_jax(y, start_probs, trans_probs, mu, sigma)
    numpyro.factor("hmm_forward_ll", total_ll)
    numpyro.deterministic("log_lik_obs", log_lik_t)


def forward_backward_numpy(
    y: np.ndarray,
    start_probs: np.ndarray,
    trans_probs: np.ndarray,
    mu: np.ndarray,
    sigma: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    """Compute exact filtered and smoothed state probabilities for fixed HMM parameters."""
    n = len(y)
    k = len(mu)
    emit_logp = -0.5 * np.log(2.0 * np.pi * (sigma[None, :] ** 2)) - 0.5 * ((y[:, None] - mu[None, :]) / sigma[None, :]) ** 2
    log_trans = np.log(np.clip(trans_probs, 1e-12, 1.0))

    # Forward pass
    log_alpha = np.zeros((n, k), dtype=float)
    la = np.log(np.clip(start_probs, 1e-12, 1.0)) + emit_logp[0]
    la -= logsumexp(la)
    log_alpha[0] = la
    for t in range(1, n):
        la = logsumexp(la[:, None] + log_trans, axis=0) + emit_logp[t]
        la -= logsumexp(la)
        log_alpha[t] = la
    filtered = np.exp(log_alpha)

    # Backward pass
    log_beta = np.zeros((n, k), dtype=float)
    lb = np.zeros(k, dtype=float)
    for t in range(n - 2, -1, -1):
        lb = logsumexp(log_trans + emit_logp[t + 1][None, :] + lb[None, :], axis=1)
        lb -= logsumexp(lb)
        log_beta[t] = lb

    log_gamma = log_alpha + log_beta
    log_gamma -= logsumexp(log_gamma, axis=1, keepdims=True)
    smoothed = np.exp(log_gamma)
    return filtered, smoothed


def fit_bayesian_hmm(
    y: np.ndarray,
    n_states: int = 5,
    dirichlet_diag: float = 10.0,
    dirichlet_off_diag: float = 1.0,
    mu_prior_sd: float = 0.02,
    sigma_prior_sd: float = 0.03,
    num_chains: int = 4,
    num_warmup: int = 1000,
    num_samples: int = 1000,
    target_accept_prob: float = 0.95,
    order_by: str = "mu",
    seed: int = 42,
    save_nc_path: Path | None = None,
) -> dict[str, Any]:
    """Run NUTS on the marginalized HMM, check ArviZ diagnostics, and compute credible bands."""
    y_arr = np.asarray(y, dtype=float)
    kernel = NUTS(_bayes_hmm_numpyro_model, target_accept_prob=target_accept_prob)
    mcmc = MCMC(
        kernel,
        num_warmup=num_warmup,
        num_samples=num_samples,
        num_chains=num_chains,
        chain_method="sequential",
        progress_bar=False,
    )
    mcmc.run(
        jax.random.PRNGKey(seed),
        y=jnp.asarray(y_arr),
        n_states=n_states,
        dirichlet_diag=dirichlet_diag,
        dirichlet_off_diag=dirichlet_off_diag,
        mu_prior_sd=mu_prior_sd,
        sigma_prior_sd=sigma_prior_sd,
        order_by=order_by,
    )

    posterior = mcmc.get_samples(group_by_chain=True)
    log_lik_obs = np.asarray(posterior.pop("log_lik_obs"))  # (chains, draws, T)
    post_dict = {k: np.asarray(v) for k, v in posterior.items()}
    ll_dict = {"y": log_lik_obs}
    ss_dict = {"diverging": np.asarray(mcmc.get_extra_fields(group_by_chain=True)["diverging"])}
    if "data" in inspect.signature(az.from_dict).parameters:
        idata = az.from_dict({"posterior": post_dict, "log_likelihood": ll_dict, "sample_stats": ss_dict})
    else:
        idata = az.from_dict(posterior=post_dict, log_likelihood=ll_dict, sample_stats=ss_dict)

    summary = az.summary(idata, var_names=["mu", "sigma", "trans_probs"])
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
        "Bayesian HMM K=%d: rhat_max=%.4f, ess_bulk_min=%.1f, ess_tail_min=%.1f, div=%d -> %s",
        n_states,
        rhat_max,
        ess_bulk_min,
        ess_tail_min,
        n_divergences,
        status,
    )

    if save_nc_path is not None:
        save_nc_path.parent.mkdir(parents=True, exist_ok=True)
        idata.to_netcdf(str(save_nc_path))

    # Posterior-mean parameters for filtered probabilities
    flat_samples = mcmc.get_samples(group_by_chain=False)
    mu_mean = np.mean(np.asarray(flat_samples["mu"]), axis=0)
    sig_mean = np.mean(np.asarray(flat_samples["sigma"]), axis=0)
    trans_mean = np.mean(np.asarray(flat_samples["trans_probs"]), axis=0)
    start_mean = np.mean(np.asarray(flat_samples["start_probs"]), axis=0)
    filtered_mean, smoothed_mean = forward_backward_numpy(y_arr, start_mean, trans_mean, mu_mean, sig_mean)

    # Credible bands across posterior draws (subsample up to 200 draws for speed)
    n_total_draws = len(flat_samples["mu"])
    rng = np.random.default_rng(seed)
    draw_idx = rng.choice(n_total_draws, size=min(150, n_total_draws), replace=False)
    smooth_draws = np.zeros((len(draw_idx), len(y_arr), n_states), dtype=float)
    for j, di in enumerate(draw_idx):
        _, sm_j = forward_backward_numpy(
            y_arr,
            np.asarray(flat_samples["start_probs"][di]),
            np.asarray(flat_samples["trans_probs"][di]),
            np.asarray(flat_samples["mu"][di]),
            np.asarray(flat_samples["sigma"][di]),
        )
        smooth_draws[j] = sm_j

    smoothed_q05 = np.quantile(smooth_draws, 0.05, axis=0)
    smoothed_q95 = np.quantile(smooth_draws, 0.95, axis=0)
    expected_durations = 1.0 / np.clip(1.0 - np.diag(trans_mean), 1e-6, 1.0)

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
        "mu_mean": mu_mean,
        "sigma_mean": sig_mean,
        "trans_mean": trans_mean,
        "start_mean": start_mean,
        "expected_durations": expected_durations,
        "filtered_probs": filtered_mean,
        "smoothed_probs": smoothed_mean,
        "smoothed_q05": smoothed_q05,
        "smoothed_q95": smoothed_q95,
    }
