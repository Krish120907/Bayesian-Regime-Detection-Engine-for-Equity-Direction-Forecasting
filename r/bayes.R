# r/bayes.R: Marginalized Bayesian HMM in Stan (cmdstanr / rstan)
stan_code <- "
data {
  int<lower=1> T;
  int<lower=1> K;
  vector[T] y;
}
parameters {
  simplex[K] start_probs;
  simplex[K] trans_probs[K];
  ordered[K] mu;
  vector<lower=0>[K] sigma;
}
model {
  start_probs ~ dirichlet(rep_vector(1.0, K));
  for (k in 1:K) {
    vector[K] alpha = rep_vector(1.0, K);
    alpha[k] = 10.0;
    trans_probs[k] ~ dirichlet(alpha);
  }
  mu ~ normal(0, 0.02);
  sigma ~ normal(0, 0.03);

  // Marginalized forward algorithm
  {
    vector[K] log_alpha;
    for (k in 1:K)
      log_alpha[k] = log(start_probs[k]) + normal_lpdf(y[1] | mu[k], sigma[k]);
    for (t in 2:T) {
      vector[K] next_alpha;
      for (j in 1:K) {
        vector[K] acc;
        for (i in 1:K)
          acc[i] = log_alpha[i] + log(trans_probs[i, j]);
        next_alpha[j] = log_sum_exp(acc) + normal_lpdf(y[t] | mu[j], sigma[j]);
      }
      log_alpha = next_alpha;
    }
    target += log_sum_exp(log_alpha);
  }
}
"
writeLines(stan_code, "r/bayes_hmm.stan")
cat("Stan marginalized HMM model written to r/bayes_hmm.stan\n")
