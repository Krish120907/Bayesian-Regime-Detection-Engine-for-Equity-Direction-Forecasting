# r/hmm.R: 5-state Gaussian HMM via depmixS4 for Python vs R cross-check
suppressPackageStartupMessages({
  library(depmixS4)
})

args <- commandArgs(trailingOnly = TRUE)
in_csv <- ifelse(length(args) >= 1, args[1], "data/interim/crosscheck_inputs.csv")
out_probs_csv <- ifelse(length(args) >= 2, args[2], "data/interim/crosscheck_r_hmm_probs.csv")
out_trans_csv <- ifelse(length(args) >= 3, args[3], "data/interim/crosscheck_r_hmm_trans.csv")

df <- read.csv(in_csv)
set.seed(42)

mod <- depmix(
  response = list(ret_21d ~ 1, rvol_21d ~ 1, vix_level ~ 1),
  data = df,
  nstates = 5,
  family = list(gaussian(), gaussian(), gaussian())
)
fit_mod <- fit(mod, verbose = FALSE)
post <- posterior(fit_mod, type = "filtering")

write.csv(post, out_probs_csv, row.names = FALSE)
trans_mat <- sapply(1:5, function(i) getpars(fit_mod@transition[[i]]))
write.csv(t(trans_mat), out_trans_csv, row.names = FALSE)
