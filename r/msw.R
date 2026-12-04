# r/msw.R: 3-regime Markov-Switching Regression via MSwM
suppressPackageStartupMessages({
  library(MSwM)
})

args <- commandArgs(trailingOnly = TRUE)
in_csv <- ifelse(length(args) >= 1, args[1], "data/interim/crosscheck_inputs.csv")
out_csv <- ifelse(length(args) >= 2, args[2], "data/interim/crosscheck_r_msw_probs.csv")

df <- read.csv(in_csv)
lm_fit <- lm(ret_1d ~ 1, data = df)
msw_fit <- msmFit(lm_fit, k = 3, sw = c(TRUE, TRUE), control = list(parallelization = FALSE))
write.csv(msw_fit@Fit@filtProb, out_csv, row.names = FALSE)
