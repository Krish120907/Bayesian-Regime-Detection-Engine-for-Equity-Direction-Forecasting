# r/changepoint.R: Offline/online changepoint cross-check via changepoint package
suppressPackageStartupMessages({
  library(changepoint)
})

args <- commandArgs(trailingOnly = TRUE)
in_csv <- ifelse(length(args) >= 1, args[1], "data/interim/crosscheck_inputs.csv")
out_csv <- ifelse(length(args) >= 2, args[2], "data/interim/crosscheck_r_changepoints.csv")

df <- read.csv(in_csv)
cp <- cpt.meanvar(df$ret_1d, method = "PELT", penalty = "MBIC")
write.csv(data.frame(changepoint_idx = cpts(cp)), out_csv, row.names = FALSE)
