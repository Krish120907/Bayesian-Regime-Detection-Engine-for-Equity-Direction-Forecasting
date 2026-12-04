# r/conformal.R: Split-conformal LAC calibration and ECE cross-check
args <- commandArgs(trailingOnly = TRUE)
in_csv <- ifelse(length(args) >= 1, args[1], "data/interim/crosscheck_conformal_inputs.csv")
out_csv <- ifelse(length(args) >= 2, args[2], "data/interim/crosscheck_r_conformal_metrics.csv")

df <- read.csv(in_csv)
p_cols <- paste0("prob_", 0:4)
probs <- as.matrix(df[, p_cols])
y <- df$y_true + 1L

n <- nrow(df)
cal_n <- floor(0.3 * n)
cal_scores <- 1.0 - probs[cbind(1:cal_n, y[1:cal_n])]
alpha <- 0.10
level <- min(1.0, ceiling((cal_n + 1) * (1.0 - alpha)) / cal_n)
q_hat <- as.numeric(quantile(cal_scores, probs = level, type = 1))

eval_probs <- probs[(cal_n + 1):n, , drop = FALSE]
eval_y <- y[(cal_n + 1):n]
cov <- mean((1.0 - eval_probs[cbind(1:length(eval_y), eval_y)]) <= q_hat)

# Top-label ECE (10 bins)
conf <- apply(eval_probs, 1, max)
pred <- apply(eval_probs, 1, which.max)
acc <- as.numeric(pred == eval_y)
bins <- seq(0, 1, length.out = 11)
ece <- 0.0
for (b in 1:10) {
  m <- (conf > bins[b]) & (conf <= bins[b + 1])
  if (sum(m) > 0) ece <- ece + (sum(m) / length(eval_y)) * abs(mean(acc[m]) - mean(conf[m]))
}
write.csv(data.frame(q_hat = q_hat, coverage = cov, ece = ece), out_csv, row.names = FALSE)
