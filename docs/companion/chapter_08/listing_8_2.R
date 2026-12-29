d <- read.csv("ghana_rules.csv")
Z <- d[, c("food", "other", "durable", "farm",
           "business", "wage", "loans", "savings")]
full <- prcomp(Z, scale. = TRUE)
cat("share of variance", round(full$sdev^2 / 8, 3)[1:3], "\n")
set.seed(810)
rows <- split(seq_len(nrow(d)), d$village)
match <- replicate(500, {
  i <- unlist(rows[sample(length(rows), replace = TRUE)])
  again <- prcomp(Z[i, ], scale. = TRUE)$rotation
  abs(colSums(again * full$rotation))[1:3]       # |cosine|
})
print(round(apply(match, 1, quantile, c(0.05, 0.5)), 3))
