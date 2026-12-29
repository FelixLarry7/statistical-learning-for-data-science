d <- read.csv("ghana_columns.csv")
b <- unname(coef(lm(security ~ food + other, data = d)))
python <- c(-0.0989578464, 0.0030297637, -0.0012393622)
cat("largest gap, coefficients:", signif(max(abs(b - python)), 2), "\n")

s_r <- svd(scale(d[, c("food", "other")]))$d      # divisor n - 1
s_np <- s_r * sqrt(nrow(d) / (nrow(d) - 1))       # divisor n
print(round(rbind(scale_R = s_r, numpy = s_np), 6))
