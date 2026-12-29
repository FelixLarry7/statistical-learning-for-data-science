s <- read.csv("switchers.csv")
lagged <- grep("^l_", names(s), value = TRUE)
for (group in c("village + factor(wave)", "vw")) {
  rhs <- paste(c(lagged, group), collapse = " + ")
  u <- v <- numeric(nrow(s))
  for (k in 1:5) {                       # residuals from the other folds
    tr <- s$fold != k
    fy <- lm(as.formula(paste("dy ~", rhs)), s[tr, ])
    fd <- lm(as.formula(paste("sw ~", rhs)), s[tr, ])
    u[!tr] <- s$dy[!tr] - predict(fy, s[!tr, ])
    v[!tr] <- s$sw[!tr] - predict(fd, s[!tr, ])
  }
  theta <- sum(u * v) / sum(v^2)
  psi <- (u - theta * v) * v
  se <- sqrt(sum(rowsum(psi, s$farm)^2)) / sum(v^2)   # farms as clusters
  cat(group, ":", round(theta, 4), "clustered s.e.", round(se, 3), "\n")
}
n <- table(s$vw, factor(s$sw, labels = c("stayed", "switched")))
print(n[n[, "switched"] > 0, ])
