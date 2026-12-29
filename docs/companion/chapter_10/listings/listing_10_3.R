violation <- function(X, y, b, lam, rho = 1) {
  g  <- drop(crossprod(X, y - X %*% b))/length(y)
  g  <- g - lam*(1 - rho)*b
  on <- b != 0
  max(abs(g[on] - rho*lam*sign(b[on])), abs(g[!on]) - rho*lam, 0)
}
