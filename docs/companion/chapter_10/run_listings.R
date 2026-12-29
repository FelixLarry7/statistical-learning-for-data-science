# Runs Listings 10.2, 10.3 and 10.5 exactly as printed, on the chapter data. Usage: Rscript run_listings.R (from this folder)
.libPaths(c(Sys.getenv("MSP_RLIB"), .libPaths()))
d <- read.csv("data/ch10_design.csv"); y <- d$y; half <- d$half == 1; X <- as.matrix(d[, paste0("x", 1:50)]); dimnames(X) <- NULL
for (k in c("2", "3", "5")) source(sprintf("listings/listing_10_%s.R", k))
cat("violation:", violation(X, y, lasso, lam), "\n"); print(round(cbind(S, same, conditional$ci), 3)); print(round(cbind(S0, split), 3))
