# Runs Listing 19.3 exactly as printed, then two further comparisons. Usage: Rscript run_listings.R (from this folder)
.libPaths(c(Sys.getenv("MSP_RLIB"), .libPaths())); suppressMessages(library(mlr3)); lgr::get_logger("mlr3")$set_threshold("warn")
square <- function(s) { for (j in 1:3) s[[paste0("z", j)]] <- s[[paste0("x", j)]]^2; s }
s <- square(read.csv("data/ch19_sample.csv")); predictors <- c("x1", "x2", "x3", "z1", "z2", "z3")
source("listings/listing_19_3.R"); rows <- list(c("interactive; least squares and logistic", sprintf("%.17g", c(model$coef, model$se))))
s <- square(read.csv("data/ch19_sample_plr.csv")); data <- double_ml_data_from_data_frame(s, y_col = "y", d_cols = "d", x_cols = predictors)
folds <- list(train_ids = lapply(1:5, function(k) which(s$fold != k)), test_ids = lapply(1:5, function(k) which(s$fold == k)))
lasso <- lrn("regr.glmnet", lambda = 0.05, alpha = 1, standardize = FALSE, thresh = 1e-16, maxit = 1e7)
for (l in list(list("partially linear; least squares", lrn("regr.lm")), list("partially linear; lasso, penalty 0.05", lasso))) {
  o <- DoubleMLPLR$new(data, ml_l = l[[2]]$clone(), ml_m = l[[2]]$clone(), n_folds = 5, draw_sample_splitting = FALSE)
  o$set_sample_splitting(folds); o$fit(); rows[[length(rows) + 1]] <- c(l[[1]], sprintf("%.17g", c(o$coef, o$se))) }
out <- as.data.frame(do.call(rbind, rows)); names(out) <- c("comparison", "estimate", "se"); write.csv(out, "outputs/r_estimates.csv", row.names = FALSE); print(out)
