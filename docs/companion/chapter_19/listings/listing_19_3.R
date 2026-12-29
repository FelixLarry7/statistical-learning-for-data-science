library(DoubleML); library(mlr3); library(mlr3learners)

train <- lapply(1:5, function(k) which(s$fold != k))
test  <- lapply(1:5, function(k) which(s$fold == k))
data  <- double_ml_data_from_data_frame(
  s, y_col = "y", d_cols = "d", x_cols = predictors)
model <- DoubleMLIRM$new(
  data, ml_g = lrn("regr.lm"),
  ml_m = lrn("classif.log_reg", epsilon = 1e-14, maxit = 100),
  n_folds = 5, trimming_threshold = 0.05,
  draw_sample_splitting = FALSE)
model$set_sample_splitting(list(train_ids = train, test_ids = test))
model$fit()
c(estimate = model$coef, se = model$se)
