# Pilot B run plan

Fixed on 28 December 2026, before the main run. The twelve settings, the 2,000 replications, the five learners and the seed rule
(2 x 10^7 + 10^4 c + r) are those of Table J.4 in the Stage 2 blueprint. Nothing in that table was removed.

## Details that the blueprint left open
- Nearest neighbours: Euclidean distance on the raw predictors; 2, 15 or 50 neighbours. Without cross-fitting, a case is its own nearest neighbour.
- Lasso: 19 polynomial terms up to degree three when there are 3 predictors, the raw predictors when there are 200. Penalty by five-fold
  cross-validation inside the training cases, at the smallest error. Propensities use the logistic version.
- Random forest: 100 trees, at least 5 cases in a leaf, floor(sqrt(p)) predictors tried at each split (the defaults of the R package ranger
  for the last two), split points on 32 quantile bins.
- Learned propensities are kept between 0.05 and 0.95, as in the design test. Results with 0.01 and 0.99, the DoubleML default, are saved too.
- One set of folds per dataset, shared by all learners.

## Additions, made before the main run
1. The true nuisance functions are used as a sixth "learner". This shows what the estimator does when nothing has to be learned.
2. A plug-in estimate without an orthogonal score is saved beside each orthogonal estimate. For the partially linear model its function g is
   learned from Y - theta D with the true theta, an advantage that no analyst has. With 200 predictors it is not run for the forest.
3. In setting 12 a third scheme keeps whole villages in one fold, and a standard error that sums scores by village is saved.
4. The error of each learned function against the truth is saved, so that the rate condition can be examined.

## Timing trials
Three trial versions of the code ran on one to three replications of each setting. They found that the forest and the logistic lasso were too slow.
Both were rewritten, and the forest now tries floor(sqrt(p)) predictors, not p/3. No coverage or bias was computed from the trials.

## Change logged at 16:16 on 28 December 2026, after settings 6 and 1 had finished
5. A further plug-in estimate is added for setting 3: the coefficient of the treatment in one lasso of the outcome on treatment and predictors,
   with the treatment unpenalised and the penalty chosen by cross-validation. Reason: the plug-in of addition 2 uses the true effect when it learns
   g, so its spread is smaller than any analyst could obtain. In setting 1, where confounding is weak, it even does better than the orthogonal estimate.
   That result is reported. The new estimate is the one that an analyst could compute. It uses the datasets of the main run and changes no other result.

## Change logged at 17:44 on 28 December 2026, after all twelve settings had finished
6. A check is added to explain one result. In setting 4 the lasso covered the truth more often without cross-fitting (82.4 per cent) than with it
   (46.7 per cent). Ordinary least squares on treatment and all 200 predictors is computed for the same datasets of settings 3 and 4, to see
   whether the version without cross-fitting owes its low bias to being close to least squares. Nothing else is changed.
