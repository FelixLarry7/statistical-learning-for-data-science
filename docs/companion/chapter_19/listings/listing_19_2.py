import doubleml as dml
from sklearn.linear_model import LinearRegression, LogisticRegression

def logistic():
    return LogisticRegression(C=np.inf, solver="newton-cholesky",
                              tol=1e-12, max_iter=1000)

theta, se, scores = average_effect(X, D, Y, fold,
                                   LinearRegression, logistic)
model = dml.DoubleMLIRM(
    dml.DoubleMLData.from_arrays(X, Y, D),
    ml_g=LinearRegression(), ml_m=logistic(), n_folds=5,
    trimming_threshold=0.05, draw_sample_splitting=False)
model.set_sample_splitting([[(np.flatnonzero(fold != k),
                              np.flatnonzero(fold == k))
                             for k in range(1, 6)]])
model.fit()
model.sensitivity_analysis(cf_y=0.05, cf_d=0.05, rho=1.0)
