# models/bvar_pymc.py
import numpy as np
import pandas as pd

def prepare_var_lags(df, p=2):
    """
    Returns Y (T-p, k) and X (T-p, k*p + 1) with intercept.
    """
    df = df.dropna()
    Y = df.values
    T, k = Y.shape
    Y_t = Y[p:]
    X = []
    for t in range(p, T):
        lags = []
        for i in range(1, p+1):
            lags.append(Y[t-i])
        X.append(np.concatenate(lags, axis=0))
    X = np.asarray(X)
    X = np.column_stack([np.ones(len(X)), X])  # intercept
    return Y_t, X, k

def fit_bvar_pymc(df, p=2, draws=1000, tune=1000, target_accept=0.9, seed=42):
    import pymc as pm
    import arviz as az

    Y_t, X, k = prepare_var_lags(df, p=p)
    n, m = X.shape

    with pm.Model() as model:
        # Minnesota-style priors can be built; here is a simple shrinkage prior:
        beta = pm.Normal("beta", mu=0.0, sigma=0.5, shape=(m, k))
        sigma = pm.HalfNormal("sigma", sigma=1.0, shape=(k,))

        mu = pm.math.dot(X, beta)  # (n,k)
        obs = pm.Normal("obs", mu=mu, sigma=sigma, observed=Y_t)

        idata = pm.sample(draws=draws, tune=tune, target_accept=target_accept, random_seed=seed)

    return idata
