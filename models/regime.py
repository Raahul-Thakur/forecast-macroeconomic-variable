# models/regime.py
import pandas as pd
import statsmodels.api as sm

def fit_markov_switching(y, k_regimes=2, switching_variance=True):
    """
    y: pandas Series (e.g., inflation YoY)
    """
    y2 = y.dropna()
    model = sm.tsa.MarkovRegression(
        y2,
        k_regimes=k_regimes,
        trend="c",
        switching_variance=switching_variance
    )
    res = model.fit(disp=False)
    return res

def regime_probs(res):
    # smoothed probabilities of each regime
    return res.smoothed_marginal_probabilities
