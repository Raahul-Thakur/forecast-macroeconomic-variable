# models/statespace_kalman.py
import pandas as pd
import statsmodels.api as sm

def fit_local_level_seasonal(y, seasonal=12):
    """
    y: pandas Series monthly. Local level + seasonal component.
    """
    y2 = y.dropna()
    model = sm.tsa.UnobservedComponents(
        y2,
        level="local level",
        seasonal=seasonal
    )
    res = model.fit(disp=False)
    return res

def forecast_uc(res, steps=12, freq="MS"):
    fc = res.get_forecast(steps=steps)
    mean = fc.predicted_mean
    return mean
