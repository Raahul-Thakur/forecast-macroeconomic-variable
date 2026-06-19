# models/dfm.py
import numpy as np
import pandas as pd
import statsmodels.api as sm

def fit_dfm(endog_df, k_factors=1, factor_order=1, error_order=1):
    """
    endog_df: DataFrame of standardized macro series (monthly), shape [T, N]
    """
    model = sm.tsa.DynamicFactor(
        endog=endog_df.dropna(),
        k_factors=k_factors,
        factor_order=factor_order,
        error_order=error_order
    )
    res = model.fit(disp=False)
    return res

def forecast_dfm(res, steps=12):
    fc = res.get_forecast(steps=steps)
    mean = fc.predicted_mean
    return mean  # DataFrame

# add to models/dfm.py
def fit_dfm_mq(mq_df, factors=1, factor_orders=1):
    """
    mq_df: DataFrame with mixed frequency (e.g., monthly indicators + quarterly GDP with NaNs in non-quarter months).
    """
    model = sm.tsa.DynamicFactorMQ(
        mq_df,
        factors=factors,
        factor_orders=factor_orders,
        # standardize=True is often used in nowcasting setups
        standardize=True
    )
    res = model.fit(disp=False)
    return res

def nowcast_mq(res, steps=3):
    """
    Forecast / nowcast forward. For quarterly target, you’ll interpret the quarterly timestamps.
    """
    fc = res.get_forecast(steps=steps)
    return fc.predicted_mean

