# models/var_svar.py
import numpy as np
import pandas as pd
from statsmodels.tsa.api import VAR
from statsmodels.tsa.vector_ar.svar_model import SVAR

def fit_var(df, maxlags=12, ic="aic"):
    df2 = df.dropna()
    model = VAR(df2)
    res = model.fit(maxlags=maxlags, ic=ic)
    return res

def forecast_var(res, steps=12):
    y = res.endog
    lag_order = res.k_ar
    y_last = y[-lag_order:]
    fc = res.forecast(y_last, steps=steps)
    idx = pd.date_range(start=res.model.data.dates[-1], periods=steps+1, freq=res.model.data.freq)[1:]
    return pd.DataFrame(fc, index=idx, columns=res.names)

def fit_svar(df, A_mask=None, B_mask=None, maxlags=4, ic="aic"):
    """
    A_mask / B_mask: matrices with 1 on diagonal and 'E' entries for estimated params.
    Use svar_type='A' or 'AB' depending on identification choice.
    """
    df2 = df.dropna()
    if A_mask is None:
        # simple recursive (Cholesky-like) A structure example for 3 variables:
        k = df2.shape[1]
        A_mask = np.eye(k, dtype=object)
        for i in range(1, k):
            for j in range(i):
                A_mask[i, j] = 'E'  # lower-triangular estimated
    model = SVAR(df2, svar_type='A', A=A_mask)
    res = model.fit(maxlags=maxlags, ic=ic)
    return res
