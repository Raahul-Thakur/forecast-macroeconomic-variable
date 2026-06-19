pip install pandas numpy matplotlib statsmodels scikit-learn xgboost pandas-datareader streamlit plotly
pip install pymc arviz pytensor
pip install darts torch pytorch-lightning

- statsmodels gives you VAR/SVAR, DFM, DynamicFactorMQ, MarkovRegression, UnobservedComponents. 
- PyMC has a ready Bayesian VAR example pattern. 
- Darts provides a clean Transformer model API for time series forecasting.


## What you should build next (to make this “quant-research ready”)

1. Model comparison harness
One function that runs all models on the same split + outputs a leaderboard.

2. Proper nowcasting setup
Add quarterly GDP (e.g., GDPC1) + monthly indicators, and use DynamicFactorMQ for mixed-frequency nowcasts. This is exactly what DynamicFactorMQ is designed for.

3. SVAR identification
Implement a clean UI for selecting A/B masks (recursive vs theory-based).

If you want, I can also provide a single “run_all_models.py” that:

- pulls a macro panel from FRED,
- trains VAR/SVAR/DFM/UC/Markov/Transformer,
- backtests,
- and exports a results CSV + charts for your portfolio.