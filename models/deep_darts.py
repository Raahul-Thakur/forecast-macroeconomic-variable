# models/deep_darts.py
import pandas as pd
from darts import TimeSeries
from darts.models import TransformerModel

def fit_transformer(series: pd.Series, input_chunk_length=36, output_chunk_length=12, n_epochs=50):
    ts = TimeSeries.from_series(series.dropna())
    n_obs = len(ts)
    if n_obs < 12:
        raise ValueError("Transformer needs at least 12 non-missing observations.")

    input_chunk_length = min(input_chunk_length, max(6, n_obs // 3))
    output_chunk_length = min(output_chunk_length, max(1, n_obs - input_chunk_length))

    model = TransformerModel(
        input_chunk_length=input_chunk_length,
        output_chunk_length=output_chunk_length,
        n_epochs=n_epochs,
        random_state=42,
        batch_size=32,
        model_name="macro_transformer",
        force_reset=True,
        save_checkpoints=False,
    )
    model.fit(ts, verbose=False)
    return model, ts, None

def forecast_transformer(model, train_series, steps=12):
    pred = model.predict(steps, series=train_series)
    return pred
