# data_fred.py
import hashlib
from pathlib import Path

import pandas as pd
from pandas_datareader import data as pdr


def _fred_cache_path(series_ids, start, end, freq):
    cache_dir = Path(__file__).resolve().parent / ".cache" / "fred"
    cache_dir.mkdir(parents=True, exist_ok=True)
    key = repr((tuple(series_ids), start, end, freq)).encode("utf-8")
    digest = hashlib.sha256(key).hexdigest()[:16]
    return cache_dir / f"fred_{digest}.pkl"


def load_fred(
    series_ids,
    start="1990-01-01",
    end=None,
    freq="MS",
    timeout=15,
    retry_count=2,
    pause=0.5,
    use_cache=True,
):
    """
    Load multiple FRED series into a single DataFrame with a DateTimeIndex.
    freq="MS" => monthly start frequency. For rates like GDP (quarterly), we keep as-is.
    """
    cache_path = _fred_cache_path(series_ids, start, end, freq)

    try:
        df = pdr.DataReader(
            series_ids,
            "fred",
            start=start,
            end=end,
            timeout=timeout,
            retry_count=retry_count,
            pause=pause,
        )
        df = df.sort_index()
        if freq:
            df = df.asfreq(freq)
        if use_cache:
            df.to_pickle(cache_path)
        return df
    except Exception as exc:
        if use_cache and cache_path.exists():
            return pd.read_pickle(cache_path)
        raise RuntimeError(
            "Could not load data from FRED. The service may be slow or unreachable; "
            "try again, switch to synthetic test data, or use the same series after "
            "a successful cached load."
        ) from exc

def yoy(df, col):
    return df[col].pct_change(12) * 100

def diff(df, col, periods=1):
    return df[col].diff(periods)

def standardize(df):
    return (df - df.mean()) / df.std(ddof=0)
