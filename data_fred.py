# data_fred.py
import hashlib
import time
from io import StringIO
from pathlib import Path

import pandas as pd
import requests


FRED_CSV_URL = "https://fred.stlouisfed.org/graph/fredgraph.csv"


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
    if isinstance(series_ids, str):
        series_ids = [series_ids]
    if not series_ids:
        raise ValueError("series_ids must contain at least one FRED series ID")

    cache_path = _fred_cache_path(series_ids, start, end, freq)

    try:
        frames = []
        for series_id in series_ids:
            params = {"id": series_id, "cosd": start}
            if end is not None:
                params["coed"] = end

            response = None
            for attempt in range(retry_count + 1):
                try:
                    response = requests.get(FRED_CSV_URL, params=params, timeout=timeout)
                    response.raise_for_status()
                    break
                except requests.RequestException:
                    if attempt == retry_count:
                        raise
                    time.sleep(pause)

            frame = pd.read_csv(
                StringIO(response.text),
                index_col=0,
                parse_dates=True,
                na_values=".",
            )
            frame.index.name = None
            frames.append(frame.rename(columns={frame.columns[0]: series_id}))

        df = pd.concat(frames, axis=1)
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
