"""Session-local parsing and time-series operations. No shared caches."""
import csv
import numpy as np
import pandas as pd


def read_table(source):
    source.seek(0)
    header = source.readline(65536).decode("utf-8-sig").strip("\r\n")
    source.seek(0)
    if not header or "\x00" in header:
        raise ValueError("Expected a UTF-8 text file with a header row.")
    sep = csv.Sniffer().sniff(header, delimiters=",;\t").delimiter
    names = [s.strip() for s in next(csv.reader([header], delimiter=sep))]
    if len(names) < 2 or not all(names) or len(set(names)) != len(names):
        raise ValueError("Provide at least two distinct, named columns.")
    df = pd.read_csv(source, sep=sep, na_values=["?", "NULL", "NA", "NaN"],
                     skipinitialspace=True, encoding="utf-8-sig", low_memory=False)
    if df.empty or not isinstance(df.index, pd.RangeIndex):
        raise ValueError("Check the header and number of fields in each record.")
    df.columns = names
    return df


def defaults(df):
    lookup = {c.lower(): c for c in df}
    # Fall back to date-shaped values when the time column has a custom name.
    fallback = next((c for c in df if df[c].head(32).astype("string").str.match(
        r"^\d{1,4}[-/]\d{1,2}[-/]\d{1,4}").any()), df.columns[0])
    date = next((lookup[k] for k in ("datetime", "timestamp", "date_time", "date", "time")
                 if k in lookup), fallback)
    clock = lookup.get("time") if date.lower() == "date" else None
    if date.lower() == "dteday":
        clock = lookup.get("hr")
    candidates = [c for c in df if c not in (date, clock)]
    if not candidates:
        raise ValueError("Include a target column alongside the timestamps.")
    preferred = next((lookup[k] for k in ("global_active_power", "target", "value", "mean", "cnt")
                      if lookup.get(k) in candidates), None)
    target = preferred or max(candidates, key=lambda c: pd.to_numeric(
        df[c].head(2000), errors="coerce").count())
    return date, clock, target


def analyze(df, date, clock, target, dayfirst, aggregation, cadence):
    if len({date, clock, target}) != 3:
        raise ValueError("Choose distinct timestamp and target columns.")
    text = df[date].astype("string")
    if text.head(32).str.fullmatch(r"\d{1,2}:\d{2}(:\d{2})?").any():
        raise ValueError("A time alone needs a separate date column.")
    if clock:
        timestring = df[clock].astype("string")
        if clock.lower() in ("hr","hour") and timestring.str.fullmatch(r"\d{1,2}").all():
            timestring = timestring.str.zfill(2) + ":00"
        text = text + " " + timestring
    fmt = "%d/%m/%Y %H:%M:%S" if dayfirst and clock and text.iloc[:20].str.fullmatch(
        r"\d{2}/\d{2}/\d{4} \d{2}:\d{2}:\d{2}").all() else "mixed"
    if text.head(32).str.match(r"^\d{4}[-/]").all():
        dayfirst = False
    times = pd.to_datetime(text, format=fmt, dayfirst=dayfirst, errors="coerce")
    if times.isna().any():
        raise ValueError(f"{times.isna().sum():,} invalid or blank timestamps. Check the date order and time column.")
    if times.dt.tz is not None:
        times = times.dt.tz_convert(None)
    values = pd.to_numeric(df[target], errors="coerce").to_numpy(dtype=float, na_value=np.nan)
    if np.isinf(values).any() or np.isnan(values).all():
        raise ValueError("Select a numeric target containing finite observations.")
    raw = pd.Series(values, index=pd.DatetimeIndex(times), name="Target").sort_index()
    invalid = int(raw.isna().sum() - df[target].isna().sum())
    duplicates = int(raw.index.duplicated().sum())
    series = raw.groupby(level=0).mean() if duplicates else raw
    delta = series.index[1:] - series.index[:-1]
    irregular = len(delta) > 0 and delta.min() != delta.max()
    step = None
    if cadence == "Auto" and len(delta):
        common = pd.Series(delta).value_counts()
        if len(common) == 1 or common.iloc[0] > len(delta)/2:
            step = common.index[0]
            if (delta % step != pd.Timedelta(0)).any():
                step = None
    elif cadence not in ("Unknown", "Auto"):
        step = pd.Timedelta(cadence)
        if (delta % step != pd.Timedelta(0)).any():
            raise ValueError("Timestamps do not align with that interval. Choose Auto or Unknown.")
    absent = None
    if step is not None:
        count = (series.index[-1] - series.index[0]) // step + 1
        if count > 5_000_000:
            raise ValueError("Expected grid exceeds five million steps. Choose Unknown or a shorter file.")
        absent = count - len(series)
        if absent:
            series = series.reindex(pd.date_range(series.index[0], periods=count, freq=step))
    if aggregation != "Original":
        unit = "h" if aggregation == "Hourly" else "D"
        if (series.index[-1]-series.index[0]) / pd.Timedelta(1, unit=unit) > 5_000_000:
            raise ValueError("Aggregation would create too many time steps.")
        series = series.resample(unit).mean()
    return dict(raw=raw, original=series, natural=series.isna(), invalid=invalid,
                duplicates=duplicates, irregular=irregular, step=step, absent=absent)


def runs(mask):
    edges = np.flatnonzero(np.diff(np.r_[False, np.asarray(mask, bool), False]))
    return edges[::2], edges[1::2]-edges[::2]


def simulate(series, percent, length, seed):
    rng = np.random.default_rng(seed)
    valid = series.notna().to_numpy()
    mask = np.zeros(len(series), bool)
    wanted = round(valid.sum()*percent/100)
    if length == 1:
        mask[rng.choice(np.flatnonzero(valid), wanted, replace=False)] = True
    else:
        starts, sizes = runs(valid)
        slots = sizes // length
        ids = np.repeat(np.arange(len(slots)), slots)
        offsets = rng.integers(0, sizes % length + 1)
        positions = starts[ids] + offsets[ids] + (np.arange(len(ids)) -
                    np.repeat(slots.cumsum()-slots, slots))*length
        chosen = rng.choice(positions, min(len(ids), wanted//length), replace=False)
        mask[(chosen[:, None] + np.arange(length)).ravel()] = True
    return pd.Series(mask, index=series.index), series.mask(mask)
