"""Chronological recovery and shared validation scoring for the live workspace."""
from time import perf_counter
from io import BytesIO
import numpy as np
import pandas as pd
from sklearn import config_context
from sklearn.impute import KNNImputer

METHODS = {
    "Forward Fill": "Carry the latest available reading forward.",
    "Mean": "Use the average of available training readings.",
    "Median": "Use the middle training reading, reducing the influence of extremes.",
    "Seasonal Fill": "Look back one period, then carry the last available value forward if needed.",
    "KNN": "Average nearby training readings using hour sine and cosine, weekday and month.",
}
KNN_LIMIT = 300_000


def period_for(a):
    if a.get("aggregation") == "Hourly":
        return 24
    if a.get("aggregation") == "Daily":
        return 7
    step = a["step"]
    if step is None:
        return 24
    return max(1, round(pd.Timedelta(days=7 if step >= pd.Timedelta(days=1) else 1)/step))


def features(s):
    angle = 2 * np.pi * s.index.hour / 24
    return np.column_stack((s.to_numpy(),np.sin(angle),np.cos(angle),
                            s.index.dayofweek / 6,s.index.month / 12))


def knn(s, end, k):
    missing = s.isna().to_numpy()
    if not missing.any() or not s.iloc[:end].count():
        return s.copy()
    if len(s) > KNN_LIMIT:
        raise ValueError("KNN requires a shorter series. Choose hourly or daily aggregation.")
    model = KNNImputer(n_neighbors=k).fit(features(s.iloc[:end]))
    # All missing queries with identical calendar features have identical distances.
    unique, inverse = np.unique(features(s[missing])[:,1:], axis=0, return_inverse=True)
    queries = np.column_stack((np.full(len(unique),np.nan),unique))
    with config_context(working_memory=16):
        estimates = model.transform(queries)[:,0]
    out = s.copy()
    out.iloc[np.flatnonzero(missing)] = estimates[inverse.ravel()]
    return out


def run(a, methods, k=5, period=24, report=None):
    original = a["original"]
    damaged = a.get("simulated",original).copy()
    n = len(damaged)
    train_end, val_end = int(n*.70), int(n*.85)
    train = damaged.iloc[:train_end]
    missing = damaged.isna()
    before = int(missing.sum())
    shared = missing & original.notna()
    if "artificial" in a:
        shared &= a["artificial"]
    shared.iloc[:train_end] = False
    shared.iloc[val_end:] = False
    functions = {
        "Forward Fill": damaged.ffill,
        "Mean": lambda: damaged.fillna(train.mean()),
        "Median": lambda: damaged.fillna(train.median()),
        "Seasonal Fill": lambda: damaged.fillna(damaged.shift(period)).ffill(),
        "KNN": lambda: knn(damaged,train_end,k),
    }
    first = int(damaged.notna().to_numpy().argmax()) if before<n else n
    filled, rows = {}, []
    for name in methods:
        if report:
            report(name)
        start = perf_counter()
        result = functions[name]()
        if first:
            result.iloc[:first] = np.nan
        seconds = perf_counter()-start
        filled[name] = result
        remaining = int(result.isna().sum())
        shared &= result.notna()
        rows.append({"Technique":name,"Missing before":before,"Recovered":before-remaining,
                     "Remaining":remaining,"Coverage (%)":100*(before-remaining)/before if before else np.nan,
                     "Time (s)":seconds})
    errors = pd.DataFrame({name:(values[shared]-original[shared]).abs()
                           for name,values in filled.items()})
    table = pd.DataFrame(rows).set_index("Technique")
    table["Validation MAE"] = errors.mean()
    table["Validation RMSE"] = np.sqrt((errors**2).mean())
    table["Validation count"] = len(errors)
    table["Rank"] = table["Validation MAE"].rank(method="min").astype("Int64") if len(methods)>1 else pd.NA
    table = table.sort_values("Rank",kind="stable").reset_index()
    return dict(damaged=damaged,filled=filled,errors=errors,
                table=table[["Rank","Technique","Validation MAE","Validation RMSE",
                             "Coverage (%)","Time (s)","Remaining","Missing before","Recovered","Validation count"]])


def records(a,r,idx,names):
    original = a["original"].iloc[idx]
    damaged = r["damaged"].iloc[idx]
    kind = np.where(original.isna(),"Natural",np.where(damaged.isna(),"Artificial","Observed"))
    data = pd.DataFrame({"Original":original,"Damaged":damaged,"Missing type":kind})
    for name in names:
        values = r["filled"][name].iloc[idx]
        data[name+" estimate"] = values.where(damaged.isna())
    return data.rename_axis("Timestamp").reset_index()


def export(a,r,selected=None):
    buffer = BytesIO()
    n = len(r["damaged"])
    for i in range(0,n,25000):
        idx = slice(i,i+25000)
        frame = records(a,r,idx,[selected] if selected else r["filled"])
        if selected:
            frame["Recovered series"] = r["filled"][selected].iloc[idx].to_numpy()
        frame.to_csv(buffer,index=False,header=i==0)
    return buffer.getvalue()
