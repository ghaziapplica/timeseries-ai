"""Session-independent training, validation selection and recursive inference."""
import json
from time import perf_counter
import numpy as np
import pandas as pd
from sklearn.linear_model import LinearRegression
from sklearn.ensemble import RandomForestRegressor
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline
from sklearn.svm import SVR
from sklearn.metrics import r2_score
from xgboost import XGBRegressor
from imputation import METHODS

MODELS = ("Linear Regression","Random Forest","XGBoost","SVR")
MODES = ("Automatic Model Selection","Manual Model Selection","Quick Demonstration")
FIXED = (("Mean",MODELS[0]),("KNN",MODELS[1]))
LIMIT = 75000


def config(mode=MODES[0],cpu=2):
    quick = mode == MODES[2]
    return dict(mode=mode,cpu=cpu,trees=12 if quick else 100,depth=8 if quick else 12,
                leaf=5,rounds=40 if quick else 300,rate=.05,xdepth=5,subsample=.8,
                c=3.,epsilon=.1,svr_rows=1200 if quick else 8000,seed=42)


def estimator(name,c):
    if name==MODELS[0]:
        return LinearRegression(n_jobs=c["cpu"])
    if name==MODELS[1]:
        return RandomForestRegressor(n_estimators=c["trees"],max_depth=c["depth"],
            min_samples_leaf=c["leaf"],random_state=c["seed"],n_jobs=c["cpu"])
    if name==MODELS[2]:
        return XGBRegressor(n_estimators=c["rounds"],learning_rate=c["rate"],
            max_depth=c["xdepth"],subsample=c["subsample"],random_state=c["seed"],n_jobs=c["cpu"])
    if name==MODELS[3]:
        return make_pipeline(StandardScaler(),SVR(C=c["c"],epsilon=c["epsilon"]))
    raise ValueError("Unsupported model")


def frequency(a):
    return {"Hourly":pd.Timedelta(hours=1),"Daily":pd.Timedelta(days=1)}.get(
        a.get("aggregation"),a.get("step"))


def lags_for(step):
    if step is None or step<=pd.Timedelta(0):
        raise ValueError("Choose a known interval or aggregate to hourly or daily data first.")
    if step>=pd.Timedelta(days=1):
        return [1,2,3,7,14,28]
    day = round(pd.Timedelta(days=1)/step)
    return sorted({1,2,3,day,2*day,7*day})


def calendar(index):
    angle = 2*np.pi*index.hour/24
    return np.column_stack([np.sin(angle),np.cos(angle),index.dayofweek,index.month])


def features(series,lags):
    return np.column_stack([*(series.shift(i).to_numpy() for i in lags),calendar(series.index)])


def prepare(a):
    s = a["original"]
    n = len(s)
    if n>LIMIT:
        raise ValueError(f"Limit {LIMIT:,} steps. Aggregate to hourly or daily data or upload a shorter series.")
    lags = lags_for(frequency(a))
    if int(.7*n)<=max(lags)+1:
        raise ValueError(f"Insufficient training history. More than {max(lags)+1} training steps required.")
    filled = a["recovery"]["filled"]
    xs = {m:features(v,lags) for m,v in filled.items()}
    valid = np.logical_and.reduce([np.isfinite(x).all(axis=1) for x in xs.values()])
    i = np.arange(n)
    train = valid & (i<int(.7*n))
    for v in filled.values():
        train &= v.notna().to_numpy()
    observed = valid & s.notna().to_numpy()
    val = observed & (i>=int(.7*n)) & (i<int(.85*n))
    test = observed & (i>=int(.85*n))
    if min(train.sum(),val.sum(),test.sum())<2:
        raise ValueError("Need at least two common complete rows in each split after lag and target exclusions.")
    return xs,train,val,test


def scores(y,p,split):
    e = y-p
    return {split+" MAE":np.abs(e).mean(),split+" RMSE":np.sqrt((e**2).mean()),
            split+" R²":r2_score(y,p) if np.ptp(y)>0 else np.nan}


def train_models(a,c,progress=None):
    start = perf_counter()
    if c["mode"] not in MODES or not 1<=c["cpu"]<=4 or c["svr_rows"]<1:
        raise ValueError("Invalid mode, CPU budget or SVR window.")
    filled = a["recovery"]["filled"]
    manual = c["mode"]==MODES[1]
    if manual:
        pairs = [(c["method"],c["model"])]
        if c["method"] not in filled or c["model"] not in MODELS:
            raise ValueError("Select an available technique and model.")
    else:
        if set(filled)!=set(METHODS):
            raise ValueError("Compute all five imputation techniques first.")
        pairs = [(m,f) for m in METHODS for f in MODELS]
    xs,tr,va,te = prepare(a)
    s = a["original"]
    # Keep manual overrides separate even if the chosen pair is a fixed reference.
    reference_config = config(cpu=c["cpu"]) if manual else c
    references = {}
    work = list(pairs)
    for pair in FIXED:
        if pair[0] not in filled:
            continue
        key = pair
        if manual and pair in pairs and pair[1]=="Random Forest" and any(
                c[k]!=reference_config[k] for k in ("trees","depth","leaf")):
            key = (*pair,"fixed")
        references[pair] = key
        if key not in work:
            work.append(key)
    models,rows,failures = {},{},[]
    def report(i,p,phase):
        if progress:
            progress(i,len(work),p,phase,perf_counter()-start)
    for i,p in enumerate(work):
        m,f = p[:2]
        report(i,p,"Training")
        try:
            x = xs[m]
            model = estimator(f,c if p in pairs else reference_config)
            window = slice(-c["svr_rows"],None) if f=="SVR" else slice(None)
            xt,yt = x[tr][window],filled[m].to_numpy()[tr][window]
            t = perf_counter()
            model.fit(xt,yt)
            fit = perf_counter()-t
            t = perf_counter()
            pred = model.predict(x[va])
            duration = perf_counter()-t
            if not np.isfinite(pred).all():
                raise ValueError("Non-finite predictions")
            rows[p] = dict(Imputation=m,Model=f,**scores(s.to_numpy()[va],pred,"Validation"),
                           **{"Training (s)":fit,"Validation prediction (s)":duration,"Fit rows":len(yt)})
            models[p] = model
        except Exception as exc:
            failures.append(f"{m} + {f}: {exc}")
    # Freeze ranking before using held-out target values.
    ranked = sorted((p for p in pairs if p in rows),key=lambda p:rows[p]["Validation MAE"])
    if not ranked:
        raise ValueError("No candidate succeeded. "+" | ".join(failures))
    winner = ranked[0]
    report(len(work),winner,"Evaluating held-out data")
    actual = s[te]
    predictions = {}
    for p,model in models.items():
        try:
            t = perf_counter()
            pred = model.predict(xs[p[0]][te])
            elapsed = perf_counter()-t
            if not np.isfinite(pred).all():
                raise ValueError("Non-finite test predictions")
            rows[p].update(scores(actual.to_numpy(),pred,"Test"))
            rows[p]["Test prediction (s)"] = elapsed
            predictions[p] = pred
        except Exception as exc:
            failures.append(f"{p} test: {exc}")
    if winner not in predictions:
        raise ValueError("Selected model failed held-out evaluation. "+" | ".join(failures))
    table = pd.DataFrame([rows[p] for p in ranked])
    table.insert(0,"Rank",np.arange(1,len(table)+1))
    table["Status"] = ["Manual" if manual else "Selected"]+["Compared"]*(len(table)-1)
    naive = np.mean([np.abs(x[te,0]-actual.to_numpy()).mean() for x in xs.values()])
    baselines = {"Naive":naive}
    for pair,key in references.items():
        if key in predictions:
            baselines[" + ".join(pair)] = rows[key]["Test MAE"]
    base = pd.DataFrame({"Baseline":list(baselines),"Test MAE":list(baselines.values())})
    base["Reduction (%)"] = 100*(base["Test MAE"]-rows[winner]["Test MAE"])/base["Test MAE"].replace(0,np.nan)
    history = pd.DataFrame({"Actual":actual,"Predicted":predictions[winner],
                            "Naive":xs[winner[0]][te,0]}).rename_axis("Timestamp")
    settings = dict(c,simulation=a.get("settings"),imputation=a.get("recovery_config"),
                    unit=a.get("unit",""),target=a.get("target",""),interval=str(frequency(a)),
                    lags=lags_for(frequency(a)),winner=winner,rows=len(s),
                    eligible=[int(mask.sum()) for mask in (tr,va,te)],failures=failures)
    settings["reference_mode"] = reference_config["mode"]
    return dict(table=table,base=base,history=history,model=models[winner],winner=winner,
                failures=failures,elapsed=perf_counter()-start,config=settings)


def future(a,result,horizon):
    step = frequency(a)
    lags = result["config"]["lags"]
    s = a["recovery"]["filled"][result["winner"][0]]
    dates = pd.date_range(s.index[-1]+step,periods=horizon,freq=step)
    values = list(s.iloc[-max(lags):])
    for cal in calendar(dates):
        x = np.r_[[values[-i] for i in lags],cal]
        if not np.isfinite(x).all():
            raise ValueError("Unresolved lag at the forecast boundary. Choose another imputer.")
        values.append(float(result["model"].predict(x[None,:])[0]))
    return pd.DataFrame({"Timestamp":dates,"Predicted value":values[-horizon:],
                         "Forecast horizon (steps)":np.arange(1,horizon+1)})


def csv_report(result,frame):
    data = frame.copy()
    data["Mode"] = result["config"]["mode"]
    data["Configuration"] = ""
    data.iloc[0,-1] = json.dumps(result["config"],ensure_ascii=False)
    return data.to_csv(index=False)
