"""Regression checks for live forecasting. No offline experiment is invoked."""
from copy import deepcopy
import numpy as np
import pandas as pd
from streamlit.testing.v1 import AppTest
from benchmark import sample
from forecasting import MODES,config,prepare,train_models,future,features,lags_for
from imputation import run,METHODS


def check():
    a=sample()
    xs,tr,va,te=prepare(a)
    s=a["original"]
    assert len(xs)==5 and not (s.isna() & (va|te)).any()
    for m,x in xs.items():
        assert np.isfinite(x[tr|va|te]).all()
        np.testing.assert_array_equal(x[1:,0],a["recovery"]["filled"][m].to_numpy()[:-1])
    c=config(MODES[2])
    r=train_models(a,c)
    assert len(r["table"])==20 and r["history"].index.equals(s[te].index)
    assert r["table"]["Validation MAE"].is_monotonic_increasing
    assert r["table"]["Fit rows"].min()==1200
    forecast=future(a,r,24)
    assert len(forecast)==24 and forecast.Timestamp.min()>s.index.max()
    changed=deepcopy(a)
    for name in ["original","simulated"]:
        changed[name].iloc[int(.85*len(s)):] += 10
    changed["recovery"]=run(changed,METHODS)
    alt=train_models(changed,c)
    assert alt["winner"]==r["winner"]
    np.testing.assert_allclose(alt["table"]["Validation MAE"],r["table"]["Validation MAE"])
    assert alt["history"].Predicted.iloc[0]==r["history"].Predicted.iloc[0]
    assert not alt["history"].Actual.equals(r["history"].Actual)
    for rate in (0,10):
        b=sample(rate,1)
        b["original"].iloc[:4]=np.nan
        if rate:
            b["simulated"].iloc[:4]=np.nan
        b["recovery"]=run(b,METHODS)
        manual=dict(config(MODES[1]),method="Mean",model="Linear Regression")
        result=train_models(b,manual)
        assert len(result["table"])==1 and len(result["base"])==3
        assert not prepare(b)[1][:172].any()
    for args in [({**a,"original":s.head(100)},c),(a,dict(c,cpu=0)),(a,dict(c,mode="invalid"))]:
        try:
            train_models(*args)
        except ValueError:
            continue
        raise AssertionError("Expected rejection")
    print("engine passed")


def ui():
    app=AppTest.from_file("app.py",default_timeout=90).run()
    def click(label):
        next(b for b in app.button if b.label==label).click().run()
        assert not app.exception,app.exception
    def state():
        return app.session_state["workspace"]["analysis"]["recovery"]
    for label in ["Upload Dataset","Use Sample Research Dataset","Analyze Dataset","AI Forecasting",
                  "Compute all imputation techniques"]:
        click(label)
    app.radio[0].set_value(MODES[2]).run()
    click("Run AI Forecasting")
    r=state()["forecast"]
    assert len(r["table"])==20
    click("Generate future forecast")
    assert len(r["future"])==24
    click("Continue to Model Comparison")
    assert len(app.get("plotly_chart"))==9
    app.multiselect[0].select("KNN").run()
    assert not app.exception and len(app.dataframe[-1].value)==4
    click("Dashboard")
    click("AI Forecasting")
    assert state()["forecast"] is r
    app.radio[0].set_value(MODES[1]).run()
    assert "forecast" not in state()
    click("Run AI Forecasting")
    assert len(state()["forecast"]["table"])==1
    click("Missing Value Imputation")
    click("Reset Imputation")
    assert "recovery" not in app.session_state["workspace"]["analysis"]
    print("UI passed")

if __name__=="__main__":
    check()
    ui()
