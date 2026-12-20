"""Run with the project interpreter from web_app/."""
from io import BytesIO
import numpy as np
import pandas as pd
from streamlit.testing.v1 import AppTest
from series_data import analyze,defaults,read_table,simulate
from imputation import METHODS,run,export,period_for


def load(stream):
    df = read_table(stream)
    return analyze(df,*defaults(df),True,"Original","Auto")


def verify(a):
    original = a["original"].copy()
    s = a.get("simulated",original)
    n = len(s)
    missing = s.isna()
    result = run(a,METHODS)
    assert original.equals(a["original"])
    assert a["natural"].equals(original.isna())
    assert result["damaged"].equals(s)
    shared = missing & original.notna()
    shared.iloc[:int(.7*n)] = False
    shared.iloc[int(.85*n):] = False
    for values in result["filled"].values():
        assert values.index.equals(s.index) and values[~missing].equals(s[~missing])
        shared &= values.notna()
    assert result["errors"].index.equals(original.index[shared])
    for name,values in result["filled"].items():
        if shared.any():
            e = (values[shared]-original[shared]).to_numpy()
            row = result["table"].set_index("Technique").loc[name]
            np.testing.assert_allclose([row["Validation MAE"],row["Validation RMSE"]],
                                       [np.mean(abs(e)),np.sqrt(np.mean(e**2))])
    return result


with open("data/hourly.csv","rb") as stream:
    a = load(stream)
assert period_for(a)==24
assert verify(a)["errors"].empty
for length in (1,6):
    for rate in (5,10,20):
        a["artificial"],a["simulated"] = simulate(a["original"],rate,length,42)
        out = verify(a)
        assert len(out["errors"])
        print(length,rate,len(out["errors"]))
        if length==6 and rate==10:
            print(out["table"].to_string())
            changed = a["simulated"].copy()
            changed.iloc[int(.85*len(changed)):] += 10000
            alt = run(dict(a,simulated=changed),METHODS)
            assert alt["errors"].equals(out["errors"])
            assert alt["table"].Technique.equals(out["table"].Technique)
            csv = pd.read_csv(BytesIO(export(a,out,"KNN")),float_precision="round_trip")
            np.testing.assert_array_equal(csv["Recovered series"],out["filled"]["KNN"])
            assert len(pd.read_csv(BytesIO(export(a,out))))==len(changed)

custom = load(BytesIO(b"Date,value\n"+b"".join(f"2020-01-{i:02},{i}\n".encode() for i in range(1,31))))
assert period_for(custom)==7
assert verify(custom)["table"].Recovered.sum()==0
s = custom["original"]
s.iloc[[0,1,6,7,22,26]]=np.nan
custom["natural"]=s.isna()
base = verify(custom)
for x in base["filled"].values():
    assert x.iloc[:2].isna().all()
for boundary in (23,27):
    modified = s.copy()
    modified.iloc[boundary:] += 100
    alt = run({"original":modified},METHODS)
    for name,x in base["filled"].items():
        assert x.iloc[:boundary].equals(alt["filled"][name].iloc[:boundary])
assert base["filled"]["Mean"].iloc[22]==s.iloc[:21].mean()
assert base["filled"]["Median"].iloc[22]==s.iloc[:21].median()
assert base["filled"]["Forward Fill"].iloc[7]==s.iloc[5]
assert base["filled"]["Seasonal Fill"].iloc[26]==s.iloc[2]

app = AppTest.from_file("app.py",default_timeout=60).run()
def click(label):
    next(b for b in app.button if b.label==label).click().run()
    assert not app.exception,app.exception
def state():
    return app.session_state["workspace"]["analysis"]
for label in ["Upload Dataset","Use Sample Research Dataset","Analyze Dataset",
              "Continue to Data Exploration","Generate Missing Data","Continue to Imputation","Run Imputation"]:
    click(label)
assert len(app.get("plotly_chart"))==6
saved = state()["recovery"]
click("Continue to AI Forecasting")
click("Missing Value Imputation")
assert state()["recovery"] is saved
click("Back to Data Exploration")
click("Restore Original Data")
assert "recovery" not in state()
click("Continue to Imputation")
click("Run Imputation")
assert len(app.get("plotly_chart"))==4
app.number_input[0].set_value(3).run()
assert "recovery" not in state()
app.radio[0].set_value("Individual Technique").run()
click("Run Imputation")
assert len(state()["recovery"]["filled"])==1
click("Reset Imputation")
assert "recovery" not in state()
print("Recovery tests passed")
