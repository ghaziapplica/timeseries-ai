import csv
from io import BytesIO
from pathlib import Path
import pandas as pd
import numpy as np
from series_data import analyze,read_table,defaults,simulate,runs
from streamlit.testing.v1 import AppTest

def parse(stream,agg="Original"):
    df=read_table(stream)
    return analyze(df,*defaults(df),True,agg,"Auto")

def small(text):
    return parse(BytesIO(text.encode()))

for bad in ["", "hello", "date,value\nno,1", "date,value\n2020-01-01,oops", "a,b\n1,2,3"]:
    try:
        small(bad)
    except (ValueError,csv.Error):
        continue
    raise AssertionError(bad)
a=small("Date;Time;Global_active_power\n31/01/2022;00:00;2\n31/01/2022;00:01;4")
assert a["raw"].mean()==3 and not a["natural"].any()
a=small("timestamp\tv\n2023-01-02 00:00\t1\n2023-01-02 01:00\t?\n2023-01-02 02:00\tNA\n2023-01-02 04:00\t4")
assert a["absent"]==1 and runs(a["natural"])[1].tolist()==[3]
a=small("date,value\n2022-01-01,2\n2022-01-01,4\n2022-01-02,NULL\n2022-01-03,\n2022-01-04,NaN\n2022-01-05,bad")
assert a["duplicates"]==1 and a["original"].iloc[0]==3 and a["invalid"]==1
with open("data/hourly.csv","rb") as f:
    sample=parse(f)
assert sample["natural"].sum()==421
raw=Path("../household_power_consumption.txt")
if raw.exists():
    with raw.open("rb") as f:
        full=parse(f,"Hourly")
    assert len(full["raw"])==2075259 and full["raw"].isna().sum()==25979
    np.testing.assert_allclose(sample["original"],full["original"],atol=0.000001)
    print("UCI OK")
s=sample["original"]
saved=s.copy()
for length in (1,6):
    mask,damaged=simulate(s,10,length,42)
    assert mask.equals(simulate(s,10,length,42)[0])
    assert mask.sum()>0 and not (mask & s.isna()).any()
    assert damaged.isna().sum()==421+mask.sum()
    assert (runs(mask)[1]%length==0).all() and saved.equals(s)

app=AppTest.from_file("app.py",default_timeout=45).run()
def click(label):
    next(b for b in app.button if b.label==label).click().run()
    assert not app.exception,app.exception
for label in ["Upload Dataset","Use Sample Research Dataset","Analyze Dataset","Continue to Data Exploration","Generate Missing Data"]:
    click(label)
assert len(app.get("plotly_chart"))==9
def state():
    return app.session_state["workspace"]["analysis"]
mask=state()["artificial"]
for label in ["Dashboard","Upload Dataset","Data Exploration"]:
    click(label)
assert state()["artificial"].equals(mask)
click("Restore Original Data")
assert "simulated" not in state() and state()["original"].equals(saved)
for view in ["Hourly","Daily","Weekly"]:
    next(x for x in app.selectbox if x.label=="Chart view").select(view).run()
    assert not app.exception and len(app.get("plotly_chart"))==8
next(x for x in app.selectbox if x.label=="Missing pattern").select("Continuous block missing").run()
click("Generate Missing Data")
assert (runs(state()["artificial"])[1]%6==0).all()
click("Continue to Imputation")
click("Upload Dataset")
click("Reset Dataset")
assert "workspace" not in app.session_state
print("Live tests passed")
