from pathlib import Path
import pandas as pd
import streamlit as st

DATA = Path(__file__).resolve().parent / "data"
KEY = ["Scenario", "Imputation", "Model"]


@st.cache_data
def load():
    hourly = pd.read_csv(DATA / "hourly.csv", index_col="Time", parse_dates=True)
    frames = {p.stem: pd.read_csv(p, float_precision="round_trip")
              for p in DATA.glob("*.csv") if p.stem != "hourly"}
    return hourly, frames


def compare(files):
    selections = files["selected_combinations"][KEY]
    scores = files["validation_results"].merge(files["test_results"], on=KEY, validate="1:1")
    scores = scores[scores.Scenario.isin(selections.Scenario)]
    naive = scores[scores.Model == "Naive"].groupby("Scenario")["Test MAE"].mean()
    ml = scores[scores.Model != "Naive"].copy()
    ml["Pair"] = ml.Imputation + " + " + ml.Model
    selected = selections.merge(ml, on=KEY, validate="1:1").set_index("Scenario")
    test = ml.pivot(index="Scenario", columns="Pair", values="Test MAE")
    strongest = test.mean().idxmin()
    summary = selected[["Pair", "Val MAE", "Test MAE"]].rename(
        columns={"Pair": "Selected", "Test MAE": "Adaptive"})
    validation_best = ml.groupby("Pair")["Val MAE"].mean().idxmin()
    summary["Validation fixed"] = test[validation_best]
    summary["Fixed"] = test["Mean + Linear Regression"]
    summary["Strongest fixed"] = test[strongest]
    summary["Naive"] = naive
    summary["Oracle"] = test.min(axis=1)
    summary["Oracle pair"] = test.idxmin(axis=1)
    return ml, summary, strongest, validation_best
