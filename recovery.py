"""Streamlit controls for the active session's recovery experiment."""
import numpy as np
import pandas as pd
import streamlit as st
from imputation import METHODS, KNN_LIMIT, period_for, run, records, export
from recovery_charts import comparisons, timelines
from series_data import runs


@st.fragment
def inspect_rows(a,r,name):
    st.subheader("Inspect observations")
    st.caption("Green cells are estimates. Observed rows retain their original values. Recovery filters use the selected technique.")
    options = ["All observations","Naturally missing","Artificially missing","Successfully recovered","Unresolved"]
    choice = st.selectbox("Observation filter",options)
    missing = r["damaged"].isna()
    filled = r["filled"][name]
    masks = [None,a["natural"],missing & ~a["natural"],missing & filled.notna(),filled.isna()]
    mask = masks[options.index(choice)]
    rows = np.flatnonzero(mask) if mask is not None else None
    count = len(missing) if rows is None else len(rows)
    if not count:
        st.info("No matching observations.")
        return
    page = st.number_input("Inspection page",1,(count+99)//100,1,key=f"inspect_{choice}_{count}")
    start = (page-1)*100
    idx = slice(start,start+100)
    data = records(a,r,idx if rows is None else rows[idx],r["filled"])
    st.caption(f"{start+1:,}–{start+len(data):,} of {count:,} matching observations")
    styled = data.style.map(lambda x:"background-color:#ccfbf1" if pd.notna(x) else "",
                            subset=[c for c in data if c.endswith(" estimate")])
    st.dataframe(styled,hide_index=True,width="stretch")


def show(a,r):
    table, errors = r["table"],r["errors"]
    unit = a["unit"]
    st.subheader("Imputation results")
    st.caption("Coverage measures how many gaps were filled. It does not measure accuracy. Times are wall-clock seconds for this run.")
    if len(errors):
        st.text(f"Shared validation observations: {len(errors):,}   ·   Error unit: {unit or 'target units'}")
        if len(table)>1:
            winners = table.loc[table.Rank==1,"Technique"]
            with st.container(border=True,key="panel_recommendation"):
                st.subheader("Best Imputation Technique")
                st.write(f"**{' and '.join(winners)}** · Lowest shared validation MAE of **{table['Validation MAE'].min():.6f}**.")
                st.caption("Reconstruction quality does not determine forecasting performance. All compared series remain available.")
    elif not r["damaged"].isna().any():
        st.info("No missing readings. Coverage and validation errors are undefined.")
    elif "artificial" not in a or not a["artificial"].any():
        st.info("Natural gaps have no known truth. Simulate missing data in Data Exploration to measure recovery error.")
    else:
        st.info("No artificial validation timestamps with estimates from every selected technique. Ranking is unavailable.")
    style = table.style.format({"Validation MAE":"{:.6f}","Validation RMSE":"{:.6f}",
                                "Coverage (%)":"{:.2f}","Time (s)":"{:.6f}"},na_rep="—")
    if len(errors) and len(table)>1:
        style = style.highlight_min(subset=["Validation MAE"],color="#ccfbf1")
    st.dataframe(style,hide_index=True,width="stretch")
    name = st.selectbox("Technique for inspection and recovered CSV",list(r["filled"]))
    row = table.loc[table.Technique==name].iloc[0]
    st.write(f"**{name}** · {row['Missing before']:,} missing before · {row.Recovered:,} recovered · {row.Remaining:,} unresolved")
    with st.container(horizontal=True):
        st.download_button("Download recovered dataset CSV",lambda:export(a,r,name),
                           "recovered.csv","text/csv",on_click="ignore")
        st.download_button("Download all technique estimates CSV",lambda:export(a,r),
                           "estimates.csv","text/csv",on_click="ignore")
        st.download_button("Download imputation comparison CSV",table.to_csv(index=False),
                           "comparison.csv","text/csv",on_click="ignore")
    st.caption("Exports include the executed techniques. Estimate columns are blank for observed rows.")
    timelines(a,r,name)
    comparisons(r,unit)
    inspect_rows(a,r,name)


def page(navigate,metrics):
    st.caption("Recover missing observations and compare imputation techniques.")
    a = st.session_state.get("workspace",{}).get("analysis")
    if not a:
        st.info("Upload or choose a sample dataset and analyze it before running imputation.")
        st.button("Go to Upload Dataset",on_click=navigate,args=("Upload Dataset",))
        return
    st.button("Back to Data Exploration",on_click=navigate,args=("Data Exploration",))
    damaged = a.get("simulated",a["original"])
    n = len(damaged)
    natural = int(a["natural"].sum())
    missing = int(damaged.isna().sum())
    st.text(f"{a['target']}   ·   {a['aggregation']} frequency   ·   {a['unit'] or 'target units'}")
    metrics([("Total observations",f"{n:,}"),("Naturally missing",f"{natural:,}"),
             ("Artificially missing",f"{missing-natural:,}")])
    metrics([("Total missing",f"{missing/n:.2%}"),("Longest gap in steps",f"{runs(damaged.isna())[1].max(initial=0):,}"),
             ("Available techniques",len(METHODS))])
    modes = ["Compare All Techniques","Individual Technique"]
    old = a.get("recovery_config",(modes[0],"Forward Fill",5,period_for(a)))
    key = str(st.session_state.run_id)
    with st.container(border=True,key="panel_recovery"):
        st.subheader("Configure imputation")
        mode = st.radio("Execution mode",modes,index=modes.index(old[0]),horizontal=True,key="mode"+key)
        technique = st.selectbox("Imputation technique",list(METHODS),index=list(METHODS).index(old[1]),
                                 disabled=mode==modes[0],key="method"+key)
        methods = list(METHODS) if mode==modes[0] else [technique]
        left,right = st.columns(2)
        k = left.number_input("KNN neighbors",1,1000,old[2],disabled="KNN" not in methods,key="k"+key)
        period = right.number_input("Seasonal period in steps",1,max(n,old[3],1440),old[3],
                                    disabled="Seasonal Fill" not in methods,key="period"+key)
        for method in methods:
            st.markdown(f"**{method}** · {METHODS[method]}")
        config = (mode,technique,k,period)
        if config != old:
            a.pop("recovery",None)
        a["recovery_config"] = config
        train,val = int(.7*n),int(.85*n)
        st.caption(f"Chronological split · Training 70% ({train:,}) · Validation 15% ({val-train:,}) · Test 15% ({n-val:,}). Leading gaps stay unresolved. Only artificial validation gaps count toward error.")
        if not damaged.iloc[:train].count():
            st.warning("No observed training values. Mean, median and KNN cannot fill gaps.")
        limited = n>KNN_LIMIT and "KNN" in methods and missing>0
        if limited:
            st.warning(f"KNN is limited to {KNN_LIMIT:,} time steps. Select hourly or daily output on Upload Dataset and analyze again, or choose another individual method.")
            st.button("Change aggregation",on_click=navigate,args=("Upload Dataset",))
        left,right = st.columns(2)
        if right.button("Reset Imputation"):
            a.pop("recovery",None)
        if left.button("Run Imputation",type="primary",disabled=limited):
            with st.status("Computing estimates…",expanded=True) as status:
                a["recovery"] = run(a,methods,k,period,lambda m:status.write(f"Running {m}"))
                status.update(label="Imputation complete",state="complete",expanded=False)
    if "recovery" in a:
        show(a,a["recovery"])
        st.button("Continue to AI Forecasting",type="primary",on_click=navigate,args=("AI Forecasting",))
