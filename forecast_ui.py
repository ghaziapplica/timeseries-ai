"""Live workflow. Results belong to the active Phase 2B recovery only."""
from threading import Lock
import streamlit as st
from forecasting import MODES,MODELS,LIMIT,config,frequency,lags_for,train_models,prepare
from forecast_charts import historical,outlook,compare_plots,download
from imputation import METHODS,run,period_for


def action(navigate,target,title):
    st.button(title,on_click=navigate,args=(target,))


def controls(recovery):
    previous=recovery.get("training_config",config())
    modes=list(MODES)
    mode=st.radio("Analysis mode",modes,index=modes.index(previous["mode"]),horizontal=True)
    cpu=st.number_input("CPU workers for parallel estimators",1,4,previous["cpu"])
    c=config(mode,cpu)
    if mode==MODES[1]:
        if previous["mode"]==mode:
            c.update(previous,cpu=cpu)
        imps=list(recovery["filled"])
        left,right=st.columns(2)
        c["method"]=left.selectbox("Imputation technique",imps,index=imps.index(c.get("method",imps[0])))
        c["model"]=right.selectbox("Forecasting model",MODELS,index=MODELS.index(c.get("model",MODELS[0])))
        fields={
            MODELS[0]:[],
            MODELS[1]:[("trees","Trees",1,200),("depth","Tree depth",1,16),("leaf","Minimum leaf size",1,100)],
            MODELS[2]:[("rounds","Boosting rounds",1,500),("rate","Learning rate",.001,1.),
                       ("xdepth","Boosting depth",1,10),("subsample","Row fraction",.1,1.)],
            MODELS[3]:[("c","SVR C",.01,100.),("epsilon","Epsilon",0.,5.)]}
        for key,title,lo,hi in fields[c["model"]]:
            c[key]=st.number_input(title,lo,hi,c[key])
        st.caption("One manual candidate. Linear regression uses ordinary least squares. Fixed reference models are scored separately.")
    elif mode==MODES[2]:
        st.info("Quick Demonstration · Same eligible dates and 20 candidates. Random Forest uses 12 trees at depth 8, XGBoost uses 40 rounds and SVR uses the latest 1,200 eligible training rows.")
    else:
        st.info("Full Research Analysis · All 20 candidates. This live simulation can have different gaps and evaluation dates from the offline experiment.")
    with st.expander("Execution settings"):
        st.caption("trees, depth and leaf configure Random Forest. rounds, rate, xdepth and subsample configure XGBoost. c, epsilon and svr_rows configure scaled SVR.")
        st.json(c)
    if previous!=c:
        recovery.pop("forecast",None)
    recovery["training_config"]=c
    return c


def progress_widget():
    bar=st.progress(0)
    message=st.empty()
    def update(done,total,pair,phase,elapsed):
        pct=done/total
        eta=f" · Estimated {elapsed*(total-done)/done:.1f}s remaining for fits" if 0<done<total else ""
        bar.progress(pct,text=f"{done} of {total} fits completed · {pct:.0%}")
        message.text(f"{phase} · {' + '.join(pair)} · {elapsed:.1f}s elapsed{eta}")
    return update


def summary(r):
    row=r["table"].iloc[0]
    c=r["config"]
    if r["failures"]:
        st.warning("Incomplete comparison. "+" | ".join(r["failures"]))
    manual=c["mode"]==MODES[1]
    with st.container(border=True,key="panel_winner"):
        st.subheader("Manual AI Combination" if manual else "Recommended AI Combination")
        st.markdown("### "+" + ".join(r["winner"]))
        st.caption(c["mode"]+" · "+("Chosen manually." if manual else
            "Lowest unrounded validation MAE among successful candidates. Exact ties follow the displayed imputation order, then model order. Test scores are retrospective."))
        st.write(f"Validation MAE **{row['Validation MAE']:.6f}** · Test MAE **{row['Test MAE']:.6f}** · Test RMSE **{row['Test RMSE']:.6f}**")
        st.text(f"Error units: {c['unit'] or 'target units'}   ·   Test R²: {row['Test R²']:.5f}   ·   Fit: {row['Training (s)']:.4f}s   ·   Run: {r['elapsed']:.2f}s")
        st.caption("R² compares squared errors with a constant mean prediction. It can be negative and is undefined for constant targets.")
    st.caption("Reference models use the quick settings in Quick Demonstration and the full defaults otherwise. Naive MAE averages previous-step errors across available imputers. Fixed pairs use the same eligible dates. Positive reduction means lower error than the baseline. A zero baseline has no defined relative reduction.")
    st.dataframe(r["base"].style.format(precision=6,na_rep="—"),hide_index=True,width="stretch")
    with st.container(horizontal=True):
        download(r,r["table"],"All model comparison results CSV","models")
        download(r,r["table"].head(1),"Selected model performance CSV","selected")
        download(r,r["history"].reset_index(),"Actual versus predicted CSV","predictions")
        download(r,r["base"],"Baseline comparison CSV","baselines")
        if "future" in r and st.session_state.page in ("Model Comparison","Research Results"):
            download(r,r["future"],"Future forecast CSV","future_results")


def training(a,navigate,metrics):
    st.caption("Train, evaluate and automatically select the most suitable forecasting model.")
    if not a:
        st.info("Analyze a dataset to begin.")
        action(navigate,"Upload Dataset","Go to Upload Dataset")
        return
    n=len(a["original"])
    end,val=int(n*.70),int(n*.85)
    step=frequency(a)
    recovery=a.get("recovery",{})
    count=len(recovery.get("filled",{}))
    metrics([("Observations",f"{n:,}"),("Training",f"{end:,}"),("Validation",f"{val-end:,}"),("Testing",f"{n-val:,}")])
    metrics([("Imputation techniques",count),("Forecasting models",len(MODELS)),
             ("Available combinations",count*len(MODELS)),("Forecasting frequency",str(step) if step else "Unknown")])
    st.text(f"{a['target']} · {a['unit'] or 'target units'} · Simulation: {a.get('settings','None')}")
    if n>LIMIT or not step:
        st.warning(f"Live training needs a known interval and at most {LIMIT:,} steps. Choose hourly or daily aggregation or a shorter file. Quick mode reduces model complexity only.")
        action(navigate,"Upload Dataset","Change aggregation")
        return
    with st.expander("Features, targets and selection rules"):
        st.write(f"Lags {lags_for(step)} look back by that many time steps. Subdaily lags include the nearest day, two days and week. Daily and coarser series use 1, 2, 3, 7, 14 and 28 steps.")
        st.write("Hour sine and cosine place the hour on a clock. Weekday captures weekly routines and month captures seasonal changes.")
        st.write("Training uses the recovered target and earlier recovered readings. Validation and testing use the untouched observed targets, including artificially hidden values. Natural gaps and incomplete lag rows are excluded. All candidates share the same eligible dates. SVR scales its own training window only.")
        st.write("Tie order: "+", ".join(METHODS)+" then "+", ".join(MODELS)+".")
    if count<len(METHODS):
        st.info("Compute all five techniques to enable automatic selection, quick mode and the complete baseline comparison.")
        if st.button("Compute all imputation techniques"):
            _,_,k,period=a.get("recovery_config",("","",5,period_for(a)))
            with st.spinner("Computing the five Phase 2B series…"):
                a["recovery"]=run(a,METHODS,k,period)
                a["recovery_config"]=("Compare All Techniques","Forward Fill",k,period)
            st.rerun()
        action(navigate,"Missing Value Imputation","Configure imputation")
        if not count:
            return
    with st.container(border=True,key="panel_training"):
        c=controls(recovery)
        if count<5 and c["mode"]!=MODES[1]:
            return
        if count<5:
            st.warning("Partial imputation set. Only available baselines can be shown. Compute all techniques for complete references.")
        if "eligible_counts" not in recovery:
            try:
                recovery["eligible_counts"] = tuple(int(m.sum()) for m in prepare(a)[1:])
            except ValueError as exc:
                st.warning(str(exc))
                return
        tr,va,te=recovery["eligible_counts"]
        st.caption(f"Common eligible rows · Training {tr:,} · Validation {va:,} · Test {te:,} · SVR uses at most {c['svr_rows']:,} recent training rows.")
        lock=recovery.setdefault("fit_lock",Lock())
        if st.button("Run AI Forecasting",type="primary",disabled="forecast" in recovery or lock.locked()):
            if lock.acquire(False):
                try:
                    recovery["forecast"]=train_models(a,c,progress_widget())
                except ValueError as exc:
                    st.error(str(exc))
                finally:
                    lock.release()
        if "forecast" in recovery and st.button("Clear training results"):
            recovery.pop("forecast")
            st.rerun()
    if "forecast" in recovery:
        r=recovery["forecast"]
        summary(r)
        action(navigate,"Model Comparison","Continue to Model Comparison")
        historical(r)
        outlook(a,r)


def comparison(a,navigate):
    r=(a or {}).get("recovery",{}).get("forecast")
    if not r:
        st.info("Run AI Forecasting first to compare live results.")
        action(navigate,"AI Forecasting","Go to AI Forecasting")
        return
    summary(r)
    action(navigate,"AI Forecasting","Back to AI Forecasting")
    st.subheader("Validation ranking")
    t=r["table"]
    left,right=st.columns(2)
    imp=left.multiselect("Imputation",t.Imputation.unique())
    model=right.multiselect("Model",t.Model.unique())
    field=left.selectbox("Heatmap and average metric",[x for x in t if x.endswith((" MAE"," RMSE"," R²"))])
    limit=right.number_input("Highest rank number shown",1,len(t),len(t))
    data=t[t.Rank<=limit]
    if imp:
        data=data[data.Imputation.isin(imp)]
    if model:
        data=data[data.Model.isin(model)]
    if data.empty:
        st.info("No matching combinations. Broaden your filters.")
        return
    st.caption("Ranks stay fixed by validation MAE. Test columns are retrospective. Lower errors and higher R² are better.")
    style=data.style.format(precision=6,na_rep="—").apply(
        lambda row:["background-color:#ccfbf1" if row.Rank==1 else ""]*len(row),axis=1)
    st.dataframe(style,hide_index=True,width="stretch")
    st.text(f"Heatmap and averages · {field}")
    compare_plots(data,field,r)
