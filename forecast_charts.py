"""Interactive historical, recursive and retrospective forecast displays."""
import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st
from forecasting import csv_report,frequency,future,MODES
from visuals import BLUE,TEAL,AMBER,draw


def download(r,frame,title,file):
    st.download_button(title,csv_report(r,frame),file+".csv","text/csv",on_click="ignore")


def plot_series(fig,s,name,color,dash="solid"):
    step=max(1,int(np.ceil(len(s)/6000)))
    sample=s.iloc[::step]
    fig.add_scatter(x=sample.index,y=sample,name=name,line=dict(color=color,dash=dash,width=2),
                    mode="lines+markers" if len(sample)<100 else "lines",
                    hovertemplate="%{x}<br>%{y:.6g}")


@st.fragment
def historical(r):
    history=r["history"]
    windows={"Last 24 hours":1,"Last 7 days":7,"Last 30 days":30,"Entire testing period":None,"Custom date range":None}
    choice=st.selectbox("Historical test window",list(windows),index=1)
    start,end=history.index[[0,-1]]
    if choice=="Custom date range":
        dates=st.date_input("Test dates",(start.date(),end.date()),min_value=start.date(),max_value=end.date())
        if len(dates)!=2:
            return
        history=history.loc[str(dates[0]):str(dates[1])]
    elif windows[choice]:
        history=history[history.index>end-pd.Timedelta(days=windows[choice])]
    if history.empty:
        st.info("No eligible timestamps in this range.")
        return
    st.caption("Historical one-step-ahead test predictions at eligible observed targets. The dashed line uses the selected imputer’s previous reading. Plots above 6,000 points are sampled.")
    fig=go.Figure()
    for key,color,dash in [("Actual",BLUE,"solid"),("Predicted",TEAL,"solid"),("Naive","#64748b","dash")]:
        plot_series(fig,history[key],key,color,dash)
    draw(fig,"Actual vs Predicted · "+r["config"]["target"],r["config"]["unit"],495)


@st.fragment
def outlook(a,r):
    st.subheader("Forecast Future · "+a["target"])
    step=frequency(a)
    options={1:"Next 1 hour",6:"Next 6 hours",12:"Next 12 hours",24:"Next 24 hours",
             48:"Next 48 hours",168:"Next 7 days"} if step==pd.Timedelta(hours=1) else {
             n:f"Next {n} steps · {step*n}" for n in [1,3,6,12,24,48]}
    default = len(r["future"]) if "future" in r else list(options)[3]
    horizon=st.selectbox("Forecast horizon",list(options),format_func=options.get,index=list(options).index(default))
    st.caption("The selected training model starts after the final historical timestamp. Each prediction becomes available as a lag for later steps. Uncertainty generally increases with the horizon. No future observations or scores are assumed.")
    if st.button("Generate future forecast",type="primary"):
        try:
            r["future"]=future(a,r,horizon)
        except ValueError as exc:
            st.warning(str(exc))
    if "future" not in r or len(r["future"])!=horizon:
        return
    values=r["future"]
    observed=a["original"].tail(max(48,2*horizon))
    fig=go.Figure()
    plot_series(fig,observed,"Observed",BLUE)
    plot_series(fig,values.set_index("Timestamp")["Predicted value"],"Forecast",TEAL)
    fig.add_vline(x=observed.index[-1],line_dash="dot",line_color=AMBER)
    st.caption("The amber vertical line marks the end of recorded history.")
    draw(fig,"Recursive forecast",a["unit"],440)
    st.dataframe(values,hide_index=True,width="stretch")
    download(r,values,"Download future forecast CSV","future")


def bars(frame,x,y,title,unit):
    fig=go.Figure(go.Bar(x=frame[x],y=frame[y],marker_color=BLUE,name=y,
                         hovertemplate="%{x}<br>%{y:.6g}<extra></extra>"))
    fig.update_xaxes(nticks=0,tickangle=-32)
    draw(fig,title,unit,425)


def compare_plots(t,metric,r):
    unit=r["config"]["unit"]
    label="" if "R²" in metric else unit
    short={"Linear Regression":"LR","Random Forest":"RF","XGBoost":"XGB","Forward Fill":"FF","Seasonal Fill":"Seasonal"}
    pair=[f"{short.get(m,m)} + {short.get(f,f)}" for m,f in zip(t.Imputation,t.Model)]
    st.caption("FF = Forward Fill · Seasonal = Seasonal Fill · LR = Linear Regression · RF = Random Forest · XGB = XGBoost")
    for field,title in [("Validation MAE","Validation MAE ranking"),("Training (s)","Training time comparison")]:
        fig=go.Figure(go.Bar(x=t[field],y=pair,orientation="h",marker_color=[
            TEAL if i==1 else BLUE for i in t.Rank],hovertemplate="%{y}<br>%{x:.6g}<extra></extra>"))
        fig.update_yaxes(autorange="reversed",dtick=1)
        fig.update_xaxes(title=unit if field=="Validation MAE" else "Seconds")
        draw(fig,title,height=max(330,32*len(t)+100))
    matrix=t.pivot(index="Imputation",columns="Model",values=metric)
    heat=go.Figure(go.Heatmap(x=[short.get(v,v) for v in matrix.columns],
        y=[short.get(v,v) for v in matrix.index],z=matrix.to_numpy(),colorscale="Blues",
        showscale=False,hovertemplate="%{y} + %{x}<br>%{z:.6f}<extra></extra>"))
    draw(heat,"Combination heatmap")
    for group in ("Model","Imputation"):
        averages=t.groupby(group)[metric].mean().reset_index()
        bars(averages,group,metric,group+" averages",label)
    st.caption("The following held-out diagnostics always use the original selection, independent of the ranking filters.")
    historical(r)
    h=r["history"]
    fig=go.Figure(go.Histogram(x=h.Actual-h.Predicted,marker_color=TEAL,nbinsx=50))
    fig.update_xaxes(title=f"Actual minus predicted ({unit})")
    draw(fig,"Residual distribution","Count")
    points=h.iloc[::max(1,int(np.ceil(len(h)/5000)))]
    fig=go.Figure(go.Scattergl(x=points.Actual,y=points.Predicted,mode="markers",
        marker=dict(color=BLUE,opacity=.45,size=5),name="Test"))
    bounds=[min(h.Actual.min(),h.Predicted.min()),max(h.Actual.max(),h.Predicted.max())]
    fig.add_scatter(x=bounds,y=bounds,name="Perfect",line=dict(color=AMBER,dash="dash"))
    fig.update_xaxes(title=f"Actual ({unit})")
    draw(fig,"Predicted versus actual",f"Predicted ({unit})",465)
    base=r["base"]
    active="Manual" if r["config"]["mode"]==MODES[1] else "Adaptive"
    frame=pd.DataFrame({"Strategy":[active]+[v.replace(" + "," +<br>") for v in base.Baseline],
                        "MAE":[r["table"].iloc[0]["Test MAE"],*base["Test MAE"]]})
    bars(frame,"Strategy","MAE",active+" versus baselines",unit)
