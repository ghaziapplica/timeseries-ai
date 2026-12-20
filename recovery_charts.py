"""Plotting uses bounded samples only. Scores and exports always use all rows."""
import numpy as np
import pandas as pd
import plotly.graph_objects as go
from plotly.subplots import make_subplots
import streamlit as st
from series_data import runs
from visuals import BLUE, RED, TEAL, AMBER, draw, line


def points(fig, s, mask, color, label, symbol):
    idx = np.flatnonzero(mask & s.notna())
    idx = idx[::max(1,int(np.ceil(len(idx)/3000)))]
    if len(idx):
        fig.add_scatter(x=s.index[idx],y=s.iloc[idx],mode="markers",name=label,
                        marker=dict(color=color,size=8,symbol=symbol),
                        hovertemplate="%{x}<br>%{y:.6g}")


def shade(fig, s):
    starts,lengths = runs(s.isna())
    # Bound the number of SVG rectangles on very fragmented datasets.
    chosen = np.argsort(-lengths)[:120]
    step = (s.index[-1]-s.index[0])/(len(s)-1) if len(s)>1 else pd.Timedelta(hours=1)
    shapes = []
    for j in chosen:
        first = starts[j]
        last = first+lengths[j]-1
        left = s.index[first]-((s.index[first]-s.index[first-1]) if first else step)/2
        right = s.index[last]+((s.index[last+1]-s.index[last]) if last+1<len(s) else step)/2
        shapes.append(dict(type="rect",xref="x",yref="paper",x0=left,x1=right,y0=0,y1=1,
                           fillcolor=AMBER,opacity=.17,line_width=0,layer="below"))
    fig.update_layout(shapes=shapes)


def focus(damaged,original):
    mask = damaged.isna()
    known = mask & original.notna()
    starts,sizes = runs(known if known.any() else mask)
    j = sizes.argmax()
    pad = min(48,max(6,int(sizes[j])))
    return slice(max(0,starts[j]-pad),starts[j]+sizes[j]+pad)


@st.fragment
def timelines(a,r,name):
    s = a["original"]
    left,right = st.columns([2,1])
    bounds = (s.index[0].date(),s.index[-1].date())
    dates = left.date_input("Timeline dates",bounds,min_value=bounds[0],max_value=bounds[1],
                            key=f"recovery_dates_{st.session_state.run_id}")
    zoom = right.toggle("Zoom to Missing Gap",disabled=not r["damaged"].isna().any())
    if len(dates)!=2:
        st.info("Select both dates.")
        return
    original = s.loc[str(dates[0]):str(dates[1])]
    if original.empty:
        st.info("No readings in this date range.")
        return
    damaged = r["damaged"].loc[original.index[0]:original.index[-1]]
    if zoom and damaged.isna().any():
        damaged = damaged.iloc[focus(damaged,original)]
        original = original.loc[damaged.index]
    elif zoom:
        st.info("No gaps in this date range.")
    recovered = r["filled"][name].loc[damaged.index]
    fig = go.Figure()
    line(fig,original,"Original",BLUE)
    points(fig,original,damaged.isna(),RED,"Masked truth","circle-open")
    points(fig,recovered,damaged.isna(),TEAL,"Estimate","diamond")
    shade(fig,original)
    st.caption("Amber bands mark natural gaps. Red rings mark known values withheld in simulation. Toggle traces in the legend. Dense views sample points and shade up to 120 longest gaps.")
    draw(fig,"Original vs missing vs recovered",a["unit"],470)
    pair = make_subplots(rows=2,cols=1,shared_xaxes=True,shared_yaxes="all",
                         subplot_titles=["Before · damaged",f"After · {name}"],vertical_spacing=.16)
    for row,values,color,label in [(1,damaged,BLUE,"Damaged"),(2,recovered,TEAL,name)]:
        trace = go.Figure()
        line(trace,values,label,color)
        pair.add_trace(trace.data[0],row=row,col=1)
    pair.update_layout(showlegend=False)
    draw(pair,"Before and after imputation",a["unit"],600)


def comparisons(r,unit):
    t = r["table"]
    names = t.Technique
    if len(r["errors"]):
        fig = go.Figure()
        for field,color in [("Validation MAE",BLUE),("Validation RMSE",TEAL)]:
            fig.add_bar(x=names,y=t[field],name=field,marker_color=color,hovertemplate="%{y:.6f}")
        fig.update_layout(barmode="group")
        draw(fig,"Validation error comparison",unit,440)
    for field,title,label,color in [("Recovered","Recovery coverage","Steps filled",TEAL),
                                    ("Time (s)","Execution time comparison","Seconds",BLUE)]:
        fig = go.Figure(go.Bar(x=names,y=t[field],marker_color=color,name=label,
                              hovertemplate="%{x}<br>%{y:.6g}<extra></extra>"))
        draw(fig,title,label)
    if len(r["errors"]):
        fig = go.Figure()
        for method,errors in r["errors"].items():
            fig.add_box(y=errors,name=method,boxmean=True)
        draw(fig,"Absolute validation error distribution",unit,440)
