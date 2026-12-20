"""Bounded Plotly views of full-resolution series."""
import calendar
import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

BLUE, TEAL, RED, AMBER = "#2563eb","#0d9488","#dc4545","#d97706"


def draw(fig,title,ylabel="",height=395):
    with st.container(border=True,key="panel_"+title.replace(" ","_")):
        st.subheader(title)
        fig.update_layout(height=height,margin=dict(l=52,r=24,t=26,b=60),
                          plot_bgcolor="white",paper_bgcolor="white",
                          font=dict(size=14,color="#334155"),hovermode="closest",
                          legend=dict(orientation="h",y=1.02,yanchor="bottom"),
                          hoverlabel=dict(namelength=-1))
        fig.update_xaxes(automargin=True,nticks=6)
        fig.update_yaxes(automargin=True,title=ylabel,title_standoff=12,gridcolor="#e2e8f0")
        st.plotly_chart(fig,theme=None,key=title,config={"displaylogo":False,
                        "displayModeBar":True,"toImageButtonOptions":{"filename":title,"scale":2}})


def line(fig,series,name,color):
    # Disconnect sampled points if any skipped step was missing.
    stride = max(1,int(np.ceil(len(series)/5000)))
    indices = np.unique(np.r_[np.arange(0,len(series),stride),len(series)-1])
    values = series.to_numpy()[indices]
    missing = np.cumsum(series.isna().to_numpy())[indices]
    cuts = np.flatnonzero(np.diff(missing)>0)+1
    sampled = series.index.to_numpy()[indices]
    x = np.insert(sampled,cuts,sampled[cuts])
    fig.add_scatter(x=x,y=np.insert(values,cuts,np.nan),name=name,connectgaps=False,
                    mode="lines+markers",marker_size=5 if len(indices)<150 else 2,
                    line=dict(color=color,width=1.6),hovertemplate="%{x}<br>%{y:.6g}")


def comparison(a):
    fig = go.Figure()
    original = a["original"]
    idx = np.flatnonzero(a["artificial"])
    idx = idx[::max(1,int(np.ceil(len(idx)/2500)))]
    line(fig,original,"Original",BLUE)
    line(fig,a["simulated"],"After removal",TEAL)
    fig.add_scatter(x=original.index[idx],y=original.iloc[idx],mode="markers",
                    marker=dict(size=6,color=RED),name="Removed")
    draw(fig,"Before and after",a["unit"],450)
    st.caption("Red points show original values removed from the simulated series. Toggle traces in the legend. Large series and removal markers are sampled.")


@st.fragment
def explore_charts(a):
    s = a["original"]
    start,end = s.index[0].date(),s.index[-1].date()
    left,right = st.columns([2,1])
    dates = left.date_input("Chart date range",a.get("dates",(start,end)),min_value=start,max_value=end,
                            key=f"range{st.session_state.run_id}")
    views = {"Original":None,"Hourly":"h","Daily":"D","Weekly":"W"}
    view = right.selectbox("Chart view",list(views),index=list(views).index(a.get("view","Original")))
    if len(dates)!=2:
        st.info("Select the end date to refresh charts.")
        return
    a.update(dates=dates,view=view)
    s = s.loc[str(dates[0]):str(dates[1])]
    if s.empty:
        st.warning("No time steps in this date range.")
        return
    st.caption("Charts use the original processed series within the selected dates. Drag to zoom, use the toolbar to pan or download PNGs. Large plots are sampled. Calendar profiles use all observed values in range.")
    freq = views[view]
    missing = s.isna()
    if freq:
        if freq=="h" and (s.index[-1]-s.index[0]).days>100000:
            st.warning("Select a shorter range for hourly charts.")
            return
        groups = s.resample(freq)
        counts = groups.size()
        gaps = counts-groups.count()
        shown = groups.mean().where(gaps==0)
        st.caption("The line shows interval means only for complete intervals. Missing counts use actual processed steps. Empty display bins do not imply extra missing observations.")
    else:
        shown,gaps = s,missing.astype("int32")
    fig = go.Figure()
    line(fig,shown,"Observed",BLUE)
    marked = gaps[gaps>0]
    marked = marked.iloc[::max(1,int(np.ceil(len(marked)/2000)))]
    fig.add_scatter(x=marked.index,y=np.full(len(marked),0.03),yaxis="y2",mode="markers",
                    customdata=marked.values,marker=dict(color=RED,symbol="line-ns",size=10,line_width=2),
                    hovertemplate="%{x}<br>%{customdata} missing<extra></extra>",name="Missing")
    fig.update_layout(yaxis2=dict(overlaying="y",range=[0,1],visible=False))
    draw(fig,"Original time series",a["unit"],435)
    n = int(missing.sum())
    draw(go.Figure(go.Bar(x=["Observed","Missing"],y=[len(s)-n,n],marker_color=[TEAL,RED],
                          text=[len(s)-n,n],textposition="auto")),"Missing value distribution","Steps")
    chunk = max(1,int(np.ceil(len(gaps)/600)))
    summed = np.add.reduceat(gaps.to_numpy(),np.arange(0,len(gaps),chunk))
    draw(go.Figure(go.Bar(x=gaps.index[::chunk],y=summed,marker_color=AMBER)),
         "Missing observations over time","Steps")
    st.caption(f"Each bar sums missing steps across up to {chunk:,} {view.lower()} intervals, labeled by the first interval.")
    for title,group,labels in [("Daily pattern",s.index.hour,list(range(24))),
                               ("Weekly pattern",s.index.dayofweek,list(calendar.day_abbr)),
                               ("Monthly pattern",s.index.month-1,list(calendar.month_abbr)[1:])]:
        averages = s.groupby(group).mean().reindex(range(len(labels)))
        draw(go.Figure(go.Bar(x=labels,y=averages.values,marker_color=BLUE)),title,
             f"Mean {a['unit']}".strip())
    if s.notna().any():
        counts,edges = np.histogram(s.dropna(),bins=40)
        draw(go.Figure(go.Bar(x=(edges[:-1]+edges[1:])/2,y=counts,marker_color=TEAL)),
             "Target value distribution","Observations")
    else:
        st.info("No observed values for a histogram in this range.")
    width = min(100,len(s))
    rows = min(40,int(np.ceil(len(s)/width)))
    starts = np.arange(0,len(s),int(np.ceil(len(s)/(width*rows))))
    pct = np.add.reduceat(missing.to_numpy(int),starts)*100/np.diff(np.r_[starts,len(s)])
    pad = (-len(pct))%width
    z = np.pad(pct,(0,pad),constant_values=np.nan).reshape(-1,width)
    stamps = np.pad(s.index[starts].astype(str).to_numpy(),(0,pad),constant_values="").reshape(z.shape)
    heat = go.Figure(go.Heatmap(z=z,customdata=stamps,zmin=0,zmax=100,showscale=False,
                     colorscale=[[0,"#ccfbf1"],[.001,"#fbbf24"],[1,RED]],
                     hovertemplate="From %{customdata}<br>%{z:.2f}% missing<extra></extra>"))
    heat.update_yaxes(autorange="reversed",visible=False)
    heat.update_xaxes(visible=False)
    draw(heat,"Missing data timeline",height=300)
    st.caption("Read left to right, then down. Each cell covers up to "
               f"{int(np.ceil(len(s)/(width*rows))):,} steps. Teal means observed, amber means partially missing and red means fully missing.")
