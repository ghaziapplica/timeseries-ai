from pathlib import Path
from base64 import b64encode
import streamlit as st
import plotly.express as px
from research import load, compare, DATA
import live
import recovery
import forecast_ui
from visuals import draw, line, BLUE, RED, TEAL
import plotly.graph_objects as go

st.set_page_config(page_title="TimeSeries AI", layout="wide", page_icon=":material/monitoring:")
st.html("<style>" + Path(__file__).with_name("style.css").read_text() + "</style>")
pages = {
    "Dashboard": "dashboard", "Upload Dataset": "upload_file",
    "Data Exploration": "query_stats", "Missing Value Imputation": "grid_on",
    "AI Forecasting": "monitoring", "Model Comparison": "compare_arrows",
    "Research Results": "science", "About Project": "info"
}
def vector(svg):
    svg = svg.replace("<svg ", '<svg xmlns="http://www.w3.org/2000/svg" ')
    encoded = b64encode(svg.encode()).decode()
    return f'<img alt="" src="data:image/svg+xml;base64,{encoded}">'


def navigate(name):
    st.session_state.page = name


page = st.session_state.setdefault("page", "Dashboard")
with st.sidebar.container(key="rail", gap=None):
    st.html('<div class="brand">' + vector('<svg width="38" height="38" viewBox="0 0 40 40" aria-hidden="true"><rect width="40" height="40" rx="11" fill="#2563eb"/><path d="M4 21h7l4-11 6 21 5-16 3 6h7" stroke="white" stroke-width="2.6" fill="none" stroke-linejoin="round"/></svg>') + 'TimeSeries <span>AI</span></div><div class="sub">Adaptive Imputation &amp; Intelligent Forecasting</div>')
    st.divider()
    for name, icon in pages.items():
        st.button(name, icon=f":material/{icon}:", width="stretch",
                  type="primary" if page == name else "tertiary",
                  on_click=navigate, args=(name,))
    with st.container(key="course"):
        st.markdown("**NUST**  \nApplied Artificial Intelligence")

if page != "Dashboard":
    st.title(page)
colors = ["#2563EB", "#14B8A6", "#64748B", "#8355CF", "#D97706", "#BE4571"]
px.defaults.color_discrete_sequence = colors


def chart(fig, height=410):
    fig.update_layout(
        autosize=True, height=height, margin=dict(t=32, b=70, l=78, r=34),
        paper_bgcolor="white", plot_bgcolor="white",
        font=dict(size=15, color="#334155"), legend_title_text="",
        legend=dict(orientation="h", yref="container", y=0, yanchor="bottom"),
        hoverlabel=dict(bgcolor="#0F172A", font_color="white", font_size=15,
                        namelength=-1), hovermode="closest")
    axes = dict(automargin=True, title_standoff=16, tickfont_size=14,
                ticks="outside", ticklen=5, tickcolor="#CBD5E1")
    fig.update_xaxes(**axes, nticks=6)
    fig.update_yaxes(**axes, gridcolor="#E2E8F0")
    trace = fig.data[0]
    if trace.type == "scatter":
        fig.update_xaxes(tickformat="%b<br>%Y" if len(trace.x) != 720 else "%d %b",
                         tickangle=0, nticks=5)
        fig.update_traces(hovertemplate="%{x|%d %b %Y, %H:%M}<br>Mean power <b>%{y:.3f} kW</b><extra></extra>")
    elif trace.type == "heatmap":
        fig.update_xaxes(nticks=0, tickangle=-35)
        short = {"Forward Fill": "FF", "Seasonal Fill": "Seasonal", "Linear Regression": "LR",
                 "Random Forest": "RF", "XGBoost": "XGB"}
        ticks = [" + ".join(short.get(word, word) for word in pair.split(" + ")) for pair in trace.y]
        fig.update_yaxes(tickvals=list(trace.y), ticktext=ticks)
        fig.update_xaxes(tickvals=list(trace.x), ticktext=[x.replace("Random ", "R").replace("Block ", "B") for x in trace.x])
        fig.update_layout(coloraxis_showscale=False, margin_r=14)
        fig.update_traces(hovertemplate="%{y}<br>%{x} · <b>%{z:.6f} kW</b><extra></extra>")
    elif trace.type == "bar" and trace.orientation == "h":
        fig.update_traces(textposition="inside", hovertemplate="%{y}<br>Selected in %{x} scenarios<extra></extra>")
    else:
        fig.update_xaxes(nticks=0, tickangle=-35)
        if trace.type == "bar":
            fig.update_traces(hovertemplate="%{x}<br>%{fullData.name} · <b>%{y:.6f} kW</b><extra></extra>")
        else:
            fig.update_yaxes(hoverformat=".6f")
            fig.update_traces(hovertemplate="%{x}<br>%{customdata[0]} · %{customdata[1]}<br>Test MAE %{y:.6f} kW<extra></extra>")
    st.plotly_chart(fig, width="stretch", theme=None,
                    config={"displaylogo": False, "responsive": True})


ICONS = [
    "M4 5a8 3 0 1 0 16 0a8 3 0 1 0-16 0v14a8 3 0 0 0 16 0V5M4 12a8 3 0 0 0 16 0",
    "M12 3 2 20h20L12 3ZM12 9v5m0 3v.1",
    "M4 20 20 4M5 4a3 3 0 1 0 .1 0M18 14a3 3 0 1 0 .1 0",
    "M2 12h5l3-9 5 18 3-9h4",
    "M3 6h18M3 12h18M3 18h18M7 4v4m9 2v4m-6 2v4",
    "M5 5h14v14H5zM9 9h6v6H9zM9 2v3m6-3v3M9 19v3m6-3v3M2 9h3m-3 6h3m14-6h3m-3 6h3",
    "M3 3h7v7H3zM14 3h7v7h-7zM3 14h7v7H3zM14 14h7v7h-7z",
]


def metrics(items):
    paths = ICONS[4:] if len(items) == 3 else ICONS[:4]
    if page == "Research Results":
        paths = [ICONS[i] for i in (3, 4, 6, 0)]
    cards = ""
    for (label, value), path, color in zip(items, paths, ["#2563eb", "#0d9488", "#7c3aed", "#b45309"]):
        icon = vector(f'<svg viewBox="0 0 24 24" fill="none" stroke="{color}" stroke-width="1.8" stroke-linecap="round" stroke-linejoin="round"><path d="{path}"/></svg>')
        cards += f'<div class="stat">{icon}<div>{label}</div><strong>{value}</strong></div>'
    st.html(f'<div class="stats count{len(items)}">{cards}</div>')


def dashboard(active):
    with st.container(horizontal=True, vertical_alignment="center"):
        st.title("Dashboard", width="content")
        if active is not None or (not hourly.empty and not summary.empty):
            st.html('<div class="status">Research Data Loaded</div>', width="content")
        st.space("stretch")
        st.button("Start New Analysis", icon=":material/add:", type="primary",
                  on_click=navigate, args=("Upload Dataset",))
    if active:
        current(active,False)
        return
    st.caption("UCI household electricity consumption · December 2006 – November 2010")
    total = hourly["size"].sum()
    missing = total - hourly["count"].sum()
    metrics([("Minute records", f"{total:,}"), ("Missing observations", f"{missing:,}"),
             ("Missing percentage", f"{missing/total:.2%}"), ("Adaptive test MAE", f"{avg.Adaptive:.6f} kW")])
    with st.container(border=True, key="panel_1"):
        left, right = st.columns([3, 1])
        left.subheader("Electricity consumption")
        left.caption("Mean active power from observed readings · Drag to zoom")
        freq = right.selectbox("Resolution", ["Weekly", "Daily", "Hourly · last 30 days"], label_visibility="collapsed")
        if freq.startswith("Hourly"):
            power = hourly["mean"].tail(720)
        else:
            rule = "W" if freq == "Weekly" else "D"
            power = (hourly["mean"] * hourly["count"]).resample(rule).sum() / hourly["count"].resample(rule).sum()
        fig = px.area(x=power.index, y=power, labels={"x": "", "y": "Power (kW)"})
        fig.update_traces(fillcolor="rgba(37,99,235,.10)", line_width=2)
        chart(fig)
    metrics([("Imputation techniques", ml.Imputation.nunique()), ("Machine learning models", ml.Model.nunique()),
             ("Model combinations", ml.Pair.nunique())])
    a, b = st.columns(2)
    with a.container(border=True, key="panel_half0"):
        st.subheader("Missing data scenarios")
        gaps = files["imputation_results"].groupby("Scenario")["Imputation MAE"].mean().reindex(summary.index)
        chart(px.bar(x=labels, y=gaps, color=[x.split()[0] for x in labels],
                     labels={"x": "", "y": "Mean imputation MAE (kW)"}))
    with b.container(border=True, key="panel_half1"):
        st.subheader("Adaptive vs fixed baseline")
        chart(px.bar(display, y=["Adaptive", "Fixed"], barmode="group",
                     labels={"value": "Test MAE (kW)", "Scenario": ""}))
        st.caption("Fixed baseline uses Mean + Linear Regression.")
    a, b = st.columns(2)
    with a.container(border=True, key="panel_half2"):
        st.subheader("Models selected on validation")
        counts = files["selected_combinations"].Model.value_counts().reindex(ml.Model.unique(), fill_value=0)
        chart(px.bar(x=counts.values, y=counts.index, orientation="h", text=counts.values,
                     labels={"x": "Scenarios", "y": ""}).update_xaxes(dtick=1))
    with b.container(border=True, key="panel_half3"):
        st.subheader("Forecasting error by model")
        chart(px.box(ml, x="Model", y="Test MAE", color="Model", hover_data=["Scenario", "Imputation"],
                     labels={"Test MAE": "Test MAE (kW)", "Model": ""}).update_layout(showlegend=False))


def results():
    st.caption("Six scenarios · Equal weights · Mean absolute error in kW · Lower is better")
    metrics([(name + " (kW)", f"{avg[name]:.6f}") for name in ["Adaptive", "Validation fixed", "Fixed", "Naive"]])
    st.write(f"Adaptive selection reduced average test MAE by **{1-avg.Adaptive/avg['Validation fixed']:.3%}** compared with {best_val}, the single pair with the lowest mean validation MAE.")
    st.caption(f"Fixed uses Mean + Linear Regression. Naive repeats the previous hour, averaged across imputers. In hindsight, {best_test} had the lowest fixed test MAE ({avg['Strongest fixed']:.6f} kW). The oracle uses the best test pair in each scenario. Both test-based rankings are retrospective.")
    with st.container(border=True, key="panel_2"):
        st.subheader("Scenario comparison")
        chosen = st.multiselect("Scenarios · empty includes all", labels)
        subset = display.loc[chosen or labels]
        chart(px.bar(subset, y=list(avg.drop("Val MAE").index), barmode="group",
                     labels={"value": "Test MAE (kW)", "Scenario": ""}), 490)
        st.caption("Val MAE measures selection on validation data. All other numeric columns report test MAE in kW.")
        st.dataframe(subset.style.format(precision=6), width="stretch")
        st.download_button("Download scenario comparison", subset.to_csv(), "comparison.csv", "text/csv")
    with st.container(border=True, key="panel_3"):
        st.subheader("Combination explorer")
        a, b, c = st.columns(3)
        method = a.selectbox("Imputation", ["All", *ml.Imputation.unique()])
        model = b.selectbox("Model", ["All", *ml.Model.unique()])
        score = c.radio("MAE (kW)", ["Validation", "Test"], horizontal=True)
        field = "Val MAE" if score == "Validation" else "Test MAE"
        rows = ml[ml.Scenario.map(mapping).isin(subset.index)].copy()
        rows.Scenario = rows.Scenario.map(mapping)
        if method != "All":
            rows = rows[rows.Imputation == method]
        if model != "All":
            rows = rows[rows.Model == model]
        matrix = rows.pivot(index="Pair", columns="Scenario", values=field)[subset.index]
        st.caption(f"{score} MAE (kW) · Darker cells indicate higher error. R = Random, B = Block, FF = Forward Fill, LR = Linear Regression, RF = Random Forest, XGB = XGBoost.")
        chart(px.imshow(matrix, color_continuous_scale="Blues", text_auto=".4f", aspect="auto",
                        labels={"color": "MAE (kW)", "x": "", "y": ""}), max(400, 36*len(matrix)+180))
        table = rows.drop(columns="Pair").rename(columns={"Val MAE": "Validation MAE (kW)", "Test MAE": "Test MAE (kW)"})
        st.dataframe(table.style.format(precision=6), hide_index=True, width="stretch")
        st.download_button("Download filtered scores", table.to_csv(index=False), "scores.csv", "text/csv")
    with st.expander("Original corrected CSV files"):
        for key in sorted(files):
            path = DATA / (key + ".csv")
            st.download_button(path.name, path.read_bytes(), path.name, "text/csv")


def current(a,detail):
    if not a:
        st.info("Upload a dataset and click Analyze Dataset to see current results.")
        forecast_ui.action(navigate,"Upload Dataset","Configure dataset")
        return
    original=a["original"]
    damaged=a.get("simulated",original)
    natural=int(a["natural"].sum())
    missing=int(damaged.isna().sum())
    rec=a.get("recovery")
    forecast=rec.get("forecast") if rec else None
    st.text(f"{workspace['name']} · {a['target']} · {a['unit'] or 'unit unspecified'} · {a['aggregation']} frequency")
    metrics([("Observations",f"{len(original):,}"),("Naturally missing",f"{natural:,}"),
             ("Artificially removed",f"{missing-natural:,}"),("Total missing",f"{missing/len(original):.2%}")])
    if a.get("settings"):
        pattern,_,pct,length,seed=a["settings"]
        st.caption(f"{pattern} · {pct:g}% requested · Seed {seed}" + (f" · {length} steps per block" if pattern.startswith("Continuous") else ""))
    fig=go.Figure()
    line(fig,original,"Original",BLUE)
    if "simulated" in a:
        line(fig,damaged,"After removal",RED)
    if forecast:
        method=forecast["winner"][0]
        line(fig,rec["filled"][method],"Recovered · "+method,TEAL)
    draw(fig,"Target history",a["unit"])
    if not rec:
        st.info("Run imputation to compare recovered values and enable forecasting.")
        forecast_ui.action(navigate,"Missing Value Imputation","Go to imputation")
        return
    table=rec["table"]
    st.subheader("Imputation comparison")
    st.caption("Recovered counts include natural and artificial gaps. Errors use shared artificial validation gaps only.")
    if detail:
        st.dataframe(table,hide_index=True,width="stretch")
        st.download_button("Download imputation comparison CSV",table.to_csv(index=False),"imputation.csv","text/csv")
    fig=go.Figure(go.Bar(x=table.Technique,y=table.Recovered,marker_color=TEAL,text=table.Recovered))
    draw(fig,"Recovered observations","Steps")
    if not forecast:
        st.info("Run AI Forecasting to see validation rankings and held-out results.")
        forecast_ui.action(navigate,"AI Forecasting","Go to forecasting")
    elif detail:
        forecast_ui.comparison(a,navigate)
    else:
        forecast_ui.summary(forecast)
        forecast_ui.historical(forecast)
        forecast_ui.action(navigate,"Research Results","View research results")


workspace=st.session_state.get("workspace",{})
active=workspace.get("analysis")
if page in live.STAGES:
    live.progress(page)
    if active and page in live.STAGES[2:]:
        st.text(workspace["name"])

if page=="Research Results":
    tabs=["Current Analysis","Original Research"]
    now,offline=st.tabs(tabs,default=tabs[0] if workspace else tabs[1],on_change="rerun",
                        key=f"research_{st.session_state.get('run_id',0)}_{st.session_state.get('version',0)}")
    if now.open:
        with now:
            current(active,True)

if (page=="Dashboard" and not workspace) or (page=="Research Results" and offline.open):
    hourly, files = load()
    ml, summary, best_test, best_val = compare(files)
    avg = summary.mean(numeric_only=True)
    mapping = {s: s.replace("_", " ").title() + "%" for s in summary.index}
    labels = list(mapping.values())
    display = summary.rename(index=mapping)
    if page=="Research Results":
        with offline:
            results()
if page=="Dashboard":
    if workspace and not active:
        st.title("Dashboard")
        current(None,False)
    else:
        dashboard(active)
elif page=="Research Results":
    pass
elif page == "Upload Dataset":
    live.upload(navigate)
elif page == "Data Exploration":
    live.explore(navigate, metrics)
elif page == "Missing Value Imputation":
    recovery.page(navigate, metrics)
elif page == "AI Forecasting":
    forecast_ui.training(st.session_state.get("workspace",{}).get("analysis"),navigate,metrics)
elif page == "Model Comparison":
    forecast_ui.comparison(st.session_state.get("workspace",{}).get("analysis"),navigate)
else:
    st.subheader("An Adaptive Pipeline for Selecting Missing-Value Imputation Techniques and Machine Learning Models for Time-Series Forecasting")
    st.markdown("""
**NUST · Applied Artificial Intelligence · Master's semester project**

### Problem and research gap
Gaps in electricity readings disrupt the lag features used to predict demand. A method that reconstructs missing readings accurately may still produce poor forecasts. Selecting the imputer independently leaves that trade-off untested.

### Objectives
Compare five imputers and four forecasting models under random and contiguous gaps at 5%, 10% and 20%. Assess whether scenario-specific selection reduces test error against fixed and persistence baselines.

### Dataset
[UCI Individual Household Electric Power Consumption](https://archive.ics.uci.edu/dataset/235/individual+household+electric+power+consumption) provides minute readings from one household. The experiment averages global active power by hour and forward-fills missing hours before introducing controlled gaps.

### Methodology
Split observations chronologically into training (70%), validation (15%) and test (15%). Construct lag and calendar features for each imputation method. Choose the pair with minimum validation MAE for each scenario and evaluate it on held-out hours.

### System architecture
Offline experiment → corrected score tables → cached Pandas comparisons → Streamlit views and Plotly charts. A separate aggregation script supplies the dashboard's observed power series.

### Limitations
One household and synthetic gaps limit generalization to other users and outage patterns. SVR uses a restricted training window. Small average differences alone do not establish statistical significance.

### Project team
Syed Ghulam Muhammad · Malik Ameer Hamza · Samreen Kazmi · Hamza Zahid · Maryam Altaf
""")
