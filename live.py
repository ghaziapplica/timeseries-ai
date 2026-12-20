"""UI for a private, in-memory analysis workspace."""
import csv
from html import escape
import streamlit as st
from research import DATA
from series_data import read_table, defaults, analyze, simulate, runs
from visuals import explore_charts, comparison

S = st.session_state
STAGES = ["Upload Dataset", "Data Exploration", "Missing Value Imputation",
          "AI Forecasting", "Model Comparison"]


def progress(page):
    labels = ["Upload", "Explore", "Impute", "Forecast", "Compare", "Download"]
    current = STAGES.index(page)
    steps = "".join(f'<span class="{"current" if i == current else ""}">{i+1} · {label}</span>'
                    for i, label in enumerate(labels))
    st.html(f'<div class="steps">{steps}</div>')


def reset():
    S.pop("workspace", None)
    S.version = S.get("version", 0) + 1


def load_source(source, name, identity):
    reset()
    with st.spinner("Reading and validating records…"):
        try:
            df = read_table(source)
            date, clock, target = defaults(df)
        except (ValueError, csv.Error, OverflowError) as exc:
            st.error(f"Unable to read this dataset. Check UTF-8 encoding, column headers and separators. {exc}")
            return
    S.workspace = dict(df=df, name=name, identity=identity,
                       config=[date, clock, target, True, "Original", "Auto",
                               "kW" if identity == "sample" or target.lower()=="global_active_power" else ""])
    st.rerun()


def upload(navigate):
    a, b = st.columns(2)
    with a.container(border=True, key="panel_upload"):
        st.subheader("Upload Your Own Dataset")
        file = st.file_uploader("CSV or TXT · comma, semicolon or tab", type=["csv", "txt"],
                                key=f"file_{S.get('version',0)}")
        if file is not None:
            load_source(file, file.name, file.file_id)
        st.caption("UTF-8 with a header row. Files stay in this session.")
    with b.container(border=True, key="panel_sample"):
        st.subheader("Use Sample Research Dataset")
        st.caption("Hourly household power · 2006–2010. The mean column retains hours with no readings.")
        sample = DATA / "hourly.csv"
        if st.button("Use Sample Research Dataset", icon=":material/dataset:"):
            with sample.open("rb") as stream:
                load_source(stream, sample.name, "sample")
        st.download_button("Download sample CSV", sample.read_bytes(), "hourly.csv", "text/csv")
    if "workspace" not in S:
        return
    w = S.workspace
    df = w["df"]
    st.text(f"{w['name']}   ·   {len(df):,} records   ·   {len(df.columns)} columns")
    with st.container(border=True, key="panel_config"):
        st.subheader("Configure time series")
        old = w["config"]
        cols = list(df)
        a,b,c = st.columns(3)
        date = a.selectbox("Date or combined datetime", cols, index=cols.index(old[0]), key=f"date{S.version}")
        clock = b.selectbox("Separate time", [None]+cols, index=([None]+cols).index(old[1]),
                            format_func=lambda x: x or "None", key=f"clock{S.version}")
        target = c.selectbox("Numerical target", cols, index=cols.index(old[2]), key=f"target{S.version}")
        a,b,c,d = st.columns(4)
        day = a.selectbox("Slash date order", ["DD/MM/YYYY","MM/DD/YYYY"], index=int(not old[3]), key=f"day{S.version}") == "DD/MM/YYYY"
        intervals = ["Auto", "1s", "1min", "5min", "15min", "30min", "1h", "1D", "7D", "Unknown"]
        cadence = b.selectbox("Source interval", intervals, index=intervals.index(old[5]), key=f"freq{S.version}")
        options = ["Original","Hourly","Daily"]
        agg = c.selectbox("Output frequency", options, index=options.index(old[4]), key=f"agg{S.version}")
        unit = d.text_input("Unit", old[6] if target==old[2] else "", max_chars=24, key=f"unit{S.version}_{target}")
        config = [date,clock,target,day,agg,cadence,unit]
        if config != old:
            w["config"] = config
            w.pop("analysis",None)
        st.caption("Duplicate timestamps are averaged. Hourly and daily output use the arithmetic mean of observed timestamp values. Empty intervals stay missing. Auto checks for a regular source interval. Timezone-aware dates use UTC.")
        st.caption("First 20 source records")
        st.dataframe(df.head(20), hide_index=True, height=260)
        if st.button("Analyze Dataset", type="primary", icon=":material/query_stats:"):
            with st.spinner("Checking timestamps, target values and time intervals…"):
                try:
                    w["analysis"] = analyze(df,*config[:-1])
                except (ValueError, TypeError, OverflowError, AttributeError) as exc:
                    st.error(f"Analysis failed. {exc}")
                else:
                    S.run_id = S.get("run_id", 0) + 1
                    w["analysis"].update(unit=unit, target=target, aggregation=agg)
    if "analysis" in w:
        info = w["analysis"]
        st.success(f"Ready · {len(info['original']):,} time steps · {info['natural'].sum():,} missing")
        warnings(info)
        st.button("Continue to Data Exploration", type="primary", on_click=navigate, args=(STAGES[1],))
    st.button("Reset Dataset", on_click=reset, icon=":material/restart_alt:")


def warnings(a):
    if a["invalid"]:
        st.warning(f"{a['invalid']:,} non-numeric target entries treated as missing.")
    if a["duplicates"]:
        st.warning(f"{a['duplicates']:,} duplicate timestamps beyond the first. Values at each timestamp were averaged.")
    if a["irregular"]:
        st.warning("Source timestamps have irregular intervals.")
    if a["step"] is None:
        st.warning("Source interval unknown. Absent timestamps cannot be counted reliably.")
    else:
        st.caption(f"Source interval {a['step']} · {a['absent']:,} absent timestamps on the expected grid.")
    if len(a["original"]) - a["natural"].sum() < 24:
        st.warning("Fewer than 24 observed steps. Seasonal patterns may be incomplete.")


def statistics(series, columns, duplicates, unit, metrics):
    missing = series.isna().sum()
    items = [("Total records",f"{len(series):,}"),("Total columns",columns),
             ("Missing target values",f"{missing:,}"),("Missing percentage",f"{missing/len(series):.2%}"),
             ("Valid observations",f"{len(series)-missing:,}"),("Duplicate timestamps",f"{duplicates:,}"),
             ("Start date",str(series.index[0].date())),("End date",str(series.index[-1].date()))]
    for label, value in [("Average",series.mean()),("Minimum",series.min()),("Maximum",series.max())]:
        items.append((label,escape(f"{value:,.6g} {unit}")))
    for pos in (0,4,8):
        metrics(items[pos:pos+4])


@st.fragment
def simulation(a):
    st.subheader("Simulate Missing Data")
    st.caption("Applies to the full processed series. Each run starts from the untouched original. Percentages target observed steps. Only complete blocks are removed and adjacent blocks can merge.")
    series = a["original"]
    previous = a.get("simulation_controls", a.get("settings", ["Random missing","5%",5.0,6,42]))
    patterns = ["Random missing","Continuous block missing"]
    rates = ["5%","10%","20%","Custom"]
    left,right = st.columns(2)
    pattern = left.selectbox("Missing pattern",patterns,index=patterns.index(previous[0]))
    rate = right.selectbox("Missing percentage",rates,index=rates.index(previous[1]))
    pct = st.number_input("Custom percentage",0.01,100.0,float(previous[2])) if rate=="Custom" else float(rate[:-1])
    left,right = st.columns(2)
    length = left.number_input("Block length (steps)",1,5000000,previous[3],disabled=pattern==patterns[0])
    seed = right.number_input("Random seed",0,4294967295,previous[4])
    left,right = st.columns(2)
    controls = [pattern,rate,pct,length,seed]
    if controls != previous:
        for key in ("artificial","simulated","settings","recovery"):
            a.pop(key,None)
        st.info("Settings changed. Generate missing data to apply them.")
    a["simulation_controls"] = controls
    if left.button("Generate Missing Data",type="primary"):
        a.pop("recovery",None)
        a["settings"] = [pattern,rate,pct,length,seed]
        a["artificial"],a["simulated"] = simulate(series,pct,length if pattern==patterns[1] else 1,seed)
    if right.button("Restore Original Data"):
        a.pop("recovery",None)
        for k in ("artificial","simulated","settings"):
            a.pop(k,None)
        st.success("Original observations restored.")
    if "simulated" in a:
        n = int(a["artificial"].sum())
        natural = int(a["natural"].sum())
        settings = a["settings"]
        st.write(f"**{settings[0]}** · Seed {settings[4]} · Requested {settings[2]:g}% of observed steps · Achieved {n/(len(series)-natural):.3%} · Total missing {(natural+n)/len(series):.3%}")
        st.write(f"Naturally missing **{natural:,}** · Artificially removed **{n:,}** · Remaining observed **{len(series)-natural-n:,}**")
        if not n:
            st.warning("No steps matched. Increase the percentage or shorten the block.")
        comparison(a)


def explore(navigate,metrics):
    w = S.get("workspace",{})
    if "analysis" not in w:
        st.info("Choose a dataset and analyze its timestamps and numerical target to begin.")
        st.button("Upload and configure", on_click=navigate,args=(STAGES[0],))
        return
    a = w["analysis"]
    series = a["original"]
    st.text(f"{w['name']}   /   {a['target']}   /   {a['aggregation']} frequency")
    warnings(a)
    scope = st.radio("Full dataset statistics",["Processed series","Raw source"],horizontal=True)
    if scope == "Raw source":
        statistics(a["raw"],len(w["df"].columns),a["duplicates"],a["unit"],metrics)
    else:
        st.caption("Timestamp and target after duplicate resolution and frequency processing, before simulation.")
        statistics(series,2,0,a["unit"],metrics)
    if "sizes" not in a:
        a["sizes"] = runs(a["natural"])[1]
    sizes = a["sizes"]
    st.subheader("Natural gaps in the processed series")
    st.write(f"**{(sizes==1).sum():,}** isolated missing steps · **{(sizes>1).sum():,}** consecutive blocks · **{sizes.max(initial=0):,}** steps in the longest gap.")
    st.caption("Runs describe adjacent missing steps. Their cause cannot be inferred from timing alone.")
    explore_charts(a)
    with st.container(border=True,key="panel_sim"):
        simulation(a)
    st.button("Continue to Imputation",type="primary",on_click=navigate,args=(STAGES[2],))
