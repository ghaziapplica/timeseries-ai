"""Explicit live benchmark using only the packaged sample."""
from pathlib import Path
from series_data import read_table,defaults,analyze,simulate
from imputation import run,METHODS
from forecasting import train_models,config,MODES,future,csv_report


def sample(rate=10,length=6):
    with Path(__file__).with_name("data").joinpath("hourly.csv").open("rb") as stream:
        df=read_table(stream)
    a=analyze(df,*defaults(df),True,"Original","Auto")
    a.update(unit="kW",target="mean",aggregation="Original",recovery_config=("Compare All Techniques","Forward Fill",5,24))
    if rate:
        a["settings"]=["Continuous block missing" if length>1 else "Random missing",f"{rate}%",rate,length,42]
        a["artificial"],a["simulated"]=simulate(a["original"],rate,length,42)
    a["recovery"]=run(a,METHODS)
    return a


if __name__=="__main__":
    folder=Path(__file__).with_name("reports")
    folder.mkdir(exist_ok=True)
    a=sample()
    for tag,mode in [("full",MODES[0]),("quick",MODES[2])]:
        r=train_models(a,config(mode),lambda *x:print(*x,flush=True))
        assert len(r["table"])==20 and not r["failures"]
        print(tag,r["elapsed"],r["winner"],r["config"]["eligible"])
        for name,frame in [("ranking",r["table"]),("baselines",r["base"]),("future",future(a,r,24))]:
            (folder/f"{tag}_{name}.csv").write_text(csv_report(r,frame))
