from streamlit.testing.v1 import AppTest
from research import compare, load
import numpy as np

h, files = load()
m, s, t, v = compare(files)
print(t,v,s.mean(numeric_only=True),1-s.Adaptive.mean()/s["Validation fixed"].mean())
assert len(m)==120
np.testing.assert_allclose(s["Val MAE"],m.groupby("Scenario")["Val MAE"].min().loc[s.index])
for a,b in zip(["Adaptive","Fixed","Naive","Oracle"],["Test MAE (selected)","Fixed baseline MAE","Naive MAE","Oracle MAE"]):
    np.testing.assert_allclose(s[a].round(3), files["final_test_summary"][b])
app=AppTest.from_file("app.py", default_timeout=30).run()
def check(n):
    assert not app.exception, app.exception
    assert len(app.get("plotly_chart"))==n
    print(app.title[0].value,n)
check(5)
for opt in app.selectbox[0].options[1:]:
    app.selectbox[0].select(opt).run()
    check(5)
for i in range(1,8):
    app.sidebar.button[i].click().run()
    check(2 if i==6 else 0)
    if i==6:
        assert len(app.get("download_button"))==7
        app.multiselect[0].select("Block 10%")
        app.selectbox[0].select("KNN")
        app.selectbox[1].select("SVR")
        app.radio[0].set_value("Test").run()
        check(2)
        assert len(app.dataframe[1].value)==1
