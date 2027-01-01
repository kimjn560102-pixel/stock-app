import altair as alt
import FinanceDataReader as fdr
import numpy as np
import pandas as pd
import streamlit as st

# 최근 종목을 이 휴대폰 브라우저에 저장하고 불러오는 작은 부품
STORE_JS = """
export default function({ data, setStateValue }) {
  const key = "recent-stocks";
  if (data === null) {
    let list = [];
    try { list = JSON.parse(localStorage.getItem(key)) || []; } catch (e) {}
    setStateValue("stored", list);
  } else {
    try { localStorage.setItem(key, JSON.stringify(data)); } catch (e) {}
  }
}
"""
store = st.components.v2.component("recent_store", js=STORE_JS)


@st.cache_data(ttl=86400)
def listing():
    for market in ("KRX", "KRX-DESC"):
        try:
            t = fdr.StockListing(market)
            return dict(zip(t["Name"], t["Code"].astype(str)))
        except Exception as e:
            error = e
    raise error


def find(text):
    key = text.replace(" ", "").upper()
    if len(key) == 6 and key[:5].isdigit():
        return key, key, []
    table = listing()
    for name, code in table.items():
        if name.replace(" ", "").upper() == key:
            return name, code, []
    similar = [n for n in table if key in n.replace(" ", "").upper()]
    return None, None, similar[:8]


def pick(name):
    st.session_state["target"] = name


@st.cache_data(ttl=600, max_entries=20)
def load(code):
    d = fdr.DataReader(code, "2021-01-01")
    return d["Close"][d["Close"] > 0]


def knn(x, y, now, k=30):
    sd = x.std(axis=0)
    sd[sd == 0] = 1
    dist = (((x - now) / sd) ** 2).sum(axis=1)
    return y[np.argsort(dist)[:k]].mean()


@st.cache_data(ttl=3600, max_entries=80)
def analyze(c, market=None, h=5):
    f = pd.DataFrame({"r1": c.pct_change(), "r5": c.pct_change(5),
                      "gap20": c / c.rolling(20).mean() - 1})
    if market is not None:
        # 같은 날짜까지의 코스피 값만 사용
        m = market.reindex(c.index, method="ffill")
        f["k1"] = m.pct_change()
        f["k5"] = m.pct_change(5)
    f = f.to_numpy()[19:]
    y = ((c.shift(-h) / c - 1) * 100).to_numpy()[19:]
    x, t = f[:-h], y[:-h]
    err, zero = [], []
    for i in range(int(len(x) * 0.8), len(x)):
        # i일에 결과를 알 수 있었던 과거만 사용
        p = knn(x[:i - h + 1], t[:i - h + 1], x[i])
        err.append(abs(p - t[i]))
        zero.append(abs(t[i]))
    return knn(x, t, f[-1]), np.mean(err), np.mean(zero)


st.markdown("""<style>
h1 {font-size: 1.5rem !important;}
h3 {font-size: 1.2rem !important;}
[data-testid="stMetricValue"] {font-size: 1.4rem !important;}
</style>""", unsafe_allow_html=True)
st.title("주식 분석 (머신러닝기법)")
st.write("**사용 기법: k-최근접 이웃(k-NN)**  \n"
         "하루 등락률, 5거래일 등락률, 20일 평균 대비 위치가 오늘과 비슷했던 "
         "과거 30일을 찾아, 그 뒤 5거래일·20거래일 수익률을 평균 냅니다. "
         "학습용이며 투자 신호가 아닙니다.")

with st.form("search"):
    typed = st.text_input("종목 이름", placeholder="예: 삼성전자")
    submitted = st.form_submit_button("분석하기", type="primary")
recent_box = st.container()

target = st.session_state.pop("target", None)
if submitted:
    target = typed.strip()
    if not target:
        st.warning("종목 이름을 입력해 주세요.")

name = code = None
if target:
    try:
        name, code, similar = find(target)
    except Exception as e:
        st.error(f"종목 목록을 가져오지 못했어요. 6자리 코드를 입력해 보세요. ({e})")
    else:
        if code is None:
            st.warning("같은 이름의 종목이 없어요.")
            if similar:
                st.write("혹시 이 종목인가요? " + ", ".join(similar))

recent = st.session_state.get("recent")
if code:
    recent = ([name] + [x for x in (recent or []) if x != name])[:5]
    st.session_state["recent"] = recent

result = store(data=recent, key="store", on_stored_change=lambda: None)
if recent is None and result.stored is not None:
    st.session_state["recent"] = list(result.stored)[:5]
    st.rerun()

with recent_box:
    if recent:
        st.caption("최근 분석한 종목")
        for x in recent:
            st.button(x, key=f"recent_{x}", on_click=pick, args=(x,))

if code:
    try:
        with st.spinner("분석 중이에요"):
            c = load(code)
            if len(c) < 300:
                st.warning("거래일 300일 이상의 데이터가 필요해요.")
                st.stop()
            results = {h: analyze(c, h=h) for h in (5, 20)}
    except Exception as e:
        st.error(f"분석하지 못했어요. 코드를 확인해 주세요. ({e})")
        st.stop()

    price = c.iloc[-1]
    st.subheader(name)
    st.caption(f"기준일 {c.index[-1]:%Y-%m-%d} (마지막 데이터 날짜, 실시간 아님)")
    # 손가락으로 건드려도 확대되지 않는 고정 그래프
    g = pd.DataFrame({"날짜": c.index, "종가": c.to_numpy()}).tail(250)
    st.altair_chart(
        alt.Chart(g).mark_line().encode(
            x=alt.X("날짜:T", title=None, axis=alt.Axis(format="%y.%m", tickCount=5)),
            y=alt.Y("종가:Q", title=None, scale=alt.Scale(zero=False),
                    axis=alt.Axis(format="~s"))),
        width="stretch")

    a, b = st.columns(2)
    a.metric(f"최근가 ({c.index[-1]:%Y-%m-%d})", f"{price:,.0f}원")
    b.metric("20일 평균 대비", f"{(price / c.tail(20).mean() - 1) * 100:+.2f}%")
    a.metric("1년 고점 대비", f"{(price / c.tail(252).max() - 1) * 100:+.2f}%")

    for h, tab in zip((5, 20), st.tabs(["5거래일 뒤", "20거래일 뒤"])):
        pred, err, zero = results[h]
        with tab:
            color = "#2f7de1" if pred > 0 else "#e0443e" if pred < 0 else "inherit"
            st.markdown(
                f"{h}거래일 뒤 예상 수익률<br><b style='font-size:1.4rem;color:{color}'>"
                f"{pred:+.2f}%</b>", unsafe_allow_html=True)
            x, z = st.columns(2)
            x.metric("과거 평균 오차", f"{err:.2f}%p")
            z.metric('"변화 없음" 오차', f"{zero:.2f}%p")
            if err >= zero:
                st.warning('"변화 없음"으로 찍는 것보다 낫지 않아 믿기 어려워요.')
            else:
                st.warning("오차가 조금 작아도 우연일 수 있어요.")

            st.write("**코스피 지수를 힌트로 추가하면?**")
            try:
                k_pred, k_err, _ = analyze(c, load("KS11"), h)
            except Exception as e:
                st.info(f"코스피 데이터를 가져오지 못했어요. ({e})")
                continue
            st.table(pd.DataFrame(
                {"예상 수익률": [f"{pred:+.2f}%", f"{k_pred:+.2f}%"],
                 "평균 오차": [f"{err:.2f}%p", f"{k_err:.2f}%p"]},
                index=["추가 전", "코스피 추가"]))
            diff = err - k_err
            if round(diff, 2) > 0:
                st.write(f"오차가 {diff:.2f}%p 줄었어요. 우연일 수 있어요.")
            elif round(diff, 2) < 0:
                st.write(f"오차가 {-diff:.2f}%p 늘었어요. 도움이 안 됐어요.")
            else:
                st.write("오차 차이가 거의 없어요.")
