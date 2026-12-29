import os

import altair as alt
import httpx
import pandas as pd
import streamlit as st

API_URL = os.environ.get("API_URL", "http://localhost:8000").rstrip("/")
def api(method, path, **kwargs):
    try:
        response = httpx.request(method, f"{API_URL}{path}", timeout=4.0, **kwargs)
        if response.status_code >= 400:
            try:
                detail = response.json().get("detail", response.text)
            except Exception:
                detail = response.text
            return None, f"{response.status_code}: {detail}"
        return response.json(), None
    except Exception as exc:
        return None, str(exc)
def params(**items):
    return {k: v for k, v in items.items() if v not in (None, "", "All")}
def show_error(message):
    st.error(f"API error: {message}")
st.set_page_config(page_title="ArthaQuant", layout="wide")
st.title("ArthaQuant Research OS")
asset_choice = st.sidebar.selectbox("Asset class", ["All", "equity", "crypto"])
ticker = st.sidebar.text_input("Ticker", value="").strip().upper()
asset_class = None if asset_choice == "All" else asset_choice
forecasts_tab, portfolio_tab, research_tab, governance_tab = st.tabs(
    ["Forecasts", "Portfolio & CPCV", "Research", "Governance"]
)
with forecasts_tab:
    rows, err = api("GET", "/api/v1/models/quantile", params=params(ticker=ticker))
    if err:
        show_error(err)
    elif rows:
        frame = pd.DataFrame(rows)
        if asset_class and "ticker" in frame.columns:
            crypto = set(frame["ticker"].str.endswith("-USD"))
            frame = frame[crypto if asset_class == "crypto" else ~crypto]
        if frame.empty:
            st.info("No quantile forecasts match the filters.")
        else:
            st.subheader("Quantile forecasts (q10-q90 band)")
            st.dataframe(frame, use_container_width=True)
            chart_data = frame.copy()
            chart_data["as_of"] = pd.to_datetime(chart_data["as_of"])
            base = alt.Chart(chart_data).encode(x="as_of:T")
            band = base.mark_area(opacity=0.2).encode(y="q10:Q", y2="q90:Q")
            point = base.mark_line(point=True).encode(y="pred_return:Q", color="model:N")
            st.altair_chart(band + point, use_container_width=True)
    else:
        st.info("No quantile forecasts available.")
    bench, err = api("GET", "/api/v1/models/benchmark")
    if err:
        show_error(err)
    elif bench:
        st.subheader("Model benchmark")
        st.dataframe(pd.DataFrame(bench), use_container_width=True)
with portfolio_tab:
    method = st.selectbox("Allocator", ["hrp", "risk_parity", "turnover_penalized"])
    weights, err = api(
        "GET",
        "/api/v1/portfolio/weights",
        params=params(method=method, asset_class=asset_class),
    )
    if err:
        show_error(err)
    elif weights:
        wdf = pd.DataFrame(weights)
        st.subheader(f"Latest {method} weights")
        st.altair_chart(
            alt.Chart(wdf)
            .mark_bar()
            .encode(x="ticker:N", y="weight:Q", color="ticker:N"),
            use_container_width=True,
        )
        st.dataframe(wdf, use_container_width=True)
    else:
        st.info("No portfolio weights available.")
    cpcv, err = api("GET", "/api/v1/quant/cpcv")
    if err:
        show_error(err)
    elif cpcv:
        st.subheader("CPCV / PBO summary")
        st.dataframe(pd.DataFrame(cpcv), use_container_width=True)
    corr, err = api("GET", "/api/v1/market/correlation", params={"freq": "W-FRI"})
    if err:
        show_error(err)
    elif corr:
        st.subheader("Cross-asset correlation (latest W-FRI, 26w)")
        st.dataframe(pd.DataFrame(corr), use_container_width=True)
with research_tab:
    question = st.text_input(
        "Equity filing question",
        value="What did TCS report for revenue and operating margin in Q1 FY2026?",
    )
    if st.button("Ask research agent"):
        payload = {"question": question, "ticker": ticker or "TCS.NS", "max_steps": 4}
        result, err = api("POST", "/api/v1/research/agent", json=payload)
        if err:
            show_error(err)
        elif result:
            st.subheader("Answer")
            st.write(result.get("answer", ""))
            st.caption(f"provenance_hash: {result.get('provenance_hash', '')}")
            if result.get("citations"):
                st.dataframe(pd.DataFrame(result["citations"]), use_container_width=True)
            if result.get("steps"):
                st.dataframe(pd.DataFrame(result["steps"]), use_container_width=True)
with governance_tab:
    health, err = api("GET", "/health")
    if err:
        show_error(err)
    elif health:
        st.subheader("Ledger chain status")
        st.write(
            {
                "ledger_chain_ok": health.get("ledger_chain_ok"),
                "ledger_ready": health.get("ledger_ready"),
                "warehouse_updated_at": health.get("warehouse_updated_at"),
                "kronos_available": health.get("kronos_available"),
            }
        )
    drift, err = api("GET", "/api/v1/governance/drift", params={"alerts_only": "true"})
    if err:
        show_error(err)
    elif drift:
        st.subheader("Drift alerts")
        st.dataframe(pd.DataFrame(drift), use_container_width=True)
    else:
        st.info("No drift alerts.")
    runs, err = api("GET", "/api/v1/experiments", params={"limit": 20})
    if err:
        show_error(err)
    elif runs:
        st.subheader("Experiment runs")
        table = pd.DataFrame(runs)
        st.dataframe(table, use_container_width=True)
    else:
        st.info("No experiment runs recorded.")
