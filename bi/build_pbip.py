# ruff: noqa: E501
"""Generate bi/ArthaQuant.pbip (TMDL semantic model + PBIR 4-page report) from data/bi_marts/*.csv.

Ids are uuid5 so reruns are stable. Open bi/ArthaQuant.pbip in Power BI Desktop.
"""
import csv
import json
import shutil
import uuid
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
BI = ROOT / "bi"
MARTS = ROOT / "data" / "bi_marts"
NAME = "ArthaQuant"
NS = uuid.UUID("a47a9a11-3c1e-4f7e-9d2b-5e8c0a7b6d21")
DATA_FOLDER = str(MARTS)


def tag(*parts):
    return str(uuid.uuid5(NS, "/".join(parts)))


def write(path, text):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text, encoding="utf-8", newline="\n")


def wjson(path, obj):
    write(path, json.dumps(obj, indent=2, ensure_ascii=False) + "\n")


# ---------------------------------------------------------------- model

# column -> (tmdl type, format, M type)
TYPES = {
    "date": ("dateTime", "yyyy-mm-dd", "type date"),
    "year": ("int64", "0", "Int64.Type"), "quarter": ("int64", "0", "Int64.Type"),
    "month": ("int64", "0", "Int64.Type"), "day": ("int64", "0", "Int64.Type"),
    "iso_week": ("int64", "0", "Int64.Type"), "horizon_days": ("int64", "0", "Int64.Type"),
    "seq": ("int64", "0", "Int64.Type"), "regime": ("int64", "0", "Int64.Type"),
    "n_paths": ("int64", "0", "Int64.Type"), "n_samples": ("int64", "0", "Int64.Type"),
    "window": ("int64", "0", "Int64.Type"), "n": ("int64", "0", "Int64.Type"),
    "is_weekend": ("boolean", None, "type logical"), "grounded": ("boolean", None, "type logical"),
    "alert": ("boolean", None, "type logical"),
}
PCT = {"net_return", "sigma_annual", "realized_vol_21d", "pred_return", "pred_rv",
       "val_return_dir_acc", "val_rv_dir_acc", "probability", "weight", "q10", "q50", "q90",
       "coverage_80", "dir_acc", "pbo"}
SCORE = {"faithfulness", "citation_precision", "citation_recall", "numerical_grounding_accuracy",
         "answer_relevance", "val_return_ic", "val_rv_ic", "sharpe_mean", "sharpe_std", "dsr",
         "p_value_raw", "p_value_holm", "p_value_bh", "dm_pvalue", "ic", "corr"}
RMSE = {"val_return_rmse", "val_return_mae", "val_rv_rmse", "val_rv_mae", "rmse", "mae",
        "pinball", "metric_value"}

TABLES = {
    "dim_ticker": "One row per instrument; PORTFOLIO is the equal-weight momentum portfolio",
    "dim_date": "Calendar",
    "fact_backtest_daily": "Walk-forward backtest, ticker x date: position, net return, equity",
    "fact_regimes_vol": "HMM regime and GARCH(1,1) volatility, ticker x date",
    "fact_model_forecasts": "Latest 5-day forecasts and walk-forward validation, ticker x model",
    "fact_rag_evals": "AgentEval RAG cases, config x case",
    "fact_audit_ledger": "KarmaSakshi SHA-256 hash-chained audit events",
    "fact_portfolio_weights": "Long-only HRP, risk parity and turnover-penalized weights",
    "fact_cpcv_summary": "CPCV Sharpe distribution, PBO, DSR and Holm/BH adjusted p-values",
    "fact_quantile_forecasts": "Point and 10/50/90% forecasts by ticker and model (incl. Kronos)",
    "fact_model_benchmark": "Post-cutoff model benchmark: RMSE, MAE, direction, IC, DM p-value",
    "fact_cross_asset_corr": "Trailing 26-week cross-asset correlations (W-FRI)",
    "fact_drift": "Feature PSI/KS and prediction drift checks",
    "fact_experiments": "Insert-only experiment runs joined to audit ledger hashes",
}

_REL_SPECS = [
    ("fact_backtest_daily", [("ticker", "dim_ticker"), ("date", "dim_date")]),
    ("fact_regimes_vol", [("ticker", "dim_ticker"), ("date", "dim_date")]),
    ("fact_model_forecasts", [("ticker", "dim_ticker"), ("date", "dim_date")]),
    ("fact_rag_evals", [("ticker", "dim_ticker"), ("date", "dim_date")]),
    ("fact_audit_ledger", [("date", "dim_date")]),
    ("fact_portfolio_weights", [("ticker", "dim_ticker"), ("date", "dim_date")]),
    ("fact_quantile_forecasts", [("ticker", "dim_ticker"), ("date", "dim_date")]),
    ("fact_cross_asset_corr", [
        ("ticker_a", "dim_ticker"), ("ticker_b", "dim_ticker"), ("date", "dim_date")]),
    ("fact_drift", [("date", "dim_date")]),
]
RELS = [(ft, fc, tt, tc) for ft, spec in _REL_SPECS for fc, tt in spec for tc in [fc]]


def active_tables():
    return [t for t in TABLES if (MARTS / f"{t}.csv").exists()]

# calculated columns: (table, name, dax, type, format)
CALC_COLS = [
    ("fact_backtest_daily", "drawdown", """
VAR peak =
    CALCULATE (
        MAX ( fact_backtest_daily[Equity] ),
        ALLEXCEPT ( fact_backtest_daily, fact_backtest_daily[Ticker] ),
        fact_backtest_daily[Date] <= EARLIER ( fact_backtest_daily[Date] )
    )
RETURN DIVIDE ( fact_backtest_daily[Equity], peak ) - 1""", "double", "0.00%"),
    ("fact_backtest_daily", "trade_event", """
VAR prevDate =
    CALCULATE (
        MAX ( fact_backtest_daily[Date] ),
        ALLEXCEPT ( fact_backtest_daily, fact_backtest_daily[Ticker] ),
        fact_backtest_daily[Date] < EARLIER ( fact_backtest_daily[Date] )
    )
VAR prevPos =
    CALCULATE (
        MAX ( fact_backtest_daily[Position] ),
        ALLEXCEPT ( fact_backtest_daily, fact_backtest_daily[Ticker] ),
        fact_backtest_daily[Date] = prevDate
    )
RETURN IF ( fact_backtest_daily[Position] <> COALESCE ( prevPos, 0 ), 1, 0 )""", "int64", "0"),
    ("fact_audit_ledger", "chain_ok", """
VAR expected =
    IF (
        fact_audit_ledger[Seq] = 1,
        REPT ( "0", 64 ),
        CALCULATE (
            MAX ( fact_audit_ledger[Hash] ),
            FILTER ( ALL ( fact_audit_ledger ), fact_audit_ledger[Seq] = EARLIER ( fact_audit_ledger[Seq] ) - 1 )
        )
    )
RETURN IF ( fact_audit_ledger[Previous Hash] = expected, 1, 0 )""", "int64", "0"),
    ("fact_audit_ledger", "hash_short", "LEFT ( fact_audit_ledger[Hash], 16 )", "string", None),
    ("fact_audit_ledger", "prev_hash_short", "LEFT ( fact_audit_ledger[Previous Hash], 16 )", "string", None),
]

SCOPE = 'IF ( HASONEVALUE ( dim_ticker[Ticker] ), SELECTEDVALUE ( dim_ticker[Ticker] ), "PORTFOLIO" )'

# (folder, name, expression, format)
MEASURES = [
    ("Backtest", "Scope Ticker", SCOPE, None),
    ("Backtest", "Total Return",
     'VAR t = [Scope Ticker]\nVAR d0 = CALCULATE ( MIN ( fact_backtest_daily[Date] ), dim_ticker[Ticker] = t )\n'
     'VAR d1 = CALCULATE ( MAX ( fact_backtest_daily[Date] ), dim_ticker[Ticker] = t )\n'
     'VAR e0 = CALCULATE ( MAX ( fact_backtest_daily[Equity] ), dim_ticker[Ticker] = t, fact_backtest_daily[Date] = d0 )\n'
     'VAR e1 = CALCULATE ( MAX ( fact_backtest_daily[Equity] ), dim_ticker[Ticker] = t, fact_backtest_daily[Date] = d1 )\n'
     'RETURN DIVIDE ( e1, e0 ) - 1', "0.00%"),
    ("Backtest", "Sharpe",
     'VAR t = [Scope Ticker]\nVAR mu = CALCULATE ( AVERAGE ( fact_backtest_daily[Net Return] ), dim_ticker[Ticker] = t )\n'
     'VAR sd = CALCULATE ( STDEV.S ( fact_backtest_daily[Net Return] ), dim_ticker[Ticker] = t )\n'
     'RETURN DIVIDE ( mu, sd ) * SQRT ( 252 )', "0.000"),
    ("Backtest", "Max Drawdown",
     'VAR t = [Scope Ticker]\nRETURN CALCULATE ( MIN ( fact_backtest_daily[Drawdown] ), FILTER ( ALL ( dim_ticker[Ticker] ), dim_ticker[Ticker] = t ) )', "0.00%"),
    ("Backtest", "CVaR (95%)",
     'VAR t = [Scope Ticker]\nVAR q = CALCULATE ( PERCENTILE.INC ( fact_backtest_daily[Net Return], 0.05 ), dim_ticker[Ticker] = t )\n'
     'RETURN CALCULATE ( AVERAGE ( fact_backtest_daily[Net Return] ), dim_ticker[Ticker] = t, fact_backtest_daily[Net Return] <= q )', "0.00%"),
    ("Backtest", "Trades",
     'VAR t = [Scope Ticker]\nRETURN CALCULATE ( SUM ( fact_backtest_daily[Trade Event] ), FILTER ( ALL ( dim_ticker[Ticker] ), dim_ticker[Ticker] = t ) )', "#,##0"),
    ("Backtest", "Tickers",
     'CALCULATE ( DISTINCTCOUNT ( fact_backtest_daily[Ticker] ), dim_ticker[Ticker] <> "PORTFOLIO" )', "#,##0"),
    ("Backtest", "Equity", "MAX ( fact_backtest_daily[Equity] )", "0.00"),
    ("Backtest", "Drawdown",
     'VAR t = [Scope Ticker]\nRETURN CALCULATE ( MIN ( fact_backtest_daily[Drawdown] ), FILTER ( ALL ( dim_ticker[Ticker] ), dim_ticker[Ticker] = t ) )', "0.00%"),
    ("Backtest", "Ticker Total Return", "[Total Return]", "0.00%"),
    ("Backtest", "Ticker Sharpe", "[Sharpe]", "0.000"),
    ("Backtest", "Ticker Max Drawdown", "[Max Drawdown]", "0.00%"),
    ("Backtest", "Ticker CVaR 95%", "[CVaR (95%)]", "0.00%"),
    ("Backtest", "Ticker Trades", "[Trades]", "#,##0"),
    ("Regimes", "Bull Days", 'CALCULATE ( COUNTROWS ( fact_regimes_vol ), fact_regimes_vol[Regime] = "Bull" )', "#,##0"),
    ("Regimes", "Sideways Days", 'CALCULATE ( COUNTROWS ( fact_regimes_vol ), fact_regimes_vol[Regime] = "Sideways" )', "#,##0"),
    ("Regimes", "Stress Days", 'CALCULATE ( COUNTROWS ( fact_regimes_vol ), fact_regimes_vol[Regime] = "Stress" )', "#,##0"),
    ("Regimes", "Regime Days", "COUNTROWS ( fact_regimes_vol )", "#,##0"),
    ("Regimes", "Latest GARCH Vol",
     'AVERAGEX ( VALUES ( fact_regimes_vol[Ticker] ), VAR ld = CALCULATE ( MAX ( fact_regimes_vol[Date] ) ) '
     'RETURN CALCULATE ( AVERAGE ( fact_regimes_vol[GARCH Vol] ), fact_regimes_vol[Date] = ld ) )', "0.00%"),
    ("Regimes", "GARCH Vol", "AVERAGE ( fact_regimes_vol[GARCH Vol] )", "0.00%"),
    ("Regimes", "Realized Vol", "AVERAGE ( fact_regimes_vol[Realized Vol] )", "0.00%"),
    ("Models", "PatchTST RMSE", 'CALCULATE ( AVERAGE ( fact_model_forecasts[5-Day RMSE] ), fact_model_forecasts[Model] = "patchtst" )', "0.0000"),
    ("Models", "Naive RMSE", 'CALCULATE ( AVERAGE ( fact_model_forecasts[5-Day RMSE] ), fact_model_forecasts[Model] = "naive" )', "0.0000"),
    ("Models", "Ridge RMSE", 'CALCULATE ( AVERAGE ( fact_model_forecasts[5-Day RMSE] ), fact_model_forecasts[Model] = "ridge" )', "0.0000"),
    ("Models", "Lift vs Naive", "1 - DIVIDE ( [PatchTST RMSE], [Naive RMSE] )", "0.00%"),
    ("Models", "Lift vs Ridge", "1 - DIVIDE ( [PatchTST RMSE], [Ridge RMSE] )", "0.00%"),
    ("Models", "5-Day RMSE", "AVERAGE ( fact_model_forecasts[5-Day RMSE] )", "0.0000"),
    ("Models", "5-Day MAE", "AVERAGE ( fact_model_forecasts[5-Day MAE] )", "0.0000"),
    ("Governance", "Faithfulness", 'CALCULATE ( AVERAGE ( fact_rag_evals[Faithfulness] ), KEEPFILTERS ( fact_rag_evals[Config] = "hybrid-strict-v1" ) )', "0.000"),
    ("Governance", "Numeric Accuracy", 'CALCULATE ( AVERAGE ( fact_rag_evals[Numeric Accuracy] ), KEEPFILTERS ( fact_rag_evals[Config] = "hybrid-strict-v1" ) )', "0.000"),
    ("Governance", "Citation Precision", 'CALCULATE ( AVERAGE ( fact_rag_evals[Citation Precision] ), KEEPFILTERS ( fact_rag_evals[Config] = "hybrid-strict-v1" ) )', "0.000"),
    ("Governance", "Avg Faithfulness", "AVERAGE ( fact_rag_evals[Faithfulness] )", "0.000"),
    ("Governance", "Avg Citation Precision", "AVERAGE ( fact_rag_evals[Citation Precision] )", "0.000"),
    ("Governance", "Avg Citation Recall", "AVERAGE ( fact_rag_evals[Citation Recall] )", "0.000"),
    ("Governance", "Avg Numerical Grounding", "AVERAGE ( fact_rag_evals[Numeric Accuracy] )", "0.000"),
    ("Governance", "Avg Answer Relevance", "AVERAGE ( fact_rag_evals[Answer Relevance] )", "0.000"),
    ("Governance", "Audit Events", "COUNTROWS ( fact_audit_ledger )", "#,##0"),
    ("Governance", "Hash Chain",
     'IF ( COUNTROWS ( fact_audit_ledger ) > 0 && MIN ( fact_audit_ledger[Chain OK] ) = 1, "Valid", "Broken" )', None),
]



LABELS = {'date': 'Date', 'year': 'Year', 'quarter': 'Quarter', 'month': 'Month', 'month_name': 'Month Name', 'day': 'Day', 'day_of_week': 'Weekday', 'iso_week': 'ISO Week', 'is_weekend': 'Weekend', 'ticker': 'Ticker', 'company_name': 'Company', 'sector': 'Sector', 'currency': 'Currency', 'exchange': 'Exchange', 'asset_class': 'Asset Class', 'position': 'Position', 'net_return': 'Net Return', 'equity': 'Equity', 'drawdown': 'Drawdown', 'trade_event': 'Trade Event', 'regime': 'Regime Code', 'regime_name': 'Regime', 'probability': 'Probability', 'sigma_annual': 'GARCH Vol', 'realized_vol_21d': 'Realized Vol', 'horizon_days': 'Horizon Days', 'model': 'Model', 'pred_return': 'Predicted 5D Return', 'pred_rv': 'Predicted RV', 'val_return_rmse': '5-Day RMSE', 'val_return_mae': '5-Day MAE', 'val_return_dir_acc': 'Directional Accuracy', 'val_return_ic': 'IC', 'val_rv_rmse': 'RV RMSE', 'val_rv_mae': 'RV MAE', 'val_rv_dir_acc': 'RV Directional Accuracy', 'val_rv_ic': 'RV IC', 'config': 'Config', 'case_id': 'Eval Case', 'grounded': 'Grounded', 'faithfulness': 'Faithfulness', 'citation_precision': 'Citation Precision', 'citation_recall': 'Citation Recall', 'numerical_grounding_accuracy': 'Numeric Accuracy', 'answer_relevance': 'Answer Relevance', 'seq': 'Seq', 'timestamp': 'Timestamp', 'actor': 'Actor', 'action': 'Action', 'payload': 'Payload', 'prev_hash': 'Previous Hash', 'hash': 'Hash', 'chain_ok': 'Chain OK', 'hash_short': 'Hash (short)', 'prev_hash_short': 'Previous Hash (short)', 'method': 'Method', 'weight': 'Weight', 'strategy': 'Strategy', 'n_paths': 'OOS Paths', 'sharpe_mean': 'Sharpe Mean', 'sharpe_std': 'Sharpe Std', 'dsr': 'DSR', 'pbo': 'PBO', 'p_value_raw': 'p-value (raw)', 'p_value_holm': 'p-value (Holm)', 'p_value_bh': 'p-value (BH)', 'q10': 'Q10', 'q50': 'Q50', 'q90': 'Q90', 'n_samples': 'Samples', 'n': 'N', 'rmse': 'RMSE', 'mae': 'MAE', 'dir_acc': 'Directional Accuracy', 'ic': 'Rank IC', 'coverage_80': 'Coverage 80%', 'pinball': 'Pinball Loss', 'dm_pvalue': 'DM p-value', 'window_start': 'Window Start', 'window_end': 'Window End', 'ticker_a': 'Ticker A', 'ticker_b': 'Ticker B', 'freq': 'Frequency', 'window': 'Window', 'corr': 'Correlation', 'feature': 'Feature', 'metric': 'Metric', 'value': 'Value', 'threshold': 'Threshold', 'alert': 'Alert', 'run_id': 'Run ID', 'created_at': 'Created At', 'kind': 'Kind', 'feature_version': 'Feature Version', 'git_sha': 'Git SHA', 'data_sha256': 'Data SHA256', 'ledger_hash': 'Ledger Hash', 'metric_name': 'Metric Name', 'metric_value': 'Metric Value'}


def label(table, c):
    if table == "fact_model_forecasts" and c == "date":
        return "Forecast Date"
    return LABELS.get(c, c)


def q(name):
    return "'" + name + "'" if " " in name or "(" in name else name


def headers(table):
    with open(MARTS / f"{table}.csv", encoding="utf-8-sig", newline="") as f:
        return next(csv.reader(f))


def col_type(c, sample_numeric):
    if c in TYPES:
        return TYPES[c]
    if sample_numeric:
        fmt = "0.00%" if c in PCT else "0.000" if c in SCORE else "0.0000" if c in RMSE else "0.00" if c == "equity" else "#,##0.00"
        return "double", fmt, "type number"
    return "string", None, "type text"


def numeric_cols(table):
    with open(MARTS / f"{table}.csv", encoding="utf-8-sig", newline="") as f:
        rows = list(csv.DictReader(f))
    if not rows:
        return set()
    out = set()
    for c in rows[0]:
        try:
            [float(r[c]) for r in rows if r[c] != ""]
            out.add(c)
        except ValueError:
            pass
    return out


def block(expr):
    lines = expr.strip("\n").split("\n")
    return lines[0] if len(lines) == 1 else "\n" + "\n".join("\t\t\t" + line for line in lines)


def tmdl_table(name):
    nums = numeric_cols(name)
    lines = [f"/// {TABLES[name]}", f"table {name}", f"\tlineageTag: {tag('t', name)}"]
    if name == "dim_date":
        lines.append("\tdataCategory: Time")
    lines.append("")
    typed = []
    for c in headers(name):
        dt, fmt, mtype = col_type(c, c in nums and c not in TYPES)
        lines += [f"\tcolumn {q(label(name, c))}", f"\t\tdataType: {dt}"]
        if fmt:
            lines.append(f"\t\tformatString: {fmt}")
        if (name, c) in {("dim_date", "date"), ("dim_ticker", "ticker")}:
            lines.append("\t\tisKey")
        if c == "date":
            lines.append("\t\tformatString: yyyy-mm-dd") if not fmt else None
        lines += [f"\t\tlineageTag: {tag('c', name, c)}", "\t\tsummarizeBy: none", f"\t\tsourceColumn: {c}"]
        if (name, c) == ("dim_date", "month_name"):
            lines.append("\t\tsortByColumn: Month")
        lines += ["", "\t\tannotation SummarizationSetBy = Automatic", ""]
        if dt == "dateTime":
            lines[-1:-1] = ["\t\tannotation UnderlyingDateTimeDataType = Date", ""]
        typed.append(f'{{"{c}", {mtype}}}')
    for t, c, expr, dt, fmt in CALC_COLS:
        if t != name:
            continue
        lines += [f"\tcolumn {q(label(name, c))} = {block(expr)}", f"\t\tdataType: {dt}"]
        if fmt:
            lines.append(f"\t\tformatString: {fmt}")
        lines += [f"\t\tlineageTag: {tag('c', name, c)}", "\t\tsummarizeBy: none", "", "\t\tannotation SummarizationSetBy = Automatic", ""]
    lines += [f"\tpartition {name} = m", "\t\tmode: import", "\t\tsource =", "\t\t\t\tlet",
              f'\t\t\t\t    Source = Csv.Document ( File.Contents ( DataFolder & "\\{name}.csv" ), [Delimiter = ",", Encoding = 65001, QuoteStyle = QuoteStyle.Csv] ),',
              "\t\t\t\t    Headers = Table.PromoteHeaders ( Source, [PromoteAllScalars = true] ),",
              f"\t\t\t\t    Typed = Table.TransformColumnTypes ( Headers, {{{', '.join(typed)}}}, \"en-US\" )",
              "\t\t\t\tin", "\t\t\t\t    Typed", ""]
    return "\n".join(lines)


def tmdl_measures():
    lines = ["table _Measures", f"\tlineageTag: {tag('t', '_Measures')}", ""]
    for folder, name, expr, fmt in MEASURES:
        lines.append(f"\tmeasure '{name}' = {block(expr)}")
        if fmt:
            lines.append(f"\t\tformatString: {fmt}")
        lines += [f"\t\tdisplayFolder: {folder}", f"\t\tlineageTag: {tag('m', name)}", ""]
    lines += ["\tcolumn Value", "\t\tdataType: string", "\t\tisHidden", f"\t\tlineageTag: {tag('c', '_Measures', 'Value')}",
              "\t\tsummarizeBy: none", "\t\tisNameInferred", "\t\tsourceColumn: [Value]", "",
              "\t\tannotation SummarizationSetBy = Automatic", "",
              "\tpartition _Measures = calculated", "\t\tmode: import", '\t\tsource = ROW ( "Value", BLANK () )', ""]
    return "\n".join(lines)


def build_model():
    sm = BI / f"{NAME}.SemanticModel"
    d = sm / "definition"
    if d.exists():
        shutil.rmtree(d)
    wjson(sm / ".platform", {
        "$schema": "https://developer.microsoft.com/json-schemas/fabric/gitIntegration/platformProperties/2.0.0/schema.json",
        "metadata": {"type": "SemanticModel", "displayName": "ArthaQuant Research Dashboard"},
        "config": {"version": "2.0", "logicalId": tag("sm")}})
    wjson(sm / "definition.pbism", {
        "$schema": "https://developer.microsoft.com/json-schemas/fabric/item/semanticModel/definitionProperties/1.0.0/schema.json",
        "version": "4.2", "settings": {}})
    write(d / "database.tmdl", "database\n\tcompatibilityLevel: 1601\n")
    folder = DATA_FOLDER.replace("\\", "\\\\")
    write(d / "expressions.tmdl",
          "/// Full path to the repo's data\\\\bi_marts folder\n"
          f'expression DataFolder = "{folder}" meta [IsParameterQuery = true, Type = "Text", IsParameterQueryRequired = true]\n'
          f"\tlineageTag: {tag('e', 'DataFolder')}\n\n\tannotation PBI_ResultType = Text\n")
    tables = active_tables()
    active = set(tables)
    order = tables + ["_Measures"]
    write(d / "model.tmdl",
          "model Model\n\tculture: en-US\n\tdefaultPowerBIDataSourceVersion: powerBI_V3\n\tdiscourageImplicitMeasures\n\tsourceQueryCulture: en-US\n\n"
          f"annotation PBI_QueryOrder = {json.dumps(['DataFolder'] + order)}\n\n"
          "annotation __PBI_TimeIntelligenceEnabled = 0\n\n"
          + "".join(f"ref table {t}\n" for t in order))
    write(d / "relationships.tmdl", "\n".join(
        f"relationship {tag('r', ft, fc, tt)}\n\tfromColumn: {ft}.{q(label(ft, fc))}\n\ttoColumn: {tt}.{q(label(tt, tc))}\n"
        for ft, fc, tt, tc in RELS if ft in active and tt in active))
    for t in tables:
        write(d / "tables" / f"{t}.tmdl", tmdl_table(t))
    write(d / "tables" / "_Measures.tmdl", tmdl_measures())


# ---------------------------------------------------------------- report

def lit(v):
    return {"expr": {"Literal": {"Value": v}}}


def solid(c):
    return {"solid": {"color": c}}


DISPLAY = {
    "Ticker Total Return": "Total Return",
    "Ticker Sharpe": "Sharpe",
    "Ticker Max Drawdown": "Max Drawdown",
    "Ticker CVaR 95%": "CVaR (95%)",
    "Ticker Trades": "Trades",
    "Avg Faithfulness": "Faithfulness",
    "Avg Citation Precision": "Citation Precision",
    "Avg Citation Recall": "Citation Recall",
    "Avg Numerical Grounding": "Numeric Accuracy",
    "Avg Answer Relevance": "Answer Relevance",
    "Previous Hash (short)": "Previous Hash",
    "Hash (short)": "Hash",
}


def field(ref):
    if ref.startswith("["):
        m = ref[1:-1]
        out = {"field": {"Measure": {"Expression": {"SourceRef": {"Entity": "_Measures"}}, "Property": m}},
               "queryRef": f"_Measures.{m}", "nativeQueryRef": m}
        if m in DISPLAY:
            out["displayName"] = DISPLAY[m]
        return out
    t, c = ref.split(".", 1)
    out = {"field": {"Column": {"Expression": {"SourceRef": {"Entity": t}}, "Property": c}},
           "queryRef": ref, "nativeQueryRef": c}
    if c in DISPLAY:
        out["displayName"] = DISPLAY[c]
    return out


def cat_filter(name, ref, values):
    t, c = ref.split(".", 1)
    return {"name": name, "field": field(ref)["field"], "type": "Categorical", "filter": {
        "Version": 2, "From": [{"Name": "t", "Entity": t, "Type": 0}],
        "Where": [{"Condition": {"In": {
            "Expressions": [{"Column": {"Expression": {"SourceRef": {"Source": "t"}}, "Property": c}}],
            "Values": [[{"Literal": {"Value": f"'{v}'"}}] for v in values]}}}]}}


TXT, MUTED, CARD, PAGE, LINE, ACCENT = "#111827", "#374151", "#FFFFFF", "#FFFFFF", "#E2E8F0", "#1D4ED8"
THEME_FILE = "arthaquant-light.json"
THEME = {
    "name": "ArthaQuant Light",
    "dataColors": ["#1D4ED8", "#0F766E", "#B45309", "#DC2626", "#4338CA", "#0369A1", "#4D7C0F", "#BE185D"],
    "background": CARD, "foreground": TXT, "tableAccent": ACCENT,
    "good": "#0F766E", "neutral": "#B45309", "bad": "#DC2626",
    "textClasses": {"title": {"fontFace": "Segoe UI Semibold", "fontSize": 12, "color": TXT},
                    "label": {"fontFace": "Segoe UI", "fontSize": 10, "color": MUTED},
                    "callout": {"fontFace": "Segoe UI Semibold", "fontSize": 26, "color": ACCENT},
                    "header": {"fontFace": "Segoe UI Semibold", "fontSize": 12, "color": TXT}},
    "visualStyles": {
        "*": {"*": {
            "background": [{"show": True, "color": solid(CARD), "transparency": 0}],
            "border": [{"show": True, "color": solid(LINE), "radius": 8}],
            "title": [{"fontColor": solid(TXT), "fontFamily": "Segoe UI Semibold", "fontSize": 12}],
            "categoryAxis": [{"labelColor": solid(MUTED), "titleColor": solid(MUTED), "gridlineColor": solid(LINE)}],
            "valueAxis": [{"labelColor": solid(MUTED), "titleColor": solid(MUTED), "gridlineColor": solid(LINE)}],
            "legend": [{"labelColor": solid(TXT)}],
            "labels": [{"color": solid(TXT)}],
        }},
        "page": {"*": {"background": [{"color": solid(PAGE), "transparency": 0}],
                      "outspace": [{"color": solid(PAGE), "transparency": 0}]}},
        "card": {"*": {"labels": [{"color": solid(ACCENT), "fontSize": 28}],
                      "categoryLabels": [{"show": True, "color": solid(MUTED), "fontSize": 11}]}},
        "slicer": {"*": {"items": [{"fontColor": solid(TXT), "background": solid(CARD)}],
                        "header": [{"fontColor": solid(TXT)}]}},
        "tableEx": {"*": {"columnHeaders": [{"fontColor": solid(ACCENT), "backColor": solid(PAGE), "fontSize": 11}],
                         "values": [{"fontColorPrimary": solid(TXT), "backColorPrimary": solid(CARD), "fontSize": 11,
                                     "fontColorSecondary": solid(TXT), "backColorSecondary": solid("#F8FAFC")}],
                         "total": [{"fontColor": solid(TXT), "backColor": solid(PAGE)}],
                         "grid": [{"gridHorizontalColor": solid(LINE), "outlineColor": solid(LINE)}]}},
    },
}

VC = "https://developer.microsoft.com/json-schemas/fabric/item/report/definition/visualContainer/2.4.0/schema.json"


def container(title):
    if title is None:
        return {"title": [{"properties": {"show": lit("false")}}]}
    return {"title": [{"properties": {"show": lit("true"), "text": lit(f"'{title}'"),
                                     "fontSize": lit("12D"), "fontFamily": lit("'Segoe UI Semibold'"),
                                     "fontColor": {"solid": {"color": lit(f"'{TXT}'")}}}}]}


class Page:
    def __init__(self, name, display, subtitle):
        self.name, self.display, self.subtitle, self.visuals = name, display, subtitle, []

    def add(self, vtype, title, x, y, w, h, roles, sort=None, objects=None, filters=None):
        n = len(self.visuals) + 1
        v = {"visualType": vtype,
             "query": {"queryState": {role: {"projections": [field(f) for f in fs]} for role, fs in roles.items()}},
             "drillFilterOtherVisuals": True,
             "visualContainerObjects": container(title)}
        if sort:
            v["query"]["sortDefinition"] = {"sort": [{"field": field(sort[0])["field"], "direction": sort[1]}], "isDefaultSort": True}
        if vtype == "tableEx":
            objects = dict(objects or {})
            objects["total"] = [{"properties": {"totals": lit("false")}}]
        if objects:
            v["objects"] = objects
        self.visuals.append((f"{self.name}_v{n:02d}", x, y, w, h, v, filters))

    def slicer(self, title, x, y, w, h, col):
        self.add("slicer", title, x, y, w, h, {"Values": [col]}, objects={"data": [{"properties": {"mode": lit("'Dropdown'")}}]})

    def cards(self, measures, y, h=120, x0=20, gap=14, width=1880):
        w = (width - gap * (len(measures) - 1)) / len(measures)
        for i, m in enumerate(measures):
            self.add("card", None, round(x0 + i * (w + gap)), y, round(w), h, {"Values": [f"[{m}]"]})


def pages():
    out = []
    legend_top = {"legend": [{"properties": {"position": lit("'Top'")}}]}

    p = Page("p01_overview", "Portfolio & Backtest", "ArthaQuant — Portfolio & Research Dashboard · walk-forward backtest, net of 10 bps cost and 5 bps slippage · cards show the portfolio unless a ticker is selected")
    p.slicer("Ticker", 1420, 12, 230, 64, "dim_ticker.Ticker")
    p.slicer("Year", 1664, 12, 236, 64, "dim_date.Year")
    p.cards(["Total Return", "Sharpe", "Max Drawdown", "CVaR (95%)", "Trades", "Tickers"], y=92)
    p.add("lineChart", "Equity curve by ticker", 20, 228, 1160, 400,
          {"Category": ["dim_date.Date"], "Y": ["[Equity]"], "Series": ["dim_ticker.Ticker"]}, objects=legend_top)
    p.add("areaChart", "Drawdown", 1194, 228, 706, 400,
          {"Category": ["dim_date.Date"], "Y": ["[Drawdown]"]})
    p.add("tableEx", "Performance by ticker", 20, 642, 1880, 418,
          {"Values": ["dim_ticker.Ticker", "dim_ticker.Company", "dim_ticker.Exchange", "[Ticker Total Return]",
                      "[Ticker Sharpe]", "[Ticker Max Drawdown]", "[Ticker CVaR 95%]", "[Ticker Trades]"]},
          sort=("[Ticker Total Return]", "Descending"))
    out.append(p)

    p = Page("p02_regimes", "Regimes & Volatility", "Three-state HMM regimes (Bull, Sideways, Stress) and GARCH(1,1) volatility against 21-day realized volatility")
    p.slicer("Ticker", 1664, 12, 236, 64, "dim_ticker.Ticker")
    p.cards(["Bull Days", "Sideways Days", "Stress Days", "Latest GARCH Vol"], y=92)
    p.add("clusteredBarChart", "Regime days by ticker", 20, 228, 760, 832,
          {"Category": ["dim_ticker.Ticker"], "Series": ["fact_regimes_vol.Regime"], "Y": ["[Regime Days]"]}, objects=legend_top)
    p.add("lineChart", "GARCH volatility vs realized volatility", 794, 228, 1106, 500,
          {"Category": ["dim_date.Date"], "Y": ["[GARCH Vol]", "[Realized Vol]"]}, objects=legend_top)
    p.add("donutChart", "Regime mix", 794, 742, 1106, 318,
          {"Category": ["fact_regimes_vol.Regime"], "Y": ["[Regime Days]"]})
    out.append(p)

    p = Page("p03_models", "Return Forecasts", "Five-day forward return · walk-forward validation · lift is the RMSE reduction of PatchTST against each baseline")
    p.slicer("Ticker", 1664, 12, 236, 64, "dim_ticker.Ticker")
    p.cards(["PatchTST RMSE", "Naive RMSE", "Ridge RMSE", "Lift vs Naive", "Lift vs Ridge"], y=92)
    p.add("clusteredColumnChart", "5-day RMSE by ticker and model", 20, 228, 930, 410,
          {"Category": ["dim_ticker.Ticker"], "Series": ["fact_model_forecasts.Model"], "Y": ["[5-Day RMSE]"]}, objects=legend_top)
    p.add("clusteredColumnChart", "5-day MAE by ticker and model", 964, 228, 936, 410,
          {"Category": ["dim_ticker.Ticker"], "Series": ["fact_model_forecasts.Model"], "Y": ["[5-Day MAE]"]}, objects=legend_top)
    p.add("tableEx", "Latest PatchTST forecast", 20, 652, 1880, 408,
          {"Values": ["fact_model_forecasts.Ticker", "fact_model_forecasts.Forecast Date", "fact_model_forecasts.Predicted 5D Return",
                      "fact_model_forecasts.5-Day RMSE", "fact_model_forecasts.5-Day MAE",
                      "fact_model_forecasts.Directional Accuracy", "fact_model_forecasts.IC"]},
          sort=("fact_model_forecasts.Ticker", "Ascending"),
          filters=[cat_filter("f_patchtst", "fact_model_forecasts.Model", ["patchtst"])])
    out.append(p)

    p = Page("p04_governance", "Filing QA & Audit", "Answer checks on filing questions · cards use the hybrid-strict-v1 config · hash-chained audit log")
    p.slicer("Ticker", 1664, 12, 236, 64, "dim_ticker.Ticker")
    p.cards(["Faithfulness", "Numeric Accuracy", "Citation Precision", "Audit Events", "Hash Chain"], y=92)
    p.add("clusteredColumnChart", "Scores by retrieval config", 20, 228, 760, 832,
          {"Category": ["fact_rag_evals.Config"],
           "Y": ["[Avg Faithfulness]", "[Avg Citation Precision]", "[Avg Citation Recall]", "[Avg Numerical Grounding]", "[Avg Answer Relevance]"]}, objects=legend_top)
    p.add("tableEx", "Scores by eval case", 794, 228, 1106, 500,
          {"Values": ["fact_rag_evals.Config", "fact_rag_evals.Eval Case", "fact_rag_evals.Faithfulness",
                      "fact_rag_evals.Citation Precision", "fact_rag_evals.Citation Recall",
                      "fact_rag_evals.Numeric Accuracy", "fact_rag_evals.Answer Relevance"]},
          sort=("fact_rag_evals.Eval Case", "Ascending"))
    p.add("tableEx", "Audit log", 794, 742, 1106, 318,
          {"Values": ["fact_audit_ledger.Seq", "fact_audit_ledger.Timestamp", "fact_audit_ledger.Actor", "fact_audit_ledger.Action",
                      "fact_audit_ledger.Previous Hash (short)", "fact_audit_ledger.Hash (short)", "fact_audit_ledger.Chain OK"]},
          sort=("fact_audit_ledger.Seq", "Ascending"))
    out.append(p)
    return out


def build_report():
    rp = BI / f"{NAME}.Report"
    d = rp / "definition"
    wjson(rp / ".platform", {
        "$schema": "https://developer.microsoft.com/json-schemas/fabric/gitIntegration/platformProperties/2.0.0/schema.json",
        "metadata": {"type": "Report", "displayName": "ArthaQuant Research Dashboard"},
        "config": {"version": "2.0", "logicalId": tag("report")}})
    wjson(rp / "definition.pbir", {
        "$schema": "https://developer.microsoft.com/json-schemas/fabric/item/report/definitionProperties/2.0.0/schema.json",
        "version": "4.0", "datasetReference": {"byPath": {"path": f"../{NAME}.SemanticModel"}}})
    wjson(rp / "StaticResources" / "RegisteredResources" / THEME_FILE, THEME)
    wjson(d / "version.json", {
        "$schema": "https://developer.microsoft.com/json-schemas/fabric/item/report/definition/versionMetadata/1.0.0/schema.json",
        "version": "2.0.0"})
    wjson(d / "report.json", {
        "$schema": "https://developer.microsoft.com/json-schemas/fabric/item/report/definition/report/1.2.0/schema.json",
        "layoutOptimization": "None",
        "themeCollection": {"customTheme": {"name": THEME_FILE, "reportVersionAtImport": "5.55", "type": "RegisteredResources"}},
        "resourcePackages": [{"name": "RegisteredResources", "type": "RegisteredResources",
                              "items": [{"name": THEME_FILE, "path": THEME_FILE, "type": "CustomTheme"}]}],
        "settings": {"useStylableVisualContainerHeader": True, "exportDataMode": "AllowSummarized",
                     "defaultDrillFilterOtherVisuals": True}})
    if (d / "pages").exists():
        shutil.rmtree(d / "pages")
    ps = pages()
    wjson(d / "pages" / "pages.json", {
        "$schema": "https://developer.microsoft.com/json-schemas/fabric/item/report/definition/pagesMetadata/1.0.0/schema.json",
        "pageOrder": [p.name for p in ps], "activePageName": ps[0].name})
    for p in ps:
        pd = d / "pages" / p.name
        wjson(pd / "page.json", {
            "$schema": "https://developer.microsoft.com/json-schemas/fabric/item/report/definition/page/1.3.0/schema.json",
            "name": p.name, "displayName": p.display, "displayOption": "FitToPage", "height": 1080, "width": 1920,
            "filterConfig": {"filters": [cat_filter("f_page_equity", "dim_ticker.Asset Class", ["equity"])]}})
        wjson(pd / "visuals" / f"{p.name}_title" / "visual.json", {
            "$schema": VC, "name": f"{p.name}_title",
            "position": {"x": 20, "y": 8, "z": 0, "width": 1380, "height": 72, "tabOrder": 0},
            "visual": {"visualType": "textbox", "objects": {"general": [{"properties": {"paragraphs": [
                {"textRuns": [{"value": p.display, "textStyle": {"fontFamily": "Segoe UI Semibold", "fontSize": "20pt", "color": "#111827"}}]},
                {"textRuns": [{"value": p.subtitle, "textStyle": {"fontSize": "10pt", "color": MUTED}}]}]}}]},
                "visualContainerObjects": {"background": [{"properties": {"show": lit("false")}}],
                                           "border": [{"properties": {"show": lit("false")}}]}}})
        for i, (vname, x, y, w, h, v, filters) in enumerate(p.visuals, 1):
            obj = {"$schema": VC, "name": vname,
                   "position": {"x": x, "y": y, "z": i * 1000, "width": w, "height": h, "tabOrder": i * 1000},
                   "visual": v}
            if filters:
                obj["filterConfig"] = {"filters": filters}
            wjson(pd / "visuals" / vname / "visual.json", obj)


def main():
    build_model()
    build_report()
    wjson(BI / f"{NAME}.pbip", {
        "$schema": "https://developer.microsoft.com/json-schemas/fabric/pbip/pbipProperties/1.0.0/schema.json",
        "version": "1.0", "artifacts": [{"report": {"path": f"{NAME}.Report"}}],
        "settings": {"enableAutoRecovery": True}})
    write(BI / ".gitignore", "**/.pbi/localSettings.json\n**/.pbi/cache.abf\n")
    print("wrote", BI)


if __name__ == "__main__":
    main()
