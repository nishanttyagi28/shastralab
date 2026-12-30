-- ShastraLab v4 append-only bi-temporal PIT store (data/pit.duckdb)

CREATE TABLE IF NOT EXISTS ingest_log (
  ingest_id VARCHAR PRIMARY KEY, source VARCHAR NOT NULL, started_at TIMESTAMPTZ NOT NULL,
  finished_at TIMESTAMPTZ, n_rows BIGINT, payload_sha256 VARCHAR NOT NULL);

-- Raw, UNADJUSTED bars. Never store yfinance Adj Close.
CREATE TABLE IF NOT EXISTS pit_bars (
  ticker VARCHAR NOT NULL, session_date DATE NOT NULL,
  event_time TIMESTAMPTZ NOT NULL,
  known_at TIMESTAMPTZ NOT NULL,
  open DOUBLE, high DOUBLE, low DOUBLE, close DOUBLE NOT NULL, volume DOUBLE,
  open_known_at TIMESTAMPTZ NOT NULL,
  source VARCHAR NOT NULL, pit_quality VARCHAR NOT NULL CHECK (pit_quality IN ('exact','vintage','lagged_proxy')),
  ingest_id VARCHAR NOT NULL, PRIMARY KEY (ticker, event_time, known_at));

CREATE TABLE IF NOT EXISTS pit_actions (
  ticker VARCHAR NOT NULL, ex_date DATE NOT NULL, kind VARCHAR NOT NULL CHECK (kind IN ('split','dividend')),
  value DOUBLE NOT NULL, known_at TIMESTAMPTZ NOT NULL, source VARCHAR NOT NULL,
  pit_quality VARCHAR NOT NULL, ingest_id VARCHAR NOT NULL, PRIMARY KEY (ticker, ex_date, kind, known_at));

CREATE TABLE IF NOT EXISTS pit_fund (
  ticker VARCHAR NOT NULL, cik VARCHAR NOT NULL, concept VARCHAR NOT NULL, unit VARCHAR NOT NULL,
  period_start DATE, period_end DATE NOT NULL, fp VARCHAR, form VARCHAR NOT NULL, accession VARCHAR NOT NULL,
  value DOUBLE NOT NULL, event_time TIMESTAMPTZ NOT NULL,
  known_at TIMESTAMPTZ NOT NULL,
  pit_quality VARCHAR NOT NULL, ingest_id VARCHAR NOT NULL,
  PRIMARY KEY (cik, concept, unit, period_end, accession));

CREATE TABLE IF NOT EXISTS pit_macro (
  series VARCHAR NOT NULL, obs_date DATE NOT NULL, value DOUBLE,
  event_time TIMESTAMPTZ NOT NULL, known_at TIMESTAMPTZ NOT NULL,
  source VARCHAR NOT NULL, pit_quality VARCHAR NOT NULL, ingest_id VARCHAR NOT NULL,
  PRIMARY KEY (series, obs_date, known_at));

CREATE TABLE IF NOT EXISTS pit_docs (
  chunk_id VARCHAR PRIMARY KEY, ticker VARCHAR NOT NULL, accession VARCHAR, section VARCHAR,
  url VARCHAR NOT NULL, text VARCHAR NOT NULL, text_sha256 VARCHAR NOT NULL,
  event_time TIMESTAMPTZ NOT NULL, known_at TIMESTAMPTZ NOT NULL,
  pit_quality VARCHAR NOT NULL, ingest_id VARCHAR NOT NULL);

CREATE TABLE IF NOT EXISTS pit_universe (
  ticker VARCHAR NOT NULL, added_known_at TIMESTAMPTZ NOT NULL, removed_known_at TIMESTAMPTZ,
  reason VARCHAR NOT NULL, PRIMARY KEY (ticker, added_known_at));

CREATE TABLE IF NOT EXISTS pit_artifacts (
  artifact_id VARCHAR PRIMARY KEY, kind VARCHAR NOT NULL, trained_through TIMESTAMPTZ NOT NULL,
  params_sha256 VARCHAR NOT NULL, path VARCHAR NOT NULL, known_at TIMESTAMPTZ NOT NULL);
