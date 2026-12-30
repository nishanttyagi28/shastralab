from pathlib import Path
from typing import Any

import pandas as pd
import pytest

from shastralab.governance.experiments import (
    frame_sha256,
    get_run,
    list_runs,
    log_run,
)
from shastralab.governance.ledger import AuditLedger
from shastralab.schemas import ExperimentRun


def _log(path: Path, kind: str = "model_eval", **overrides: Any) -> ExperimentRun:
    kwargs: dict[str, Any] = {
        "feature_version": "v1",
        "data_sha256": "a" * 64,
        "path": path,
    }
    kwargs.update(overrides)
    metrics = kwargs.pop("metrics", {"rmse": 0.1, "ic": 0.2})
    params = kwargs.pop("params", {"epochs": 2, "tickers": ["AAPL"]})
    return log_run(kind, params, metrics, **kwargs)


def test_log_run_get_run_roundtrip(tmp_path: Path) -> None:
    path = tmp_path / "experiments.sqlite"
    run = _log(path)
    loaded = get_run(run.run_id, path=path)
    assert loaded == run


def test_log_run_with_ledger_links_hash(tmp_path: Path) -> None:
    path = tmp_path / "experiments.sqlite"
    ledger = AuditLedger(tmp_path / "ledger.sqlite")
    run = _log(path, ledger=ledger)
    events = ledger.events()
    assert run.ledger_hash == events[-1].hash
    assert events[-1].action == "experiment_logged"
    assert ledger.verify_chain() is True


def test_non_finite_metric_stored_as_null(tmp_path: Path) -> None:
    path = tmp_path / "experiments.sqlite"
    run = _log(path, metrics={"rmse": float("nan"), "mae": 0.25})
    loaded = get_run(run.run_id, path=path)
    assert loaded is not None
    assert loaded.metrics["rmse"] is None
    assert loaded.metrics["mae"] == pytest.approx(0.25)


def test_list_runs_newest_first_filters_and_unknown_id(tmp_path: Path) -> None:
    path = tmp_path / "experiments.sqlite"
    first = _log(path, kind="kind_a", params={"i": 1})
    second = _log(path, kind="kind_b", params={"i": 2})
    third = _log(path, kind="kind_a", params={"i": 3})
    all_runs = list_runs(path=path)
    assert [run.run_id for run in all_runs] == [
        third.run_id,
        second.run_id,
        first.run_id,
    ]
    only_a = list_runs(kind="kind_a", path=path)
    assert [run.run_id for run in only_a] == [third.run_id, first.run_id]
    assert list_runs(kind="unknown_kind", path=path) == []
    assert get_run("deadbeefdeadbeef", path=path) is None


def test_frame_sha256_stable_and_sensitive(mixed_prices: pd.DataFrame) -> None:
    digest = frame_sha256(mixed_prices)
    assert len(digest) == 64
    assert frame_sha256(mixed_prices.copy()) == digest
    changed = mixed_prices.copy()
    changed.loc[changed.index[0], "close"] += 1.0
    assert frame_sha256(changed) != digest
