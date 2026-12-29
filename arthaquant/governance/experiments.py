from collections.abc import Mapping
from pathlib import Path

import pandas as pd

from arthaquant.config import EXPERIMENTS_PATH
from arthaquant.governance.ledger import AuditLedger
from arthaquant.schemas import ExperimentRun


def frame_sha256(df: pd.DataFrame) -> str:
    raise NotImplementedError


def git_sha() -> str | None:
    raise NotImplementedError


def log_run(
    kind: str,
    params: Mapping[str, object],
    metrics: Mapping[str, float],
    *,
    feature_version: str,
    data_sha256: str,
    ledger: AuditLedger | None = None,
    path: Path | str = EXPERIMENTS_PATH,
) -> ExperimentRun:
    raise NotImplementedError


def list_runs(
    kind: str | None = None, limit: int = 50, path: Path | str = EXPERIMENTS_PATH
) -> list[ExperimentRun]:
    raise NotImplementedError


def get_run(run_id: str, path: Path | str = EXPERIMENTS_PATH) -> ExperimentRun | None:
    raise NotImplementedError
