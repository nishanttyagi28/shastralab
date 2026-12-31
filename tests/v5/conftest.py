from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from tests.v4.conftest import _block_network, pit_store  # noqa: F401


@pytest.fixture(scope="session")
def synth_returns() -> pd.DataFrame:
    rng = np.random.default_rng(42)
    vol = np.where(np.arange(300) < 150, 0.008, 0.02)
    x = rng.normal(size=(300, 8)) * vol[:, None] + rng.normal(0, 0.01, (300, 1))
    idx = pd.bdate_range("2020-01-01", periods=300)
    return pd.DataFrame(x, index=idx, columns=[f"T{i}" for i in range(8)])


@pytest.fixture(scope="session")
def synth_sectors() -> dict[str, str]:
    return {f"T{i}": ("A" if i % 2 == 0 else "B") for i in range(8)}
