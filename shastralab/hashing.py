"""Canonical JSON and hashing helpers shared by v4 governance artifacts."""

from __future__ import annotations

import hashlib
import json
import math
from typing import Any


def round_sig(value: float, sig: int = 10) -> float:
    """Round a float to `sig` significant digits; leave NaN/inf/zero untouched."""
    if value == 0.0 or not math.isfinite(value):
        return value
    return float(f"{value:.{sig}g}")


def _normalize(obj: Any) -> Any:
    if obj is None or isinstance(obj, (bool, int, str)):
        return obj
    if isinstance(obj, float):
        return round_sig(obj)
    if isinstance(obj, dict):
        return {str(k): _normalize(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_normalize(v) for v in obj]
    return obj


def canonical_json(obj: Any) -> str:
    return json.dumps(_normalize(obj), sort_keys=True, separators=(",", ":"), default=str)


def sha256_json(obj: Any) -> str:
    return hashlib.sha256(canonical_json(obj).encode("utf-8")).hexdigest()


def sha256_text(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()
