"""v4 DSL compile and Overfit Jail REST endpoints."""

from __future__ import annotations

import json
from datetime import datetime
from typing import Any

from fastapi import APIRouter
from fastapi.responses import JSONResponse
from pydantic import BaseModel

from arthaquant.api.v4_common import DEFAULT_AS_OF, utc
from arthaquant.dsl import ParseError, compile_sql, parse, unparse
from arthaquant.hashing import sha256_json
from arthaquant.jail import evaluate, registry
from arthaquant.pit import snapshot

router = APIRouter()


class CompileRequest(BaseModel):
    text: str


class JailRequest(BaseModel):
    text: str
    family: str = "cli"
    as_of: datetime | None = None
    n_probes: int = 4
    n_boot: int = 200


def compile_payload(text: str) -> dict[str, Any]:
    strategy = parse(text)
    return {
        "dsl": unparse(strategy),
        "ast": strategy.model_dump(mode="json"),
        "sql": compile_sql(strategy),
        "ast_sha256": sha256_json(strategy.model_dump(mode="json")),
    }


def jail_payload(req: JailRequest) -> dict[str, Any]:
    when = utc(req.as_of if req.as_of is not None else DEFAULT_AS_OF)
    with snapshot.freeze(when) as snap:
        report = evaluate(
            snap, req.text, req.family, n_probes=req.n_probes, n_boot=req.n_boot
        )
    return report.model_dump(mode="json")


def trials_payload(family: str | None) -> dict[str, Any]:
    rows = registry.list_trials(family)
    trials = []
    for row in rows:
        item = dict(row)
        item["metrics"] = json.loads(str(row["metrics_json"]))
        item["autopsy"] = json.loads(str(row["autopsy_json"]))
        trials.append(item)
    global_count = len(registry.list_trials(None))
    family_count = registry.n_trials(family) if family else global_count
    return {
        "family": family,
        "count": len(trials),
        "n_trials": family_count,
        "global_count": global_count,
        "trials": trials,
    }


@router.post("/dsl/compile")
def dsl_compile(req: CompileRequest) -> Any:
    try:
        return compile_payload(req.text)
    except ParseError as exc:
        return JSONResponse(
            status_code=422,
            content={"error": exc.msg, "pos": exc.pos, "suggestions": []},
        )


@router.post("/jail/evaluate")
def jail_evaluate(req: JailRequest) -> Any:
    try:
        return jail_payload(req)
    except ParseError as exc:
        return JSONResponse(
            status_code=422,
            content={"error": exc.msg, "pos": exc.pos, "suggestions": []},
        )
    except ValueError as exc:
        return JSONResponse(status_code=422, content={"error": str(exc)})


@router.get("/jail/trials")
def jail_trials(family: str | None = None) -> dict[str, Any]:
    return trials_payload(family)
