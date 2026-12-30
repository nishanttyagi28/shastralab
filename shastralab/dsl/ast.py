"""Typed AST for the causal strategy DSL."""

from __future__ import annotations

from typing import Annotated, Literal

from pydantic import BaseModel, Field


class Number(BaseModel):
    kind: Literal["number"] = "number"
    value: float


class Str(BaseModel):
    kind: Literal["str"] = "str"
    value: str


class FieldRef(BaseModel):
    kind: Literal["field"] = "field"
    name: Literal["close", "open", "volume"]


class Call(BaseModel):
    kind: Literal["call"] = "call"
    op: str
    args: tuple[Expr, ...] = ()


class Unary(BaseModel):
    kind: Literal["unary"] = "unary"
    op: Literal["neg"] = "neg"
    operand: Expr


class Binary(BaseModel):
    kind: Literal["binary"] = "binary"
    op: Literal["+", "-", "*", "/"]
    left: Expr
    right: Expr


Expr = Annotated[Number | Str | FieldRef | Call | Unary | Binary, Field(discriminator="kind")]


class Compare(BaseModel):
    kind: Literal["compare"] = "compare"
    op: Literal[">", "<", ">=", "<="]
    left: Expr
    right: Expr


class CondOp(BaseModel):
    kind: Literal["cond"] = "cond"
    op: Literal["and", "or"]
    left: Cond
    right: Cond


Cond = Annotated[Compare | CondOp, Field(discriminator="kind")]


class EqualSizing(BaseModel):
    kind: Literal["equal"] = "equal"


class VolTargetSizing(BaseModel):
    kind: Literal["vol_target"] = "vol_target"
    target: float


class RankWeightSizing(BaseModel):
    kind: Literal["rank_weight"] = "rank_weight"


Sizing = Annotated[EqualSizing | VolTargetSizing | RankWeightSizing, Field(discriminator="kind")]


class Strategy(BaseModel):
    universe: tuple[str, ...] = Field(min_length=1)
    signal: Expr
    long: Cond
    short: Cond | None = None
    size: Sizing = Field(default_factory=EqualSizing)
    rebalance: Literal["daily", "weekly"] = "daily"


Call.model_rebuild()
Unary.model_rebuild()
Binary.model_rebuild()
Compare.model_rebuild()
CondOp.model_rebuild()
Strategy.model_rebuild()


_NUM_PREC = {"+": 1, "-": 1, "*": 2, "/": 2}


def _num(value: float) -> str:
    return str(int(value)) if value == int(value) else repr(value)


def expr_text(node: Expr, parent: int = 0) -> str:
    if isinstance(node, Number):
        return _num(node.value)
    if isinstance(node, Str):
        return f'"{node.value}"'
    if isinstance(node, FieldRef):
        return node.name
    if isinstance(node, Call):
        return f"{node.op}(" + ", ".join(expr_text(a) for a in node.args) + ")"
    if isinstance(node, Unary):
        return f"-{expr_text(node.operand, 3)}"
    if isinstance(node, Binary):
        prec = _NUM_PREC[node.op]
        left = expr_text(node.left, prec)
        right = expr_text(node.right, prec + 1)
        out = f"{left} {node.op} {right}"
        return f"({out})" if prec < parent else out
    raise ValueError(f"unknown expr node {type(node).__name__}")


def cond_text(node: Cond, parent: int = 0) -> str:
    if isinstance(node, Compare):
        return f"{expr_text(node.left)} {node.op} {expr_text(node.right)}"
    prec = 1 if node.op == "and" else 0
    left = cond_text(node.left, prec)
    right = cond_text(node.right, prec + 1)
    out = f"{left} {node.op} {right}"
    return f"({out})" if prec < parent else out


def unparse(s: Strategy) -> str:
    lines = [
        "universe: " + ", ".join(s.universe),
        "signal: " + expr_text(s.signal),
        "long: " + cond_text(s.long),
    ]
    if s.short is not None:
        lines.append("short: " + cond_text(s.short))
    if isinstance(s.size, EqualSizing):
        lines.append("size: equal")
    elif isinstance(s.size, RankWeightSizing):
        lines.append("size: rank_weight")
    else:
        lines.append(f"size: vol_target({_num(s.size.target)})")
    lines.append("rebalance: " + s.rebalance)
    return "\n".join(lines)
