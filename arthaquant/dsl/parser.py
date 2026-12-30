"""Recursive-descent parser and unparser for the causal strategy DSL."""

from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Literal

from arthaquant.dsl import ast as dsl_ast
from arthaquant.dsl.ops import OPS, WINDOW_MAX, WINDOW_MIN


class ParseError(ValueError):
    def __init__(self, pos: int, msg: str) -> None:
        self.pos = pos
        self.msg = msg
        super().__init__(f"{msg} at position {pos}")


@dataclass(frozen=True)
class _Tok:
    kind: str
    text: str
    pos: int


_TOKEN_RE = re.compile(
    r"(?P<NL>\n)|(?P<WS>[ \t]+)|(?P<NUM>\d+(?:\.\d+)?(?:[eE][+-]?\d+)?)|(?P<STR>\"[^\"]*\")"
    r"|(?P<SYM>>=|<=|[><+\-*/(),:])|(?P<IDENT>[A-Za-z_^][A-Za-z0-9_.^]*)"
)

def _tokenize(text: str) -> list[_Tok]:
    tokens: list[_Tok] = []
    i = 0
    while i < len(text):
        m = _TOKEN_RE.match(text, i)
        if m is None:
            raise ParseError(i, f"unexpected character {text[i]!r}")
        kind = m.lastgroup or ""
        if kind not in ("WS", "NL"):
            tokens.append(_Tok(kind, m.group(), i))
        elif kind == "NL":
            tokens.append(_Tok("NL", "\n", i))
        i = m.end()
    tokens.append(_Tok("EOF", "", len(text)))
    return tokens

def _peek(tokens: list[_Tok], i: int) -> _Tok:
    return tokens[min(i, len(tokens) - 1)]

def _expect(tokens: list[_Tok], i: int, text: str) -> int:
    tok = _peek(tokens, i)
    if tok.text != text and tok.kind != text:
        raise ParseError(tok.pos, f"expected {text!r}, got {tok.text!r}")
    return i + 1


def _skip_newlines(tokens: list[_Tok], i: int) -> int:
    while _peek(tokens, i).kind == "NL":
        i += 1
    return i


def _parse_args(tokens: list[_Tok], i: int) -> tuple[list[dsl_ast.Expr], list[int], int]:
    args: list[dsl_ast.Expr] = []
    positions: list[int] = []
    i = _expect(tokens, i, "(")
    if _peek(tokens, i).text == ")":
        return args, positions, i + 1
    while True:
        positions.append(_peek(tokens, i).pos)
        node, i = _parse_expr(tokens, i)
        args.append(node)
        if _peek(tokens, i).text == ",":
            i += 1
            continue
        i = _expect(tokens, i, ")")
        return args, positions, i


def _validate_call(op: str, args: list[dsl_ast.Expr], positions: list[int], pos: int) -> None:
    spec = OPS.get(op)
    if spec is None:
        raise ParseError(pos, f"unknown op {op!r}")
    if len(args) != spec.arity:
        raise ParseError(pos, f"{op} expects {spec.arity} args, got {len(args)}")
    for kind, arg, apos in zip(spec.kinds, args, positions, strict=True):
        if kind == "string":
            if not isinstance(arg, dsl_ast.Str):
                raise ParseError(apos, f"{op} expects a quoted string")
        elif kind == "window":
            if not isinstance(arg, dsl_ast.Number):
                raise ParseError(apos, f"{op} window must be a positive integer literal")
            if arg.value != int(arg.value) or not WINDOW_MIN <= int(arg.value) <= WINDOW_MAX:
                raise ParseError(
                    apos, f"window must be an integer in [{WINDOW_MIN}, {WINDOW_MAX}]"
                )
        elif isinstance(arg, dsl_ast.Str):
            raise ParseError(apos, f"{op} expects an expression, not a string")


def _parse_call(tokens: list[_Tok], i: int) -> tuple[dsl_ast.Call, int]:
    op_tok = _peek(tokens, i)
    args, positions, i = _parse_args(tokens, i + 1)
    _validate_call(op_tok.text, args, positions, op_tok.pos)
    return dsl_ast.Call(op=op_tok.text, args=tuple(args)), i


def _parse_factor(tokens: list[_Tok], i: int) -> tuple[dsl_ast.Expr, int]:
    tok = _peek(tokens, i)
    if tok.kind == "NUM":
        return dsl_ast.Number(value=float(tok.text)), i + 1
    if tok.kind == "STR":
        return dsl_ast.Str(value=tok.text[1:-1]), i + 1
    if tok.kind == "IDENT":
        if _peek(tokens, i + 1).text == "(":
            return _parse_call(tokens, i)
        if tok.text in ("close", "open", "volume"):
            return dsl_ast.FieldRef(name=tok.text), i + 1  # type: ignore[arg-type]
        raise ParseError(tok.pos, f"unknown field {tok.text!r}")
    if tok.text == "(":
        node, i = _parse_expr(tokens, i + 1)
        return node, _expect(tokens, i, ")")
    if tok.text == "-":
        operand, i = _parse_factor(tokens, i + 1)
        return dsl_ast.Unary(operand=operand), i
    raise ParseError(tok.pos, f"unexpected token {tok.text!r}")


def _parse_bin(tokens: list[_Tok], i: int, ops: tuple[str, ...]) -> tuple[dsl_ast.Expr, int]:
    sub = _parse_factor if "*" in ops else _parse_term
    node, i = sub(tokens, i)
    while _peek(tokens, i).text in ops:
        op = _peek(tokens, i).text
        right, i = sub(tokens, i + 1)
        node = dsl_ast.Binary(op=op, left=node, right=right)  # type: ignore[arg-type]
    return node, i


def _parse_term(tokens: list[_Tok], i: int) -> tuple[dsl_ast.Expr, int]:
    return _parse_bin(tokens, i, ("*", "/"))


def _parse_expr(tokens: list[_Tok], i: int) -> tuple[dsl_ast.Expr, int]:
    return _parse_bin(tokens, i, ("+", "-"))


def _parse_cmp(tokens: list[_Tok], i: int) -> tuple[dsl_ast.Cond, int]:
    left, i = _parse_expr(tokens, i)
    tok = _peek(tokens, i)
    if tok.text not in (">", "<", ">=", "<="):
        raise ParseError(tok.pos, f"expected comparison operator, got {tok.text!r}")
    right, i = _parse_expr(tokens, i + 1)
    return dsl_ast.Compare(op=tok.text, left=left, right=right), i  # type: ignore[arg-type]


def _parse_and(tokens: list[_Tok], i: int) -> tuple[dsl_ast.Cond, int]:
    node, i = _parse_cmp(tokens, i)
    while _peek(tokens, i).text == "and":
        right, i = _parse_cmp(tokens, i + 1)
        node = dsl_ast.CondOp(op="and", left=node, right=right)
    return node, i


def _parse_cond(tokens: list[_Tok], i: int) -> tuple[dsl_ast.Cond, int]:
    node, i = _parse_and(tokens, i)
    while _peek(tokens, i).text == "or":
        right, i = _parse_and(tokens, i + 1)
        node = dsl_ast.CondOp(op="or", left=node, right=right)
    return node, i


def _end_line(tokens: list[_Tok], i: int) -> int:
    tok = _peek(tokens, i)
    if tok.kind not in ("NL", "EOF"):
        raise ParseError(tok.pos, f"unexpected token {tok.text!r}")
    return _skip_newlines(tokens, i)


def _parse_universe(tokens: list[_Tok], i: int) -> tuple[tuple[str, ...], int]:
    names: list[str] = []
    while True:
        tok = _peek(tokens, i)
        if tok.kind != "IDENT":
            raise ParseError(tok.pos, "expected ticker in universe")
        name, i = tok.text, i + 1
        while (
            _peek(tokens, i).text == "-"
            and _peek(tokens, i).pos == tokens[i - 1].pos + len(tokens[i - 1].text)
            and _peek(tokens, i + 1).kind == "IDENT"
            and _peek(tokens, i + 1).pos == _peek(tokens, i).pos + 1
        ):
            name += "-" + _peek(tokens, i + 1).text
            i += 2
        names.append(name)
        if _peek(tokens, i).text != ",":
            return tuple(names), i
        i += 1


def _parse_sizing(tokens: list[_Tok], i: int) -> tuple[dsl_ast.Sizing, int]:
    tok = _peek(tokens, i)
    if tok.text == "equal":
        return dsl_ast.EqualSizing(), i + 1
    if tok.text == "rank_weight":
        return dsl_ast.RankWeightSizing(), i + 1
    if tok.text == "vol_target":
        i = _expect(tokens, i + 1, "(")
        num = _peek(tokens, i)
        if num.kind != "NUM":
            raise ParseError(num.pos, "vol_target expects a numeric target")
        i = _expect(tokens, i + 1, ")")
        return dsl_ast.VolTargetSizing(target=float(num.text)), i
    raise ParseError(tok.pos, f"unknown sizing {tok.text!r}")


def _section(tokens: list[_Tok], i: int, key: str) -> int:
    tok = _peek(tokens, i)
    if tok.kind != "IDENT" or tok.text != key:
        raise ParseError(tok.pos, f"expected section {key!r}")
    return _expect(tokens, i + 1, ":")


def parse(text: str) -> dsl_ast.Strategy:
    tokens, i = _tokenize(text), 0
    universe, i = _parse_universe(tokens, _section(tokens, i, "universe"))
    i = _end_line(tokens, i)
    signal, i = _parse_expr(tokens, _section(tokens, i, "signal"))
    i = _end_line(tokens, i)
    long_cond, i = _parse_cond(tokens, _section(tokens, i, "long"))
    i = _end_line(tokens, i)
    short_cond: dsl_ast.Cond | None = None
    if _peek(tokens, i).text == "short":
        short_cond, i = _parse_cond(tokens, _section(tokens, i, "short"))
        i = _end_line(tokens, i)
    size, i = _parse_sizing(tokens, _section(tokens, i, "size"))
    i = _end_line(tokens, i)
    i = _section(tokens, i, "rebalance")
    tok = _peek(tokens, i)
    if tok.text not in ("daily", "weekly"):
        raise ParseError(tok.pos, "rebalance must be daily or weekly")
    i = _end_line(tokens, i + 1)
    if _peek(tokens, i).kind != "EOF":
        bad = _peek(tokens, i)
        raise ParseError(bad.pos, f"unexpected trailing token {bad.text!r}")
    rebalance: Literal["daily", "weekly"] = "weekly" if tok.text == "weekly" else "daily"
    return dsl_ast.Strategy(universe=universe, signal=signal, long=long_cond,
                    short=short_cond, size=size, rebalance=rebalance)
