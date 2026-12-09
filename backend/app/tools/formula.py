"""Safe arithmetic on columns. Parsed with `ast` and evaluated with a strict whitelist, never with eval()."""
import ast
import math
import re

import numpy as np
import pandas as pd

from .charts import match_column

FUNCS = {"log": np.log, "log1p": np.log1p, "log10": np.log10, "sqrt": np.sqrt, "abs": np.abs, "exp": np.exp,
         "round": np.round, "floor": np.floor, "ceil": np.ceil, "min": np.minimum, "max": np.maximum}
CONSTS = {"pi": math.pi, "e": math.e}
BIN = {ast.Add: np.add, ast.Sub: np.subtract, ast.Mult: np.multiply, ast.Div: np.divide, ast.Pow: np.power,
       ast.Mod: np.mod, ast.FloorDiv: np.floor_divide}
CMP = {ast.Gt: np.greater, ast.GtE: np.greater_equal, ast.Lt: np.less, ast.LtE: np.less_equal, ast.Eq: np.equal, ast.NotEq: np.not_equal}


def quote(col: str) -> str:
    return col if re.fullmatch(r"[A-Za-z_][A-Za-z0-9_]*", col) and col not in FUNCS and col not in CONSTS else f"`{col}`"


def eval_formula(df: pd.DataFrame, expr: str) -> pd.Series:
    expr = (expr or "").strip()
    if not expr:
        raise ValueError("The formula is empty.")
    if len(expr) > 300:
        raise ValueError("The formula is too long.")
    names: dict[str, str] = {}

    def repl(m):
        key = f"__c{len(names)}"
        names[key] = m.group(1)
        return key
    try:
        tree = ast.parse(re.sub(r"`([^`]+)`", repl, expr), mode="eval")
    except SyntaxError:
        raise ValueError("I could not read that formula. Use column names, numbers and + - * / ** ( ). "
                         "Put names that contain spaces in backticks, like `unit price`.")
    cols = [str(c) for c in df.columns]

    def ev(n):
        if isinstance(n, ast.Expression):
            return ev(n.body)
        if isinstance(n, ast.Constant):
            if isinstance(n.value, bool) or not isinstance(n.value, (int, float)):
                raise ValueError("Only numbers are allowed as constants.")
            return float(n.value)
        if isinstance(n, ast.Name):
            raw = names.get(n.id, n.id)
            col = match_column(raw, cols)
            if col is not None:
                return pd.to_numeric(df[col], errors="coerce").astype(float)
            if raw in CONSTS:
                return CONSTS[raw]
            raise ValueError(f"'{raw}' is not a column. Available columns: {', '.join(cols[:20])}.")
        if isinstance(n, ast.BinOp) and type(n.op) in BIN:
            a, b = ev(n.left), ev(n.right)
            if isinstance(n.op, ast.Pow):
                if not isinstance(n.right, ast.Constant) or abs(float(n.right.value)) > 6:
                    raise ValueError("Powers must be a fixed number between -6 and 6.")
            with np.errstate(all="ignore"):
                return BIN[type(n.op)](a, b)
        if isinstance(n, ast.UnaryOp) and isinstance(n.op, (ast.USub, ast.UAdd)):
            v = ev(n.operand)
            return -v if isinstance(n.op, ast.USub) else v
        if isinstance(n, ast.Compare) and len(n.ops) == 1 and type(n.ops[0]) in CMP:
            return CMP[type(n.ops[0])](ev(n.left), ev(n.comparators[0])).astype(float)
        if isinstance(n, ast.Call) and isinstance(n.func, ast.Name) and n.func.id in FUNCS and not n.keywords and 1 <= len(n.args) <= 2:
            with np.errstate(all="ignore"):
                return FUNCS[n.func.id](*[ev(a) for a in n.args])
        raise ValueError(f"That formula uses something that is not allowed. You can use + - * / ** % ( ), comparisons, "
                         f"numbers, column names and these functions: {', '.join(FUNCS)}.")
    out = ev(tree)
    if not isinstance(out, pd.Series):
        out = pd.Series(float(out), index=df.index)
    return pd.Series(np.asarray(out, dtype=float), index=df.index).replace([np.inf, -np.inf], np.nan)
