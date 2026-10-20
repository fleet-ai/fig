"""Small total expression interpreter with explicit unknown values."""

import json
import math
import operator

UNKNOWN = object()


def pointer(data, path):
    if path == "":
        return data
    if not path.startswith("/"):
        raise ValueError("Use RFC6901 JSON pointers, not Python/JSONPath expressions")
    for raw in path[1:].split("/"):
        part = raw.replace("~1", "/").replace("~0", "~")
        if isinstance(data, dict):
            data = data.get(part, UNKNOWN)
        elif isinstance(data, list) and part.isdigit() and int(part) < len(data):
            data = data[int(part)]
        else:
            return UNKNOWN
    return data


def nodes(expr):
    yield expr
    for arg in expr.args:
        yield from nodes(arg)


def refs(expr, kind):
    return {n.ref for n in nodes(expr) if n.op == kind}


def run(expr, evidence, conditions, focal, _items=()):
    if expr.op == "item":
        depth = expr.value or 0
        return _items[-1 - depth] if depth < len(_items) else UNKNOWN
    if expr.op in {"some", "every", "filter", "map"}:
        sequence = run(expr.args[0], evidence, conditions, focal, _items)
        if not isinstance(sequence, list):
            return UNKNOWN
        results = [run(expr.args[1], evidence, conditions, focal, (*_items, item)) for item in sequence]
        if expr.op == "map":
            return UNKNOWN if any(v is UNKNOWN for v in results) else results
        booleans = [v if type(v) is bool else UNKNOWN for v in results]
        if expr.op == "some":
            return True if True in booleans else UNKNOWN if UNKNOWN in booleans else False
        if expr.op == "every":
            return False if False in booleans else UNKNOWN if UNKNOWN in booleans else True
        if UNKNOWN in booleans:
            return UNKNOWN  # Never silently drop an unclassifiable record.
        return [item for item, keep in zip(sequence, booleans) if keep]
    if expr.op == "literal":
        return expr.value
    if expr.op == "focal":
        return focal
    if expr.op == "evidence":
        return evidence.get(expr.ref, UNKNOWN)
    if expr.op == "condition":
        return conditions.get(expr.ref, UNKNOWN)
    values = [run(a, evidence, conditions, focal, _items) for a in expr.args]
    if expr.op == "exists":
        return values[0] is not UNKNOWN and values[0] is not None
    if expr.op in {"all", "any", "not"}:
        booleans = [v if type(v) is bool else UNKNOWN for v in values]
        if expr.op == "not":
            return not booleans[0] if type(booleans[0]) is bool else UNKNOWN
        if expr.op == "all":
            return False if False in booleans else UNKNOWN if UNKNOWN in booleans else True
        return True if True in booleans else UNKNOWN if UNKNOWN in booleans else False
    if any(v is UNKNOWN or v is None for v in values):
        return UNKNOWN
    if expr.op == "get":
        return pointer(values[0], values[1])
    if expr.op == "length":
        return len(values[0]) if isinstance(values[0], (list, dict, str)) else UNKNOWN
    if expr.op == "parse_json":
        if not isinstance(values[0], str):
            return UNKNOWN
        try:
            return json.loads(values[0])
        except (ValueError, RecursionError):
            return UNKNOWN
    if expr.op == "sum":
        seq = values[0]
        if not isinstance(seq, list) or not all(type(v) in (int, float) and math.isfinite(v) for v in seq):
            return UNKNOWN
        try:
            value = sum(seq)
            return UNKNOWN if isinstance(value, float) and not math.isfinite(value) else value
        except OverflowError:
            return UNKNOWN
    a, b = values
    if expr.op == "concat":
        return a + b if isinstance(a, list) and isinstance(b, list) else UNKNOWN
    if expr.op == "contains":
        if isinstance(a, str) and isinstance(b, str):
            return b in a
        if isinstance(a, list):
            return any(type(v) is type(b) and v == b for v in a)
        return UNKNOWN
    if expr.op == "split":
        return a.split(b) if isinstance(a, str) and isinstance(b, str) and b else UNKNOWN
    if expr.op in {"eq", "ne"}:
        # JSON booleans must not compare equal to numeric 0/1.
        equal = (type(a) is type(b) or type(a) in (int, float) and type(b) in (int, float)) and a == b
        return equal if expr.op == "eq" else not equal
    if not all(type(v) in (int, float) and math.isfinite(v) for v in values):
        return UNKNOWN
    operations = {
        "gt": operator.gt,
        "ge": operator.ge,
        "lt": operator.lt,
        "le": operator.le,
        "add": operator.add,
        "sub": operator.sub,
        "mul": operator.mul,
        "div": operator.truediv,
    }
    try:
        value = operations[expr.op](a, b)
        return UNKNOWN if type(value) is float and not math.isfinite(value) else value
    except (ZeroDivisionError, OverflowError):
        return UNKNOWN
