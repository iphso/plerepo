"""Agent-facing access to every plephys tool: discover, describe, call — JSON in, JSON out.

Three operations, which an MCP server, an HTTP service or a CLI can expose unchanged:

- ``search(query)``  -> ranked list of tool names with one-line summaries
- ``describe(name)`` -> signature, parameter kinds/defaults and the full docstring
- ``call(name, args)`` -> result as JSON-safe data

Argument coercion (so an LLM can pass plain JSON):
- a string that starts like a number and parses with units ("480 V", "1500 kVA", "6 ft",
  "25 degC") becomes a pint Quantity; plain words ("triangular") stay strings;
- {"value": 480, "unit": "V"} becomes a Quantity;
- {"re": .., "im": ..} becomes a complex number (impedances);
- lists / dicts are coerced recursively.
Results: Quantity -> {"value", "unit"}; Decimal -> string (exact money); complex -> {"re","im"};
dataclasses -> dicts; datetime -> ISO string; numpy -> lists / floats.
"""

from __future__ import annotations

import dataclasses
import datetime as _dt
import importlib
import inspect
import math
import pkgutil
import re
from decimal import Decimal
from typing import Any, Callable

import pint

from . import units
from .units import Q_

_PKG = "plephys"
_SKIP_MODULES = {"plephys.api", "plephys.server"}
_registry: dict[str, Callable] | None = None


def _iter_modules():
    import plephys
    for m in pkgutil.walk_packages(plephys.__path__, prefix=_PKG + "."):
        if m.name in _SKIP_MODULES or m.name.split(".")[-1].startswith("_"):
            continue
        try:
            yield importlib.import_module(m.name)
        except Exception:  # noqa: BLE001  (optional deps missing -> module just not offered)
            continue


def registry() -> dict[str, Callable]:
    """name -> callable for every public function and class defined in plephys modules."""
    global _registry
    if _registry is None:
        reg = {}
        for mod in _iter_modules():
            short = mod.__name__[len(_PKG) + 1:]
            for name, obj in vars(mod).items():
                if name.startswith("_") or getattr(obj, "__module__", None) != mod.__name__:
                    continue
                if inspect.isfunction(obj) or (inspect.isclass(obj) and dataclasses.is_dataclass(obj)):
                    reg[f"{short}.{name}"] = obj
                elif inspect.isclass(obj) and obj.__doc__ and not issubclass(obj, Exception):
                    reg[f"{short}.{name}"] = obj
        _registry = reg
    return _registry


def _summary(obj) -> str:
    doc = inspect.getdoc(obj) or ""
    return doc.strip().split("\n\n")[0].replace("\n", " ")[:200]


def search(query: str = "", limit: int = 25) -> list[dict]:
    """Rank tools by word overlap between the query and name + docstring."""
    words = set(re.findall(r"[a-z0-9]+", query.lower()))
    out = []
    for name, obj in registry().items():
        text = (name + " " + (inspect.getdoc(obj) or "")).lower()
        toks = set(re.findall(r"[a-z0-9]+", text))
        score = len(words & toks) + 2 * sum(w in name.lower() for w in words) if words else 1
        if score:
            out.append((score, name, _summary(obj)))
    out.sort(key=lambda x: (-x[0], x[1]))
    return [{"name": n, "summary": s} for _, n, s in out[:limit]]


def describe(name: str) -> dict:
    obj = _get(name)
    try:
        sig = inspect.signature(obj)
        params = [{"name": p.name, "kind": p.kind.name,
                   "default": None if p.default is inspect._empty else to_json(p.default),
                   "required": p.default is inspect._empty
                   and p.kind not in (p.VAR_POSITIONAL, p.VAR_KEYWORD),
                   "annotation": None if p.annotation is inspect._empty else str(p.annotation)}
                  for p in sig.parameters.values()]
        sig_s = f"{name}{sig}"
    except (TypeError, ValueError):
        params, sig_s = [], name
    doc = inspect.getdoc(obj) or ""
    mod_doc = inspect.getdoc(inspect.getmodule(obj)) or ""
    return {"name": name, "signature": sig_s, "parameters": params, "doc": doc,
            "module_doc": mod_doc}


_objects: dict[str, Any] = {}


def _get(name: str):
    if name.startswith("$"):
        handle, _, attr = name.partition(".")
        if handle not in _objects:
            raise KeyError(f"no stored object {handle!r}; stored: {list(_objects)}")
        obj = _objects[handle]
        for part in filter(None, attr.split(".")):
            obj = getattr(obj, part)
        return obj
    reg = registry()
    if name not in reg:
        import difflib
        close = difflib.get_close_matches(name, list(reg), n=8, cutoff=0.4)
        raise KeyError(f"unknown tool {name!r}; did you mean {close}?")
    return reg[name]


# ---- coercion -----------------------------------------------------------------------------------

_NUMSTART = re.compile(r"^\s*[-+]?(\d|\.\d)")


def from_json(x: Any) -> Any:
    if isinstance(x, str):
        if _NUMSTART.match(x) and re.search(r"[A-Za-z%°]", x):
            try:
                return units.q(x.replace("°F", " degF").replace("°C", " degC")
                               .replace("%", " percent"))
            except (pint.errors.PintError, ValueError, AttributeError, TypeError):
                return x
        return x
    if isinstance(x, list):
        return [from_json(v) for v in x]
    if isinstance(x, dict):
        if set(x) == {"$ref"}:
            return _get(x["$ref"])
        if set(x) == {"value", "unit"}:
            return Q_(x["value"], x["unit"])
        if set(x) == {"re", "im"}:
            return complex(x["re"], x["im"])
        return {k: from_json(v) for k, v in x.items()}
    return x


def to_json(x: Any) -> Any:
    if isinstance(x, pint.Quantity):
        m = x.magnitude
        if hasattr(m, "tolist"):
            m = m.tolist()
        return {"value": _num(m), "unit": f"{x.units:~}" or "dimensionless"}
    if isinstance(x, Decimal):
        return str(x)
    if isinstance(x, complex):
        return {"re": x.real, "im": x.imag}
    if isinstance(x, float):
        return _num(x)
    if dataclasses.is_dataclass(x) and not isinstance(x, type):
        d = {f.name: to_json(getattr(x, f.name)) for f in dataclasses.fields(x)}
        for k in dir(type(x)):
            if isinstance(getattr(type(x), k, None), property):
                d[k] = to_json(getattr(x, k))
        return d
    if isinstance(x, dict):
        return {str(k): to_json(v) for k, v in x.items()}
    if isinstance(x, (list, tuple, set)):
        return [to_json(v) for v in x]
    if isinstance(x, (_dt.date, _dt.datetime, _dt.time)):
        return x.isoformat()
    if hasattr(x, "tolist"):
        return to_json(x.tolist())
    if hasattr(x, "item") and callable(x.item):
        return to_json(x.item())
    if isinstance(x, (str, int, bool)) or x is None:
        return x
    return repr(x)


def _num(v):
    if isinstance(v, float) and not math.isfinite(v):
        return str(v)
    return v


def _hints(fn) -> dict:
    import typing
    target = fn.__init__ if inspect.isclass(fn) and not dataclasses.is_dataclass(fn) else fn
    try:
        return typing.get_type_hints(target)
    except Exception:  # noqa: BLE001
        return {}


def _by_hint(v, hint):
    """Build dataclasses / Decimals the signature asks for from plain JSON."""
    import typing
    origin, targs = typing.get_origin(hint), typing.get_args(hint)
    if origin in (typing.Union, getattr(__import__("types"), "UnionType", None)):
        for t in targs:
            if t is type(None):
                continue
            try:
                return _by_hint(v, t)
            except Exception:  # noqa: BLE001
                continue
        return v
    if origin in (list, tuple) and isinstance(v, list) and targs:
        return [_by_hint(x, targs[0]) for x in v]
    if hint is Decimal and isinstance(v, (int, float, str)) and not isinstance(v, bool):
        from .econ.estimate import dec
        return dec(v)
    if inspect.isclass(hint) and dataclasses.is_dataclass(hint) and isinstance(v, dict):
        return _construct(hint, v)
    return v


def _construct(fn, kwargs: dict):
    h = _hints(fn)
    return fn(**{k: _by_hint(val, h[k]) if k in h else val for k, val in kwargs.items()})


def call(name: str, args: dict | list | None = None, keep: bool | str = False) -> dict:
    """Call a tool. args: dict of keyword arguments (or a list for positional).

    Stateful work: pass keep=True (or a handle name like "$est") to store the returned object;
    the reply carries its handle. Later calls can name a method on it ("$est.set",
    "$est.subtotal") or pass it as an argument ({"$ref": "$est"}). A handle name that is not a
    callable returns the attribute's value (e.g. "$est.lines").
    Returns {"ok": True, "result": ...} or {"ok": False, "error": "...", "type": "..."}."""
    try:
        fn = _get(name)
        a = from_json(args or {})
        if not callable(fn):
            res = fn
        elif isinstance(a, list):
            res = fn(*a)
        else:
            res = _construct(fn, a) if not name.startswith("$") else fn(**a)
        out = {"ok": True, "tool": name, "result": to_json(res)}
        if keep:
            h = keep if isinstance(keep, str) else f"$obj{len(_objects) + 1}"
            h = h if h.startswith("$") else "$" + h
            _objects[h] = res
            out["handle"] = h
        return out
    except Exception as e:  # noqa: BLE001  -- the agent needs the message, not a crash
        return {"ok": False, "tool": name, "error": str(e), "type": type(e).__name__}


def objects() -> dict[str, str]:
    """Stored handles and their types."""
    return {k: type(v).__name__ for k, v in _objects.items()}


def catalogue() -> dict[str, list[str]]:
    """Tool names grouped by module (for a system prompt or an index page)."""
    out: dict[str, list[str]] = {}
    for n in sorted(registry()):
        mod, _, fn = n.rpartition(".")
        out.setdefault(mod, []).append(fn)
    return out
