# Copyright 2026 Jioh Jung, Sungkyunkwan University
# SPDX-License-Identifier: Apache-2.0
"""
livectl_core.compat -- fail loudly when the engine is not what the adapter was written for.

An adapter declares (1) the engine versions it was tested with and (2) the internal symbols it touches:
module path, attribute chain and, for callables, the parameter names it relies on.  `check()` verifies all of
them at start-up and raises `IncompatibleEngine` with the full list of problems, so a version drift is never
silently ignored.

Environment:
  LIVECTL_ALLOW_UNTESTED=1   accept an engine version outside the tested range when every symbol check passes
"""
import importlib
import inspect
import os
import re


class IncompatibleEngine(RuntimeError):
    pass


def _ver(v):
    return tuple(int(x) for x in re.findall(r"\d+", str(v))[:3])


def version_in(version, lo, hi):
    """lo <= version < hi (hi exclusive), compared on the first three numeric fields."""
    v = _ver(version)
    return _ver(lo) <= v < _ver(hi)


class Sym:
    """One internal symbol: `module:attr.chain`, optionally with required parameter names."""

    def __init__(self, path, params=(), why="", attrs=()):
        self.path, self.params, self.why, self.attrs = path, tuple(params), why, tuple(attrs)

    def resolve(self):
        mod, _, chain = self.path.partition(":")
        obj = importlib.import_module(mod)
        for part in [x for x in chain.split(".") if x]:
            obj = getattr(obj, part)
        return obj

    def problem(self):
        try:
            obj = self.resolve()
        except Exception as e:
            return f"{self.path}: not found ({type(e).__name__}: {e})"
        if self.params:
            try:
                have = set(inspect.signature(obj).parameters)
            except (TypeError, ValueError) as e:
                return f"{self.path}: signature not readable ({e})"
            miss = [p for p in self.params if p not in have]
            if miss:
                return f"{self.path}: parameter(s) {miss} missing (has {sorted(have)})"
        miss = [a for a in self.attrs if not hasattr(obj, a)]
        if miss:
            return f"{self.path}: attribute(s) {miss} missing"
        return None


def check(engine, version, tested, symbols):
    """tested: (lowest tested version, first untested version).  Returns a report dict or raises."""
    problems = [p for p in (s.problem() for s in symbols) if p]
    in_range = version_in(version, *tested)
    report = {"engine": engine, "version": str(version), "tested_range": f">={tested[0]},<{tested[1]}",
              "in_tested_range": in_range, "symbols_checked": len(symbols), "problems": problems}
    if problems:
        raise IncompatibleEngine(
            f"livectl: {engine} {version} is not compatible with this adapter -- " + "; ".join(problems) +
            f". Tested range: {report['tested_range']}. See compat.md.")
    if not in_range and os.environ.get("LIVECTL_ALLOW_UNTESTED") != "1":
        raise IncompatibleEngine(
            f"livectl: {engine} {version} is outside the tested range {report['tested_range']}. All "
            f"{len(symbols)} internal symbols were found, so it may work: set LIVECTL_ALLOW_UNTESTED=1 to try, and "
            f"run the self-test and tests/ before trusting results.")
    return report


def selftest_mode():
    m = os.environ.get("LIVECTL_SELFTEST", "strict").lower()
    return m if m in ("strict", "warn", "off") else "strict"
