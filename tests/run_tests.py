from __future__ import annotations

import importlib
import os
import sys
import time
import traceback

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.dirname(HERE))


def main(pattern: str = "") -> int:
    modules = sorted(f[:-3] for f in os.listdir(HERE)
                     if f.startswith("test_") and f.endswith(".py"))
    passed = failed = 0
    failures = []
    for name in modules:
        mod = importlib.import_module(name)
        for attr in sorted(vars(mod)):
            if not attr.startswith("test_"):
                continue
            if pattern and pattern not in f"{name}.{attr}":
                continue
            fn = getattr(mod, attr)
            if not callable(fn):
                continue
            t0 = time.perf_counter()
            try:
                fn()
            except Exception:
                failed += 1
                failures.append((f"{name}.{attr}", traceback.format_exc()))
                print(f"FAIL  {name}.{attr}")
            else:
                passed += 1
                print(f"ok    {name}.{attr}  ({time.perf_counter()-t0:.2f}s)")
    print(f"\n{passed} passed, {failed} failed")
    for name, tb in failures:
        print(f"\n--- {name} ---\n{tb}")
    return 1 if failed else 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1] if len(sys.argv) > 1 else ""))
