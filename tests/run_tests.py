"""Run every test with the standard library only (no pytest needed).

  python tests/run_tests.py
"""
import importlib
import inspect
import sys
import tempfile
import traceback
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "tests"))

failed = passed = 0
for mod_path in sorted((ROOT / "tests").glob("test_*.py")):
    mod = importlib.import_module(mod_path.stem)
    for name, fn in sorted(inspect.getmembers(mod, inspect.isfunction)):
        if not name.startswith("test_") or fn.__module__ != mod.__name__:
            continue
        try:
            if "tmp_path" in inspect.signature(fn).parameters:
                with tempfile.TemporaryDirectory() as d:
                    fn(tmp_path=Path(d))
            else:
                fn()
            passed += 1
            print(f"PASS {mod_path.stem}.{name}")
        except Exception:
            failed += 1
            print(f"FAIL {mod_path.stem}.{name}")
            traceback.print_exc()
print(f"\n{passed} passed, {failed} failed")
sys.exit(1 if failed else 0)
