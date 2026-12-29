import importlib.util
import sys
from pathlib import Path

ws = Path(sys.argv[2])
sol = ws / "solution.py"
if not sol.is_file():
    print("missing solution.py")
    sys.exit(1)
spec = importlib.util.spec_from_file_location("solution", sol)
mod = importlib.util.module_from_spec(spec)
spec.loader.exec_module(mod)
uniq, cnt = mod.dedup_and_count([3, 1, 3, 2, 1, 3])
ok = (uniq == [3, 1, 2]) and (cnt == {3: 3, 1: 2, 2: 1})
print(f"python_dedup ok={ok}")
sys.exit(0 if ok else 1)
