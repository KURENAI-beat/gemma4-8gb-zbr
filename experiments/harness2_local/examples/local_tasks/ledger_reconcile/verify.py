import sys
from pathlib import Path

ans_path = Path(sys.argv[1])
text = ans_path.read_text(encoding="utf-8", errors="replace") if ans_path.is_file() else ""
ok = "85.15" in text
print(f"ledger_reconcile ok={ok}")
sys.exit(0 if ok else 1)
