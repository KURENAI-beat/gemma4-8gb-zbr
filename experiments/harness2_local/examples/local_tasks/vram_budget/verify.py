import sys
from pathlib import Path

ans_path = Path(sys.argv[1])
text = ans_path.read_text(encoding="utf-8", errors="replace") if ans_path.is_file() else ""
ok = ("6840" in text) and ("530" in text)
print(f"vram_budget ok={ok}")
sys.exit(0 if ok else 1)
