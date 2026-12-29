import sys
from pathlib import Path

ans_path = Path(sys.argv[1])
text = ans_path.read_text(encoding="utf-8", errors="replace") if ans_path.is_file() else ""
ok = ("192" in text) and ("11" in text) and ("64" in text) and ("0" in text) and ("184" not in text)
print(f"arith_704 ok={ok}")
sys.exit(0 if ok else 1)
