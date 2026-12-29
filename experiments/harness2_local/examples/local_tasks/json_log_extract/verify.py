import json
import sys
from pathlib import Path

ws = Path(sys.argv[2])
rp = ws / "report.json"
if not rp.is_file():
    print("missing report.json")
    sys.exit(1)
data = json.loads(rp.read_text(encoding="utf-8"))
ok = (data.get("error_500_count") == 4) and (data.get("top_endpoint") == "/v1/chat/completions")
print(f"json_log_extract ok={ok} data={data}")
sys.exit(0 if ok else 1)
