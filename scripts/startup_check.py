from __future__ import annotations

import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
SRC_PATH = REPO_ROOT / "src"
if str(SRC_PATH) not in sys.path:
    sys.path.insert(0, str(SRC_PATH))

from measured_rag.startup import run_startup_checks  # noqa: E402


def main() -> int:
    checks = run_startup_checks()
    for check in checks:
        print(f"{check.status:16} {check.name}: {check.message}")
    return 0 if all(check.status in {"PASS", "WARNING", "NOT APPLICABLE"} for check in checks) else 1


if __name__ == "__main__":
    raise SystemExit(main())