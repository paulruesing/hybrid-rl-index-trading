"""Run the pre-commit privacy checks over the WHOLE tracked tree (see scripts/privacy_checks.py). Exit 1 on any hit."""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent))
import privacy_checks as pc

if __name__ == "__main__":
    hits = pc.scan_tracked(Path(__file__).resolve().parents[1])
    pc.report(hits, sys.stdout)
    print(f"privacy scan: {len(hits)} hit(s)")
    sys.exit(1 if hits else 0)
