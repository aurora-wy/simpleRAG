"""Read old replies only. No searches, no labels, no inferred accuracy."""
import csv
from io import StringIO
from pathlib import Path
import json
import tarfile
from collections import Counter
import sys

from solution import parse_reply

ROOT = Path(__file__).resolve().parents[1]


def main():
    old = ROOT / "runs/phase5/plans.csv"
    if len(sys.argv)>1:
        with tarfile.open(sys.argv[1]) as f:
            text = f.extractfile("runs/phase5/plans.csv").read().decode("utf-8-sig")
    elif old.is_file():
        text = old.read_text(encoding="utf-8-sig")
    else:
        print("Phase 5 plans unavailable. Skipping optional retrospective.")
        return
    qs = {r["id"]: r["question"] for r in json.loads((ROOT/"data/public.json").read_bytes())["questions"]}
    qs.update({r["item"]["id"]:r["item"]["question"] for r in
               json.loads((ROOT/"data/investigation.json").read_bytes())["cases"]})
    rows = []
    for r in csv.DictReader(StringIO(text)):
        if r["route"] not in ("A","B"):
            continue
        _, q, status = parse_reply(r["raw"], qs[r["id"]])
        rows.append(dict(suite=r["suite"],route=r["route"],id=r["id"],old_fallback=int(r["fallback"]),
                         new_fallback=int(status=="fallback"),raw=r["raw"],recovered_terms=q))
    if not rows:
        print("No Phase 5 A/B rows")
        return
    print("Phase 5 parser only:",len(rows),Counter((r["old_fallback"],r["new_fallback"]) for r in rows))
    dest=ROOT/"runs/phase6/parse_audit.csv"
    dest.parent.mkdir(parents=True,exist_ok=True)
    with dest.open("w", encoding="utf-8-sig",newline="") as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)


if __name__=="__main__":
    main()
