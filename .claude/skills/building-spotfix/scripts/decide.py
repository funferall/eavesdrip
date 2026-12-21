"""Record an accept/reject decision for a fix in WORKSPACE/ledger.csv.

usage: python decide.py WORKSPACE KEY FIX accept|reject --evidence "..." --reason "..."
       (FIX = none rejects a false-alarm flag without running a fix)
       python decide.py WORKSPACE --show

--evidence: what the review sheet or the rule measured (aerial, LiDAR, error panels), in your words.
--reason: why this fix is right or wrong for this building.
One row per KEY: a new decision replaces the old one. accept is refused when the
fix is not manifold, or when it makes roof MAE worse by more than 0.05 m, unless
--override "why" is given (e.g. a split that fixes grouping, not height).
"""

import argparse, csv, datetime, json
from pathlib import Path

from common import Lock, ws_path

COLS = ["key", "fix", "decision", "by", "method", "mae_before_m", "mae_after_m", "p90_before_m", "p90_after_m",
        "pieces", "evidence", "reason", "override", "time"]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("ws", type=Path)
    ap.add_argument("key", nargs="?")
    ap.add_argument("fix", nargs="?")
    ap.add_argument("decision", nargs="?", choices=["accept", "reject"])
    ap.add_argument("--evidence", default="")
    ap.add_argument("--reason", default="")
    ap.add_argument("--override", default="")
    ap.add_argument("--show", action="store_true")
    ap.add_argument("--by", default="reviewer", help="who decided: 'rule' or the reviewer's name")
    a = ap.parse_args()
    ws = ws_path(a.ws)
    led = ws / "ledger.csv"
    rows = list(csv.DictReader(led.open(encoding="utf-8"))) if led.exists() else []
    if a.show:
        for r in rows:
            print(f"{r['key']:<24} {r['fix']:<12} {r['decision']:<7} MAE {r['mae_before_m']} -> {r['mae_after_m']}  {r['reason'][:70]}")
        return
    if not (a.key and a.fix and a.decision):
        ap.error("KEY FIX accept|reject required")
    if len(a.evidence) < 15 or len(a.reason) < 10:
        ap.error("give --evidence (what the images show) and --reason")
    if a.fix == "none":
        if a.decision != "reject":
            raise SystemExit("FIX none is only for rejecting a false alarm without a fix")
        m = dict(method="none", before={}, after={}, pieces=0, manifold=True)
    else:
        m = json.loads((ws / "fixes" / a.key / a.fix / "metrics.json").read_text())
    b, f = m["before"].get("mae_m"), m["after"].get("mae_m")
    if a.decision == "accept" and not a.override:
        if not m.get("manifold"):
            raise SystemExit("refused: fix is not manifold")
        if b is not None and f is not None and f > b + 0.05:
            raise SystemExit(f"refused: MAE gets worse ({b} -> {f}); reject it, or --override with a reason")
    row = dict(key=a.key, fix=a.fix, decision=a.decision, by=a.by, method=m["method"], mae_before_m=b,
                     mae_after_m=f, p90_before_m=m["before"].get("p90_m"), p90_after_m=m["after"].get("p90_m"),
                     pieces=m.get("pieces"), evidence=a.evidence, reason=a.reason, override=a.override,
                     time=datetime.datetime.now().isoformat(timespec="seconds"))
    with Lock(led):
        rows = list(csv.DictReader(led.open(encoding="utf-8"))) if led.exists() else []
        prev = [r for r in rows if r["key"] == a.key]
        rows = [r for r in rows if r["key"] != a.key] + [row]
        with led.open("w", newline="", encoding="utf-8") as fh:
            w = csv.DictWriter(fh, COLS, extrasaction="ignore")
            w.writeheader()
            w.writerows(rows)
        hist = ws / "ledger_history.csv"
        new = not hist.exists()
        with hist.open("a", newline="", encoding="utf-8") as fh:
            w = csv.DictWriter(fh, COLS + ["replaced"], extrasaction="ignore")
            if new:
                w.writeheader()
            w.writerow(dict(row, replaced=prev[0]["decision"] + " by " + prev[0].get("by", "?") if prev else ""))
    print(f"{a.decision} {a.key} {a.fix}: MAE {b} -> {f}")


if __name__ == "__main__":
    main()
