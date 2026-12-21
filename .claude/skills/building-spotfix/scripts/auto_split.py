"""Split merged buildings where the evidence is unambiguous, before the rule policy.

usage: python auto_split.py WORKSPACE

Takes candidates with queue == auto (triage.py): every roofprint inside the plan
sits mostly (>= 60%) in its own tax parcel, roofprints cover the plan, and the
roof error is modest. Cuts at nearest-roofprint lines keeping all plan area
(--drop-outside 0), and accepts only if every roofprint got a piece, the solids
are manifold and volume is preserved within 0.5%. Decisions are recorded with
--by rule. Anything that fails goes to split_failed.csv, and rule_policy.py tries it again
with its own split rule.
"""

import csv, json, subprocess, sys
from pathlib import Path

from common import ws_path

HERE = Path(__file__).resolve().parent


def main():
    ws = ws_path(Path(sys.argv[1]))
    cand = [r for r in csv.DictReader((ws / "candidates.csv").open(encoding="utf-8")) if r["queue"] == "auto"]
    done = set()
    if (ws / "ledger.csv").exists():
        done = {r["key"] for r in csv.DictReader((ws / "ledger.csv").open(encoding="utf-8"))}
    back, ok = [], 0
    for r in cand:
        k = r["key"]
        if k in done:
            continue
        p = subprocess.run([sys.executable, HERE / "fix_split.py", ws, k, "--name", "auto_split", "--drop-outside", "0"],
                           capture_output=True, text=True)
        mpath = ws / "fixes" / k / "auto_split" / "metrics.json"
        why = ""
        if p.returncode or not mpath.exists():
            why = "split failed: " + (p.stdout + p.stderr).strip().splitlines()[-1][:120] if (p.stdout + p.stderr).strip() else "split failed"
        else:
            m = json.loads(mpath.read_text())
            vb, va = m["volume_before_m3"], m["volume_after_m3"]
            if not m["manifold"]:
                why = "not manifold"
            elif m["pieces"] != int(r["n_roofprints"]):
                why = f"{m['pieces']} pieces for {r['n_roofprints']} roofprints"
            elif abs(va - vb) > 0.005 * vb:
                why = f"volume {vb} -> {va}"
        if why:
            back.append(dict(key=k, why=why))
            continue
        subprocess.run([sys.executable, HERE / "decide.py", ws, k, "auto_split", "accept", "--by", "rule",
                        "--evidence", f"no image check: {r['n_roofprints']} MassGIS roofprints, each mostly in its own "
                                      f"tax parcel ({r['n_parcels']} parcels), cover the plan",
                        "--reason", "separate buildings on separate parcels; cut at roofprint lines, roof surfaces kept"],
                       check=True, capture_output=True)
        ok += 1
    with (ws / "split_failed.csv").open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, ["key", "why"])
        w.writeheader()
        w.writerows(back)
    print(f"auto-split {ok} of {len(cand)}; {len(back)} left for rule_policy.py")


if __name__ == "__main__":
    main()
