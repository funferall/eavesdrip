"""Spot-fix every finished Cambridge owner tile with luna, audited by sol.

Runs alongside run_city.py. For each owner whose neighbours are finished:
prepare (stitched grids) -> triage -> auto_split -> luna batches (parallel codex
sessions) -> sol audit of risky accepts + a random 10%. Restartable: state lives in
runs/city/spotfix/<owner>/ (prepared.ok, batches/*.keys, *.done).

usage: python spotfix_city.py [--sessions 4] [--budget 75] [--batch 12]
"""

import argparse, csv, json, os, random, re, shutil, subprocess, sys, time
from pathlib import Path

E = Path(__file__).resolve().parents[1]  # repository root
CITY = E / "runs" / "city"
OWNERS = CITY / "owners"
SPOT = CITY / "spotfix"
SKILL = E / ".claude" / "skills" / "building-spotfix"
SF = SKILL / "scripts" / "sf.cmd"
PY = sys.executable
CODEX_HOME = Path.home() / ".codex-luna"
PRICES = {"gpt-6-luna": (0.10, 0.01, 0.125, 0.50), "gpt-6-sol": (2.0, 0.20, 2.5, 10.0)}  # in, cached, write, out per 1M
MB = E / "massgis"
REFS = ["--roofprints", MB / "structures/cambridge/structures_poly_49.shp",
        "--parcels", MB / "parcels/cambridge/L3_SHP_M049_Cambridge/M049TaxPar_CY26_FY27.shp",
        "--assess", MB / "parcels/cambridge/L3_SHP_M049_Cambridge/M049Assess_CY26_FY27.dbf"]
START = time.time()
# The budget covers the whole campaign, not one process: a restart keeps the
# first start time so sessions before it still count. Delete the file to reset.
_start = SPOT / "budget_start.txt"
if _start.exists():
    START = float(_start.read_text())
elif __name__ == "__main__":
    SPOT.mkdir(parents=True, exist_ok=True)
    _start.write_text(str(START))


def log(msg):
    line = f"{time.strftime('%H:%M:%S')} {msg}"
    print(line, flush=True)
    with open(CITY / "spotfix.log", "a", encoding="utf-8") as f:
        f.write(line + "\n")


def spend():
    """Cost of codex sessions started since this orchestrator began (from rollout files)."""
    tot, by = 0.0, {}
    root = CODEX_HOME / "sessions"
    for f in root.rglob("*.jsonl"):
        if f.stat().st_mtime < START - 60:
            continue
        model, usage = None, None
        for line in f.open(encoding="utf-8", errors="ignore"):
            if '"turn_context"' in line and model is None:
                m = re.search(r'"model":"([^"]+)"', line)
                model = m.group(1) if m else None
            if '"token_count"' in line and '"total_token_usage"' in line:
                try:
                    usage = json.loads(line)["payload"]["info"]["total_token_usage"]
                except Exception:
                    pass
        if not usage or model not in PRICES:
            continue
        pi, pc, pw, po = PRICES[model]
        c, w = usage["cached_input_tokens"], usage.get("cache_write_input_tokens", 0)
        i = max(usage["input_tokens"] - c - w, 0)
        cost = (i * pi + c * pc + w * pw + usage["output_tokens"] * po) / 1e6
        tot += cost
        by[model] = by.get(model, 0) + cost
    return tot, by


def owner_xy(stem):
    code = stem.split("_")[-1][5:]
    return int(code[:3]), int(code[3:])


def ready_owners():
    stems = sorted(p.stem for p in (E / "lidar" / "cambridge_nowalls").glob("*.laz"))
    xs = sorted({owner_xy(s)[0] for s in stems})
    ys = sorted({owner_xy(s)[1] for s in stems})
    gi = {s: (xs.index(owner_xy(s)[0]), ys.index(owner_xy(s)[1])) for s in stems}
    inv = {v: k for k, v in gi.items()}
    done = {s for s in stems if (OWNERS / s / "DONE").exists()}
    if ARGS.only:
        # Trials: the named owners alone; the mosaic uses whichever neighbours exist.
        return [s for s in stems if s in done and any(s.endswith(o) for o in ARGS.only)], len(done), len(stems)
    out = []
    for s in stems:
        i, j = gi[s]
        nb = [inv[(i + a, j + b)] for a in (-1, 0, 1) for b in (-1, 0, 1) if (a or b) and (i + a, j + b) in inv]
        if s in done and all(n in done for n in nb):
            out.append(s)
    return out, len(done), len(stems)


def run(args, **kw):
    return subprocess.run([str(a) for a in args], capture_output=True, text=True, **kw)


def prepare(owner):
    W = SPOT / owner
    if (W / "prepared.ok").exists():
        return
    W.mkdir(parents=True, exist_ok=True)
    r = run([PY, SKILL / "scripts/prepare.py", W, "--owner", OWNERS / owner, "--mosaic", OWNERS, *REFS])
    if r.returncode:
        raise RuntimeError(r.stdout[-800:] + r.stderr[-800:])
    t = run([PY, SKILL / "scripts/triage.py", W, "--limit", 0])
    a = run([PY, SKILL / "scripts/auto_split.py", W])
    log(f"{owner[-11:]} prepared: {t.stdout.strip().splitlines()[-1] if t.stdout.strip() else t.stderr[-300:]} | "
        f"{a.stdout.strip()}")
    cand = [r for r in csv.DictReader((W / "candidates.csv").open(encoding="utf-8")) if r["queue"] == "agent"]
    extra = {r["key"] for r in csv.DictReader((W / "agent_extra.csv").open(encoding="utf-8"))} if (W / "agent_extra.csv").exists() else set()
    allc = {r["key"]: r for r in csv.DictReader((W / "candidates.csv").open(encoding="utf-8"))}
    decided = {r["key"] for r in csv.DictReader((W / "ledger.csv").open(encoding="utf-8"))} if (W / "ledger.csv").exists() else set()
    keys = [k for k in [r["key"] for r in cand] + [k for k in extra if k in allc] if k not in decided]
    B = W / "batches"
    B.mkdir(exist_ok=True)
    for n in range(0, len(keys), ARGS.batch):
        (B / f"luna_{n // ARGS.batch:03d}.keys").write_text("\n".join(keys[n:n + ARGS.batch]))
    (W / "prepared.ok").write_text(str(len(keys)))


def luna_prompt(W, keys, by="luna"):
    allc = {r["key"]: r for r in csv.DictReader((W / "candidates.csv").open(encoding="utf-8"))}
    lines = []
    for k in keys:
        r = allc[k]
        sug = r["suggested_fix"] if r["suggested_fix"] not in ("auto_split", "") else "split"
        lines.append(f"- {k}: issues={r['issues']}; suggested={sug}; mae={r.get('mae_m') or '-'} m; "
                     f"height={r.get('roof_agl_max_m') or '-'} m; sloped_frac={r.get('sloped_frac') or '-'}; "
                     f"roofprints={r['n_roofprints']}; parcels={r['n_parcels']}; {r['address'][:70]}")
    return f"""Building spot fixes, BATCH mode, on an eavesdrip model of Cambridge, MA.
Read the skill fully and follow it: {SKILL / 'SKILL.md'}
In PowerShell: $SF = "{SF}"; $W = "{W}"
Your keys (do exactly these, nothing else; other agents work in the same workspace on other keys):
{chr(10).join(lines)}
For each key: look.py, open the PNG and look; decide whether the flag is real; run the fix (the suggestion
is a hint, the photo decides); look.py --fix, open it; then decide.py with --by {by}. False alarms: decide.py KEY none reject.
If a script says REFUSED, reject with that reason. Do NOT run render.py or report.py.
Finish with one line per key: KEY decision fix MAE-before -> MAE-after."""


def luna_keys(W, keys):
    """Keys still to fix: not already decided (a batch cut short is resumed, not
    redone), and with --no-new no missed roofprints (new buildings)."""
    led = W / "ledger.csv"
    decided = {r["key"] for r in csv.DictReader(led.open(encoding="utf-8"))} if led.exists() else set()
    kinds = {r["key"]: r["kind"] for r in csv.DictReader((W / "candidates.csv").open(encoding="utf-8"))}
    drop = [k for k in keys if k in decided or (ARGS.no_new and kinds.get(k) == "missed_roofprint")]
    return [k for k in keys if k not in drop], drop


def audit_keys(W):
    led = W / "ledger.csv"
    if not led.exists():
        return []
    rows = [r for r in csv.DictReader(led.open(encoding="utf-8")) if r.get("by") == "luna"]
    risky, rest = [], []
    for r in rows:
        m = {}
        mp = W / "fixes" / r["key"] / r["fix"] / "metrics.json"
        if mp.exists():
            m = json.loads(mp.read_text())
        shp = m.get("shape", {})
        if r["decision"] == "accept" and (r["key"].startswith("RP") or m.get("allow_sloped")
                                           or shp.get("sloped_frac", 0) > 0.2 or shp.get("roof_cover", 1) < 0.6
                                           or (m.get("method") == "split" and m.get("dropped_m2", 0) > 50)):
            risky.append(r["key"])
        else:
            rest.append(r["key"])
    rnd = random.Random(W.name)
    sample = rnd.sample(rest, max(1, round(0.1 * len(rest)))) if rest else []
    return risky + sample


def sol_prompt(W, keys):
    return f"""AUDIT mode (second opinion) for building spot fixes on an eavesdrip model of Cambridge, MA.
Read the skill fully, especially 'Audit mode': {SKILL / 'SKILL.md'}
In PowerShell: $SF = "{SF}"; $W = "{W}"
Audit exactly these keys, decided by another agent (luna): {', '.join(keys)}
For each: open W\\looks\\KEY__FIX.png (or KEY.png for a reject with FIX none); run look.py if missing. Check luna's
evidence and decision in W\\ledger.csv against the aerial photo and the error panels. Only when luna was wrong,
record the corrected decision with decide.py ... --by sol. Watch especially for sloped roofs given tiers or flat
blocks, fixes that invent geometry where there is no LiDAR, splits that cut one building into parts, and missed
buildings that are not in the 2025 photo.
Finish with one line per key: KEY upheld|overturned and why (max 15 words)."""


def kill_tree(p):
    """codex.cmd runs node under cmd.exe: kill the whole tree, not just the shell."""
    if p.poll() is None:
        subprocess.run(["taskkill", "/T", "/F", "/PID", str(p.pid)], capture_output=True)


def launch(model, prompt, out, effort="medium"):
    out.parent.mkdir(parents=True, exist_ok=True)
    env = dict(os.environ, CODEX_HOME=str(CODEX_HOME))
    f = open(out.with_suffix(".log"), "w", encoding="utf-8")
    p = subprocess.Popen([shutil.which("codex.cmd") or "codex", "exec", "-m", model, "--skip-git-repo-check", "--sandbox", "danger-full-access",
                          "-c", f"model_reasoning_effort={effort}", "-o", str(out.with_suffix(".md")), "-"],
                         stdin=subprocess.PIPE, stdout=f, stderr=subprocess.STDOUT, env=env, cwd=str(SPOT),
                         shell=False, text=True)
    p.stdin.write(prompt)
    p.stdin.close()
    return p, f, time.time()


def main():
    global ARGS
    ap = argparse.ArgumentParser()
    ap.add_argument("--sessions", type=int, default=4)
    ap.add_argument("--budget", type=float, default=75.0)
    ap.add_argument("--batch", type=int, default=12)
    ap.add_argument("--root", type=Path, help="trial root: spotfix/ and spotfix.log go here (default runs/city)")
    ap.add_argument("--owners", type=Path, help="folder of owner folders, also the grid mosaic (default ROOT/owners)")
    ap.add_argument("--only", nargs="+", help="spot-fix just these owners (suffix match), ignoring neighbour readiness")
    ap.add_argument("--fixer", default="gpt-6-luna", choices=sorted(PRICES), help="model for the fix batches")
    ap.add_argument("--no-audit", action="store_true", help="skip the sol audit pass")
    ap.add_argument("--max-batches", type=int, help="stop after this many fix batches")
    ap.add_argument("--no-new", action="store_true",
                    help="fix existing buildings only: drop missed-roofprint keys (the fixer would invent buildings)")
    ARGS = ap.parse_args()
    global CITY, OWNERS, SPOT
    if ARGS.root:
        CITY = ARGS.root.resolve()
        OWNERS, SPOT = CITY / "owners", CITY / "spotfix"
    if ARGS.owners:
        OWNERS = ARGS.owners.resolve()
    SPOT.mkdir(parents=True, exist_ok=True)
    running = {}  # done-marker path -> (proc, file, t0)
    last_cost = 0
    while True:
        ready, ndone, ntotal = ready_owners()
        for o in ready:
            try:
                prepare(o)
            except Exception as e:
                log(f"{o[-11:]} prepare failed: {e}")
                (SPOT / o).mkdir(parents=True, exist_ok=True)
                (SPOT / o / "prepared.ok").write_text("failed")
        # Work list: luna batches first, then sol audits for owners whose luna batches are all done.
        todo = []
        for o in ready:
            B = SPOT / o / "batches"
            if not B.exists():
                continue
            lb = sorted(B.glob("luna_*.keys"))
            if ARGS.max_batches is not None:
                lb = lb[:ARGS.max_batches]
            for k in lb:
                done = k.with_suffix(".done")
                if not done.exists() and str(done) not in running:
                    todo.append(("luna", o, k))
            if (lb and all(k.with_suffix(".done").exists() for k in lb) and not (B / "sol.planned").exists()
                    and not ARGS.no_audit):
                keys = audit_keys(SPOT / o)
                for n in range(0, len(keys), 15):
                    (B / f"sol_{n // 15:03d}.keys").write_text("\n".join(keys[n:n + 15]))
                (B / "sol.planned").write_text(str(len(keys)))
            for k in sorted(B.glob("sol_*.keys")):
                done = k.with_suffix(".done")
                if not done.exists() and str(done) not in running:
                    todo.append(("sol", o, k))
        # Reap finished sessions.
        reaped = False
        for d, (p, f, t0) in list(running.items()):
            if p.poll() is not None or time.time() - t0 > 3600:
                kill_tree(p)
                f.close()
                Path(d).write_text(f"exit {p.returncode} after {(time.time() - t0) / 60:.1f} min")
                del running[d]
                reaped = True
                log(f"finished {Path(d).parent.parent.name[-11:]} {Path(d).stem} ({(time.time() - t0) / 60:.1f} min)")
        cost, by = spend()
        if cost - last_cost > 0.5:
            log(f"spend ${cost:.2f} {json.dumps({k: round(v, 2) for k, v in by.items()})}")
            last_cost = cost
        over = cost >= ARGS.budget
        if over and running:
            # Hard cap: a session in flight would overshoot the budget.
            for d, (p, f, t0) in list(running.items()):
                kill_tree(p)
                f.close()
                Path(d).write_text(f"killed at budget ${cost:.2f}")
                del running[d]
            log(f"BUDGET ${ARGS.budget:.2f} reached (${cost:.2f}); killed running sessions")
        while todo and len(running) < ARGS.sessions and not over:
            kind, o, k = todo.pop(0)
            W = SPOT / o
            keys = [x for x in k.read_text().split() if x]
            if kind == "luna":
                keys, dropped = luna_keys(W, keys)
                if dropped:
                    log(f"{o[-11:]} {k.stem}: skipped {len(dropped)} ({', '.join(dropped)})")
                if not keys:
                    k.with_suffix(".done").write_text("nothing left to fix")
                    continue
                p = launch(ARGS.fixer, luna_prompt(W, keys, ARGS.fixer.split("-")[-1]), W / "batches" / "out" / k.stem)
            else:
                p = launch("gpt-6-sol", sol_prompt(W, keys), W / "batches" / "out" / k.stem)
            running[str(k.with_suffix(".done"))] = p
            log(f"started {kind} {o[-11:]} {k.stem} ({len(keys)} keys)")
        all_ready = (ndone == ntotal and len(ready) == ntotal) or bool(ARGS.only and ready)
        # A batch just reaped may complete an owner whose sol audit is planned next pass.
        if all_ready and not todo and not running and not reaped:
            break
        if over and not running:
            log(f"BUDGET reached (${cost:.2f}); stopping")
            break
        time.sleep(30 if not ARGS.only else 10)
    cost, by = spend()
    log(f"ALL SPOT FIXES DONE, spend ${cost:.2f} {by}")


if __name__ == "__main__":
    main()
