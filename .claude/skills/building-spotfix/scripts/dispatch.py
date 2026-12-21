"""sf.cmd entry: run scripts/<argv[1]> with the remaining arguments."""
import runpy, sys
from pathlib import Path

here = Path(__file__).resolve().parent
name = sys.argv[1] if len(sys.argv) > 1 else ""
target = (here / name).resolve()
if target.parent != here or target.suffix != ".py" or not target.exists():
    sys.exit("usage: sf.cmd SCRIPT.py ARGS  (scripts: prepare, triage, auto_split, rule_policy, look, fix_tiers, fix_split, decide, render, report)")
sys.path.insert(0, str(here))
sys.argv = [str(target)] + sys.argv[2:]
runpy.run_path(str(target), run_name="__main__")
