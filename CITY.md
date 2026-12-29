# Cambridge city run

Scripts in `city/` run eavesdrip on every Cambridge LiDAR tile, repair the worst buildings with free rules, merge, and paint. Outputs go to `runs/city/`, which is not tracked. [README.md](README.md) has the overview and the commands.

## Pipeline: `city/run_city.py`

```powershell
$env:ROOFER_EXE = "C:\...\roofer-1.0.0\bin\roofer.exe"
python city/run_city.py --workers 1 --jobs 2
```

* Same steps as `runs/run_cambridge_block.sh`: stage, run, volumes, roof lines, prepare, infill, Roofer, hybrid finish, export, validate. It runs owner by owner, column by column, on the 24 wall-filtered tiles in `lidar/cambridge_nowalls` (see CAMBRIDGE_WALLS.md).
* Point cache: only the tiles the current owner and the next one need are kept (at most 9 tiles, about 5 GB). Re-staging a tile takes about 5 s.
* For each owner it keeps `owners/<tile>/distribution/{parents.city.json, plans.gpkg, quality.csv, audit.json, validation.json}`, `grids/{dem,dsm,roof_agl}.tif`, the logs, the timings and `policy.txt`. The 2–3 GB work folder is deleted.
* Restartable: owners with a `DONE` file are skipped.
* Policy: `--policy roofer-first` (default) reproduces the first 13 tiles. The script works with the code before and after the regular policy (PR #2: one Roofer run, `hybrid_finish.py --repeat`). It passes `--runs 2`, `--repeat` and `--no-straighten` where needed, so roofer-first stays roofer-first. It refuses to mix policies across tiles unless `--allow-mixed` is given. To use `--policy regular`, rerun the whole city.

## Spot fixes: `city/spotfix_city.py` and `.claude/skills/building-spotfix`

```powershell
python city/spotfix_city.py            # every finished owner whose neighbours are finished
python city/merge_city.py
```

1. **prepare.py --owner --mosaic** reads one owner and stitches the neighbours' grids (bounds plus 200 m), so buildings that cross a tile edge keep their LiDAR. It also loads the neighbours' plans, so their buildings are not reported as missed.
2. **triage.py** scores every building against the class 6 roof (0.5 m cells) and flags candidates. Only buildings mostly on Cambridge tax parcels are flagged. Each candidate gets a `queue`:
   * `auto`: a clean split (next step).
   * `rule`: rebuilt and judged by `rule_policy.py`.
   * `none`: recorded only. This covers missed roofprints with a sloped top (often trees), footprints outside the LiDAR, and demolished buildings.
3. **auto_split.py** splits merged row houses when every MassGIS roofprint sits at least 60% in its own parcel, the roofprints cover the plan, and the roof error is under 0.8 m. Every roofprint must get a piece, the result must be manifold, and volume must stay within 0.5%. Splits it cannot finish go to the next step.
4. **rule_policy.py** rebuilds every `rule` candidate and keeps a fix only on measured evidence (rules in the skill's SKILL.md). Vegetation comes from the near-infrared band of the 2025 orthos, which `spotfix_city.py` downloads into `paint/_downloads/2025` (paint reuses them). Decisions go to `ledger.csv` through `decide.py --by rule`; rejected missed roofprints go to `qa_missed.geojson`.
5. **merge_city.py** writes `final.city.json` per owner (schema-valid CityJSON 2.0.1) and `final/cambridge_buildings.gpkg`, with the `qa_missed` layer. `city/gallery_city.py` and `city/preview_city.py` make a gallery and a 3-D viewer.

A person can overrule any decision with `decide.py ... --by <name>`; the rules never overwrite it.

`fix_tiers.py` refuses two cases. It refuses footprints with less than 95% of their area inside LiDAR grids; this happened in luna's first trial at Rindge & Latin, where the tool invented a slab at the tile edge. It also refuses roofs where more than 35% of the cells slope 12–60°; in the same trial the hipped roof at 1341 Mass Ave became a ziggurat. PR #2's `tiers.py` has its own fit gate: 60% of returns within 0.4 m of a tier, and error within 0.20 m of V7. Both reject pitched roofs.

## Agents versus rules (21 Dec 2026)

The 18 Dec run used paid AI agents for the `rule` queue: luna (gpt-6-luna through the Codex CLI) made the fixes and sol audited them, for $10.16. `rule_policy.py` then re-decided the same 662 buildings for free and agreed on 90%: merged 95%, roofs 86% (same median roof error after the fix, 0.52 m), missed buildings 80%. Agent and rule outcomes differ on 68 buildings, 0.2% of the city. Their only real edge was recognising parking lots and real buildings in the photo, which the `qa_missed` layer now leaves to a person. The agent code was removed; `city/spotfix_review.py` rebuilds the comparison page from the 18 Dec ledgers in `runs/city/spotfix_review/`.

## What we learned (16 Dec 2026)

* **Memory on 16 GB:** 4 GIS workers with 8 Roofer jobs was too much. Running the pipeline and the spot fixes at the same time was also too much, even with 1 worker. Claude Code stopped its background jobs three times. Run the steps one after another.
* **Speed:** tiles took 6–13 min with 2 workers and 15–26 min with 1 worker. Roofer is about half of that.
* **Non-Cambridge tiles:** about a third of the tiles are mostly Belmont, Watertown, Arlington or Somerville. They are needed as neighbours, but they cost no spot-fix work.
* **Missed roofprints:** most are stale MassGIS roofprints for buildings that are gone or under trees, so most missed candidates are rightly rejected.
