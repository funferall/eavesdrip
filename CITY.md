# Cambridge city run and agent spot fixes

Scripts in `city/` run eavesdrip on every Cambridge LiDAR tile and then repair the worst buildings with a cheap model (gpt-6-luna through the Codex CLI), audited by a stronger one (gpt-6-sol). Outputs go to `runs/city/`, which is not tracked.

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

## Spot fixes: `.claude/skills/building-spotfix` and `city/spotfix_city.py`

```powershell
python city/spotfix_city.py --sessions 2 --budget 60
```

1. **prepare.py --owner --mosaic** reads one owner and stitches the neighbours' grids (bounds plus 200 m), so buildings that cross a tile edge keep their LiDAR. It also loads the neighbours' plans, so their buildings are not reported as missed.
2. **triage.py** scores every building against the class 6 roof (0.5 m cells) and flags candidates. Only buildings mostly on Cambridge tax parcels are flagged. Each candidate is routed to `queue`:
   * `agent`: luna looks at it.
   * `auto`: a rule splits it.
   * `none`: recorded only. This covers sloped roofs that need a roof fit, footprints outside the LiDAR, and demolished buildings.
3. **auto_split.py** splits merged row houses without an agent. It does this only when every MassGIS roofprint sits at least 60% in its own parcel, the roofprints cover the plan, and the roof error is under 0.8 m. Every roofprint must get a piece, the result must be manifold, and volume must stay within 0.5%.
4. **luna batches** take 12 keys per Codex session, with several sessions at once. The agent uses `look.py`, which shows the 2025 aerial, the LiDAR and the error. It then runs the fix and records it with `decide.py --by luna`. `decide.py` refuses an accept that is not manifold or makes the error worse.
5. **sol audit** covers every risky accept plus a random 10%: added buildings, low roof cover, sloped roofs and big splits. Sol overturns decisions with `--by sol`, and `ledger_history.csv` keeps both decisions.
6. `city/merge_city.py` writes `final.city.json` per owner (schema-valid CityJSON 2.0.1) and `final/cambridge_buildings.gpkg`. `city/gallery_city.py` and `city/preview_city.py` make the gallery and a 3-D viewer.

`fix_tiers.py` refuses two cases. It refuses footprints with less than 95% of their area inside LiDAR grids; this happened in luna's first trial at Rindge & Latin, where the tool invented a slab at the tile edge. It also refuses roofs where more than 35% of the cells slope 12–60°; in the same trial the hipped roof at 1341 Mass Ave became a ziggurat. PR #2's `tiers.py` has its own fit gate: 60% of returns within 0.4 m of a tier, and error within 0.20 m of V7. Both reject pitched roofs.

## What we learned (16 Dec 2026)

* **Memory on 16 GB:** 4 GIS workers with 8 Roofer jobs was too much. Running the pipeline and the spot fixes at the same time was also too much, even with 1 worker. The spikes come from loading a 50–75 MB CityJSON while luna sessions each load their workspace. Claude Code stopped its background jobs three times. Run the pipeline first and the spot fixes after it.
* **Speed:** tiles took 6–13 min with 2 workers and 18–20 min with 1 worker. Roofer is about half of that.
* **Non-Cambridge tiles:** about a third of the tiles are mostly Belmont, Watertown, Arlington or Somerville. They are needed as neighbours, but they cost no spot-fix work.
* **Cost:** luna cost $0.14 for 8 sessions and Sol $0.39 for 3 audits on the first tiles.
  * On 322693, luna made 42 decisions.
  * Sol audited 16 of them and overturned 3, all added "missed" buildings whose height the LiDAR did not support.
* **Missed roofprints:** most are stale MassGIS roofprints for buildings that are gone or under trees. luna rejected them correctly.
