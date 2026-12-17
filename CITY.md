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

## Compare CPU and CUDA

The city run now fits the upstream roofs and checks contacts in each window, then smooths and verifies the combined owner once. Previously it also built four temporary architecture folders and discarded them. The Roofer inputs, policy and number of native runs are unchanged.

With a CUDA-compatible CuPy installation (see [README](README.md#four-nvidia-a10gs)), run this in PowerShell from the repository root. Choose a populated tile stem and a fresh benchmark directory. This example uses a separate cache so city cleanup cannot remove the benchmark inputs.

```powershell
python build.py stage lidar\cambridge_nowalls --cache runs\gpu-cache --workers 1
$tile = (Get-ChildItem lidar\cambridge_nowalls\*322693.laz | Select-Object -First 1).BaseName
python benchmark.py runs\gpu-cache $tile runs\gpu-test --city --workers 2 --gpus 0 --repeat 3
Get-Content runs\gpu-test\benchmark.json
```

Use the same worker count on both sides. Start with one worker if memory is tight. For four devices use `--workers 4 --gpus 0 1 2 3` on a machine with enough RAM. The benchmark keeps every run, alternates the order and includes process startup, CUDA setup and transfers. It times reconstruction and consolidated volumes. It excludes staging, Roofer, hybrid selection and final delivery. The optional `--city` mode follows the city commands. The original `--smooth` mode still builds per-window architecture and planes.

Check `outputs_match` and `cpu_over_gpu` in the report. A ratio of 1.10 means GPU elapsed time is CPU time divided by 1.10. Use CUDA only if the ratio is consistently above 1 and outputs agree on representative tiles. The benchmark exits with an error on differences in candidate, mesh or linked volume files, parent membership, shell hashes, piece counts, status or volume. For a fresh city run add `--gpus 0` to the normal command. Keep one backend for the whole run. Completed owners are skipped even if devices change. New runs record the device list and effective reconstruction worker count in each owner's `reconstruction.json`.

A single CUDA block scores each candidate plane directly from packed XYZ values, reducing votes without storing a point-by-plane matrix. Fewer than 65,536 point-plane pairs stay on CPU. If the top two scores differ by at most 0.00005 per point, the entire vote is repeated on CPU. Both cutoffs are provisional. Floating-point arithmetic can still change plane selection. CPU remains the default.

### CPU checks against `5d884ea`

On Linux with Python 3.12, eight alternating pairs of two-worker runs on the same staged synthetic tile took a median **7.40 s before and 6.37 s after** removing the redundant pass. Times include both commands, from `build.py run --grid 2 --halo 250` through `volumes.py --smooth`. The first command changed from `--smooth` to `--contacts`. All 28 consolidated files and 16 per-window files (candidates, meshes, outlines SHP and contact steps) matched byte for byte. This test used 2,822,741 points, 64 parents and 76 pieces. It excludes the native Roofer and delivery steps.

The fixture used an 8 by 8 array of `test_pipeline.scene` clouds with 50 m spacing. For zero-based column i and row j, the roof type cycles through plane, gable, hip, court and step by (i + j) modulo 5. Rotation is 0.1i + 0.2j radians. Keep points with both absolute local coordinates below 25 m before translation, then use `test_pipeline.write` once for the whole tile.

A separate check on 1,731,713 returns from the northern edge of USGS Northampton tile 18TXM694687 reproduced all 28 consolidated files, with 27 parents and 32 pieces. This partial crop used projected X in [694500, 695999) and Y in [4688939, 4689000). In four single-process runs on this crop, the larger plane scoring calls accounted for 1.8–2.0% of reconstruction time including contacts, excluding startup and smoothing. The existing coarse dilation is a separate GPU operation. Both CUDA targets (sm_86 and sm_89) compiled with NVRTC 12.2. GPU throughput and numerical agreement still need hardware tests.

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
