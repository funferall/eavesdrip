# Northampton | Roofer 1.0 vs Eavesdrip V7

These scripts test a second roof engine on the same LiDAR-derived parent outlines. Keep V7 as the source of linked parts and the owner of each building. The alternative layer is for review. A changed parent has different geometry from the sum of the V7 pieces. Do not use V7 pieces to reassemble an edited roof.

## What to open

In the pilot download load **hybrid/trial.shp** as a multipatch layer at absolute elevations in ArcGIS Pro. The pilot uses NAD83(2011) UTM 18N, EPSG 6347, with NAVD88 heights in metres. Check the vertical reference in Pro. Each parent appears once. Use SOURCE to select ROOFER_V7BASE or V7. DECISION identifies the reason for each fallback. PARENT_ID and GROUP_KEY are the original keys. Do not add overlapping versions together.

The native folder contains unmodified CityJSONSeq output from Roofer and a derived MultiPatch layer limited to the buildings that passed our per-solid checks. The original roofprints are in input. Join scores.csv by PARENT_ID. The e and r columns refer to Eavesdrip and Roofer respectively. Height errors are in metres and volumes in cubic metres. The gap runs are artificial stress tests. Never insert the synthetic LAS into an observational cache.

## Windows reproduction

Start with [PILOT7.md](PILOT7.md). Use Python 3.12 and the existing requirements. Install the [official Roofer 1.0.0 CLI](https://github.com/3DBAG/roofer/releases/tag/v1.0.0) separately, retaining its share directory. This example assumes the existing staged tile in cacheFull, owner folders in pilot7 and combined V7 architecture in smooth7. Use a new output directory for each run. The masked experiment requires one matching source tile. A normal production trial can omit the mask steps and supply multiple input paths, including halo tiles, for each set of owner polygons.

~~~powershell
$py = ".\.venv\Scripts\python.exe"
$exe = "D:\Tools\roofer\bin\roofer.exe"
$laz = "D:\Lidar\USGS_LPC_MA_Western_B24_18TXM694687.laz"
& $py -m unittest discover -v
& $py roofer_trial.py prepare inputs pilot7 --mask $laz
& $py roofer_trial.py native inputs raw $exe $laz
& $py roofer_score.py inputs cacheFull smooth7 raw full
& $py roofer_trial.py baseline inputs v7gap cacheFull --mask
& $py roofer_trial.py native inputs rawGap $exe inputs\masked.las
& $py roofer_score.py inputs cacheFull v7gap rawGap gap --mask
& $py roofer_review.py inputs cacheFull full gap smooth7 v7gap raw rawGap Roofer.html
~~~

The optional fixed-outline V7 timing run is `roofer_trial.py baseline inputs refit cacheFull`. This starts from the saved polygons rather than the original candidate neighborhoods. For the comparison with full observations we used the delivered V7 solids. Rerunning from polygons alone changes some coordinates and grade fits.

### Test infill on hidden patches

~~~powershell
& $py roofer_trial.py native inputs rawFineGap $exe inputs\masked.las --retry --precise
& $py roofer_score.py inputs cacheFull v7gap rawFineGap fineGap --mask
& $py roofer_infill.py inputs cacheFull v7gap inputs\masked.las estimates.las --masked
& $py roofer_trial.py native inputs rawFillGap $exe inputs\masked.las estimates.las --retry --precise
& $py roofer_score.py inputs cacheFull v7gap rawFillGap fillGap --mask
& $py roofer_common.py gap fineGap fillGap common.csv
~~~

### Build a trial layer for the original survey

~~~powershell
& $py roofer_infill.py inputs cacheFull smooth7 $laz proxies.las
& $py roofer_trial.py native inputs live $exe $laz proxies.las --retry --precise
& $py roofer_trial.py native inputs live2 $exe $laz proxies.las --retry --precise
& $py roofer_score.py inputs cacheFull smooth7 live liveScores
& $py roofer_hybrid.py inputs smooth7 live liveScores hybrid --repeat live2
~~~

The synthetic file has the LAS synthetic bit set and only provides heights predicted by the corresponding V7 model. The grid spacing is 1/3 m and candidates must be at least 0.65 m inside a roof and 0.70 to 3.25 m from observed building returns. Withheld survey heights enter scoring only. Keep the original staged cache outside any folders scanned by Roofer. Use the exact scores, native output and V7 files from the same run. These comparison tools hold one batch in memory.

## Measurements

Roofer 1.0.0 bb2a85a ran on Linux using four jobs, default class 2 and class 6 handling and LoD2.2. The USGS MA_Western_B24 tile 18TXM694687 contains 39,389,431 points. Only retained owner polygons were submitted. No imagery, parcel data, withheld roof heights or existing roof polygons from another vintage were added. This tests reconstruction conditional on the V7 outlines. It cannot measure missed buildings or wall positions.

* **Full observations.** Of 1,302 inputs, Roofer skipped 39. Our converter rejected 55 for edge topology, 43 for degenerate faces and 17 for invalid projected faces. These are pipeline checks on the exported representation, not a formal val3dity assessment. Each solid is checked separately. Multiple solids per parent are possible in the native layer. Of 1,148 scored parents, Roofer had lower mean absolute vertical residual on 819. Median building residual was 15.31 cm for Roofer and 18.47 cm for V7 on 3,655,891 common interior points. Roofer had no roof hit on a further 38,363 samples. The median number of triangulated roof faces dropped from 261.5 to 51. The median absolute volume difference was 2.97%, reaching 12.22% at the 90th percentile. Neither volume is ground truth.
* **Gap test.** We removed 450,726 building returns in 1,283 disks centered at approximate poles of inaccessibility. Radii were 75% of inscribed radius, capped at 3 m. Radii below 1.35 m were excluded. The outlines were fixed before masking. The native-only comparison had 1,081 scored parents with at least 25 common returns and median errors of 14.31 cm for V7 and 42.48 cm for Roofer. Holding the sample fixed across all variants left 1,031 parents and 367,055 points with complete coverage. Their median errors were 14.29 cm for V7, 42.56 cm native, 42.53 cm with revised settings alone and 12.96 cm after supplying V7 estimates. The last won against V7 on 561 of 1,031. Point-weighted errors were 24.54, 57.21, 57.21 and 23.85 cm. A circular missing patch is only a proxy for canopy occlusion.
* **Settings.** The retry switch passes --no-clear-insufficient. The precise switch passes --no-simplify and --cj-scale 0.00001 0.00001 0.00001. Smaller output rounding increments imply no increase in survey accuracy. With both settings the full-data conversion passed 1,220 parents. In the unmasked hybrid experiment 1,690 estimated points were added across 72 parents. The corresponding masked experiment used 198,484 estimates. These are distinct experiments.
* **Runtime.** Roofer took 101.4 s from raw LAZ to CityJSONSeq. A separate V7 refit with four CPU workers took 64.7 s from a staged cache to JSONL. Timing scopes differ and some jobs overlapped. Neither includes all statewide stages. The comparison used no A10G. Test actual EC2 throughput before deployment.
* **Repeatability.** The test strip contained 106 parent outlines. A second native run on the same file changed the face coordinates or membership of 23 models. Six input files changed 26 versus the first run, four of eight crossing cuts. Each run skipped four. A single reconstruction worker also varied. The optional roofer_stage.py utility writes normalized class 2/6 XYZ in stable order for a fixed bounding box with halo. The one-file and six-file staged inputs produced identical LAS bytes, but even with a very high density ceiling two reconstructions still differed on 25 models. Do not assume a split alone caused the changes. Comparing the same geometry twice is a screen, not a guarantee of deterministic future results.

## Trial acceptance

The hybrid script checks the repeat export before adopting an alternate roof. It accepts only a single standard, supported, closed shell with at least 25 paired interior hits, at most 2% missing hits and no increase in mean absolute error. It allows up to 2.5 cm extra 90th percentile error. It fits the V7 grade plane to the lower faces, requires 2 mm agreement at those vertices and substitutes that plane at Roofer ground vertices. Upper vertices must remain at least 25 cm above grade. Changes over 5% by volume revert to V7. These are pilot thresholds. The final layer is read back for connectivity, vertex links, directed edge pairing, positive volume, ID uniqueness and stored volume. These checks cannot establish absence of all self-intersections or verify LoD2.2 compliance. Maintain review flags and verify in ArcGIS Pro. Native parents and the comparison viewer use the original Roofer ground heights.

[Method paper](https://arxiv.org/abs/2201.01191) · [Roofer documentation](https://3dbag.github.io/roofer/) · [3DBAG viewer](https://3dbag.nl/en/viewer)

## Hybrid results and limits

The two full-data adapted runs agreed exactly on the exported solid signatures for 910 of 1,302 parents. These signatures compare the ordered polygon rings and surface labels, allowing changes to feature order and ring starting points. Even sub-centimetre changes count. The first run produced 1,220 convertible parents, of which 338 failed exact repeat agreement. Of the 563 candidates passing the other screens, 183 failed repeat agreement. The delivered trial therefore uses 380 Roofer roofs on V7 bases and keeps 922 complete V7 solids. All 1,302 passed the read-back checks. Median absolute volume change for the 380 edited parents was 2.63%.

Example 01 in the native comparison is a major visual improvement, but its adapted repeat varied and the trial falls back to V7. Example 02 illustrates grade bias. Native Roofer gave 2,167.4 m³ vs 1,641.1 m³ in V7. Area-weighted mean roof elevations differed by 4 cm while the native base was 2.30 m lower on average. The adapted candidate on local grade gave 1,617.1 m³. The base choice is an assumption.

The scores subfolders full and gap use native defaults. Wide adds retry, precise adds retry and fine export, fillgap includes synthetic estimates for the masked case, and live uses the unmasked survey plus synthetic estimates. The files common.csv and common.json compare only completely covered test disks. The native and hybrid layers are alternatives, not separate structures. All tests concern this one tile and a strip from it. Test on a separate acquisition before selecting production thresholds.
