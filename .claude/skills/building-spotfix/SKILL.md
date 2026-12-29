---
name: building-spotfix
description: Find and fix badly modelled buildings in a finished eavesdrip run (towers with sagging roofs, row houses merged into one solid, buildings the run missed) with free fixed rules on the LiDAR, MassGIS roofprints and parcels, and the 2025 orthos; no API calls. Accepts only measured improvements, lists missed buildings for a person to check, and renders Blender before/afters. Use when asked to spot fix, QA or clean up eavesdrip buildings.
---

# Building spot fixes for eavesdrip

The scripts score every building against the LiDAR, flag the bad ones, rebuild them with
one of four rule-based fixes and keep a fix only when the measurements say it is better.
No agent or API is involved. On Cambridge the rules matched the paid agents' decisions on
90% of 662 buildings, and gave the same roof error where both rebuilt a roof
(`city/spotfix_review.py` shows the comparison).

## Run it

Every command runs through the launcher, which sets up the conda environment. In PowerShell:

```powershell
$SF = "<skill folder>\scripts\sf.cmd"
$W  = "<workspace folder>"
& $SF prepare.py $W --owner <run folder> --roofprints <structures.shp> --parcels <parcels.shp> [--mosaic <owners>]
& $SF triage.py $W
& $SF auto_split.py $W
& $SF rule_policy.py $W --ortho <2025 orthos .vrt>
& $SF report.py $W --title "..."
```

For a whole city, `python city/spotfix_city.py` runs these steps for every owner tile, and then
`python city/merge_city.py` applies the decisions.

| Step | What it does |
|---|---|
| `triage.py` | Scores every building: model roof against LiDAR class 6 on 0.5 m cells. Writes `scores.csv` and `candidates.csv`, worst first. `queue` is `auto` (clean split), `rule` (rule_policy decides) or `none` (recorded only: missed roofprints with a sloped top, footprints outside the LiDAR, demolished buildings). |
| `auto_split.py` | Splits merged row houses when each MassGIS roofprint sits mostly in its own parcel. Splits it cannot finish go to `rule_policy.py`. |
| `rule_policy.py` | Rebuilds and judges every `rule` candidate (table below). Writes `ledger.csv`, `rule_ledger.csv` with the measurements, and `qa_missed.geojson`. |
| `report.py` | Writes `REPORT.md` and `out\` (fixed OBJ meshes, outlines). |
| `render.py W KEY FIX` | Blender before/after PNG in `renders\` (about 1 minute). |

## The rules

| Flag | Fix | Accepted when |
|---|---|---|
| Merged buildings | `fix_split.py` at roofprint lines, all plan area kept | manifold, at least 2 pieces, each at least 15 m², roof MAE and p90 not worse |
| Bad or tall roof | `fix_tiers.py`, flat tiers from the LiDAR; it refuses sloped roofs and footprints past the LiDAR | MAE falls by 20% and 0.25 m, p90 not worse, under 25% vegetation |
| Sloped roof, MAE 0.5 m or more | `fix_slopes.py`, one fitted roof per wing (shed, gable, hip, mansard, gambrel) | same as bad roofs: MAE falls by 20% and 0.25 m, p90 not worse, under 25% vegetation |
| Missed roofprint | `fix_tiers.py --flat` and tiers on the DSM, the better one | at least 70% stands 2.5 m above ground in the LiDAR, under 20% vegetation, fit MAE at most 1 m, at least 15 m² |

Vegetation is NDVI > 0.2 from the near-infrared band of the 4-band 2025 orthos. Sloped roofs
(gable, hip, mansard) are never rebuilt as tiers; `fix_slopes.py` fits them. It does not model dormers or
chimneys, and it is a fallback: where Roofer's roof was accepted it is usually the better one. Missed
roofprints with a sloped top are left to a person, because more than half of tree crowns fit a sloped roof
within 1 m.

## Checking by hand

Missed buildings are where the rules are weakest: they add some paved lots and skip real
buildings with patchy LiDAR. `qa_missed.geojson` (and the `qa_missed` layer of the city
GeoPackage) lists every missed roofprint the rules declined, with its reason. A person checking
one:

1. `look.py W KEY` writes a review sheet: the 2025 photo with outlines, LiDAR heights and the model
   error. Red = eavesdrip plans, yellow dashed = MassGIS roofprints, cyan = parcels; in the
   error panels blue is too low and red too high.
2. Build a fix if the photo shows a building: `fix_tiers.py W KEY --flat` (or without `--flat`),
   `fix_slopes.py W KEY` for a sloped roof,
   or `fix_split.py W KEY [--by parcels]` for a merged one. `look.py W KEY --fix NAME` shows the result.
3. Record it: `decide.py W KEY FIX accept|reject --by <your name> --evidence "what the photo shows"
   --reason "..."`. `decide.py` refuses an accept that is not manifold or makes MAE worse. The rules
   never overwrite a decision made by someone else.

Be careful with dates. The photo is from spring 2025 and the LiDAR from June 2022, so a building
that appears in only one of them changed between surveys; it is not a model error.
