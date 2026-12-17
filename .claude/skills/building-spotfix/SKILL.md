---
name: building-spotfix
description: Find and fix badly modelled buildings in a finished eavesdrip run (towers with sagging roofs, row houses merged into one solid, buildings the run missed). Checks each flag against the MassGIS 2025 aerial photo and the LiDAR, applies one of three rule-based rebuilds, accepts only measured improvements, and renders Blender before/afters. Use when asked to spot fix, hand fix, QA or clean up eavesdrip buildings.
---

# Building spot fixes for eavesdrip

You review an eavesdrip city model one building at a time, the way a careful human editor would:
find the worst buildings, **look at the evidence**, apply a rule-based fix, measure it, and
keep only fixes that are right. The scripts do the geometry. Your job is judgement:
is the flag real, which fix fits this building, and did the fix work?

Earlier hand fixing taught three lessons. Follow them:

1. **Look before you fix.** Two of the first six flags were false alarms caused by the
   reference data, not the model. One 2011 roofprint covered two buildings, and a
   real building sat inside a stale roofprint.
2. **Never guess a roof shape.** A gable fitted to a flat-roofed house scored better
   numerically and was still wrong. The aerial photo decides the roof type.
3. **The metric can't prove everything.** Dark roofs drop LiDAR returns, so a low
   error on few cells means little. Say so in your evidence.

## Tools

Every command runs through the launcher, which sets up the Python environment. In PowerShell:

```powershell
$SF = "<skill folder>\scripts\sf.cmd"     # this file's folder + \scripts\sf.cmd
$W  = "<workspace folder>"                # given in your task
& $SF triage.py $W --limit 40
```

| Script | What it does |
|---|---|
| `triage.py W` | Scores every building (model roof vs LiDAR roof, 0.5 m cells) and writes `W\candidates.csv`, worst first. Already run for you if `candidates.csv` exists. |
| `look.py W KEY [--fix NAME] [--pad 15]` | Review sheet PNG with four panels: MassGIS spring 2025 aerial photo (15 cm) with outlines, LiDAR roof heights, model error before, and model error after (with `--fix`). **Open the PNG and look at it.** Red = eavesdrip plans, yellow dashed = 2011 MassGIS roofprints, cyan = tax parcels, blue = fix outlines. In error panels, blue means the model is too low and red means it is too high. |
| `fix_tiers.py W KEY [--tol 1.0] [--min-area 6] [--flat] [--ref top\|dsm] [--footprint plan\|roofprint] [--name N]` | Rebuilds the building as flat height tiers taken from the LiDAR (towers, flat-roofed blocks, podium plus tower). `--flat` gives one flat roof at the median height. It **refuses** a footprint that runs past the LiDAR, and a roof that is mostly sloped (gable, hip, mansard). When it says REFUSED, reject the candidate with that reason; use `--allow-sloped "why"` only if the aerial clearly shows a flat roof. |
| `fix_tiers.py W KEY --from-fix split --piece N --flat` | Rebuilds one piece of an earlier split. Use it only if the aerial photo shows that piece has a flat roof. |
| `fix_tiers.py W RP<id> --flat` | Builds a building the run missed, from its roofprint and the LiDAR surface (`--ref dsm` is the default for RP keys, because missed roofs often lack class 6). Try it without `--flat` too, and keep the better one. |
| `fix_split.py W KEY [--by roofprints\|parcels] [--drop-outside 1.0]` | Cuts a merged solid into buildings at the nearest-roofprint lines, keeping eavesdrip's roof surface. Plan area more than 1 m from every roofprint is dropped (tree lobes); `--drop-outside 0` keeps it. |
| `decide.py W KEY FIX accept\|reject --evidence "..." --reason "..." [--override "..."] [--by NAME]` | Records your decision (`FIX` = `none` rejects a false alarm without running a fix). It refuses an accept that makes MAE worse unless you give `--override` with a reason. `decide.py W --show` lists the decisions so far. |
| `render.py W KEY FIX [--az 225] [--elev 32] [--zoom 1.0]` | Blender before/after PNG in `W\renders\` (about 1 minute). Open it. If the building is hidden or cut off, rerun with another `--az` (direction the camera looks from, in degrees) or `--zoom`. |
| `report.py W --title "..."` | Writes `W\REPORT.md` and `W\out\` (fixed OBJ meshes, outlines). Run it last. |

Every fix writes `W\fixes\KEY\NAME\metrics.json`. It holds `before` and `after` blocks
(`mae_m`, `p90_m`, `bias_m`, `lidar_cover`, `model_cover`), `manifold`, `pieces` and `levels_m`.

## Workflow

1. Read `W\candidates.csv`. Columns: `issues`, `suggested_fix`, `queue`, `mae_m`, `roof_agl_max_m`
   (building height), `sloped_frac` (share of sloped roof), `grid_cover`, `n_roofprints`, `n_parcels`,
   `address`, `severity`. Only rows with `queue` = `agent` need you; `auto` rows are split by
   `auto_split.py` and `none` rows are recorded only. If your task gives you a list of keys, do exactly those.
   Follow the budget in your task. If it gives none, take the 5 worst `tall_bad_roof` or `bad_roof`,
   the 4 worst `merged` and the 3 worst `missed_*` where `suggested_fix` is not `none`.
2. For each candidate:
   1. `look.py W KEY`, then open the PNG. Write down what you see in plain words: roof
      type (flat, gable, hip, mixed), tower or podium, whether neighbours touch, whether the yellow roofprints
      match the buildings in the 2025 photo, and any trees, cranes or demolition.
   2. **Is the flag real?** Reject without fixing (`decide.py W KEY none reject --evidence ... --reason ...`) when:
      * The roofprints are stale or merged. The photo shows a different building layout than the yellow lines.
      * A "merged" building is really one building: one continuous roof with no visible joints that
        spans several parcels (a big commercial block, say). Separate roofs, ridge lines, colours or
        height steps that match the roofprints mean it is truly merged.
      * A missed roofprint shows an empty lot, a parking lot or new construction in the 2025 photo.
      * The building sits at the image edge and is cut off. That is a tile-edge artifact.
   3. Choose the fix:
      * Tall building or flat-roofed block with a large error: `fix_tiers.py`. If the after panel still shows
        big blue or red areas, try `--tol 0.6` (more tiers) or `--tol 1.5` (fewer). Use `--min-area 15` if
        it makes many tiny blocks.
      * Sloped roofs (gables, hips) with a large error: **do not** use tiers or flat. Tiers turn a sloped roof into
        steps. Reject with the reason "sloped roof; needs a better roof fit, not tiers", unless
        tiers clearly beat the model in the after panel **and** in MAE.
      * Merged row or block of separate buildings: `fix_split.py`. Check that each blue piece outline in
        `look.py --fix split` covers one roof in the photo. If the roofprints are wrong but the parcels are right, try
        `--by parcels`.
      * Missed building with height in the LiDAR: `fix_tiers.py W RP<id> --flat` (and a tiers try).
   4. `look.py W KEY --fix NAME`, open it, and compare the after error panel with the before panel.
   5. `decide.py ... accept` only if all of these hold:
      * the photo supports the fix;
      * the after panel has visibly less blue and red on this building;
      * MAE did not get worse (for a split, about the same MAE is fine: the gain is separate buildings);
      * `manifold` is true.
      Otherwise run `decide.py ... reject`. Your evidence must describe the photo, not just repeat the numbers.
3. Unless your task says not to: `render.py` for every accepted fix, and open each render to check that
   the camera shows the building. Then run `report.py W --title "..."`.
5. Finish with a short summary: how many you accepted and rejected, the MAE changes, the false alarms you
   caught, and anything you were unsure of.

## Rules

* Work only inside the workspace. Don't edit the scripts, the eavesdrip run or the source data.
  If a script fails, note the error in your summary and move on to the next candidate.
* Base every accept on what the photo shows. If the photo can't settle it (shadow,
  leaf cover, image edge, a roof you can't read), reject with the reason "needs human check" and say why.
* The photo is from spring 2025 and the LiDAR from June 2022. A building that appears in one but not the
  other is a change between surveys, not a model error. Reject it and say so.
* Sloped roofs (gable, hip, mansard, gambrel) are never fixed with tiers or flat blocks. Reject them as
  "sloped roof; needs a roof fit". A split is fine on sloped roofs, because it keeps eavesdrip's roof.
* Several agents may work in one workspace at the same time on different keys; touch only your keys.
* Be brief and concrete in `--evidence`: "flat roof with rooftop plant room, 2 levels; podium on SE side",
  not "looks good".

## Audit mode (second opinion)

When your task says AUDIT, you review decisions another agent made instead of making new ones. For each key:
open `W\looks\KEY__FIX.png` (run `look.py W KEY --fix FIX` if it is missing), read the ledger row
(`decide.py W --show` or `W\ledger.csv`), and check the claims against the photo. If the decision is right, leave
it. If it is wrong, record the opposite decision with `decide.py W KEY FIX reject|accept --by auditor --evidence "..."
--reason "audit: ..."`. The history keeps both decisions.
