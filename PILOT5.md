# Northampton | Linked building volumes, pilot 5

USGS MA Western B24 tile 18TXM694687, flown in 2024 and published in 2025. UTM zone 18N, NAD83(2011), EPSG 6347. NAVD88 heights in metres. PRJ files describe the horizontal CRS. These are experimental models, with no independent survey of the inferred buildings. For comparison with the earlier pilot, the same tile is used throughout.

## ArcGIS Pro

1. Add parents.shp to a local scene using absolute heights. Toggle pieces.shp separately. Both occupy the same space. Group pieces by GROUP_KEY. PARENT_ID is the original envelope ID. PIECE_ID identifies a part within the run, HOST_ID points from a raised part to its supporting solid. Keep acquisition and version identifiers when combining inventories.
2. Add changes.shp to a map and symbolize FORM. Select AUDIT = 'WORSE' to review the 16 edits with increased audit error. BEFORE_CM and AFTER_CM are pointwise mean absolute height differences. Positive GAIN_CM means better agreement. DELTA_M3 is the change in that piece. The change polygon covers the revised piece. The evaluation domain for a raised piece is the original, generally larger plan.
3. piece_plans.shp contains all 1,686 plans. Raised plans overlap supporting plans by design. joins.shp carries candidate cuts to grade. Piece KIND describes CORE, SECTION or RAISED. EVIDENCE records a new shape on accepted edits. MONOPITCH, LEVEL and GABLE describe geometry only. LEVEL includes shallow slopes. METHOD and STATUS refer to the earlier envelope screen. See parents.csv for flags and refined. The QA files retain rejected trials.
4. Sum VOL_M3 once per piece, or use VOL_M3 once per parent. Never sum the repeated TOTAL_M3 field. Measurements give the volume under the roof outline above local grade. Lean, tree cover, roof overhangs and grade can bias dimensions. No parcels or older roofprints were used. A group does not establish occupancy or ownership.
5. From the separate code package, run arcgis_relate.py with this folder and a new geodatabase path in the ArcGIS Pro Python environment. For an independent Esri closure test use arcgis_check.py and an unused output feature class with 3D Analyst. Work with the original pieces.shp for exact reassembly. Geodatabase snapping can change coordinates.

## What changed

112 single-part roofs and 18 projections across 14 other parents were revised. 1,176 parent shells remained unchanged. New raised solids share complete triangle interfaces with their hosts. All parent and piece MultiPatches passed edge, vertex link, winding and positive-volume checks on readback. All groups reassembled with matching shell hashes. See report.json. These tests do not certify freedom from all self-intersections, survey accuracy or LoD2.2 compliance. 1,229 parent candidates retain REVIEW and 73 retain SCREENED. Screened does not mean field verified.

Audit points were separated for the new fits only. Earlier detection, interfaces, proposals and baseline meshes use the full cloud. For accepted projections, pooled absolute vertical error at 662 audit points went from 35.38 to 25.79 cm. One feature worsened by 0.08 cm. For accepted main roofs, the change was 27.52 to 27.25 cm at 52,157 points, with 15 roofs worsening. Results describe selected edits on one pilot tile. Absolute volume accuracy still needs reference measurements.

volumes.jsonl preserves the linked meshes in their measured positions. Within each piece the first ROOF_N triangles cover its top. The remaining triangles can include differently triangulated bases, walls and interfaces. Keep every face for reassembly. Exact 3D comparisons require all coordinates, including Z. The cap base is a fitted interface, not a measured surface under the cap.
