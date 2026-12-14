# Northampton  /  version 3

## Open the demonstration

Open Northampton-Geometry-v3.html in a browser. Drag either side to rotate both views. Turn off triangle edges to inspect shading. Examples 1 and 3 compare primary meshes across versions. Examples 2 and 4 compare a v3 primary model with an experimental partition. Example 5 shows a split that increased error. Each pair is a selected example, with the full evaluation below.

In an ArcGIS Pro local scene, start with GIS/solids.shp using absolute elevation. Coordinates are UTM Zone 18N, EPSG 6347, in meters. The source uses NAVD88 heights in meters. The shapefile projection file specifies horizontal coordinates only. Do not drape the models onto terrain. Retain all shapefile sidecars.

| GIS layer | Function |
| --- | --- |
| solids | Primary closed MultiPatch envelopes. One BID per candidate. |
| outlines | Matching LiDAR roof plans. No external polygons. |
| roof_planes | 8,062 selected PolygonZ faces. PITCH_DEG is inclination from horizontal. ASPECT_DEG is downslope clockwise from grid north, −1 for nearly flat faces. PLAN_M2 is horizontal area, SURFACE_M2 is fitted surface area. MAX_DEV_M measures deviation from the mesh, not field accuracy. |
| creases | 15,609 individual PolylineZ segments between adjacent extracted planes. RIDGE and VALLEY describe fold direction, including hips, with no assumption about building identity. Look up each plane by BID and PLANE_ID. |
| steps | 58 possible breaks from sharp changes in elevation. A line alone does not imply a party wall. |
| part_solids and part_outlines | 100 alternative parts for 50 parent models. Join PARENT_ID to BID on solids. Every part is for review. Never add these to the parent count or volume. |

First try the filter `MASK_TEST = 'LOWER_ERROR'` on steps. This returns 28 candidates, or 56 records on the parts layer. ONE_MAE_M and TWO_MAE_M are held-out mean absolute errors in meters. HIGHER_ERROR marks one reproducible case with worse predictions. NO_LINE, DIFFERENT_LINE and REJECTED denote failed repetitions. UNTESTED includes lines without a viable pair. SHIFT_M measures Hausdorff distance between fitted line segments on full and reduced data. No label establishes independent building identity.

## Measured results

This is the same development tile used for v2, USGS 3DEP MA Western B24 18TXM694687, flown in 2024 and published in 2025. The full 39,389,431-return cloud was processed in four CPU ownership windows with 250 m halos. The comparison uses the same 1,302 IDs as the v2 single-window pilot. All 1,302 primary and 100 alternate MultiPatches passed topology and signed volume readback, including after merging windows. There are 1,229 primary REVIEW flags, 73 SCREENED objects and 72 deferred rows at the missing outer neighbors. Deferred rows can repeat across windows. Classification omissions, false positives and touching roofs remain possible.

| Metric | V2 | V3 |
| --- | ---: | ---: |
| Roof triangles | 765,415 | 502,920 |
| Plan area in contiguous planar patches | 42.2% | 61.4% |
| Median of per-roof hidden-point MAE | 16.12 cm | 16.16 cm |
| 90th percentile of per-roof MAE | 57.90 cm | 57.91 cm |
| Mean of per-roof MAE | 24.84 cm | 24.77 cm |

The same masks produced 1,266 successful paired interior tests and 13 incomplete fills in each version. Another 23 primary solids were ineligible. No successful case worsened by over 2 cm in per-roof MAE, and nine improved by over 2 cm. The median absolute per-object modeled volume change was 0.012%, the 95th percentile was 0.083%, and the maximum was 1.19%. These measurements test stability against v2 and missing returns. Neither model has survey-verified wall positions or volumes.

Plane coverage uses one extraction rule applied to both meshes. It excludes isolated triangles, groups below 2 m² and faces with over 15 mm vertical deviation from one fitted plane. It measures how much horizontal area has a compact planar representation. It does not measure the share of correctly identified architectural features. A large isolated triangular facet may be excluded. Remaining areas are still covered by the solid.

## How the geometry is fitted

Of the 1,079 previous mixed meshes, 20 became full analytic surfaces, 189 used adaptive triangulation, 808 used local planar patches and 62 kept the original mesh. Review flags remain even when the geometry is cleaner.

1. Fit supported roof planes as in v2. For a complex shape, try continuous combinations of convex and concave roof surfaces. Node the plane intersections, dissolve regions belonging to the same plane and retriangulate the active regions.
2. If that fails, try matching vertices to locally supported planes. Retain boundary nodes and reinsert interior points until the proposed heights at omitted original nodes agree within 9 cm. Check deviations at original triangle centers.
3. A more local option snaps supported nodes within 9 cm of a plane, then removes redundant interior nodes on those faces. Dormers and irregular pieces can remain triangulated.
4. Accept changes only with reduced triangle count, closed geometry, volume within 2% and bounded fit changes. Limits on increases in mean, median and 90th percentile absolute errors are 8, 9 and 35 mm. This is a fitting constraint. Hidden heights are excluded when refitting test cases.
5. Export contiguous planes across shared edges with normal changes below 0.15 degrees. Creases require an angle above 7 degrees and projected segment length of at least 35 cm.

## Touching roofs and height breaks

Detect abrupt differences above 1.1 m between closely spaced building returns. Search for straight changes along dominant footprint directions with a small angular correction. Test a full chord across the parent in approximately 1.25 m cross sections. Require consistent direction and coverage, at least four agreeing sections, a median extrapolated jump of at least 1.35 m, and viable areas on both sides. Only the strongest qualifying line is retained. Candidates with courtyards, too few points, over 120,000 class 6 returns in the bounding box or plan area under 75 m² are skipped. Smaller discontinuities, attached buildings with matching rooflines and multiple party walls are outside this detector's scope.

Both parts reuse the parent grade. Their plans must partition the parent, each must close independently, total modeled volume must change by at most 5%, and the near-line residual must improve. The initial screen clips residuals at 1.5 m. The hidden-strip test uses unclipped errors. Of 58 proposed lines, six failed a roughness check and two had insufficient improvement. The other 50 are alternatives.

For these 50, remove a 1.36 m wide band centered along the break, extending 1.65 m on either side of it. Hold the parent footprint fixed, detect the line again and compare one roof with two on the same withheld returns within 1.15 m of the original break. Require a replacement line within 0.85 m Hausdorff distance. 29 repeated successfully. 17 lost their line, three found a different one and one failed the subsequent fit screen. On the 29 matched tests the median per-case MAE fell from 0.683 m to 0.400 m. 28 improved and one worsened. The improvement is conditional on selection and successful redetection. A height break may indicate an attached garage, addition, level change or two separate buildings. Keep the original parent until the identity question is resolved.

## Remaining validation

The 106 primary meshes, 21 wall alternatives and four proposed parts in the bundled strip matched exactly after cutting it into three physical LAZ files. Six primary bounds crossed a cut. A two-batch run with all three optional layers enabled completed and skipped finished owners on restart. All 13 unit tests passed. GPU throughput, Windows behavior, ArcGIS geodatabase snapping, other flights and actual volume accuracy remain untested. Before statewide use, assess the same metrics on held-out dense row houses, industrial blocks, hillsides and heavy canopy, including non-detections. Independently identify overhangs, additions and party walls in a contemporaneous sample. Record false splits and missed buildings separately from geometric residuals.
