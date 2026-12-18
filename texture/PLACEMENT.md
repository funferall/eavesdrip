# Placement and QA

## Global coordinates

Use the [grid-mode command](README.md#cambridge-example) on finished parents. The source must declare a projected NAD83(2011) CRS in metres and NAVD88 height in metres. The geodatabase stays in that compound CRS. For Kendall the codes are EPSG 6348 and 5703. No shift is applied to the orthos, survey records or DEM on disk.

For every vertex, including the ground preview, the exporter inverts the projection and evaluates the [NOAA GEOID18](https://geodesy.noaa.gov/GEOID/GEOID18/) CONUS grid using PROJ. It adds the signed separation to the NAVD88 height to get a NAD83(2011) ellipsoidal height. It transforms that 3D coordinate into ITRF2014 geocentric metres using the coordinate epoch, then expresses it relative to the local east, north and up axes. The tileset transform restores the global coordinates. The converter uses those Cartesian coordinates as WGS 84 ECEF for I3S. This is an approximation at the realization level. Web viewers typically have no coordinate epoch setting.

The default epoch of 2010.0 matches the NAD83(2011) reference epoch. Select the global comparison epoch deliberately. The imagery acquisition date alone does not determine it. Grid mode rejects a different grid digest, missing coverage and incompatible survey systems. It disables ballpark transformations. The grid digest, transformation and epoch are recorded in run.json. The grid is supplied locally and needs no network service during export.

## Control checks

Run the following from the repository root to exercise the real grid.

```sh
curl -fLO https://cdn.proj.org/us_noaa_g2018u0.tif
EAVESDRIP_GEOID18="$PWD/us_noaa_g2018u0.tif" python -m unittest -v test_placement
```

The five numerical controls in test_placement.py span the center and corners of Kendall. Compare with [NOAA NCAT](https://geodesy.noaa.gov/api/ncat/llh?lat=42.367949&lon=-71.091923&inDatum=nad83%282011%29&outDatum=nad83%282011%29) and the [NGS geoid service](https://geodesy.noaa.gov/api/geoid/ght?lat=42.367949&lon=-71.091923&model=14). They agreed within 1 mm per projected axis and 1 mm in geoid separation. The [published Westford WES2 antenna reference point](https://noaa-cors-pds.s3.amazonaws.com/coord/coord_14/wes2_14.coord.txt) checked the frame transformation within 0.5 mm in 3D at epoch 2010.0. These checks establish numerical agreement. Field accuracy also depends on survey registration, terrain modeling and the scene's reference frame.

At (327750, 4692750) the separation is approximately −27.766 m. At zero NAVD88 height the complete change from the legacy −28.4 m export is 0.270 m west, 1.059 m north and 0.581 m down. Adding only the difference in separations would miss the frame change.

## Ground contact

The reference surface connects DEM pixel centers using the NE to SW diagonal. Each perimeter check visits all intersections with rows, columns and diagonals. On a planar triangle, the difference along each straight segment is linear, so these include the residual extrema. Intermediate samples verify DEM support. New profile vertices are retained where needed to keep the vertical interpolation error within 0.005 m before encoding. Adjacent wall and floor triangles share the splits. Roof elevations and existing horizontal positions are fixed. Floor interiors can slope and do not model underground construction. The display's simplified blocks and overviews use their own outlines.

A candidate with missing support, excessive displacement, an ambiguous floor, flipped wall triangles or a failed mesh check keeps its original geometry and receives a review reason. A fit in one representation does not guarantee a fit in another. Use the `solid`, `detail` and `overview` sections of contact.json separately. Use Buildings for original volumes and survey attributes. Buildings_Fitted includes FIT_STATE, REASON, maximum absolute gaps BEFORE_M and AFTER_M where available, and recomputed VOL_M3.

The 5 mm target is relative to this triangulated DEM. It excludes compression, coordinate rounding and renderer resampling. Different DEM dates, interpolation schemes, terrain simplification and scene offsets can all introduce visible gaps. Use absolute heights and the matching elevation surface. The preview uses the native samples beside foundations. Filled preview voids are never used to fit buildings.

## Kendall rerun

This placement test used all 1,351 archived parent multipatches from the original [Kendall run](KENDALL.md) at GDB precision. It reconstructed the plans from the projected floors, so the display outlines can differ from the earlier Roofer input plans. It reused the original reconstruction, reran wall filtering on the checksum-verified USGS tile and rebuilt the 0.5 m terrain with 8,918,419 valid samples. The four original ortho ZIP checksums matched. The exporter estimated lean and wall color again.

| Representation | Fitted | Review | Median of maximum gap per fitted building before | Maximum gap after fitting |
|---|---:|---:|---:|---:|
| Closed multipatches | 1,279 | 72 | 0.228 m | ≤ 0.005 m |
| Detailed display | 1,265 | 86 | 0.232 m | ≤ 0.005 m |
| Overview display | 1,276 | 75 | 0.401 m | ≤ 0.005 m |

The fitted solid profiles had 634,123 checks including repeated edge endpoints. The source and fitted solids had identical upward-facing roof triangles for all 1,279 accepted fits. The exporter left 42 solids unchanged to prevent wall inversions, 25 because a shift exceeded 1.5 m, three for missing DEM support, one for a shared roof vertex and one for ambiguous wall geometry. All counts describe this tile and the limits above. They do not certify every building against field measurements.

The export took 241.9 seconds after input preparation, including 12.1 seconds to load and fit the solids. All 75 GLBs (58 detail, 16 overview, one terrain preview) passed Khronos validation before and after compression with zero errors or warnings. The SLPK hierarchy, 74 texture atlases and package checks passed. Across all three representations, 117 distinct parents have at least one review flag.

The original GDB class matched 1,050,674 archived oriented triangles. The fitted class retained all 1,351 IDs and 1,326,260 triangles, with a maximum per-axis read-back difference under 0.000006 m. All 1,279 adjusted solids passed closed-mesh checks on read-back. Two unchanged review records already had degenerate triangles in the archived GDB, `c2f361abc690e5f218d0` and `6a8d2c9e75dc6dbe1485`. The latter also has a repeated directed edge. Keep them under review. This test did not include native ArcGIS Pro inspection.
