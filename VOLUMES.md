# Architectural volumes  /  Version 4

## Read this first

Start with Northampton-Volumes-v4.html for 24 linked examples. In ArcGIS Pro open GIS/parents.shp and GIS/pieces.shp in a local scene, using absolute heights. Toggle the layers separately because they occupy the same space. Display piece_plans.shp in a map and symbolize KIND. The source is the USGS MA Western B24 Northampton tile 18TXM694687, flown in 2024 and published in 2025. Coordinates are UTM 18N, EPSG 6347, and NAVD88 heights in meters. The PRJ stores the horizontal CRS. The v3 primary envelopes are preserved, with additional triangulation along the cuts. The layer partitions each envelope without claiming how many independent buildings it represents.

### How to link the layers

| Layer or field | Meaning |
| --- | --- |
| parents.shp | One closed MultiPatch per structure. Parent BID and PARENT_ID match the existing v3 BID. |
| pieces.shp | One closed MultiPatch per volume. The sum of VOL_M3 over a group is its parent volume. TOTAL_M3 repeats the group total and must never be summed across pieces. |
| piece_plans.shp | The matching plan projection of each piece. A raised piece overlaps its host in plan only, so do not sum projected areas. |
| joins.shp | Internal ground-reaching cut lines. A raised feature has a fitted lower surface instead. |
| GROUP_KEY | Shared text key on all four layers. Relate parents.GROUP_KEY to pieces.GROUP_KEY, one to many. The EPSG prefix distinguishes projected zones. |
| PARENT_ID | The common 20-character local structure ID. Also useful for linking the v3 diagnostics. |
| PIECE_ID | Unique text ID for each piece. Relate pieces to piece_plans one to one. BID on these layers is the piece ID for compatibility with existing auditing tools. |
| HOST_ID | For RAISED pieces, matches the actual underlying PIECE_ID in the same group. It may reference a wing. Empty for ground-reaching parts. |
| N_PIECES | Expected complete count. Parent QA fields N_SECTION and N_RAISED exclude the single core. N_REPEAT counts repeatable raised hypotheses. |
| SHELL_HASH | Signature of the oriented outer triangle geometry after removing shared interior faces. An integrity check, not a permanent building identifier. |
| STATUS / METHOD | Inherited from the full v3 reconstruction. A SCREENED parent does not validate its decomposition. All splits are hypotheses. |
| LOD_GOAL / OVERHANG | Target 2.2. No overhang geometry is claimed or subtracted. |

Parent IDs use a hash of the candidate bounds. Piece IDs include the projected group, geometric role and normalized plan rounded to 1 mm. Treat these as keys within one acquisition and run configuration. Keep run and acquisition identifiers in your catalog when comparing vintages. Edits to the point cloud, processing settings or footprints can change keys. No parcel, address, occupancy or ownership is inferred.

### ArcGIS Pro

Try this definition query on pieces. The example's parent has a core and four raised volumes, all of which repeated in the thinning test.

```sql
PARENT_ID = 'a16d3dce09dcb70e45f7'
```

Use `KIND = 'RAISED' AND RAISE_TEST = 'REPEATED'` to inspect stronger raised candidates on the supplied QA layers. For reassembly always select every piece of a parent, including less certain features.

An optional ArcPy helper is included with the code. Use an unused output GDB name. It copies the GIS layers, verifies keys, adds indexes and creates ParentPieces and PiecePlans relationships. Check closure in Pro after geodatabase precision snapping. The helper was not run here.

```powershell
& "C:\Program Files\ArcGIS\Pro\bin\Python\Scripts\propy.bat" arcgis_relate.py D:\Pilot\GIS D:\Pilot\Northampton4.gdb
```

See [Esri's Create Relationship Class reference](https://pro.arcgis.com/en/pro-app/3.5/tool-reference/data-management/create-relationship-class.htm).

## Rebuild a parent

Use the original MultiPatch shapefile and its sidecars. The commands below use the v4 Python environment described in README.md. The first verifies all groups without writing. The second rebuilds a single model. The third writes all parents. The prebuilt parents layer already contains these outer shells.

```powershell
python reassemble.py D:\Pilot\GIS\pieces.shp
python reassemble.py D:\Pilot\GIS\pieces.shp --parent a16d3dce09dcb70e45f7 --out D:\Pilot\Single.shp
python reassemble.py D:\Pilot\GIS\pieces.shp --out D:\Pilot\Rebuilt.shp
```

The script groups on GROUP_KEY, verifies counts and host references, welds coordinates on a 0.0000001 m numerical grid and removes oppositely oriented shared triangles. It then checks the shell signature, orientation, closure and volume. The grid is a serialization tolerance, not survey accuracy. A multipatch merge that simply appends faces would leave internal walls. Arbitrary edited, reprojected or re-triangulated copies may fail the signature check. Keep the original exports. Treat incomplete output from any interrupted verification as invalid.

## How the partition works

1. Begin with the paired v3 roof and grade mesh. A STEP uses a proposed v3 height-break line that passed the initial two-part fit screen. V4 uses only that line. The v3 alternative volumes are separate refits and are never added. A WING needs a reentrant corner, improved shape fit and a change of roof slope or height. Up to five ground regions are considered. The largest by plan area is CORE. Additional grade-reaching volumes are SECTION. These are geometric descriptions.
2. Interpolate roof and ground at the same cut locations. Node all affected triangles together and give each common wall a consistent diagonal. This preserves the original exterior, including any interpolated transition across a height break. It cannot correct a wrong original boundary or make a previously smoothed step vertical.
3. For possible roof features, look for connected elevated areas surrounded by returns supporting a local host plane. Require at least 20 elevated returns and 32 supporting returns across at least six of eight azimuth sectors, as well as planar evidence on the high surface. Use an inferred support plane raised by 16 cm to define a separation contour. Test footprint area over 2 m², long plan dimension over 2 m, minimum width 0.95 m and additional height, area and geometry checks. RAISED includes only the volume above the separation surface. Its underside is shared with the host. It is a geometric partition and does not identify a dormer, chimney or rooftop equipment. The 16 cm offset is an experimental modeling choice.
4. Keep one complete core when evidence is inadequate. Check mass balance, topology, positive signed volume and readback. The partition cannot introduce roof detail absent from the input mesh.

## Pilot evaluation

The full 1,302-model Northampton pilot produced 1,686 closed pieces. 993 parents remained single and 309 were subdivided. There were 136 additional grade-reaching sections and 248 raised candidates on 200 parents. All 1,302 exterior hashes matched after reading back the pieces. Reassembly removed 23,104 matching triangle pairs. The largest numerical difference between reassembled and recorded volume was below 0.000001 m³. This measures internal consistency only. Actual building volume and the positions of the separating surfaces remain unverified.

A second run removed one of every four 0.8 m roof sampling cells, then refitted the roofs and repeated the cap search with the parent domain, grade and initial step evidence held fixed. The mean fraction of removed class 6 points across feature records was 25.0%. 148 of 248 candidates repeated with at least 0.50 intersection over union in plan, using one-to-one matches. 100 did not. This is a sensitivity test on detected features. It cannot establish accuracy or recall. A repeatable roof slope or tree artifact may still be misinterpreted. RAISE_IOU records overlap, and RAISE_TEST is N/A for grade-reaching pieces. The original features remain present to preserve the partition.

On the bundled 4.2-million-point strip the same 106 parents and 142 architectural pieces were obtained from one input and three physical LAZ files, including six parents crossing artificial cuts. A two-batch run with volumes and plane outputs skipped all completed owners on restart. All 19 unit tests passed. The standalone GDB importer, GPU execution, true wall location and statewide performance remain untested.

## LoD target

The [refined specification by Biljecki, Ledoux and Stoter, section 4.4.2](https://research.tudelft.nl/files/4377508/Biljecki2016to.pdf#page=16) adds significant roof superstructures to LoD2.2. LoD2.3 explicitly models overhangs beyond 0.2 m. A geometric size screen alone cannot demonstrate compliance. These are target-2.2 models under review. The pilot lacks independent reference measurements for protrusions, occluded extensions and roof superstructures. In particular, small dormers can be missed or blended into the roof. Use simultaneous oblique or terrestrial measurements on a stratified sample to check wall setbacks and roof features before assigning a delivered LoD. Until then the volumes include the possible space under eaves, porches and open canopies.
