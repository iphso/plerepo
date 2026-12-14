"""Geometry, CAD and BIM tools.

- ``geom.dxf``      DXF reading (layers, blocks/INSERT counts with attributes and positions, line
                    lengths per layer, TEXT/MTEXT, $INSUNITS -> pint), nearest-text labelling,
                    takeoff per room polygon, grid-bay labels, and DXF writing.
- ``geom.ifc``      IFC4 via ifcopenshell: read spaces/elements/psets/quantities/bounding boxes,
                    build a minimal valid model by script (IfcModelBuilder), validate.
- ``geom.step_ifc`` dependency-free IFC4 STEP text writer (for containers without ifcopenshell)
                    including a site-layout model writer (buildings as extruded footprints).
- ``geom.clash``    3D clash detection: AABB / OBB / capsule / swept rectangular segments with
                    hard-overlap tolerance and clearance (soft) checks; clash report.
- ``geom.overhead`` overhead-services code check: clear height, stacked-pathway access headroom,
                    sprinkler clear space / obstruction / wide-obstruction, power-telecom separation,
                    PDU dedicated space, per-service connectivity and entry reach.
- ``geom.route``    orthogonal routing (Hanan-grid A* with bend and level-change penalties),
                    MST, rectilinear Steiner heuristic, trunk-and-branch service of rows.
- ``geom.site``     2D site planning with shapely: setbacks, buffers, buildable area, coverage,
                    distance checks, line of sight, rectangle placement, nearest feature.
- ``geom.scan``     laser-scan point clouds: PLY reader, control-point registration to the grid,
                    wall openings / piers / spandrels along a wall line, wall-line detection.
- ``geom.noise``    ISO 9613-2 outdoor sound propagation and simple screening models.

Coordinates are plain numbers with an explicit ``unit`` argument naming their length unit.
"""
