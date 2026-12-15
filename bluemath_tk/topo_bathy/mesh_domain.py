"""
Mesh design helpers: the sea domain of an area of interest and a capped size function.

:func:`sea_domain` cuts the land (coastline polygons, e.g. GSHHS) out of an area
of interest, keeping islands above a size as holes: the domain a mesher
(``bluemesh2d``) triangulates, instead of contouring a large raster.
:func:`cap_size_function` caps an element size function inside polygons
(``h = min(hfun, h_max)``): mesher options such as a detail minimum only lower
the floor, so a fine zone in shallow water needs a cap.
"""

from __future__ import annotations

import logging
from collections.abc import Callable
from pathlib import Path

import geopandas as gpd
import numpy as np
import shapely
from shapely.geometry import Polygon

logger = logging.getLogger(__name__)


def sea_domain(
    aoi: Polygon,
    land: str | Path | gpd.GeoDataFrame,
    crs: str,
    min_hole_km2: float = 0.0,
) -> Polygon:
    """
    The sea inside an area of interest: the AoI minus the land, in *crs*.

    The land is clipped to the AoI bounds in lon/lat before it is projected
    (a continent read with a bounding box reaches far outside a UTM zone and
    would project to infinities). Islands smaller than ``min_hole_km2`` are left
    in the sea (dry nodes in the mesh).

    Parameters
    ----------
    aoi : Polygon
        Area of interest in EPSG:4326.
    land : str, Path or geopandas.GeoDataFrame
        Land polygons (e.g. GSHHS full resolution, L1): a file or a frame.
    crs : str
        Output CRS (projected, metres).
    min_hole_km2 : float
        Smallest island kept as a hole.

    Returns
    -------
    Polygon
        The largest sea polygon, islands as holes.
    """
    if not isinstance(land, gpd.GeoDataFrame):
        land = gpd.read_file(land, bbox=aoi.bounds)
    land = land.to_crs("EPSG:4326").make_valid().clip(aoi.bounds).to_crs(crs).make_valid()
    land = land[land.area >= min_hole_km2 * 1e6]
    aoi_proj = gpd.GeoSeries([aoi], crs="EPSG:4326").to_crs(crs).iloc[0]
    sea = shapely.make_valid(aoi_proj.difference(land.union_all()))
    parts = list(getattr(sea, "geoms", [sea]))
    sea = max((p for p in parts if p.geom_type == "Polygon"), key=lambda p: p.area)
    logger.info("sea domain: %.0f km2, %d islands as holes", sea.area / 1e6, len(sea.interiors))
    return sea


def cap_size_function(hfun: Callable, zones: gpd.GeoDataFrame) -> Callable:
    """
    Cap an element size function inside polygons: ``h = min(hfun, h_max)`` in each zone.

    Parameters
    ----------
    hfun : callable
        ``hfun(xy) -> h`` on ``(N, 2)`` coordinates in the zones' CRS.
    zones : geopandas.GeoDataFrame
        Polygons with an ``h_max`` column (m), in the CRS of ``hfun``.

    Returns
    -------
    callable
        The capped size function; keeps ``hfun.bounds`` when it has one.
    """
    polygons = [(g, float(h)) for g, h in zip(zones.geometry, zones["h_max"])]

    def capped(xy: np.ndarray) -> np.ndarray:
        xy = np.atleast_2d(np.asarray(xy, dtype=float))
        h = np.asarray(hfun(xy), dtype=float).reshape(-1).copy()
        for geometry, h_max in polygons:
            xmin, ymin, xmax, ymax = geometry.bounds
            box = (xy[:, 0] >= xmin) & (xy[:, 0] <= xmax) & (xy[:, 1] >= ymin) & (xy[:, 1] <= ymax)
            inside = np.zeros(len(xy), dtype=bool)
            inside[box] = shapely.contains_xy(geometry, xy[box, 0], xy[box, 1])
            h[inside] = np.minimum(h[inside], h_max)
        return h

    if hasattr(hfun, "bounds"):
        capped.bounds = hfun.bounds
    return capped
