"""Tests for bluemath_tk.topo_bathy.mesh_domain."""

import unittest

import geopandas as gpd
import numpy as np
from shapely.geometry import Polygon, box

from bluemath_tk.topo_bathy.mesh_domain import cap_size_function, sea_domain

UTM = "EPSG:32631"


class TestSeaDomain(unittest.TestCase):
    def test_land_removed_small_islands_kept_in_sea(self):
        aoi = box(2.0, 39.0, 3.0, 40.0)
        land = gpd.GeoDataFrame(
            geometry=[
                box(-10.0, 35.0, 2.3, 45.0),  # a continent reaching far outside the zone
                box(2.6, 39.4, 2.7, 39.5),  # island ~8.5 km x 11 km
                box(2.80, 39.80, 2.801, 39.801),  # rock ~0.01 km2
            ],
            crs="EPSG:4326",
        )
        sea = sea_domain(aoi, land, UTM, min_hole_km2=0.1)
        self.assertTrue(np.isfinite(sea.area))
        self.assertEqual(len(sea.interiors), 1)
        aoi_utm = gpd.GeoSeries([aoi], crs="EPSG:4326").to_crs(UTM).iloc[0]
        west = gpd.GeoSeries([box(2.0, 39.0, 2.3, 40.0)], crs="EPSG:4326").to_crs(UTM).iloc[0]
        self.assertLess(sea.intersection(west).area, 1.0)
        self.assertLess(sea.area, aoi_utm.area - west.area)


class TestCapSizeFunction(unittest.TestCase):
    def test_cap_inside_zone_only(self):
        def hfun(xy):
            return np.full(len(np.atleast_2d(xy)), 100.0)

        hfun.bounds = (0, 0, 10, 10)
        zones = gpd.GeoDataFrame({"h_max": [20.0, 150.0]}, geometry=[Polygon([(0, 0), (5, 0), (5, 5), (0, 5)]), box(6, 6, 9, 9)])
        capped = cap_size_function(hfun, zones)
        np.testing.assert_allclose(capped(np.array([[1.0, 1.0], [7.0, 7.0], [5.5, 1.0]])), [20.0, 100.0, 100.0])
        self.assertEqual(capped.bounds, hfun.bounds)


if __name__ == "__main__":
    unittest.main()
