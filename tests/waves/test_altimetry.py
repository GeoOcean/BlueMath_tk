import shutil
import tempfile
import unittest
from pathlib import Path

import numpy as np
import pandas as pd
import xarray as xr

from bluemath_tk.waves.altimetry import (
    altimeter_near,
    altimeter_near_points,
    altimeter_passes,
    SquareGrid,
    altimeter_in_box,
    collocate,
    grid_passes,
    haversine_km,
    open_altimeter,
    screen_with_nadir,
)


def _write_store(path: Path) -> None:
    """Two 1-degree cells (lat 53, lon 3 and 4), obs sorted by cell then time."""

    t0 = np.datetime64("2010-01-01T10:00:00")
    # cell (53, 3): one pass of 5 points near (3.9, 53.5), one far point
    lon_a = np.array([3.90, 3.91, 3.92, 3.93, 3.94, 3.05])
    lat_a = np.array([53.50, 53.51, 53.52, 53.53, 53.54, 53.05])
    time_a = t0 + np.array([0, 1, 2, 3, 4, 3600], dtype="timedelta64[s]")
    # cell (53, 4): a pass 2 h later (one bad flag, one shallow, one fill depth)
    lon_b = np.array([4.05, 4.06, 4.07, 4.08, 4.09])
    lat_b = np.array([53.50, 53.50, 53.50, 53.50, 53.50])
    time_b = t0 + np.array([7200, 7201, 7202, 7203, 7204], dtype="timedelta64[s]")
    obs = {
        "longitude": np.r_[lon_a, lon_b].astype("float32"),
        "latitude": np.r_[lat_a, lat_b].astype("float32"),
        "time": np.r_[time_a, time_b].astype("datetime64[ns]"),
        "hs": np.r_[[2.0, 2.1, 2.2, 1.9, 2.0, 5.0], [3.0, 3.1, 9.0, 2.9, 3.0]].astype(
            "float32"
        ),
        "flag": np.r_[[1, 1, 2, 1, 1, 1], [1, 1, 3, 1, 1]].astype("int8"),
        "depth": np.r_[[-30] * 6, [-30, -30, -30, -5, -32000]].astype("float32"),
        "dist2coast": np.full(11, 40.0, dtype="float32"),
        "satellite": np.r_[[7] * 6, [11] * 5].astype("int8"),
    }
    lat_cell = np.arange(-90, 90, dtype="int16")
    lon_cell = np.arange(0, 360, dtype="int16")
    start = np.zeros((180, 360), dtype="int64")
    count = np.zeros((180, 360), dtype="int32")
    start[53 + 90, 3], count[53 + 90, 3] = 0, 6
    start[53 + 90, 4], count[53 + 90, 4] = 6, 5
    ds = xr.Dataset(
        {
            k: ("obs", v)
            for k, v in obs.items()
            if k not in ("time", "latitude", "longitude")
        },
        coords={
            "time": ("obs", obs["time"]),
            "latitude": ("obs", obs["latitude"]),
            "longitude": ("obs", obs["longitude"]),
            "lat_cell": lat_cell,
            "lon_cell": lon_cell,
        },
    )
    ds["cell_start"] = (("lat_cell", "lon_cell"), start)
    ds["cell_count"] = (("lat_cell", "lon_cell"), count)
    ds.to_zarr(path)


class TestAltimetry(unittest.TestCase):
    """Reading, pass averaging and collocation of altimeter data."""

    def setUp(self):
        self.tmp = tempfile.mkdtemp()
        self.path = Path(self.tmp) / "alt.zarr"
        _write_store(self.path)
        self.ds = open_altimeter(str(self.path))

    def tearDown(self):
        shutil.rmtree(self.tmp)

    def test_near_radius_flags_depth(self):
        """Radius, quality flags and depth (fill values as missing) filter obs."""

        obs = altimeter_near(self.ds, 4.0, 53.5, radius_km=20, flags=None)
        self.assertEqual(len(obs), 10)  # the far point (3.05, 53.05) is out
        self.assertTrue((obs["distance_km"] <= 20).all())
        self.assertEqual(int(obs["depth"].isna().sum()), 1)  # -32000 fill value
        obs = altimeter_near(self.ds, 4.0, 53.5, radius_km=20, min_depth=10)
        self.assertEqual(len(obs), 7)  # flag 3, the 5 m and the fill-depth points out
        obs = altimeter_near(self.ds, 4.0, 53.5, radius_km=20, time=slice("2011", None))
        self.assertTrue(obs.empty)

    def test_passes_and_collocation(self):
        """One median per pass; hindcast at the nearest step within tolerance."""

        obs = altimeter_near(self.ds, 4.0, 53.5, radius_km=20, min_depth=10)
        passes = altimeter_passes(obs, min_points=2)
        self.assertEqual(len(passes), 2)
        self.assertAlmostEqual(float(passes["hs"].iloc[0]), 2.0, places=5)
        self.assertEqual(list(passes["n"]), [5, 2])

        time = pd.date_range("2010-01-01", periods=48, freq="h")
        hindcast = xr.Dataset({"hs": ("time", np.arange(48.0))}, coords={"time": time})
        pairs = collocate(hindcast, passes, max_time_diff="30min")
        self.assertEqual(list(pairs["hs"]), [10.0, 12.0])
        self.assertIn("sat_hs", pairs)
        none = collocate(hindcast.isel(time=slice(0, 5)), passes, max_time_diff="30min")
        self.assertTrue(none.empty)

    def test_near_points_matches_one_point_reads(self):
        """Several points read once give each point what a one-point read gives."""

        lons, lats = [4.0, 3.92, 0.0], [53.5, 53.52, 10.0]
        obs = altimeter_near_points(self.ds, lons, lats, radius_km=20, min_depth=10)
        for i, (x, y) in enumerate(zip(lons, lats)):
            one = altimeter_near(self.ds, x, y, radius_km=20, min_depth=10)
            mine = obs[obs["point"] == i].drop(columns="point").reset_index(drop=True)
            pd.testing.assert_frame_equal(mine, one, check_dtype=False)
        self.assertEqual(int((obs["point"] == 2).sum()), 0)  # a point with no cell data
        shared = obs.groupby(["time", "hs"]).size()
        self.assertGreater(int((shared > 1).sum()), 0)  # obs near both points counted twice

    def test_time_trim(self):
        """A time window trims a sorted cell slice to the window plus a day."""

        from bluemath_tk.waves.altimetry import _trim_slice

        times = xr.DataArray(pd.date_range("2010-01-01", periods=100, freq="D").values, dims="obs")
        part = _trim_slice(times, slice(10, 90), slice("2010-02-01", "2010-02-10"))
        self.assertEqual((part.start, part.stop), (30, 41))  # Jan 31 .. Feb 10 (+1 day)
        whole = _trim_slice(times, slice(0, 100), slice("2010", None))
        self.assertEqual((whole.start, whole.stop), (0, 100))
        none = _trim_slice(times, slice(0, 100), slice("2011", None))
        self.assertEqual(none.stop - none.start, 0)

    def test_in_box(self):
        """A box read keeps the observations inside it (plus the margin)."""

        obs = altimeter_in_box(self.ds, (3.85, 4.2), (53.4, 53.6), flags=None)
        self.assertEqual(len(obs), 10)
        wide = altimeter_in_box(self.ds, (3.85, 4.2), (53.4, 53.6), margin_km=60, flags=None)
        self.assertEqual(len(wide), 11)
        self.assertTrue(obs["time"].is_monotonic_increasing)

    def test_haversine(self):
        """One degree of latitude is ~111 km."""

        self.assertAlmostEqual(
            float(haversine_km(0.0, 1.0, 0.0, 0.0)), 111.19, places=1
        )


if __name__ == "__main__":
    unittest.main()


def _write_swot_store(path: Path) -> None:
    """SWOT-like store: cell (53, 3) in two monthly blocks, one pass each."""

    def month(t0, swh, qual):
        n = len(swh)
        return {
            "longitude": np.full(n, 3.90, dtype="float64") + 0.01 * np.arange(n),
            "latitude": np.full(n, 53.50, dtype="float64"),
            "time": (np.datetime64(t0) + np.arange(n).astype("timedelta64[s]")).astype(
                "datetime64[ns]"
            ),
            "swh_karin": np.asarray(swh, dtype="float32"),
            "swh_karin_qual": np.asarray(qual, dtype="uint32"),
            "distance_to_coast": np.full(n, 10, dtype="float32"),
            "depth": np.full(n, -20, dtype="int16"),
            "cycle": np.full(n, 16, dtype="uint16"),
            "pass": np.full(n, 85, dtype="uint16"),
            "pixel": np.arange(n, dtype="uint8"),
        }

    # June: 4 good pixels (one 0) and one bad; July: 3 good pixels
    blocks = [
        month("2024-06-01T04:51", [2.0, 0.0, 2.2, 2.1, 9.0], [0, 0, 0, 0, 2**24]),
        month("2024-07-03T10:00", [1.0, 1.2, 1.1], [0, 0, 0]),
    ]
    obs = {k: np.concatenate([b[k] for b in blocks]) for k in blocks[0]}
    start = np.zeros((2, 180, 360), dtype="int64")
    count = np.zeros((2, 180, 360), dtype="int32")
    start[0, 53 + 90, 3], count[0, 53 + 90, 3] = 0, 5
    start[1, 53 + 90, 3], count[1, 53 + 90, 3] = 5, 3
    coords = ("time", "latitude", "longitude")
    ds = xr.Dataset(
        {k: ("obs", v) for k, v in obs.items() if k not in coords},
        coords={
            **{k: ("obs", obs[k]) for k in coords},
            "month": np.array(["2024-06-01", "2024-07-01"], dtype="datetime64[ns]"),
            "lat_cell": np.arange(-90, 90, dtype="int16"),
            "lon_cell": np.arange(0, 360, dtype="int16"),
        },
    )
    ds["cell_start"] = (("month", "lat_cell", "lon_cell"), start)
    ds["cell_count"] = (("month", "lat_cell", "lon_cell"), count)
    ds.to_zarr(path)


class TestSwot(unittest.TestCase):
    """A SWOT KaRIn store is read with the same functions."""

    def setUp(self):
        self.tmp = tempfile.mkdtemp()
        self.path = Path(self.tmp) / "swot.zarr"
        _write_swot_store(self.path)
        self.ds = open_altimeter(str(self.path))

    def tearDown(self):
        shutil.rmtree(self.tmp)

    def test_near_renames_and_quality(self):
        obs = altimeter_near(self.ds, 3.92, 53.5, radius_km=10)
        self.assertEqual(len(obs), 7)  # the bad pixel is dropped
        self.assertIn("hs", obs)
        self.assertIn("dist2coast", obs)
        self.assertTrue((obs["flag"] == 1).all())
        every = altimeter_near(self.ds, 3.92, 53.5, radius_km=10, flags=None)
        self.assertEqual(sorted(every["flag"].unique()), [1, 4])

    def test_time_window_skips_months(self):
        july = altimeter_near(
            self.ds, 3.92, 53.5, radius_km=10, time=slice("2024-07", None)
        )
        self.assertEqual(len(july), 3)
        self.assertTrue((july["time"] >= pd.Timestamp("2024-07-01")).all())

    def test_passes_are_patch_medians(self):
        obs = altimeter_near(self.ds, 3.92, 53.5, radius_km=10)
        passes = altimeter_passes(obs)
        self.assertEqual(len(passes), 2)
        # zeros stay in the median (a failed retrieval in calm seas)
        self.assertAlmostEqual(float(passes["hs"].iloc[0]), 2.05, places=5)
        self.assertAlmostEqual(float(passes["hs"].iloc[1]), 1.1, places=5)


class TestNadirAndGrid(unittest.TestCase):
    """SWOT nadir screen and fixed-grid binning (no store needed)."""

    def test_screen_is_one_sided_and_local(self):
        t = pd.Timestamp("2024-02-09T12:00")
        nadir = pd.DataFrame(
            {
                "time": [t, t + pd.Timedelta("5s"), t + pd.Timedelta("2h")],
                "lon": [3.0, 3.0, 3.0],
                "latitude": [53.0, 53.05, 53.0],
                "hs": [2.0, 2.2, 6.0],
            }
        )
        passes = pd.DataFrame(
            {
                "lon": [3.2, 3.2, 3.2, 3.2, 8.0],
                "lat": [53.0, 53.0, 53.0, 53.0, 53.0],
                "hs": [6.0, 0.5, 2.5, 6.0, 7.0],
            },
            index=pd.DatetimeIndex(
                [t, t, t, t + pd.Timedelta("2h"), t], name="time"
            ),
        )
        out = screen_with_nadir(passes, nadir)
        self.assertAlmostEqual(float(out["nadir_hs"].iloc[0]), 2.1)
        self.assertEqual(list(out["nadir_n"]), [2, 2, 2, 1, 0])
        # artefact out; lower than nadir kept; within tolerance kept; storm the
        # nadir also sees kept; no nadir within 100 km kept
        self.assertEqual(list(out["ok"]), [False, True, True, True, True])

    def test_grid_index_and_centre(self):
        grid = SquareGrid.around([3.0, 3.5], [52.0, 52.5], size_km=2)
        self.assertEqual(grid.crs, "EPSG:32631")
        i, j = grid.index([3.0, 3.0001], [52.0, 52.0])
        self.assertEqual((int(i[0]), int(j[0])), (int(i[1]), int(j[1])))
        lon, lat = grid.centre(i, j)
        self.assertLess(float(haversine_km(lon[0], lat[0], 3.0, 52.0)), 1.5)
        ci, cj = grid.index(lon, lat)
        self.assertEqual((int(ci[0]), int(cj[0])), (int(i[0]), int(j[0])))
        clon, clat = grid.corners(i[:1], j[:1])
        self.assertEqual(clon.shape, (1, 4))

    def test_grid_passes(self):
        grid = SquareGrid.around([3.0], [52.0], size_km=2)
        lon0, lat0 = grid.centre(0, 0)
        t = pd.Timestamp("2024-06-01T04:51")
        obs = pd.DataFrame(
            {
                "lon": [lon0, lon0 + 0.001, lon0 + 0.05, lon0],
                "latitude": [lat0, lat0, lat0, lat0],
                "time": [t, t + pd.Timedelta("1s"), t, t + pd.Timedelta("21D")],
                "hs": [1.0, 2.0, 3.0, 4.0],
                "cycle": [16, 16, 16, 17],
                "pass": [85, 85, 85, 85],
            }
        )
        out = grid_passes(obs, grid)
        self.assertEqual(len(out), 3)
        first = out[(out.i == 0) & (out.j == 0) & (out.cycle == 16)].iloc[0]
        self.assertEqual(first["n"], 2)
        self.assertAlmostEqual(first["hs"], 1.5)
        kept = grid_passes(obs, grid, cells=pd.DataFrame({"i": [0], "j": [0]}))
        self.assertEqual(len(kept), 2)
