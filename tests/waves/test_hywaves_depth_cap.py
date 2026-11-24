import unittest

import numpy as np
import xarray as xr

from bluemath_tk.waves.hywaves.depth_cap import (
    apply_depth_cap,
    cap_factor,
    depth_ceiling,
    select_ceiling,
    tp_band,
)

VARIABLES = {"hs": "hs", "tp": "tp", "dir": "dm"}
BANDS = (10.0,)  # two bands: < 10 s, >= 10 s


def _bulk(hs, tp=9.0):
    hs = np.asarray(hs, dtype="float32")
    return xr.Dataset(
        {
            "hs": (("time", "sites"), hs),
            "tp": (("time", "sites"), np.broadcast_to(np.asarray(tp, "float32"), hs.shape).copy()),
            "dir": (("time", "sites"), np.full(hs.shape, 300.0, "float32")),
        },
        coords={"time": np.arange(hs.shape[0]), "sites": ["a", "b"][: hs.shape[1]]},
    )


def _ceiling(rows):
    return xr.DataArray(np.asarray(rows, float), dims=("tp_band", "sites"), coords={"sites": ["a", "b"]})


class TestTpBand(unittest.TestCase):
    def test_bands_and_nan(self):
        np.testing.assert_array_equal(tp_band([5.0, 10.0, 15.0, np.nan], BANDS), [0, 1, 1, 2])


class TestDepthCeiling(unittest.TestCase):
    def test_highest_ratio_per_band_and_site(self):
        hs = [[1.0, 2.0], [2.0, 1.0], [1.5, 3.0]]
        depth = np.array([[5.0], [4.0], [5.0]]) + np.array([[0.0, 5.0]])
        ceiling = depth_ceiling(hs, depth, [8.0, 12.0, 9.0], BANDS)
        np.testing.assert_allclose(ceiling, [[0.3, 0.3], [0.5, 1 / 9]])

    def test_empty_band_takes_the_site_highest(self):
        ceiling = depth_ceiling([[1.0, 2.0], [2.0, 1.0]], np.array([[5.0, 10.0], [4.0, 10.0]]), [8.0, 9.0], BANDS)
        np.testing.assert_allclose(ceiling, [[0.5, 0.2], [0.5, 0.2]])

    def test_shallow_cases_ignored_and_empty_site_nan(self):
        hs = [[0.4, 1.0], [3.0, 1.0]]
        depth = np.array([[0.4, 0.3], [6.0, 0.5]])
        np.testing.assert_allclose(depth_ceiling(hs, depth, [8.0, 12.0], BANDS), [[0.5, np.nan], [0.5, np.nan]])


class TestSelectCeiling(unittest.TestCase):
    def test_row_of_the_hour_band(self):
        tp = xr.DataArray([[8.0, 12.0], [np.nan, 9.0]], dims=("time", "sites"),
                          coords={"time": [0, 1], "sites": ["a", "b"]})
        out = select_ceiling(_ceiling([[0.3, 0.2], [0.5, 0.4]]), tp, BANDS)
        np.testing.assert_allclose(out, [[0.3, 0.4], [0.5, 0.2]])  # NaN Tp: the site's highest band


class TestCap(unittest.TestCase):
    def test_factor(self):
        hs = xr.DataArray([2.0, 1.0, 0.0, np.nan, 3.0])
        cap = xr.DataArray([1.0, 2.0, 1.0, 1.0, np.nan])
        np.testing.assert_allclose(cap_factor(hs, cap), [0.5, 1.0, 1.0, 1.0, 1.0])

    def test_heights_capped_by_band_shape_kept(self):
        bulk = _bulk([[2.0, 1.0], [0.5, np.nan]], tp=[[9.0, 12.0], [9.0, 9.0]])
        depth = xr.DataArray(np.full((2, 2), 4.0), dims=("time", "sites"),
                             coords={"time": [0, 1], "sites": ["a", "b"]})
        spectra = xr.Dataset({"efth": (("time", "sites", "freq"), np.ones((2, 2, 3), "float32"))})
        # caps: a < 10 s 0.25 x 4 = 1 m; b >= 10 s 0.2 x 4 = 0.8 m
        out, spec = apply_depth_cap(bulk, _ceiling([[0.25, 0.5], [0.5, 0.2]]), depth, VARIABLES, spectra, BANDS)
        np.testing.assert_allclose(out["hs"], [[1.0, 0.8], [0.5, np.nan]])
        xr.testing.assert_equal(out[["tp", "dir"]], bulk[["tp", "dir"]])
        self.assertEqual(out["hs"].dtype, np.float32)
        np.testing.assert_allclose(spec["efth"][0, 0], 0.25)  # energy x (1 / 2)^2
        np.testing.assert_allclose(spec["efth"][0, 1], 0.64)
        np.testing.assert_allclose(bulk["hs"][0, 0], 2.0)  # input untouched

    def test_needs_hs_and_tp(self):
        depth = xr.DataArray(np.ones((1, 2)), dims=("time", "sites"))
        for variables in ({"tp": "tp"}, {"hs": "hs"}):
            with self.assertRaises(ValueError):
                apply_depth_cap(_bulk([[1.0, 1.0]]), _ceiling([[1.0, 1.0], [1.0, 1.0]]), depth, variables)


if __name__ == "__main__":
    unittest.main()
