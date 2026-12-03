import unittest

import numpy as np
import xarray as xr

from bluemath_tk.waves.hywaves.depth_cap import (
    CEILING_FORMULAS,
    CeilingFormula,
    apply_depth_cap,
    breaking_envelope,
    ceiling_formula,
    ceiling_lift,
    fit_ceiling,
    fit_ceilings,
    solve_ceiling_cap,
    steepness,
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


class TestCeilingFormulas(unittest.TestCase):
    def test_steepness(self):
        self.assertAlmostEqual(float(steepness(1.0, 10.0)), 2 * np.pi / (9.81 * 100))

    def test_envelope_is_highest_per_bin(self):
        s = np.array([1, 2, 3, 4, 5, 6, 7, 8], float)
        y = np.array([1, 3, 2, 5, 4, 4, 9, 1], float)
        se, ye = breaking_envelope(s, y, n_bins=4)
        np.testing.assert_array_equal(se, [2, 4, 5, 7])
        np.testing.assert_array_equal(ye, [3, 5, 4, 9])

    def test_tanh_fit_recovers_parameters(self):
        rng = np.random.default_rng(0)
        s = rng.uniform(0.002, 0.04, 2000)
        y = CEILING_FORMULAS["tanh"](s, 0.5, -0.2, 40.0) - rng.uniform(0.0, 0.05, s.size)
        np.testing.assert_allclose(fit_ceiling(s, y, "tanh", n_bins=20), [0.5, -0.2, 40.0], rtol=0.15)

    def test_constant_runs_through_the_envelope_and_lift_covers_it(self):
        s, y = np.linspace(0.01, 0.03, 8), np.linspace(0.3, 0.4, 8)
        (a,) = fit_ceiling(s, y, "constant")
        self.assertAlmostEqual(a, 0.35)
        self.assertAlmostEqual(ceiling_lift(s, y, [a], "constant"), 0.05)
        self.assertTrue(np.isnan(ceiling_lift(s, y, [np.nan], "constant")))

    def test_custom_formula_and_unknown_name(self):
        line = CeilingFormula("line", lambda s, a, b: a + b * s, ("a", "b"), (0, -10), (2, 10), lambda se, ye: (0.3, 0))
        s = np.linspace(0.01, 0.03, 40)
        np.testing.assert_allclose(fit_ceiling(s, 0.5 - 2 * s, line), [0.5, -2.0], atol=1e-6)
        self.assertIs(ceiling_formula(line), line)
        with self.assertRaises(ValueError):
            ceiling_formula("nope")

    def test_solve_cap_constant_tanh_and_clip(self):
        np.testing.assert_allclose(solve_ceiling_cap([5.0, 10.0], [10.0, 12.0], [[0.4]], "constant"), [2.0, 4.0])
        np.testing.assert_allclose(solve_ceiling_cap(5.0, 10.0, [0.4], "constant", lift=0.1), 2.5)
        p = np.array([0.5, -0.2, 40.0])
        hs = solve_ceiling_cap(8.0, 12.0, p)
        self.assertAlmostEqual(float(hs / 8.0), float(CEILING_FORMULAS["tanh"](steepness(hs, 12.0), *p)), places=6)
        # a curve through 0 caps at ~0 unless s is clipped to the fitted range
        rising = np.array([0.0, 0.5, 20.0])
        self.assertLess(float(solve_ceiling_cap(7.0, 14.0, rising)), 0.01)
        self.assertGreater(float(solve_ceiling_cap(7.0, 14.0, rising, s_range=(0.02, 0.05))), 1.0)
        self.assertEqual(float(solve_ceiling_cap(0.0, 10.0, [0.4], "constant")), 0.0)
        self.assertTrue(np.isnan(solve_ceiling_cap(5.0, 10.0, [np.nan], "constant")))

    def test_per_site_needs_min_points(self):
        rng = np.random.default_rng(1)
        s = rng.uniform(0.005, 0.03, (100, 2))
        y = 0.4 - s
        breaking = np.ones_like(s, bool)
        breaking[10:, 1] = False
        params, lift, n = fit_ceilings(s, y, breaking, "constant", min_points=20)
        np.testing.assert_array_equal(n, [100, 10])
        self.assertTrue(np.isfinite(params[0, 0]) and np.isnan(params[1, 0]))
        self.assertGreaterEqual(lift[0], 0.0)
        self.assertTrue(np.isnan(lift[1]))


if __name__ == "__main__":
    unittest.main()
