"""Tests for bluemath_tk.waves.globes."""

import tempfile
import unittest
from pathlib import Path

import numpy as np

from bluemath_tk.waves.globes import globes_header, globes_stations, read_globes

HEADER = """# FORMAT VERSION 1.0.
# SITE NAME Test Buoy
# SITE CODE 1234
# CONTRIBUTOR Some Provider
# LATITUDE   40.50000000
# LONGITUDE  1.25000000
# START DATE/TIME 2020/01/01 00:00:00
# END DATE/TIME 2020/01/01 03:00:00
# BUOY DEPTH {depth}
# USAGE Non-commercial use only.
# NULL VALUE -99.9999
# COLUMN 1 Date yyyy/mm/dd
"""
ROWS = """2020/01/01 01:00:00 1.5 2.5 8.0 5.0 6.0 90.0 30.0 1 1
2020/01/01 00:00:00 1.0 2.0 7.0 4.0 5.0 80.0 25.0 1 1
2020/01/01 02:00:00 -99.9999 2.0 7.5 4.0 5.0 85.0 -99.9999 0 1
2020/01/01 02:00:00 9.9 2.0 7.5 4.0 5.0 85.0 25.0 0 1
2020/01/01 03:00:00 2.0 3.0 9.0 6.0 7.0 100.0 20.0 1 0
"""


class TestGlobes(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.dir = Path(self.tmp.name)
        (self.dir / "test.buoy-1234-esp-x").write_text(HEADER.format(depth="688") + ROWS)
        (self.dir / "far-9-usa-y").write_text(
            HEADER.format(depth="Unspecified").replace("1.25000000", "-70.0") + ROWS
        )
        (self.dir / "notes").write_text("not a station\n")

    def tearDown(self):
        self.tmp.cleanup()

    def test_header_keys_with_values_starting_with_digits(self):
        header = globes_header(self.dir / "test.buoy-1234-esp-x")
        self.assertEqual(header["START DATE/TIME"], "2020/01/01 00:00:00")
        self.assertEqual(header["BUOY DEPTH"], "688")
        self.assertEqual(header["SITE NAME"], "Test Buoy")

    def test_stations_in_box(self):
        all_st = globes_stations(self.dir)
        self.assertEqual(len(all_st), 2)
        box = globes_stations(self.dir, bbox=(0.0, 40.0, 2.0, 41.0))
        self.assertEqual(list(box.index), ["test.buoy-1234-esp-x"])
        self.assertEqual(box["depth"].iloc[0], 688.0)
        self.assertTrue(np.isnan(all_st.loc["far-9-usa-y", "depth"]))

    def test_read_keeps_flag_sorts_and_drops_duplicates(self):
        ds = read_globes(self.dir / "test.buoy-1234-esp-x")
        self.assertEqual(ds.sizes["time"], 3)
        self.assertTrue((np.diff(ds.time.values) > np.timedelta64(0)).all())
        np.testing.assert_allclose(ds["hs"].values[:2], [1.0, 1.5])
        self.assertTrue(np.isnan(ds["hs"].values[2]))  # first of the duplicated hour, null
        self.assertEqual(ds.attrs["buoy_depth"], 688.0)
        self.assertIn("Some Provider", ds.attrs["source"])
        self.assertEqual(read_globes(self.dir / "test.buoy-1234-esp-x", keep_only=False).sizes["time"], 4)


if __name__ == "__main__":
    unittest.main()
