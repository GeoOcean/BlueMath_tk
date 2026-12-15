"""
GLOBES moored-buoy wave records: station list and hourly bulk records.

GLOBES (release 1, doi:10.5281/zenodo.23600705) gathers the bulk wave records of
~1,700 buoys from many providers (NDBC, Puertos del Estado, CEFAS, CANDHIS, ...)
in one text format: one file per station, a ``# KEY value`` header (position,
buoy depth, period, instrument, contributor, usage terms) and the columns
date, time, Hs, Hm (Hmax), Tp, Tz, Tm, Dir, Sp, FL1, FL2 (null ``-99.9999``).

:func:`globes_stations` lists the stations of a folder (optionally in a box),
:func:`read_globes` reads one station as an xarray record in the usual names:

- ``hs``: significant wave height; ``tp``: peak period;
- ``dir``: mean direction (coming from, nautical);
- ``spr_peak``: the GLOBES ``Sp``, which for some providers (Puertos del Estado)
  is the spreading at the spectral peak, narrower than a whole-band spreading:
  check the provider before comparing it with one.

Only the hours with ``FL2`` = 1 (GLOBES' keep flag) are read by default. The
usage terms differ per provider (the ``USAGE`` header line).
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import xarray as xr

#: Column names of a GLOBES station file.
GLOBES_COLUMNS = ["date", "time", "hs", "hmax", "tp", "tz", "tm", "dir", "spr_peak", "fl1", "fl2"]
GLOBES_NULL = -99.9999

ATTRS = {
    "hs": {"long_name": "Significant wave height", "units": "m"},
    "tp": {"long_name": "Peak wave period", "units": "s"},
    "dir": {"long_name": "Mean wave direction (coming from)", "units": "degree"},
    "spr_peak": {"long_name": "Directional spread (GLOBES Sp)", "units": "degree"},
}


def _number(text: str | None) -> float:
    try:
        return float(text)
    except (TypeError, ValueError):
        return np.nan


def globes_header(path: str | Path) -> dict[str, str]:
    """
    The ``# KEY value`` lines of a GLOBES station file header.

    Parameters
    ----------
    path : str or Path
        Station file.

    Returns
    -------
    dict
        Upper-case keys (``"SITE NAME"``, ``"LATITUDE"``, ``"BUOY DEPTH"``, ...)
        to their text values; the first occurrence of a key wins.
    """
    header = {}
    with open(path, encoding="utf-8", errors="replace") as f:
        for line in f:
            if not line.startswith("#"):
                break
            words = line[1:].strip().split()
            for n in (3, 2, 1):
                key = " ".join(words[:n])
                if len(words) > n and key.isupper() and not any(c.isdigit() for c in key):
                    header.setdefault(key, " ".join(words[n:]))
                    break
    return header


def globes_stations(
    globes_dir: str | Path, bbox: tuple[float, float, float, float] | None = None
) -> pd.DataFrame:
    """
    The stations of a GLOBES folder, optionally inside a lon/lat box.

    Parameters
    ----------
    globes_dir : str or Path
        Folder of the station files (``GLOBES1_ALL``).
    bbox : tuple, optional
        ``(lon_min, lat_min, lon_max, lat_max)`` (longitudes in -180..180).

    Returns
    -------
    pandas.DataFrame
        One row per file (index = file name): ``name``, ``lon``, ``lat``,
        ``depth`` (m, NaN when unspecified), ``start``, ``end``, ``contributor``,
        ``instrument``.
    """
    rows = {}
    for path in sorted(Path(globes_dir).iterdir()):
        if not path.is_file():
            continue
        header = globes_header(path)
        if "SITE CODE" not in header:  # not a station file
            continue
        lon, lat = _number(header.get("LONGITUDE")), _number(header.get("LATITUDE"))
        if bbox is not None and not (bbox[0] <= lon <= bbox[2] and bbox[1] <= lat <= bbox[3]):
            continue
        rows[path.name] = {
            "name": header.get("SITE NAME", ""),
            "lon": lon,
            "lat": lat,
            "depth": _number(header.get("BUOY DEPTH")),
            "start": pd.to_datetime(header.get("START DATE/TIME"), errors="coerce"),
            "end": pd.to_datetime(header.get("END DATE/TIME"), errors="coerce"),
            "contributor": header.get("CONTRIBUTOR", ""),
            "instrument": header.get("INSTRUMENT", ""),
        }
    return pd.DataFrame.from_dict(rows, orient="index")


def read_globes(path: str | Path, keep_only: bool = True) -> xr.Dataset:
    """
    One GLOBES station as an hourly bulk record.

    Parameters
    ----------
    path : str or Path
        Station file.
    keep_only : bool
        Read only the hours GLOBES keeps (``FL2`` = 1).

    Returns
    -------
    xarray.Dataset
        ``hs``, ``tp``, ``dir`` and ``spr_peak`` (float32) on ``time`` (UTC,
        sorted, duplicates dropped), nulls as NaN. Attrs ``source``, ``lon``,
        ``lat``, ``buoy_depth`` (m, NaN when unspecified), ``usage``.
    """
    path = Path(path)
    header = globes_header(path)
    raw = pd.read_csv(
        path, comment="#", sep=r"\s+", header=None, names=GLOBES_COLUMNS, na_values=[GLOBES_NULL]
    )
    if keep_only:
        raw = raw[raw["fl2"] == 1]
    time = pd.to_datetime(raw["date"] + " " + raw["time"], format="%Y/%m/%d %H:%M:%S")
    out = xr.Dataset(
        {name: ("time", raw[name].to_numpy(dtype="float32")) for name in ATTRS},
        coords={"time": time.to_numpy().astype("datetime64[ns]")},
        attrs={
            "source": f"GLOBES 1, {path.name} ({header.get('CONTRIBUTOR', 'unknown contributor')})",
            "lon": _number(header.get("LONGITUDE")),
            "lat": _number(header.get("LATITUDE")),
            "buoy_depth": _number(header.get("BUOY DEPTH")),
            "usage": header.get("USAGE", ""),
        },
    )
    for name in out.data_vars:
        out[name].attrs = ATTRS[name]
    out = out.sortby("time")
    return out.isel(time=~out.indexes["time"].duplicated())
