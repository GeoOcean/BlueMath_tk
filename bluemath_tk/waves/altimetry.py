"""
Satellite significant wave height near a point, ready to compare with a wave
hindcast.

The stores are zarrs of observations on one ``obs`` dimension, sorted by
1-degree cell and then time, with a cell index (``cell_start``,
``cell_count`` on ``lat_cell`` = floor(lat), ``lon_cell`` = floor(lon) in
0-359), so the observations near a point are read as a few contiguous slices.
Two kinds of store are read the same way:

- IMOS multi-mission altimeters (``imos_altimeter_dm00.zarr``, 18 missions,
  1985-present; also the older ``imos_altimeter_1985_2020.zarr``): ``hs``
  (calibrated), ``time``, ``latitude``, ``longitude`` (0-360), ``flag`` (IMOS:
  1 good, 2 probably good, 3-4 bad), ``depth`` (negative in the ocean),
  ``dist2coast`` (km), ``satellite`` (mission code, names in
  ``satellite.attrs["flag_meanings"]``).
- SWOT KaRIn swaths (``swot_karin_windwave.zarr``, 2 km pixels, 2023-): the
  index has a leading ``month`` dimension (one block per month). Its columns
  are returned with the same names: ``hs`` (``swh_karin``), ``dist2coast``
  (``distance_to_coast``), ``flag`` = 1 where ``swh_karin_qual == 0`` (good)
  and 4 otherwise, ``satellite`` = 0; ``swh_karin_qual``, ``cycle``, ``pass``
  and ``pixel`` are kept. For KaRIn use a small radius (~5 km) and
  ``min_dist2coast=2``: the pass median is then the median of the pixels
  around the point, the reading validated against buoys.

The public copies are at ``https://geoocean.unican.es/zarr/IMOS/...`` and
``https://geoocean.unican.es/zarr/SWOT/...``; each store's ``summary`` and
``usage`` attributes describe it.

Typical use, for one hindcast node::

    ds = open_altimeter(path)
    obs = altimeter_near(ds, lon, lat, radius_km=50, min_depth=20)
    passes = altimeter_passes(obs)
    pairs = collocate(hindcast_node, passes)   # hindcast at the pass times

Along-track 1 Hz observations are strongly correlated, so they are first
reduced to one value per satellite pass (:func:`altimeter_passes`) before any
comparison or fit.

SWOT KaRIn over an area, on a fixed grid (e.g. 2 km, the pixel size)::

    pixels = altimeter_in_box(swot, lon_range, lat_range, min_dist2coast=2)
    grid = SquareGrid.around(lon_nodes, lat_nodes, size_km=2)
    cells = grid_passes(pixels[pixels.hs > 0], grid)   # one value per cell and pass
    nadir = swot_nadir(imos, lon_range, lat_range)
    cells = screen_with_nadir(cells, nadir)            # drop rows with ok False

:func:`screen_with_nadir` removes KaRIn artefacts (quality-0 values far
above the SWOT nadir altimeter of the same pass); it works the same on the
passes at a point.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from numpy.typing import ArrayLike
import pandas as pd
import xarray as xr

#: Variables read from the altimeter store.
ALTIMETER_VARIABLES: tuple[str, ...] = (
    "time",
    "latitude",
    "longitude",
    "hs",
    "flag",
    "depth",
    "dist2coast",
    "satellite",
)

#: Variables read from a SWOT KaRIn store (renamed to the columns above).
SWOT_VARIABLES: tuple[str, ...] = (
    "time",
    "latitude",
    "longitude",
    "swh_karin",
    "swh_karin_qual",
    "distance_to_coast",
    "depth",
    "cycle",
    "pass",
    "pixel",
)
SWOT_RENAME = {"swh_karin": "hs", "distance_to_coast": "dist2coast"}

EARTH_RADIUS_KM = 6371.0

#: Deeper "depths" (m) are fill values and read as missing.
MAX_OCEAN_DEPTH = 11000.0


def open_altimeter(path: str) -> xr.Dataset:
    """
    Open a cell-indexed altimeter or SWOT zarr (local path or URL), lazily.

    Parameters
    ----------
    path : str
        Zarr store path or URL (``https://``, ``s3://``, ... through fsspec).

    Returns
    -------
    xr.Dataset
        The store, with ``cell_start`` / ``cell_count`` loaded.

    Raises
    ------
    ValueError
        If the store has no cell index.
    """

    ds = xr.open_zarr(path)
    if "cell_start" not in ds or "cell_count" not in ds:
        raise ValueError(
            f"{path} has no cell index (cell_start, cell_count on lat_cell, lon_cell)"
        )
    ds["cell_start"] = ds["cell_start"].load()
    ds["cell_count"] = ds["cell_count"].load()

    return ds


def is_swot(ds: xr.Dataset) -> bool:
    """Whether the store is a SWOT KaRIn store (else an IMOS altimeter store)."""

    return "swh_karin" in ds.variables


def _cell_slices(
    ds: xr.Dataset, lat_cell: int, lon_cell: int, time: slice | None
) -> list[slice]:
    """Slices of ``obs`` of one cell: one, or one per month of a SWOT store."""

    sel = {"lat_cell": lat_cell, "lon_cell": lon_cell}
    starts = np.atleast_1d(ds["cell_start"].sel(sel).values)
    counts = np.atleast_1d(ds["cell_count"].sel(sel).values)
    if "month" in ds["cell_count"].dims and time is not None:
        # skip whole months outside the window (a pass may start the month before)
        month = pd.DatetimeIndex(ds["month"].values)
        keep = np.ones(month.size, dtype=bool)
        if time.start is not None:
            keep &= month >= pd.Timestamp(time.start).to_period(
                "M"
            ).start_time - pd.DateOffset(months=1)
        if time.stop is not None:
            keep &= month <= pd.Timestamp(time.stop).to_period(
                "M"
            ).start_time + pd.DateOffset(years=1)
        starts, counts = starts[keep], counts[keep]
    slices = [slice(int(s), int(s + c)) for s, c in zip(starts, counts) if c > 0]
    if "month" not in ds["cell_count"].dims and time is not None:
        slices = [_trim_slice(ds["time"], part, time) for part in slices]

    return [part for part in slices if part.stop > part.start]


def _trim_slice(times: xr.DataArray, part: slice, time: slice) -> slice:
    """The part of a cell slice (sorted by time) inside a time window, with a
    day of margin: one read of the slice's times, then a search; the exact
    filter is applied after reading."""

    values = times[part].values
    day = np.timedelta64(1, "D")
    start, stop = 0, values.size
    if time.start is not None:
        start = int(np.searchsorted(values, np.datetime64(pd.Timestamp(time.start)) - day))
    if time.stop is not None:
        end = pd.Timestamp(time.stop)
        if len(str(time.stop)) <= 4:  # a bare year includes the whole year
            end = end + pd.DateOffset(years=1)
        stop = int(np.searchsorted(values, np.datetime64(end) + day))

    return slice(part.start + start, part.start + max(start, stop))


def haversine_km(
    lon1: np.ndarray | float, lat1: np.ndarray | float, lon2: float, lat2: float
) -> np.ndarray:
    """Great-circle distance (km) from ``(lon1, lat1)`` to ``(lon2, lat2)``."""

    lon1, lat1 = np.deg2rad(lon1), np.deg2rad(lat1)
    lon2, lat2 = np.deg2rad(lon2), np.deg2rad(lat2)
    a = (
        np.sin((lat1 - lat2) / 2) ** 2
        + np.cos(lat1) * np.cos(lat2) * np.sin((lon1 - lon2) / 2) ** 2
    )

    return 2 * EARTH_RADIUS_KM * np.arcsin(np.sqrt(a))


def _cells_around(lon: float, lat: float, radius_km: float) -> list[tuple[int, int]]:
    """``(lat_cell, lon_cell)`` of the 1-degree cells a circle can touch."""

    dlat = np.rad2deg(radius_km / EARTH_RADIUS_KM)
    lat0, lat1 = max(lat - dlat, -90.0), min(lat + dlat, 89.999)
    coslat = max(np.cos(np.deg2rad(max(abs(lat0), abs(lat1)))), 1e-6)
    dlon = min(dlat / coslat, 180.0)
    lats = range(int(np.floor(lat0)), int(np.floor(lat1)) + 1)
    lons = {int(np.floor(x)) % 360 for x in np.arange(lon - dlon, lon + dlon + 1, 1.0)}
    lons |= {int(np.floor(lon + dlon)) % 360}

    return [(la, lo) for la in lats for lo in sorted(lons)]


def _read_cells(
    ds: xr.Dataset,
    cells: list[tuple[int, int]],
    *,
    time: slice | None,
    flags: tuple[int, ...] | None,
    min_depth: float | None,
    min_dist2coast: float | None,
    variables: tuple[str, ...] | None,
) -> pd.DataFrame:
    """Observations of some 1-degree cells, renamed (SWOT) and filtered."""

    swot = is_swot(ds)
    if variables is None:
        variables = SWOT_VARIABLES if swot else ALTIMETER_VARIABLES
    present = [v for v in variables if v in ds.variables]
    chunks = [
        ds[present].isel(obs=part)
        for la, lo in cells
        for part in _cell_slices(ds, la, lo, time)
    ]
    columns = [SWOT_RENAME.get(v, v) for v in present] if swot else present
    if not chunks:
        return pd.DataFrame(columns=[*columns, "lon"])

    obs = xr.concat(chunks, dim="obs").load().to_dataframe().reset_index(drop=True)
    if swot:
        obs = obs.rename(columns=SWOT_RENAME)
        if "swh_karin_qual" in obs:
            obs["flag"] = np.where(obs["swh_karin_qual"] == 0, 1, 4).astype("int8")
        obs["satellite"] = np.int8(0)
    obs = obs[[*columns, *(c for c in obs if c not in columns)]]  # store order first
    obs["lon"] = (obs["longitude"] + 180.0) % 360.0 - 180.0
    if "depth" in obs:
        # a few tracks carry fill values far below any ocean depth
        obs["depth"] = obs["depth"].astype(float)
        obs.loc[obs["depth"] < -MAX_OCEAN_DEPTH, "depth"] = np.nan
    keep = np.ones(len(obs), dtype=bool)
    if flags is not None and "flag" in obs:
        keep &= obs["flag"].isin(flags).to_numpy()
    if min_depth is not None and "depth" in obs:
        keep &= (obs["depth"] <= -abs(min_depth)).to_numpy()
    if min_dist2coast is not None and "dist2coast" in obs:
        keep &= (obs["dist2coast"] >= min_dist2coast).to_numpy()
    if time is not None:
        t = pd.to_datetime(obs["time"])
        if time.start is not None:
            keep &= (t >= pd.Timestamp(time.start)).to_numpy()
        if time.stop is not None:
            stop = pd.Timestamp(time.stop)
            if len(str(time.stop)) <= 4:  # a bare year includes the whole year
                stop = stop + pd.DateOffset(years=1)
            keep &= (t < stop).to_numpy()

    return obs[keep].reset_index(drop=True)


def altimeter_near_points(
    ds: xr.Dataset,
    lon: ArrayLike,
    lat: ArrayLike,
    radius_km: float = 50.0,
    *,
    time: slice | None = None,
    flags: tuple[int, ...] | None = (1, 2),
    min_depth: float | None = None,
    min_dist2coast: float | None = None,
    variables: tuple[str, ...] | None = None,
) -> pd.DataFrame:
    """
    Altimeter (or SWOT KaRIn) observations within *radius_km* of several points.

    The 1-degree cells around all the points are read once, so many nearby
    points (e.g. every hindcast node of an area) cost about one read. An
    observation near two points appears once for each.

    Parameters
    ----------
    ds : xr.Dataset
        Output of :func:`open_altimeter`.
    lon, lat : array_like
        Points (degrees; longitude in -180..180 or 0..360).
    radius_km : float, optional
        Search radius. Default is 50 km.
    time : slice, optional
        Time window, e.g. ``slice("2000", "2020")``.
    flags : tuple of int, optional
        Quality flags kept. Default is (1, 2): good and probably good (SWOT:
        ``swh_karin_qual == 0``). None keeps every observation.
    min_depth : float, optional
        Keep only observations in water deeper than this (m, positive): the
        altimeter footprint degrades in shallow water and near the coast.
        Observations without a valid depth are then dropped.
    min_dist2coast : float, optional
        Keep only observations farther than this from the coast (km).
        Observations without a distance (e.g. HY-2A) are dropped.
    variables : tuple of str, optional
        Variables read. Default is :data:`ALTIMETER_VARIABLES`
        (:data:`SWOT_VARIABLES` for a SWOT store).

    Returns
    -------
    pd.DataFrame
        One row per observation and point within the radius, with ``lon``
        (-180..180), ``point`` (position in *lon* / *lat*) and
        ``distance_km`` to that point, sorted by point and time.
    """

    lon = np.atleast_1d(np.asarray(lon, dtype=float))
    lat = np.atleast_1d(np.asarray(lat, dtype=float))
    cells = sorted({c for x, y in zip(lon, lat) for c in _cells_around(x, y, radius_km)})
    obs = _read_cells(
        ds,
        cells,
        time=time,
        flags=flags,
        min_depth=min_depth,
        min_dist2coast=min_dist2coast,
        variables=variables,
    )
    if obs.empty:
        return obs.assign(point=pd.Series(dtype=int), distance_km=pd.Series(dtype=float))

    dlat = np.rad2deg(radius_km / EARTH_RADIUS_KM)
    olon, olat = obs["lon"].to_numpy(), obs["latitude"].to_numpy()
    parts = []
    for i, (x, y) in enumerate(zip(lon, lat)):
        near = np.flatnonzero(np.abs(olat - y) <= dlat)  # cheap band before the distance
        distance = haversine_km(olon[near], olat[near], x, y)
        inside = near[distance <= radius_km]
        parts.append(
            obs.iloc[inside].assign(point=i, distance_km=distance[distance <= radius_km])
        )
    out = pd.concat(parts, ignore_index=True)

    return out.sort_values(["point", "time"]).reset_index(drop=True)


def altimeter_near(
    ds: xr.Dataset,
    lon: float,
    lat: float,
    radius_km: float = 50.0,
    **kwargs,
) -> pd.DataFrame:
    """
    Altimeter (or SWOT KaRIn) observations within *radius_km* of a point.

    One point of :func:`altimeter_near_points` (same keyword arguments:
    ``time``, ``flags``, ``min_depth``, ``min_dist2coast``, ``variables``).

    Returns
    -------
    pd.DataFrame
        One row per observation, with ``lon`` (-180..180) and ``distance_km``
        to the point, sorted by time.
    """

    obs = altimeter_near_points(ds, [lon], [lat], radius_km, **kwargs)

    return obs.drop(columns="point").reset_index(drop=True)


def altimeter_passes(
    obs: pd.DataFrame, max_gap: str = "5min", min_points: int = 3
) -> pd.DataFrame:
    """
    One value per satellite pass: the along-track median of the observations.

    Consecutive observations of the same satellite less than *max_gap* apart
    belong to one pass (a track crosses a 50 km circle in about 15 s).

    Parameters
    ----------
    obs : pd.DataFrame
        Output of :func:`altimeter_near`.
    max_gap : str, optional
        Largest time gap inside a pass. Default is "5min".
    min_points : int, optional
        Passes with fewer observations are dropped. Default is 3.

    Returns
    -------
    pd.DataFrame
        Indexed by the mean pass ``time``: ``hs`` (median), ``hs_std``,
        ``n``, ``lon``, ``lat``, ``distance_km``, ``depth``, ``satellite``.
    """

    columns = ["hs", "hs_std", "n", "lon", "lat", "distance_km", "depth", "satellite"]
    if obs.empty:
        return pd.DataFrame(columns=columns, index=pd.DatetimeIndex([], name="time"))

    obs = obs.sort_values(["satellite", "time"]).reset_index(drop=True)
    t = pd.to_datetime(obs["time"])
    new = (obs["satellite"].diff() != 0) | (t.diff() > pd.Timedelta(max_gap))
    pass_id = new.cumsum()
    grouped = obs.assign(time=t).groupby(pass_id)
    passes = pd.DataFrame(
        {
            "time": grouped["time"].apply(lambda x: x.mean()),
            "hs": grouped["hs"].median(),
            "hs_std": grouped["hs"].std(),
            "n": grouped["hs"].size(),
            "lon": grouped["lon"].mean(),
            "lat": grouped["latitude"].mean(),
            "distance_km": grouped["distance_km"].mean(),
            "depth": grouped["depth"].median() if "depth" in obs else np.nan,
            "satellite": grouped["satellite"].first(),
        }
    )
    passes = passes[passes["n"] >= min_points]

    return passes.set_index("time").sort_index()[columns]


def collocate(
    hindcast: xr.Dataset | pd.DataFrame,
    passes: pd.DataFrame,
    max_time_diff: str = "30min",
) -> pd.DataFrame:
    """
    Hindcast values at the satellite pass times (nearest time step).

    The nearest step is used rather than interpolating, so directions and
    partitions stay consistent; with an hourly hindcast the default 30 min
    tolerance keeps every pass.

    Parameters
    ----------
    hindcast : xr.Dataset or pd.DataFrame
        Time series at one node (``time`` dimension or a datetime index),
        e.g. ``hs``, ``dir`` and partitions ``phs0``, ``pdir0``, ...
    passes : pd.DataFrame
        Output of :func:`altimeter_passes`.
    max_time_diff : str, optional
        Largest time difference kept. Default is "30min".

    Returns
    -------
    pd.DataFrame
        Indexed by pass time: the hindcast variables and the pass columns
        prefixed ``sat_`` (``sat_hs`` is the reference Hs).
    """

    if isinstance(hindcast, xr.Dataset):
        hindcast = hindcast.to_dataframe()
    hindcast = hindcast.sort_index()
    times = hindcast.index.to_numpy()
    if passes.empty or times.size == 0:
        return pd.DataFrame(
            columns=[*hindcast.columns, *(f"sat_{c}" for c in passes.columns)]
        )

    targets = passes.index.to_numpy()
    right = np.clip(np.searchsorted(times, targets), 0, times.size - 1)
    left = np.clip(right - 1, 0, times.size - 1)
    nearest = np.where(
        np.abs(times[left] - targets) <= np.abs(times[right] - targets), left, right
    )
    ok = (
        np.abs(times[nearest] - targets) <= pd.Timedelta(max_time_diff).to_timedelta64()
    )

    out = hindcast.iloc[nearest[ok]].reset_index(drop=True)
    sat = passes[ok].add_prefix("sat_").reset_index()
    out = pd.concat([sat, out], axis=1).set_index("time")

    return out


# ---------------------------------------------------------------------------
# Areas, the SWOT nadir screen and fixed grids
# ---------------------------------------------------------------------------


def _cells_in_box(
    lon_range: tuple[float, float], lat_range: tuple[float, float]
) -> list[tuple[int, int]]:
    """``(lat_cell, lon_cell)`` of the 1-degree cells covering a lon/lat box."""

    lat0, lat1 = max(lat_range[0], -90.0), min(lat_range[1], 89.999)
    lon0, lon1 = lon_range
    lats = range(int(np.floor(lat0)), int(np.floor(lat1)) + 1)
    lons = sorted({int(np.floor(x)) % 360 for x in np.arange(lon0, lon1 + 1, 1.0)} | {int(np.floor(lon1)) % 360})

    return [(la, lo) for la in lats for lo in lons]


def altimeter_in_box(
    ds: xr.Dataset,
    lon_range: tuple[float, float],
    lat_range: tuple[float, float],
    *,
    margin_km: float = 0.0,
    time: slice | None = None,
    flags: tuple[int, ...] | None = (1, 2),
    min_depth: float | None = None,
    min_dist2coast: float | None = None,
    variables: tuple[str, ...] | None = None,
) -> pd.DataFrame:
    """
    Altimeter (or SWOT KaRIn) observations inside a lon/lat box.

    Parameters
    ----------
    ds : xr.Dataset
        Output of :func:`open_altimeter`.
    lon_range, lat_range : tuple of float
        ``(min, max)`` in degrees (longitude -180..180, not across the
        antimeridian).
    margin_km : float, optional
        Widen the box by this distance on every side. Default is 0.
    time, flags, min_depth, min_dist2coast, variables
        As for :func:`altimeter_near_points`.

    Returns
    -------
    pd.DataFrame
        One row per observation, with ``lon`` (-180..180), sorted by time.
    """

    dlat = np.rad2deg(margin_km / EARTH_RADIUS_KM)
    lat0, lat1 = lat_range[0] - dlat, lat_range[1] + dlat
    coslat = max(np.cos(np.deg2rad(max(abs(lat0), abs(lat1)))), 1e-6)
    dlon = dlat / coslat
    lon0, lon1 = lon_range[0] - dlon, lon_range[1] + dlon
    obs = _read_cells(
        ds,
        _cells_in_box((lon0, lon1), (lat0, lat1)),
        time=time,
        flags=flags,
        min_depth=min_depth,
        min_dist2coast=min_dist2coast,
        variables=variables,
    )
    inside = obs["lon"].between(lon0, lon1) & obs["latitude"].between(lat0, lat1)

    return obs[inside].sort_values("time").reset_index(drop=True)


def satellite_code(ds: xr.Dataset, name: str) -> int:
    """Code of a mission in an IMOS store (``satellite.attrs["flag_meanings"]``)."""

    names = ds["satellite"].attrs["flag_meanings"].split()
    if name not in names:
        raise KeyError(f"No satellite {name!r} in the store: {names}")

    return names.index(name)


def swot_nadir(
    ds: xr.Dataset,
    lon_range: tuple[float, float],
    lat_range: tuple[float, float],
    *,
    margin_km: float = 100.0,
    time: slice | None = None,
    min_depth: float | None = 10.0,
    flags: tuple[int, ...] | None = (1, 2),
) -> pd.DataFrame:
    """
    Observations of the SWOT nadir altimeter around an area (IMOS store).

    SWOT carries a conventional altimeter between its two KaRIn swaths: it
    measures the same pass at the same instant, 10-60 km from the KaRIn
    pixels, and is the reference of :func:`screen_with_nadir`.

    Parameters
    ----------
    ds : xr.Dataset
        IMOS altimeter store (:func:`open_altimeter`) with mission ``SWOT``.
    lon_range, lat_range : tuple of float
        The area; a point is ``(lon, lon), (lat, lat)``.
    margin_km : float, optional
        Observations up to this distance outside the area. Default is 100 km.
    time, min_depth, flags
        As for :func:`altimeter_near_points`; default ``min_depth`` 10 m.

    Returns
    -------
    pd.DataFrame
        1 Hz observations (``time``, ``lon``, ``latitude``, ``hs``, ...).
    """

    obs = altimeter_in_box(
        ds,
        lon_range,
        lat_range,
        margin_km=margin_km,
        time=time,
        flags=flags,
        min_depth=min_depth,
    )

    return obs[obs["satellite"] == satellite_code(ds, "SWOT")].reset_index(drop=True)


def nadir_at(
    targets: pd.DataFrame,
    nadir: pd.DataFrame,
    *,
    radius_km: float = 100.0,
    window: str = "15min",
) -> pd.DataFrame:
    """
    Nadir Hs of the same pass near each target: median of the nadir
    observations within *radius_km* and *window*.

    Parameters
    ----------
    targets : pd.DataFrame
        ``time``, ``lon``, ``lat`` (columns, or ``time`` as the index), e.g.
        KaRIn passes at a point or KaRIn cells of a grid.
    nadir : pd.DataFrame
        Output of :func:`swot_nadir`.
    radius_km : float, optional
        Search radius around each target. Default is 100 km.
    window : str, optional
        Largest time difference (one pass). Default is "15min".

    Returns
    -------
    pd.DataFrame
        On the index of *targets*: ``nadir_hs`` (NaN without nadir data) and
        ``nadir_n``.
    """

    t = _times(targets)
    out = pd.DataFrame({"nadir_hs": np.nan, "nadir_n": 0}, index=targets.index)
    if nadir.empty or len(targets) == 0:
        return out

    nadir = nadir.sort_values("time")
    ntime = pd.to_datetime(nadir["time"]).to_numpy()
    nlon, nlat, nhs = (nadir[c].to_numpy() for c in ("lon", "latitude", "hs"))
    tlon, tlat = targets["lon"].to_numpy(), targets["lat"].to_numpy()
    w = pd.Timedelta(window).to_timedelta64()
    order = np.argsort(t)
    # targets closer in time than the window share one nadir slice (one pass)
    breaks = np.flatnonzero(np.diff(t[order]) > w) + 1
    hs_out = np.full(len(targets), np.nan)
    n_out = np.zeros(len(targets), dtype=int)
    for group in np.split(order, breaks):
        lo = np.searchsorted(ntime, t[group].min() - w)
        hi = np.searchsorted(ntime, t[group].max() + w, side="right")
        if hi <= lo:
            continue
        dt = np.abs(ntime[lo:hi][None, :] - t[group][:, None])
        dist = haversine_km(
            nlon[None, lo:hi], nlat[None, lo:hi], tlon[group][:, None], tlat[group][:, None]
        )
        near = (dist <= radius_km) & (dt <= w)
        n_out[group] = near.sum(axis=1)
        if near.any():
            values = np.where(near, nhs[None, lo:hi], np.nan)
            has = n_out[group] > 0
            hs_out[group[has]] = np.nanmedian(values[has], axis=1)
    out["nadir_hs"], out["nadir_n"] = hs_out, n_out

    return out


def _times(df: pd.DataFrame) -> np.ndarray:
    """``time`` column, else the index, as datetime64[ns]."""

    t = df["time"] if "time" in df.columns else df.index

    return pd.to_datetime(t).to_numpy().astype("datetime64[ns]")


def screen_with_nadir(
    passes: pd.DataFrame,
    nadir: pd.DataFrame,
    *,
    radius_km: float = 100.0,
    window: str = "15min",
    tol_m: float = 0.75,
    tol_rel: float = 0.25,
) -> pd.DataFrame:
    """
    Flag KaRIn values much higher than the SWOT nadir of the same pass.

    A few KaRIn passes with quality flag 0 read far too high (4-8 m in a 2 m
    sea: rain cells, backscatter blooms) over areas up to ~30 km, and
    neither the flag nor the pixel spread shows it. The nadir altimeter sees
    the same pass at the same instant: a KaRIn value is kept unless it is
    higher than the nadir by more than ``max(tol_m, tol_rel x nadir)``.
    One-sided, because near the coast KaRIn is rightly lower than the nadir
    offshore; values without nadir data are kept; real storms pass, because
    the nadir sees them too.

    Parameters
    ----------
    passes : pd.DataFrame
        KaRIn values with ``hs``, ``lon``, ``lat`` and ``time`` (column or
        index): :func:`altimeter_passes` at a point, or :func:`grid_passes`.
    nadir : pd.DataFrame
        Output of :func:`swot_nadir`.
    radius_km, window
        As for :func:`nadir_at`.
    tol_m, tol_rel : float, optional
        Tolerance: absolute (m) and relative to the nadir Hs. Defaults 0.75 m
        and 25 %.

    Returns
    -------
    pd.DataFrame
        *passes* with ``nadir_hs``, ``nadir_n`` and ``ok``.
    """

    near = nadir_at(passes, nadir, radius_km=radius_km, window=window)
    out = passes.assign(
        nadir_hs=near["nadir_hs"].to_numpy(), nadir_n=near["nadir_n"].to_numpy()
    )
    excess = out["hs"] - out["nadir_hs"]
    tol = np.maximum(tol_m, tol_rel * out["nadir_hs"])
    out["ok"] = out["nadir_hs"].isna() | (excess <= tol)

    return out


@dataclass(frozen=True)
class SquareGrid:
    """
    Fixed square grid in a metric projection (UTM by default).

    Cells are ``(i, j)`` = column and row from the origin ``(x0, y0)``; a
    point belongs to the cell whose square contains it. Fixed in space, so
    observations of different passes (whose pixels move between passes) are
    binned on the same cells.

    Attributes
    ----------
    crs : str
        Projected CRS (e.g. ``"EPSG:32631"``).
    x0, y0 : float
        Lower-left corner of cell ``(0, 0)`` (m).
    size : float
        Cell side (m).
    """

    crs: str
    x0: float
    y0: float
    size: float

    @classmethod
    def around(
        cls, lon: ArrayLike, lat: ArrayLike, size_km: float, crs: str | None = None
    ) -> SquareGrid:
        """
        Grid covering some points, anchored on a multiple of the cell size.

        Parameters
        ----------
        lon, lat : array_like
            Points (degrees).
        size_km : float
            Cell side (km).
        crs : str, optional
            Projected CRS; default the UTM zone of the points' centre.
        """

        lon = np.asarray(lon, dtype=float)
        lat = np.asarray(lat, dtype=float)
        if crs is None:
            crs = utm_crs(float(np.mean(lon)), float(np.mean(lat)))
        size = 1000.0 * size_km
        x, y = _project(crs, lon, lat)

        return cls(
            crs, float(np.floor(x.min() / size) * size), float(np.floor(y.min() / size) * size), size
        )

    def index(self, lon: ArrayLike, lat: ArrayLike) -> tuple[np.ndarray, np.ndarray]:
        """Cell ``(i, j)`` of each point."""

        x, y = _project(self.crs, np.asarray(lon, dtype=float), np.asarray(lat, dtype=float))

        return (
            np.floor((x - self.x0) / self.size).astype(int),
            np.floor((y - self.y0) / self.size).astype(int),
        )

    def centre(self, i: ArrayLike, j: ArrayLike) -> tuple[np.ndarray, np.ndarray]:
        """Lon/lat of the centre of cells ``(i, j)``."""

        x = self.x0 + (np.asarray(i) + 0.5) * self.size
        y = self.y0 + (np.asarray(j) + 0.5) * self.size

        return _project(self.crs, x, y, inverse=True)

    def corners(self, i: ArrayLike, j: ArrayLike) -> tuple[np.ndarray, np.ndarray]:
        """Lon/lat of the 4 corners of cells ``(i, j)``, shape ``(n, 4)`` (counter-clockwise)."""

        i, j = np.atleast_1d(i)[:, None], np.atleast_1d(j)[:, None]
        x = self.x0 + (i + np.array([0, 1, 1, 0])) * self.size
        y = self.y0 + (j + np.array([0, 0, 1, 1])) * self.size

        return _project(self.crs, x, y, inverse=True)


def utm_crs(lon: float, lat: float) -> str:
    """EPSG code of the UTM zone of a point (WGS84)."""

    zone = int(np.floor((lon + 180.0) / 6.0)) % 60 + 1

    return f"EPSG:{32600 + zone if lat >= 0 else 32700 + zone}"


def _project(
    crs: str, a: np.ndarray, b: np.ndarray, inverse: bool = False
) -> tuple[np.ndarray, np.ndarray]:
    """lon/lat -> x/y in *crs* (or back with *inverse*)."""

    from pyproj import Transformer

    if inverse:
        transformer = Transformer.from_crs(crs, "EPSG:4326", always_xy=True)
    else:
        transformer = Transformer.from_crs("EPSG:4326", crs, always_xy=True)
    x, y = transformer.transform(a, b)

    return np.asarray(x), np.asarray(y)


def grid_passes(
    obs: pd.DataFrame,
    grid: SquareGrid,
    *,
    pass_keys: tuple[str, ...] = ("cycle", "pass"),
    cells: pd.DataFrame | None = None,
) -> pd.DataFrame:
    """
    One value per cell of a fixed grid and pass: the median of the pixels
    whose centre falls in the cell (SWOT KaRIn, :func:`altimeter_in_box`).

    Parameters
    ----------
    obs : pd.DataFrame
        Pixels with ``lon``, ``latitude``, ``time``, ``hs`` and the
        *pass_keys* columns.
    grid : SquareGrid
        The grid.
    pass_keys : tuple of str, optional
        Columns that identify a pass. Default ``("cycle", "pass")`` (SWOT).
    cells : pd.DataFrame, optional
        Keep only these cells (columns ``i``, ``j``).

    Returns
    -------
    pd.DataFrame
        One row per cell and pass: ``i``, ``j``, the *pass_keys*, ``time``
        (mean of the pixels), ``hs`` (median), ``hs_std``, ``n``
        (pixels), ``lon``, ``lat`` (cell centre), and ``depth`` and
        ``dist2coast`` (medians) when present.
    """

    columns = ["i", "j", *pass_keys, "time", "hs", "hs_std", "n", "lon", "lat"]
    extra = [c for c in ("depth", "dist2coast") if c in obs]
    if obs.empty:
        return pd.DataFrame(columns=[*columns, *extra])

    i, j = grid.index(obs["lon"].to_numpy(), obs["latitude"].to_numpy())
    obs = obs.assign(i=i, j=j, time=pd.to_datetime(obs["time"]))
    if cells is not None:
        obs = obs.merge(cells[["i", "j"]].drop_duplicates(), on=["i", "j"])
        if obs.empty:
            return pd.DataFrame(columns=[*columns, *extra])
    grouped = obs.groupby(["i", "j", *pass_keys], sort=True)
    out = grouped.agg(
        time=("time", "mean"),
        hs=("hs", "median"),
        hs_std=("hs", "std"),
        n=("hs", "size"),
        **{c: (c, "median") for c in extra},
    ).reset_index()
    out["lon"], out["lat"] = grid.centre(out["i"].to_numpy(), out["j"].to_numpy())

    return out[[*columns, *extra]].sort_values(["time", "i", "j"]).reset_index(drop=True)
