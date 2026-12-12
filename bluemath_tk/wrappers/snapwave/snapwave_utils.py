"""
SnapWave input/output helpers: enclosure, boundary and forcing files.

SnapWave case folders contain plain-text inputs next to ``snapwave.inp``:

- ``boundary.txt``: boundary node coordinates (one ``x y`` row per node).
- ``enclosure.txt``: vertices of the computational enclosure polygon.
- ``hs.txt``, ``tp.txt``, ``dir.txt``, ``spr.txt``, ``wl.txt``: forcing tables,
  first column time in seconds, then one column per boundary node.
- the observation-points file (``obsfile``), one ``x y`` row per point.
"""

from __future__ import annotations

import logging
import re
from pathlib import Path

import numpy as np
import pandas as pd
import xarray as xr
from shapely.geometry import LineString, MultiPolygon, Polygon

logger = logging.getLogger(__name__)

#: SnapWave history (``his_file``) variables -> short names.
POINT_VARS: dict[str, str] = {
    "point_hm0": "hs",
    "point_tp": "tp",
    "point_wavdir": "dir",
    "point_dirspr": "spr",
    "point_dw": "dw",  # depth-induced breaking dissipation (W/m²)
}

#: Attributes that replace SnapWave's: its his file labels the mean direction
#: (``thetam`` at the point) as the peak direction, and ``point_tp`` as a spectral
#: peak period, although without wind it is the domain-mean boundary period.
POINT_ATTRS: dict[str, dict[str, str]] = {
    "tp": {
        "units": "s",
        "long_name": "Wave period (boundary mean Tp without wind; not a spectral peak)",
    },
    "dir": {
        "units": "degree",
        "standard_name": "sea_surface_wave_from_direction",
        "long_name": "Mean wave from direction",
    },
}

#: Forcing variable -> file name inside a case folder.
FORCING_FILES: dict[str, str] = {
    "hs": "hs.txt",
    "tp": "tp.txt",
    "dir": "dir.txt",
    "spr": "spr.txt",
    "wl": "wl.txt",
}

#: Bulk variables expected by :func:`boundary_time_series`.
BOUNDARY_VARS: tuple[str, ...] = ("hs", "tp", "dir", "spr")

#: Largest directional spread (deg) SnapWave can take. Its boundary spectrum is
#: ``cos^ms`` with ``ms = 1 / σ² - 1`` (σ in rad), cut at ±90° of the direction:
#: ``ms`` reaches 0 (a flat half circle) at σ = 57.3° and turns negative beyond,
#: where the distribution peaks at ±90° of the wave direction. At 55° it is
#: nearly flat (``ms`` ≈ 0.09). A broader bulk spread is a mix of seas from
#: several directions: force their partitions instead.
MAX_SPREAD: float = 55.0


# ---------------------------------------------------------------------------
# Enclosure polygon
# ---------------------------------------------------------------------------


def open_boundary_enclosure(boundary: np.ndarray) -> Polygon:
    """
    SnapWave enclosure of an open boundary: a thin polygon around its nodes.

    SnapWave forces every mesh edge node inside the enclosure, so it must hold
    only the open (sea) boundary; a coast node inside it would radiate the
    boundary spectra into the domain. The polygon is the boundary polyline
    buffered by a quarter of its shortest segment, with flat ends.

    Parameters
    ----------
    boundary : np.ndarray
        ``(n, 2)`` open-boundary nodes in order (e.g.
        :func:`~bluemath_tk.topo_bathy.mesh.open_boundary_nodes`).

    Returns
    -------
    Polygon
        The enclosure.
    """

    boundary = np.asarray(boundary, dtype=float).reshape(-1, 2)
    segments = np.hypot(*np.diff(boundary, axis=0).T)
    width = 0.25 * float(segments[segments > 0].min())

    return LineString(boundary).buffer(width, cap_style="flat", join_style="mitre")


def write_polygon_vertices_to_txt(
    polygon: Polygon | MultiPolygon,
    out_path: str | Path,
    drop_closing_vertex: bool = True,
    fmt: str = "{x}, {y}",
) -> Path:
    """
    Write polygon exterior vertices to a SnapWave enclosure text file.

    Parameters
    ----------
    polygon : Polygon or MultiPolygon
        Enclosure geometry (every part's exterior is written).
    out_path : str or Path
        Output file path.
    drop_closing_vertex : bool, optional
        Omit the repeated closing vertex. Default is True.
    fmt : str, optional
        Per-vertex format with ``x`` and ``y`` placeholders.

    Returns
    -------
    Path
        The written file.
    """

    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    parts = polygon.geoms if isinstance(polygon, MultiPolygon) else [polygon]

    lines: list[str] = []
    for part in parts:
        ring = list(part.exterior.coords)
        if drop_closing_vertex and len(ring) > 1 and ring[0] == ring[-1]:
            ring = ring[:-1]
        lines.extend(fmt.format(x=x, y=y) for x, y in ring)
    out_path.write_text("\n".join(lines) + "\n", encoding="utf-8")

    return out_path


def write_points_to_txt(points: np.ndarray, out_path: str | Path) -> Path:
    """
    Write ``(x, y)`` points (boundary nodes or observation points) to a file.

    Parameters
    ----------
    points : np.ndarray
        ``(n, 2)`` coordinates.
    out_path : str or Path
        Output file path.

    Returns
    -------
    Path
        The written file.
    """

    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    np.savetxt(out_path, np.asarray(points, dtype=float).reshape(-1, 2), fmt="%.8f")

    return out_path


def write_wind_samples(
    case_dir: str | Path,
    wind: xr.Dataset,
    speed_filename: str = "u10.txt",
    direction_filename: str = "u10dir.txt",
) -> tuple[Path, Path]:
    """
    Write a wind field as SnapWave ``u10`` / ``u10dir`` sample files (``x y value``).

    SnapWave interpolates the samples onto the mesh (0 outside the sample
    cloud, so the field must cover the whole mesh) and the directions
    linearly in degrees before converting them. Directions are therefore
    written continuous around the field's vector-mean direction (e.g. 350 and
    370, not 350 and 10), which interpolates correctly for any field
    spanning less than 180 degrees.

    Parameters
    ----------
    case_dir : str or Path
        Case folder.
    wind : xr.Dataset
        ``u10`` and ``v10`` (m/s) on ``(latitude, longitude)`` (see
        :func:`bluemath_tk.waves.wind.wind_field_at`).
    speed_filename, direction_filename : str, optional
        File names, referenced as ``u10`` / ``u10dir`` in ``snapwave.inp``.

    Returns
    -------
    tuple[Path, Path]
        The speed and direction files.
    """

    from ...waves.wind import wind_speed_direction

    lon, lat = np.meshgrid(wind["longitude"].values, wind["latitude"].values)
    u10 = wind["u10"].transpose("latitude", "longitude").values
    v10 = wind["v10"].transpose("latitude", "longitude").values
    speed, direction = wind_speed_direction(u10, v10)
    _, mean_dir = wind_speed_direction(np.nanmean(u10), np.nanmean(v10))
    direction = mean_dir + np.mod(direction - mean_dir + 180.0, 360.0) - 180.0

    paths = []
    for name, values in [(speed_filename, speed), (direction_filename, direction)]:
        path = Path(case_dir) / name
        np.savetxt(path, np.c_[lon.ravel(), lat.ravel(), values.ravel()], fmt="%.5f")
        paths.append(path)

    return paths[0], paths[1]


# ---------------------------------------------------------------------------
# Reading case folders
# ---------------------------------------------------------------------------


def parse_snapwave_inp(path: str | Path) -> dict[str, str]:
    """
    Parse a ``snapwave.inp`` file into a flat ``{key: value}`` dict of strings.

    Parameters
    ----------
    path : str or Path
        The ``snapwave.inp`` file.

    Returns
    -------
    dict[str, str]
        Keyword values (comments after ``#`` ignored).
    """

    entries: dict[str, str] = {}
    for line in Path(path).read_text(encoding="utf-8").splitlines():
        line = line.split("#", 1)[0].strip()
        if "=" in line:
            key, value = line.split("=", 1)
            entries[key.strip()] = value.strip()

    return entries


def read_xy_table(path: str | Path) -> np.ndarray:
    """
    Read a whitespace- or comma-separated ``x y`` coordinate file.

    Parameters
    ----------
    path : str or Path
        Text file with at least two numeric columns.

    Returns
    -------
    np.ndarray
        ``(n, 2)`` coordinates.

    Raises
    ------
    ValueError
        If the file has no coordinate rows.
    """

    rows = []
    for line in Path(path).read_text(encoding="utf-8").splitlines():
        parts = line.replace(",", " ").split()
        if len(parts) >= 2:
            rows.append([float(parts[0]), float(parts[1])])
    if not rows:
        raise ValueError(f"No coordinates found in {path}")

    return np.asarray(rows, dtype=float)


def read_enclosure_polygon(case_dir: str | Path) -> Polygon:
    """
    Read ``enclosure.txt`` from a case folder.

    Parameters
    ----------
    case_dir : str or Path
        SnapWave case folder.

    Returns
    -------
    Polygon
        The enclosure.
    """

    return Polygon(read_xy_table(Path(case_dir) / "enclosure.txt"))


def read_boundary_nodes(case_dir: str | Path) -> np.ndarray:
    """
    Read ``boundary.txt`` from a case folder.

    Parameters
    ----------
    case_dir : str or Path
        SnapWave case folder.

    Returns
    -------
    np.ndarray
        ``(n_nodes, 2)`` boundary node coordinates.
    """

    return read_xy_table(Path(case_dir) / "boundary.txt")


def read_forcing_table(path: str | Path) -> pd.DataFrame:
    """
    Read a SnapWave forcing file (e.g. ``hs.txt``) as a time-indexed table.

    Parameters
    ----------
    path : str or Path
        Forcing file: time (s) in the first column, one column per node.

    Returns
    -------
    pd.DataFrame
        Index time in seconds, columns ``b0``, ``b1``, ... per boundary node.
    """

    data = np.atleast_2d(np.loadtxt(path, dtype=float))
    columns = [f"b{i}" for i in range(data.shape[1] - 1)]

    return pd.DataFrame(data[:, 1:], index=data[:, 0], columns=columns)


def read_his_file(
    case_dir: str | Path, his_file: str = "output_sites.nc"
) -> xr.Dataset:
    """
    Load a SnapWave history (observation points) NetCDF, renamed to short names.

    ``point_hm0``/``point_tp``/``point_wavdir``/``point_dirspr``/``point_dw``
    become ``hs``/``tp``/``dir``/``spr``/``dw``; the ``runtime`` dimension and bookkeeping
    variables (``crs``, ``station_id``) are dropped. ``tp`` and ``dir`` get the attributes
    of ``POINT_ATTRS`` in place of SnapWave's peak labels.

    Parameters
    ----------
    case_dir : str or Path
        SnapWave case folder.
    his_file : str, optional
        History file name (``his_file`` in ``snapwave.inp``).

    Returns
    -------
    xr.Dataset
        Loaded dataset on ``(time, stations)``.
    """

    with xr.open_dataset(Path(case_dir) / his_file) as ds:
        ds = ds.drop_dims(["runtime"], errors="ignore")
        ds = ds.drop_vars(["crs", "station_id"], errors="ignore").load()

    ds = ds.rename({k: v for k, v in POINT_VARS.items() if k in ds.data_vars})
    for name, attrs in POINT_ATTRS.items():
        if name in ds:
            ds[name].attrs = dict(attrs)
    return ds


# ---------------------------------------------------------------------------
# Forcing
# ---------------------------------------------------------------------------


#: Final relative error above which a SnapWave run did not converge.
MAX_ERROR = 0.01


def read_convergence(case_dir: str | Path, log_file: str = "wrapper_out.log") -> float:
    """
    Relative error of SnapWave's last iteration, from the run log.

    SnapWave stops at ``niter`` sweeps whatever the error; an error near 1
    means the solution never settled (e.g. wind mode under swell and light
    wind), while converged runs end below ~1e-3.

    Parameters
    ----------
    case_dir : str or Path
        Case folder.
    log_file : str, optional
        Standard output of the run. Default is "wrapper_out.log".

    Returns
    -------
    float
        Error of the last iteration.

    Raises
    ------
    ValueError
        If the log has no iteration line (the run did not start or crashed).
    """

    text = (Path(case_dir) / log_file).read_text(errors="replace")
    errors = re.findall(r"iteration\s+\d+\s+error\s*=\s*([-+.\dEe]+)", text)
    if not errors:
        raise ValueError(f"no iteration in {Path(case_dir) / log_file}")

    return float(errors[-1])


def boundary_time_series(
    forcing: xr.Dataset,
    node_dim: str = "node",
    key_suffix: str = "nodes",
    variables: tuple[str, ...] = BOUNDARY_VARS,
) -> dict[str, list]:
    """
    Turn a ``(time, node)`` boundary forcing dataset into per-case parameters.

    One SnapWave case is run per time step; this returns, for each variable,
    one list of per-node values per time step, plus ``tref`` (the SnapWave
    reference time ``YYYYmmdd HHMMSS``), ready for ``metamodel_parameters``
    of :class:`~bluemath_tk.wrappers.snapwave.SnapWaveModelWrapper`.

    Parameters
    ----------
    forcing : xr.Dataset
        Dataset with dims ``(time, node_dim)`` and the bulk *variables*
        (directions nautical, coming from). Nodes are sorted by their
        coordinate, which must follow the order of ``boundary.txt``.
    node_dim : str, optional
        Boundary-node dimension name. Default is "node".
    key_suffix : str, optional
        Output keys are ``f"{var}_{key_suffix}"``. Default is "nodes"
        (``hs_nodes``, ...).
    variables : tuple of str, optional
        Variables to export. Default is ``("hs", "tp", "dir", "spr")``.
        ``spr`` is clipped at :data:`MAX_SPREAD` (with a warning).

    Returns
    -------
    dict[str, list]
        ``{f"{var}_{key_suffix}": [[v_node0, v_node1, ...], ...], "tref": [...]}``.

    Raises
    ------
    ValueError
        If *node_dim* or a variable is missing.
    """

    if node_dim not in forcing.dims:
        raise ValueError(
            f"forcing must have a {node_dim!r} dimension; got {dict(forcing.sizes)}"
        )
    missing = [v for v in variables if v not in forcing]
    if missing:
        raise ValueError(f"forcing is missing variables: {missing}")

    nodes = forcing[node_dim].values
    if nodes.dtype.kind in "OUS" and all(str(n).isdigit() for n in nodes):
        # numeric ids stored as strings: sort 1, 2, ..., 10, not "1", "10", "2"
        forcing = forcing.isel({node_dim: np.argsort([int(n) for n in nodes])})
    else:
        forcing = forcing.sortby(node_dim)
    forcing = forcing.transpose("time", node_dim, ...)
    if "spr" in variables:
        broad = int((forcing["spr"] > MAX_SPREAD).sum())
        if broad:
            logger.warning(
                "spr above %.0f deg (SnapWave's broadest) in %d of %d values: clipped",
                MAX_SPREAD, broad, forcing["spr"].size,
            )
        forcing = forcing.assign(spr=forcing["spr"].clip(max=MAX_SPREAD))
    out: dict[str, list] = {
        f"{var}_{key_suffix}": forcing[var].values.tolist() for var in variables
    }
    out["tref"] = pd.to_datetime(forcing.time.values).strftime("%Y%m%d %H%M%S").tolist()

    return out
