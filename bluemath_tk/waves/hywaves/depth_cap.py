"""
Project: BlueMath_tk
Sub-Module: waves.hywaves.depth_cap
Author: GeoOcean Research Group, Universidad de Cantabria
Repository: https://github.com/GeoOcean/BlueMath_tk.git
Status: Under development (Working)

Depth cap of the linear sum.

Each goal is trained alone, and its waves break in the nearshore model, so at
every site the Hs / h of one goal stays under a ceiling set by depth-induced
breaking. The linear sum adds energy that a run with every goal would break:
in the biggest seas the sum goes above that ceiling at shallow sites. The cap
brings it back:

    cap = ceiling(Tp) x h

with h the water depth of the hour (mesh depth + water level) and the
ceiling, per site, the highest Hs / h of the training cases whose boundary Tp
is in the same band as the Tp of the hour (:data:`TP_BANDS`). The period
matters because breaking dissipation goes as 1 / Tp (Baldock): long waves
reach a higher Hs / h before they lose their energy, so the highest case of
all (a long-period one) sits above what a shorter storm reaches. A band
without a case at a site takes the site's highest over all cases.

Hs becomes ``min(Hs, cap)``; the summed spectrum is scaled by the same energy
factor ``(cap / Hs)^2``, so its shape (Tp, direction, spreading) is kept. The
ceiling needs only the training cases: nothing is fitted on dynamic runs.
"""

from __future__ import annotations

import warnings
from collections.abc import Mapping, Sequence

import numpy as np
import xarray as xr
from numpy.typing import ArrayLike

#: wavespectra stats that scale with the square root of the energy.
HEIGHT_STATS = frozenset({"hs", "hmax"})
#: Depths (m) at or below which a case does not count for the ceiling (nearly dry: Hs / h blows up).
MIN_DEPTH = 0.5
#: Inner edges (s) of the Tp bands of the ceiling: < 7, 7-9, 9-11, 11-13, >= 13 s.
TP_BANDS = (7.0, 9.0, 11.0, 13.0)


def tp_band(tp: ArrayLike, bands: Sequence[float] = TP_BANDS) -> np.ndarray:
    """Band index of each Tp (0 to ``len(bands)``); NaN Tp gives ``len(bands) + 1``."""
    tp = np.asarray(tp, dtype=float)
    return np.where(np.isfinite(tp), np.digitize(tp, bands), len(bands) + 1)


def depth_ceiling(
    hs: ArrayLike,
    depth: ArrayLike,
    tp: ArrayLike,
    bands: Sequence[float] = TP_BANDS,
    min_depth: float = MIN_DEPTH,
) -> np.ndarray:
    """
    Per Tp band and site, the highest Hs / h over the training cases.

    Parameters
    ----------
    hs : array-like
        Hs (m) on ``(case, site)``; NaN where a case does not reach a site.
    depth : array-like
        Water depth h (m), broadcastable to ``(case, site)`` (e.g. mesh depth
        + the case water level).
    tp : array-like
        Boundary Tp (s) of each case, ``(case,)``.
    bands : sequence of float, optional
        Inner edges of the Tp bands (:data:`TP_BANDS`).
    min_depth : float, optional
        Cases with ``h <= min_depth`` at a site are ignored there.

    Returns
    -------
    np.ndarray
        ``(len(bands) + 1, site)`` ceilings. A band without a case at a site
        takes the site's highest over all cases; NaN where no case counts.
    """
    hs = np.asarray(hs, dtype=float)
    depth = np.broadcast_to(np.asarray(depth, dtype=float), hs.shape)
    with np.errstate(invalid="ignore", divide="ignore"):
        ratio = np.where(depth > min_depth, hs / depth, np.nan)
    band = tp_band(tp, bands)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)  # all-NaN sites and bands
        highest = np.nanmax(ratio, axis=0)
        per_band = np.stack([np.nanmax(ratio[band == b], axis=0) if (band == b).any()
                             else np.full(ratio.shape[1], np.nan) for b in range(len(bands) + 1)])
    return np.where(np.isfinite(per_band), per_band, highest[None, :])


def select_ceiling(ceiling: xr.DataArray, tp: xr.DataArray, bands: Sequence[float] = TP_BANDS) -> xr.DataArray:
    """
    Ceiling of each hour and site: the row of *ceiling* (``(tp_band, sites)``,
    :func:`depth_ceiling`) for the band of *tp* (``(time, sites)``, the Tp of
    the summed sea). A NaN Tp takes the site's highest band.
    """
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)  # sites without a ceiling
        highest = ceiling.max("tp_band").values
    rows = np.vstack([ceiling.transpose("tp_band", "sites").values, highest[None, :]])
    index = tp_band(tp.transpose("time", "sites").values, bands)
    values = np.take_along_axis(rows, index, axis=0)
    return xr.DataArray(values, dims=("time", "sites"), coords={"time": tp["time"], "sites": tp["sites"]})


def cap_factor(hs: xr.DataArray, cap: xr.DataArray) -> xr.DataArray:
    """
    Hs multiplier ``min(1, cap / Hs)``.

    It is 1 below the cap, where Hs is 0 or NaN, and where the cap is NaN
    (a site without a ceiling is not capped).
    """
    with np.errstate(invalid="ignore", divide="ignore"):
        factor = (cap / hs).where(hs > 0)
    return factor.clip(max=1.0).fillna(1.0)


def _stat_name(bulk: xr.Dataset, variables: Mapping[str, str], stat: str) -> str:
    names = [name for name, s in variables.items() if s == stat and name in bulk]
    if not names:
        raise ValueError(f"The depth cap needs the wavespectra stat {stat!r} among the variables")
    return names[0]


def apply_depth_cap(
    bulk: xr.Dataset,
    ceiling: xr.DataArray,
    depth: xr.DataArray,
    variables: Mapping[str, str],
    spectra: xr.Dataset | None = None,
    bands: Sequence[float] = TP_BANDS,
) -> tuple[xr.Dataset, xr.Dataset | None]:
    """
    Cap a reconstruction at ``ceiling(Tp) x depth``.

    Parameters
    ----------
    bulk : xr.Dataset
        Bulk parameters of the linear sum, on ``(time, sites)``.
    ceiling : xr.DataArray
        ``(tp_band, sites)`` ceilings (:func:`depth_ceiling`).
    depth : xr.DataArray
        Water depth h (m) on ``(time, sites)``.
    variables : mapping
        Output name -> wavespectra stat of *bulk*. The variable with the stat
        ``"tp"`` picks the band, the one with ``"hs"`` sets the factor; the
        :data:`HEIGHT_STATS` variables are scaled by it and the others
        (periods, directions) are kept.
    spectra : xr.Dataset, optional
        Summed ``efth`` of the same sum, scaled by the factor squared.
    bands : sequence of float, optional
        The Tp bands of *ceiling*.

    Returns
    -------
    tuple[xr.Dataset, xr.Dataset | None]
        The capped bulk parameters and spectra.

    Raises
    ------
    ValueError
        If no variable has the stat ``"hs"`` or ``"tp"``.
    """
    hs, tp = _stat_name(bulk, variables, "hs"), _stat_name(bulk, variables, "tp")
    cap = select_ceiling(ceiling, bulk[tp], bands) * depth.clip(min=0.0)
    factor = cap_factor(bulk[hs], cap)
    out = bulk.copy()
    for name, stat in variables.items():
        if stat in HEIGHT_STATS and name in out:
            out[name] = (out[name] * factor).astype(out[name].dtype)
    if spectra is not None:
        spectra = spectra.copy()
        spectra["efth"] = (spectra["efth"] * factor**2).astype(spectra["efth"].dtype)
    return out, spectra
