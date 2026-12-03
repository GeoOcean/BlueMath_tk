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

The ceiling is SnapWave's: its breaking threshold is a fixed ``gamma x h``
(on Hrms) and its Baldock dissipation goes as 1 / T, so swell and wind sea
differ only through the period; the spectral width does not enter.

A check, not used by the cap: a ceiling per site as a formula of the local
steepness ``s = 2 pi Hs / (g Tp^2)`` (:class:`CeilingFormula`,
:data:`CEILING_FORMULAS`), fitted to the upper envelope of the training cases
that break at the site (:func:`fit_ceilings`, :func:`ceiling_lift`); the Hs it
allows at a depth and Tp: :func:`solve_ceiling_cap`. At a fixed site ``s`` and
Hs / h move together for a given Tp, so a ceiling falling with ``s`` is a
ceiling rising with Tp: the same information as the Tp bands.
"""

from __future__ import annotations

import warnings
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass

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


# ---------------------------------------------------------------------------
# Breaking ceiling as a function of the local steepness
# ---------------------------------------------------------------------------

#: Gravity (m/s²) of the deep-water wavelength in :func:`steepness`.
GRAVITY = 9.81
#: Steepness bins of the envelope in :func:`breaking_envelope`.
ENVELOPE_BINS = 8


def steepness(hs: ArrayLike, tp: ArrayLike) -> np.ndarray:
    """Wave steepness ``s = Hs / L0 = 2 pi Hs / (g Tp^2)`` (deep-water wavelength of Tp)."""
    hs, tp = np.asarray(hs, dtype=float), np.asarray(tp, dtype=float)
    with np.errstate(invalid="ignore", divide="ignore"):
        return 2.0 * np.pi * hs / (GRAVITY * tp**2)


@dataclass(frozen=True)
class CeilingFormula:
    """
    A breaking ceiling ``Hs / h = f(s, *params)`` of the local steepness s.

    Attributes
    ----------
    name : str
        Key in :data:`CEILING_FORMULAS`.
    function : callable
        ``f(s, *params)``, vectorised (params broadcast against s).
    params : tuple of str
        Parameter names, in the order of *function*.
    lower, upper : tuple of float
        Bounds of the fit.
    start : callable
        ``start(s_envelope, y_envelope) -> params``: first guess of the fit.
    """

    name: str
    function: Callable[..., np.ndarray]
    params: tuple[str, ...]
    lower: tuple[float, ...]
    upper: tuple[float, ...]
    start: Callable[[np.ndarray, np.ndarray], Sequence[float]]

    def __call__(self, s: ArrayLike, *params: ArrayLike) -> np.ndarray:
        return self.function(np.asarray(s, dtype=float), *params)


def _tanh(s, a, b, c):
    return np.asarray(a) + np.asarray(b) * np.tanh(np.asarray(c) * s)


def _constant(s, a):
    return np.asarray(a) + 0.0 * s


#: The formulas :func:`fit_ceiling` knows. ``tanh``: ``a + b tanh(c s)``, a saturating shape
#: (the one Battjes and Stive 1985 used for the gamma of their breaking model against the
#: offshore steepness; here a different quantity, Hs / h at the site against the local s);
#: b may be negative (the ceiling may fall with s). ``constant``: one Hs / h for every s.
CEILING_FORMULAS: dict[str, CeilingFormula] = {
    f.name: f
    for f in (
        CeilingFormula("tanh", _tanh, ("a", "b", "c"), (0.0, -2.0, 1.0), (3.0, 2.0, 500.0),
                       lambda se, ye: (float(np.max(ye)), 0.0, 50.0)),
        CeilingFormula("constant", _constant, ("a",), (0.0,), (3.0,), lambda se, ye: (float(np.max(ye)),)),
    )
}


def ceiling_formula(formula: str | CeilingFormula) -> CeilingFormula:
    """A :class:`CeilingFormula` from its name in :data:`CEILING_FORMULAS` (or itself)."""
    if isinstance(formula, CeilingFormula):
        return formula
    if formula not in CEILING_FORMULAS:
        raise ValueError(f"Unknown ceiling formula {formula!r}: one of {sorted(CEILING_FORMULAS)}")
    return CEILING_FORMULAS[formula]


def breaking_envelope(s: ArrayLike, y: ArrayLike, n_bins: int = ENVELOPE_BINS) -> tuple[np.ndarray, np.ndarray]:
    """
    Upper envelope of ``(s, y)``: the point of highest *y* in each of *n_bins*
    equal-count bins of *s*.

    Returns
    -------
    s, y : np.ndarray
        The envelope points, sorted by *s*.
    """
    s, y = np.asarray(s, dtype=float), np.asarray(y, dtype=float)
    keep = np.isfinite(s) & np.isfinite(y)
    s, y = s[keep], y[keep]
    if s.size == 0:
        return s, y
    edges = np.unique(np.quantile(s, np.linspace(0.0, 1.0, n_bins + 1)))
    which = np.digitize(s, edges[1:-1])
    index = np.array([np.flatnonzero(which == b)[np.argmax(y[which == b])] for b in np.unique(which)])
    index = index[np.argsort(s[index])]
    return s[index], y[index]


def fit_ceiling(
    s: ArrayLike,
    y: ArrayLike,
    formula: str | CeilingFormula = "tanh",
    n_bins: int = ENVELOPE_BINS,
) -> np.ndarray:
    """
    Fit a :class:`CeilingFormula` to the upper envelope of the breaking points
    of one site (:func:`breaking_envelope`), by least squares: the curve runs
    through the envelope, so some breaking points stay above it
    (:func:`ceiling_lift`).

    Parameters
    ----------
    s : array-like
        Local steepness of the breaking points (:func:`steepness`).
    y : array-like
        Their Hs / h.
    formula : str or CeilingFormula, optional
        Name in :data:`CEILING_FORMULAS` or a formula. Default ``"tanh"``.
    n_bins : int, optional
        Envelope bins; fewer envelope points than parameters give no fit.

    Returns
    -------
    np.ndarray
        The parameters (``formula.params``); NaN when there is no fit.
    """
    from scipy.optimize import curve_fit

    f = ceiling_formula(formula)
    nan = np.full(len(f.params), np.nan)
    se, ye = breaking_envelope(s, y, n_bins)
    if se.size < len(f.params):
        return nan
    lower, upper = np.asarray(f.lower, float), np.asarray(f.upper, float)
    start = np.clip(np.asarray(f.start(se, ye), float), lower, upper)
    try:
        params, _ = curve_fit(f.function, se, ye, p0=start, bounds=(lower, upper), maxfev=5000)
    except RuntimeError:
        return nan
    return params


def fit_ceilings(
    s: ArrayLike,
    y: ArrayLike,
    breaking: ArrayLike,
    formula: str | CeilingFormula = "tanh",
    min_points: int = 20,
    n_bins: int = ENVELOPE_BINS,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """
    Per site, :func:`fit_ceiling` on its breaking points.

    Parameters
    ----------
    s, y : array-like
        Local steepness and Hs / h on ``(case, site)``; NaN where a case does
        not count (no energy, nearly dry).
    breaking : array-like
        ``(case, site)`` True where the case breaks at the site.
    formula : str or CeilingFormula, optional
        As :func:`fit_ceiling`.
    min_points : int, optional
        Sites with fewer breaking points get no fit.
    n_bins : int, optional
        As :func:`fit_ceiling`.

    Returns
    -------
    params : np.ndarray
        ``(site, n_params)``; NaN rows where there is no fit.
    lift : np.ndarray
        ``(site,)`` :func:`ceiling_lift` over the breaking points of each site.
    n : np.ndarray
        ``(site,)`` breaking points of each site.
    """
    f = ceiling_formula(formula)
    s, y = np.asarray(s, dtype=float), np.asarray(y, dtype=float)
    use = np.asarray(breaking, dtype=bool) & np.isfinite(s) & np.isfinite(y)
    n = use.sum(axis=0)
    params = np.full((s.shape[1], len(f.params)), np.nan)
    lift = np.full(s.shape[1], np.nan)
    for k in np.flatnonzero(n >= min_points):
        sk, yk = s[use[:, k], k], y[use[:, k], k]
        params[k] = fit_ceiling(sk, yk, f, n_bins)
        lift[k] = ceiling_lift(sk, yk, params[k], f)
    return params, lift, n


def ceiling_lift(
    s: ArrayLike, y: ArrayLike, params: ArrayLike, formula: str | CeilingFormula = "tanh"
) -> float:
    """
    How far the breaking points of one site rise above its fitted ceiling:
    ``max(y - f(s))``, 0 when none is above, NaN without a fit. ``f + lift``
    holds every breaking point of the training cases.
    """
    f = ceiling_formula(formula)
    params = np.asarray(params, dtype=float)
    s, y = np.asarray(s, dtype=float), np.asarray(y, dtype=float)
    keep = np.isfinite(s) & np.isfinite(y)
    if not np.all(np.isfinite(params)) or not keep.any():
        return float("nan")
    return float(max(0.0, np.max(y[keep] - f(s[keep], *params))))


def solve_ceiling_cap(
    depth: ArrayLike,
    tp: ArrayLike,
    params: ArrayLike,
    formula: str | CeilingFormula = "tanh",
    lift: ArrayLike = 0.0,
    s_range: tuple[ArrayLike, ArrayLike] | None = None,
    iterations: int = 40,
) -> np.ndarray:
    """
    Highest Hs under a steepness ceiling: the Hs where
    ``Hs / h = f(s(Hs, Tp)) + lift``, by bisection on ``(0, 3 h]`` (s holds Hs
    itself; with a ceiling above 0 at small s there is one crossing).

    Parameters
    ----------
    depth, tp : array-like
        Water depth h (m) and Tp (s), broadcastable together.
    params : array-like
        Formula parameters on the last axis, broadcastable with *depth*
        before it (e.g. ``(site, n_params)`` with *depth* ``(time, site)``).
    formula : str or CeilingFormula, optional
        Default ``"tanh"``.
    lift : array-like, optional
        Added to the ceiling (:func:`ceiling_lift`).
    s_range : tuple of array-like, optional
        ``(s_min, s_max)``: s is clipped to it before *formula* is evaluated
        (the ceiling is flat outside the steepness of the fitted cases).

    Returns
    -------
    np.ndarray
        The capped Hs (m); NaN where a parameter or input is NaN; ``0`` where
        ``h <= 0``. Where the ceiling stays above every Hs up to ``3 h`` the
        result is ``3 h`` (no cap in practice).
    """
    f = ceiling_formula(formula)
    params = np.asarray(params, dtype=float)
    depth, tp = np.broadcast_arrays(np.asarray(depth, float), np.asarray(tp, float))
    columns = [params[..., i] for i in range(params.shape[-1])]
    lift = np.asarray(lift, dtype=float)

    def excess(hs):
        s = steepness(hs, tp)
        if s_range is not None:
            s = np.clip(s, s_range[0], s_range[1])
        with np.errstate(invalid="ignore", divide="ignore"):
            return hs / depth - (f(s, *columns) + lift)

    h = np.where(depth > 0, depth, np.nan)
    low, high = np.zeros_like(h), 3.0 * h
    for _ in range(iterations):
        mid = 0.5 * (low + high)
        above = excess(mid) > 0
        high = np.where(above, mid, high)
        low = np.where(above, low, mid)
    out = 0.5 * (low + high)
    out = np.where(np.isfinite(excess(out)), out, np.nan)
    return np.where(depth > 0, out, np.where(np.isfinite(depth), 0.0, np.nan))
