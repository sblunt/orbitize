"""
orbitize.ltt
============

Optional light-travel-time (LTT, or Rømer delay) correction for relative
astrometry.

The problem
-----------
A relative astrometric measurement at observed time ``t_obs`` compares the
position of the companion with that of the star in the *same* image. But
the photons from the two bodies were not emitted at the same time: the body
farther from us along the line of sight emitted its light earlier. If the
companion sits a distance ``z`` behind the star (``z > 0`` away from the
observer), its light left it a time

    dt = z / c          (z = 1 au  ->  dt = 499.0 s = 5.78e-3 d)

before the star's light left the star. So the measured relative position is
the orbit evaluated at the *emission* time

    t_emit = t_obs - z(t_emit) / c                                  (1)

not at ``t_obs``. The companion appears displaced by ~``v_sky * dt``, where
``v_sky`` is its sky-plane speed.

Size of the effect
------------------
For a circular orbit of semi-major axis ``a`` around total mass ``M``, at
the point of maximum line-of-sight separation (``z = a``, edge-on), the
displacement is

    dtheta = v * a / c / d  =  0.0099 mas * sqrt(a/au) * sqrt(M/Msun) * (10 pc / d)

i.e. 0.01 mas at 1 au, 0.1 mas at 100 au and 0.31 mas at 1000 au for a
solar-mass system at 10 pc. It grows for edge-on orbits, nearby systems and
wide companions, and it is of order the ~0.05-0.1 mas precision of
VLTI/GRAVITY for companions beyond ~30-100 au at 10 pc. For everything else
it is negligible, which is why it is opt-in.

There is a second-order time-of-flight effect too: the whole system's
distance changes with its systemic radial velocity (``dt = v_sys * t / c``,
a uniform time stretch, absorbed into the period for a single system) and
the orbit's own ``z`` changes the apparent period slightly. Only the
relative, orbit-dependent delay of eq. (1) is modelled here.

Sign conventions
----------------
orbitize's ``vz`` is positive for a receding body. The line-of-sight
coordinate used here, ``z = r sin(i) sin(nu + omega)`` [au], has
``dz/dt = vz`` and so is positive *away* from the observer. A companion with
``z > 0`` is behind the star, its light is older, and its emission time is
earlier than ``t_obs``.

Usage
-----
Drop-in replacement for ``orbitize.kepler.calc_orbit``::

    from orbitize import ltt
    raoff, decoff, vz, tanom = ltt.calc_orbit(epochs, sma, ecc, inc, aop, pan,
                                              tau, plx, mtot)

or make an orbitize ``System`` that applies it to every companion::

    from orbitize import ltt
    sys = ltt.LTTSystem(num_secondary_bodies, data_table, m0, plx, ...)
    # then use ``sys`` exactly like orbitize.system.System

``LTTSystem`` adds the correction to the Keplerian relative orbit of each
companion and leaves the star's reflex motion, radial velocities and
brightness untouched. ``light_travel_time=False`` turns it off again
without changing the class.

To decide whether it matters for a particular data set::

    ltt.expected_delta_chi2(sys, params)   # upper bound; ~1: invisible, >~10: matters

Two practical notes. The correction is first order in ``v/c`` (default
``method="linear"``: shift = -v_sky z/c, one Kepler solve); the iterative
solution of the emission time is kept as ``method="iterative"`` for
reference and agrees to ~1e-5 mas. And because the shift is of order
``v_sky`` times seconds to days, the time stamps of the data must be good
to much better than the delay for the correction to mean anything: epochs
rounded to 0.01 d (864 s) carry a position error of the same order as the
effect itself for close-in companions.
"""

import warnings

import numpy as np
import astropy.units as u
import astropy.constants as consts

from orbitize import kepler, system, basis

__all__ = [
    "LTT_DAYS_PER_AU",
    "los_distance",
    "light_travel_delay",
    "emission_epochs",
    "sky_velocity",
    "ltt_shift_linear",
    "expected_delta_chi2",
    "calc_orbit",
    "ltt_offset",
    "max_ltt_offset_mas",
    "LTTSystem",
]

#: light travel time across 1 au, in days (499.005 s)
LTT_DAYS_PER_AU = float((u.au / consts.c).to(u.day).value)


# ---------------------------------------------------------------------------
# Geometry
# ---------------------------------------------------------------------------
def los_distance(tanom, sma, ecc, inc, aop):
    """Line-of-sight coordinate of the companion relative to the star.

    ``z = r sin(i) sin(nu + omega)``, positive **away** from the observer
    (same sign as orbitize's ``vz``: dz/dt = vz).

    Args:
        tanom (np.array): true anomaly [rad], any shape broadcastable with
            the orbital elements.
        sma (float or np.array): semi-major axis [au].
        ecc, inc, aop (float or np.array): eccentricity, inclination [rad],
            argument of periastron [rad].

    Returns:
        np.array: z [au].

    Written: Michelle Hill, 2026
    """
    r = sma * (1.0 - ecc**2) / (1.0 + ecc * np.cos(tanom))
    return r * np.sin(inc) * np.sin(tanom + aop)


def light_travel_delay(z_au):
    """Light travel time across a line-of-sight distance, in days.

    Args:
        z_au (float or np.array): line-of-sight distance [au], positive away
            from the observer.

    Returns:
        float or np.array: delay [days]. Positive means the companion's
        light is *older* than the star's.

    Written: Michelle Hill, 2026
    """
    return np.asarray(z_au, dtype=float) * LTT_DAYS_PER_AU


def sky_velocity(tanom, sma, ecc, inc, aop, pan, plx, mtot):
    """Sky-plane velocity of the companion relative to the star [mas/day].

    Uses the same rotation as ``kepler.calc_orbit`` (so the sign conventions
    match orbitize's ``raoff``/``deoff``) applied to the in-plane velocity
    ``(-n a sin(nu), n a (e + cos(nu))) / sqrt(1 - e^2)``.

    Args:
        tanom (np.array): true anomaly [rad].
        sma, ecc, inc, aop, pan, plx, mtot: orbital elements as in
            ``kepler.calc_orbit`` (sma in au, angles in rad, plx in mas,
            mtot in Msun).

    Returns:
        tuple: ``v_ra``, ``v_dec`` [mas/day], same shape as ``tanom``.

    Written: Michelle Hill, 2026
    """
    period_days = np.sqrt(
        4 * np.pi**2 * (sma * u.au) ** 3 / (consts.G * (mtot * u.Msun))
    ).to(u.day).value
    n = 2 * np.pi / period_days                      # rad/day
    k = n * sma / np.sqrt(1.0 - ecc**2)              # au/day
    vx = -k * np.sin(tanom)                          # in-plane, x toward periastron
    vy = k * (ecc + np.cos(tanom))
    c2i2 = np.cos(0.5 * inc) ** 2
    s2i2 = np.sin(0.5 * inc) ** 2
    A1 = c2i2 * np.cos(aop + pan) - s2i2 * np.cos(aop - pan)
    A2 = c2i2 * np.sin(aop + pan) - s2i2 * np.sin(aop - pan)
    B1 = c2i2 * np.cos(aop + pan) + s2i2 * np.cos(aop - pan)
    B2 = c2i2 * np.sin(aop + pan) + s2i2 * np.sin(aop - pan)
    v_ra = plx * (vy * A1 + vx * A2)
    v_dec = plx * (vx * B1 - vy * B2)
    return v_ra, v_dec


def ltt_shift_linear(tanom, sma, ecc, inc, aop, pan, plx, mtot):
    """First-order light-travel-time shift of the relative position [mas].

    ``(d_ra, d_dec) = -(v_ra, v_dec) * z / c`` evaluated at the observed
    true anomaly. The neglected terms are of relative order ``v/c ~ 1e-4``
    of the shift itself (i.e. ~1e-5 mas), so this is exact for any
    practical purpose and costs no extra Kepler solve. The iterative
    solution (``emission_epochs``) is kept as the reference.

    Args:
        tanom (np.array): true anomaly at the observed epochs [rad].
        sma, ecc, inc, aop, pan, plx, mtot: as in :func:`sky_velocity`.

    Returns:
        tuple: ``d_ra``, ``d_dec`` [mas] and ``delay`` [days].

    Written: Michelle Hill, 2026
    """
    delay = light_travel_delay(los_distance(tanom, sma, ecc, inc, aop))
    v_ra, v_dec = sky_velocity(tanom, sma, ecc, inc, aop, pan, plx, mtot)
    return -v_ra * delay, -v_dec * delay, delay


def _broadcast_elements(*params):
    """Broadcast scalar/array orbital elements to a common 1-D shape.

    ``kepler.calc_orbit``'s C path takes the number of orbits from ``sma`` and
    indexes every other parameter up to that length, so a scalar ``plx`` or
    ``mtot`` next to array elements reads out of bounds (orbitize 4.0.0).
    Broadcasting here keeps this module correct whichever path is used.
    Scalars stay scalars when everything is scalar.
    """
    arrs = [np.asarray(p, dtype=float) for p in params]
    if all(a.ndim == 0 for a in arrs):
        return [float(a) for a in arrs]
    n = max(a.size for a in arrs)
    return [np.ascontiguousarray(np.broadcast_to(a, (n,))) for a in arrs]


def _tanom_at(epochs2d, sma, ecc, mtot, tau, tau_ref_epoch, tolerance, max_iter):
    """True anomaly for a 2-D (n_epochs x n_orbits) array of epochs.

    ``kepler.times2trueanom_and_eccanom`` takes one epoch vector shared by all
    orbits. After the light-time shift each orbit has its own epochs, so the mean
    anomaly is built here (with ``kepler.tau_to_manom``) and handed to
    orbitize's eccentric-anomaly solver, flattened because the C solver works
    on 1-D arrays.

    Written: Michelle Hill, 2026
    """
    manom = kepler.tau_to_manom(epochs2d, sma, mtot, tau, tau_ref_epoch)
    manom = np.asarray(manom, dtype=float)
    ecc_b = np.broadcast_to(np.asarray(ecc, dtype=float), manom.shape)
    eanom = kepler.calc_ecc_anom(
        manom.ravel(), np.ascontiguousarray(ecc_b).ravel(),
        tolerance=tolerance, max_iter=max_iter,
    )
    eanom = np.reshape(eanom, manom.shape)
    tanom = 2.0 * np.arctan(
        np.sqrt((1.0 + ecc_b) / (1.0 - ecc_b)) * np.tan(0.5 * eanom)
    )
    return tanom, eanom


def emission_epochs(
    epochs, sma, ecc, inc, aop, tau, mtot, tau_ref_epoch=58849, n_iter=2,
    tolerance=1e-9, max_iter=100, return_delay=False,
):
    """Solve eq. (1) for the emission time of the companion's light.

    ``t_emit = t_obs - z(t_emit)/c`` is implicit; it is solved by fixed-point
    iteration starting from ``t_emit = t_obs``. Because ``dz/dt / c`` is at
    most ``v/c ~ 1e-4``, one iteration is already accurate to ~1e-4 of the
    correction, and two are accurate to ~1e-8.

    Args:
        epochs (np.array): observed epochs [MJD], shape (n_epochs,).
        sma, ecc, inc, aop, tau, mtot: orbital elements as in
            ``kepler.calc_orbit`` (scalars or arrays of n_orbits).
        tau_ref_epoch (float): as in ``kepler.calc_orbit``.
        n_iter (int): number of fixed-point iterations (>= 1).
        return_delay (bool): also return the delay ``t_obs - t_emit`` [days].

    Returns:
        np.array: emission epochs, shape (n_epochs, n_orbits).
        np.array (optional): delay in days, same shape.

    Written: Michelle Hill, 2026
    """
    epochs = np.atleast_1d(np.asarray(epochs, dtype=float))
    n_orbits = np.size(sma)
    t_obs = np.broadcast_to(epochs[:, None], (len(epochs), n_orbits)).astype(float)
    t_emit = t_obs.copy()
    for _ in range(max(1, int(n_iter))):
        tanom, _ = _tanom_at(t_emit, sma, ecc, mtot, tau, tau_ref_epoch, tolerance, max_iter)
        z = los_distance(tanom, sma, ecc, inc, aop)
        t_emit = t_obs - light_travel_delay(z)
    if return_delay:
        return t_emit, t_obs - t_emit
    return t_emit


# ---------------------------------------------------------------------------
# Drop-in replacement for kepler.calc_orbit
# ---------------------------------------------------------------------------
def calc_orbit(
    epochs, sma, ecc, inc, aop, pan, tau, plx, mtot, mass_for_Kamp=None,
    tau_ref_epoch=58849, tolerance=1e-9, max_iter=100, light_travel_time=True,
    method="linear", n_iter=2, emission_time_rv=False,
):
    """``orbitize.kepler.calc_orbit`` with the light-travel-time correction.

    Same inputs and outputs as ``kepler.calc_orbit``; the astrometric
    offsets are evaluated at the emission epochs of eq. (1).

    Args:
        (see ``orbitize.kepler.calc_orbit`` for the orbital elements)
        light_travel_time (bool): apply the correction. ``False`` reproduces
            ``kepler.calc_orbit`` exactly.
        method (str): ``"linear"`` (default): first-order shift
            ``-v_sky z/c`` from the analytic sky-plane velocity; one Kepler
            solve, same cost as ``kepler.calc_orbit``. ``"iterative"``: solve
            the emission time by fixed-point iteration and re-evaluate the
            orbit there (three Kepler solves); the reference implementation.
            The two agree to ~1e-5 mas.
        n_iter (int): fixed-point iterations for ``method="iterative"``.
        emission_time_rv (bool): also evaluate ``vz`` at the emission time. Leave
            ``False`` (default) when ``vz`` is the *stellar* reflex velocity
            (``mass_for_Kamp`` = companion mass): the star's light is the
            time reference, so it is not shifted. Set ``True`` only if
            ``vz`` is the companion's own RV, measured from its own light.

    Returns:
        tuple: ``raoff``, ``deoff`` [mas], ``vz`` [km/s] and ``tanom`` [rad]
        (true anomaly at the emission time), each of shape
        (n_epochs, n_orbits), squeezed like ``kepler.calc_orbit``.

    Written: Michelle Hill, 2026
    """
    if not light_travel_time:
        return kepler.calc_orbit(
            epochs, sma, ecc, inc, aop, pan, tau, plx, mtot,
            mass_for_Kamp=mass_for_Kamp, tau_ref_epoch=tau_ref_epoch,
            tolerance=tolerance, max_iter=max_iter,
        )

    if mass_for_Kamp is None:
        mass_for_Kamp = mtot
    if method not in ("linear", "iterative"):
        raise ValueError("method must be 'linear' or 'iterative', got {0!r}".format(method))

    epochs = np.atleast_1d(np.asarray(epochs, dtype=float))
    sma, ecc, inc, aop, pan, tau, plx, mtot, mass_for_Kamp = _broadcast_elements(
        sma, ecc, inc, aop, pan, tau, plx, mtot, mass_for_Kamp)

    if method == "linear":
        raoff, deoff, vz, tanom = kepler.calc_orbit(
            epochs, sma, ecc, inc, aop, pan, tau, plx, mtot,
            mass_for_Kamp=mass_for_Kamp, tau_ref_epoch=tau_ref_epoch,
            tolerance=tolerance, max_iter=max_iter,
        )
        d_ra, d_dec, delay = ltt_shift_linear(tanom, sma, ecc, inc, aop, pan, plx, mtot)
        raoff = raoff + d_ra
        deoff = deoff + d_dec
        if emission_time_rv:
            # dvz/dt = -n^2 a sin(i) sin(nu+aop) r^2/(a^2 sqrt(1-e^2)) ...; cheaper and
            # equally accurate: re-evaluate vz at the true anomaly at the emission time.
            t_emit = epochs[:, None] - np.reshape(delay, (len(epochs), -1))
            tanom_r, _ = _tanom_at(t_emit, sma, ecc, mtot, tau, tau_ref_epoch, tolerance, max_iter)
            Kv = (
                np.sqrt(consts.G / (1.0 - ecc**2))
                * (mass_for_Kamp * u.Msun * np.sin(inc))
                / np.sqrt(mtot * u.Msun)
                / np.sqrt(sma * u.au)
            ).to(u.km / u.s).value
            vz = np.squeeze(Kv * (ecc * np.cos(aop) + np.cos(aop + tanom_r)))[()]
        return raoff, deoff, vz, tanom

    t_emit = emission_epochs(
        epochs, sma, ecc, inc, aop, tau, mtot, tau_ref_epoch=tau_ref_epoch,
        n_iter=n_iter, tolerance=tolerance, max_iter=max_iter,
    )
    tanom, eanom = _tanom_at(t_emit, sma, ecc, mtot, tau, tau_ref_epoch, tolerance, max_iter)

    # Same trig as kepler.calc_orbit (Green eq. 19.4-19.7, orbitize sign
    # convention), evaluated at the true anomaly at the emission time.
    radius = sma * (1.0 - ecc * np.cos(eanom))
    c2i2 = np.cos(0.5 * inc) ** 2
    s2i2 = np.sin(0.5 * inc) ** 2
    arg1 = tanom + aop + pan
    arg2 = tanom + aop - pan
    raoff = radius * (c2i2 * np.sin(arg1) - s2i2 * np.sin(arg2)) * plx
    deoff = radius * (c2i2 * np.cos(arg1) + s2i2 * np.cos(arg2)) * plx

    Kv = (
        np.sqrt(consts.G / (1.0 - ecc**2))
        * (mass_for_Kamp * u.Msun * np.sin(inc))
        / np.sqrt(mtot * u.Msun)
        / np.sqrt(sma * u.au)
    ).to(u.km / u.s).value
    if emission_time_rv:
        vz = Kv * (ecc * np.cos(aop) + np.cos(aop + tanom))
    else:
        tanom_obs, _ = kepler.times2trueanom_and_eccanom(
            sma, epochs, mtot, ecc, tau, tau_ref_epoch=tau_ref_epoch,
            tolerance=tolerance, max_iter=max_iter,
        )
        vz = Kv * (ecc * np.cos(aop) + np.cos(aop + tanom_obs))
        vz = np.reshape(vz, raoff.shape)

    return (np.squeeze(raoff)[()], np.squeeze(deoff)[()], np.squeeze(vz)[()],
            np.squeeze(tanom)[()])


def ltt_offset(epochs, sma, ecc, inc, aop, pan, tau, plx, mtot, tau_ref_epoch=58849,
               method="linear", **kw):
    """Shift in the predicted relative position due to light travel time.

    Args:
        (orbital elements as in ``kepler.calc_orbit``)
        method (str): ``"linear"`` (default, one Kepler solve) or
            ``"iterative"`` (reference; ``calc_orbit(LTT) - kepler.calc_orbit``).
        **kw: passed to :func:`calc_orbit` for ``method="iterative"``.

    Returns:
        tuple: ``d_raoff``, ``d_decoff`` [mas], ``delay`` [days]; shapes
        (n_epochs, n_orbits) squeezed.

    Written: Michelle Hill, 2026
    """
    epochs = np.atleast_1d(np.asarray(epochs, dtype=float))
    sma, ecc, inc, aop, pan, tau, plx, mtot = _broadcast_elements(sma, ecc, inc, aop, pan, tau, plx, mtot)
    if method == "linear":
        _, _, _, tanom = kepler.calc_orbit(epochs, sma, ecc, inc, aop, pan, tau, plx, mtot,
                                           tau_ref_epoch=tau_ref_epoch)
        d_ra, d_dec, delay = ltt_shift_linear(tanom, sma, ecc, inc, aop, pan, plx, mtot)
        return d_ra, d_dec, delay
    ra1, de1, _, _ = calc_orbit(epochs, sma, ecc, inc, aop, pan, tau, plx, mtot,
                                tau_ref_epoch=tau_ref_epoch, method="iterative", **kw)
    ra0, de0, _, _ = kepler.calc_orbit(epochs, sma, ecc, inc, aop, pan, tau, plx, mtot,
                                       tau_ref_epoch=tau_ref_epoch)
    _, delay = emission_epochs(epochs, sma, ecc, inc, aop, tau, mtot,
                               tau_ref_epoch=tau_ref_epoch, return_delay=True)
    return ra1 - ra0, de1 - de0, np.squeeze(delay)[()]


def max_ltt_offset_mas(sma, plx, mtot=1.0):
    """Rule-of-thumb maximum LTT displacement for a circular orbit [mas].

    ``v * (a/c) * plx`` with ``v = sqrt(G M / a)``: the displacement at the
    point of maximum line-of-sight separation of an edge-on circular orbit.
    Use it to decide whether the correction is worth switching on.

    Args:
        sma (float or np.array): semi-major axis [au].
        plx (float): parallax [mas].
        mtot (float): total mass [Msun].

    Returns:
        float or np.array: displacement [mas].

    Written: Michelle Hill, 2026
    """
    sma = np.asarray(sma, dtype=float)
    v = np.sqrt(consts.G * mtot * u.Msun / (sma * u.au)).to(u.au / u.day).value
    return v * light_travel_delay(sma) * plx


# ---------------------------------------------------------------------------
# System subclass
# ---------------------------------------------------------------------------
class LTTSystem(system.System):
    """``orbitize.system.System`` with an optional light-travel-time correction.

    Identical to ``System`` except that ``compute_all_orbits`` evaluates
    each companion's Keplerian relative orbit at its emission time. The
    correction is applied as a small additive shift on top of the normal
    ``System`` computation, so planet-planet perturbations
    (``track_planet_perturbs``), stellar reflex motion, RVs and brightness
    are all exactly what ``System`` would give; only the companions'
    astrometric offsets change.

    Args:
        ``*args``, ``**kwargs``: passed to ``orbitize.system.System``.
        light_travel_time (bool): apply the correction (default True).
        ltt_method (str): ``"linear"`` (default; one extra Kepler solve per
            companion) or ``"iterative"`` (reference; three).
        ltt_n_iter (int): fixed-point iterations for ``"iterative"``.

    Note:
        With ``use_rebound=True`` (N-body) the correction is not applied and
        a warning is issued.

    Written: Michelle Hill, 2026
    """

    def __init__(self, *args, light_travel_time=True, ltt_method="linear", ltt_n_iter=2, **kwargs):
        super().__init__(*args, **kwargs)
        self.light_travel_time = light_travel_time
        self.ltt_method = ltt_method
        self.ltt_n_iter = ltt_n_iter

    def _ltt_shift(self, params_arr, epochs, n_orbits):
        """(n_epochs, n_bodies, n_orbits) RA/Dec shifts for every companion."""
        n_epochs = len(epochs)
        d_ra = np.zeros((n_epochs, self.num_secondary_bodies + 1, n_orbits))
        d_dec = np.zeros_like(d_ra)
        idx = self.basis.standard_basis_idx
        plx = params_arr[idx["plx"]]
        for body_num in range(1, self.num_secondary_bodies + 1):
            sma = params_arr[idx["sma{}".format(body_num)]]
            ecc = params_arr[idx["ecc{}".format(body_num)]]
            inc = params_arr[idx["inc{}".format(body_num)]]
            aop = params_arr[idx["aop{}".format(body_num)]]
            pan = params_arr[idx["pan{}".format(body_num)]]
            tau = params_arr[idx["tau{}".format(body_num)]]
            if self.fit_secondary_mass:
                # same enclosed-mass rule as System.compute_all_orbits
                mtot = basis.jacobi_mtot(
                    sma, params_arr[self.sma_indx],
                    params_arr[self.secondary_mass_indx], params_arr[idx["m0"]],
                )
            else:
                mtot = params_arr[idx["mtot"]]
            dra, ddec, _ = ltt_offset(
                epochs, sma, ecc, inc, aop, pan, tau, plx, mtot,
                tau_ref_epoch=self.tau_ref_epoch, method=self.ltt_method,
                n_iter=self.ltt_n_iter,
            )
            d_ra[:, body_num, :] = np.reshape(dra, (n_epochs, n_orbits))
            d_dec[:, body_num, :] = np.reshape(ddec, (n_epochs, n_orbits))
        return d_ra, d_dec

    def compute_all_orbits(self, params_arr, epochs=None, comp_rebound=False):
        raoff, deoff, vz, brightness = super().compute_all_orbits(
            params_arr, epochs=epochs, comp_rebound=comp_rebound
        )
        if not self.light_travel_time:
            return raoff, deoff, vz, brightness
        if comp_rebound or self.use_rebound:
            warnings.warn("LTTSystem: light-travel-time correction is not applied "
                          "with the REBOUND N-body solver.")
            return raoff, deoff, vz, brightness

        if epochs is None:
            epochs = self.data_table["epoch"]
        epochs = np.asarray(epochs, dtype=float)
        n_orbits = 1 if params_arr.ndim == 1 else params_arr.shape[1]
        d_ra, d_dec = self._ltt_shift(params_arr, epochs, n_orbits)
        return raoff + d_ra, deoff + d_dec, vz, brightness


def expected_delta_chi2(sys, params_arr, method="linear"):
    """How much the light-travel-time shift matters for a given data set.

    Sum over the astrometric rows of ``sys.data_table`` of
    ``(shift / error)^2``, i.e. the chi-squared penalty a model *without* the
    correction would pay at the given orbit. This is an **upper bound**: when
    the orbit is re-fitted, small changes to the elements (mostly the argument
    and time of periastron) absorb most of it, typically leaving ~10 % as a
    residual misfit and the rest as a bias in those elements. Correlations
    between RA and Dec errors are ignored. As a guide: below ~1 the
    correction is invisible; above ~10 it will bias the periastron elements
    at the few-sigma level and leave a visible systematic.

    Works with ``orbitize.system.System`` or :class:`LTTSystem`; it does not
    apply the correction, it only sizes it.

    Args:
        sys (orbitize.system.System): the system (for its data table and
            parameter layout).
        params_arr (np.array): parameter vector in the standard basis
            (1-D).
        method (str): ``"linear"`` or ``"iterative"``.

    Returns:
        float: expected Delta chi-squared.

    Written: Michelle Hill, 2026
    """
    tab = sys.data_table
    idx = sys.basis.standard_basis_idx
    plx = params_arr[idx["plx"]]
    total = 0.0
    for body_num in range(1, sys.num_secondary_bodies + 1):
        rows = np.where((tab["object"] == body_num)
                        & ((tab["quant_type"] == "radec") | (tab["quant_type"] == "seppa")))[0]
        if len(rows) == 0:
            continue
        sma = params_arr[idx["sma{}".format(body_num)]]
        ecc = params_arr[idx["ecc{}".format(body_num)]]
        inc = params_arr[idx["inc{}".format(body_num)]]
        aop = params_arr[idx["aop{}".format(body_num)]]
        pan = params_arr[idx["pan{}".format(body_num)]]
        tau = params_arr[idx["tau{}".format(body_num)]]
        if sys.fit_secondary_mass:
            mtot = basis.jacobi_mtot(sma, params_arr[sys.sma_indx],
                                     params_arr[sys.secondary_mass_indx], params_arr[idx["m0"]])
        else:
            mtot = params_arr[idx["mtot"]]
        ep = np.asarray(tab["epoch"][rows], dtype=float)
        dra, ddec, _ = ltt_offset(ep, sma, ecc, inc, aop, pan, tau, plx, mtot,
                                  tau_ref_epoch=sys.tau_ref_epoch, method=method)
        dra = np.atleast_1d(dra)
        ddec = np.atleast_1d(ddec)
        ra0, de0, _, _ = kepler.calc_orbit(ep, sma, ecc, inc, aop, pan, tau, plx, mtot,
                                           tau_ref_epoch=sys.tau_ref_epoch)
        ra0 = np.atleast_1d(ra0)
        de0 = np.atleast_1d(de0)
        for k, r in enumerate(rows):
            e1 = float(tab["quant1_err"][r])
            e2 = float(tab["quant2_err"][r])
            if tab["quant_type"][r] == "radec":
                total += (dra[k] / e1) ** 2 + (ddec[k] / e2) ** 2
            else:
                sep = np.hypot(ra0[k], de0[k])
                # radial (along separation) and tangential components of the shift
                d_sep = (dra[k] * ra0[k] + ddec[k] * de0[k]) / sep
                d_tan = (dra[k] * de0[k] - ddec[k] * ra0[k]) / sep          # mas, east of north sense
                d_pa = np.degrees(d_tan / sep)
                total += (d_sep / e1) ** 2 + (d_pa / e2) ** 2
    return float(total)
