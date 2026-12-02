"""Tests for orbitize.ltt (light travel time)."""

import os
import tempfile

import numpy as np
import pytest
import astropy.units as u
import astropy.constants as consts

from orbitize import kepler, ltt, read_input, system


def test_constant():
    assert np.isclose(ltt.LTT_DAYS_PER_AU * 86400, 499.005, atol=0.01)


def test_z_sign_matches_vz():
    """dz/dt must equal orbitize's vz (positive = receding)."""
    sma, ecc, inc, aop, pan, tau, plx, mtot = 30.0, 0.4, 1.2, 1.1, 0.7, 0.3, 100.0, 1.0
    ep = np.linspace(58849, 58849 + 20000, 7)
    _, _, vz, _ = kepler.calc_orbit(ep, sma, ecc, inc, aop, pan, tau, plx, mtot)
    h = 0.01
    def z(e):
        t, _ = kepler.times2trueanom_and_eccanom(sma, e, mtot, ecc, tau)
        return ltt.los_distance(t, sma, ecc, inc, aop)
    dzdt = (z(ep + h) - z(ep - h)) / (2 * h) * (u.au / u.day).to(u.km / u.s)
    assert np.allclose(dzdt, vz, rtol=1e-5)


def test_off_reproduces_kepler():
    sma, ecc, inc, aop, pan, tau, plx, mtot = 50.0, 0.3, 1.0, 0.5, 2.0, 0.1, 50.0, 1.5
    ep = np.linspace(58849, 58849 + 5000, 11)
    a = kepler.calc_orbit(ep, sma, ecc, inc, aop, pan, tau, plx, mtot)
    b = ltt.calc_orbit(ep, sma, ecc, inc, aop, pan, tau, plx, mtot, light_travel_time=False)
    for x, y in zip(a, b):
        assert np.array_equal(x, y)
    # with LTT on, vz (stellar time reference) is unchanged by default
    c = ltt.calc_orbit(ep, sma, ecc, inc, aop, pan, tau, plx, mtot)
    assert np.allclose(c[2], a[2])
    assert np.max(np.abs(c[0] - a[0])) > 1e-3  # mas


def _circular_edge_on(sma, plx, mtot=1.0):
    """Edge-on circular orbit; return epoch at which z = +sma (behind star)."""
    period = np.sqrt(4 * np.pi**2 * (sma * u.au) ** 3 / (consts.G * mtot * u.Msun)).to(u.day).value
    # tau = 0 -> periastron at tau_ref; z = r sin(nu + aop) with aop = 0 peaks at nu = 90 deg
    tau_ref = 58849.0
    t_max = tau_ref + 0.25 * period
    return t_max, period


@pytest.mark.parametrize("sma,expect", [(1.0, 0.0099), (100.0, 0.099), (1000.0, 0.314)])
def test_matches_rule_of_thumb_10pc(sma, expect):
    """Edge-on circular orbit at 10 pc, max z: compare with the reference curve."""
    plx, mtot = 100.0, 1.0
    t_max, _ = _circular_edge_on(sma, plx, mtot)
    dra, ddec, delay = ltt.ltt_offset(np.array([t_max]), sma, 0.0, np.pi / 2, 0.0, 0.0, 0.0, plx, mtot)
    shift = np.hypot(dra, ddec)
    assert np.isclose(shift, expect, rtol=0.02)
    assert np.isclose(shift, ltt.max_ltt_offset_mas(sma, plx, mtot), rtol=1e-3)
    assert np.isclose(delay, sma * ltt.LTT_DAYS_PER_AU, rtol=1e-4)


def test_direction_of_shift():
    """Behind the star (z>0): light is older -> companion appears where it
    WAS, i.e. shifted against its direction of motion."""
    sma, plx, mtot = 100.0, 100.0, 1.0
    t_max, _ = _circular_edge_on(sma, plx, mtot)
    ep = np.array([t_max])
    ra0, de0, _, _ = kepler.calc_orbit(ep, sma, 0.0, np.pi / 2, 0.0, 0.0, 0.0, plx, mtot)
    ra0b, de0b, _, _ = kepler.calc_orbit(ep - 1.0, sma, 0.0, np.pi / 2, 0.0, 0.0, 0.0, plx, mtot)
    v_dir = np.array([ra0 - ra0b, de0 - de0b])
    dra, ddec, _ = ltt.ltt_offset(ep, sma, 0.0, np.pi / 2, 0.0, 0.0, 0.0, plx, mtot)
    assert np.dot(v_dir.ravel(), [dra, ddec]) < 0
    # in front of the star (half a period later): shift along the motion
    _, period = _circular_edge_on(sma, plx, mtot)
    ep2 = ep + period / 2
    ra0, de0, _, _ = kepler.calc_orbit(ep2, sma, 0.0, np.pi / 2, 0.0, 0.0, 0.0, plx, mtot)
    ra0b, de0b, _, _ = kepler.calc_orbit(ep2 - 1.0, sma, 0.0, np.pi / 2, 0.0, 0.0, 0.0, plx, mtot)
    v_dir = np.array([ra0 - ra0b, de0 - de0b])
    dra, ddec, _ = ltt.ltt_offset(ep2, sma, 0.0, np.pi / 2, 0.0, 0.0, 0.0, plx, mtot)
    assert np.dot(v_dir.ravel(), [dra, ddec]) > 0


def test_face_on_has_no_effect():
    ep = np.linspace(58849, 58849 + 3000, 5)
    dra, ddec, delay = ltt.ltt_offset(ep, 100.0, 0.2, 0.0, 0.3, 1.0, 0.2, 100.0, 1.0)
    assert np.allclose(delay, 0.0, atol=1e-12)
    assert np.allclose(dra, 0.0, atol=1e-9) and np.allclose(ddec, 0.0, atol=1e-9)


def test_iteration_converges():
    ep = np.linspace(58849, 58849 + 3000, 5)
    args = (500.0, 0.6, 1.4, 0.3, 1.0, 0.2, 100.0, 1.0)
    t1 = ltt.emission_epochs(ep, args[0], args[1], args[2], args[3], args[5], args[7], n_iter=1)
    t2 = ltt.emission_epochs(ep, args[0], args[1], args[2], args[3], args[5], args[7], n_iter=2)
    t5 = ltt.emission_epochs(ep, args[0], args[1], args[2], args[3], args[5], args[7], n_iter=5)
    assert np.max(np.abs(t2 - t5)) < 1e-4 * np.max(np.abs(t1 - t5)) + 1e-12


def test_vectorized_over_orbits():
    ep = np.linspace(58849, 58849 + 3000, 4)
    n = 6
    rng = np.random.default_rng(1)
    sma = rng.uniform(20, 200, n); ecc = rng.uniform(0, 0.8, n); inc = rng.uniform(0, np.pi, n)
    aop = rng.uniform(0, 2 * np.pi, n); pan = rng.uniform(0, np.pi, n); tau = rng.uniform(0, 1, n)
    ra, de, vz, _ = ltt.calc_orbit(ep, sma, ecc, inc, aop, pan, tau, 50.0, 1.2)
    assert ra.shape == (4, n)
    for k in range(n):
        rk, dk, vk, _ = ltt.calc_orbit(ep, sma[k], ecc[k], inc[k], aop[k], pan[k], tau[k], 50.0, 1.2)
        assert np.allclose(rk, ra[:, k]) and np.allclose(dk, de[:, k]) and np.allclose(vk, vz[:, k])


def _make_table():
    csv = (
        "epoch,object,quant1,quant1_err,quant2,quant2_err,quant12_corr,quant_type,instrument\n"
        "58849.0,1,2000.0,0.05,-1500.0,0.05,nan,radec,gravity\n"
        "59500.0,1,2100.0,0.05,-1400.0,0.05,nan,radec,gravity\n"
        "60200.0,1,2500.0,0.5,330.0,0.1,nan,seppa,nirc2\n"
        "59000.0,0,0.5,0.1,nan,nan,nan,rv,hires\n"
    )
    fd, path = tempfile.mkstemp(suffix=".csv")
    with os.fdopen(fd, "w") as f:
        f.write(csv)
    tab = read_input.read_file(path)
    os.remove(path)
    return tab


def test_lttsystem_matches_calc_orbit():
    tab = _make_table()
    plx = 100.0
    base = system.System(1, tab, 1.0, plx, mass_err=0.05, plx_err=0.1, fit_secondary_mass=True)
    lsys = ltt.LTTSystem(1, tab, 1.0, plx, mass_err=0.05, plx_err=0.1, fit_secondary_mass=True)
    # sma ecc inc aop pan tau plx gamma_hires sigma_hires m1 m0
    params = np.array([300.0, 0.5, 1.3, 0.4, 1.2, 0.1, plx, 0.0, 0.1, 0.01, 1.0])
    ra0, de0, vz0, b0 = base.compute_all_orbits(params)
    ra1, de1, vz1, b1 = lsys.compute_all_orbits(params)
    # planet shifted, star untouched, RV & brightness untouched
    assert not np.allclose(ra1[:, 1], ra0[:, 1])
    assert np.array_equal(ra1[:, 0], ra0[:, 0]) and np.array_equal(vz1, vz0) and np.array_equal(b1, b0)
    # shift equals the stand-alone function's
    dra, dde, _ = ltt.ltt_offset(tab["epoch"], 300.0, 0.5, 1.3, 0.4, 1.2, 0.1, plx, 1.01)
    assert np.allclose((ra1 - ra0)[:, 1, 0], dra) and np.allclose((de1 - de0)[:, 1, 0], dde)
    # toggle off -> identical to System
    lsys.light_travel_time = False
    ra2, de2, _, _ = lsys.compute_all_orbits(params)
    assert np.array_equal(ra2, ra0) and np.array_equal(de2, de0)
    # compute_model (lnlike path) runs, 2-D params too
    m = lsys.compute_model(params)
    assert np.all(np.isfinite(m[0][:, 0]))  # quant2 is NaN for rv rows by design
    lsys.light_travel_time = True
    p2 = np.repeat(params[:, None], 3, axis=1)
    m2 = lsys.compute_model(p2)
    assert m2[0].shape == (4, 2, 3) and np.all(np.isfinite(m2[0][:, 0, :]))


def test_tanom_at_matches_kepler_solver():
    """The 2-D anomaly path must agree with orbitize's 1-D solver when the
    epochs are not shifted (including a high-e orbit on the Mikkola branch)."""
    ep = np.linspace(58849, 58849 + 4000, 9)
    for ecc in [0.1, 0.6, 0.97]:
        t_ref, _ = kepler.times2trueanom_and_eccanom(40.0, ep, 1.3, ecc, 0.27)
        t_2d, _ = ltt._tanom_at(ep[:, None], 40.0, ecc, 1.3, 0.27, 58849, 1e-9, 100)
        assert np.allclose(np.mod(t_2d[:, 0], 2 * np.pi), np.mod(t_ref, 2 * np.pi), atol=1e-8)


def test_emiturns_four_like_kepler():
    ep = np.linspace(58849, 58849 + 100, 3)
    out = ltt.calc_orbit(ep, 50.0, 0.2, 1.0, 0.3, 0.4, 0.1, 100.0, 1.0)
    assert len(out) == 4
    ref = kepler.calc_orbit(ep, 50.0, 0.2, 1.0, 0.3, 0.4, 0.1, 100.0, 1.0)
    # true anomaly at the emission time differs from the unemission-time one by ~ n*dt
    assert np.max(np.abs(out[3] - ref[3])) < 1e-3


def test_linear_matches_iterative():
    """Default first-order shift vs the iterative emission-time-time solution."""
    ep = np.linspace(58849, 58849 + 20000, 25)
    for args in [(300.0, 0.5, 1.4, 1.0, 0.5, 0.2, 100.0, 1.0), (15.0, 0.9, 1.5, 4.0, 2.0, 0.7, 200.0, 2.0)]:
        a = ltt.ltt_offset(ep, *args, method="linear")
        b = ltt.ltt_offset(ep, *args, method="iterative")
        shift = np.max(np.hypot(a[0], a[1]))
        assert shift > 0.01
        assert np.max(np.abs(a[0] - b[0])) < 1e-5 and np.max(np.abs(a[1] - b[1])) < 1e-5
        assert np.allclose(a[2], b[2], rtol=1e-3)   # delay at t_obs vs t_emit: differs by ~v/c
    # LTTSystem with either method agrees too
    tab = _make_table()
    p = np.array([300.0, 0.5, 1.3, 0.4, 1.2, 0.1, 100.0, 0.0, 0.1, 0.01, 1.0])
    s1 = ltt.LTTSystem(1, tab, 1.0, 100.0, mass_err=0.05, plx_err=0.1, fit_secondary_mass=True)
    s2 = ltt.LTTSystem(1, tab, 1.0, 100.0, mass_err=0.05, plx_err=0.1, fit_secondary_mass=True,
                       ltt_method="iterative")
    m1, _ = s1.compute_model(p)
    m2, _ = s2.compute_model(p)
    assert np.allclose(m1[:, 0], m2[:, 0], atol=1e-5, equal_nan=True)


def test_sky_velocity_matches_finite_difference():
    args = (120.0, 0.6, 1.2, 0.7, 2.1, 0.3, 80.0, 1.5)
    sma, ecc, inc, aop, pan, tau, plx, mtot = args
    ep = np.linspace(58849, 58849 + 30000, 11)
    h = 0.5
    rp, dp, _, _ = kepler.calc_orbit(ep + h, *args)
    rm, dm, _, _ = kepler.calc_orbit(ep - h, *args)
    _, _, _, tanom = kepler.calc_orbit(ep, *args)
    v_ra, v_dec = ltt.sky_velocity(tanom, sma, ecc, inc, aop, pan, plx, mtot)
    assert np.allclose(v_ra, (rp - rm) / (2 * h), rtol=1e-6, atol=1e-9)
    assert np.allclose(v_dec, (dp - dm) / (2 * h), rtol=1e-6, atol=1e-9)


def test_scalar_plx_with_array_elements():
    """Guard against the orbitize 4.0 C-path out-of-bounds read when plx/mtot
    are scalars but the elements are arrays."""
    ep = np.linspace(58849, 58849 + 3000, 4)
    rng = np.random.default_rng(1)
    n = 6
    sma = rng.uniform(20, 200, n); ecc = rng.uniform(0, 0.8, n); inc = rng.uniform(0, np.pi, n)
    aop = rng.uniform(0, 2 * np.pi, n); pan = rng.uniform(0, np.pi, n); tau = rng.uniform(0, 1, n)
    ra, de, vz, _ = ltt.calc_orbit(ep, sma, ecc, inc, aop, pan, tau, 50.0, 1.2)
    ref = kepler.calc_orbit(ep, sma, ecc, inc, aop, pan, tau, 50.0, 1.2, use_c=False)
    assert np.all(np.isfinite(vz))
    assert np.max(np.abs(ra - ref[0])) < 1.0   # LTT shift is << 1 mas; garbage would be ~1e3-1e6
    dra, _, _ = ltt.ltt_offset(ep, sma, ecc, inc, aop, pan, tau, 50.0, 1.2)
    assert np.all(np.isfinite(dra)) and np.max(np.abs(dra)) < 1.0


def test_expected_delta_chi2():
    tab = _make_table()
    sys = ltt.LTTSystem(1, tab, 1.0, 100.0, mass_err=0.05, plx_err=0.1, fit_secondary_mass=True)
    p = np.array([300.0, 0.5, 1.3, 0.4, 1.2, 0.1, 100.0, 0.0, 0.1, 0.01, 1.0])
    d = ltt.expected_delta_chi2(sys, p)
    assert np.isfinite(d) and d > 0
    # face-on orbit -> no delay -> zero
    p2 = p.copy(); p2[2] = 0.0
    assert ltt.expected_delta_chi2(sys, p2) < 1e-12
    # scales with 1/error^2
    tab2 = tab.copy()
    for col in ["quant1_err", "quant2_err"]:
        tab2[col] = tab2[col] / 2.0
    sys2 = ltt.LTTSystem(1, tab2, 1.0, 100.0, mass_err=0.05, plx_err=0.1, fit_secondary_mass=True)
    assert np.isclose(ltt.expected_delta_chi2(sys2, p), 4 * d)
