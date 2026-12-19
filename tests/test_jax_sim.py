"""The differentiable JAX simulation path (``discopt.mkm.jax_sim``)."""

import os
import warnings

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from scipy.integrate import solve_ivp

import discopt.mkm as mk
from discopt.mkm import jax_sim as js
from discopt.mkm import numeric
from discopt.mkm.examples import co_oxidation, co_oxidation_cstr, water_gas_shift


def _fd(f, theta, eps=1e-6):
    theta = np.asarray(theta, dtype=float)
    cols = []
    for i in range(theta.size):
        d = np.zeros_like(theta)
        d[i] = eps
        cols.append((np.asarray(f(theta + d)) - np.asarray(f(theta - d))) / (2 * eps))
    return np.stack(cols, axis=-1)


def _assert_jac(J, fd, rtol=1e-6):
    """Exact Jacobian vs central differences (absolute floor scaled to the largest entry)."""
    J, fd = np.asarray(J), np.asarray(fd)
    np.testing.assert_allclose(J, fd, rtol=rtol, atol=rtol * np.max(np.abs(fd)))


def _two_site_model():
    """A two-site CO2 hydrogenation mechanism (CO2 on site a, H on site b)."""
    m = mk.Model("two_site", T=600.0)
    a = m.site("a", 1.0)
    b = m.site("b", 1.0)
    CO2 = m.gas("CO2", S=0.002)
    H2 = m.gas("H2", S=0.0013)
    CO = m.gas("CO", S=0.002)
    H2O = m.gas("H2O", H=-0.4, S=0.0019)
    CO2a = m.adsorbate("CO2*a", site=a, H=-0.3, S=0.0006)
    Hb = m.adsorbate("H*b", site=b, H=-0.3, S=0.0003)
    COa = m.adsorbate("CO*a", site=a, H=-0.9, S=0.0006)
    OHa = m.adsorbate("OH*a", site=a, H=-0.6, S=0.0005)
    m.step(CO2 + a >> CO2a, A=1e5, Ea=0.0)
    m.step(H2 + 2 * b >> 2 * Hb, A=1e5, Ea=0.1)
    m.step(CO2a + Hb + a >> COa + OHa + b, A=1e10, Ea=0.8)
    m.step(OHa + Hb >> H2O + a + b, A=1e10, Ea=0.7)
    m.step(COa >> CO + a, A=1e12, Ea=1.0)
    return m


# -- steady state -------------------------------------------------------------


def test_differential_matches_nlp_and_derivatives_are_exact():
    m, reac = co_oxidation(500.0)
    sim = mk.compile_jax(m, reac, parameters=["Ea_2", "lnA_0"])
    out = sim()
    sol = mk.solve_steady_state(m, reac)
    for i, a in enumerate(m.adsorbates):
        assert float(out["coverage"][i]) == pytest.approx(sol.coverage(a), rel=1e-8)
    CO2 = m._by_name["CO2"]
    assert float(out["production"][2]) == pytest.approx(sol.production_rate(CO2), rel=1e-8)

    f = jax.jit(sim.predictor("production:CO2"))
    Jf = np.asarray(jax.jacfwd(f)(sim.theta0))
    Jr = np.asarray(jax.jacrev(f)(sim.theta0))
    np.testing.assert_allclose(Jf, Jr, rtol=1e-10)
    _assert_jac(Jf, _fd(f, sim.theta0), rtol=1e-6)


def test_wgs_degree_of_rate_control_from_jax():
    """12-order flux cancellation: the steady state must converge to roundoff."""
    m, reac = water_gas_shift()
    n = len(m.reactions)
    sim = mk.compile_jax(m, reac, parameters=[f"lnkf_{j}" for j in range(n)])
    g = sim.predictor("production:H2")
    r = float(g(sim.theta0)[0])
    assert r == pytest.approx(1.4467e-6, rel=1e-3)
    drc = np.asarray(jax.jacfwd(g)(sim.theta0))[0] / r
    assert drc.sum() == pytest.approx(1.0, abs=1e-3)
    top = np.sort(drc)[::-1]
    assert top[0] == pytest.approx(0.884, abs=5e-3)
    assert top[1] == pytest.approx(0.116, abs=5e-3)


def test_mechanism_rates_and_steady_state():
    m, reac = co_oxidation(500.0)
    mech = mk.compile_mechanism(m)
    theta = mech.steady_state(mech.lnkf0, reac.pressures)
    gas = mech.gas_vector(reac.pressures)
    _, ads = mech.production(mech.lnkf0, theta, gas)
    np.testing.assert_allclose(np.asarray(ads), 0.0, atol=1e-12)
    # reverse rate constants follow from the (fixed) equilibrium constants
    _, kr = numeric.rate_constants(m, 500.0)
    for j, rxn in enumerate(m.reactions):
        assert float(jnp.exp(mech.lnkf0[j] - mech.lnK0[j])) == pytest.approx(kr[rxn], rel=1e-12)
    # derivative of a coverage w.r.t. a gas activity (implicit function theorem)
    d = jax.jacfwd(lambda p: mech.steady_state(mech.lnkf0, p))(gas)
    fd = _fd(lambda p: mech.steady_state(mech.lnkf0, jnp.asarray(p)), np.asarray(gas))
    np.testing.assert_allclose(np.asarray(d), fd, rtol=1e-5, atol=1e-10)


def test_two_site_steady_state_matches_numeric():
    # (the discopt NLP agrees too, but takes ~1 min on this mechanism; the SciPy
    # root-find is an independent implementation of the same rate laws)
    m = _two_site_model()
    pressures = {m._by_name["CO2"]: 1.0, m._by_name["H2"]: 1.0}
    out = mk.compile_jax(m, mk.DifferentialReactor(pressures))()
    theta, free = numeric.steady_state_numeric(m, pressures, m.T, theta0={a: 0.1 for a in m.adsorbates})
    for i, a in enumerate(m.adsorbates):
        assert float(out["coverage"][i]) == pytest.approx(theta[a], rel=1e-6)
    for i, s in enumerate(m.sites):
        assert float(out["free"][i]) == pytest.approx(free[s], rel=1e-6)


@pytest.mark.slow
def test_cstr_matches_nlp():
    m, reac = co_oxidation_cstr(500.0)
    sim = mk.compile_jax(m, reac, parameters=["Ea_2"])
    out = sim()
    sol = mk.solve_steady_state(m, reac)
    for i, g in enumerate(m.gas_species):
        assert float(out["concentration"][i]) == pytest.approx(sol.gas_concentration(g), rel=1e-7)
    f = sim.predictor("concentration:CO2")
    _assert_jac(np.asarray(jax.jacfwd(f)(sim.theta0)), _fd(f, sim.theta0), rtol=1e-6)


def test_nonconverged_solve_returns_nan():
    m, reac = co_oxidation(500.0)
    mech = mk.compile_mechanism(m)
    theta = mech.steady_state(mech.lnkf0, reac.pressures, max_iter=1)
    assert np.all(np.isnan(np.asarray(theta)))


# -- reactors that evolve ------------------------------------------------------


@pytest.mark.slow
def test_pfr_concentration_basis_matches_solve_pfr():
    m, _ = co_oxidation(500.0)
    CO, O2 = m._by_name["CO"], m._by_name["O2"]
    feed = {CO: 1.0, O2: 0.5}
    sim = mk.compile_jax(m, mk.JaxPFR(feed=feed, cat_density=0.5, velocity=1.0),
                         parameters=["Ea_2"])
    out = sim(W=[0.5, 1.0, 2.0])
    # 2 CO + O2 -> 2 CO2 changes the gas moles; the constant-velocity reference is
    # intended here (it is what basis="concentration" models), so silence the
    # solve_pfr warning about it (issued once the molar-flow basis lands, #21)
    with warnings.catch_warnings():
        warnings.filterwarnings("ignore", message=r"solve_pfr\(basis='concentration'\) assumes")
        ref = mk.solve_pfr(m, feed, length=2.0, velocity=1.0, cat_density=0.5, nfe=80)
    for i, g in enumerate(m.gas_species):
        assert float(out["concentration"][-1, i]) == pytest.approx(ref.outlet(g), rel=1e-6, abs=1e-9)
    f = sim.predictor("concentration:CO2", W=[0.5, 2.0])
    _assert_jac(np.asarray(jax.jacfwd(f)(sim.theta0)), _fd(f, sim.theta0), rtol=1e-6)


def test_pfr_molar_flow_basis_matches_scipy():
    m, _ = co_oxidation(500.0)
    P, inert, cat = 2.0, 1.0, 0.3
    sim = mk.compile_jax(m, mk.JaxPFR(feed={"CO": 1.0, "O2": 0.5}, basis="molar_flow", pressure=P,
                                             inert=inert, cat_density=cat))
    W = np.array([0.25, 1.0, 2.0])
    out = sim(W=W)

    kf, kr = numeric.rate_constants(m, 500.0)

    def rhs(_, F):
        tot = F.sum() + inert
        p = {g: P * F[i] / tot for i, g in enumerate(m.gas_species)}
        th, fr = numeric.steady_state_numeric(m, p, 500.0, theta0={a: 0.3 for a in m.adsorbates})
        rops = numeric.rates_of_progress(m, kf, kr, th, fr, p)
        return [cat * numeric.net_rate(m, g, rops) for g in m.gas_species]

    ref = solve_ivp(rhs, (0, 2.0), [1.0, 0.5, 0.0], t_eval=W, rtol=1e-10, atol=1e-12, method="Radau")
    np.testing.assert_allclose(np.asarray(out["flow"]), ref.y.T, rtol=1e-6, atol=1e-9)
    # variable total moles: 2 CO + O2 -> 2 CO2 shrinks the flow
    tot = np.asarray(out["flow"]).sum(axis=1)
    assert np.all(np.diff(tot) < 0)
    np.testing.assert_allclose(np.asarray(out["mole_fraction"]).sum(axis=1) + inert / (tot + inert), 1.0)


@pytest.mark.slow
def test_two_site_pfr_conserves_atoms_and_is_differentiable():
    m = _two_site_model()
    sim = mk.compile_jax(m, mk.JaxPFR(feed={"CO2": 1.0, "H2": 1.0}, basis="molar_flow", pressure=1.0,
                                   inert=2.0, cat_density=50.0),
                         parameters=["Ea_2", "Ea_3"])
    W = [0.1, 1.0, 10.0, 100.0]
    F = np.asarray(sim(W=W)["flow"])  # CO2, H2, CO, H2O
    assert np.all(np.isfinite(F))
    np.testing.assert_allclose(F[:, 0] + F[:, 2], 1.0, rtol=1e-8)  # carbon
    np.testing.assert_allclose(F[:, 1] + F[:, 3], 1.0, rtol=1e-8)  # hydrogen
    assert np.all(np.diff(F[:, 2]) > 0)
    f = sim.predictor("flow:CO", W=W)
    J = np.asarray(jax.jacfwd(f)(sim.theta0))
    assert np.all(np.isfinite(J))
    _assert_jac(J, _fd(f, sim.theta0), rtol=1e-5)


def test_batch_matches_scipy():
    m, _ = co_oxidation(500.0)
    CO, O2 = m._by_name["CO"], m._by_name["O2"]
    sim = mk.compile_jax(m, mk.Batch({CO: 1.0, O2: 0.5}, cat_density=0.2), parameters=["Ea_2"],
                         substeps=16)
    t = np.logspace(-3, 1, 9)
    out = sim(t=t)

    kf, kr = numeric.rate_constants(m, 500.0)

    def rhs(_, x):
        C = {g: x[i] for i, g in enumerate(m.gas_species)}
        th = {a: x[3 + i] for i, a in enumerate(m.adsorbates)}
        fr = {s: 1 - sum(th.values()) for s in m.sites}
        rops = numeric.rates_of_progress(m, kf, kr, th, fr, C)
        return [0.2 * numeric.net_rate(m, g, rops) for g in m.gas_species] + [
            numeric.net_rate(m, a, rops) for a in m.adsorbates]

    ref = solve_ivp(rhs, (0, 10.0), [1.0, 0.5, 0, 0, 0], t_eval=t, rtol=1e-11, atol=1e-13, method="Radau")
    np.testing.assert_allclose(np.asarray(out["concentration"]), ref.y.T[:, :3], atol=1e-5)
    np.testing.assert_allclose(np.asarray(out["coverage"]), ref.y.T[:, 3:], atol=1e-5)
    f = sim.predictor("concentration:CO2", t=t[-3:])
    _assert_jac(np.asarray(jax.jacfwd(f)(sim.theta0)), _fd(f, sim.theta0), rtol=1e-6)


# -- parameters and estimation ---------------------------------------------------


def test_parameter_map():
    m, reac = co_oxidation(500.0)
    sim = mk.compile_jax(m, reac, parameters=["Ea_2", ("log10A", 1), ("lnKeq", "CO adsorption")])
    assert sim.parameter_names == ["Ea_2", "log10A_1", "lnKeq_0"]
    theta = np.asarray(sim.theta0).copy()
    theta[0] += 0.1
    lnkf, lnK = sim.rate_constants(theta)
    mech = sim.mechanism
    assert float(lnkf[2] - mech.lnkf0[2]) == pytest.approx(-0.1 / (m.R * m.T))
    np.testing.assert_allclose(np.asarray(lnK), np.asarray(mech.lnK0))  # Ea keeps K
    with pytest.raises(ValueError):
        mk.compile_jax(m, reac, parameters=["bogus_0"])
    m2, r2 = water_gas_shift()
    with pytest.raises(ValueError, match="explicit-rate"):
        mk.compile_jax(m2, r2, parameters=["Ea_0"])


def test_unsupported_features_raise():
    from discopt.mkm.examples import water_gas_shift_qea

    m, reac = water_gas_shift_qea()
    with pytest.raises(NotImplementedError, match="equilibrated"):
        mk.compile_jax(m, reac)


@pytest.mark.slow
def test_fit_fim_and_profile():
    m, _ = co_oxidation(500.0)
    sim = mk.compile_jax(m, mk.JaxPFR(feed={"CO": 1.0, "O2": 0.5}, basis="molar_flow", pressure=1.0,
                                   inert=1.0, cat_density=0.3),
                         parameters=["Ea_2", "Ea_0"])
    pred = sim.predictor(["flow:CO2", "flow:CO"], W=[0.5, 1.0, 2.0, 4.0])
    true = np.asarray(sim.theta0)
    rng = np.random.default_rng(0)
    sigma = 1e-3
    y = np.asarray(pred(true)) + sigma * rng.standard_normal(8)

    res = js.fit_least_squares(pred, y, sigma, true + np.array([0.03, 0.02]), names=sim.parameter_names)
    assert res.success
    assert res.parameters["Ea_2"] == pytest.approx(0.7, abs=5 * res.standard_errors["Ea_2"])
    lo, hi = res.confidence_intervals["Ea_2"]
    assert lo < res.parameters["Ea_2"] < hi
    np.testing.assert_allclose(js.fisher_information(pred, res.x, sigma), res.fim, rtol=1e-8)
    np.testing.assert_allclose(res.covariance, np.linalg.inv(res.fim), rtol=1e-6)

    se = res.standard_errors["Ea_2"]
    values = res.x[0] + se * np.array([-1.0, 0.0, 1.0])
    prof = js.profile_likelihood(pred, y, sigma, res.x, "Ea_2", values, names=sim.parameter_names)
    assert prof["delta"][1] == pytest.approx(0.0, abs=1e-6)
    assert np.all(prof["delta"] >= -1e-8)
    np.testing.assert_allclose(prof["theta"][:, 0], values)
    # each profile point is the best fit with Ea_2 held: no point on a grid of the
    # free parameter does better
    predj = jax.jit(pred)
    for v, obj in zip(values, prof["objective"]):
        grid = [np.sum(((np.asarray(predj(np.array([v, e0]))) - y) / sigma) ** 2)
                for e0 in np.linspace(-0.2, 0.4, 13)]
        assert obj <= min(grid) + 1e-6


# -- review follow-ups ------------------------------------------------------------


def _differential_predictor(parameters=("Ea_2", "lnA_0")):
    """A cheap multi-condition predictor: CO2 TOF and CO* coverage at three CO pressures."""
    m, reac = co_oxidation(500.0)
    sim = mk.compile_jax(m, reac, parameters=list(parameters))
    preds = [sim.predictor(["production:CO2", "coverage:CO*"], pressures={"CO": pco, "O2": 0.5})
             for pco in (0.2, 1.0, 5.0)]

    def predict(theta):
        return jnp.concatenate([p(theta) for p in preds])

    return sim, predict


def test_profile_baseline_is_the_best_fit_not_the_best_grid_point():
    sim, pred = _differential_predictor()
    true = np.asarray(sim.theta0)
    sigma = 1e-3
    y = np.asarray(pred(true)) + sigma * np.random.default_rng(1).standard_normal(6)
    fit = js.fit_least_squares(pred, y, sigma, true, names=sim.parameter_names)
    se = fit.standard_errors["Ea_2"]
    grid = fit.x[0] + se * np.array([4.0, 5.0, 6.0])  # skips the optimum
    for kw in ({"objective_hat": fit.objective}, {}):
        prof = js.profile_likelihood(pred, y, sigma, fit.x, "Ea_2", grid, names=sim.parameter_names, **kw)
        assert prof["objective_hat"] == pytest.approx(fit.objective, rel=1e-6, abs=1e-9)
        np.testing.assert_allclose(prof["delta"], prof["objective"] - fit.objective, rtol=1e-6)
        assert np.all(prof["delta"] > 1.0)
    with pytest.raises(ValueError, match="names="):
        js.profile_likelihood(pred, y, sigma, fit.x, "Ea_2", grid)


def test_fit_sigma_conventions_and_failure_count():
    from scipy import stats

    sim, pred = _differential_predictor()
    true = np.asarray(sim.theta0)
    y = np.asarray(pred(true)) + 1e-3 * np.random.default_rng(2).standard_normal(6)
    a = js.fit_least_squares(pred, y, 1e-3, true, names=sim.parameter_names)
    b = js.fit_least_squares(pred, y, 1e-3, true, names=sim.parameter_names, absolute_sigma=False)
    assert a.n_failed == 0 and a.n_free == 2
    np.testing.assert_allclose(b.covariance, a.covariance * a.objective / (6 - 2), rtol=1e-6)
    lo, hi = a.confidence_intervals["Ea_2"]
    assert (hi - lo) / 2 == pytest.approx(stats.norm.ppf(0.975) * a.standard_errors["Ea_2"])
    lo, hi = b.confidence_intervals["Ea_2"]
    assert (hi - lo) / 2 == pytest.approx(stats.t.ppf(0.975, 4) * b.standard_errors["Ea_2"])
    # all parameters fixed: no optimization, just the objective
    c = js.fit_least_squares(pred, y, 1e-3, true, fixed={0: true[0], 1: true[1]})
    assert c.n_free == 0 and c.success


def test_conflicting_parameters_on_one_step_are_rejected():
    m, reac = co_oxidation(500.0)
    for params in (["Ea_2", "lnkf_2"], ["lnkf_2", "lnA_2"], ["lnA_1", "log10A_1"]):
        with pytest.raises(ValueError, match="conflicting"):
            mk.compile_jax(m, reac, parameters=params)
    mk.compile_jax(m, reac, parameters=["Ea_2", "lnA_2", "lnKeq_2"])  # these compose


def test_jaxpfr_api():
    import dataclasses

    m, _ = co_oxidation(500.0)
    with pytest.raises(ValueError, match="pressure"):
        mk.JaxPFR(feed={"CO": 1.0}, basis="molar_flow")
    with pytest.raises(ValueError, match="only used"):
        mk.JaxPFR(feed={"CO": 1.0}, pressure=1.0)
    pfr = mk.JaxPFR(feed={"CO": 1.0, "O2": 0.5})
    assert pfr.basis == "concentration"  # same default as solve_pfr
    with pytest.raises(dataclasses.FrozenInstanceError):
        pfr.cat_density = 2.0
    assert len({pfr, mk.JaxPFR(feed={"CO": 1.0, "O2": 0.5})}) == 2  # hashable, by identity
    with pytest.raises(TypeError, match="solve_pfr"):
        mk.solve_steady_state(m, pfr)
    with pytest.raises(TypeError, match="solve_pfr"):
        mk.solve_transient(m, pfr, (0.0, 1.0))
    sim = mk.compile_jax(m, pfr)
    with pytest.raises(ValueError, match="sorted"):
        sim(W=[1.0, 0.5])
    with pytest.raises(ValueError, match=">= 0"):
        sim(W=[-1.0, 0.5])


def test_reactor_settings_are_read_at_compile_time():
    m, reac = co_oxidation(500.0)
    sim = mk.compile_jax(m, reac)
    before = np.asarray(sim()["coverage"])
    reac.pressures[m._by_name["CO"]] = 10.0
    np.testing.assert_allclose(np.asarray(sim()["coverage"]), before)
    assert not np.allclose(np.asarray(mk.compile_jax(m, reac)()["coverage"]), before)


def test_molar_flow_cstr():
    from scipy.optimize import fsolve

    m, _ = co_oxidation(500.0)
    CO, O2 = m._by_name["CO"], m._by_name["O2"]
    inlet, P, cat = {CO: 1.0, O2: 0.5}, 2.0, 0.5
    try:
        reac = mk.CSTR(inlet, cat_density=cat, basis="molar_flow", pressure=P)
    except TypeError:
        pytest.skip("this CSTR has no molar-flow basis")
    out = mk.compile_jax(m, reac)()
    kf, kr = numeric.rate_constants(m, 500.0)
    Fin = np.array([1.0, 0.5, 0.0])

    def resid(F):
        p = {g: P * F[i] / F.sum() for i, g in enumerate(m.gas_species)}
        th, fr = numeric.steady_state_numeric(m, p, 500.0, theta0={a: 0.3 for a in m.adsorbates})
        rops = numeric.rates_of_progress(m, kf, kr, th, fr, p)
        return Fin - F + cat * np.array([numeric.net_rate(m, g, rops) for g in m.gas_species])

    F = fsolve(resid, np.asarray(out["flow"]), xtol=1e-12)
    np.testing.assert_allclose(np.asarray(out["flow"]), F, rtol=1e-7, atol=1e-10)
    np.testing.assert_allclose(np.asarray(out["mole_fraction"]).sum(), 1.0)


# -- hard surfaces: complete conversion, product poisoning ---------------------

_KB, _H = 8.617333262e-5, 4.135667696e-15


def _toy_lh(T=500.0):
    """A + 1/2 B2 -> AB (Langmuir-Hinshelwood, made-up energetics)."""
    pre = _KB * T / _H
    m = mk.Model("toy_LH", T=T, R=_KB)
    s = m.site("*", density=1.0)
    A, B2, AB = m.gas("A", H=0.0), m.gas("B2", H=0.0), m.gas("AB", H=-3.0)
    As, Bs = m.adsorbate("A*", site=s, H=-0.3), m.adsorbate("B*", site=s, H=-0.6)
    m.step(A + s >> As, A=pre, Ea=0.0)
    m.step(B2 + 2 * s >> 2 * Bs, A=pre, Ea=0.3)
    m.step(As + Bs >> AB + 2 * s, A=pre, Ea=0.6)
    return m


def _toy_poison(H_Cs, T=600.0):
    """A + 1/2 B2 -> C + D, where the product C binds with enthalpy ``H_Cs``."""
    pre = _KB * T / _H
    m = mk.Model("toy_poison", T=T, R=_KB)
    s = m.site("*", density=1.0)
    A, B2 = m.gas("A", H=0.0), m.gas("B2", H=0.0)
    C, D = m.gas("C", H=0.1), m.gas("D", H=-0.1)
    As = m.adsorbate("A*", site=s, H=-0.3)
    Bs = m.adsorbate("B*", site=s, H=-0.2)
    Cs = m.adsorbate("C*", site=s, H=H_Cs)
    m.step(A + s >> As, A=pre, Ea=0.0)
    m.step(B2 + 2 * s >> 2 * Bs, A=pre, Ea=0.1)
    m.step(As + Bs >> Cs + D + s, A=pre, Ea=0.6)
    m.step(C + s >> Cs, A=pre, Ea=0.0)
    return m


def _poison_reference(m, p):
    """Steady coverages of :func:`_toy_poison`, independent of the package solvers.

    Integrate the surface ODEs from a bare surface (to t = 1, past every time
    scale here; integrating much longer only chases roundoff on the nearly
    saturated surface), then polish the root in log coverages.
    """
    from scipy.optimize import root

    kf, kr = numeric.rate_constants(m, m.T)
    (k1, k_1), (k2, k_2), (k3, k_3), (k4, k_4) = [(kf[r], kr[r]) for r in m.reactions]
    pA, pB, pC, pD = p

    def rates(a, b, c, z):
        r1 = k1 * pA * z - k_1 * a
        r2 = k2 * pB * z * z - k_2 * b * b
        r3 = k3 * a * b - k_3 * c * pD * z
        r4 = k4 * pC * z - k_4 * c
        return np.array([r1 - r3, 2 * r2 - r3, r3 + r4]), np.array([r1, r2, r3, r4])

    def f(_, th):
        return rates(*th, 1 - sum(th))[0]

    th = solve_ivp(f, (0, 1.0), [0, 0, 0], method="LSODA", rtol=1e-8, atol=1e-14).y[:, -1]

    def g(lz):
        a, b, c, z = np.exp(lz)
        net, _ = rates(a, b, c, z)
        return np.append(net / np.array([k1 * pA * z + k_1 * a, k2 * pB * z * z + k_2 * b * b,
                                         k3 * a * b + k_4 * c]), 1 - a - b - c - z)

    sol = root(g, np.log(np.append(th, 1 - th.sum())), method="hybr", options={"xtol": 1e-14})
    return np.exp(sol.x[:3])


@pytest.mark.parametrize("substeps", [2, 8])
def test_pfr_stays_finite_past_complete_conversion(substeps):
    # issue 23: the limiting reactant runs out; the outlet must stay at its
    # exact limit (no NaN) for any longer bed, whatever the step count
    m = _toy_lh()
    sim = mk.compile_jax(m, mk.JaxPFR(feed={"A": 0.5, "B2": 0.5}, basis="molar_flow", pressure=1.0,
                                       cat_density=1.0), parameters=["Ea_2"], substeps=substeps)
    W = np.geomspace(1e-6, 1e4, 11)
    y = np.asarray(sim(W=W)["mole_fraction"])
    assert np.all(np.isfinite(y))
    tail = W >= 1e-2
    np.testing.assert_allclose(y[tail], np.tile([0.0, 1 / 3, 2 / 3], (tail.sum(), 1)), atol=1e-12)
    # before the front the outlet is resolved (independent SciPy values, see issue 23)
    np.testing.assert_allclose(y[0], [0.472035566, 0.490678522, 0.0372859117], rtol=1e-8)
    J = np.asarray(jax.jacfwd(sim.predictor("mole_fraction:AB", W=W))(sim.theta0))
    assert np.all(np.isfinite(J))
    assert np.max(np.abs(J[tail])) < 1e-8  # the limit does not depend on the barrier


@pytest.mark.parametrize("substeps", [2, 8, 32])
def test_pfr_rejects_a_dead_surface_at_the_conversion_front(substeps):
    # issue 31: near the front where A runs out, an integration step landed on
    # a spurious root (surface fully covered by B*, gas frozen) that passed as
    # converged against the step-start flux scale; no later step could leave it
    # and the outlet was NaN at the default substeps
    pre = _KB * 500.0 / _H
    m = mk.Model("toy_LH2", T=500.0, R=_KB)
    s = m.site("*", density=1.0)
    A, B2, AB = m.gas("A", H=0.0), m.gas("B2", H=0.0), m.gas("AB", H=-2.44)
    As, Bs = m.adsorbate("A*", site=s, H=-0.22), m.adsorbate("B*", site=s, H=-0.64)
    m.step(A + s >> As, A=pre, Ea=0.0)
    m.step(B2 + 2 * s >> 2 * Bs, A=pre, Ea=0.98)
    m.step(As + Bs >> AB + 2 * s, A=pre, Ea=0.75)
    F, cat = 1e-4, 1.66e-6
    sim = mk.compile_jax(m, mk.JaxPFR(feed={"A": 0.5 * F, "B2": 0.5 * F}, basis="molar_flow",
                                       pressure=1.0, cat_density=cat), parameters=["Ea_2"],
                         substeps=substeps)
    W = np.array([10.0, 50.0, 70.0, 100.0])
    y = np.asarray(sim(W=W)["mole_fraction"])
    assert np.all(np.isfinite(y))
    np.testing.assert_allclose(y[:2], [[0.473824, 0.491275, 0.034901], [0.30575, 0.43525, 0.259]],
                               rtol=5e-5)  # 2 coarse steps per interval: truncation error
    np.testing.assert_allclose(y[2:], [[0.0, 1 / 3, 2 / 3]] * 2, atol=1e-11)
    J = np.asarray(jax.jacfwd(sim.predictor("mole_fraction:AB", W=W))(sim.theta0))
    assert np.all(np.isfinite(J))


def _toy_steep_front():
    # issue 34: the issue 31 toy with a fast surface reaction at 550 K; the
    # conversion front is very steep (Ea_2 is the parameter)
    pre = _KB * 550.0 / _H
    m = mk.Model("toy_LH3", T=550.0, R=_KB)
    s = m.site("*", density=1.0)
    A, B2, AB = m.gas("A", H=0.0), m.gas("B2", H=0.0), m.gas("AB", H=-2.44)
    As, Bs = m.adsorbate("A*", site=s, H=-0.22), m.adsorbate("B*", site=s, H=-0.64)
    m.step(A + s >> As, A=pre, Ea=0.005)
    m.step(B2 + 2 * s >> 2 * Bs, A=pre, Ea=0.87)
    m.step(As + Bs >> AB + 2 * s, A=pre, Ea=0.12)
    return m


def _steep_front_sim(substeps):
    F, cat = 1e-4, 1.66e-6
    return mk.compile_jax(_toy_steep_front(), mk.JaxPFR(feed={"A": 0.5 * F, "B2": 0.5 * F},
                                                         basis="molar_flow", pressure=1.0,
                                                         cat_density=cat),
                          parameters=["Ea_2"], substeps=substeps)


@pytest.mark.parametrize("substeps", [1, 8, 32])
def test_pfr_resolves_a_steep_conversion_front(substeps):
    # issue 34: with a fast surface step the front falls inside one substep and
    # needs steps ~1e-9 of it; the adaptive budget ran out (NaN at substeps 8
    # and 32), and past the front the depleted reactant's adsorbate balance,
    # normalized by its vanishing flux, made the step Jacobian too
    # ill-conditioned for Newton
    sim = _steep_front_sim(substeps)
    W = [0.25, 0.5, 0.75, 1.0, 1.5, 2.0, 3.0, 4.0]
    for Ea in (0.02, 0.12, 0.2, 0.3):
        with warnings.catch_warnings():
            warnings.simplefilter("error", RuntimeWarning)
            y = np.asarray(sim(np.array([Ea]), W=W)["mole_fraction"])
            jax.effects_barrier()
        assert np.all(np.isfinite(y)), Ea
        np.testing.assert_allclose(y[1:], [[0.0, 1 / 3, 2 / 3]] * (len(W) - 1), atol=1e-12)
    J = np.asarray(jax.jacfwd(sim.predictor("mole_fraction:AB", W=W))(sim.theta0))
    assert np.all(np.isfinite(J))


def test_pfr_warns_when_a_step_cannot_be_resolved(monkeypatch):
    # issue 34: a NaN outlet from an unresolved step comes with a warning that
    # names substeps
    monkeypatch.setattr(js, "_ATTEMPTS", 1)
    sim = _steep_front_sim(1)
    with pytest.warns(RuntimeWarning, match="substeps"):
        y = np.asarray(sim(W=[0.25, 0.5])["mole_fraction"])
        jax.effects_barrier()
    assert np.all(np.isnan(y[1]))


def _toy_two_site(ea6, ea7, T=750.0):
    # issue 37: two sites; D*s -> E*s (step 5) slow and E*s -> O*s (step 6)
    # fast hold E*s/O*s in a fast equilibrium whose total a slow mode sets
    pre = _KB * T / _H
    m = mk.Model("toy_two_site", T=T, R=_KB)
    sh, ss = m.site("*h", density=0.5), m.site("*s", density=0.5)
    A, X2, C, D = m.gas("A", H=0.0), m.gas("X2", H=0.0), m.gas("C", H=0.45, S=4e-4), m.gas("D", H=0.0)
    As, Xh = m.adsorbate("A*s", site=ss, H=-0.30, S=-2.2e-3), m.adsorbate("X*h", site=sh, H=-0.55, S=-7e-4)
    Cs, Ds = m.adsorbate("C*s", site=ss, H=-1.00, S=-1.6e-3), m.adsorbate("D*s", site=ss, H=-0.45, S=-2.0e-3)
    Es, Os = m.adsorbate("E*s", site=ss, H=-0.35, S=-1.3e-3), m.adsorbate("O*s", site=ss, H=0.35, S=-6e-4)
    for st, ea in ((A + ss >> As, 0.0), (X2 + 2 * sh >> 2 * Xh, 0.0), (C + ss >> Cs, 0.0),
                   (D + ss >> Ds, 0.0), (As + ss >> Cs + Os, 0.95),
                   (Ds + sh >> Es + Xh, ea6), (Es + sh >> Os + Xh, ea7)):
        m.step(st, A=pre, Ea=ea)
    return m


_TWO_SITE_P = {"A": 4.5, "X2": 4.5, "C": 0.5, "D": 0.5}
# SciPy LSODA from a bare surface to t = 1e8 (rtol 1e-12, atol 1e-22)
_TWO_SITE_REF = [3.10049434e-09, 7.57469532e-01, 1.87414831e-01, 3.57354872e-08,
                 9.01655979e-05, 2.83456467e-06]


@pytest.mark.parametrize("guess", [None, {"X*h": 0.8}, {"X*h": 0.8, "E*s": 0.5},
                                   {"X*h": 0.8, "D*s": 0.5}])
def test_steady_state_with_a_slow_then_fast_step(guess):
    # issue 37: from the default start the solve stalled (NaN) although a
    # steady state exists, and from other starts the small coverages E*s, O*s
    # (set by a slow mode under a fast equilibrium) were off by ~1%
    sim = mk.compile_jax(_toy_two_site(1.33, 0.51), mk.DifferentialReactor(pressures=_TWO_SITE_P),
                         parameters=["Ea_5", "Ea_6"], guess=guess)
    cov = np.asarray(sim()["coverage"])
    np.testing.assert_allclose(cov, _TWO_SITE_REF, rtol=1e-7)
    J = np.asarray(jax.jacfwd(sim.predictor("coverage:E*s"))(sim.theta0))
    assert np.all(np.isfinite(J))


def test_pfr_with_a_slow_then_fast_step():
    # issue 37: the inlet steady state failed, and every step then spent the
    # full adaptive budget on a NaN state
    F = 1e-6
    sim = mk.compile_jax(_toy_two_site(1.33, 0.51),
                         mk.JaxPFR(feed={"A": 0.5 * F, "X2": 0.5 * F, "C": 0.0, "D": 0.0},
                                   basis="molar_flow", pressure=10.0, cat_density=1e18 / 6.022e23))
    out = sim(W=[0.5, 1.0, 2.0])
    assert np.all(np.isfinite(np.asarray(out["mole_fraction"])))
    assert np.all(np.isfinite(np.asarray(out["coverage"])))


def test_pfr_skips_steps_from_a_failed_inlet_state(monkeypatch):
    # issue 37: a NaN inlet steady state gives NaN outputs at once, without
    # running the adaptive steps (which would warn that a step was unresolved)
    monkeypatch.setattr(js.JaxMechanism, "_steady_state_z",
                        lambda self, *a, **k: jnp.full(self.na + self.ns, jnp.nan))
    sim = _steep_front_sim(8)
    with warnings.catch_warnings():
        warnings.simplefilter("error", RuntimeWarning)
        y = np.asarray(sim(W=[0.25, 0.5])["mole_fraction"])
        jax.effects_barrier()
    assert np.all(np.isnan(y))


@pytest.mark.parametrize("H_Cs", [-1.0, -1.5])
def test_steady_state_with_a_poisoning_product(H_Cs):
    # issue 24: a strongly bound product absent from the gas covers ~all sites
    m = _toy_poison(H_Cs)
    p = {"A": 0.5, "B2": 0.5, "C": 0.0, "D": 0.0}
    ref = _poison_reference(m, list(p.values()))
    sim = mk.compile_jax(m, mk.DifferentialReactor(p), parameters=["Ea_2", "lnA_3"])
    out = sim()
    np.testing.assert_allclose(np.asarray(out["coverage"]), ref, rtol=1e-8)
    kf, _ = numeric.rate_constants(m, m.T)
    rD = kf[m.reactions[2]] * ref[0] * ref[1]
    assert float(out["production"][3]) == pytest.approx(rD, rel=1e-8)
    f = sim.predictor(["production:D", "coverage:C*"])
    _assert_jac(np.asarray(jax.jacfwd(f)(sim.theta0)), _fd(f, sim.theta0), rtol=1e-6)


def test_pfr_with_a_poisoning_product():
    # issue 24 in the reactor: the inlet surface solve must not fail, with or
    # without a trace of products in the feed
    m = _toy_poison(-1.5)
    W = [1e-4, 1e-2, 1.0]
    for eps in (0.0, 1e-4):
        sim = mk.compile_jax(m, mk.JaxPFR(feed={"A": 0.5, "B2": 0.5, "C": eps, "D": eps},
                                           basis="molar_flow", pressure=1.0, cat_density=1.0))
        F = np.asarray(sim(W=W)["flow"])
        assert np.all(np.isfinite(F))
        np.testing.assert_allclose(F[:, 2], F[:, 3], rtol=1e-8)  # C and D made 1:1
        np.testing.assert_allclose(F[:, 0] + F[:, 2], 0.5 + eps, rtol=1e-10)  # A atoms
        assert np.all(np.diff(F[:, 3]) > 0)
    # no products fed: independent SciPy reference (pseudo-steady surface)
    y = np.asarray(mk.compile_jax(m, mk.JaxPFR(feed={"A": 0.5, "B2": 0.5}, basis="molar_flow", pressure=1.0,
                                                cat_density=1.0), substeps=64)(W=W)["mole_fraction"])
    np.testing.assert_allclose(y[:, 2], [5.91749e-07, 2.76878e-06, 1.28564e-05], rtol=5e-4)


def test_numeric_steady_state_with_a_poisoning_product():
    # the NumPy warm-start helper hit the same failure (issue 24); it now falls
    # back to integrating the surface from a bare start
    m = _toy_poison(-1.5)
    p = {m._by_name[k]: v for k, v in {"A": 0.5, "B2": 0.5, "C": 0.0, "D": 0.0}.items()}
    ref = _poison_reference(m, list(p.values()))
    th, free = numeric.steady_state_numeric(m, p, m.T, theta0={a: 1e-3 for a in m.adsorbates})
    np.testing.assert_allclose([th[a] for a in m.adsorbates], ref, rtol=1e-5)
    assert free[m.sites[0]] == pytest.approx(1.0 - sum(ref), rel=1e-4)


@pytest.mark.slow
def test_log_nlp_with_a_poisoning_product():
    m = _toy_poison(-1.5)
    p = {m._by_name[k]: v for k, v in {"A": 0.5, "B2": 0.5, "C": 0.0, "D": 0.0}.items()}
    ref = _poison_reference(m, list(p.values()))
    th0, _ = numeric.steady_state_numeric(m, p, m.T, theta0={a: 1e-3 for a in m.adsorbates})
    sol = mk.solve_steady_state(m, mk.DifferentialReactor(p), coordinates="log", theta0=th0)
    np.testing.assert_allclose([sol.coverage(a) for a in m.adsorbates], ref, rtol=1e-8)


def _toy_fast_adsorption(density=1.0):
    """A -> C + D: A adsorbs weakly and fast (quasi-equilibrated), the surface step is slow (issue 26)."""
    kB, h, T = 8.617333262e-5, 4.135667696e-15, 750.0
    pre = kB * T / h
    m = mk.Model("toy_fast_ads", T=T, R=kB)
    s = m.site("*", density=density)
    A, B2, C, D = m.gas("A", H=0.0), m.gas("B2", H=0.0), m.gas("C", H=0.2), m.gas("D", H=-0.2)
    As = m.adsorbate("A*", site=s, H=0.3)
    Bs = m.adsorbate("B*", site=s, H=-0.5)
    Cs = m.adsorbate("C*", site=s, H=-0.3)
    Ds = m.adsorbate("D*", site=s, H=-0.4)
    m.step(A + s >> As, A=pre, Ea=0.0)
    m.step(B2 + 2 * s >> 2 * Bs, A=pre, Ea=0.0)
    m.step(C + s >> Cs, A=pre, Ea=0.0)
    m.step(D + s >> Ds, A=pre, Ea=0.0)
    m.step(As + s >> Cs + Ds, A=pre, Ea=1.4)
    return m


def test_fast_adsorption_rates_satisfy_the_surface_balances():
    # issue 26: the net rate of a fast, nearly equilibrated adsorption is a tiny
    # difference of ~1e10 one-way rates; computed as rf - rr it was pure
    # roundoff (-1.3e-3 against a turnover of 1.1e-5), and gas A was reported
    # as produced. Rates and production must satisfy the adsorbate balances.
    m = _toy_fast_adsorption()
    p = {"A": 5.0, "B2": 5.0, "C": 0.0, "D": 0.0}
    sim = mk.compile_jax(m, mk.DifferentialReactor(p), parameters=["Ea_4", "lnA_0"])
    out = sim()
    r, prod, th = (np.asarray(out[k]) for k in ("rates", "production", "coverage"))
    free = float(out["free"][0])
    # the slow step's rate from the coverages alone (no cancellation in it)
    kf, kr = numeric.rate_constants(m, m.T)
    slow = m.reactions[4]
    r_slow = kf[slow] * th[0] * free - kr[slow] * th[2] * th[3]
    assert r[4] == pytest.approx(r_slow, rel=1e-10)
    np.testing.assert_allclose(r, [r_slow, 0.0, -r_slow, -r_slow, r_slow], rtol=1e-8, atol=1e-12 * r_slow)
    np.testing.assert_allclose(prod, [-r_slow, 0.0, r_slow, r_slow], rtol=1e-8, atol=1e-12 * r_slow)
    f = sim.predictor(["production:C", "production:A"])
    J = np.asarray(jax.jacfwd(f)(sim.theta0))
    _assert_jac(J, _fd(f, sim.theta0), rtol=1e-5)
    np.testing.assert_allclose(J[0], -J[1], rtol=1e-8, atol=1e-12 * np.max(np.abs(J)))  # A atoms


def test_pfr_keeps_advancing_past_a_fast_adsorption():
    # issue 26: the outlet stopped changing at W ~ 1 while the local rate was
    # still 1.1e-5 per site; a fast step's one-way flux masked the net change
    m = _toy_fast_adsorption()
    F, P, cat = 1e-6, 10.0, 1.66e-6
    sim = mk.compile_jax(m, mk.JaxPFR(feed={"A": 0.5 * F, "B2": 0.5 * F}, basis="molar_flow",
                                       pressure=P, cat_density=cat))
    W = np.array([1e-3, 1.0, 3.0, 10.0, 30.0])
    flow = np.asarray(sim(W=W)["flow"])
    assert np.all(np.isfinite(flow))
    np.testing.assert_allclose(flow[:, 0] + flow[:, 2], 0.5 * F, rtol=1e-10)  # A atoms
    np.testing.assert_allclose(flow[:, 2], flow[:, 3], rtol=1e-10)  # C and D made 1:1
    np.testing.assert_allclose(flow[:, 1], 0.5 * F, rtol=1e-10)  # B2 is a spectator
    # the turnover hardly changes over the bed (A conversion < 0.3%), so F_C
    # grows linearly at the inlet rate, falling a little behind as A depletes
    r0 = float(mk.compile_jax(m, mk.DifferentialReactor({"A": 0.5 * P, "B2": 0.5 * P}))()["production"][2])
    slope = flow[:, 2] / (cat * W)
    assert np.all(slope <= r0 * (1 + 1e-8))
    assert np.all(slope > 0.99 * r0)
    assert np.all(np.diff(slope) < 0)


@pytest.mark.skipif(not os.path.exists("/proc/self/maps"), reason="needs /proc (Linux)")
def test_simulations_release_their_compiled_programs():
    # found with issue 31: every simulation call left ~1100 memory mappings of
    # compiled programs in JAX's global caches after the simulation was gone;
    # ~55 simulations in one process hit the kernel limit (vm.max_map_count)
    # and XLA aborted the process when it could not start a thread
    import gc

    def maps():
        with open("/proc/self/maps") as f:
            return sum(1 for _ in f)

    m = _toy_lh()

    def run():
        sim = mk.compile_jax(m, mk.JaxPFR(feed={"A": 0.5, "B2": 0.5}, basis="molar_flow", pressure=1.0))
        assert np.all(np.isfinite(np.asarray(sim(W=[1e-3, 1.0])["flow"])))

    run()
    gc.collect()
    base = maps()
    for _ in range(5):
        run()
    gc.collect()
    assert maps() - base < 500  # was ~5500 (about 1100 per simulation)
