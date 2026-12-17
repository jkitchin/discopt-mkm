"""The differentiable JAX simulation path (``discopt.mkm.jax_sim``)."""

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
    sim = mk.compile_jax(m, mk.PFR(feed=feed, basis="concentration", cat_density=0.5, velocity=1.0),
                         parameters=["Ea_2"])
    out = sim(W=[0.5, 1.0, 2.0])
    ref = mk.solve_pfr(m, feed, length=2.0, velocity=1.0, cat_density=0.5, nfe=80)
    for i, g in enumerate(m.gas_species):
        assert float(out["concentration"][-1, i]) == pytest.approx(ref.outlet(g), rel=1e-6, abs=1e-9)
    f = sim.predictor("concentration:CO2", W=[0.5, 2.0])
    _assert_jac(np.asarray(jax.jacfwd(f)(sim.theta0)), _fd(f, sim.theta0), rtol=1e-6)


def test_pfr_molar_flow_basis_matches_scipy():
    m, _ = co_oxidation(500.0)
    P, inert, cat = 2.0, 1.0, 0.3
    sim = mk.compile_jax(m, mk.PFR(feed={"CO": 1.0, "O2": 0.5}, P=P, inert=inert, cat_density=cat))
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
    sim = mk.compile_jax(m, mk.PFR(feed={"CO2": 1.0, "H2": 1.0}, inert=2.0, cat_density=50.0),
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
    sim = mk.compile_jax(m, mk.PFR(feed={"CO": 1.0, "O2": 0.5}, inert=1.0, cat_density=0.3),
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
