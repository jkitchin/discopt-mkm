"""PFR (spatial DAE) and non-isothermal energy-balance solves."""

import numpy as np
import pytest

import discopt.mkm as mk
from discopt.mkm.energy import EnergyBalance
from discopt.mkm.examples import adiabatic_cstr, co_oxidation
from discopt.mkm.pfr import solve_pfr

# Whole file: PFR spatial-DAE and non-isothermal energy-balance solves are slow.
pytestmark = pytest.mark.slow


def test_isothermal_pfr_atom_balance():
    m, _ = co_oxidation(T=500.0)
    CO, O2, CO2 = m._by_name["CO"], m._by_name["O2"], m._by_name["CO2"]
    with pytest.warns(UserWarning, match="constant superficial velocity"):
        sol = solve_pfr(m, {CO: 1.0, O2: 0.5, CO2: 0.0}, length=4.0, velocity=1.0, cat_density=0.1,
                        nfe=12)
    assert sol.status == "optimal"
    assert 0.0 < sol.conversion(CO) < 1.0
    dCO = 1.0 - sol.outlet(CO)
    dCO2 = sol.outlet(CO2)
    dO2 = 0.5 - sol.outlet(O2)
    assert dCO == pytest.approx(dCO2, abs=1e-6)  # CO -> CO2
    assert dO2 == pytest.approx(0.5 * dCO2, abs=1e-6)  # O2 stoichiometry


def test_nonisothermal_cstr_self_consistent():
    m, reactor, energy = adiabatic_cstr(T_in=500.0)
    A = m._by_name["A"]
    sol = mk.solve_steady_state(m, reactor, energy=energy)
    assert sol.status == "optimal"
    T = sol.temperature()
    conv = 1.0 - sol.gas_concentration(A)
    assert T > 500.0  # exothermic: temperature rises

    # an isothermal solve at the solved temperature gives the same conversion
    m2, r2, _ = adiabatic_cstr(T_in=500.0)
    m2.T = T
    conv2 = 1.0 - mk.solve_steady_state(m2, r2).gas_concentration(m2._by_name["A"])
    assert conv == pytest.approx(conv2, abs=2e-3)


def test_adiabatic_pfr_temperature_rise():
    m, _, _ = adiabatic_cstr(T_in=500.0)
    A, B = m._by_name["A"], m._by_name["B"]
    sol = solve_pfr(
        m, {A: 1.0, B: 0.0}, length=1.0, velocity=1.0, cat_density=0.02, nfe=10,
        energy=EnergyBalance(T_in=500.0),
    )
    assert sol.status == "optimal"
    assert sol.outlet_temperature() > 500.0  # heats up along the reactor
    assert sol.outlet(A) + sol.outlet(B) == pytest.approx(1.0, abs=1e-6)  # A+B conserved


# --------------------------------------------------------------- molar-flow basis
def _flow_reference_pfr(m, feed, P, rho, W):
    """Independent molar-flow PFR: scipy integration of dF/dW with quasi-steady
    coverages from the numeric steady state at each point."""
    from scipy.integrate import solve_ivp

    from discopt.mkm import numeric

    gas = m.gas_species
    seed = {"th": None}

    def rhs(_, F):
        p = {g: P * max(F[i], 0.0) / F.sum() for i, g in enumerate(gas)}
        th, fr = numeric.steady_state_numeric(m, p, m.T, theta0=seed["th"])
        seed["th"] = th
        kf, kr = numeric.rate_constants(m, m.T, th)
        rops = numeric.rates_of_progress(m, kf, kr, th, fr, p)
        return [rho * numeric.net_rate(m, g, rops) for g in gas]

    F0 = np.array([float(feed.get(g, 0.0)) for g in gas])
    sol = solve_ivp(rhs, (0.0, W), F0, method="LSODA", rtol=1e-10, atol=1e-13)
    return dict(zip(gas, sol.y[:, -1]))


def test_molar_flow_pfr_matches_independent_integration():
    m, _ = co_oxidation(T=500.0)
    CO, O2, CO2 = m._by_name["CO"], m._by_name["O2"], m._by_name["CO2"]
    feed = {CO: 1.0, O2: 0.5, CO2: 0.0}
    sol = solve_pfr(m, feed, length=4.0, cat_density=0.1, nfe=12, basis="molar_flow", pressure=1.5)
    assert sol.status == "optimal"
    ref = _flow_reference_pfr(m, feed, P=1.5, rho=0.1, W=4.0)
    for g in (CO, O2, CO2):
        assert sol.outlet(g) == pytest.approx(ref[g], abs=1e-7)
    # total moles fall (CO + 1/2 O2 -> CO2) and the atom balance holds on flows
    assert sol.outlet(CO) + sol.outlet(O2) + sol.outlet(CO2) < 1.5
    assert 1.0 - sol.outlet(CO) == pytest.approx(sol.outlet(CO2), abs=1e-7)
    # rate laws see partial pressures P * y_i, which sum to P
    total_p = sum(sol.partial_pressure(g) for g in (CO, O2, CO2))
    assert np.allclose(total_p, 1.5)
    with pytest.raises(ValueError, match="molar flows"):
        sol.concentration(CO)


def test_concentration_pfr_warns_when_moles_change():
    m, _ = co_oxidation(T=500.0)
    CO, O2, CO2 = m._by_name["CO"], m._by_name["O2"], m._by_name["CO2"]
    with pytest.warns(UserWarning, match="molar_flow"):
        solve_pfr(m, {CO: 1.0, O2: 0.5, CO2: 0.0}, length=4.0, velocity=1.0, cat_density=0.1, nfe=6)


def test_concentration_pfr_no_warning_at_constant_moles():
    import warnings

    m, _, _ = adiabatic_cstr(T_in=500.0)
    A, B = m._by_name["A"], m._by_name["B"]
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        sol = solve_pfr(m, {A: 1.0, B: 0.0}, length=1.0, velocity=1.0, cat_density=0.02, nfe=6)
    assert sol.status == "optimal"


def test_molar_flow_pfr_argument_checks():
    m, _ = co_oxidation(T=500.0)
    CO, O2 = m._by_name["CO"], m._by_name["O2"]
    feed = {CO: 1.0, O2: 0.5}
    with pytest.raises(ValueError, match="pressure"):
        solve_pfr(m, feed, length=1.0, basis="molar_flow")
    with pytest.raises(ValueError, match="velocity"):
        solve_pfr(m, feed, length=1.0, velocity=1.0, basis="molar_flow", pressure=1.0)
    with pytest.raises(ValueError, match="velocity"):
        solve_pfr(m, feed, length=1.0)
    with pytest.raises(ValueError, match="basis"):
        solve_pfr(m, feed, length=1.0, velocity=1.0, basis="mass")


def test_adiabatic_molar_flow_pfr_heats_up():
    m, _, _ = adiabatic_cstr(T_in=500.0)
    A, B = m._by_name["A"], m._by_name["B"]
    sol = solve_pfr(
        m, {A: 1.0, B: 0.0}, length=1.0, cat_density=0.02, nfe=10, basis="molar_flow",
        pressure=1.0, energy=EnergyBalance(T_in=500.0),
    )
    assert sol.status == "optimal"
    assert sol.outlet_temperature() > 500.0
    assert sol.outlet(A) + sol.outlet(B) == pytest.approx(1.0, abs=1e-6)


def test_molar_flow_cstr_matches_fsolve_linear_and_log():
    from scipy.optimize import fsolve

    from discopt.mkm import numeric

    m, _ = co_oxidation(T=500.0)
    CO, O2, CO2 = m._by_name["CO"], m._by_name["O2"], m._by_name["CO2"]
    gas = m.gas_species
    P, W, Fin = 1.5, 0.4, {CO: 1.0, O2: 0.5, CO2: 0.0}
    reactor = mk.CSTR(Fin, cat_density=W, basis="molar_flow", pressure=P)
    sol = mk.solve_steady_state(m, reactor)
    assert sol.status == "optimal"

    def res(F):
        p = {g: P * F[i] / F.sum() for i, g in enumerate(gas)}
        th, fr = numeric.steady_state_numeric(m, p, m.T)
        kf, kr = numeric.rate_constants(m, m.T, th)
        rops = numeric.rates_of_progress(m, kf, kr, th, fr, p)
        return [Fin[g] - F[i] + W * numeric.net_rate(m, g, rops) for i, g in enumerate(gas)]

    F = fsolve(res, [sol.gas_flow(g) for g in gas], xtol=1e-12)
    for i, g in enumerate(gas):
        assert sol.gas_flow(g) == pytest.approx(F[i], abs=1e-7)
    assert sum(sol.gas_concentration(g) for g in gas) == pytest.approx(P)  # partial pressures

    th = {a: sol.coverage(a) for a in m.adsorbates}
    slog = mk.solve_steady_state(m, reactor, coordinates="log", theta0=th)
    assert slog.status == "optimal"
    for g in gas:
        assert slog.gas_flow(g) == pytest.approx(sol.gas_flow(g), abs=1e-7)


def test_molar_flow_cstr_spec_roundtrip_and_validation():
    from discopt.mkm.spec import from_spec, to_spec

    m, _ = co_oxidation(T=500.0)
    CO, O2 = m._by_name["CO"], m._by_name["O2"]
    spec = to_spec(m, mk.CSTR({CO: 1.0, O2: 0.5}, cat_density=0.4, basis="molar_flow", pressure=2.0))
    assert spec["reactor"] == {"type": "cstr", "inlet": {"CO": 1.0, "O2": 0.5}, "cat_density": 0.4,
                               "basis": "molar_flow", "pressure": 2.0}
    _, r = from_spec(spec)
    assert (r.basis, r.pressure, r.tau) == ("molar_flow", 2.0, None)
    bad = dict(spec, reactor={"type": "cstr", "inlet": {"CO": 1.0}, "basis": "molar_flow"})
    with pytest.raises(ValueError, match="pressure"):
        from_spec(bad)
    bad = dict(spec, reactor={"type": "differential", "pressures": {"CO": 1.0}, "pressure": 1.0})
    with pytest.raises(ValueError, match="cstr reactor only"):
        from_spec(bad)
    with pytest.raises(NotImplementedError, match="steady-state only"):
        mk.solve_transient(m, r, t_span=(0.0, 1.0), nfe=2)


def test_adiabatic_molar_flow_cstr_matches_concentration_form_at_constant_moles():
    # A -> B keeps the total moles, so with F_in = C_in and cat = tau * cat_density
    # the molar-flow and concentration balances (and the energy balance) coincide.
    m, reactor, energy = adiabatic_cstr(T_in=500.0)
    A, B = m._by_name["A"], m._by_name["B"]
    ref = mk.solve_steady_state(m, reactor, energy=energy)
    flow = mk.CSTR({A: 1.0, B: 0.0}, cat_density=reactor.tau * reactor.cat, basis="molar_flow",
                   pressure=1.0)
    sol = mk.solve_steady_state(m, flow, energy=energy)
    assert sol.status == "optimal"
    assert sol.temperature() == pytest.approx(ref.temperature(), rel=1e-6)
    assert sol.gas_flow(A) == pytest.approx(ref.gas_concentration(A), abs=1e-6)


def test_concentration_pfr_warning_can_be_turned_off_for_dilute_feed():
    import warnings

    m, _ = co_oxidation(T=500.0)
    CO, O2, CO2 = m._by_name["CO"], m._by_name["O2"], m._by_name["CO2"]
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        sol = solve_pfr(m, {CO: 1.0, O2: 0.5, CO2: 0.0}, length=4.0, velocity=1.0, cat_density=0.1,
                        nfe=6, warn_moles=False)
    assert sol.status == "optimal"


def test_molar_flow_cstr_to_dict_reports_flows():
    from discopt.mkm import agent
    from discopt.mkm.spec import to_spec

    m, _ = co_oxidation(T=500.0)
    CO, O2 = m._by_name["CO"], m._by_name["O2"]
    reactor = mk.CSTR({CO: 1.0, O2: 0.5}, cat_density=0.4, basis="molar_flow", pressure=1.5)
    out = agent.solve(to_spec(m, reactor))
    assert out["basis"] == "molar_flow"
    assert out["gas_flow"]["CO"] < 1.0  # consumed
    assert sum(out["gas"].values()) == pytest.approx(1.5)  # partial pressures
    # the concentration basis reports no flows
    plain = mk.solve_steady_state(m, mk.CSTR({CO: 1.0, O2: 0.5}, tau=1.0, cat_density=0.4)).to_dict()
    assert "gas_flow" not in plain


def test_molar_flow_cstr_flows_pair_with_their_own_model():
    # one reactor object building two models: each model's activities keep their
    # own flow variables (they are not stored on the reactor).
    import discopt.modeling as dm

    m, _ = co_oxidation(T=500.0)
    CO, O2 = m._by_name["CO"], m._by_name["O2"]
    reactor = mk.CSTR({CO: 1.0, O2: 0.5}, cat_density=0.4, basis="molar_flow", pressure=1.5)
    a = reactor.create_gas(dm.Model("a"), m)
    b = reactor.create_gas(dm.Model("b"), m)
    assert a.flows[CO] is not b.flows[CO]
    assert not hasattr(reactor, "_flows")
    # a copied activity dict loses .flows: fail with a clear message
    with pytest.raises(TypeError, match="FlowActivities"):
        reactor.gas_residuals(dict(a), {}, {}, None, m)


def test_molar_flow_cstr_transient_rejected_up_front():
    m, _ = co_oxidation(T=500.0)
    CO, O2 = m._by_name["CO"], m._by_name["O2"]
    reactor = mk.CSTR({CO: 1.0, O2: 0.5}, cat_density=0.4, basis="molar_flow", pressure=1.5)
    with pytest.raises(NotImplementedError, match="steady-state only") as exc:
        mk.solve_transient(m, reactor, t_span=(0.0, 1.0), nfe=2)
    assert exc.traceback[-1].name == "reject_transient"
    assert exc.traceback[-2].name == "solve_transient"
