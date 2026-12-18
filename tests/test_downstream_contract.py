"""The surface of discopt-mkm that the tcat tools call.

tcat-kinetics renders its mechanisms as discopt-mkm specs and cross-checks its
integrators against ``numeric.integrate_coverages``; tcat-fit solves its
collocation transcriptions through ``transient.solve_feasibility``. Neither
project runs this repository's tests, so a refactor here could break them with
nothing failing on this side. These tests pin exactly what they use. Changing
one of them is a decision about a downstream user, not a cleanup.
"""

import numpy as np
import pytest

import discopt.modeling as dm
from discopt.mkm import agent, from_spec, numeric, transient
from discopt.mkm.reactors import DifferentialReactor


def _tcat_spec(**reactions):
    """A spec in the shape tcat_kinetics.mechanism.to_discopt_spec renders.

    Gas species carry a name only, adsorbates name/site/composition, reactions
    explicit ``kf``/``Keq`` (or ``equilibrated`` with ``Keq``) and a ``name``.
    """
    steps = reactions or {
        "co_ads": {"equation": "CO + * <=> CO*", "kf": 10.0, "Keq": 50.0},
        "o2_ads": {"equation": "O2 + 2 * -> 2 O*", "kf": 2.0},
        "lh": {"equation": "CO* + O* -> CO2 + 2 *", "kf": 5.0},
    }
    return {
        "name": "co_ox_tcat",
        "T": 460.0,
        "R": 8.617e-5,
        "sites": [{"name": "*", "density": 1.0}],
        "gas": [{"name": "CO"}, {"name": "O2"}, {"name": "CO2"}],
        "adsorbates": [
            {"name": "CO*", "site": "*", "composition": {"C": 1, "O": 1}},
            {"name": "O*", "site": "*", "composition": {"O": 1}},
        ],
        "reactions": [{**body, "name": name} for name, body in steps.items()],
        "reactor": {"type": "differential", "pressures": {"CO": 0.02, "O2": 0.19, "CO2": 0.0}},
    }


# -- the spec bridge (tcat_kinetics.mechanism) -------------------------------

def test_a_tcat_rendered_spec_validates_and_builds():
    result = agent.validate(_tcat_spec())
    assert set(result) >= {"ok", "errors", "warnings"}
    assert result["ok"], result["errors"]

    model, reactor = from_spec(_tcat_spec())
    assert isinstance(reactor, DifferentialReactor)
    assert [g.name for g in model.gas_species] == ["CO", "O2", "CO2"]
    assert [a.name for a in model.adsorbates] == ["CO*", "O*"]


def test_an_equilibrated_step_validates_but_the_numeric_paths_refuse_it():
    spec = _tcat_spec(
        co_ads={"equation": "CO + * <=> CO*", "equilibrated": True, "Keq": 50.0},
        o2_ads={"equation": "O2 + 2 * -> 2 O*", "kf": 2.0},
        lh={"equation": "CO* + O* -> CO2 + 2 *", "kf": 5.0},
    )
    assert agent.validate(spec)["ok"]
    model, _ = from_spec(spec)
    with pytest.raises(ValueError):
        numeric.integrate_coverages(model, {"CO": 0.02, "O2": 0.19}, 460.0, np.array([0.0, 1.0]))


# -- the integrator cross-check (tcat_kinetics.integrate) --------------------

def test_integrate_coverages_reads_theta0_and_conc_by_object_or_by_name():
    model, _ = from_spec(_tcat_spec())
    gas = {g.name: g for g in model.gas_species}
    ads = {a.name: a for a in model.adsorbates}
    t = np.array([0.0, 0.5])
    start = {"CO*": 0.3, "O*": 0.1}

    by_object = numeric.integrate_coverages(
        model, {gas["CO"]: 0.02, gas["O2"]: 0.19}, 460.0, t,
        theta0={ads[k]: v for k, v in start.items()}, rtol=1e-10, atol=1e-14)
    by_name = numeric.integrate_coverages(
        model, {"CO": 0.02, "O2": 0.19}, 460.0, t, theta0=start, rtol=1e-10, atol=1e-14)

    # rows follow model.adsorbates, and the start is the given coverage, not a clean surface
    y = np.asarray(by_name.y)
    assert y.shape[0] == len(model.adsorbates)
    np.testing.assert_allclose(y[:, 0], [0.3, 0.1])
    np.testing.assert_allclose(y, np.asarray(by_object.y), rtol=1e-12, atol=1e-14)
    assert y[1, -1] != pytest.approx(0.1)  # the gas was read too: O2 adsorbed


def test_integrate_coverages_refuses_a_key_it_would_otherwise_drop():
    model, _ = from_spec(_tcat_spec())
    with pytest.raises(KeyError, match="CO2\\*"):
        numeric.integrate_coverages(model, {"CO": 0.02}, 460.0, np.array([0.0, 1.0]),
                                    theta0={"CO2*": 0.1})
    with pytest.raises(KeyError, match="H2"):
        numeric.integrate_coverages(model, {"H2": 0.02}, 460.0, np.array([0.0, 1.0]))


def test_reactor_settings_resolve_names_at_the_solver():
    model, _ = from_spec(_tcat_spec())
    co = model._by_name["CO"]
    by_name = DifferentialReactor({"CO": 0.02, "O2": 0.19})
    by_name.bind(model)
    assert by_name.pressures[co] == 0.02
    with pytest.raises(KeyError, match="N2"):
        DifferentialReactor({"N2": 1.0}).bind(model)

    # a reactor keyed by an equivalent model's species (e.g. rebuilt from the
    # same spec, as tcat-kinetics does per call) resolves by name, not to zero
    other, _ = from_spec(_tcat_spec())
    foreign = DifferentialReactor({other._by_name["CO"]: 0.02})
    assert foreign.bind(model).pressures == {co: 0.02}


# -- the simultaneous fit's direct NLP path (tcat_fit.simultaneous) ----------

def _tiny_feasibility_model():
    m = dm.Model("contract_feasibility")
    x = m.continuous("x", shape=(2,), lb=-10.0, ub=10.0)
    m.subject_to(x[0] + x[1] == 3.0, name="sum")
    m.subject_to(x[0] - x[1] == 1.0, name="diff")
    m.minimize(0.0 * x[0])
    return m


def test_solve_feasibility_returns_status_and_values_by_variable_name():
    m = _tiny_feasibility_model()
    result = transient.solve_feasibility(m, nlp_solver="pounce",
                                         solver_options={"print_level": 0},
                                         fills={"x": np.array([0.5, 0.5])})
    assert isinstance(result, transient.FeasibilityResult)
    assert result.status in ("optimal", "feasible")
    np.testing.assert_allclose(np.asarray(result.x["x"]).reshape(-1), [2.0, 1.0], atol=1e-7)


def test_max_constraint_violation_takes_an_evaluator_and_a_flat_point():
    from discopt._relax.nlp_evaluator import NLPEvaluator

    m = _tiny_feasibility_model()
    evaluator = NLPEvaluator(m)
    assert transient.max_constraint_violation(evaluator, np.array([2.0, 1.0])) < 1e-12
    assert transient.max_constraint_violation(evaluator, np.array([0.0, 0.0])) == pytest.approx(3.0)


def test_the_private_names_tcat_fit_imports_still_resolve():
    assert transient._solve_feasibility is transient.solve_feasibility
    assert transient._max_constraint_violation is transient.max_constraint_violation
    assert transient._FeasibilityResult is transient.FeasibilityResult
