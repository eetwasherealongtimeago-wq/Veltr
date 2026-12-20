"""Optimisation and sensitivity methods against standard benchmark problems."""
import numpy as np
import pytest

from veltr.optimization.pareto import Constraint, Objective, best_balance, hypervolume_2d, non_dominated_sort, nsga2
from veltr.optimization.sensitivity import local_sensitivity, morris, sobol_indices
from veltr.optimization.space import DesignSpace, Parameter, full_factorial, latin_hypercube, one_at_a_time
from veltr.optimization.study import Budget, Study
from veltr.optimization.surrogate import GaussianProcess, bayes_opt


def ishigami(X, a=7.0, b=0.1):
    X = np.atleast_2d(X)
    return np.sin(X[:, 0]) + a * np.sin(X[:, 1]) ** 2 + b * X[:, 2] ** 4 * np.sin(X[:, 0])


def test_sobol_ishigami_analytic():
    space = DesignSpace([Parameter(f"x{i}", -np.pi, np.pi) for i in range(3)])
    r = sobol_indices(ishigami, space, n=4096, vectorized=True, n_boot=50)
    got = {row["parameter"]: row for row in r["indices"]}
    # analytic values (Ishigami & Homma 1990): S1 = .3139 .4424 0 ; ST = .5576 .4424 .2437
    for name, s1, st in (("x0", 0.3139, 0.5576), ("x1", 0.4424, 0.4424), ("x2", 0.0, 0.2437)):
        assert got[name]["S1"] == pytest.approx(s1, abs=0.03)
        assert got[name]["ST"] == pytest.approx(st, abs=0.03)


def test_morris_and_local_ranking():
    space = DesignSpace([Parameter("a", 0, 1), Parameter("b", 0, 1), Parameter("c", 0, 1)])
    f = lambda x: 10 * x[0] + 1 * x[1] + 0.0 * x[2] + 5
    m = morris(f, space, trajectories=10)
    assert [r["parameter"] for r in m][:2] == ["a", "b"] and m[2]["mu_star"] == pytest.approx(0.0, abs=1e-12)
    loc = local_sensitivity(f, space)
    assert loc[0]["parameter"] == "a" and loc[0]["derivative"] == pytest.approx(10.0)


def test_sampling():
    space = DesignSpace([Parameter("x", 0, 10), Parameter("n", 1, 5, kind="integer"), Parameter("m", kind="choice", choices=["al", "steel"])])
    X = latin_hypercube(space, 20)
    assert X.shape == (20, 3)
    # LHS stratification on the continuous axis: one sample per tenth
    assert sorted(np.floor(X[:, 0] / 0.5).astype(int)) == list(range(20))
    assert set(np.unique(X[:, 1])) <= {1, 2, 3, 4, 5}
    assert len(full_factorial(DesignSpace([Parameter("x", 0, 1), Parameter("y", 0, 1)]), 3)) == 9
    assert space.as_dicts(X[:1])[0]["m"] in ("al", "steel")
    assert len(one_at_a_time(DesignSpace([Parameter("x", 0, 1), Parameter("y", 0, 1)]), 5)) == 1 + 2 * 4


def zdt1(X):
    X = np.atleast_2d(X)
    f1 = X[:, 0]
    g = 1 + 9 * X[:, 1:].mean(1)
    return np.stack([f1, g * (1 - np.sqrt(f1 / g))], 1), np.zeros(len(X))


def test_nsga2_zdt1_converges_to_true_front():
    d = 6
    r = nsga2(zdt1, np.zeros(d), np.ones(d), pop_size=60, generations=150, seed=1)
    F = r.F[r.front]
    gap = np.abs(F[:, 1] - (1 - np.sqrt(F[:, 0])))  # distance to the analytic front f2 = 1 - sqrt(f1)
    assert np.mean(gap) < 0.02
    hv = hypervolume_2d(F, (1.1, 1.1))
    true_hv = (0.1 + 2.0 / 3.0) + 0.1 * 1.1  # integral of (0.1 + sqrt(f1)) over [0,1] plus the strip f1 in [1, 1.1]
    assert hv == pytest.approx(true_hv, rel=0.02)
    assert np.ptp(F[:, 0]) > 0.9  # spread across the front


def test_nsga2_respects_constraints():
    # min (x, y) subject to x + y >= 1  -> front on the line x + y = 1
    def ev(X):
        F = X.copy()
        cv = np.maximum(1.0 - X.sum(1), 0.0)
        return F, cv
    r = nsga2(ev, [0, 0], [1, 1], pop_size=40, generations=150, seed=2)
    F = r.F[r.front]
    assert np.all(r.CV[r.front] == 0)
    dev = F.sum(1) - 1.0
    assert dev.min() >= -1e-12 and dev.mean() < 0.01 and dev.max() < 0.05


def test_pareto_utilities():
    F = np.array([[1, 5], [2, 3], [3, 4], [4, 1], [5, 5]], float)
    fronts = non_dominated_sort(F)
    assert sorted(fronts[0].tolist()) == [0, 1, 3]
    assert hypervolume_2d(F, (6, 6)) == pytest.approx(5 * 1 + 4 * 2 + 2 * 2)
    assert best_balance(F[fronts[0]]) in (1,)  # (2,3) is the balanced compromise


def branin(x):
    x = np.atleast_2d(x)
    a, b, c, r, s, t = 1, 5.1 / (4 * np.pi ** 2), 5 / np.pi, 6, 10, 1 / (8 * np.pi)
    return (a * (x[:, 1] - b * x[:, 0] ** 2 + c * x[:, 0] - r) ** 2 + s * (1 - t) * np.cos(x[:, 0]) + s)


def test_gp_surrogate_accuracy_and_uncertainty():
    lo, hi = np.array([-5.0, 0.0]), np.array([10.0, 15.0])
    from scipy.stats import qmc
    X = lo + qmc.Sobol(2, seed=0).random(64) * (hi - lo)
    gp = GaussianProcess(lo, hi).fit(X, branin(X))
    Xt = lo + np.random.default_rng(5).random((200, 2)) * (hi - lo)
    mu, sd = gp.predict(Xt)
    err = np.abs(mu - branin(Xt))
    assert np.sqrt(np.mean(err ** 2)) / np.ptp(branin(Xt)) < 0.03
    assert gp.loo()["q2"] > 0.98
    # predictive sd is honest: most errors fall within 3 sd
    assert np.mean(err <= 3 * sd + 1e-6) > 0.9


def test_bayes_opt_finds_branin_minimum():
    r = bayes_opt(lambda x: float(branin(x)[0]), [-5, 0], [10, 15], n_init=8, n_iter=25, seed=0)
    assert r["y"] < 0.45  # global minimum 0.397887


def test_study_budget_cache_and_failures():
    space = DesignSpace([Parameter("x", 0, 1), Parameter("y", 0, 1)])
    calls = []

    def evaluator(p):
        calls.append(p)
        if p["x"] > 0.95:
            raise RuntimeError("mesh failed")
        return {"drag": p["x"] ** 2 + p["y"], "downforce": p["y"] * 2 - p["x"], "stress": p["x"] * 300}

    st = Study(space, [Objective("drag", "min"), Objective("downforce", "max")], evaluator,
               constraints=[Constraint("stress", "<=", 250)], budget=Budget(max_evaluations=30))
    first = st.run_doe("lhs", 20)
    n_ok = sum(r.status == "ok" for r in first)
    n_failed = sum(r.status == "failed" for r in first)
    st.run_doe("lhs", 20)  # same seed: successes come from the cache, failures are retried
    assert sum(r.status == "cached" for r in st.records) == n_ok
    assert len(calls) == 20 + n_failed
    res = st.run_nsga2(pop_size=10, generations=5)
    s = st.summary()
    assert s["evaluations"] <= 30
    assert all(r.verified for r in st.records)
    assert s["feasible"] > 0 and s["best_balance_id"] in s["pareto_ids"]
    for rid in s["pareto_ids"]:
        assert st.records[rid].outputs["stress"] <= 250
    st.cancel_event.set()
    before = len(calls)
    st.run_doe("lhs", 5, seed=99)
    assert len(calls) == before  # cancelled: nothing new evaluated
    assert res.evaluations >= 10
