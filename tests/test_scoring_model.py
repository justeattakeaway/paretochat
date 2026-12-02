"""Tests for ScoringModel's reference point scalarization in both optimization directions."""

from ortools.linear_solver import pywraplp
import pytest

from paretochat.domain.problem import (
    AlgorithmInfo,
    ObjectiveInfo,
    ObjectiveSense,
    ProblemInfo,
    ScalarizationKind,
    Solution,
)
from paretochat.domain.scoring import (
    ObjectiveBound,
    ObjectiveParameter,
    ObjectiveParameterKind,
    ObjectiveScalarization,
    ScoringModel,
)

MIN, MAX = ObjectiveSense.MINIMIZE, ObjectiveSense.MAXIMIZE


def _solve_reference_point(direction, senses, target, constraints):
    """Build a tiny LP with objective variables a, b, apply the reference point, and return the solution."""
    problem_info = ProblemInfo(
        description="test",
        objectives=[ObjectiveInfo(name=n, description=n, sense=s) for n, s in zip("ab", senses, strict=True)],
    )
    algorithm_info = AlgorithmInfo(
        name="t", description="t", optimization_direction=direction, supports_obj_bounds=True
    )
    solver = pywraplp.Solver.CreateSolver("GLOP")
    z = {n: solver.NumVar(float("-inf"), float("inf"), n) for n in "ab"}
    # Static restrictions are constraints: ScoringModel resets the bounds of the objective variables.
    for n in "ab":
        solver.Add(z[n] >= 0)
        solver.Add(z[n] <= 10)
    constraints(solver, z)
    scalarization = ObjectiveScalarization(
        kind=ScalarizationKind.REFERENCE_POINT,
        parameters=[
            ObjectiveParameter(objective_name=n, kind=ObjectiveParameterKind.TARGET, value=v)
            for n, v in zip("ab", target, strict=True)
        ],
    )
    ScoringModel(problem_info, algorithm_info, solver, z).update_model(scalarization)
    assert solver.Solve() == pywraplp.Solver.OPTIMAL
    return {n: z[n].solution_value() for n in "ab"}


def test_reference_point_minimization_moves_towards_target():
    # Both minimized; only points with a + b >= 10 are feasible. Target (2, 2) is unreachable; the balanced point wins.
    result = _solve_reference_point(MIN, (MIN, MIN), (2, 2), lambda s, z: s.Add(z["a"] + z["b"] >= 10))
    assert result["a"] == pytest.approx(5.0)
    assert result["b"] == pytest.approx(5.0)


def test_reference_point_maximization_moves_towards_target():
    # Both maximized; only points with a + b <= 10 are feasible. Target (8, 8) is unreachable; the balanced point wins.
    result = _solve_reference_point(MAX, (MAX, MAX), (8, 8), lambda s, z: s.Add(z["a"] + z["b"] <= 10))
    assert result["a"] == pytest.approx(5.0)
    assert result["b"] == pytest.approx(5.0)


@pytest.mark.parametrize("direction", [MIN, MAX])
def test_reference_point_mixed_senses_meets_reachable_target(direction):
    # a is minimized and b is maximized, regardless of the solver direction. The target (2, 8) is reachable.
    result = _solve_reference_point(direction, (MIN, MAX), (2, 8), lambda s, z: None)
    assert result["a"] <= 2 + 1e-6
    assert result["b"] >= 8 - 1e-6


# --- static bounds, variable reuse and lexicographic solving ---


def _make_model(direction=MIN, a_bounds=(0.0, 10.0)):
    problem_info = ProblemInfo(
        description="test",
        objectives=[ObjectiveInfo(name=n, description=n, sense=direction) for n in "ab"],
    )
    algorithm_info = AlgorithmInfo(
        name="t", description="t", optimization_direction=direction, supports_obj_bounds=True
    )
    solver = pywraplp.Solver.CreateSolver("GLOP")
    z = {"a": solver.NumVar(*a_bounds, "a"), "b": solver.NumVar(0.0, 10.0, "b")}
    solver.Add(z["a"] + z["b"] >= 10)
    return solver, z, ScoringModel(problem_info, algorithm_info, solver, z)


def _solve(solver, z):
    if solver.Solve() != pywraplp.Solver.OPTIMAL:
        return None
    return Solution(objective_values={n: z[n].solution_value() for n in z})


def _lex(priorities):
    return ObjectiveScalarization(
        kind=ScalarizationKind.LEXICOGRAPHIC,
        parameters=[
            ObjectiveParameter(objective_name=n, kind=ObjectiveParameterKind.PRIORITY, value=p)
            for n, p in priorities.items()
        ],
    )


def test_update_model_keeps_static_variable_bounds():
    solver, z, model = _make_model(a_bounds=(2.0, 10.0))
    bounded = ObjectiveScalarization(
        kind=ScalarizationKind.WEIGHTED_SUM,
        bounds=[ObjectiveBound(objective_name="a", min_value=4.0, max_value=6.0)],
    )
    model.update_model(bounded)
    assert (z["a"].lb(), z["a"].ub()) == (4.0, 6.0)

    # The next update starts from the static bounds again, not from the previous scalarization or from +-inf.
    model.update_model(ObjectiveScalarization(kind=ScalarizationKind.WEIGHTED_SUM))
    assert (z["a"].lb(), z["a"].ub()) == (2.0, 10.0)


def test_reference_point_reuses_distance_variable():
    solver, z, model = _make_model()
    scalarization = ObjectiveScalarization(
        kind=ScalarizationKind.REFERENCE_POINT,
        parameters=[ObjectiveParameter(objective_name=n, kind=ObjectiveParameterKind.TARGET, value=2.0) for n in "ab"],
    )
    model.update_model(scalarization)
    num_variables = solver.NumVariables()
    for _ in range(3):
        model.update_model(scalarization)
    assert solver.NumVariables() == num_variables


# The cut slack (LEX_CUT_TOLERANCE) lets an earlier level give up ~1e-6, hence the loose tolerance.
def test_solve_lexicographic_respects_priority_order():
    solver, z, model = _make_model()
    first_a = model.solve_lexicographic(_lex({"a": 2, "b": 1}), lambda: _solve(solver, z))
    assert first_a.objective_values["a"] == pytest.approx(0.0, abs=1e-4)
    assert first_a.objective_values["b"] == pytest.approx(10.0, abs=1e-4)

    first_b = model.solve_lexicographic(_lex({"a": 1, "b": 2}), lambda: _solve(solver, z))
    assert first_b.objective_values["a"] == pytest.approx(10.0, abs=1e-4)
    assert first_b.objective_values["b"] == pytest.approx(0.0, abs=1e-4)


def test_solve_lexicographic_higher_value_is_optimized_first_for_any_numbers():
    solver, z, model = _make_model()
    # Only the order of the values matters, not their size or sign.
    result = model.solve_lexicographic(_lex({"a": -5, "b": 10}), lambda: _solve(solver, z))
    assert result.objective_values["b"] == pytest.approx(0.0, abs=1e-4)
    assert result.objective_values["a"] == pytest.approx(10.0, abs=1e-4)


def test_solve_lexicographic_unspecified_objective_is_least_important():
    solver, z, model = _make_model()
    # A negative priority is still more important than no priority at all.
    result = model.solve_lexicographic(_lex({"b": -5}), lambda: _solve(solver, z))
    assert result.objective_values["b"] == pytest.approx(0.0, abs=1e-4)
    assert result.objective_values["a"] == pytest.approx(10.0, abs=1e-4)


def test_solve_lexicographic_requires_priorities():
    solver, z, model = _make_model()
    with pytest.raises(ValueError, match="priorities"):
        model.solve_lexicographic(_lex({}), lambda: _solve(solver, z))


def test_solve_lexicographic_returns_none_when_a_level_is_infeasible():
    solver, z, model = _make_model()
    assert model.solve_lexicographic(_lex({"a": 2, "b": 1}), lambda: None) is None


def test_lexicographic_cut_tolerates_floating_point_noise():
    solver, z, model = _make_model()
    # The previous level reported a value a hair below what is actually achievable (a >= 3).
    solver.Add(z["a"] >= 3)
    previous = Solution(objective_values={"a": 3.0 - 1e-9, "b": 7.0})
    model.update_model(
        _lex({"a": 2, "b": 1}),
        current_level_objectives=["b"],
        previous_level_objectives=["a"],
        previous_solution=previous,
    )
    assert _solve(solver, z) is not None


def test_solve_applies_weighted_sum_and_reads_objective_values():
    solver, z, model = _make_model()
    heavy_a = ObjectiveScalarization(
        kind=ScalarizationKind.WEIGHTED_SUM,
        parameters=[
            ObjectiveParameter(objective_name="a", kind=ObjectiveParameterKind.WEIGHT, value=10.0),
            ObjectiveParameter(objective_name="b", kind=ObjectiveParameterKind.WEIGHT, value=1.0),
        ],
    )
    result = model.solve(heavy_a)
    assert result.objective_values == pytest.approx({"a": 0.0, "b": 10.0}, abs=1e-4)


def test_solve_dispatches_lexicographic_and_reference_point():
    solver, z, model = _make_model()
    lex = model.solve(_lex({"b": 2, "a": 1}))
    assert lex.objective_values == pytest.approx({"a": 10.0, "b": 0.0}, abs=1e-4)

    ref = model.solve(
        ObjectiveScalarization(
            kind=ScalarizationKind.REFERENCE_POINT,
            parameters=[
                ObjectiveParameter(objective_name=n, kind=ObjectiveParameterKind.TARGET, value=2.0) for n in "ab"
            ],
        )
    )
    assert ref.objective_values == pytest.approx({"a": 5.0, "b": 5.0}, abs=1e-4)


def test_solve_returns_none_when_infeasible():
    solver, z, model = _make_model()
    infeasible = ObjectiveScalarization(
        kind=ScalarizationKind.WEIGHTED_SUM,
        bounds=[ObjectiveBound(objective_name="a", max_value=1.0), ObjectiveBound(objective_name="b", max_value=1.0)],
    )
    assert model.solve(infeasible) is None


def test_get_priority_levels_orders_by_decreasing_value():
    scalarization = _lex({"a": 1, "b": 3, "c": 3, "ghost": 9})
    # Highest value first, equal values share a level, unspecified last, unknown names ignored.
    assert scalarization.get_priority_levels(["a", "b", "c", "d"]) == [["b", "c"], ["a"], ["d"]]
    assert _lex({}).get_priority_levels(["a", "b"]) == [["a", "b"]]
