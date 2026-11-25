"""Tests for ScoringModel's reference point scalarization in both optimization directions."""

from ortools.linear_solver import pywraplp
import pytest

from paretochat.domain.problem import (
    AlgorithmInfo,
    ObjectiveInfo,
    ObjectiveSense,
    ProblemInfo,
    ScalarizationKind,
)
from paretochat.domain.scoring import (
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
