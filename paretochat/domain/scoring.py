"""Base class for scoring functions."""

from collections import defaultdict
from enum import Enum
import logging
import math
from typing import Callable, List, Optional

from ortools.linear_solver import pywraplp
from pydantic import BaseModel, Field

from paretochat.domain.problem import AlgorithmInfo, ObjectiveSense, ProblemInfo, ScalarizationKind, Solution
from paretochat.domain.scaling import ScalingFunction

_logger = logging.getLogger(__name__)


class ObjectiveParameterKind(str, Enum):
    """The kind of objective parameter."""

    WEIGHT = "WEIGHT"
    PRIORITY = "PRIORITY"
    TARGET = "TARGET"


class ObjectiveParameter(BaseModel):
    """A parameter and its value associated with an objective."""

    objective_name: str = Field(description="The name of the objective.")
    kind: ObjectiveParameterKind = Field(description="The kind of the objective parameter.")
    value: float = Field(
        description=(
            "The numeric value of the objective parameter. For PRIORITY, objectives are optimized in decreasing "
            "order of this value: the objective with the highest value is the most important and is optimized "
            "first, and objectives with equal values form one level. Objectives without a PRIORITY have the lowest "
            "priority."
        ),
    )


class ObjectiveBound(BaseModel):
    """A bound for an objective."""

    objective_name: str = Field(description="The name of the objective.")
    min_value: Optional[float] = Field(default=None, description="The minimum bound value.")
    max_value: Optional[float] = Field(default=None, description="The maximum bound value.")


class ObjectiveScalarization(BaseModel):
    """A class representing the extracted scalarization from user new solution request."""

    kind: ScalarizationKind = Field(
        default=ScalarizationKind.WEIGHTED_SUM,
        description="The kind of the scalarization. E.g., LEXICOGRAPHIC, WEIGHTED_SUM, REFERENCE_POINT.",
    )

    parameters: list[ObjectiveParameter] = Field(
        default_factory=list,
        description="List of objective parameters and their values.",
    )

    bounds: list[ObjectiveBound] = Field(
        default_factory=list,
        description="List of bounds for each objective, if any.",
    )

    def get_params_dict(self) -> dict[str, dict[str, float]]:
        """Convert parameters to the dict format used internally."""
        return {
            "weights": {p.objective_name: p.value for p in self.parameters if p.kind == ObjectiveParameterKind.WEIGHT},
            "priorities": {
                p.objective_name: int(p.value) for p in self.parameters if p.kind == ObjectiveParameterKind.PRIORITY
            },
            "reference_point": {
                p.objective_name: p.value for p in self.parameters if p.kind == ObjectiveParameterKind.TARGET
            },
        }

    def get_priority_levels(self, objective_names: list[str]) -> list[list[str]]:
        """Group the objectives into priority levels, from the most to the least important.

        Priorities are optimized in decreasing order of their values: the objectives with the highest PRIORITY value
        form the first level. Objectives with the same value share a level. Objectives without a PRIORITY form the
        last level. Priorities of names that are not in objective_names are ignored.
        """
        priorities = self.get_params_dict()["priorities"]
        by_priority: dict[int, list[str]] = defaultdict(list)
        unspecified = []
        for name in objective_names:
            if name in priorities:
                by_priority[priorities[name]].append(name)
            else:
                unspecified.append(name)
        levels = [by_priority[p] for p in sorted(by_priority, reverse=True)]
        if unspecified:
            levels.append(unspecified)
        return levels

    def get_bounds_dict(self) -> dict[str, tuple[float | None, float | None]]:
        """Convert bounds list to dict format."""
        return {b.objective_name: (b.min_value, b.max_value) for b in self.bounds}

    def is_lexicographic(self) -> bool:
        """Check if the scalarization is lexicographic."""
        return self.kind == ScalarizationKind.LEXICOGRAPHIC


class ScoringFunction:
    """Implement the scoring function to score a solution."""

    def __init__(
        self,
        problem_info: ProblemInfo,
        algorithm_info: AlgorithmInfo,
        scalarization: Optional[ObjectiveScalarization] = None,
        scaling_function: Optional[ScalingFunction] = None,
    ) -> None:
        """Initialize the scoring function."""
        self._problem_info = problem_info
        self._algorithm_info = algorithm_info
        self._scalarization = scalarization
        self._scaling_function = scaling_function

    def _scale_objective_values(self, objective_values: dict[str, float]) -> dict[str, float]:
        """Scale the objective values into the same range."""
        if self._scaling_function is None:
            return objective_values
        return self._scaling_function.transform(objective_values)

    def _get_weights(self) -> dict[str, float]:
        """Get the weights for each objective based on the scalarization parameters."""
        weights = self._scalarization.get_params_dict().get("weights", {})
        for obj in self._problem_info.objectives:
            w = weights.get(obj.name, 1.0)
            if obj.sense != self._algorithm_info.optimization_direction:
                w = -1 * w
            weights[obj.name] = w
        return weights

    def _apply_weighted_sum(self, objective_values: dict[str, float]) -> float:
        """Apply the weighted sum scalarization."""
        weights = self._get_weights()
        return sum(weights[o] * v for o, v in objective_values.items())

    def _apply_lexicographic(self, objective_values: dict[str, float]) -> float:
        """Apply the lexicographic scalarization."""
        weights = self._get_weights()
        # Most important level first; objectives without a priority come last. The objectives of one level share
        # the same multiplier, so their order does not matter.
        levels = self._scalarization.get_priority_levels(list(objective_values))
        return sum(
            math.pow(10, -1 * i) * sum(weights[o] * objective_values[o] for o in level)
            for i, level in enumerate(levels)
        )

    def _apply_vectorized_lexicographic(self, objective_values: dict[str, float]) -> List[float]:
        """Apply the lexicographic scalarization and return a vector of scores for each objective."""
        weights = self._get_weights()
        # One score per priority level, from the most to the least important.
        levels = self._scalarization.get_priority_levels(list(objective_values))
        return [sum(weights[o] * objective_values[o] for o in level) for level in levels]

    def _apply_reference_point(self, objective_values: dict[str, float]) -> float:
        """Apply the reference point scalarization."""
        reference_point = self._scalarization.get_params_dict().get("reference_point", {})
        reference_point = self._scale_objective_values(reference_point)
        weights = self._get_weights()
        # calculate the max difference between the objective values and the reference point, weighted by the weights
        obj_name_to_obj = {obj.name: obj for obj in self._problem_info.objectives}
        distance = 0.0
        if self._algorithm_info.optimization_direction == ObjectiveSense.MAXIMIZE:
            signed_obj_values = {
                o: v if obj_name_to_obj[o].sense == ObjectiveSense.MAXIMIZE else -v for o, v in objective_values.items()
            }
            distance = max(weights[o] * (reference_point.get(o, 0) - v) for o, v in signed_obj_values.items())
            distance = -distance
        else:
            signed_obj_values = {
                o: v if obj_name_to_obj[o].sense == ObjectiveSense.MINIMIZE else -v for o, v in objective_values.items()
            }
            distance = max(weights[o] * (v - reference_point.get(o, 0)) for o, v in signed_obj_values.items())
        # to prevent weekly nondominated solutions from having the same score, we can add a small-weighed sum of the objective values as a tie-breaker
        for o, v in objective_values.items():
            if obj_name_to_obj[o].sense == self._algorithm_info.optimization_direction:
                distance += 1e-4 * v
            else:
                distance -= 1e-4 * v

        return distance

    def score(
        self,
        scalarization: Optional[ObjectiveScalarization] = None,
        objective_values: dict[str, float] = None,
    ) -> float | List[float]:
        """Score the objective values."""
        # set the scalarization
        if scalarization is not None:
            self._scalarization = scalarization

        if self._scalarization is None:
            raise ValueError("Scalarization is not set for scoring function.")

        # scale the objective values
        objective_values = self._scale_objective_values(objective_values)

        if self._scalarization.kind == ScalarizationKind.LEXICOGRAPHIC:
            if ScalarizationKind.LEXICOGRAPHIC in self._algorithm_info.supported_scalarizations:
                return self._apply_vectorized_lexicographic(objective_values)
            else:
                return self._apply_lexicographic(objective_values)
        elif self._scalarization.kind == ScalarizationKind.WEIGHTED_SUM:
            return self._apply_weighted_sum(objective_values)
        elif self._scalarization.kind == ScalarizationKind.REFERENCE_POINT:
            return self._apply_reference_point(objective_values)
        else:
            raise ValueError(f"Invalid scalarization kind: {self._scalarization.kind}")


class ScoringModel:
    """A class responsible for updating the mathematical model with the scalarization constraints and objective.

    The bounds that the objective variables have when the ScoringModel is created are kept as static restrictions of
    the problem: scalarization bounds only ever tighten them, and they are restored before each update.
    """

    # Relative slack on lexicographic cuts, so that floating-point noise cannot make the next level infeasible.
    LEX_CUT_TOLERANCE = 1e-6

    def __init__(
        self,
        problem_info: ProblemInfo,
        algorithm_info: AlgorithmInfo,
        math_model: pywraplp.Solver,
        objective_vars: dict[str, pywraplp.Variable],
    ) -> None:
        self._problem_info = problem_info
        self._algorithm_info = algorithm_info
        self._math_model = math_model
        self._objective_vars = objective_vars
        self._static_bounds = {name: (var.lb(), var.ub()) for name, var in objective_vars.items()}
        self._distance_var: Optional[pywraplp.Variable] = None
        self._ref_point_constraints = {}
        self._lex_opt_constraints = []

    def _reset_model(self, keep_lex_constraints=False):
        """Reset the model to its initial state (clearing out previously added additional vars and constraints)."""
        # clear the objective
        self._math_model.Objective().Clear()

        # clear reference point constraints
        for constr in self._ref_point_constraints.values():
            constr.Clear()
            constr.SetBounds(float("-inf"), float("inf"))
        self._ref_point_constraints = {}

        # clear lexicographic optimization constraints
        if not keep_lex_constraints:
            for constr in self._lex_opt_constraints:
                constr.Clear()
                constr.SetBounds(float("-inf"), float("inf"))
            self._lex_opt_constraints = []

        # restore the static bounds the objective variables had when this ScoringModel was created
        for name, obj_var in self._objective_vars.items():
            obj_var.SetBounds(*self._static_bounds[name])

    def _update_objective_bounds(self, objective_scalarization: ObjectiveScalarization):
        """Update the bounds of the objective variables based on the scalarization parameters."""
        bounds = objective_scalarization.get_bounds_dict()
        for obj_name, obj_var in self._objective_vars.items():
            current_lb = obj_var.lb()
            current_ub = obj_var.ub()
            new_lb, new_ub = bounds.get(obj_name, (None, None))
            if new_lb is not None and current_lb < new_lb:
                obj_var.SetLb(new_lb)
            if new_ub is not None and current_ub > new_ub:
                obj_var.SetUb(new_ub)

    def _get_weights(self, objective_scalarization: ObjectiveScalarization) -> dict[str, float]:
        """Get the weights for each objective based on the scalarization parameters."""
        weights = objective_scalarization.get_params_dict().get("weights", {})
        for obj in self._problem_info.objectives:
            w = weights.get(obj.name, 1.0)
            if obj.sense != self._algorithm_info.optimization_direction:
                w = -1 * w
            weights[obj.name] = w
        return weights

    def _update_for_weighted_sum(self, objective_scalarization: ObjectiveScalarization):
        """Update the model for weighted sum scalarization."""
        self._reset_model()
        weights = self._get_weights(objective_scalarization)

        obj_expr = self._math_model.Sum(
            weights[obj_name] * obj_var for obj_name, obj_var in self._objective_vars.items()
        )

        if self._algorithm_info.optimization_direction == ObjectiveSense.MAXIMIZE:
            self._math_model.Maximize(obj_expr)
        else:
            self._math_model.Minimize(obj_expr)

        self._update_objective_bounds(objective_scalarization)

    def _update_for_reference_point(self, objective_scalarization: ObjectiveScalarization):
        """Update the model for reference point scalarization."""
        self._reset_model()
        weights = self._get_weights(objective_scalarization)
        reference_point = objective_scalarization.get_params_dict().get("reference_point", {})
        # Create the distance variable once and reuse it, instead of adding a new variable on every update.
        if self._distance_var is None:
            self._distance_var = self._math_model.NumVar(float("-inf"), float("inf"), "paretochat_var_distance")
        d = self._distance_var
        for obj in self._problem_info.objectives:
            w = weights[obj.name]
            r = reference_point.get(obj.name, 0.0)
            z = self._objective_vars[obj.name]
            constr_name = f"paretochat_constr_ref_point_{obj.name}"
            # Weights are already signed so that "larger is better" when maximizing and "smaller is better" when
            # minimizing. The distance to penalize is the shortfall w.r.t. the target in that direction.
            if self._algorithm_info.optimization_direction == ObjectiveSense.MAXIMIZE:
                shortfall = w * (r - z)
            else:
                shortfall = w * (z - r)
            constr = self._math_model.Add(d >= shortfall, constr_name)
            self._ref_point_constraints[constr_name] = constr
        self._math_model.Minimize(d)

        self._update_objective_bounds(objective_scalarization)

    def _update_for_lexicographic(
        self,
        objective_scalarization: ObjectiveScalarization,
        current_level_objectives: Optional[List[str]] = None,
        previous_level_objectives: Optional[List[str]] = None,
        previous_solution: Optional[Solution] = None,
    ):
        """Update the model for lexicographic scalarization."""
        if previous_level_objectives is not None:
            self._reset_model(keep_lex_constraints=True)
        else:
            self._reset_model()

        if current_level_objectives is None:
            raise ValueError("Current level objectives must be provided for lexicographic scalarization.")
        if previous_level_objectives is None and previous_solution is not None:
            raise ValueError("Previous level objectives must be provided for lexicographic scalarization.")
        if previous_solution is None and previous_level_objectives is not None:
            raise ValueError("Previous solution must be provided for lexicographic scalarization.")

        weights = self._get_weights(objective_scalarization)

        obj_expr = self._math_model.Sum(
            weights[obj_name] * self._objective_vars[obj_name] for obj_name in current_level_objectives
        )
        if self._algorithm_info.optimization_direction == ObjectiveSense.MAXIMIZE:
            self._math_model.Maximize(obj_expr)
        else:
            self._math_model.Minimize(obj_expr)

        if previous_level_objectives is not None and previous_solution is not None:
            constr_name = f"paretochat_constr_lex_{'_'.join(previous_level_objectives)}"
            constr_expr = self._math_model.Sum(
                weights[obj_name] * self._objective_vars[obj_name] for obj_name in previous_level_objectives
            )
            obj_val = sum(
                weights[obj_name] * previous_solution.objective_values[obj_name]
                for obj_name in previous_level_objectives
            )
            slack = self.LEX_CUT_TOLERANCE * max(1.0, abs(obj_val))
            if self._algorithm_info.optimization_direction == ObjectiveSense.MAXIMIZE:
                lex_constr = self._math_model.Add(constr_expr >= obj_val - slack, constr_name)
            else:
                lex_constr = self._math_model.Add(constr_expr <= obj_val + slack, constr_name)
            self._lex_opt_constraints.append(lex_constr)

        self._update_objective_bounds(objective_scalarization)

    def update_model(
        self,
        objective_scalarization: ObjectiveScalarization,
        current_level_objectives: Optional[List[str]] = None,
        previous_level_objectives: Optional[List[str]] = None,
        previous_solution: Optional[Solution] = None,
    ) -> pywraplp.Solver:
        """Updates the given mathematical model to incorporate the scalarization."""

        if objective_scalarization.kind == ScalarizationKind.WEIGHTED_SUM:
            self._update_for_weighted_sum(objective_scalarization)

        elif objective_scalarization.kind == ScalarizationKind.REFERENCE_POINT:
            self._update_for_reference_point(objective_scalarization)

        elif objective_scalarization.kind == ScalarizationKind.LEXICOGRAPHIC:
            self._update_for_lexicographic(
                objective_scalarization,
                current_level_objectives=current_level_objectives,
                previous_level_objectives=previous_level_objectives,
                previous_solution=previous_solution,
            )

        else:
            raise ValueError(f"Unsupported scalarization kind: {objective_scalarization.kind}")

        return self._math_model

    def _solve_once(self) -> Optional[Solution]:
        """Solve the model in its current state and read the objective values from the objective variables."""
        status = self._math_model.Solve()
        if status not in (pywraplp.Solver.OPTIMAL, pywraplp.Solver.FEASIBLE):
            _logger.warning("No solution found: solver status %s", status)
            return None
        return Solution(
            objective_values={name: var.solution_value() for name, var in self._objective_vars.items()},
        )

    def solve(self, objective_scalarization: ObjectiveScalarization) -> Optional[Solution]:
        """Apply the scalarization to the model, solve it and return the solution.

        This is the one call an OR-Tools based Algorithm needs in its run(): it handles all scalarization kinds,
        including the level-by-level solving of lexicographic scalarizations.

        The objective values are read from the objective variables, so they carry the solver's numerical tolerance.
        If you need exact values (e.g. integer sums), recompute them from your decision variables and use
        update_model() or solve_lexicographic() with your own solve function instead.

        Returns:
            The solution, or None if the model is infeasible or the solver found no solution.
        """
        if objective_scalarization.kind == ScalarizationKind.LEXICOGRAPHIC:
            return self.solve_lexicographic(objective_scalarization)
        self.update_model(objective_scalarization)
        return self._solve_once()

    def solve_lexicographic(
        self,
        objective_scalarization: ObjectiveScalarization,
        solve: Optional[Callable[[], Optional[Solution]]] = None,
    ) -> Optional[Solution]:
        """Solve a lexicographic scalarization level by level.

        Priority levels are processed in decreasing order of their priority value (the highest value is the most
        important and is solved first). Objectives without a priority form the last level. After each level the achieved value is fixed as a cut for the
        following levels.

        Args:
            objective_scalarization: A LEXICOGRAPHIC scalarization with at least one PRIORITY parameter.
            solve: Solves the current state of the model and returns the solution, or None if it is infeasible.
                Defaults to solving the model and reading the objective variables.

        Returns:
            The solution of the last level, or None if any level was infeasible.
        """
        solve = solve if solve is not None else self._solve_once
        if not objective_scalarization.get_params_dict()["priorities"]:
            raise ValueError(
                "Lexicographic scalarization requires 'priorities' parameter mapping objective names to their priority levels."
            )
        levels = objective_scalarization.get_priority_levels([obj.name for obj in self._problem_info.objectives])

        previous_solution: Optional[Solution] = None
        previous_objectives: Optional[List[str]] = None
        for current_objectives in levels:
            self.update_model(
                objective_scalarization,
                current_level_objectives=current_objectives,
                previous_level_objectives=previous_objectives,
                previous_solution=previous_solution,
            )
            previous_solution = solve()
            if previous_solution is None:
                return None
            previous_objectives = current_objectives
        return previous_solution
