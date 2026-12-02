"""Validation of the LLM-produced scalarization against the problem and the algorithm's capabilities."""

import math

from paretochat.domain.problem import DomainInfo, ScalarizationKind
from paretochat.domain.scoring import ObjectiveParameterKind, ObjectiveScalarization


class InvalidScalarizationError(Exception):
    """Raised when no valid scalarization could be obtained for a request."""

    def __init__(self, problems: list[str]) -> None:
        self.problems = problems
        super().__init__("Invalid scalarization: " + "; ".join(problems))


def validate_scalarization(scalarization: ObjectiveScalarization, domain_info: DomainInfo) -> list[str]:
    """Check a scalarization against the problem and the algorithm's capabilities.

    The messages are written so that they can be sent back to the LLM to repair its output, and shown to a
    developer integrating a new algorithm.

    Returns:
        A list of problems; empty if the scalarization is valid.
    """
    problems: list[str] = []
    objective_names = {o.name for o in domain_info.problem.objectives}
    known = ", ".join(sorted(objective_names))
    algorithm = domain_info.algorithm

    if scalarization.kind not in algorithm.supported_scalarizations:
        supported = ", ".join(k.value for k in algorithm.supported_scalarizations)
        problems.append(f"The scalarization kind {scalarization.kind.value} is not supported. Use one of: {supported}.")

    unknown: set[str] = set()
    seen_parameters: set[tuple[str, ObjectiveParameterKind]] = set()
    known_parameter_kinds: set[ObjectiveParameterKind] = set()
    for parameter in scalarization.parameters:
        name, kind, value = parameter.objective_name, parameter.kind, parameter.value
        if name not in objective_names:
            unknown.add(name)
            continue
        if (name, kind) in seen_parameters:
            problems.append(f"The objective '{name}' has more than one {kind.value} parameter. Give exactly one.")
            continue
        seen_parameters.add((name, kind))
        known_parameter_kinds.add(kind)
        if not math.isfinite(value):
            problems.append(f"The {kind.value} of '{name}' must be a finite number.")
        elif kind == ObjectiveParameterKind.WEIGHT and value <= 0:
            problems.append(f"The WEIGHT of '{name}' must be strictly positive, got {value}.")
        elif kind == ObjectiveParameterKind.PRIORITY and not float(value).is_integer():
            problems.append(f"The PRIORITY of '{name}' must be an integer, got {value}.")

    if scalarization.bounds and not algorithm.supports_obj_bounds:
        problems.append("The algorithm does not support objective bounds. Leave the bounds empty.")
    seen_bounds: set[str] = set()
    for bound in scalarization.bounds:
        name = bound.objective_name
        if name not in objective_names:
            unknown.add(name)
            continue
        if name in seen_bounds:
            problems.append(f"The objective '{name}' has more than one bound entry. Give exactly one.")
            continue
        seen_bounds.add(name)
        values = [v for v in (bound.min_value, bound.max_value) if v is not None]
        if not all(math.isfinite(v) for v in values):
            problems.append(f"The bounds of '{name}' must be finite numbers.")
        elif bound.min_value is not None and bound.max_value is not None and bound.min_value > bound.max_value:
            problems.append(
                f"The bounds of '{name}' are contradictory: min_value {bound.min_value} > max_value {bound.max_value}."
            )

    if unknown:
        problems.append(
            f"Unknown objective name(s): {', '.join(sorted(unknown))}. Use exactly these objective names: {known}."
        )

    if (
        scalarization.kind == ScalarizationKind.LEXICOGRAPHIC
        and ObjectiveParameterKind.PRIORITY not in known_parameter_kinds
    ):
        problems.append("A LEXICOGRAPHIC scalarization needs a PRIORITY parameter for at least one objective.")
    if (
        scalarization.kind == ScalarizationKind.REFERENCE_POINT
        and ObjectiveParameterKind.TARGET not in known_parameter_kinds
    ):
        problems.append("A REFERENCE_POINT scalarization needs a TARGET parameter for at least one objective.")

    return problems
