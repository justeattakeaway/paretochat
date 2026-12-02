"""Tests for validating the LLM-produced scalarization and for the expert's repair flow."""

from langchain_core.messages import AIMessage
import pytest

from paretochat.domain import graph
from paretochat.domain.agents.command_processor import UserCommand, UserCommandKind
from paretochat.domain.agents.mcdm_expert import McdmExpertAgent, _template
from paretochat.domain.problem import AlgorithmInfo, DomainInfo, ObjectiveSense, ScalarizationKind
from paretochat.domain.scoring import (
    ObjectiveBound,
    ObjectiveParameter,
    ObjectiveParameterKind,
    ObjectiveScalarization,
)
from paretochat.domain.validation import InvalidScalarizationError, validate_scalarization

WEIGHT, PRIORITY, TARGET = (
    ObjectiveParameterKind.WEIGHT,
    ObjectiveParameterKind.PRIORITY,
    ObjectiveParameterKind.TARGET,
)


def _param(name, kind, value):
    return ObjectiveParameter(objective_name=name, kind=kind, value=value)


def _scalarization(kind=ScalarizationKind.WEIGHTED_SUM, parameters=(), bounds=()):
    return ObjectiveScalarization(kind=kind, parameters=list(parameters), bounds=list(bounds))


@pytest.fixture
def domain_info(two_obj_problem_info, maximize_algorithm_info):
    return DomainInfo(problem=two_obj_problem_info, algorithm=maximize_algorithm_info)


def _domain_info_with(problem_info, **algorithm_overrides):
    algorithm = AlgorithmInfo(
        name="limited",
        description="Limited algorithm",
        optimization_direction=ObjectiveSense.MAXIMIZE,
        **{"supports_obj_bounds": True, **algorithm_overrides},
    )
    return DomainInfo(problem=problem_info, algorithm=algorithm)


# --- validate_scalarization ---


def test_valid_scalarizations_have_no_problems(domain_info):
    assert validate_scalarization(_scalarization(), domain_info) == []
    weighted = _scalarization(
        parameters=[_param("profit", WEIGHT, 2.0), _param("cost", WEIGHT, 1.0)],
        bounds=[ObjectiveBound(objective_name="cost", max_value=10.0)],
    )
    assert validate_scalarization(weighted, domain_info) == []
    lex = _scalarization(ScalarizationKind.LEXICOGRAPHIC, [_param("profit", PRIORITY, 2), _param("cost", PRIORITY, 1)])
    assert validate_scalarization(lex, domain_info) == []
    ref = _scalarization(ScalarizationKind.REFERENCE_POINT, [_param("profit", TARGET, 50.0)])
    assert validate_scalarization(ref, domain_info) == []


def test_unsupported_kind_is_reported(two_obj_problem_info):
    info = _domain_info_with(two_obj_problem_info, supported_scalarizations=[ScalarizationKind.WEIGHTED_SUM])
    problems = validate_scalarization(
        _scalarization(ScalarizationKind.REFERENCE_POINT, [_param("cost", TARGET, 1)]), info
    )
    assert len(problems) == 1
    assert "REFERENCE_POINT is not supported" in problems[0]
    assert "WEIGHTED_SUM" in problems[0]


def test_bounds_are_reported_when_not_supported(two_obj_problem_info):
    info = _domain_info_with(two_obj_problem_info, supports_obj_bounds=False)
    s = _scalarization(bounds=[ObjectiveBound(objective_name="cost", max_value=10.0)])
    assert validate_scalarization(s, info) == [
        "The algorithm does not support objective bounds. Leave the bounds empty."
    ]


def test_unknown_objective_names_are_reported_once_with_the_valid_names(domain_info):
    s = _scalarization(
        parameters=[_param("price", WEIGHT, 1.0), _param("price", PRIORITY, 1)],
        bounds=[ObjectiveBound(objective_name="speed", min_value=1.0)],
    )
    problems = validate_scalarization(s, domain_info)
    assert len(problems) == 1
    assert "price, speed" in problems[0]
    assert "cost, profit" in problems[0]


@pytest.mark.parametrize("weight", [0.0, -1.0, float("inf"), float("nan")])
def test_invalid_weights_are_reported(domain_info, weight):
    problems = validate_scalarization(_scalarization(parameters=[_param("profit", WEIGHT, weight)]), domain_info)
    assert len(problems) == 1
    assert "profit" in problems[0]


def test_non_integer_priority_is_reported(domain_info):
    s = _scalarization(ScalarizationKind.LEXICOGRAPHIC, [_param("profit", PRIORITY, 1.5)])
    problems = validate_scalarization(s, domain_info)
    assert len(problems) == 1
    assert "integer" in problems[0]


def test_contradictory_and_non_finite_bounds_are_reported(domain_info):
    contradictory = _scalarization(bounds=[ObjectiveBound(objective_name="cost", min_value=5.0, max_value=1.0)])
    assert "contradictory" in validate_scalarization(contradictory, domain_info)[0]
    infinite = _scalarization(bounds=[ObjectiveBound(objective_name="cost", max_value=float("inf"))])
    assert "finite" in validate_scalarization(infinite, domain_info)[0]


def test_duplicate_parameters_and_bounds_are_reported(domain_info):
    s = _scalarization(
        parameters=[_param("profit", WEIGHT, 1.0), _param("profit", WEIGHT, 2.0)],
        bounds=[
            ObjectiveBound(objective_name="cost", max_value=1.0),
            ObjectiveBound(objective_name="cost", max_value=2.0),
        ],
    )
    assert len(validate_scalarization(s, domain_info)) == 2


def test_kind_specific_parameters_are_required(domain_info):
    lex = _scalarization(ScalarizationKind.LEXICOGRAPHIC, [_param("profit", WEIGHT, 1.0)])
    assert "PRIORITY" in validate_scalarization(lex, domain_info)[0]
    ref = _scalarization(ScalarizationKind.REFERENCE_POINT)
    assert "TARGET" in validate_scalarization(ref, domain_info)[0]


# --- McdmExpertAgent: repair flow ---


class _FakeAgent:
    """Stands in for the LangChain agent: returns the queued structured responses and records the messages."""

    def __init__(self, responses):
        self.responses = list(responses)
        self.calls = []

    def invoke(self, payload):
        self.calls.append(payload["messages"])
        return {"messages": [], "structured_response": self.responses.pop(0)}


def _expert(domain_info, responses):
    expert = object.__new__(McdmExpertAgent)
    expert.template = _template
    expert.domain_info = domain_info
    expert.agent = _FakeAgent(responses)
    return expert


_COMMAND = UserCommand(kind=UserCommandKind.FIND_NEW_SOLUTION, command="cheaper please")
_VALID = _scalarization(parameters=[_param("cost", WEIGHT, 3.0)])
_INVALID = _scalarization(parameters=[_param("price", WEIGHT, 3.0)])


def test_expert_returns_valid_scalarization_without_repair(domain_info):
    expert = _expert(domain_info, [_VALID])
    assert expert.run(_COMMAND) == _VALID
    assert len(expert.agent.calls) == 1


def test_expert_repairs_an_invalid_scalarization_once(domain_info):
    expert = _expert(domain_info, [_INVALID, _VALID])
    assert expert.run(_COMMAND) == _VALID
    assert len(expert.agent.calls) == 2
    repair_message = expert.agent.calls[1][-1].content
    assert "price" in repair_message
    assert "cost, profit" in repair_message


def test_expert_raises_when_the_repair_is_still_invalid(domain_info):
    expert = _expert(domain_info, [_INVALID, _INVALID])
    with pytest.raises(InvalidScalarizationError) as error:
        expert.run(_COMMAND)
    assert "price" in error.value.problems[0]


def test_expert_raises_instead_of_using_a_fallback_when_there_is_no_structured_output(domain_info):
    # Two missing outputs for the first request (initial + retry), two for the repair request.
    expert = _expert(domain_info, [None, None, None, None])
    with pytest.raises(InvalidScalarizationError):
        expert.run(_COMMAND)


# --- graph: what happens when no valid scalarization could be produced ---


class _FailingExpert:
    def __init__(self, domain_info_path):
        pass

    def run(self, *args):
        raise InvalidScalarizationError(["Unknown objective name(s): price."])


def test_graph_node_tells_the_user_and_stops_on_the_first_attempt(monkeypatch):
    monkeypatch.setattr(graph, "McdmExpertAgent", _FailingExpert)
    node = graph.make_mcdm_expert_agent("unused.yaml")

    update = node({"last_user_command": _COMMAND, "num_solution_attempts": 0})

    assert "price" in update["scalarization_error"]
    assert isinstance(update["messages"][0], AIMessage)
    assert "did not run the algorithm" in update["messages"][0].content
    assert "last_objective_scalarization" not in update
    assert graph.check_scalarization_valid(update) == "fail"


def test_graph_node_presents_the_last_solution_when_a_retry_cannot_be_validated(monkeypatch):
    monkeypatch.setattr(graph, "McdmExpertAgent", _FailingExpert)
    node = graph.make_mcdm_expert_agent("unused.yaml")

    update = node({"last_user_command": _COMMAND, "num_solution_attempts": 1, "found_duplicate_solution": True})

    assert "messages" not in update
    assert graph.check_scalarization_valid({**update, "num_solution_attempts": 1}) == "present"


def test_valid_scalarization_goes_to_the_approval_gate():
    assert graph.check_scalarization_valid({"scalarization_error": None}) == "approve"
    assert graph.check_scalarization_valid({}) == "approve"
