# Integration guide: connecting your own problem and solver to ParetoChat

This guide is for developers who have an optimization problem and a solver (or a set of precomputed alternatives) and want ParetoChat's conversational interface on top of it.

ParetoChat never looks inside your solver. It only does three things with it:

1. Reads a **problem description** (objectives, directions) so the LLM can talk about it.
2. Asks the LLM to turn the user's words into an **`ObjectiveScalarization`** (weights, priorities, reference point, bounds).
3. Calls your **`Algorithm.run(scalarization)`**, which must return one **`Solution`** (objective values) or `None`.

Everything else (intent detection, feedback, duplicate handling, summaries) is handled for you. Your job is to make step 3 honest: translate the scalarization into whatever your solver understands and return the resulting objective values.

> Read [open-points.md](open-points.md) before you start. It lists the open points and limitations that affect integrators, for example that the solution pool is shared by all sessions in a process.

---

## 1. What you need to write

| Piece | What it is | Where the examples show it |
|---|---|---|
| `info.yaml` | Problem + algorithm description the LLM reads | `paretochat/examples/*/info.yaml` |
| `Algorithm` subclass | Adapter from scalarization to your solver | `paretochat/examples/*/main.py` |
| `main()` | Wires the agent and starts the CLI | same files |

Create a folder, e.g. `my_problem/`, with those three things.

### 1.1 `info.yaml`

```yaml
problem:
  description: "One or two sentences on what is being decided. The LLM repeats this to the user."
  objectives:
    - name: "cost"                      # must match the keys you return in Solution.objective_values
      description: "Total cost in EUR"  # include units; the LLM has no other source for them
      sense: "MINIMIZE"                 # MINIMIZE or MAXIMIZE
    - name: "delivery_time"
      description: "Mean delivery time in minutes"
      sense: "MINIMIZE"
algorithm:
  name: "MySolver"
  description: "What the solver does, in plain words."
  optimization_direction: "MINIMIZE"    # the direction your solver optimizes its scalar score in
  supports_obj_bounds: true             # can run() honour ObjectiveBound min/max? false => LLM will not produce bounds
  supported_scalarizations:             # be strict: the LLM is only told to pick from this list
    - "WEIGHTED_SUM"
    - "REFERENCE_POINT"
    - "LEXICOGRAPHIC"
```

Rules that bite:

- **Objective names are identifiers.** The LLM copies them into the scalarization, and you use them as dictionary keys. Use stable, descriptive names; avoid spaces and punctuation.
- **`supported_scalarizations` defaults to all three** if you omit it. Always list it explicitly and only claim what `run()` implements.
- **`supports_obj_bounds` has no default**, so you must decide.
- The `algorithm` block in the YAML is what the LLM sees. The `algorithm_info` property on your class is what the code uses. Keep one source of truth (see 1.2).

### 1.2 The `Algorithm` subclass

```python
from pathlib import Path
import yaml

from paretochat.domain.algorithm import Algorithm
from paretochat.domain.problem import AlgorithmInfo, DomainInfo, ProblemInfo, Solution
from paretochat.domain.scoring import ObjectiveScalarization

INFO_PATH = Path(__file__).parent / "info.yaml"


class MySolver(Algorithm):
    def __init__(self):
        domain = DomainInfo.model_validate(yaml.safe_load(INFO_PATH.read_text()))
        self._problem_info: ProblemInfo = domain.problem
        self._algorithm_info: AlgorithmInfo = domain.algorithm  # single source of truth

    @property
    def algorithm_info(self) -> AlgorithmInfo:
        return self._algorithm_info

    def run(self, objective_scalarization: ObjectiveScalarization) -> Solution | None: ...  # see section 3
```

Loading `algorithm_info` from the YAML (instead of re-declaring it in Python, as the examples do) removes the drift risk between what the LLM is told and what the code does.

### 1.3 `main()`

```python
from paretochat.api.cli.interface import get_approval_handler, interactive_main
from paretochat.domain.agents.agent import ParetoChatAgent


def main(auto_approve: bool = True):
    agent = ParetoChatAgent(str(INFO_PATH), MySolver(), approval_handler=get_approval_handler(auto_approve))
    interactive_main(
        agent,
        example_queries=[
            "Find a solution with delivery time under 45 minutes.",
            "Balance cost and delivery time.",
        ],
    )


if __name__ == "__main__":
    main()
```

Run it with `uv run python my_problem/main.py`. The shared Typer CLI (`paretochat/api/cli/main.py`) hardcodes the three bundled examples; you do not need to register yours there.

---

## 2. The scalarization contract

`run()` receives an `ObjectiveScalarization`:

| Field | Meaning | Convention |
|---|---|---|
| `kind` | `WEIGHTED_SUM`, `REFERENCE_POINT` or `LEXICOGRAPHIC` | Validated before `run()` is called (see below), so only kinds in `supported_scalarizations` arrive. |
| `parameters` | list of `(objective_name, kind, value)` | `WEIGHT`, `PRIORITY`, `TARGET` |
| `bounds` | list of `(objective_name, min_value, max_value)` | Raw objective units. Either side may be `None`. Only present if `supports_obj_bounds`. |

Use `get_params_dict()` and `get_bounds_dict()` to read these:

```python
params = scalarization.get_params_dict()
params["weights"]  # {objective: float}   missing => treat as 1.0
params["priorities"]  # {objective: int}     HIGHER number = HIGHER priority (optimized first)
params["reference_point"]  # {objective: float}   raw units; may be partial
scalarization.get_bounds_dict()  # {objective: (min|None, max|None)}
```

Semantics you must implement correctly:

- **Weights are positive magnitudes in the user's sense, not signed for your solver.** If `optimization_direction` differs from an objective's `sense`, flip the sign yourself. `ScoringFunction` and `ScoringModel` do this internally; a custom adapter must replicate it:
  ```python
  w = weights.get(obj.name, 1.0)
  if obj.sense != algorithm_info.optimization_direction:
      w = -w
  ```
- **Priorities: the highest value is optimized first.** Objectives are optimized in decreasing order of their `PRIORITY` value (3 before 2 before 1); equal values form one level, and objectives without a priority come last. Only the order matters, not the size or sign of the numbers. Use `scalarization.get_priority_levels(objective_names)` to get the objectives grouped from most to least important, for example `[["cost"], ["delivery_time", "emissions"], ["tips"]]`, instead of interpreting the numbers yourself. If your solver wants a different numbering (the courier example re-ranks the levels to 1..n), build it from those levels.
- **Missing weights default to 1.0**, which keeps the result non-dominated. Keep that default.
- **Reference points are in raw units and may be partial.** Decide what a missing target means for your problem; the bundled helpers use `0`, which is only sensible after scaling.
- **Bounds are hard constraints.** If they make the problem infeasible, return `None`.
- **Return the true objective values of the solution found**, not the scalarized score. Keys must be exactly the objective names from `info.yaml`, all of them present.

### What is validated before `run()` is called

The LLM's scalarization is checked against your `info.yaml` before the approval step (`paretochat.domain.validation.validate_scalarization`, which you can also call in your own tests). It must satisfy:

- its `kind` is in `supported_scalarizations`;
- every objective name in parameters and bounds exists in the problem; names appear at most once per parameter kind and in at most one bound entry;
- `WEIGHT` values are finite and strictly positive, `PRIORITY` values are integers, `TARGET` values and bounds are finite, and `min_value <= max_value`;
- bounds are empty if `supports_obj_bounds` is false;
- a `LEXICOGRAPHIC` scalarization has at least one `PRIORITY`, and a `REFERENCE_POINT` scalarization has at least one `TARGET`.

If a check fails, the LLM is shown the problems and asked once to repair its output. If it still fails, the algorithm is **not** run: the user gets a message saying the request could not be translated (or, when this happens while retrying for a new solution after a duplicate, the previous solution is presented). Your `run()` therefore does not need to defend against unknown names or unsupported kinds. A missing weight is still allowed and means 1.0.

---

## 3. Three integration patterns

### Pattern A: you already have candidate solutions (discrete choice)

Use when you have a table, a Pareto front from an earlier run, or a population from a metaheuristic. Reference: `examples/biobj_discrete_choice`.

1. Load the candidates as `Solution` objects.
2. Filter by `get_bounds_dict()`.
3. Score each with `ScoringFunction` and return the best.

```python
from paretochat.domain.scoring import ScoringFunction

self._scoring = ScoringFunction(problem_info, algorithm_info, scaling_function=my_scaling)


def run(self, scalarization):
    candidates = self._apply_bounds(self._solutions, scalarization.get_bounds_dict())
    if not candidates:
        return None
    scores = [self._scoring.score(scalarization, s.objective_values) for s in candidates]
    best = min if self.algorithm_info.optimization_direction == ObjectiveSense.MINIMIZE else max
    return candidates[scores.index(best(scores))]
```

Notes:
- Supply a `ScalingFunction` (see `ZeroOneScalingFunction` in the example) if objectives live on different scales. Without it, "balance equally" is dominated by whichever objective has the biggest numbers.
- When `LEXICOGRAPHIC` is in `supported_scalarizations`, scoring returns a **list**, and `min`/`max` on lists compare lexicographically, which is what you want.
- You must implement bounds filtering yourself.

### Pattern B: a MIP/LP you build with OR-Tools

Use when you can express the problem in `ortools.linear_solver.pywraplp`. Reference: `examples/three_obj_knapsack`.

1. Build your model once. Create one `NumVar` per objective and link it with an equality constraint to the expression that computes the objective (`z[name] == ...`).
2. Construct `ScoringModel(problem_info, algorithm_info, solver, z)`.
3. In `run()`, return `scoring_model.solve(scalarization)`. It rebuilds the objective, reference-point constraints and scalarization bounds, solves, and reads the objective values from the `z` variables. Lexicographic scalarizations are solved level by level (highest priority value first, unspecified objectives last) with cuts between levels. It returns `None` if the model is infeasible.
4. If you need more control (exact values recomputed from decision variables, solver parameters, a custom solve step), call `update_model(scalarization)` yourself and solve, or use `solve_lexicographic(scalarization, solve)` with your own `solve` callable returning `Solution | None`.

Caveats (see also [open-points.md](open-points.md)):
- `ScoringModel` remembers the bounds your `z` variables have when you construct it and restores them before every update, so static restrictions on `z` are safe. Create the `ScoringModel` after you finish building the model.
- `solve()` returns the `z` values as the solver reports them, so integer-valued objectives can come back as e.g. `12596.000000001`. Recompute from decision variables (option in step 4) if you need exact values.
- Weights are applied to raw objective values, with no scaling.
- Lexicographic cuts carry a small relative slack (`ScoringModel.LEX_CUT_TOLERANCE`, 1e-6) so rounding cannot make later levels infeasible. On continuous models an earlier level can therefore give up about that much.

### Pattern C: an external solver (JAR, binary, service)

Use when the solver is a separate program. Reference: `examples/courier_order_assignment`.

1. Translate weights/priorities into the solver's own configuration (config file, CLI flags, request body).
2. Invoke it. Use `subprocess.run([...], check=True, timeout=...)` with a list of arguments, never a shell string.
3. Parse its output into `Solution(objective_values={...})`.

Guidance:
- **Never edit the user's input files in place.** The courier example rewrites its instance JSON each run, so the original is lost. Copy to a temp directory per run.
- Add a `timeout`. A hung solver blocks the whole conversation.
- If your solver runs on several problem instances at once and returns one result per instance (the courier example solves one instance file per region and timestamp), `run()` must still return a single `Solution`. Decide on an aggregation (the example averages) and say so in the objective `description`, otherwise the LLM will describe the numbers wrongly.
- Raise a clear exception for infrastructure failures (missing binary, non-zero exit). Return `None` only for "no feasible solution".
- Declare what you do not support (`supports_obj_bounds: false`, a shorter `supported_scalarizations`): the scalarization is validated against it before `run()` is called, so the courier example can ignore bounds safely.

---

## 4. Testing your adapter without an LLM

`ParetoChatAgent.__init__` calls `ensure_llm_access()`, so you cannot construct the agent in a unit test without a working provider. Test the adapter directly instead, the way `tests/test_biobj_discrete_choice.py` does:

```python
def test_weighted_sum_prefers_cheaper():
    algo = MySolver()
    sc = ObjectiveScalarization(
        kind=ScalarizationKind.WEIGHTED_SUM,
        parameters=[
            ObjectiveParameter(objective_name="cost", kind=ObjectiveParameterKind.WEIGHT, value=10),
            ObjectiveParameter(objective_name="delivery_time", kind=ObjectiveParameterKind.WEIGHT, value=1),
        ],
    )
    result = algo.run(sc)
    assert result.objective_values["cost"] == pytest.approx(...)
```

A minimal contract checklist to cover for every kind you declare:

- [ ] Returns `Solution` with exactly the objective names from `info.yaml`.
- [ ] Heavily weighting one objective moves the result towards that objective's best value.
- [ ] Priorities: the objective with the highest priority value is optimal before the others are considered, and objectives without a priority come last.
- [ ] Reference point: a reachable target is hit or beaten; test both `MINIMIZE` and `MAXIMIZE` senses.
- [ ] Bounds that exclude everything return `None`, not an exception.
- [ ] Mixed objective senses (one min, one max) with your `optimization_direction`.
- [ ] Two identical calls give equal objective values (needed for duplicate detection; see below).

Then do a manual end-to-end session with `--no-auto-approve` so you can see each scalarization the LLM proposes before it runs. This is the quickest way to find mismatches between what you intended and what the LLM understood.

---

## 5. Operational notes

- **LLM selection** is via `LLM_PROVIDER` (see the README). Structured output and tool calling are required; small local models are unreliable.
- **Data leaves your machine** (except with Ollama). Objective names, descriptions, user text and solution values are sent to the provider. Do not put personal or confidential data in them.
- **Duplicate detection** compares each new result with all earlier ones in the session, using `rel_tol=1e-4, abs_tol=1e-5` on the objective values. If the result is a duplicate, ParetoChat asks the LLM for a different scalarization and runs again, up to 3 attempts in total; after that the user is told no new solution was found. This assumes your solver returns the same point for the same scalarization. If it is stochastic (metaheuristics, random tie-breaking, multi-threaded MIP), the same request can return slightly different objective values on each run (say cost 20.31, then 20.34). If the difference exceeds the tolerance, the second result is not recognized as a duplicate: it is presented as a new solution and no retry happens, although it is essentially the same trade-off. Fix the random seed (and the thread count for MIP solvers) so that equal requests give equal results. Heuristics that are only approximately repeatable can still differ by more than the tolerance, which is currently hardcoded in `Solution.obj_equals`.
- **One session per process.** The solution pool is a module-level global (`solution_pool.py`). Do not host several concurrent users in one Python process.
- **Python 3.12 only**, and the dependency set pins `ortools==9.14.*` and `gurobipy==13.0.0`. Installing paretochat into an existing environment may conflict.
- **Approval gate.** Examples auto-approve by default. For a real deployment, pass an `approval_handler` (`dict -> bool`); anything other than a real `bool` is treated as a denial.
