# Open points and limitations
Severity: **High** = wrong results or blocks real adoption; **Medium** = costly friction or silent failure; **Low** = polish.
"Verified" means I reproduced or directly read the behavior; "Inferred" means it follows from the code but I did not run it.

## Summary

| # | Open point | Severity | Status |
|---|---|---|---|
| 1 | Global solution pool: one session per process | Medium | Verified |
| 2 | `info.yaml` and `algorithm_info` duplicate the same facts | Medium | Verified |
| 3 | LLM cannot see objective ranges, ideal/nadir or units | Medium | Inferred |
| 4 | Algorithm failures and "no solution" are poorly modelled | Medium | Verified |
| 5 | No solver contract tests or LLM-free harness | Medium | Verified |
| 6 | `QUESTION` intent ends the turn silently | Medium | Verified |
| 7 | `ScoringModel` only works with OR-Tools | Medium | Verified |
| 8 | Sign and direction logic is duplicated and private | Low | Verified |
| 9 | No CLI/registry for user problems; `print` instead of logging | Low | Verified |
| 10 | Solver interface is single-shot, synchronous, and one-point-per-call | Low | Inferred |

---

## Medium

### 1. Global solution pool

`solution_pool.py` `_SOLUTION_POOL` is a module global. The agent has a per-instance `thread_id` and graph checkpointer, but the pool the tools read and the duplicate detector write is shared by every agent in the process. Two users in one server process see each other's history, trial numbers and duplicates. Tests need `reset_solution_pool()`.

Also the checkpointer is `InMemorySaver`, so nothing survives a restart. There is no export of saved solutions.

Fix: make the pool an object owned by the agent/state, passed to the tools via closures (as `make_get_domain_info_tool` already does); allow a pluggable checkpointer.

### 2. Two sources of truth for algorithm facts

The LLM reads `info.yaml` through `get_domain_info`; the code reads `Algorithm.algorithm_info`. The knapsack and courier examples declare both by hand. If they diverge, the LLM plans for capabilities the code does not have (or vice versa). `domain_info_path` is also a hard file-path requirement; an in-memory `DomainInfo` cannot be passed, which hurts programmatic and test use.

Also `supported_scalarizations` defaults to all three while `supports_obj_bounds` has no default: a forgetful author is told they support everything.

Fix: accept a `DomainInfo` object (or a path) in `ParetoChatAgent`; have it take `algorithm_info` from the algorithm and check it against the YAML at startup; make `supported_scalarizations` required.

### 3. LLM cannot see ranges, ideal/nadir, or units

The expert's tools return the domain info and past solutions only. The LLM must invent reference points and bounds ("under 45 minutes" works, "much cheaper" does not) without knowing the achievable range. `ObjectiveInfo` has no unit or typical range field. `ScoringModel` does no scaling, so "balance equally" with objectives of different magnitude is meaningless for MIP users (the discrete example does scale).

Fix: optional `ObjectiveInfo.unit`, `ideal`, `nadir` (or `Algorithm.objective_ranges()` computed lazily via payoff table); expose a `get_objective_ranges` tool; add a scaling hook to `ScoringModel`.

### 4. Failure modes of `run()`

`Algorithm.run` returns `Solution | None`. Everything else is an exception. Problems:

- `None` conflates infeasible bounds, solver time-out, and "ran but found nothing". The presenter gets `Solution: None` and must improvise an explanation.
- `RunAlgorithm` has no retry (deliberate) and wraps nothing: an exception from the user's solver aborts the turn; the CLI prints `Error: ...` and the user has no idea what to change.
- `ScoringModel.solve` logs the solver status as a warning and returns `None`, so the cause (infeasible, unbounded, abnormal) never reaches the presenter.

Fix: return a result object (`status: OPTIMAL | FEASIBLE | INFEASIBLE | TIMEOUT | ERROR`, `solution`, `message`) and pass the status to the presenter so it can suggest relaxing bounds.

### 5. No contract tests or LLM-free harness

- `ParetoChatAgent.__init__` calls `ensure_llm_access()` (`agent.py`), so the agent cannot be built without a live provider. There is no fake/stub chat model for CI.
- No reusable test that exercises an `Algorithm` against each declared scalarization kind. Each integrator re-invents it.
- The simulation framework (`paretochat/simulation`) is built around its own knapsack and SPA problem types, not arbitrary `Algorithm`s.

Fix: ship `paretochat.testing` with `check_algorithm_contract(algorithm, domain_info)` (runs each declared kind with synthetic scalarizations and asserts keys, bounds handling, determinism, direction sanity), and a deterministic fake LLM option.

### 6. `QUESTION` intent is a dead end

`graph.py`: `# TODO: implement question handling` routes to `END`. The CLI only prints when the last message is an `AIMessage`; here it is the user's own `HumanMessage`, so the user sees nothing. For a domain integration this matters, because "what does `delivery_delay` mean?" or "how many items are there?" is the first thing people ask of their own problem.

Fix: a `QuestionAnswererAgent` that is grounded in `get_domain_info`, and at minimum a fixed reply for unsupported questions.

### 7. `ScoringModel` only works with OR-Tools

`ScoringModel` is built on `pywraplp`. Pyomo, CP-SAT, Gurobi-native, or HiGHS-native users have to reimplement all three scalarizations, including the level-by-level lexicographic solve.

Fix: a solver-agnostic scalarization spec (weights, reference point, level order, cuts) that adapters apply to their own model.

---

## Low

### 8. Sign/direction logic is duplicated and private

`_get_weights` appears twice (`ScoringFunction` and `ScoringModel`) with identical bodies, and the reference-point sign handling is written a third way. External adapters need the same logic and cannot import it. Promote one public `effective_weights(scalarization, problem_info, algorithm_info)`.

### 9. Entry points and logging

- The shared CLI hardcodes the three examples. No `paretochat run --info my/info.yaml --algorithm my.module:MySolver`.
- Runtime messages use `print` (`graph.py`) and `pretty_print` of every agent message, which makes it impossible to embed the agent in another UI without capturing stdout. Use `logging` and return structured events.
- `interactive_main` is the only front end; a programmatic API that returns the structured result (solution, scalarization, explanation) rather than only markdown text would help web/Slack integrations.

### 10. Solver interface shape

`run(scalarization) -> Solution` is synchronous, stateless from the library's view, and returns one point. Not supported: warm start from the previous solution, progress reporting, cancellation, async/remote solvers, or solvers that naturally produce a whole front (they must hide the selection inside `run`, as Pattern A does). None of these block a first integration but each will show up in a real deployment.

---

## Suggested order of work

1. **Make failures and questions understandable:** items 4, 6.
2. **Make it embeddable:** items 1, 2, 9.
3. **Make integrators self-sufficient:** items 3, 5, 7, 8.
