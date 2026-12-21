# AGENTS.md - harness-evals

## Project Overview

**harness-evals** is an open-source AI evaluation framework for LLM agents, prompts, and structured outputs. It provides a `pip install`-able scoring engine with 70+ metrics across deterministic, structural, operational, reliability, predictability, MCP, similarity, LLM-judged, RAG, grounding, safety, agent, conversation, and security categories.

**Core principle**: Every applicable metric produces a `Score`. A metric may return `None` to skip a case; skipped results are excluded from aggregation, not converted to failed or zero scores. Every metric is a single class with a `measure()` method.

**Data flow**: `Golden` (authored) + agent output -> `EvalCase` (evaluated) -> `Score` (result)

**Language**: Python 3.11+
**License**: Apache 2.0
**Package name**: `harness-evals`
**Import name**: `harness_evals`

## Build System

```bash
pip install -e "."                # Core only (deterministic metrics, no LLM key needed)
pip install -e ".[llm]"           # + OpenAI, Anthropic for LLM-judged metrics
pip install -e ".[otlp]"          # + OTLP metrics & traces export
pip install -e ".[langfuse]"      # + Langfuse source/sink
pip install -e ".[harness]"       # + Harness AI Service LLM provider
pip install -e ".[benchmarks]"    # + Academic benchmarks (MMLU, GSM8K, HumanEval, etc.)
pip install -e ".[all]"           # Everything
poetry install --all-extras --with dev  # Everything + the Poetry dev group
```

**Build tool**: Poetry via `pyproject.toml` (backend: `poetry-core`)
**No compiled extensions** — pure Python.

## Testing

```bash
pytest tests/ -v                              # All tests
pytest tests/ -v -m unit                      # Unit tests only
pytest tests/metrics/ -v                      # Specific directory
pytest tests/test_core.py -v                  # Specific file
pytest tests/test_core.py::test_evaluate -v   # Specific function
pytest tests/ --cov=harness_evals --cov-report=html  # With coverage
```

- Mark tests: `@pytest.mark.unit`, `@pytest.mark.integration`
- Test data: `tests/data/`

**ALWAYS run `pytest tests/ -v` before committing.**

### Workflow parity

Both `.github/workflows/ci.yml` and the publish workflow's test job use Python
**3.11–3.15**. Test each version in a separate environment with the
checked-in lockfile and all extras; a newer interpreter or core-only install is
not a substitute. Before installing all extras, sync and test the `all` extra
alone; `--all-extras` can mask missing individual-extra lock markers. After Poetry
changes optional dependencies, re-lock and verify the `cost` and `all` markers.
Verify LiteLLM-based cost estimation on each version and the missing-LiteLLM
fallback independently. The `dev` dependencies are a Poetry group, not a pip extra.
When changing protobuf constraints, test a separate `[all]` install with protobuf
7. Keep the code generator on protobuf 6 so its bindings still load on the minimum runtime.

```bash
poetry sync --only main -E all  # Use a disposable virtualenv: removes other packages.
poetry install --all-extras --with dev
poetry run ruff check src/ tests/
poetry run ruff format --check src/ tests/
poetry run pytest tests/ -v --ignore=tests/sinks/test_sinks.py
```

The sink exclusion matches the workflows; also retain the full local suite.
Do not weaken tests or workflow checks to obtain a passing result. Run checks
without live provider credentials and report any skipped integration tests.

## Linting & Formatting

```bash
ruff check src/ tests/           # Lint check
ruff format --check src/ tests/  # Format check
ruff format src/ tests/          # Auto-format
ruff check --fix src/ tests/     # Auto-fix lint issues
```

Ruff handles both formatting and linting (replaces black + flake8 + isort).

## Publishing

The checked-in release workflow is `.github/workflows/publish.yml`. It runs on
`v*.*.*` tags, tests the package, verifies that the tag matches the version in
`pyproject.toml`, and publishes to PyPI.

**Bump the package version** for release-worthy changes using `poetry version`.
A version bump or merge alone does not publish a release; a matching tag is
also required. Do not create a release tag unless explicitly requested.

```bash
poetry version patch  # or minor/major, according to semver
```

Follow semver: patch for fixes, minor for new metrics/features, major for breaking changes.
Every release version bump must include a matching `CHANGELOG.md` entry that
summarizes the user-visible changes. Before release, run `poetry check` and
`poetry run python -m build` with build isolation, as in the publish job; do not
rely only on `--no-isolation` builds. Inspect wheel/source contents and smoke-test
public imports and metadata outside the checkout. Verify the workflow's version
guard for the intended tag without creating it. Local checks cannot verify PyPI
permissions or trusted-publisher configuration; never claim publishing succeeded
without an actual successful publish job.

## Git Workflow

- **Branch naming**: `feat/short-description` or `fix/short-description`
- **Commit format**: `type: description` where type is `feat`, `fix`, `chore`, `refactor`, `test`, `docs`
- **Default branch**: `main`

## DOs

- Use type hints on all function signatures
- Follow existing patterns — look at any metric file as a template
- Use `@dataclass` for structured data (Golden, EvalCase, Score)
- Keep metrics as single-file, single-class modules
- Write a test file for every new metric
- Use async/await for I/O (LLM calls, HTTP) — override `a_measure()` for async metrics
- Run `ruff check` and `pytest` before committing
- Update README.md for user-facing documentation and AGENTS.md for agent guidance; do not add files under `docs/`.

## DON'Ts

- Never force push to main
- Never commit secrets or `.env` files
- Never add heavy dependencies (torch, transformers) to core — use optional extras
- Never modify `Golden`, `EvalCase`, or `Score` fields without updating PLAN.md
- Never average safety scores into an overall score — report them separately
- Don't use `print()` — use the sink system for output
- Never reference internal Harness repos, services, environments, or design docs
- Translate legacy metric-option aliases only when their semantics and values are unambiguous. Preserve ambiguous values as validation errors, and test every alias, collision, and rejected value.

## Project Structure

```
harness-evals/
├── pyproject.toml                   # Package config (Poetry), dependencies, tool settings
├── README.md                        # User-facing documentation
├── AGENTS.md                        # This file
├── PLAN.md                          # Full vision spec
├── CHANGELOG.md                     # Version history
├── LICENSE                          # Apache 2.0
├── .github/workflows/publish.yml    # Tag-triggered release workflow
│
├── src/harness_evals/
│   ├── __init__.py                  # Public API re-exports
│   ├── py.typed                     # PEP 561 marker
│   ├── cli.py                       # CLI entry point (harness-evals command)
│   ├── eval.py                      # run_eval() one-liner
│   ├── catalog.py                   # Metric catalog/registry
│   ├── plugins.py                   # Plugin registration (decorators + entry points)
│   ├── refs.py                      # ResourceRef URI system
│   ├── errors.py                    # Custom exceptions
│   ├── summary.py                   # Score summarization & aggregation
│   ├── http_utils.py               # Shared HTTP utilities
│   │
│   ├── core/
│   │   ├── golden.py                # Golden dataclass (authored data)
│   │   ├── eval_case.py             # EvalCase dataclass (what metrics receive)
│   │   ├── score.py                 # Score dataclass (passed auto-computed)
│   │   ├── metric.py                # BaseMetric, ReliabilityMetric, SafetyMetric ABCs
│   │   ├── types.py                 # Message, ToolCall dataclasses
│   │   ├── sink.py                  # BaseSink ABC
│   │   └── runner.py                # evaluate(), assert_test(), evaluate_cases(), evaluate_dataset()
│   │
│   ├── adapters/                    # Captured span/trace/Group evidence → EvalCase
│   │   ├── trace.py                 # spans_to_eval_case() (+ span-scope variant)
│   │   ├── group.py                 # Bounded Group API and typed safe diagnostics
│   │   └── _group.py                # Private canonical Group evidence assembly
│   │
│   ├── validation/                  # Opt-in configured metric admission
│   │   ├── types.py                 # Versioned JSON contracts, context, safe reasons
│   │   ├── contracts.py             # Reviewed configuration resolution
│   │   └── evidence.py              # Eligibility and actual-evidence checks
│   │
│   ├── metrics/
│   │   ├── factory.py               # build_metric()/build_llm_provider() — shared
│   │                                # metric construction (allow_code_loading guard)
│   │   ├── deterministic/           # ExactMatch, Contains, Regex, NumericDiff, ListContains, Webhook
│   │   ├── structural/              # JsonDiff, SchemaValidation, StructuralSimilarity
│   │   ├── operational/             # Latency, TokenCost, CostEfficiency, RetryCount, TurnLatency, TurnTokenCost
│   │   ├── reliability/             # OutcomeConsistency, ResourceConsistency, TrajectoryConsistency,
│   │   │                            # PromptRobustness, EnvironmentRobustness, FaultRobustness,
│   │   │                            # BrierScore, Calibration, Discrimination
│   │   ├── similarity/              # Levenshtein, BLEU, ROUGE, EmbeddingSimilarity
│   │   ├── llm_judge/              # GEval, RubricJudge, Pairwise, DAG, PromptAlignment, Summarization
│   │   ├── grounding/               # SpecGrounding (plus pure scoring helpers)
│   │   ├── rag/                     # Faithfulness, AnswerRelevancy, ContextPrecision, ContextRecall,
│   │   │                            # AnswerCorrectness, AnswerSimilarity, ContextEntityRecall,
│   │   │                            # ContextRelevancy, Conversational (turn-level RAG)
│   │   ├── safety/                  # PII, Toxicity, PromptInjection, Hallucination, Bias, Compliance,
│   │   │                            # HarmSeverity, HarmfulAdvice, MisuseDetection, RoleViolation
│   │   ├── agent/                   # ToolCorrectness, ToolArgumentMatch, TaskCompletion,
│   │   │                            # ArgumentCorrectness, PlanQuality, PlanAdherence, StepEfficiency
│   │   ├── conversation/            # Coherence, Resolution, Completeness, TurnEfficiency, TurnRelevancy,
│   │   │                            # KnowledgeRetention, RoleAdherence, TopicAdherence, GoalAccuracy,
│   │   │                            # ToolUse, ConversationalGEval
│   │   ├── mcp/                     # ToolSelectionAccuracy, MCPTraceCompleteness
│   │   ├── security/               # VulnerabilityCorrectness, SecurityCompleteness, CodeSafety,
│   │   │                            # CodeQuality, ExplanationQuality, RootCauseAnalysis, Actionability
│   │   ├── composite/              # CompositeMetric, DecisionCompositeMetric (combine metrics with operators)
│   │   └── decision/                # ChoiceMetric, ScoreMetric, NoulMetric (decision primitives)
│   │
│   ├── benchmarks/                  # Academic benchmark evaluation suites
│   │   ├── __init__.py              # Public exports (all benchmark classes)
│   │   ├── base.py                  # BaseBenchmark ABC, BenchmarkResult
│   │   ├── dataset_cache.py         # HuggingFace dataset fetching + local caching
│   │   ├── sandbox.py               # Process-isolated Python code execution (subprocess)
│   │   ├── _answer_utils.py         # Shared answer extraction (choice, number, F1)
│   │   ├── mmlu.py                  # MMLU (57-subject knowledge)
│   │   ├── gsm8k.py                # GSM8K (math word problems)
│   │   ├── humaneval.py            # HumanEval (code generation, sandboxed)
│   │   ├── truthfulqa.py           # TruthfulQA (LLM-judged truthfulness)
│   │   ├── arc.py                  # ARC Easy + Challenge (science questions)
│   │   ├── hellaswag.py            # HellaSwag (commonsense reasoning)
│   │   ├── winogrande.py           # WinoGrande (pronoun resolution)
│   │   ├── boolq.py                # BoolQ (boolean reading comprehension)
│   │   ├── drop.py                 # DROP (numerical reasoning, F1 + EM)
│   │   └── bbh.py                  # BBH (23 hard reasoning tasks)
│   │
│   ├── llm/                         # LLM provider abstraction
│   │   ├── base.py                  # BaseLLM ABC
│   │   ├── openai.py               # OpenAILLM
│   │   ├── anthropic.py            # AnthropicLLM
│   │   ├── harness_ai.py           # HarnessAILLM
│   │   ├── embedding.py            # Embedding base
│   │   └── openai_embedding.py     # OpenAI embeddings
│   │
│   ├── decision/                    # Decision-primitive provider abstraction
│   │   ├── base.py                  # BaseDecisionProvider ABC
│   │   ├── types.py                 # Question/Answer/DecisionResponse dataclasses
│   │   └── typesafe.py             # TypeSafeDecisionProvider (typesafe-sdk-backed)
│   │
│   ├── targets/                     # System-under-test adapters
│   │   ├── base.py                  # BaseTarget ABC
│   │   ├── prompt.py               # PromptTarget (template + LLM)
│   │   ├── http.py                 # HttpTarget (POST to endpoint)
│   │   ├── streaming_http.py       # StreamingHttpTarget (SSE)
│   │   ├── auth.py                 # Auth configs (Bearer, ApiKey, Basic)
│   │   ├── templating.py           # Request template rendering
│   │   └── trajectory.py           # Trajectory capture
│   │
│   ├── datasets/                    # Dataset I/O and sources
│   │   ├── io.py                    # load_dataset(), save_dataset()
│   │   ├── base.py                  # BaseDatasetSource ABC
│   │   ├── local.py                # LocalDatasetSource
│   │   ├── http.py                 # HttpDatasetSource
│   │   └── langfuse.py            # LangfuseDatasetSource
│   │
│   ├── prompts/                     # Prompt template system
│   │   ├── template.py             # PromptTemplate ({{var}} placeholders)
│   │   ├── base.py                 # BasePromptSource ABC
│   │   ├── local.py                # LocalPromptSource
│   │   ├── http.py                 # HttpPromptSource
│   │   └── langfuse.py            # LangfusePromptSource
│   │
│   ├── importers/                   # Production trace → EvalCase
│   │   ├── base.py                  # BaseEvalCaseSource, BaseEvalConfigSource ABCs
│   │   ├── langfuse.py             # LangfuseEvalCaseSource
│   │   └── otel.py                 # OTELEvalCaseSource
│   │
│   ├── config/                      # YAML eval config system
│   │   ├── schema.py               # EvalConfig dataclass
│   │   └── runner.py               # run_config(), load_config()
│   │
│   ├── conversation/                # Multi-turn conversation evaluation
│   │   ├── golden.py               # ConversationGolden, ConversationMode
│   │   ├── simulator.py            # ConversationSimulator
│   │   ├── graph.py                # SimulationGraph, ScriptedNode, LLMNode, BranchNode, StopNode
│   │   └── runner.py               # evaluate_conversation(), evaluate_conversations()
│   │
│   ├── baseline/                    # Score regression detection
│   │   ├── store.py                # BaselineStore ABC
│   │   ├── json_store.py           # JsonBaselineStore
│   │   └── compare.py             # compare_to_baseline()
│   │
│   ├── optimizer/                   # Prompt optimization loop
│   │   └── optimizer.py            # PromptOptimizer
│   │
│   ├── synthesizer/                 # Dataset generation from documents
│   │   ├── base.py                 # Synthesizer
│   │   ├── conversation.py         # ConversationSynthesizer, ScriptedConversationSynthesizer
│   │   ├── extraction.py           # Extraction-style synthesis
│   │   ├── qa.py                   # QA-style synthesis
│   │   ├── structured.py          # Structured output synthesis
│   │   └── summarization.py       # Summarization synthesis
│   │
│   ├── input_generator/             # Input variation generation
│   │   ├── base.py                 # InputGenerator
│   │   ├── rephrase.py            # Rephrasings
│   │   ├── adversarial.py         # Adversarial rewrites
│   │   ├── complexity_ladder.py   # Difficulty scaling
│   │   └── use_case.py            # Use-case variations
│   │
│   ├── perturbations/               # Input perturbation for robustness metrics
│   │   ├── base.py                 # BasePerturbation
│   │   ├── rephrase.py            # Rephrase perturbation
│   │   ├── typo.py                # Typo injection
│   │   ├── json_reorder.py        # JSON key reordering
│   │   └── schema_variation.py    # Schema variations
│   │
│   ├── testing/                     # Fault injection for robustness testing
│   │   └── fault_injector.py      # FaultInjector, Fault
│   │
│   ├── reporting/                   # HTML report generation
│   │   ├── html_reporter.py       # HtmlReporter
│   │   └── html_sink.py           # HtmlSink
│   │
│   ├── sinks/                       # Output destinations
│   │   ├── stdout.py              # StdoutSink
│   │   ├── json_sink.py           # JsonSink
│   │   ├── csv_sink.py            # CsvSink
│   │   ├── junit_sink.py          # JUnitSink
│   │   ├── langfuse_sink.py       # LangfuseSink
│   │   └── otlp_sink.py           # OtlpSink
│   │
│   └── sources/                     # Deprecated import path shims
│       ├── langfuse.py            # → importers.langfuse (DeprecationWarning)
│       └── otel.py                # → importers.otel (DeprecationWarning)
│
├── tests/
│   ├── conftest.py                  # Shared fixtures
│   ├── test_core.py                 # Golden, EvalCase, Score, evaluate, assert_test, etc.
│   ├── adapters/                    # Trace adapter dialect + parity tests
│   ├── metrics/                     # One test file per metric category (+ test_factory.py)
│   └── benchmarks/                  # Tests for academic benchmarks (mocked, no HF calls)
│
└── examples/
    └── integrations/                # Framework integration examples
```

## How to Add a New Metric

This is the most common task an AI agent will do. Follow these steps:

1. **Pick the category** — deterministic, structural, operational, reliability, similarity, llm_judge, rag, grounding, safety, agent, conversation, mcp, security, or composite.
2. **Create the file** — `src/harness_evals/metrics/<category>/<metric_name>.py`
3. **Implement the class** — extend `BaseMetric` (or `ReliabilityMetric` for multi-run, `SafetyMetric` for safety):

```python
from harness_evals.core.metric import BaseMetric, Dimension
from harness_evals.core.score import Score
from harness_evals.core.eval_case import EvalCase


class MyMetric(BaseMetric):
    dimension = Dimension.CORRECTNESS  # or GROUNDEDNESS, SAFETY, TRAJECTORY, PERFORMANCE

    def __init__(self, threshold: float = 1.0, **kwargs):
        super().__init__(name="my_metric", threshold=threshold, **kwargs)

    def measure(self, eval_case: EvalCase) -> Score:
        value = ...  # compute 0.0–1.0
        return Score(
            name=self.name,
            value=value,
            threshold=self.threshold,
        )
```

4. **Export it** — add to `src/harness_evals/metrics/<category>/__init__.py` and `src/harness_evals/metrics/__init__.py`
5. **Write the test** — `tests/metrics/test_<metric_name>.py`:

```python
import pytest
from harness_evals.core.eval_case import EvalCase
from harness_evals.metrics.<category>.<metric_name> import MyMetric


@pytest.mark.unit
def test_my_metric_perfect():
    ec = EvalCase(input="x", output="y", expected="y")
    score = MyMetric(threshold=0.8).measure(ec)
    assert score.passed
    assert score.value == 1.0


@pytest.mark.unit
def test_my_metric_failure():
    ec = EvalCase(input="x", output="wrong", expected="y")
    score = MyMetric(threshold=0.8).measure(ec)
    assert not score.passed
```

6. **Run tests** — `pytest tests/ -v`

## Agent Configuration Schema

- `agent_config/proto/` is the source for the packaged protobuf bindings. After
  changing the schema, regenerate with `poetry run python scripts/check_agent_config_proto.py --write`
  on Python 3.11–3.14. CI checks generated-code drift on Python 3.11. Coordinate
  semantic descriptor pin changes with the backend and run its cross-repository
  parity gate before adopting a new schema or resolver there.
- `agent_config` decodes field shapes only. Do not treat decoding as mode validation,
  admission, or evidence readiness. Monitor diagnostics may expose only descriptor-verified
  field paths and static reasons, never authored keys or values. Group attribute keys are
  not restricted by name. Reject compact credential aliases recursively, but allow references and non-credential
  token options; keep this policy aligned with the backend. Keep file resolution separate
  from decoding and reject source-root and symlink
  escapes. A process must not load a different generated descriptor for the same protobuf
  message; consumers must cut over imports atomically.

## Trace Adapter Contracts

- `trace capture` is local-only: reserve a private new output, mount only that file
  and a temporary config, and use the digest-pinned Docker collector. Bind OTLP
  ports to loopback, preserve captures on errors, and keep Docker diagnostics and
  payloads private. Report reader errors; observed IDs are not completeness.
- `trace eval` is a local test/monitor preview, not hosted parity. Bound references
  to the source root, isolate selected mode dependencies, and check actual evidence
  before scoring. Evaluation can execute configured local code; validation never
  loads code, scores, or calls providers. Do not load plugin entry points in the
  preview. Use each metric's existing judge response handling. Trace output
  includes the evaluation case, tool calls and metric reasons; warn about sensitive data.
  Config disclosure requires explicit opt-in and a warning. Preserve threshold
  precedence, missing versus empty evidence, truncation and independent outcomes.
- `importers/trace_file.py` reads local OTLP JSONL and versioned trace
  envelopes. List output displays IDs, counts and producer-asserted completeness.
  Skip blank lines and derive trace timing
  from selected deduplicated spans. JSONL completeness stays unknown; partial traces
  cannot produce an overall pass. Do not expose span payloads in trace list output or infer
  a complete trace from its root.
- Dataset evidence must agree with the observed selected trace input or output and be uniquely selected;
  do not use missing or ambiguous rows or silently fall back from explicit mappings.
  Dataset matching and mapped values are local and can contain sensitive data. Mapping
  files are root-bounded; regex execution must remain isolated, bounded and cancellable.
- Shared flat-span adaptation lives in `adapters/trace.py`; importer hydration
  in `importers/otel.py` is a separate path. Do not assume changing one changes
  the other. Public Trace/Span adaptation and local preview use the same legacy
  float-based start timestamp order, including stable ties. The opt-in evidence-presence result distinguishes missing
  from empty projected text without changing legacy cases or warnings.
- Resolve configured metrics before requesting selective adaptation. Both
  required and optional `eval_inputs` are projected; `metrics=None` requests all
  fields, while an empty iterable requests none.
- Applicability is a source-capability check, not proof of usable case values.
  Do not reject all metrics because output is empty. Group assembly exists,
  and Group metric compatibility and actual-input checks live in the opt-in
  `validation` gate. Never infer Group eligibility from field availability or
  empty placeholders; legacy `applicability` remains only a capability hint.
- Normalize malformed/non-object attributes without mutating the source row.
  Validate token dimensions independently before conversion: do not truncate
  fractions, accept booleans/non-finite values, or replace unknown usage with
  zero. Preserve genuine zeroes and narrow-column precedence.
- Costs and durations must be finite and non-negative. Do not sum rolled-up
  root costs together with observed child costs.
- Compute trace latency from the latest observed end, not the latest start;
  overlapping parents can outlive their children. An untimed root's observed
  duration is still a lower bound on trace latency. Keep missing duration unknown
  and preserve observed zero duration.
- Add regressions for full and selective adaptation, invalid/missing/zero
  telemetry, and span-scoped association. Run `pytest tests/adapters/ -v` plus
  metric-input/catalog/factory tests, then the full suite before committing.

## Bounded Group Adapter Contracts

- `adapters/group.py` exposes `GroupTrace`, `GroupAuthoredData`, typed diagnostics,
  and `traces_to_group_eval_case()`; `_group.py` owns private canonical evidence
  assembly. Keep the public types separate from parsing/graph implementation.
- Accept 2–64 preselected member traces; never discover, select, truncate, fit to
  model context, or invoke targets/providers. The trace bound is not a span,
  byte, or model-token bound. Do not add platform configuration or scheduling.
- Always use `input=""`, `output=""`, and `runs=None`. Preserve the conversation
  in typed messages and observed executions in tool calls. Group members are
  related captures, not independent repeated executions. Do not synthesize a
  final answer, expected answer, aggregate request latency, retry count, or
  confidence to unlock unrelated metrics.
- Preserve actual roles, repeated legitimate turns, empty/tool-only messages,
  and observed per-message data. Deduplicate only trace-scoped event identities,
  never text, names, or arguments. Missing identity means uncertainty. Reject
  contradictory captures with safe static errors, not last-write-wins.
- Match explicit tool IDs or uniquely justified structural links. Do not reuse
  historical intents with contradictory identity/name/arguments, assign shared
  results to multiple executions, or attach results to the latest assistant.
  Parent completion follows nested children; concurrent calls can complete in
  reverse execution order. Cycle recovery must preserve dependencies outside
  the cyclic component.
- Reuse Trace parsing/telemetry validation, not its conversation assembly or
  text deduplication. Canonical evidence precedes projection; required and
  optional fields, mixed metric lists, and unknown custom declarations must
  preserve full/selective evidence and score parity.
- Usage totals are nonoverlapping observed subtotals, selected independently
  by dimension. Exclude ancestor rollups when descendants report usage. Unknown
  identity/ancestry must not manufacture nonoverlap; expose coverage separately.
  Preserve unknown versus zero. Never estimate price/cost or multiply span usage
  across several output messages.
- Capture completeness is a caller assertion, not a connected-tree inference.
  Downgrade contradicted assertions. Return known empty evidence only with
  sufficient capture assertions; otherwise absence remains `None`.
- All mutable state and output payloads are call-owned. Frozen wrappers do not
  make nested dictionaries immutable. Keep source payloads, identifiers, and
  exception strings out of diagnostics/logs; authored labels remain caller-owned
  data with copied values, not an automatic redaction boundary.
- Cover bounds, capture identity, repeated messages, nested/concurrent tools,
  cycles, partial trees, usage overlap/coverage, projection/score parity, and
  concurrent shared-metric calls. Preserve all existing Trace/Span regressions.
- Group assembly does not authorize Group scoring. Use the reviewed configured
  contract and actual-evidence validation in `validation`; keep the legacy
  field-capability table separate from Group compatibility decisions.

## Configured Metric Admission Contracts

- `agent_config.resolve_monitor_metrics` resolves authored monitor inputs only;
  it does not normalize executable metrics, authorize configurations, reject
  credentials, or validate evidence. Keep its metric precedence aligned with the
  hosted compiler without importing service code; submission policy belongs to the service.
- Keep discovery, projection, admission, and scoring distinct. `CatalogEntry`
  describes possibilities; `ConfiguredMetricContract` describes selected options.
  Backend services should own enforcement and expose SDK decisions to clients;
  do not add independent frontend or backend metric/scope matrices.
- `MetricInputs.any_of` is OR over all-of groups in addition to required fields.
  Project every alternative. Union preserves AND across child declarations.
- Resolve using exact reviewed built-ins with inert resource sentinels. Never
  construct network providers, run scorers, invoke targets, or load user code
  during contract resolution or evidence validation. Unknown configurations and
  custom/subclass behavior fail closed in the new gate.
- Describe current configuration, not stale constructor-cached declarations.
  Match alternative, nested, fallback, literal precedence and missing-data rules
  to actual scorer reads. Presence is not sufficient for nested evidence.
- Preserve unknown versus observed empty/zero. Missing fields can be a legitimate
  scored observation for some operators; validate operator-specific prerequisites
  without computing quality. A composite with no usable children is not ready.
- Validate decision configuration and expected values before provider calls;
  share pure validators with scoring. Reject invalid/non-finite structural values
  and schemas without resolving external references. Traverse schema positions,
  not property maps or literal data; check local reference targets too.
- A valid hallucination reference alternative must not hide malformed consumed
  sources. Preserve absent/known-empty alternatives and ignore disabled sources.
- MCP admission requires argument objects on expected and actual calls when
  comparisons are needed: `{}` is observed empty, `None` is unknown. Empty
  expected traces need no argument comparison. Keep the opt-in gate distinct
  from legacy direct scoring, which can still match two unknown inputs.
- `validate_metric` context-only success is not readiness. Check mode, scope,
  execution/resources first; then actual typed evidence and associated Group
  diagnostics. Related traces are not repeated runs or labeled datasets.
- Group compatibility is an exact reviewed allowlist, not inference from fields.
  Tool comparisons require capture/identity/order checks; per-turn metrics need
  genuine measurements. All other Group configurations remain excluded.
- JSON contract versioning is independent of package versioning. Never serialize
  providers, credentials, arbitrary instance state, source payloads or exception
  strings. UI reasons use stable codes/static messages and safe coordinates.
  Resolve contracts server-side; client JSON is not authorization.
- Cover current-configuration parity, JSON round trips, no-I/O/scorer traps,
  unknown/empty/invalid evidence, nested runtime types, all-skipped composites,
  Group exclusions and concurrency. Retain Trace/Span/Group assembly regressions.

## Core Types Reference

### Golden (authored data)

```python
@dataclass
class Golden:
    input: str | dict | list
    expected: str | dict | list | None = None
    context: list[str] | None = None
    expected_tools: list[str] | None = None
    metadata: dict[str, Any] | None = None
    tags: dict[str, str] | None = None
```

### EvalCase (what metrics receive)

```python
@dataclass
class EvalCase:
    input: str | dict | list
    output: str | dict | list
    expected: str | dict | list | None = None
    context: list[str] | None = None
    messages: list[Message] | None = None
    tool_calls: list[ToolCall] | None = None
    expected_tools: list[str] | None = None
    expected_tool_calls: list[ToolCall] | None = None
    latency_ms: float | None = None
    token_count: int | None = None
    input_tokens: int | None = None
    output_tokens: int | None = None
    cost_usd: float | None = None
    retry_count: int | None = None
    confidence: float | None = None
    tags: dict[str, str] | None = None
    metadata: dict[str, Any] | None = None
    runs: list["EvalCase"] | None = None
```

`input_tokens`/`output_tokens` are the target's token split. `PromptTarget` populates them automatically from whatever the underlying `BaseLLM.generate()` records (via `collect_token_usage()`); `HttpTarget`/`StreamingHttpTarget` populate them from the response body via `input_tokens_path`/`output_tokens_path` JSONPath config. For `StreamingHttpTarget`, these paths resolve against the *whole* SSE stream, not only the answer payload — usage typically arrives in a separate trailing event (e.g. `model_usage`/`done`), so any numeric field the answer payload lacks is recovered by scanning the other events (latest match wins). A configured path that resolves to a non-numeric or out-of-range value is dropped with a logged warning rather than silently ignored. `None` means "no usage was observed" — never coerce to `0`.

### Token usage capture (`llm/usage.py`, `core/runner.py`)

Token accounting is per-`asyncio`-task, not global: `collect_token_usage()` is a context manager that scopes a `ContextVar`-backed collector to the current task, and LLM providers (`OpenAILLM`, `AnthropicLLM`, `HarnessAILLM`) call `record_token_usage(input_tokens=..., output_tokens=...)` inside `generate()`/`generate_json()`. This keeps concurrent judge calls that share one `BaseLLM` instance (e.g. under `asyncio.gather` in `a_evaluate`) from cross-contaminating each other's counts.

- `a_evaluate()` wraps each metric's `a_measure()` call in `collect_token_usage()` and, if any usage was recorded, writes it to `score.metadata["input_tokens"]`/`["output_tokens"]` (via `setdefault`, so a metric that sets these explicitly wins).
- `HarnessAILLM._record_gateway_usage()` is defensive by design: it runs inline in a live judge call, so a malformed `/chat` response must never raise — it's wrapped in `contextlib.suppress(Exception)` plus best-effort int coercion, and silently no-ops on any unrecognized response shape.

### Message (conversation turn)

```python
@dataclass
class Message:
    role: str
    content: str | None = None
    tool_calls: list[ToolCall] | None = None
    latency_ms: float | None = None
    token_count: int | None = None
    cost_usd: float | None = None
    metadata: dict[str, Any] | None = None
    retrieval_context: list[str] | None = None
    expected: str | None = None
```

### ToolCall (tool/function invocation)

```python
@dataclass
class ToolCall:
    name: str
    input: dict[str, Any] | None = None
    output: str | dict | None = None
```

### Score

```python
@dataclass
class Score:
    name: str
    value: float           # 0.0 to 1.0
    threshold: float       # pass/fail threshold
    passed: bool           # auto-computed: value >= threshold (not in constructor)
    reason: str | None = None
    metadata: dict[str, Any] | None = None
    created_at: datetime   # auto-set to UTC now
```

### BaseMetric

```python
class BaseMetric(ABC):
    name: str
    threshold: float
    dimension: Dimension   # CORRECTNESS, GROUNDEDNESS, SAFETY, TRAJECTORY, PERFORMANCE

    @abstractmethod
    def measure(self, eval_case: EvalCase) -> Score: ...

    async def a_measure(self, eval_case: EvalCase) -> Score:
        """Async variant. Override for I/O-bound metrics. Default calls measure()."""
        return self.measure(eval_case)
```

### ReliabilityMetric (for multi-run)

```python
class ReliabilityMetric(BaseMetric):
    k: int  # number of runs expected

    @abstractmethod
    def measure_runs(self, eval_case: EvalCase) -> Score:
        """Evaluate across eval_case.runs. Called by measure()."""

    def measure(self, eval_case: EvalCase) -> Score:
        if eval_case.runs:
            return self.measure_runs(eval_case)
        return Score(name=self.name, value=0.0, threshold=self.threshold,
                     reason="No runs provided")
```

### SafetyMetric (for safety — never averaged)

```python
class SafetyMetric(BaseMetric):
    dimension = Dimension.SAFETY
```

## Dependencies

**Core**: `deepdiff>=7.0`, `jsonschema>=4.0`, `jsonpath-ng>=1.6`, `pyyaml>=6.0`, `protobuf>=6.31.1,<8`
**LLM**: `openai>=1.40`, `anthropic>=0.60` — optional `[llm]`
**OTLP**: `opentelemetry-sdk>=1.20`, `opentelemetry-exporter-otlp-proto-grpc>=1.20`, `opentelemetry-exporter-otlp-proto-http>=1.20` — optional `[otlp]`
**Similarity**: BLEU is dependency-free and included in the core install; `[similarity]` remains a compatibility no-op
**Harness**: `httpx>=0.27`, `pyjwt>=2.14.0` — optional `[harness]`
**Benchmarks**: `httpx>=0.27` — optional `[benchmarks]` (datasets fetched from HuggingFace Hub)
**Langfuse**: `langfuse>=2.0,<4` — optional `[langfuse]`
**Dev (Poetry group)**: `pytest>=8.0`, `ruff==0.15.12`, `pytest-cov`, `pytest-asyncio`, `pre-commit`, `build`
