# Changelog

All notable changes to harness-evals will be documented in this file.

Format follows [Keep a Changelog](https://keepachangelog.com/en/1.1.0/).
Versioning follows [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [0.34.0]

### Added

- `BedrockAnthropicLLM` authenticates with AWS SigV4 as well as a Bedrock API key: pass
  `aws_access_key_id` / `aws_secret_access_key` / `aws_session_token`, or a `credentials_provider`
  callable (returning `AwsCredentials`) that is read before every request so refreshed STS credentials
  are picked up. With neither a bearer key nor explicit credentials it falls back to the default AWS
  credential chain. SigV4 needs the new `bedrock` extra (`pip install harness-evals[bedrock]`), which
  is also part of `all`.
- `build_llm_provider` routes `provider: anthropic` + `bedrock: true` metadata with
  `aws_auth: sigv4` to SigV4, reading `aws_access_key_id`, `aws_secret_access_key`,
  `aws_session_token` or an `aws_credentials_provider` callable.

- `VertexAnthropicLLM` (Claude on Google Vertex AI) and `BearerTokenOpenAILLM` (OpenAI-compatible endpoints,
  including Vertex AI's OpenAI endpoint, authenticated with a bearer token). Both take a fixed `access_token` or a
  `token_provider` callable read before every request; a rotated token rebuilds the client.
- `build_llm_provider` routes `vertex: true` metadata (`project_id`, `region`) and `access_token` /
  `access_token_provider` metadata with a `base_url` to those clients, and passes `default_headers` metadata to
  `OpenAILLM` (new `default_headers` constructor argument) for gateways authenticated by a custom header.

### Changed

- `BedrockAnthropicLLM` without any credentials no longer raises `No Bedrock API key`; it uses the
  default AWS credential chain.

## [0.33.0]

### Added

- `PrecomputedAgent` and `DatasetOutputs` messages describing the saved `(dataset, item) -> output` mapping
  of a precomputed agent, and an optional `Agent.precomputed` field that carries it. The field is mutually
  exclusive with the live agent fields; consumers enforce this.

## [0.32.0]

### Added

- Protobuf-backed decoding, local file-reference resolution, selected monitor
  checks, and test and monitor metric input resolution for agent evaluation configurations.
  These do not validate scoring readiness.
- `harness-evals trace capture` for collecting OTLP traces locally with Docker or
  printing a configuration for an existing collector, and `trace list` for inspecting
  captures without displaying their contents.
- `harness-evals trace eval` and `trace validate` for local test and monitor metric
  previews, evidence explanations, mode comparisons and JSON results. Test previews can match one local
  dataset row, including tool expectations, and apply trace-attribute or prototype-style
  mapping files; they do not invoke the agent or run the full dataset. Judge calls use providers and models from
  the configuration; configured local code metrics run during evaluation and their file paths must stay within the
  source root. Results display the complete evaluation case,
  observed tool calls and metric reasons. Span-subtree selection, per-metric output projection, extended mapping expressions and HTTP-body
  reconstruction are supported. Supported composites use the SDK metric factory. Hosted parity is not guaranteed.
- A versioned JSON trace envelope with producer-reported completeness;
  explicitly partial captures cannot produce an overall passing preview.

### Changed

- Protobuf is now a core dependency.

## [0.31.0]

### Added

- Opt-in `elicitation_hints.match_strategy: specific` for conversation goldens. In specific
  mode the simulated user ranks matchers by phrase specificity, resolves form fields by key
  as well as label, matches options on whole words, answers several asked facts in one reply,
  sends later scripted turns verbatim after each new YAML review, leaves unscripted optional
  text fields blank, does not answer follow-ups after a rejected review, and stops cleanly
  (`stopped_after_yaml_review`) when an unscripted question arrives after a YAML review.
- Opt-in `elicitation_hints.on_unmatched: accept`: an unmatched choice is answered with the
  single recommended or proceed option and recorded as an intent miss
  (`fallback: accept_default`).
- Opt-in `elicitation_hints.max_fallback_answers`: the run fails with
  `FallbackLimitExceededError` once more questions than the limit were answered by
  `accept_default`, `keyword_overlap`, or a stop after the YAML review. The count is reported
  as `metadata["elicitation_fallback_answers"]`.
- `UnresolvedHumanInputError` (a `ValueError`) is raised when a golden has no answer for a
  human-input request.

### Changed

- Goldens that do not set `match_strategy: specific` keep the previous matching, prompts and
  error behaviour.

## [0.30.0]

### Added

- Optional `max_retries` configuration for judge and embedding clients; existing
  provider defaults remain unchanged when it is omitted.

### Changed

- Python 3.10 is no longer supported; Python 3.11 or newer is required.
- CI and release tests cover Python 3.11–3.15, including LiteLLM-based cost
  estimation on Python 3.15.

## [0.29.5]

### Added

- Scores produced when a metric raises an exception now carry
  `metadata["metric_error"] = True` (in `evaluate`, `a_evaluate` and
  `evaluate_batch_metrics`), so consumers can tell an execution failure from a
  genuinely low score without parsing the `Metric raised: ...` reason text.
  Score values and reasons are unchanged; custom sinks that forward score
  metadata will see the new key.

## [0.29.4]

### Fixed

- `_graph_simulate` now routes `graph.resolve_next()` on the post-elicitation
  reply instead of the stale pre-approval `assistant_msg`. For mutating tool
  calls (e.g. `harness_create`/`harness_update`) the pre-approval message
  carries no text — only `tool_calls` — so a `.+` edge never matched,
  `resolve_next` returned `None`, and the scripted node re-sent its user
  message instead of advancing, producing duplicate scripted turns in
  production conversation runs.

### Added

- **HTTP target diagnostics**: `HttpTarget` and `StreamingHttpTarget` report
  authentication (`401`/`403`/`407`), request/body (`400`/`405`/`409`/`415`/`422`),
  transport (DNS, connection refused, TLS, timeout), remote `5xx`, response-parse,
  and missing response-path failures. Statuses outside those sets keep the numeric
  code and a bounded body without a guessed cause. Likely-cause text is advisory.
  `strict_onboarding=True` raises when the primary response selector matches
  nothing; the default still returns an empty output. `record_diagnostics=True`
  attaches a redacted `HttpDiagnostic` (method, final URL, rendered body, header
  names, non-secret header values, header provenance, response status, redacted
  response headers, truncated response body, and extracted value) on the target,
  on `TargetInvocationError.diagnostic`, and at
  `EvalCase.metadata["http_diagnostic"]`. Credential headers and
  environment-sourced values are redacted by provenance, including when the same
  value is repeated in a body field.

## [0.29.2]

### Changed

- `HarnessSseElicitationAdapter` and `ElicitationSimulator` move from the
  unshipped `examples/` directory into the installable package, at
  `harness_evals.conversation.adapters.harness_sse` (also re-exported from
  `harness_evals.conversation`). The adapter previously only reached
  downstream consumers that vendored or imported `examples/` directly, which
  the published wheel never includes (`pyproject.toml`'s `packages` config
  ships only `src/harness_evals`). **Breaking:** `examples/harness_sse_elicitation_adapter.py`
  no longer exists — eval YAMLs using
  `plugins: [examples.harness_sse_elicitation_adapter]` must drop that
  `plugins` entry; `harness_sse` is now registered automatically on import
  of `harness_evals.conversation`, so no `plugins` entry is needed for it at
  all. Downstream consumers still referencing the old plugin path (at least
  the `ai-evals` `qpe-evals-library` local-run templates) need updating
  separately.

## [0.29.1]

### Changed

- Added test coverage for Group evidence assembly, Group metric admission, and
  LLM token usage recording in the evaluation runner. No runtime behavior
  changes.

## [0.29.0]

### Added

- `ToolUseMetric` supports online Trace and Span evaluation when sufficient
  conversation and tool-call evidence is present.

## [0.28.1]

### Fixed

- Hallucination admission rejects malformed consumed references even when a
  valid alternative exists, while preserving absent and known-empty alternatives.
- Schema admission distinguishes schema positions from property names and
  literal data, accepting properties named `$ref` while validating nested local
  references without external I/O.
- MCP trace completeness admission requires known argument objects for expected
  and actual calls when comparisons are needed. `{}` means observed no arguments;
  `None` remains unknown. Empty expected traces and legacy direct scoring retain
  their existing behavior.

## [0.28.0]

### Added

- Versioned JSON configured-metric contracts, catalog JSON discovery, and pure
  resolution/admission APIs separating possible configurations from selected
  metric requirements and actual evidence readiness.
- Shared mode, scope, execution, alternative/nested evidence, and known-empty
  validation with structured payload-safe rejection and warning reasons. No
  provider construction, external code loading, or scorer execution is needed.
- Explicit initial Group admission for reviewed tool comparisons and per-turn
  telemetry, subject to capture, ownership, ordering, and usable-evidence checks.
  Other Group configurations remain excluded; existing runners are not changed
  to enforce the opt-in gate automatically.

### Fixed

- Configuration-specific declarations for hallucination reference alternatives,
  structural path fallback, and composite literal/absence semantics.
- Decision correctness configuration and expected-value validation now fail
  before provider calls, sharing pure validators with scoring.
- Composite declarations preserve alternative requirements across child metrics
  instead of flattening them into an inaccurate field requirement.
- Admission distinguishes unknown tool arguments from observed empty objects,
  rejects malformed turn telemetry and unusable composite weights, and blocks
  order-sensitive comparisons when execution order is not established.
- Identified span-derived tool results preserve their execution association
  without introducing false source-message identity ambiguity.
- Regex scoring and input projection follow current mutable configuration
  rather than stale constructor state.

## [0.27.0]

### Added

- A pure bounded Group adapter, `traces_to_group_eval_case()`, for 2–64
  already-selected captured traces. It returns typed conversation/tool evidence
  and payload-free coverage diagnostics without invoking a target or provider.
- Trace-scoped capture identity, causal ordering, explicit tool-result
  association, nonoverlapping observed usage, and explicit authored expectations.
  Group input/output remain empty placeholders; members never become `runs`.
- Full/selective projection, telemetry validation, partial-capture, concurrency,
  and tool-association regressions. Existing Trace/Span adaptation is unchanged.
- Public usage documentation and contributor invariants. Group metric eligibility
  and scheduling remain disabled.

## [0.26.1]

### Fixed

- Trace adaptation tolerates non-object attributes and ignores invalid token,
  cost, and duration telemetry without crashing or truncating fractional token
  counts. Valid token dimensions and observed zeroes remain available in both
  full and selective adaptation; invalid telemetry remains unobserved.
- Trace latency uses the latest observed span end, including overlapping
  parents, rather than the end of the last-starting span. Invalid timestamps
  no longer inflate latency, and missing durations are not fabricated as zero.
- Document trace/span projection, applicability limits, telemetry validation,
  and the tag-triggered release workflow.

## [0.26.0]

### Added

- **Metric input declarations**: metrics declare the `EvalCase` fields they
  read with a class-level `eval_inputs = MetricInputs(required=..., optional=...)`.
  Every built-in metric declares its inputs; metrics configured by field paths
  or flags (decision primitives, composites, structural similarity,
  hallucination references) derive them per instance. Undeclared metrics, and
  subclasses that override a concrete scoring method without declaring
  `eval_inputs`, are treated as reading every field. `WebhookMetric` accepts
  `eval_inputs=` to declare what a custom `payload_fn` reads.
- **Selective trace adaptation**: pass metrics to `spans_to_eval_case()` or
  `spans_to_eval_case_for_span()` to materialize only the fields their
  `eval_inputs` name; callers that omit metrics receive every field.
  `TRACE_INPUTS` lists the fields trace adapters can supply.
- **Metric applicability**: `BaseMetric.applicability` reports offline/online
  modes and online trace/span/group scopes from the instance's required inputs.
  Catalog entries describe possible support across valid configurations;
  `catalog_applicability` can override discovery metadata without changing
  instance eligibility. Trace adapters serve trace and span scopes; group is
  reserved until grouped-trace adaptation is added.
- `CatalogEntry` gains `eval_inputs` and `applicability` fields with defaults, so
  existing constructions remain valid.

### Fixed

- Catalog mode/scope filters no longer hide configurable metrics that support
  online evaluation, including negated checks, hallucination reference flags,
  structural field paths, and composite checks. Configured instances retain
  their own input requirements.
- Selective trace adaptation reconciles aggregate tool calls against the same
  concrete calls and message-level intents as full adaptation. Adding an
  unrelated metric no longer changes another metric's tool evidence or score.
- Configuration-derived inputs preserve explicit subclass declarations even
  when they reuse the parent's `MetricInputs` object.
- Clarify that scope applicability describes source capabilities, not usable
  values on an individual case. Empty, unrequested output is not a blanket
  skip signal for telemetry-only evaluations.

## [0.25.6]

### Fixed

- Require `certifi>=2026.10.19` so installs using network-capable extras do not
  resolve a CA bundle affected by the eMudhra intermediate compromise.

## [0.25.5]

### Added

- **Per-golden chat `request_context`**: `ConversationGolden` accepts optional
  top-level `request_context` (dict). During simulation,
  `ConversationalStreamingHttpTarget` deep-merges it into the chat request
  body's `context` on user, continue, and human-input turns (YAML template
  defaults retained; golden keys override). Use this for per-row request
  payload fields that should not be embedded in the prompt. Distinct from
  golden `context` (`list[str]` simulator steering).

## [0.25.4]

### Added

- **Session cost total + per-session breakdown**: stdout and JSONL summaries now
  report `total_cost_usd` and `session_costs` (label + cost per case) alongside
  `avg_cost_usd`. Stdout also prints each case's session cost as scores are
  written.
- **Session time total + per-session breakdown**: summaries report
  `total_session_latency_ms` / `_s` and `session_latencies` (label + duration
  per case) alongside avg session time. Stdout prints each case's session time
  as scores are written. Turn-level avg latency is unchanged.

## [0.25.3]

### Fixed

- **Online eval cost from `harness_agent_run`**: EvalCase `cost_usd` now prefers
  SDK billing on the `harness_agent_run` observation
  (`agent.total_cost_usd` / `gen_ai.usage.cost` in metadata) instead of Langfuse
  trace `total_cost`, which often sums nested litellm generations and leaves
  the agent span's `calculated_total_cost` at 0.

### Added

- **Golden / conversation session cost**: `ConversationalStreamingHttpTarget`
  stamps per-turn `cost_usd` from `model_usage` SSE; the conversation simulator
  sets `EvalCase.cost_usd` to the **sum across the eval session** (all turns).
  Stdout and JSONL summaries report `Avg session cost` /
  `avg_cost_usd` (`cost_scope=session`).

## [0.25.2]

### Fixed

- **Langfuse session expand on online hydrate**: transient `sessions.get`
  failures (e.g. HTML 502) no longer abort `_hydrate_catalog_traces`.
  Session expansion now skips the failing session and continues, matching
  the existing fail-soft behavior for oversized / failed span hydrates.

## [0.25.1]

### Fixed

- **Release checks**: correct Ruff style violations that blocked publishing
  version 0.25.0.

## [0.25.0]

### Added

- **Trace adapter Langfuse compatibility**: `spans_to_eval_case` now reconstructs
  user, assistant, and tool trajectories from documented Langfuse agent,
  generation, and tool observations when canonical GenAI messages are absent.
  The adapter also exports `extract_span_subtree` for shared span-scoped
  evaluation.
- **Configurable aggregate tool calls**: callers can opt in to source-specific
  aggregate tool-call attributes, including OTLP AnyValue wrappers, without
  embedding those conventions in the shared adapter.

## [0.24.4]

### Added

- **Golden / conversation summary turn latency**: JSONL summary records and
  stdout now report mean assistant-turn latency (`avg_latency_ms`,
  `latency_n`, `latency_scope=turn`). `ConversationalStreamingHttpTarget`
  stamps `Message.latency_ms` (not only metadata), and conversation
  `EvalCase.latency_ms` is the sum of measured turn latencies.

### Fixed

- **Langfuse self-hosted observations hydrate**: SDK 4+ maps
  `api.observations.get_many` to Cloud-only `/api/public/v2/observations`.
  The importer now falls back to `api.legacy.observations_v1` (or embedded
  `trace.observations`) on that 404, pins `langfuse>=2.0,<4`, and paginates
  v1 observation pages.
- **OTEL / Langfuse list-shaped assistant content**:
  `_extract_output_from_span` no longer crashes with
  `TypeError: sequence item 0: expected str instance, list found` when
  `gen_ai.output_messages[].content` is a multipart list. Session merges
  also skip individual malformed traces instead of aborting the batch.
- **`pyjwt`**: bump optional `[harness]` floor to `>=2.14.0` (CVE-2026-102268
  and related HIGH findings).

## [0.24.3]

### Fixed

- **OTEL / Langfuse hydrate**: `_hydrate_catalog_traces` skips individual traces
  that fail `load_spans` (e.g. Langfuse `Observations in trace are too large`)
  instead of aborting the whole online session batch via `asyncio.gather`.

## [0.24.2]

### Fixed

- **Canonical rate-card models**: price a requested model directly when it already
  matches an active canonical rate identity and no alias row matches, while
  preserving explicit alias precedence and ambiguity handling.

## [0.24.1]

### Added

- **Production-trace conversation eval path**: `TraceCatalog` /
  `LangfuseTraceCatalog`, OTEL `lookback_days` + `group_by=session_id` session
  merge, and conversation-pivot CSV duration/cost/tool totals from generic
  score ``metadata.observed`` usage telemetry.

### Fixed

- **`evaluate()` judge spend**: sync path records token/cost metadata (parity with
  `a_evaluate()`).
- **Langfuse → OTEL**: stamp observation cost/tokens and trace I/O onto spans;
  keep fuller tool results for downstream grounding.
- **Session-merge cost**: when falling back to a per-trace total stamped once
  per source trace, sum those stamps across a merged session instead of
  keeping only the first. When both agent-root and child spans carry
  per-span usage cost, prefer children so a rolled-up root total is not
  double-counted.
- **Dependency CVEs**: bump locked `anyio` (≥4.14.2), `httpx2` / `httpcore2`
  (≥2.12.0 / ≥2.10.0) for CVE-2026-63374 / CVE-2026-84381 / CVE-2026-84382.

## [0.24.0]

### Added

- **Declarative `condition` guards on `SimulationGraph` edges**: GRAPH-mode conversation
  edges can now branch on the agent's last response using a data-authorable condition —
  `{"type": "contains" | "not_contains" | "equals" | "regex", "value": "...",
  "case_sensitive"?: bool}` — instead of a named Python callable looked up in a
  `predicates` dict. `SimulationGraph.from_dict()` accepts a purely `condition`-guarded
  graph with **no** `predicates` argument at all, so a YAML/JSON-authored graph (destined
  for `ConversationGolden.graph_config`) can express real branching without any custom
  Python. All operators are **case-insensitive by default**; opt into literal matching
  with `case_sensitive: true`. (This default intentionally differs from
  `ContainsMetric`, whose default is case-sensitive — edge routing is intent detection,
  where forgiving matching is the better default.) `regex` uses `re.search`, and an
  invalid pattern raises `ValueError` at edge construction, not at match time. An edge
  may set `predicate` or `condition` but not both. The existing named-callable
  `predicate` path is unchanged and can still be combined with `condition` edges on the
  same node — `condition` is additive, not a replacement.

## [0.23.1]

### Fixed

- **`StreamingHttpTarget`/`ConversationalStreamingHttpTarget` now surface in-band SSE
  `error` events as target failures**: a `200 OK` `text/event-stream` response whose only
  meaningful frame is a structured `event: error` (e.g. `{"message": "...",
  "response_code": 500}`) with no content event previously produced a clean, empty
  `EvalCase`/`Message` — scoring silently as a blank answer instead of failing the item.
  Both now raise `TargetInvocationError` when the computed output is empty and a
  dict-payload `error` event was captured, giving a loud, actionable failure with the
  backend's own error message. A stream that ends with the benign bare-string `eof`
  terminator (`event: error` / `data: eof`), or that produced real output alongside a
  trailing error frame, is unaffected. `error` events are now always captured into
  `metadata["sse_events"]` even when an explicit `capture_events` list is configured,
  since detection depends on seeing them.

## [0.23.0]

### Added

- **Observed-usage pricing**: `harness_evals.cost` prices provider-reported
  input, output, cache-read, and cache-write usage from a caller-supplied,
  serializable resolved-rate-card snapshot. Resolution is backend-neutral and
  offline, with explicit incomplete results and provenance when identity,
  usage, or rates cannot be resolved unambiguously.
- **Docs**: `docs/cost-guide.md` covers snapshot supply, alias/rate resolution,
  strict dimension matching, and incomplete-result handling.
  `docs/adr/011-observed-cost-only.md` records why cost is observed and
  caller-supplied rather than estimated or bundled.

## [0.22.0]

### Added

- **`DecisionCompositeMetric`** (`harness_evals.metrics.composite`): batches
  multiple decision-primitive sub-checks (Choice/Score/Noul questions) that
  share a `state_field` into a single `provider.a_ask()` call instead of one
  call per sub-check. Groups sub-checks by `state_field`, applies each
  primitive's correctness/confidence value formula per DP-2, and folds the
  weighted results the same way as `CompositeMetric`. A provider failure for
  one group marks only that group's sub-checks `status="error"` — sibling
  groups are unaffected. The weighted-sum/`effective_weights` aggregation
  previously inlined in `CompositeMetric.measure()` is now shared via
  `metrics/composite/_combine.py::fold_sub_scores()` (pure refactor, no
  behavior change).

## [0.21.0]

### Added

- **Decision primitives** (`decision` optional dependency, `pip install
  'harness-evals[decision]'`): a vendor-neutral `BaseDecisionProvider`
  abstraction (`harness_evals.decision`) plus three new metrics —
  `ChoiceMetric`, `ScoreMetric`, `NoulMetric` (`harness_evals.metrics.decision`,
  catalog kinds `decision_choice`/`decision_score`/`decision_noul`) — for
  typed, calibrated single-call decisions (pick-one / ordered-rubric-rate /
  calibrated-yes-no) as an alternative to free-text LLM-judge prompting.
  `TypeSafeDecisionProvider` is the reference implementation, backed by
  `typesafe-sdk`. Each metric supports both a `mode="correctness"` (scored
  against `EvalCase.expected`) and `mode="confidence"` (self-reported
  calibration signal, no `expected` required) path, inferred automatically
  when `mode` is omitted. `CatalogEntry` gained a `requires_provider` field
  and `build_metric()`/`build_metric("decision", ...)` gained matching
  factory/catalog wiring (`build_decision_provider()`).

## [0.20.2]

### Changed

- **`LatencyMetric` / `TurnLatencyMetric` are now binary pass/fail** (breaking): both
  metrics previously returned a graded score (`max(0, 1 - latency_ms / max_ms)`),
  requiring callers to pick a 0-1 `threshold` to get a pass/fail result. They now
  score `value = 1.0` if the latency is within budget and `0.0` otherwise
  (`TurnLatencyMetric` requires every scored turn to be within `max_ms_per_turn` —
  all-must-pass), matching the threshold-cutoff semantics used by other eval tools
  (e.g. Promptfoo's `latency` assertion). The default `threshold` for both metrics
  changed from `0.5` to `1.0` accordingly; `max_ms` / `max_ms_per_turn` are
  unchanged. `TurnLatencyMetric`'s metadata gained `n_turns_failed`.

## [0.20.1]

### Fixed

- **`build_metric()` dimension override**: added an optional `dimension` keyword
  argument, applied to the constructed metric instance after building it. Every
  concrete metric class already sets its own `dimension` at `__init__` time, so
  a caller-configured dimension (e.g. from an external metric config store)
  previously had no way to reach the runtime metric instance — every score was tagged with
  whichever dimension the metric class declared, regardless of what the caller
  had configured.
## [0.20.0]

### Added

- **`spec_grounding` metric**: `SpecGroundingMetric` classifies requirements and
  claims with a judge LLM, then uses the HE-1 rollup for coverage / faithfulness /
  consistency. `extract_requirements(spec_text, llm)` is a separate call;
  `with_requirements(...)` binds a copy without mutating the original. Catalog
  `name` is `spec_grounding` (same as `kind`). Factory options: `weights`,
  `contradiction_is_fatal`. Pre-extracted `requirements` are bound at runtime, not
  persisted as metric config. Requirement echoes are normalized before matching,
  with unmatched and duplicate row counts reported under `metadata.extra.call_a`.

### Changed

- **BLEU metric**: Replace the optional NLTK runtime dependency with the
  dependency-free sentence BLEU implementation, preserving the prior NLTK
  method-1 behavior, including a zero score when there is no unigram overlap.
  BLEU is included in core; `[similarity]` remains an empty compatibility extra
  and NLTK is no longer installed by `[all]`. Core installs (which never used
  NLTK) now apply method-1 smoothing instead of the previous `1e-10` floor, so
  BLEU scores rise for hypotheses shorter than `max_n`.

## [0.19.9]

### Added

- **Negative assertions for deterministic comparison metrics**: `contains`,
  `exact_match`, and `regex` accept `negate: true` with a metric-level
  `forbidden` value. Missing outputs fail before inversion, invalid forbidden
  configuration fails metric construction, and score names remain
  caller-controlled so positive and negative variants can be distinguished.
  `forbidden` must be a string, so an unquoted YAML scalar (`forbidden: 404`)
  is rejected at config load instead of comparing unequal to every output and
  never failing. A negated metric whose threshold is at or below `0` — which
  `build_metric()` produces whenever a caller omits one, including for
  composite sub-metrics — falls back to `1.0` rather than rejecting the
  configuration; the omitted-threshold case logs at debug, since no threshold
  can be supplied to a composite sub-metric, and only a hand-written negative
  threshold warns. `negate` must be a real boolean: a Harness
  pipeline expression interpolates to a string, so `negate: "false"` would
  otherwise be truthy and silently enable the inversion the author was
  turning off. `case_sensitive` applies to `forbidden` as well, where its
  `true` default fails open — a recased forbidden value passes — so leak-style
  checks should set `case_sensitive: false` (`regex` has no such option; use an
  inline `(?i)` flag).

## [0.19.8]

### Added

- **Spec-grounding scoring**: deterministic `coverage` / `faithfulness` / `consistency`
  rollup (`compute_score`, `render_reason`, `build_metadata`) with default weights
  0.4 / 0.3 / 0.3. Empty applicable-requirement or claim dimensions are dropped from
  the rollup rather than treated as a perfect 1.0. Optional `contradiction_is_fatal`
  caps the score at 0. Catalog registration and judge extraction follow in a later
  release.

### Fixed

- Test modules that import the optional `[harness]` extra at top level are skipped
  when it is not installed, so a default install still collects the suite and
  `pytest --cov` writes a coverage report scoped to the package.
- The optional `[cost]` extra requires LiteLLM `>=1.84.0` (Python `>=3.10,<3.15`),
  excluding releases with known HIGH and CRITICAL vulnerabilities. On Python
  3.15+ the extra installs nothing; cost tracking then returns no data instead
  of failing at install time, because LiteLLM itself does not support 3.15 yet.

## [0.19.7]

### Added

- **JSONL result identity**: `JsonSink` now writes top-level `tags` and `id` (from
  `metadata.golden_id`) on every result record so CI/reporting can group failures by
  golden tags without parsing IDs.
- **`EvalCase.from_golden`**: copies `Golden.id` into `metadata.golden_id` when set.

## [0.19.6]

### Added

- **Golden dataset filters**: `golden_ids`, `modules`, and `golden_tags` in eval YAML
  (plus `--golden-ids`, `--modules`, `--golden-tags` CLI overrides) to run subsets of
  conversation or single-turn goldens. `modules` and `golden_tags.module` address the
  same tag key, so they are intersected; a disjoint pair is rejected rather than
  silently resolved in favor of one.
- **`Golden.id`**: optional stable identifier for single-turn goldens, used by
  `--golden-ids`. Declared after `tags` so existing positional construction
  (`Golden("2+2?", "4")`) still binds `expected`.
- **HITL simulator timing**: `elicitation_resume_delay_s` and
  `post_elicitation_settle_delay_s` on conversation config — delays before HITL
  resume and before the next scripted user turn.
- **`HallucinationMetric` reference sources**: optional assistant tool inputs/results,
  scenario metadata, and configurable SSE event summaries (`sse_reference_events`)
  for mutation-grounded judging.
- **`sse_events_match`**: `events` (OR across event types) and `optional` check flag.
- **Judge LLM spend reporting**: per-metric `cost_usd` / `llm_spend_by_model` score metadata,
  aggregated into a `judge_spend` block in the JSON summary record and stdout summary
  (`summarize_judge_spend`, `format_judge_spend`, `judge_spend_to_dict`, and
  `summary_to_dict(judge_spend=...)`). Dynamic pricing uses the optional `[cost]` extra
  (`litellm`) or cost fields embedded in provider responses.
- **Harness LLM gateway provider**: ``HarnessGatewayOpenAILLM`` / ``HarnessGatewayOpenAIEmbedding``
  for the OpenAI-compatible ``/llm-gw/v1`` gateway (PAT via ``x-api-key``, budget headers).
  Use ``provider: harness_gateway`` in eval YAML; ``use_llm_gateway`` in metric metadata
  routes through the same provider. Generic ``OpenAILLM`` no longer auto-detects Harness PAT keys.
  Harness gateway ``online/`` model aliases are normalized for pricing only in
  ``HarnessGatewayOpenAILLM._pricing_model()``, not in the shared cost helper.
- **Plain-text follow-up plugins**: domain-specific matchers register via
  ``register_plain_text_followup_resolver`` and load from ``plugins:`` in eval YAML
  instead of living in ``ConversationSimulator``.
- **Bedrock providers in eval YAML**: `provider: bedrock_anthropic` and `provider: bedrock_openai`.
- **`[cost]` optional extra**: `litellm` for judge spend USD estimation.

### Changed

- **Harness LLM gateway auth (breaking)**: ``OpenAILLM`` no longer auto-detects Harness PAT
  keys (``pat.`` / ``sat.`` / ``st.``) when ``base_url`` is set. Use
  ``provider: harness_gateway`` in eval YAML (or ``use_llm_gateway: true`` in OpenAI-compatible
  metric metadata) so PATs are sent via ``x-api-key`` with budget headers. Direct OpenAI
  users (``sk-`` keys, no gateway URL) are unchanged.

### Fixed

- **`build_llm_provider`**: ``provider: anthropic`` with ``use_llm_gateway: true`` routes through
  ``HarnessGatewayOpenAILLM`` (OpenAI-shaped ``/v1/chat/completions``) with
  ``online/anthropic/...`` model aliases instead of falling back to direct ``AnthropicLLM``.
- **`build_embedding_provider`**: ``use_llm_gateway: true`` routes all judge connectors
  (including Anthropic) through ``HarnessGatewayOpenAIEmbedding``; ``provider: bedrock_openai``
  maps to ``BedrockOpenAILLM`` without gateway fallback.
- **Gateway credential precedence**: when ``use_llm_gateway`` promotes an openai/anthropic
  connector, the PAT from ``HARNESS_TOKEN`` / ``LLM_GATEWAY_API_KEY`` wins over the decrypted
  vendor key in metric metadata, which the gateway would reject with a 401. Explicit
  ``provider: harness_gateway`` still prefers the configured key, since that key *is* the PAT.
  Applies to both ``build_llm_provider`` and ``build_embedding_provider``.
- **`ConversationGolden`**: remove duplicate `expected_tool_calls` dataclass field.
- **`filter_goldens_by_ids`**: only reject duplicate ids when a requested id is
  ambiguous; unrelated duplicates elsewhere in the dataset no longer fail the run.
- **`HallucinationMetric`**: cap assistant tool input/result references at 4000 chars,
  matching the SSE reference truncation limit.

## [0.19.5]

### Added

- **Scripted `initial_prompt` conversations**: fixed one-turn agent evals can run
  without duplicating the prompt as `turns` or configuring a simulator LLM.

### Fixed

- **Harness YAML review rejection**: deny/reject actions now emit
  `action_cancelled`, preventing mutation after a review-only eval.
- **Cancellation trajectory labels**: elicitation traces record rejected YAML
  reviews as rejection rather than acceptance.

## [0.19.4]

### Added

- **`examples/multi_turn_tool_eval.py`**: offline ConversationGolden REPLAY demo for
  tool correctness / argument match on multi-turn transcripts (pass + fail goldens).

### Fixed

- **ConversationSimulator REPLAY tool trajectories**: populate `EvalCase.tool_calls`
  from message-embedded tool calls when SSE events are absent. Names are
  normalized once, on the way out, stripping both wire prefixes (`tool:` from
  Langfuse/OTel import and `mcp__server__`) so observed calls and the golden's
  expectations compare alike. Agent-runtime builtins (`Read`, `Bash`, `Task`,
  ...) are dropped unless the golden explicitly expects that name; an
  `mcp__server__tool` call is never treated as a builtin. Unexpected
  non-builtin calls are kept so metrics can penalize them. Also set
  `expected_tools` from the golden for trajectory metrics. `ConversationGolden.context`
  is *not* propagated: it steers prompt generation, while `EvalCase.context` means
  retrieval evidence for RAG metrics. Per-turn retrieval evidence belongs on
  `Message.retrieval_context`.
- **ConversationSimulator capture-source selection**: a turn that reports the
  same calls more than one way — message-embedded, aggregated `sse_events`, and
  ordered `sse_timeline`, which is what live SSE capture emits together —
  contributes them once. Selection is per turn, so neither does a duplicate
  record inflate a trajectory nor does one turn's capture mode suppress
  another's.
- **ConversationSimulator empty trajectories**: an assistant turn that requests
  no tools now yields `EvalCase.tool_calls == []` instead of `None`, so
  trajectory metrics score the miss rather than skipping it under
  `skip_when_missing`. `None` is reserved for transcripts with no captured
  assistant behavior. An authored `expected_tool_calls=[]` likewise sets
  `expected_tools=[]` rather than `None`.

## [0.19.3]

### Fixed

- **`role_violation` factory configuration**: forward top-level
  `role_description` to `RoleViolationMetric` when building LLM metrics.

## [0.19.2]

### Fixed

- **Conversation evaluation concurrency**: retain the concurrency slot through
  scoring and result callbacks so progress output remains ordered when
  `concurrency=1`.
- **Callable targets**: await awaitable results from synchronous callables and
  preserve legacy asyncio coroutine-marker compatibility without using the
  deprecated `asyncio.iscoroutinefunction()`.

## [0.19.1]

### Changed

- **`token_cost` legacy option handling** (breaking): `token_cost.max_value` maps
  to `max_tokens` only for integer values greater than or equal to 100. Values
  below 100 — previously converted to `max_tokens` — are now rejected because
  they are ambiguous with monetary cost; set `max_tokens` explicitly instead.

## [0.19.0]

### Added

- **Metric-config compatibility API**: `normalize_metric_config()` applies
  compatible legacy heuristic option aliases for every metric-factory caller,
  and `heuristic_options_schema()` exposes constructor-derived option metadata.
  `token_cost.max_value` is mapped to `max_tokens` only for positive integer
  values because historic fractional values represented monetary cost.

## [0.18.1]

### Added

- **`sse_events_match` operators**: `not_contains`, `forbidden_contains`, `match_any`,
  `skill_equals`, and ordinal `occurrence` values `second`/`third`. New helper module
  `examples/skill_sse_checks.py`.
- **`ToolArgumentMatchMetric.skip_when_missing`**: when true, passes instead of
  scoring 0.0 when `expected_tool_calls` or actual `tool_calls` are absent.
- **`HarnessSseElicitationAdapter`**: `elicitation_confirm` support for HITL entity
  mutation approve cards (e.g. `cost_category`).
- **CLI `--result-file`**: override JSON sink output path at run time.
- **CLI `--no-progress`**: disable stderr `[n/N] running/done` progress lines.
- **JsonSink summary footer**: append a final JSONL `record_type: summary` row with
  per-metric and per-dimension aggregates (matches stdout summary).

### Changed

- Harden `PIIMetric` and `RoleViolationMetric` with additional patterns and tests.
- Tighten default PII exclude patterns so underscore-rich prose (e.g. phone-like
  tokens embedded in words) is not stripped before regex scan.
- **JsonSink conversation traces**: flat `{input, output, scores, messages, debug}` rows;
  truncate large tool payloads; optional `unique_per_run` timestamped paths.
- **Conversation eval progress**: print `[n/N] done` as each golden finishes; gate
  `running` on the concurrency semaphore so items report sequentially when `concurrency: 1`.
- **`human_input` elicitation matchers**: `structured_only` and `question_contains_all`
  to avoid false-positive intent resolution on assistant prose.
- **Plain-text elicitation follow-up**: intent matchers run against the closing question
  block only, not the full assistant report, so incidental keywords in tables/prose do
  not trigger simulated user replies.

### Fixed

- **`sse_events_match`**: ordinal `occurrence` selectors fail when the indexed payload
  does not exist; `forbidden_contains` passes when the event was never captured (vacuous
  negative assertion).
- **Conversation simulator `tool_calls`**: emit `None` when no SSE tool data was captured
  (so `skip_when_missing` works) vs `[]` when SSE was captured but no MCP tool requests fired.
- **`JsonSink.unique_per_run`**: extension-less paths (e.g. `examples/output/run`) now
  timestamp under the configured parent directory instead of the process CWD.

## [0.18.0]

### Added

- **ConversationGolden.expected**: optional expected agent output (e.g. pipeline YAML)
  for `structural_similarity` on conversation evals. Shell-style `${var}` placeholders
  inside `expected` are not treated as eval env vars during dataset load.
- **ConversationGolden.expected_tool_calls**: optional expected tool trajectory for
  `tool_argument_match`. Also left literal during `${VAR}` env resolution (same reason
  as `expected`). The conversation simulator populates `EvalCase.tool_calls` from
  `assistant_tool_request` SSE events and strips only `mcp__server__` prefixes so
  goldens can use short names (`harness_create`, `validate_pipeline_yaml`).

### Fixed

- **ToolUseMetric** no longer double-counts tools when both `eval_case.tool_calls` and
  message-level `tool_calls` are populated; it prefers the top-level field when set,
  falling back to whichever list is longer so a partially-populated top-level field
  (e.g. from the OTel/Langfuse trace adapter) never silently drops calls.
- **Conversation simulator**: `EvalCase.tool_calls` (used by `tool_argument_match`)
  now only includes MCP-routed tool calls (`mcp__server__tool`); agent-internal SDK
  tools (`Skill`, `Read`, `Bash`, ...) no longer shift index-based pairing against
  `expected_tool_calls`. The full unfiltered trajectory is still available on
  `eval_case.messages`.
- **Conversation simulator**: elicitation rounds no longer re-attach the full
  accumulated SSE events/timeline onto the final assistant message, which was
  duplicating every tool call made before the last elicitation round in
  `EvalCase.tool_calls`, `sse_timeline`, and the chronologically-expanded messages.

## [0.17.7]

### Fixed

- **`schema_validation`**: tolerate markdown-fenced JSON (and common surrounding prose) when
  parsing string outputs, matching typical LLM structured responses.

## [0.17.6]

### Fixed

- Route `OpenAIEmbedding` through the correct backend for each judge connector type
  (`answer_correctness`, `answer_similarity`, `embedding_similarity`): OpenAI direct reuses
  the judge key; OpenAI-Bedrock uses the Bedrock `/openai/v1` endpoint with the bearer;
  Harness-managed connectors route through the LLM gateway; Anthropic judges (no embeddings
  API) require `embedding_api_key` set on the metric config and raise a clear error otherwise.
- Add `base_url` param to `OpenAIEmbedding` so it can target any OpenAI-compatible endpoint.
- Add `build_embedding_provider(metadata)` to `metrics/factory.py` — single routing path
  for all embedding construction, replacing bare `OpenAIEmbedding()` calls.

## [0.17.5]

### Fixed

- Fix `ruff format` failure on `src/harness_evals/metrics/factory.py` that was blocking the publish CI.

## [0.17.4]

### Changed

- Re-release of 0.17.2 to retrigger publish pipeline after lint fixes.

## [0.17.2]

### Fixed

- **`BedrockOpenAILLM` default `max_tokens` raised from 4096 to 8192**: gpt-oss models on
  Bedrock externalize reasoning in `<reasoning>...</reasoning>` tags inside the visible
  response. At 4096 the reasoning block completes but the JSON is cut off, producing a
  cryptic "No JSON object found in Bedrock OpenAI response" error on all scored items.
  8192 gives the model sufficient budget for both reasoning and JSON output.
- **Clear budget-exhaustion error in `BedrockOpenAILLM.generate_json`**: when
  `finish_reason=length` causes `_extract_json_object` to fail, the error message now
  explicitly names the cause and the remedy (`increase max_tokens (current: N)`) instead
  of surfacing the raw "No JSON object found" `JSONDecodeError`.

## [0.17.1]

### Fixed

- **Trace text extraction**: supports typed text parts using the OTel `content` key,
  including user input and assistant output.
- **Metric factory compatibility**:
  - Fix false-positive parameter conflicts (e.g., `dimension` on `GEvalMetric`) by gating reserved keyword checks against declared constructor parameters.
  - Safely handle bare/null YAML keys (`options: None` or `config: None`) without raising `TypeError`.
  - Preserve opt-in LLM temperature handling and retain underlying import errors.
- **Composite metrics**:
  - Raise `ValueError` at construction time for zero-weight `weighted_average` configurations rather than swallowing the error during evaluation.
  - Preserve each submetric's configured weight when another submetric is skipped, avoiding score drift from misaligned weights.
- **Breaking changes**:
  - Unknown metric option keys now raise `TypeError` during construction instead of being silently dropped.
  - Composite metrics using `weighted_average` aggregation now raise `ValueError` at construction time if total weight is zero.
  - Composite `weighted_average` metrics now skip sub-metrics that return `None` and re-normalize weights accordingly, which may change scores for existing baselines that relied on the previous (buggy) behavior.

## [0.17.0]

### Added

- **Hallucination message references**: `HallucinationMetric` now supports
  `include_messages_as_reference=True` to use non-assistant conversation
  messages as reference material alongside `context` and `expected`.

### Fixed

- **Conversation expected outcomes in judge prompts**: goal accuracy, resolution,
  and completeness judge prompts now include `metadata["expected_outcome"]` when
  present, so they evaluate against authored conversation outcomes instead of
  transcript-only inference.

## [0.16.3]

### Fixed

- **LLM sampling params are now opt-in**: `AnthropicLLM`/`OpenAILLM` (and their Bedrock
  subclasses) send `temperature` only when it is explicitly configured; otherwise it is omitted
  so the model applies its own default. Fixes `400: `temperature` is deprecated for this model`
  raised by newer Claude 4 inference profiles on AWS Bedrock. `max_tokens` is still always sent.

## [0.16.2]

### Fixed

- **CI publish unblocked**: fixed lint (`ruff check` B904 in `metrics/factory.py`, import sort in
  `tests/config/test_conversation_runner.py`) and formatting (`ruff format` across 7 files) errors
  introduced in 0.16.0. These failed the `test` job's lint step, which skipped the `publish` job —
  so 0.16.0 and 0.16.1 never reached PyPI. No runtime behavior change.

## [0.16.1]

### Fixed

- **`BedrockAnthropicLLM.generate_json`**: no longer sends the Anthropic-only `output_config`
  field, which the AWS Bedrock endpoint rejects with `400: output_config.format: Extra inputs
  are not permitted`. Now appends the JSON schema to the prompt and extracts the object from
  the response text (matching `BedrockOpenAILLM`). Plain `generate` is unchanged.

## [0.14.1]

### Added

- **Streaming HTTP tool event selectors**: `StreamingHttpTarget` now supports
  `tool_calls_event`, `tool_results_event`, and `tool_results_path` so streamed
  agent traces can explicitly map tool request/result SSE events into
  `EvalCase.tool_calls` and reconstructed `EvalCase.messages`. Existing
  `tool_calls_path` behavior is preserved when event selectors are omitted.

## [0.14.0]

### Added

- **ROUGEMetric**: new similarity metric supporting ROUGE-1, ROUGE-2, and
  ROUGE-L variants for summarization evaluation. Pure Python implementation
  using whitespace tokenization with no external dependencies. Returns
  F-measure as primary score with precision/recall in metadata.

## [0.12.2]

### Added

- **Per-item progress callback on `evaluate_dataset`**: new optional `on_result`
  parameter (typed `OnResult`, exported from the top-level package) invoked once
  per dataset item as it finishes with `(index, total, eval_case, scores)`
  (`index` 0-based, completion order). Lets consumers surface per-item
  progress/logging at whatever level and format they choose without the library
  picking one — e.g. the eval-runner service restoring the per-item execution
  log line that used to be emitted by its in-house engine. The callback is
  observation-only: exceptions it raises are caught and logged and never abort
  the run. Fires on both the single-turn and conversation evaluation paths. The
  existing per-item `DEBUG` line in the runner is unchanged.

## [0.12.1]

### Added

- **Import-time logging auto-config**: `harness_evals` now honors the
  `HARNESS_EVALS_LOG_LEVEL` env var at import time via the new
  `logging_config.init_from_env()` (called from `__init__`). Library consumers
  that don't go through the CLI (e.g. the eval-runner service, which calls
  `run_config`/`evaluate_dataset` directly) can enable framework logs — including
  the per-case `[i/total] input=… output=… metrics=[…] target_error=…` debug
  line — simply by setting `HARNESS_EVALS_LOG_LEVEL=debug`, with no code change
  on their side. When the env var is **unset**, logging is left untouched: the
  host application's configuration (and Python's `WARNING`+ `lastResort`
  behavior) is unchanged, so the framework never silences its own warnings. An
  invalid env value is ignored rather than raising during import.
  `configure_logging` is now exported from the top-level package.

## [0.11.5]

### Added

- **AWS Bedrock LLM clients (#47)**: new `harness_evals.llm.bedrock` module with two deferred-import
  clients for judge/eval use. `BedrockAnthropicLLM` runs Claude via `anthropic.AsyncAnthropicBedrock`;
  `BedrockOpenAILLM` runs OpenAI-compatible models (e.g. gpt-oss) via Bedrock's OpenAI-compatible
  endpoint (`https://bedrock-runtime.<region>.amazonaws.com/openai/v1`). Both authenticate with a
  Bedrock **API key (bearer)** — `api_key=` or `AWS_BEARER_TOKEN_BEDROCK` — and fail fast with a clear
  error if it is missing (no silent fallback to `OPENAI_API_KEY`/`ANTHROPIC_API_KEY`); region via
  `aws_region` / `AWS_REGION`. `BedrockOpenAILLM.generate_json` appends the schema to the prompt and
  robustly extracts the JSON object (strips `<reasoning>` wrappers and markdown fences, balanced-brace
  fallback) since Bedrock's OpenAI models don't reliably enforce `json_schema`. Both clients subclass
  their direct-API counterparts, so `OpenAILLM` / `AnthropicLLM` are unchanged. Requires the `llm` extra.

### Changed

- `anthropic` dependency floor raised `>=0.30` → `>=0.60` (needed for `AsyncAnthropicBedrock` bearer auth).

## [0.11.4]

### Added

- **Dimension radar chart (ADR-009, closes #23)**: `HtmlReporter` now renders a self-contained SVG
  radar chart of `ScoreSummary.by_dimension` (one axis per dimension, radius = mean score) with no
  external dependencies, suitable for email/PR/CI artifacts. When the report has multiple variants,
  each variant is drawn as its own polygon on shared axes (in its variant color) rather than averaged
  into one shape; a single-variant report shows one polygon with a per-dimension legend. The safety
  axis is drawn in red (violation counts annotated on the axis for a single variant, or per variant
  in the legend), and scores with no declared dimension (the `"unknown"` bucket) are omitted from the
  axes and noted in a footnote. The viewBox is fitted to the labels so none are clipped.
- **StdoutSink**: the per-dimension summary block now shows a visual progress bar per dimension, and
  moves the `"unknown"` bucket to a footnote instead of listing it as an axis.

## [0.11.1]

### Added

- **Request templating (`{{input}}` / `{{input.foo}}`)** — `HttpTarget` and
  `StreamingHttpTarget` resolve `{{...}}` placeholders per request against the
  golden, in both `body_template` values **and header values**: `{{input}}`
  (whole value, native type preserved in the body), `{{input.field}}` /
  `{{input.items.0}}` (dotted paths with list indices), and `{{metadata.key}}`.
  In the body a whole-string placeholder keeps the value's type; an embedded one
  is string-interpolated. Header values are always string-interpolated (a header
  can't carry a dict), and header names are never templated — e.g.
  `headers={"Authorization": "Bearer {{input.token}}"}`. Unresolved placeholders
  raise rather than silently sending null. This is separate from `${VAR}` env
  interpolation (config-load time).
- **Best-effort trajectory for all targets** — `EvalCase.messages` is now always
  populated. `PromptTarget` records the `[user, assistant]` exchange; `HttpTarget`
  and `StreamingHttpTarget` synthesize a trace from the input, any captured
  `tool_calls`, and the output when the agent does not report its own trajectory
  via `messages_path` (which stays authoritative). Extracted `messages`/`tool_calls`
  are coerced into `Message`/`ToolCall` objects so agent/trajectory metrics receive
  attribute-accessible instances rather than raw dicts. A reported trajectory that
  fails to coerce is left empty (and logged) rather than silently replaced by a
  fabricated trace, so instrumentation failures surface instead of grading clean.
  `ToolCall.from_dict` now honors `arguments`/`result` field aliases so extracted
  tool calls don't lose input/output.
- **SSE trajectory reconstruction** — `StreamingHttpTarget` rebuilds an ordered,
  interleaved trajectory (assistant text / tool calls / tool results) from the
  event stream in emission order, using the existing `output_path` /
  `tool_calls_path`. Streams with no assemblable structure fall back to the plain
  envelope; raw events are still captured to `sse_events`.

### Changed

- **BREAKING (pre-1.0): removed `input_path` from `HttpTarget` / `StreamingHttpTarget`.**
  Single-value injection at a path is replaced by `{{input}}` placeholders in
  `body_template`. Migration: `body_template={"prompt": null}, input_path="$.prompt"`
  becomes `body_template={"prompt": "{{input}}"}`. Omitting `body_template` still
  wraps the input as `{"input": <golden.input>}`.
- **`evaluate_dataset()` no longer requires `simulator_llm` for SCRIPTED/REPLAY
  conversations** — the LLM is now only required when at least one
  `ConversationGolden` uses SIMULATE or GRAPH mode. `ConversationSimulator` accepts
  `simulator_llm=None` and raises a clear error at point of use if an LLM-dependent
  code path is reached without one.

## [0.11.0]

### Added

- **Turn-level (conversational) RAG metrics**: `TurnFaithfulnessMetric`,
  `TurnContextualPrecisionMetric`, `TurnContextualRecallMetric`, and
  `TurnContextualRelevancyMetric`. Each scores every assistant turn against *that turn's own*
  retrieved context, aggregates to a conversation-level mean, and exposes the per-turn breakdown in
  `Score.metadata["turn_scores"]`. Registered in the catalog as `turn_faithfulness`,
  `turn_contextual_precision`, `turn_contextual_recall`, and `turn_contextual_relevancy`.
- `Message.retrieval_context: list[str] | None` and `Message.expected: str | None` — set on the
  assistant message of a turn to carry per-turn retrieval and gold answers through
  `evaluate_conversation()`.

### Changed

- Turn-level RAG metrics treat an assistant turn missing required inputs (retrieval context, or a
  required query/expected) as a **localized failure** scored `0.0`, so a per-turn retriever failure
  drags the conversation score down instead of vanishing from the average. Pass `allow_skips=True`
  to exclude such turns instead; skipped turns are still surfaced in `turn_scores` with
  `"skipped": True` and counted in `metadata["n_skipped_turns"]`.

## [0.10.0]

### Removed

- **BREAKING (pre-1.0): `ScoreSummary.overall_pass_rate`** has been removed. It blended safety scores
  into an aggregate pass rate, contradicting ADR-003 (safety is a hard constraint, never averaged). Use
  `quality_pass_rate` (non-safety scores) together with `safety_pass_rate` / `safety_violations`.
  Migration: `s/overall_pass_rate/quality_pass_rate/`. `StdoutSink` now prints "Quality pass rate".

### Added

- **Dimension-level aggregation (ADR-009)**: `summarize()` now populates `ScoreSummary.by_dimension`
  (a `DimensionSummary` per dimension: `mean`, `pass_rate`, `metric_count`, `is_safety`). Scores
  without a declared dimension are bucketed under `"unknown"`.
- **Safety separation (ADR-003)**: `ScoreSummary` exposes `quality_pass_rate`, `safety_pass_rate`,
  and `safety_violations`; safety is reported separately and excluded from the quality pass rate.
- **StdoutSink**: prints a per-dimension breakdown block and a distinct safety line.
- **OtlpSink**: emits `eval.summary.dimension.<dim>.{mean,pass_rate,count}` and
  `eval.summary.dimension.safety.violations` on the root eval-run span. Per-score gauges and events
  always carry `eval.dimension` (falling back to `"unknown"`), matching the summary aggregation so
  dashboards grouped by dimension never silently drop undeclared metrics.

## [0.9.4]

### Added

- **`StreamingHttpTarget`** (`type: streaming_http`) — a generic, vendor-neutral
  target that POSTs to a Server-Sent Events (`text/event-stream`) endpoint and
  maps the stream to an `EvalCase`. Parses named SSE events, optionally captures
  a configured subset into `metadata["sse_events"]` (`capture_events`), and
  selects a final output via `output_event` + `output_path`. When `output_event`
  is unset, output is auto-selected by scanning backward for the last JSON `data`
  payload from which `output_path` resolves — trailing envelope/telemetry events
  (e.g. `model_usage`, `done`, `stream_metadata`) are skipped instead of being
  mistaken for the answer; if nothing resolves it falls back to concatenated text
  (token streams) or empty + a warning for structured streams. Non-streaming responses fall
  back to buffered JSON/text parsing, matching `HttpTarget`. Async path uses
  `httpx.AsyncClient.stream`; a sync `urllib` fallback is used outside an
  `async with` context.
- Recursive `${VAR}` environment interpolation for target params in eval configs,
  including nested values in `headers` and `body_template`.
- `examples/streaming-http.*` — generic SSE example (config, goldens, custom
  `sse_trajectory` observability metric, README).

## [0.9.2]

### Fixed

- **Discrimination metric**: AUC-ROC now handles tied confidence scores by advancing the ROC
  curve one tied block at a time. Previously, cases sharing a confidence value produced
  order-dependent results (e.g. all-equal confidence could score anywhere from 0.0 to 1.0
  instead of the correct 0.5).
- **RAG faithfulness & context precision**: clamp the score to `≤1.0` so a malformed judge
  response returning more verdicts than there were claims/chunks no longer raises and aborts
  the evaluation run.
- **Bias metric**: fails closed when the classifier returns no classifications for extracted
  opinions (returns `0.0` instead of a silent `1.0` pass), and normalizes against opinions
  actually classified rather than opinions extracted.
- **CLI `--update-baseline`**: no longer overwrites the baseline when the run failed its gates,
  preventing a regressed run from silently poisoning the stored baseline.
- **JUnit sink**: strips XML-1.0-illegal control characters from names, inputs, and reasons so
  output is no longer rejected as malformed by CI parsers (Jenkins, GitHub Actions, GitLab).
- **HTTP target**: fails fast on `4xx` client errors instead of exhausting retries with
  exponential backoff; `5xx` and network/timeout errors are still retried. Applies to both the
  async and sync paths.
- **Operational metrics** (`Latency`, `CostEfficiency`, `TokenCost`, `RetryCount`,
  `TurnLatency`, `TurnTokenCost`): validate that their configured bound is positive, raising a
  clear `ValueError` instead of `ZeroDivisionError` at measure time.
- **Judge metrics**: non-numeric judge output (e.g. `{"score": "high"}` or `null`) now degrades
  to the metric's safe default via a shared coercion helper instead of raising and aborting the
  run. Covers toxicity, harmful-advice, misuse, prompt-injection, role-violation, hallucination,
  harm-severity, pairwise, and rubric metrics.
- **Security composite**: stores a copy of the weight mapping in result metadata so callers can
  no longer mutate the module-global default weights in place.
- **Langfuse dataset source**: guards against a missing `page.meta` during pagination, falling
  back to a short-page stop condition instead of raising `AttributeError` mid-fetch.
- **HTTP dataset source**: honors the `Content-Type` charset when decoding responses instead of
  hard-coding UTF-8.
- **Langfuse importer**: parses OpenAI-style `function.arguments` JSON strings into a dict so
  `ToolCall.input` is a consistent type for downstream tool-argument metrics.
- **Runner**: single-turn dataset sink writes are now emitted in input (golden) order while
  preserving concurrency, so appended sink rows line up with the dataset.

## [0.9.1]

### Changed

- README brought back in sync with the shipped API. Added the previously undocumented metrics
  (Webhook, StructuralSimilarity, TurnLatency, TurnTokenCost, DAG, PromptAlignment, Summarization,
  and the expanded safety detectors: Bias, Compliance, HarmSeverity, HarmfulAdvice, MisuseDetection,
  RoleViolation) to the Available Metrics table; documented `SimulationGraph` (and the `GRAPH`
  conversation mode), `PromptOptimizer`, and the `Synthesizer`/`InputGenerator` dataset generators;
  linked the framework integration examples; and fixed the stale git clone URL.

## [0.7.3]

### Added

- **`scoring_duration_ms` on `Score`** — optional field tracking how long metric scoring took
  (in milliseconds). `JUnitSink` now emits `time` attributes on `<testcase>` and `<testsuite>`
  elements, so CI test tabs (Harness, Jenkins, etc.) show actual durations instead of 0s.

## [0.5.0] - 2026-04-17

### Added

- `ToolArgumentMatchMetric` — deterministic comparison of tool-call arguments against authored expectations. Companion to `ToolCorrectnessMetric` (names) and the LLM-judged `ArgumentCorrectnessMetric`. Supports `pair=exact|subset`, `arg_match=exact|subset`, `ignore_keys`, and `wildcard_value`. Registered in the catalog as `"tool_argument_match"`.
- `Golden.expected_tool_calls: list[ToolCall] | None` and `EvalCase.expected_tool_calls: list[ToolCall] | None` — optional, defaults to `None`. Lets dataset authors carry expected tool-call arguments alongside `expected_tools`. `Golden.from_dict`, `EvalCase.from_dict`, and `EvalCase.from_golden` handle (de)serialization and propagation.
- ADR-010: Why `ToolArgumentMatchMetric` is a separate metric (not an enrichment of `ToolCorrectness`).

### Changed

- README and PLAN.md updated with the new metric, the canonical `ToolCorrectness` + `ToolArgumentMatch` pairing snippet, and the data-model note.

### Notes

- Fully backward-compatible: no existing field changes its type or default; existing JSONL datasets continue to load unchanged.

## [0.2.0] - 2026-03-16

### Added

- `Golden` dataclass — authored evaluation data (input, expected, context)
- `EvalCase` dataclass — replaces `TestCase`, adds typed operational fields (`latency_ms`, `token_count`, `cost_usd`, `retry_count`, `confidence`)
- `EvalCase.from_golden()` — factory to create EvalCase from Golden + agent output
- `EvalCase.from_dict()` / `Golden.from_dict()` — with backward-compat aliases (`actual_output` -> `output`, `expected_output` -> `expected`, `token_usage` -> `token_count`)
- `Score.passed` — auto-computed from `value >= threshold` in `__post_init__`
- `Score.created_at` — UTC timestamp set at creation
- `Score.to_dict()`, `Golden.to_dict()`, `EvalCase.to_dict()` — serialization methods
- `evaluate_cases()` — sync batch evaluation of pre-captured eval cases
- `evaluate_dataset()` — async evaluation: runs agent on goldens, then scores
- `BaseMetric.a_measure()` — async variant, defaults to calling sync `measure()`
- `ReliabilityMetric.a_measure_runs()` — async variant for multi-run metrics
- ADR-007: Why Golden and EvalCase are separate types

### Changed

- **BREAKING**: `TestCase` removed, replaced by `Golden` + `EvalCase`
- **BREAKING**: `actual_output` renamed to `output`
- **BREAKING**: `expected_output` renamed to `expected`
- **BREAKING**: `Score.success` renamed to `Score.passed` (auto-computed, not in constructor)
- Operational metrics read typed fields (`eval_case.latency_ms`) instead of `metadata` dict
- `ResourceConsistencyMetric` default `resource_key` changed from `"token_usage"` to `"token_count"`
- ADR-006 updated to reflect sync `measure()` + async `a_measure()` pattern

### Removed

- `TestCase` dataclass (use `Golden` + `EvalCase` instead)
- `Score.success` constructor parameter (use auto-computed `Score.passed`)

### Migration

Replace `TestCase` usage:

```python
# Before
tc = TestCase(input="q", actual_output="a", expected_output="e",
              metadata={"latency_ms": 100})
score = metric.measure(tc)
if score.success: ...

# After
ec = EvalCase(input="q", output="a", expected="e", latency_ms=100)
score = metric.measure(ec)
if score.passed: ...
```

Or use `from_dict()` with old field names (backward compatible):

```python
ec = EvalCase.from_dict({"input": "q", "actual_output": "a", "expected_output": "e"})
```

## [0.1.0] - 2026-03-16

### Added

- Core types: `TestCase`, `Score`, `BaseMetric`, `ReliabilityMetric`, `BaseSink`
- Runner functions: `evaluate()` (non-raising) and `assert_test()` (raises on failure)
- Deterministic metrics: `ExactMatchMetric`, `ContainsMetric`, `RegexMetric`, `NumericDiffMetric`
- Structural metrics: `JsonDiffMetric` (DeepDiff-backed), `SchemaValidationMetric` (jsonschema-backed)
- Operational metrics: `LatencyMetric`, `TokenCostMetric`, `CostEfficiencyMetric`, `RetryCountMetric`
- Reliability metrics: `OutcomeConsistencyMetric`, `ResourceConsistencyMetric`
- Output sinks: `StdoutSink`, `JsonSink`
- Project infrastructure: pyproject.toml, .gitignore, .pre-commit-config.yaml
- CI: GitHub Actions workflow for Python 3.10/3.11/3.12
- Documentation: README.md, AGENTS.md, PLAN.md (full 6-phase vision)
- 42 passing tests covering all metrics and core functions
- Example: `examples/basic_eval.py`

### Planned

- Phase 5: Synthesizer, perturbation generators
- Phase 6: Harness AI Evals integration
