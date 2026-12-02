from __future__ import annotations

import json
from typing import Any

from harness_evals.core.eval_case import EvalCase
from harness_evals.core.metric import BaseMetric, Dimension, MetricInput, MetricInputs, ReliabilityMetric
from harness_evals.core.score import Score

_VALID_MODES = ("majority", "bernoulli")
_PARENT_HYDRATED_INPUTS = frozenset(
    {
        MetricInput.EXPECTED,
        MetricInput.CONTEXT,
        MetricInput.EXPECTED_TOOLS,
        MetricInput.EXPECTED_TOOL_CALLS,
    }
)


def _canonicalize_output(output: Any) -> str:
    """Canonical string representation so key-reordered dicts compare equal."""
    if isinstance(output, str):
        return output
    if isinstance(output, (dict, list)):
        try:
            return json.dumps(output, sort_keys=True, ensure_ascii=False, default=str)
        except TypeError:
            return str(output)
    return str(output)


def _resolve_inner_metric(kind: str) -> BaseMetric:
    """Resolve a built-in zero-arg metric by kind without invoking external plugin code."""
    from harness_evals.catalog import _build_registry

    cls = _build_registry().get(kind)
    if cls is None:
        raise ValueError(f"Unknown built-in inner_metric kind {kind!r}")
    try:
        return cls()
    except TypeError as exc:
        raise ValueError(
            f"inner_metric {kind!r} requires runtime provider/arguments; "
            "use OutcomeConsistencyMetric.with_metric(...) for parameterized scorers"
        ) from exc


def _inputs_for_scorer(scorer: BaseMetric | None) -> MetricInputs:
    if scorer is None:
        return MetricInputs(required={MetricInput.RUNS})
    extra_req = scorer.eval_inputs.required & _PARENT_HYDRATED_INPUTS
    extra_opt = scorer.eval_inputs.optional & _PARENT_HYDRATED_INPUTS
    return MetricInputs(required={MetricInput.RUNS, *extra_req}, optional=set(extra_opt))


class OutcomeConsistencyMetric(ReliabilityMetric):
    """Consistency of outcomes across K repeated runs of the same task.

    Supports two ways of comparing runs:

    - ``inner_metric=None`` (default): compares canonicalized ``run.output``
      values (key-sorted JSON for dicts/lists, exact string for text).
    - ``inner_metric="<kind>"`` (or :meth:`with_metric`): evaluates each run
      with an inner metric (e.g. ``"contains"``, ``"exact_match"``,
      ``"json_diff"``) to compare pass/fail outcomes across phrasing variations.

    Supports two aggregation ``mode``s:

    - ``"majority"`` (default): fraction of K runs matching the majority outcome.
    - ``"bernoulli"``: sample variance normalized against maximum Bernoulli
      variance ``0.25 * K / (K - 1)`` (Rabanser et al. ``C_out``), yielding
      ``1.0`` when all runs agree and ``0.0`` on an even pass/fail split when
      comparing binary outcomes.
    """

    eval_inputs = MetricInputs(required={MetricInput.RUNS})

    def __init__(
        self,
        threshold: float = 0.8,
        k: int = 5,
        inner_metric: str | None = None,
        mode: str = "majority",
        **kwargs: object,
    ) -> None:
        if type(mode) is not str or mode not in _VALID_MODES:
            raise ValueError(f"mode must be one of {_VALID_MODES}, got {mode!r}")
        if inner_metric is not None and type(inner_metric) is not str:
            raise TypeError(f"inner_metric must be a metric kind string or None, got {type(inner_metric).__name__}")
        resolved_scorer = _resolve_inner_metric(inner_metric) if inner_metric is not None else None

        super().__init__(
            name="outcome_consistency", dimension=Dimension.CORRECTNESS, threshold=threshold, k=k, **kwargs
        )
        self.inner_metric = inner_metric
        self.mode = mode
        self._scorer: BaseMetric | None = resolved_scorer
        if resolved_scorer is not None:
            self._configure_inputs(OutcomeConsistencyMetric, _inputs_for_scorer(resolved_scorer))

    @classmethod
    def with_metric(
        cls,
        scorer: BaseMetric,
        *,
        mode: str = "majority",
        threshold: float = 0.8,
        k: int = 5,
    ) -> OutcomeConsistencyMetric:
        """Construct an OutcomeConsistencyMetric backed by a pre-built ``BaseMetric`` instance."""
        if not isinstance(scorer, BaseMetric):
            raise TypeError(f"scorer must be a BaseMetric instance, got {type(scorer).__name__}")
        instance = cls(threshold=threshold, k=k, inner_metric=None, mode=mode)
        instance._scorer = scorer
        instance._configure_inputs(OutcomeConsistencyMetric, _inputs_for_scorer(scorer))
        return instance

    def _hydrate_run(self, parent: EvalCase, run: EvalCase) -> EvalCase:
        if run.expected is None and parent.expected is not None:
            return EvalCase(
                input=run.input,
                output=run.output,
                expected=parent.expected,
                context=run.context if run.context is not None else parent.context,
                expected_tools=run.expected_tools if run.expected_tools is not None else parent.expected_tools,
                expected_tool_calls=(
                    run.expected_tool_calls if run.expected_tool_calls is not None else parent.expected_tool_calls
                ),
                messages=run.messages,
                tool_calls=run.tool_calls,
                metadata=run.metadata,
                tags=run.tags,
            )
        return run

    def _score_outcomes(self, outcomes: list[bool], total_runs: int) -> Score:
        n_pass = sum(1 for o in outcomes if o)
        n_fail = len(outcomes) - n_pass
        if self.mode == "bernoulli":
            p = n_pass / len(outcomes)
            # Sample variance s^2 = p*(1-p)*K/(K-1); max possible at p=0.5 is <= 0.25*K/(K-1).
            value = max(0.0, min(1.0, 1.0 - 4.0 * p * (1.0 - p)))
            reason = (
                f"{n_pass} passed and {n_fail} failed across {len(outcomes)} runs (Bernoulli consistency={value:.3f})"
            )
        else:
            majority = max(n_pass, n_fail)
            value = majority / len(outcomes)
            reason = (
                f"{majority} of {len(outcomes)} runs agreed on pass/fail outcome ({n_pass} passed, {n_fail} failed)"
            )

        return Score(
            name=self.name,
            value=value,
            threshold=self.threshold,
            reason=reason,
            metadata={
                "k": total_runs,
                "evaluated_runs": len(outcomes),
                "pass_count": n_pass,
                "fail_count": n_fail,
                "mode": self.mode,
            },
        )

    def _score_canonical_outputs(self, runs: list[EvalCase]) -> Score:
        outputs = [_canonicalize_output(run.output) for run in runs]
        most_common_count = max(outputs.count(o) for o in set(outputs))
        n = len(outputs)
        if self.mode == "bernoulli":
            p = most_common_count / n
            value = max(0.0, min(1.0, 1.0 - 4.0 * p * (1.0 - p))) if p >= 0.5 else 0.0
        else:
            value = most_common_count / n

        return Score(
            name=self.name,
            value=value,
            threshold=self.threshold,
            reason=f"{most_common_count} of {n} runs produced the majority output",
            metadata={"k": len(runs), "unique_outputs": len(set(outputs)), "mode": self.mode},
        )

    def measure_runs(self, eval_case: EvalCase) -> Score:
        runs = eval_case.runs or []
        if len(runs) < 2:
            return Score(
                name=self.name,
                value=0.0,
                threshold=self.threshold,
                reason=f"Cannot measure consistency — need at least 2 runs, but only {len(runs)} provided",
            )

        if self._scorer is not None:
            outcomes: list[bool] = []
            for run in runs:
                s = self._scorer.measure(self._hydrate_run(eval_case, run))
                if s is not None:
                    outcomes.append(s.passed)
            if len(outcomes) < 2:
                return Score(
                    name=self.name,
                    value=0.0,
                    threshold=self.threshold,
                    reason=f"Cannot measure consistency — inner metric produced {len(outcomes)} usable scores (need >= 2)",
                )
            return self._score_outcomes(outcomes, len(runs))

        return self._score_canonical_outputs(runs)

    async def a_measure_runs(self, eval_case: EvalCase) -> Score:
        runs = eval_case.runs or []
        if len(runs) < 2:
            return Score(
                name=self.name,
                value=0.0,
                threshold=self.threshold,
                reason=f"Cannot measure consistency — need at least 2 runs, but only {len(runs)} provided",
            )

        if self._scorer is not None:
            import asyncio

            scores = await asyncio.gather(*[self._scorer.a_measure(self._hydrate_run(eval_case, r)) for r in runs])
            outcomes = [s.passed for s in scores if s is not None]
            if len(outcomes) < 2:
                return Score(
                    name=self.name,
                    value=0.0,
                    threshold=self.threshold,
                    reason=f"Cannot measure consistency — inner metric produced {len(outcomes)} usable scores (need >= 2)",
                )
            return self._score_outcomes(outcomes, len(runs))

        return self._score_canonical_outputs(runs)
