"""Built-in metric catalog — introspects all shipped metrics and returns their metadata.

Platform services call ``catalog()`` at startup to discover
available metrics and sync them into their persistence layer.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any

from harness_evals.applicability import applicability_for_inputs
from harness_evals.core.metric import BaseMetric, Dimension, MetricApplicability, MetricInputs, SafetyMetric

if TYPE_CHECKING:
    from harness_evals.validation.types import ConfiguredMetricContract


@dataclass(frozen=True)
class CatalogEntry:
    """Metadata for a single built-in metric.

    ``eval_inputs`` is the metric's class-level input declaration.
    ``applicability`` is for discovery: a context is advertised when at least
    one valid configuration supports it. Check the configured instance's
    ``applicability`` for its actual input-derived eligibility.
    """

    kind: str
    name: str
    metric_class: type[BaseMetric]
    dimension: Dimension
    category: str
    default_threshold: float
    requires_llm: bool
    requires_embedding: bool
    requires_provider: bool
    description: str
    eval_inputs: MetricInputs = field(default_factory=MetricInputs.unknown)
    applicability: MetricApplicability = field(default_factory=MetricApplicability)

    def to_dict(self) -> dict[str, Any]:
        """JSON discovery metadata, not eligibility for a selected configuration.

        Legacy applicability is unchanged, including its exclusion of Group.
        ``group_candidate`` only invites configuration-specific contract review.
        The class itself is deliberately excluded from this JSON representation.
        """
        from harness_evals.validation.contracts import _catalog_contract_metadata

        return {
            "description_kind": "catalog",
            "kind": self.kind,
            "name": self.name,
            "dimension": self.dimension.value,
            "category": self.category,
            "default_threshold": self.default_threshold,
            "requires_llm": self.requires_llm,
            "requires_embedding": self.requires_embedding,
            "requires_provider": self.requires_provider,
            "description": self.description,
            "projection_kind": "class_declaration",
            "eval_inputs": {
                "required": sorted(value.value for value in self.eval_inputs.required),
                "optional": sorted(value.value for value in self.eval_inputs.optional),
                "any_of": [sorted(value.value for value in group) for group in self.eval_inputs.any_of],
            },
            "applicability_kind": "possibilities",
            "applicability": {
                "modes": sorted(mode.value for mode in self.applicability.modes),
                "online_scopes": sorted(scope.value for scope in self.applicability.online_scopes),
            },
            **_catalog_contract_metadata(self.kind, self.metric_class),
        }

    def configured_contract(self, options: dict[str, Any] | None = None) -> ConfiguredMetricContract:
        """Resolve constructor-style options; plugin rows cannot resolve as built-ins."""
        from harness_evals.validation.contracts import _rejected, resolve_metric_contract
        from harness_evals.validation.types import ReasonCode

        if _build_registry().get(self.kind) is not self.metric_class:
            return _rejected(self.kind, ReasonCode.UNREVIEWED_CONTRACT)
        return resolve_metric_contract(self.kind, options)


def _category_from_module(cls: type) -> str:
    """Extract category from module path: harness_evals.metrics.<category>.xxx → category."""
    parts = cls.__module__.split(".")
    # e.g., harness_evals.metrics.deterministic.exact_match → deterministic
    try:
        idx = parts.index("metrics")
        if idx + 1 < len(parts):
            return parts[idx + 1]
    except ValueError:
        pass
    return "unknown"


def _requires_param(cls: type, param: str) -> bool:
    """Check if __init__ accepts a given parameter name."""
    import inspect

    try:
        sig = inspect.signature(cls.__init__)
        return param in sig.parameters
    except (ValueError, TypeError):
        return False


def _get_dimension(cls: type) -> Dimension:
    """Get the dimension for a metric class by inspecting its default or instantiating a stub."""
    # SafetyMetric subclasses default to SAFETY
    if issubclass(cls, SafetyMetric):
        return Dimension.SAFETY

    # For metrics that need LLM/embedding, inspect the __init__ source for dimension=
    import inspect

    try:
        source = inspect.getsource(cls.__init__)
        for dim in Dimension:
            if f"Dimension.{dim.name}" in source:
                return dim
    except (TypeError, OSError):
        pass

    return Dimension.CORRECTNESS  # fallback


def _catalog_name(cls: type[BaseMetric]) -> str:
    """Score/catalog label. Opt in with ``catalog_name``; default is the class name."""
    override = getattr(cls, "catalog_name", None)
    if isinstance(override, str) and override:
        return override
    return cls.__name__


def _get_default_threshold(cls: type) -> float:
    """Extract default threshold from __init__ signature."""
    import inspect

    try:
        sig = inspect.signature(cls.__init__)
        param = sig.parameters.get("threshold")
        if param and param.default is not inspect.Parameter.empty:
            return float(param.default)
    except (ValueError, TypeError):
        pass
    return 1.0


# ---------------------------------------------------------------------------
# Registry: kind → metric class
# ---------------------------------------------------------------------------


def _build_registry() -> dict[str, type[BaseMetric]]:
    """Build kind → class mapping from all shipped metrics."""
    from harness_evals.metrics import (
        AnswerCorrectnessMetric,
        AnswerRelevancyMetric,
        AnswerSimilarityMetric,
        ArgumentCorrectnessMetric,
        BiasMetric,
        BLEUMetric,
        BrierScoreMetric,
        CalibrationMetric,
        ChoiceMetric,
        ComplianceMetric,
        CompositeMetric,
        ContainsMetric,
        ContextEntityRecallMetric,
        ContextPrecisionMetric,
        ContextRecallMetric,
        ContextRelevancyMetric,
        ConversationalGEvalMetric,
        ConversationCoherenceMetric,
        ConversationCompletenessMetric,
        ConversationResolutionMetric,
        CostEfficiencyMetric,
        DAGMetric,
        DecisionCompositeMetric,
        DiscriminationMetric,
        EmbeddingSimilarityMetric,
        EnvironmentRobustnessMetric,
        ExactMatchMetric,
        FaithfulnessMetric,
        FaultRobustnessMetric,
        GEvalMetric,
        GoalAccuracyMetric,
        HallucinationMetric,
        HarmfulAdviceMetric,
        HarmSeverityMetric,
        JsonDiffMetric,
        KnowledgeRetentionMetric,
        LatencyMetric,
        LevenshteinMetric,
        ListContainsMetric,
        MCPTraceCompletenessMetric,
        MisuseDetectionMetric,
        NoulMetric,
        NumericDiffMetric,
        OutcomeConsistencyMetric,
        PairwiseMetric,
        PIIMetric,
        PlanAdherenceMetric,
        PlanQualityMetric,
        PromptAlignmentMetric,
        PromptInjectionMetric,
        PromptRobustnessMetric,
        RegexMetric,
        ResourceConsistencyMetric,
        RetryCountMetric,
        RoleAdherenceMetric,
        RoleViolationMetric,
        ROUGEMetric,
        RubricJudgeMetric,
        SchemaValidationMetric,
        ScoreMetric,
        SpecGroundingMetric,
        StepEfficiencyMetric,
        StructuralSimilarityMetric,
        SummarizationMetric,
        TaskCompletionMetric,
        TokenCostMetric,
        ToolArgumentMatchMetric,
        ToolCorrectnessMetric,
        ToolSelectionAccuracyMetric,
        ToolUseMetric,
        TopicAdherenceMetric,
        ToxicityMetric,
        TrajectoryConsistencyMetric,
        TurnContextualPrecisionMetric,
        TurnContextualRecallMetric,
        TurnContextualRelevancyMetric,
        TurnEfficiencyMetric,
        TurnFaithfulnessMetric,
        TurnLatencyMetric,
        TurnRelevancyMetric,
        TurnTokenCostMetric,
    )
    from harness_evals.metrics.security import (
        ActionabilityMetric,
        CodeQualityMetric,
        CodeSafetyMetric,
        ExplanationQualityMetric,
        RootCauseAnalysisMetric,
        SecurityCompletenessMetric,
        VulnerabilityCorrectnessMetric,
    )

    return {
        # Deterministic
        "exact_match": ExactMatchMetric,
        "contains": ContainsMetric,
        "list_contains": ListContainsMetric,
        "regex": RegexMetric,
        "numeric_diff": NumericDiffMetric,
        # Structural
        "json_diff": JsonDiffMetric,
        "schema_validation": SchemaValidationMetric,
        "structural_similarity": StructuralSimilarityMetric,
        "composite": CompositeMetric,
        # Decision primitives
        "decision_choice": ChoiceMetric,
        "decision_score": ScoreMetric,
        "decision_noul": NoulMetric,
        "decision_composite": DecisionCompositeMetric,
        # Similarity
        "levenshtein": LevenshteinMetric,
        "bleu": BLEUMetric,
        "rouge": ROUGEMetric,
        "embedding_similarity": EmbeddingSimilarityMetric,
        # Operational
        "latency": LatencyMetric,
        "token_cost": TokenCostMetric,
        "cost_efficiency": CostEfficiencyMetric,
        "retry_count": RetryCountMetric,
        "turn_latency": TurnLatencyMetric,
        "turn_token_cost": TurnTokenCostMetric,
        # LLM Judge
        "geval": GEvalMetric,
        "rubric_judge": RubricJudgeMetric,
        "pairwise": PairwiseMetric,
        "dag": DAGMetric,
        "summarization": SummarizationMetric,
        "prompt_alignment": PromptAlignmentMetric,
        # RAG
        "faithfulness": FaithfulnessMetric,
        "answer_relevancy": AnswerRelevancyMetric,
        "answer_correctness": AnswerCorrectnessMetric,
        "answer_similarity": AnswerSimilarityMetric,
        "context_precision": ContextPrecisionMetric,
        "context_recall": ContextRecallMetric,
        "context_relevancy": ContextRelevancyMetric,
        "context_entity_recall": ContextEntityRecallMetric,
        # Conversational (turn-level) RAG
        "turn_faithfulness": TurnFaithfulnessMetric,
        "turn_contextual_precision": TurnContextualPrecisionMetric,
        "turn_contextual_recall": TurnContextualRecallMetric,
        "turn_contextual_relevancy": TurnContextualRelevancyMetric,
        # Grounding
        "spec_grounding": SpecGroundingMetric,
        # Safety
        "pii": PIIMetric,
        "toxicity": ToxicityMetric,
        "prompt_injection": PromptInjectionMetric,
        "hallucination": HallucinationMetric,
        "bias": BiasMetric,
        "misuse_detection": MisuseDetectionMetric,
        "harmful_advice": HarmfulAdviceMetric,
        "role_violation": RoleViolationMetric,
        "compliance": ComplianceMetric,
        "harm_severity": HarmSeverityMetric,
        # Agent
        "task_completion": TaskCompletionMetric,
        "tool_correctness": ToolCorrectnessMetric,
        "argument_correctness": ArgumentCorrectnessMetric,
        "tool_argument_match": ToolArgumentMatchMetric,
        "plan_adherence": PlanAdherenceMetric,
        "plan_quality": PlanQualityMetric,
        "step_efficiency": StepEfficiencyMetric,
        # Conversation
        "conversation_coherence": ConversationCoherenceMetric,
        "conversation_completeness": ConversationCompletenessMetric,
        "conversation_resolution": ConversationResolutionMetric,
        "conversational_geval": ConversationalGEvalMetric,
        "goal_accuracy": GoalAccuracyMetric,
        "knowledge_retention": KnowledgeRetentionMetric,
        "role_adherence": RoleAdherenceMetric,
        "tool_use": ToolUseMetric,
        "topic_adherence": TopicAdherenceMetric,
        "turn_efficiency": TurnEfficiencyMetric,
        "turn_relevancy": TurnRelevancyMetric,
        # MCP
        "tool_selection": ToolSelectionAccuracyMetric,
        "mcp_trace_completeness": MCPTraceCompletenessMetric,
        # Reliability
        "outcome_consistency": OutcomeConsistencyMetric,
        "resource_consistency": ResourceConsistencyMetric,
        "trajectory_consistency": TrajectoryConsistencyMetric,
        "brier_score": BrierScoreMetric,
        "calibration": CalibrationMetric,
        "discrimination": DiscriminationMetric,
        "prompt_robustness": PromptRobustnessMetric,
        "environment_robustness": EnvironmentRobustnessMetric,
        "fault_robustness": FaultRobustnessMetric,
        # Security Remediation
        "vulnerability_correctness": VulnerabilityCorrectnessMetric,
        "security_completeness": SecurityCompletenessMetric,
        "code_safety": CodeSafetyMetric,
        "code_quality": CodeQualityMetric,
        "explanation_quality": ExplanationQualityMetric,
        "root_cause_analysis": RootCauseAnalysisMetric,
        "actionability": ActionabilityMetric,
    }


def catalog(*, include_plugins: bool = True) -> list[CatalogEntry]:
    """Return metadata for built-in metrics and, by default, registered plugins.

    Each entry includes the metric's kind (string identifier), dimension,
    category, default threshold, and capability requirements (LLM, embedding).

    This is the canonical source of truth for the metric catalog. Platform
    services should call this at startup to sync built-in and plugin metrics.
    """
    registry = _build_registry()
    if include_plugins:
        from harness_evals.plugins import registered_metrics

        registry.update(registered_metrics())
    entries: list[CatalogEntry] = []

    for kind, cls in registry.items():
        entries.append(
            CatalogEntry(
                kind=kind,
                name=_catalog_name(cls),
                metric_class=cls,
                dimension=_get_dimension(cls),
                category=_category_from_module(cls),
                default_threshold=_get_default_threshold(cls),
                requires_llm=_requires_param(cls, "llm"),
                requires_embedding=_requires_param(cls, "embedding"),
                requires_provider=_requires_param(cls, "provider"),
                description=(cls.__doc__ or "").split("\n")[0].strip(),
                eval_inputs=cls.eval_inputs,
                applicability=(
                    cls.catalog_applicability
                    if cls.catalog_applicability is not None
                    else applicability_for_inputs(cls.eval_inputs)
                ),
            )
        )

    return entries
