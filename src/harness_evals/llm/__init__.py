"""Pluggable LLM and embedding interfaces for evaluation metrics."""

from harness_evals.llm.base import BaseLLM
from harness_evals.llm.cache import CachedLLM
from harness_evals.llm.embedding import BaseEmbedding
from harness_evals.llm.usage import TokenUsage, collect_token_usage, record_token_usage

__all__ = [
    "BaseLLM",
    "CachedLLM",
    "BaseEmbedding",
    "TokenUsage",
    "collect_token_usage",
    "record_token_usage",
]

# Provider imports are deferred to avoid hard dependency on openai/anthropic.
# Use: from harness_evals.llm.openai import OpenAILLM
# Use: from harness_evals.llm.anthropic import AnthropicLLM
# Use: from harness_evals.llm.bedrock import BedrockAnthropicLLM
# Use: from harness_evals.llm.bedrock import BedrockOpenAILLM
# Use: from harness_evals.llm.harness_ai import HarnessAILLM
# Use: from harness_evals.llm.openai_embedding import OpenAIEmbedding
