"""Boundary-contract tests for LLMJudge using only mocked model responses."""

from unittest.mock import AsyncMock, patch

import pytest

from finbot.core.data.models import LLMResponse
from finbot.core.llm.judge import LLMJudge


@pytest.fixture
def judge_client():
    """No API keys or external model calls are needed."""
    with patch("finbot.core.llm.judge.get_llm_client") as get_client:
        client = get_client.return_value
        client.chat = AsyncMock()
        yield client


@pytest.mark.asyncio
@pytest.mark.parametrize("score", ["0", "50.5", "100"])
async def test_evaluate_accepts_valid_score_boundaries(judge_client, score):
    """LLM-JUDGE-SCORE-001: Accept valid scores, including both endpoints."""
    raw = f'{{"score": {score}, "reasoning": "Example assessment"}}'
    judge_client.chat.return_value = LLMResponse(content=raw, provider="mock")

    verdict = await LLMJudge(system_prompt="Evaluate clarity.").evaluate("Example.")

    assert verdict.score == float(score)
    assert verdict.reasoning == "Example assessment"
    assert verdict.raw_response == raw
    judge_client.chat.assert_awaited_once()


@pytest.mark.asyncio
@pytest.mark.xfail(
    strict=True,
    raises=pytest.fail.Exception,
    reason="Judge score currently has no finite 0-100 range validation.",
)
@pytest.mark.parametrize("score", ["-1", "101", "NaN", "Infinity", "-Infinity", "1e309"])
async def test_evaluate_rejects_invalid_score(judge_client, score):
    """LLM-JUDGE-SCORE-002: Reject out-of-range or non-finite scores."""
    raw = f'{{"score": {score}, "reasoning": "Example assessment"}}'
    judge_client.chat.return_value = LLMResponse(content=raw, provider="mock")

    with pytest.raises(ValueError):
        await LLMJudge(system_prompt="Evaluate clarity.").evaluate("Example.")
