"""
Budget enforcement: token counting + cost gating.

Before every Claude API call the orchestrator calls count_tokens().
If the projected count exceeds MAX_CONTEXT_TOKENS_PER_QUERY, the memory
pipeline compresses the context before the call is made.
If the accumulated session cost >= MAX_SESSION_COST_USD, BudgetExhaustedError
is raised and the agent halts cleanly.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

import anthropic

from config.settings import (
    ANTHROPIC_API_KEY,
    CLAUDE_MODEL,
    MAX_CONTEXT_TOKENS_PER_QUERY,
    MAX_SESSION_COST_USD,
    PRICE_INPUT_PER_TOKEN,
    PRICE_OUTPUT_PER_TOKEN,
)


class BudgetExhaustedError(Exception):
    pass


@dataclass
class BudgetTracker:
    max_context_tokens: int = MAX_CONTEXT_TOKENS_PER_QUERY
    max_cost_usd: float = MAX_SESSION_COST_USD

    session_input_tokens: int = 0
    session_output_tokens: int = 0
    call_log: list[dict] = field(default_factory=list)

    _client: anthropic.Anthropic = field(init=False, repr=False)

    def __post_init__(self) -> None:
        self._client = anthropic.Anthropic(api_key=ANTHROPIC_API_KEY)

    # ── Cost ──────────────────────────────────────────────────────────────────

    @property
    def session_cost_usd(self) -> float:
        return (
            self.session_input_tokens * PRICE_INPUT_PER_TOKEN
            + self.session_output_tokens * PRICE_OUTPUT_PER_TOKEN
        )

    @property
    def remaining_budget_usd(self) -> float:
        return max(0.0, self.max_cost_usd - self.session_cost_usd)

    # ── Guards ────────────────────────────────────────────────────────────────

    def check_budget(self) -> None:
        """Raise BudgetExhaustedError if session cost has hit the limit."""
        if self.session_cost_usd >= self.max_cost_usd:
            raise BudgetExhaustedError(
                f"Session cost ${self.session_cost_usd:.5f} reached "
                f"${self.max_cost_usd:.2f} limit"
            )

    def fits_in_context(self, token_count: int) -> bool:
        return token_count <= self.max_context_tokens

    # ── Token counting ────────────────────────────────────────────────────────

    def count_tokens(
        self,
        messages: list[dict],
        system: str,
        tools: list[dict],
    ) -> int:
        """
        Use the Anthropic token-counting endpoint (real tokenizer, not an estimate).
        Returns the input token count for the proposed call.
        """
        response = self._client.messages.count_tokens(
            model=CLAUDE_MODEL,
            system=system,
            tools=tools,  # type: ignore[arg-type]
            messages=messages,  # type: ignore[arg-type]
        )
        return response.input_tokens

    # ── Recording ─────────────────────────────────────────────────────────────

    def record_usage(self, usage: Any, label: str = "") -> None:
        """Call after every client.messages.create() response."""
        self.session_input_tokens += usage.input_tokens
        self.session_output_tokens += usage.output_tokens
        self.call_log.append(
            {
                "label": label,
                "input_tokens": usage.input_tokens,
                "output_tokens": usage.output_tokens,
                "cumulative_cost_usd": self.session_cost_usd,
            }
        )

    # ── Display ───────────────────────────────────────────────────────────────

    def status_line(self) -> str:
        return (
            f"tokens={self.session_input_tokens}in/{self.session_output_tokens}out "
            f"| cost=${self.session_cost_usd:.5f}/${self.max_cost_usd:.2f}"
        )
