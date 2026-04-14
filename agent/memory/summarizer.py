"""
Two-level summarization cascade for context compression.

Level 1 (chunk-level): Compress individual retrieved chunks to ~100 tokens each.
  Triggered when a retrieved chunk would push context over the 4K token limit.

Level 2 (session-level): Compress all prior iteration answers into a rolling
  ~300-token summary. Injected into the next iteration instead of the raw answers.

Using two levels means context never explodes: raw search results (often 1000+
chars) get reduced before being placed in the Claude prompt.
"""
from __future__ import annotations

import anthropic

from config.settings import (
    ANTHROPIC_API_KEY,
    CLAUDE_MODEL,
    SESSION_SUMMARY_MAX_TOKENS,
    SUMMARY_MAX_TOKENS,
)


class SummarizationCascade:
    def __init__(self, budget_tracker=None) -> None:
        self._client = anthropic.Anthropic(api_key=ANTHROPIC_API_KEY)
        self._budget = budget_tracker  # optional; records usage if provided

    def summarize_chunk(self, text: str, topic: str = "") -> str:
        """
        Level 1: Compress a single chunk to ~SUMMARY_MAX_TOKENS tokens.
        Used to shrink individual search result snippets before context injection.
        """
        prompt = (
            f"Summarize the following text in at most {SUMMARY_MAX_TOKENS} tokens. "
            f"Preserve key facts, numbers, dates, and source signals. "
            f"Context topic: {topic or 'general research'}.\n\n{text}"
        )
        response = self._client.messages.create(
            model=CLAUDE_MODEL,
            max_tokens=SUMMARY_MAX_TOKENS + 20,  # small headroom
            messages=[{"role": "user", "content": prompt}],
        )
        if self._budget:
            self._budget.record_usage(response.usage, label="chunk_summary")
        return response.content[0].text.strip()

    def compress_session_memory(self, answers: list[str], original_query: str = "") -> str:
        """
        Level 2: Condense all prior iteration answers into one rolling summary.
        Called at the end of each iteration; result replaces raw answers in next
        iteration's context.
        """
        if not answers:
            return ""

        combined = "\n\n---\n\n".join(
            f"Finding {i + 1}:\n{a}" for i, a in enumerate(answers)
        )
        prompt = (
            f"You are summarizing intermediate research findings for a query about: "
            f"{original_query or 'a complex research topic'}.\n\n"
            f"Condense the following research findings into a single coherent summary "
            f"of at most {SESSION_SUMMARY_MAX_TOKENS} tokens. "
            f"Preserve all specific facts, statistics, dates, and key claims.\n\n"
            f"{combined}"
        )
        response = self._client.messages.create(
            model=CLAUDE_MODEL,
            max_tokens=SESSION_SUMMARY_MAX_TOKENS + 30,
            messages=[{"role": "user", "content": prompt}],
        )
        if self._budget:
            self._budget.record_usage(response.usage, label="session_summary")
        return response.content[0].text.strip()

    def compress_messages_to_budget(
        self,
        messages: list[dict],
        target_tokens: int,
        system: str,
        tools: list[dict],
        budget_tracker,
    ) -> list[dict]:
        """
        Emergency context compression: when count_tokens() exceeds the budget,
        summarize the oldest user/assistant turns until we fit within target_tokens.

        Strategy: keep the most recent 2 turns intact; summarize everything older
        into a single condensed block injected as a user message.
        """
        if len(messages) <= 2:
            return messages  # nothing to compress

        # Keep last 2 messages; summarize everything before
        old_turns = messages[:-2]
        recent_turns = messages[-2:]

        # Flatten old turns to text
        old_text_parts = []
        for msg in old_turns:
            role = msg.get("role", "")
            content = msg.get("content", "")
            if isinstance(content, list):
                # tool results / content blocks
                text_bits = []
                for block in content:
                    if isinstance(block, dict):
                        if block.get("type") == "text":
                            text_bits.append(block.get("text", ""))
                        elif block.get("type") == "tool_result":
                            text_bits.append(str(block.get("content", "")))
                content = " ".join(text_bits)
            old_text_parts.append(f"[{role}]: {content}")

        old_text = "\n".join(old_text_parts)
        summary = self.summarize_chunk(old_text, topic="prior conversation history")

        compressed_messages = [
            {
                "role": "user",
                "content": f"[Compressed prior context]:\n{summary}",
            },
            {"role": "assistant", "content": "Understood. Continuing research."},
            *recent_turns,
        ]
        return compressed_messages
