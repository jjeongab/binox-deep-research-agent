"""Session state: tracks everything that happened across iterations."""
from __future__ import annotations

import uuid
from dataclasses import dataclass, field
from datetime import datetime


@dataclass
class ToolCallRecord:
    name: str
    input: dict
    output: str
    iteration: int


@dataclass
class IterationAnswer:
    iteration: int
    sub_queries: list[str]
    tool_calls: list[ToolCallRecord]
    answer_text: str
    input_tokens: int
    output_tokens: int
    cumulative_cost_usd: float
    memory_docs_stored: int
    timestamp: str = field(default_factory=lambda: datetime.utcnow().isoformat())


@dataclass
class SessionState:
    original_query: str
    session_id: str = field(default_factory=lambda: str(uuid.uuid4())[:8])
    iteration: int = 0
    sub_queries: list[str] = field(default_factory=list)
    answers: list[IterationAnswer] = field(default_factory=list)
    rolling_summary: str = ""
    final_answer: str = ""
    finished: bool = False

    def latest_answer_texts(self) -> list[str]:
        return [a.answer_text for a in self.answers]
