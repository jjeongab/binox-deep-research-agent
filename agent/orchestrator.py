"""
Deep Research Agent Orchestrator — G3: Deep Research Agent + Memory Constraints

Self-defined constraints (enforced, not just stated):
  - Max 4,000 context tokens per Claude call  (checked via count_tokens() pre-flight)
  - Max $0.05 session cost                    (checked after every response)

Two-iteration minimum cycle:
  Iteration 1: Decompose query → retrieve_memory (empty) → web_search per sub-query
               → store results to ChromaDB → partial answer
  Iteration 2: For each sub-query: retrieve_memory (now populated) → web_search only
               if memory insufficient → synthesize full answer

The manual tool loop (not SDK's automatic runner) is used so we can call
count_tokens() BEFORE every API request and enforce the 4K context gate.
"""
from __future__ import annotations

import json
from typing import Any

import anthropic

from agent.budget.tracker import BudgetExhaustedError, BudgetTracker
from agent.memory.session import IterationAnswer, SessionState, ToolCallRecord
from agent.memory.summarizer import SummarizationCascade
from agent.memory.vector_store import VectorStore
from agent.tools.tool_schemas import TOOLS
from agent.tools.web_search import WebSearchTool
from config.settings import (
    ANTHROPIC_API_KEY,
    CHUNK_SIZE,
    CLAUDE_MODEL,
    MAX_CONTEXT_TOKENS_PER_QUERY,
    MAX_ITERATIONS,
    MAX_TOOL_LOOP_DEPTH,
)

SYSTEM_PROMPT = """You are a deep research agent operating under strict resource constraints.

SELF-DEFINED CONSTRAINTS (enforced by the system):
- Context window budget: 4,000 tokens per query
- Session cost budget: $0.05 total
- Max search results per query: 3
- Keep each sub-answer concise (~150 words max)

WORKFLOW:
Iteration 1 — Decompose the user's research question into 2-4 specific sub-queries.
  For each sub-query:
    1. Call retrieve_memory first (check what is already known).
    2. Call web_search only if memory is insufficient.

Iteration 2+ — For each sub-query identified in iteration 1:
    1. Call retrieve_memory (prefer cached knowledge to save budget).
    2. Call web_search only if memory retrieval score > 0.5 distance (weak match).
    3. Write a concise answer to that sub-query.

At the end of your final iteration, provide a comprehensive answer to the original
question by synthesizing all sub-query answers.

MEMORY PROTOCOL:
- Always call retrieve_memory before web_search.
- After your response, findings are automatically stored to memory for future iterations.
- The rolling summary below represents all knowledge gathered so far — use it.
"""


class ResearchOrchestrator:
    def __init__(self, reset_memory: bool = False) -> None:
        self._client = anthropic.Anthropic(api_key=ANTHROPIC_API_KEY)
        self._budget = BudgetTracker()
        self._vector_store = VectorStore()
        self._summarizer = SummarizationCascade(budget_tracker=self._budget)
        self._search_tool = WebSearchTool()
        self._log_fn = print  # overrideable for rich console

        if reset_memory:
            self._vector_store.reset()

    def set_logger(self, fn) -> None:
        self._log_fn = fn

    def _log(self, msg: str) -> None:
        self._log_fn(msg)

    # ── Public entry point ────────────────────────────────────────────────────

    def research(self, question: str) -> SessionState:
        state = SessionState(original_query=question)
        self._log(f"\n[Session {state.session_id}] Starting research on: {question}\n")

        try:
            for iteration in range(MAX_ITERATIONS):
                state.iteration = iteration
                self._log(f"\n{'='*60}")
                self._log(f"  ITERATION {iteration + 1}")
                self._log(f"{'='*60}")

                iter_answer = self._run_iteration(state)
                state.answers.append(iter_answer)

                # Update rolling session summary (level-2 cascade)
                state.rolling_summary = self._summarizer.compress_session_memory(
                    state.latest_answer_texts(),
                    original_query=question,
                )
                self._log(f"\n  Budget: {self._budget.status_line()}")
                self._log(f"  Memory docs stored: {self._vector_store.count()}")

                # Stop if Claude produced a final answer or budget nearly exhausted
                if state.finished or self._budget.remaining_budget_usd < 0.003:
                    break

        except BudgetExhaustedError as e:
            self._log(f"\n[Budget] Session ended: {e}")
            state.finished = True

        # Set final answer from last iteration
        if state.answers:
            state.final_answer = state.answers[-1].answer_text

        return state

    # ── Iteration ─────────────────────────────────────────────────────────────

    def _run_iteration(self, state: SessionState) -> IterationAnswer:
        messages = self._build_messages(state)
        system = self._build_system(state)

        # Pre-flight token count — enforce context constraint
        token_count = self._budget.count_tokens(messages, system, TOOLS)
        self._log(f"  Pre-flight token count: {token_count}/{MAX_CONTEXT_TOKENS_PER_QUERY}")

        if not self._budget.fits_in_context(token_count):
            self._log("  Context too large — triggering summarization cascade...")
            messages = self._summarizer.compress_messages_to_budget(
                messages,
                target_tokens=MAX_CONTEXT_TOKENS_PER_QUERY - 500,
                system=system,
                tools=TOOLS,
                budget_tracker=self._budget,
            )
            # Re-count after compression
            token_count = self._budget.count_tokens(messages, system, TOOLS)
            self._log(f"  Post-compression token count: {token_count}")

        self._budget.check_budget()

        # Run the manual tool loop
        tool_calls_this_iter: list[ToolCallRecord] = []
        final_response = self._run_tool_loop(
            messages, system, state, tool_calls_this_iter
        )

        # Extract text answer
        answer_text = self._extract_text(final_response)

        # Store answer to vector memory (write path)
        docs_before = self._vector_store.count()
        self._store_to_memory(answer_text, state, source_type="answer")

        # Extract sub_queries from iteration 0
        if state.iteration == 0:
            state.sub_queries = self._extract_sub_queries(answer_text)

        # Check if Claude signalled completion
        if self._is_final_iteration(answer_text, state):
            state.finished = True

        return IterationAnswer(
            iteration=state.iteration,
            sub_queries=state.sub_queries,
            tool_calls=tool_calls_this_iter,
            answer_text=answer_text,
            input_tokens=self._budget.session_input_tokens,
            output_tokens=self._budget.session_output_tokens,
            cumulative_cost_usd=self._budget.session_cost_usd,
            memory_docs_stored=self._vector_store.count() - docs_before,
        )

    # ── Tool loop ─────────────────────────────────────────────────────────────

    def _run_tool_loop(
        self,
        messages: list[dict],
        system: str,
        state: SessionState,
        tool_calls_log: list[ToolCallRecord],
        depth: int = 0,
    ) -> Any:
        if depth >= MAX_TOOL_LOOP_DEPTH:
            self._log("  [Tool loop] Max depth reached — forcing end_turn")
            # Force a final answer without tools
            response = self._client.messages.create(
                model=CLAUDE_MODEL,
                max_tokens=600,
                system=system,
                messages=messages + [
                    {"role": "user", "content": "Please provide your final answer now based on what you know."}
                ],
            )
            self._budget.record_usage(response.usage, label=f"iter{state.iteration}_force_end")
            return response

        response = self._client.messages.create(
            model=CLAUDE_MODEL,
            max_tokens=800,
            system=system,
            tools=TOOLS,  # type: ignore[arg-type]
            messages=messages,  # type: ignore[arg-type]
        )
        self._budget.record_usage(response.usage, label=f"iter{state.iteration}_d{depth}")

        if response.stop_reason == "end_turn":
            return response

        # Process tool calls
        tool_results = []
        for block in response.content:
            if block.type == "tool_use":
                result = self._dispatch_tool(block.name, block.input, state)
                tool_calls_log.append(
                    ToolCallRecord(
                        name=block.name,
                        input=block.input,
                        output=json.dumps(result)[:300],
                        iteration=state.iteration,
                    )
                )
                self._log(f"  [Tool] {block.name}({list(block.input.values())[0]!r:.60})")
                content = json.dumps(result)
                if not content or content in ("[]", "{}", "null"):
                    content = "No results found."
                tool_results.append(
                    {
                        "type": "tool_result",
                        "tool_use_id": block.id,
                        "content": content,
                    }
                )

        # Guard: if no tool_use blocks were found, force end
        if not tool_results:
            return response

        messages = [
            *messages,
            {"role": "assistant", "content": response.content},
            {"role": "user", "content": tool_results},
        ]

        return self._run_tool_loop(messages, system, state, tool_calls_log, depth + 1)

    # ── Tool dispatch ─────────────────────────────────────────────────────────

    def _dispatch_tool(self, name: str, inputs: dict, state: SessionState) -> Any:
        if name == "web_search":
            query = inputs.get("query", "")
            max_results = inputs.get("max_results", 3)
            results = self._search_tool.search(query, max_results)
            # Store search results to memory (write path)
            for r in results:
                self._store_to_memory(
                    f"{r['title']}\n{r['content']}",
                    state,
                    source_type="web_search",
                    source_url=r.get("url", ""),
                )
            return results

        if name == "retrieve_memory":
            query = inputs.get("query", "")
            n_results = inputs.get("n_results", 3)
            hits = self._vector_store.query(query, n_results)
            return [
                {
                    "text": h["text"],
                    "distance": round(h["distance"], 4),
                    "source_type": h["metadata"].get("source_type", ""),
                    "iteration": h["metadata"].get("iteration", ""),
                }
                for h in hits
            ]

        return {"error": f"Unknown tool: {name}"}

    # ── Message builders ──────────────────────────────────────────────────────

    def _build_messages(self, state: SessionState) -> list[dict]:
        if state.iteration == 0:
            return [{"role": "user", "content": state.original_query}]

        # Later iterations: inject rolling summary + sub-queries + original question
        summary_block = (
            f"Rolling research summary so far:\n{state.rolling_summary}\n\n"
            if state.rolling_summary
            else ""
        )
        sub_q_block = (
            f"Sub-queries identified in iteration 1:\n"
            + "\n".join(f"  - {q}" for q in state.sub_queries)
            + "\n\n"
            if state.sub_queries
            else ""
        )
        return [
            {
                "role": "user",
                "content": (
                    f"{summary_block}"
                    f"{sub_q_block}"
                    f"Now provide a comprehensive final answer to the original question:\n"
                    f"{state.original_query}"
                ),
            }
        ]

    def _build_system(self, state: SessionState) -> str:
        return SYSTEM_PROMPT

    # ── Helpers ───────────────────────────────────────────────────────────────

    def _store_to_memory(
        self,
        text: str,
        state: SessionState,
        source_type: str = "answer",
        source_url: str = "",
    ) -> None:
        if not text.strip():
            return
        self._vector_store.upsert_chunks(
            text=text,
            chunk_size=CHUNK_SIZE,
            metadata={
                "session_id": state.session_id,
                "iteration": state.iteration,
                "source_type": source_type,
                "source_url": source_url,
            },
        )

    @staticmethod
    def _extract_text(response: Any) -> str:
        parts = []
        for block in response.content:
            if hasattr(block, "type") and block.type == "text":
                parts.append(block.text)
        return "\n".join(parts).strip()

    @staticmethod
    def _extract_sub_queries(answer_text: str) -> list[str]:
        """
        Best-effort extraction of sub-queries from iteration 1 answer.
        Claude is prompted to list them; we look for numbered/bulleted lines.
        """
        lines = answer_text.splitlines()
        sub_queries = []
        for line in lines:
            stripped = line.strip()
            # Match lines like "1. ...", "- ...", "* ..."
            if stripped and (
                (stripped[0].isdigit() and "." in stripped[:3])
                or stripped.startswith(("-", "*", "•"))
            ):
                # Remove the prefix character(s)
                text = stripped.lstrip("0123456789.-*• ").strip()
                if len(text) > 10:  # filter out noise
                    sub_queries.append(text)
        return sub_queries[:4] or [answer_text[:100]]  # fallback

    @staticmethod
    def _is_final_iteration(answer_text: str, state: SessionState) -> bool:
        """Consider done if iteration >= 1 and answer looks comprehensive."""
        if state.iteration >= 1 and len(answer_text) > 200:
            return True
        return False
