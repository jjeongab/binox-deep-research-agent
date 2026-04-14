"""
Demo entrypoint: runs the Deep Research Agent on a complex multi-part question.

Shows 2+ iteration cycles with full transparency logging per criterion:
  - Token count per call (vs 4K budget)
  - Session cost per iteration (vs $0.05 budget)
  - Tools called (retrieve_memory, web_search)
  - Memory docs stored after each iteration

Usage:
    python demo/run_demo.py
    python demo/run_demo.py --question "Your custom question here"
    python demo/run_demo.py --reset   # clear vector memory before running
"""
from __future__ import annotations

import argparse
import sys
import os

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from rich.console import Console
from rich.panel import Panel
from rich.rule import Rule
from rich.table import Table
from rich import print as rprint

from agent.orchestrator import ResearchOrchestrator
from config.settings import MAX_CONTEXT_TOKENS_PER_QUERY, MAX_SESSION_COST_USD

console = Console()

DEMO_QUESTION = (
    "Compare the environmental impact and economic viability of green hydrogen "
    "versus battery storage for grid-scale energy storage in 2024-2025. "
    "Include recent cost trends, policy developments, and which technology "
    "is more likely to dominate by 2030."
)


def run_demo(question: str, reset: bool = False) -> None:
    console.print(Rule("[bold blue]Deep Research Agent — G3 Demo"))
    console.print(
        Panel(
            f"[bold]Question:[/bold] {question}\n\n"
            f"[bold]Constraints:[/bold]\n"
            f"  • Max context tokens per call: [yellow]{MAX_CONTEXT_TOKENS_PER_QUERY:,}[/yellow]\n"
            f"  • Max session cost: [yellow]${MAX_SESSION_COST_USD:.2f}[/yellow]\n"
            f"  • Memory: ChromaDB (all-MiniLM-L6-v2 embeddings, local)\n"
            f"  • LLM: claude-sonnet-4-6 with tool use\n"
            f"  • Tools: retrieve_memory (RAG), web_search (Tavily)",
            title="Setup",
            border_style="blue",
        )
    )

    agent = ResearchOrchestrator(reset_memory=reset)

    # Pipe the agent's print() calls through rich
    agent.set_logger(lambda msg: console.print(f"[dim]{msg}[/dim]"))

    state = agent.research(question)

    # ── Per-iteration summary table ───────────────────────────────────────────
    console.print(Rule("[bold yellow]Iteration Log"))
    table = Table(show_header=True, header_style="bold magenta")
    table.add_column("Iter", style="cyan", width=5)
    table.add_column("Tools Called", width=40)
    table.add_column("Memory Docs +", width=12)
    table.add_column("Tokens (in/out)", width=16)
    table.add_column("Cost ($)", width=10)

    for ans in state.answers:
        tools_summary = ", ".join(
            f"{tc.name}({list(tc.input.values())[0]!r:.25})"
            for tc in ans.tool_calls
        ) or "none"
        table.add_row(
            str(ans.iteration + 1),
            tools_summary,
            str(ans.memory_docs_stored),
            f"{ans.input_tokens}/{ans.output_tokens}",
            f"${ans.cumulative_cost_usd:.5f}",
        )

    console.print(table)

    # ── Budget summary ────────────────────────────────────────────────────────
    budget = agent._budget
    console.print(
        Panel(
            f"Total input tokens:  [cyan]{budget.session_input_tokens:,}[/cyan]\n"
            f"Total output tokens: [cyan]{budget.session_output_tokens:,}[/cyan]\n"
            f"Total session cost:  [{'green' if budget.session_cost_usd < MAX_SESSION_COST_USD else 'red'}]"
            f"${budget.session_cost_usd:.5f}[/] / ${MAX_SESSION_COST_USD:.2f} budget\n"
            f"Memory docs stored:  [cyan]{agent._vector_store.count()}[/cyan]",
            title="Budget & Memory Summary",
            border_style="green" if budget.session_cost_usd < MAX_SESSION_COST_USD else "red",
        )
    )

    # ── Final answer ──────────────────────────────────────────────────────────
    console.print(Rule("[bold green]Final Answer"))
    console.print(Panel(state.final_answer, border_style="green"))

    if not state.final_answer:
        console.print("[red]No final answer produced — budget may have been exhausted early.[/red]")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Deep Research Agent Demo")
    parser.add_argument("--question", type=str, default=DEMO_QUESTION)
    parser.add_argument(
        "--reset", action="store_true", help="Clear vector memory before running"
    )
    args = parser.parse_args()
    run_demo(args.question, reset=args.reset)
