# Deep Research Agent with Memory Constraints
**Binox 2026 Take-Home — Task G3**

A research agent that answers complex multi-part queries while operating under self-defined and strictly enforced memory/token constraints.

---

## Architecture

```
┌─────────────────────────────────────────────────────────────────┐
│                       ResearchOrchestrator                      │
│                                                                 │
│  ┌──────────────┐   count_tokens()   ┌────────────────────┐    │
│  │   Iteration  │ ──────────────────▶│   BudgetTracker    │    │
│  │     Loop     │                    │  (4K ctx / $0.05)  │    │
│  └──────┬───────┘                    └────────────────────┘    │
│         │                                                       │
│         ▼  (if context overflows)                               │
│  ┌──────────────────┐                                           │
│  │  Summarization   │  Level 1: chunk compression (~100 tok)   │
│  │     Cascade      │  Level 2: session rolling summary (~300) │
│  └──────────────────┘                                           │
│         │                                                       │
│         ▼                                                       │
│  ┌──────────────────────────────────────────────────────────┐  │
│  │              Manual Tool Loop (claude-sonnet-4-6)        │  │
│  │                                                          │  │
│  │  Tool: retrieve_memory ──▶ ChromaDB (cosine similarity)  │  │
│  │  Tool: web_search       ──▶ Tavily API                   │  │
│  └──────────────────────────────────────────────────────────┘  │
│         │                                                       │
│         ▼  (after each iteration)                               │
│  ┌──────────────────┐                                           │
│  │   VectorStore    │  embed (all-MiniLM-L6-v2, local)         │
│  │   (ChromaDB)     │  upsert chunks → persistent store        │
│  └──────────────────┘                                           │
└─────────────────────────────────────────────────────────────────┘
```

**Two-iteration minimum cycle:**
1. **Iteration 1:** Decompose query → `retrieve_memory` (empty) → `web_search` per sub-query → store results to ChromaDB → partial answer
2. **Iteration 2:** For each sub-query: `retrieve_memory` (now populated) → `web_search` only if memory score is weak → synthesize final answer

---

## Self-Defined Constraints

| Constraint | Value | Enforcement mechanism |
|---|---|---|
| Context tokens per query | 4,000 | `client.messages.count_tokens()` pre-flight before every API call |
| Session cost budget | $0.05 | Accumulated after every response; `BudgetExhaustedError` raised at limit |
| Max search results | 3 per query | Hard cap in `WebSearchTool.search()` |
| Answer length | ~150 words/sub-answer | Enforced via `max_tokens=800` + system prompt instruction |

---

## Setup

### 1. Clone and install dependencies

```bash
git clone <repo-url>
cd BinoxAssignment
pip install -r requirements.txt
```

> `sentence-transformers` runs locally — no API cost for embeddings.

### 2. Configure API keys

```bash
cp .env.example .env
# Edit .env and fill in your keys
```

You need:
- **Anthropic API key** — [console.anthropic.com](https://console.anthropic.com)
- **Tavily API key** — [app.tavily.com](https://app.tavily.com) (free tier: 1,000 searches/month)

### 3. Run the demo

```bash
python demo/run_demo.py
```

With a custom question:
```bash
python demo/run_demo.py --question "What are the main challenges in scaling quantum computing to 1000 qubits?"
```

Reset memory before running (fresh demo):
```bash
python demo/run_demo.py --reset
```

---

## Project Structure

```
BinoxAssignment/
├── agent/
│   ├── orchestrator.py        # Main agentic loop + tool dispatch
│   ├── budget/
│   │   └── tracker.py         # Token counting + cost enforcement
│   ├── memory/
│   │   ├── vector_store.py    # ChromaDB wrapper (embed + retrieve)
│   │   ├── summarizer.py      # Two-level summarization cascade
│   │   └── session.py         # Session state dataclasses
│   └── tools/
│       ├── tool_schemas.py    # Claude tool definitions
│       └── web_search.py      # Tavily API wrapper
├── config/
│   └── settings.py            # All constraints + config in one place
├── demo/
│   └── run_demo.py            # Demo entrypoint with rich console output
├── evaluation.md              # Architecture trade-off analysis
├── requirements.txt
├── .env.example
└── README.md
```

---

## Demo Output

The demo prints per-iteration transparency:

```
ITERATION 1
  Pre-flight token count: 847/4000
  [Tool] retrieve_memory('green hydrogen environmental impact')
  [Tool] web_search('green hydrogen production cost 2024')
  [Tool] web_search('battery storage grid scale cost trends 2024')
  Budget: tokens=2341in/412out | cost=$0.01323/$0.05000
  Memory docs stored: 8

ITERATION 2
  Pre-flight token count: 1923/4000
  [Tool] retrieve_memory('battery storage vs hydrogen 2030 outlook')
  [Tool] retrieve_memory('policy developments green hydrogen 2024')
  Budget: tokens=4102in/687out | cost=$0.02254/$0.05000
  Memory docs stored: 11
```

Followed by a final summary table and the comprehensive answer.

---

## Trade-offs

See [evaluation.md](./evaluation.md) for full architecture analysis.
