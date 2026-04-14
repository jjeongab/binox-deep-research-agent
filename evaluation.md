# Evaluation: Architecture Trade-offs

**Task:** G3 — Deep Research Agent + Memory Constraints  
**Self-assessment by:** Jin Hong

---

## 1. Why manual tool loop instead of the Anthropic SDK tool runner?

The SDK's automatic tool runner abstracts away the loop between `tool_use` and `tool_result` turns. This is convenient, but it makes it impossible to call `client.messages.count_tokens()` _before_ the API call — which is exactly what we need to enforce the 4K context constraint.

By running the tool loop manually, we have a natural hook:

```
count_tokens() → gate decision → API call → record_usage() → next tool turn
```

**Trade-off:** More boilerplate code. But full observability and pre-call enforcement.

**Alternative considered:** Run with the tool runner and just post-hoc truncate context. Rejected because post-hoc truncation can cut mid-tool-call and produce malformed message arrays.

---

## 2. Why local embeddings (all-MiniLM-L6-v2) instead of Voyage or OpenAI?

The session budget is $0.05. Voyage-3 costs ~$0.06/1M tokens for embeddings. With multiple chunks per iteration and a demo that might run several times, embedding costs would eat into the budget unpredictably.

`all-MiniLM-L6-v2` runs on CPU via `sentence-transformers`, has zero API cost, and produces 384-dim embeddings good enough for the chunk sizes in this agent (~500 chars).

**Trade-off:** Slightly lower semantic precision than API-based models (MTEB score ~57 vs ~68 for Voyage-3). Acceptable for the demo scale.

**Alternative considered:** ChromaDB's default embedding function (which calls OpenAI). Rejected — introduces another API key dependency.

---

## 3. Why a two-level summarization cascade?

A single summarization level (e.g. just compress on overflow) has two failure modes:
- **Too aggressive:** summarize too early, lose facts needed for the final answer.
- **Too late:** wait until context is at 3900 tokens before compressing, leaving no room for tool results.

Two levels solve this cleanly:
- **Level 1 (chunk-level):** fires immediately when a retrieved chunk would push context over budget. Each chunk is compressed to ~100 tokens independently.
- **Level 2 (session-level):** fires at the end of every iteration, regardless of budget. Produces a ~300-token rolling summary that replaces raw answers in the next iteration's prompt.

This means context _never_ explodes: the level-2 summary is always the "prior knowledge floor" for the next iteration.

**Trade-off:** Each level is an extra Claude call. At claude-sonnet-4-6 pricing, a 100-token output costs ~$0.0015 — acceptable per call, but a session with 10+ chunks would accumulate cost. Mitigated by using `max_tokens=100` (hard cap) and only triggering level-1 when the context gate would actually trip.

---

## 4. Memory architecture: ChromaDB persistent vs. in-memory

`chromadb.PersistentClient` was chosen over `chromadb.EphemeralClient` so that:
- The demo can be run in multiple stages (or restarted mid-way) without losing memory.
- A reviewer can inspect the stored documents after the run.
- Future sessions can build on prior research (practical for an FDE deployment scenario).

**Trade-off:** Adds filesystem I/O and a `./chroma_db/` directory to the repo root. Mitigated by `.gitignore`-ing the directory and providing `--reset` flag in the demo.

---

## 5. Constraint design: why 4K tokens and $0.05?

These constraints were chosen to be _demonstrably tight_ — not so tight the agent fails, not so loose that they're irrelevant.

**4,000 context tokens per query:**  
At the model's maximum of ~200K tokens, 4K is constraining enough to force the cascade to trigger in practice (search results often return 1000+ chars per result × 3 results = 3000+ chars before Claude's own context). This makes the enforcement visible in the demo output.

**$0.05 session budget:**  
At claude-sonnet-4-6 pricing ($3/$15 per 1M input/output), with 4K tokens/call and max 4 iterations:
- Worst-case input: 4 × 4K = 16K tokens × $3/1M = **$0.048**
- Worst-case output: 4 × 800 tokens = 3.2K tokens × $15/1M = **$0.048**
- Total worst case: **~$0.05**

The budget is mathematically tight — the agent can complete its task, but has no slack for wasteful calls. This makes `check_budget()` a real constraint that shapes agent behaviour (prefer `retrieve_memory` over `web_search`).

---

## 6. Tavily vs. SerpAPI

| | Tavily | SerpAPI |
|---|---|---|
| Free tier | 1,000 searches/month | 100 searches/month |
| Response format | Structured JSON (clean content) | Raw HTML / snippets |
| Python SDK | Yes (`tavily-python`) | Yes |
| Setup friction | One API key | One API key |

Tavily's structured content field (`r["content"]`) returns clean paragraphs directly usable in the LLM prompt without HTML parsing. This matters because every extra character costs tokens. SerpAPI's raw snippets require pre-processing.

---

## 7. What I would improve with more time

1. **Streaming output:** Use `client.messages.stream()` for more responsive demo UX.
2. **Smarter chunk retrieval:** Currently retrieves top-k by cosine distance. A reranker (e.g. Cohere Rerank) would improve precision, especially for multi-hop questions where sub-queries partially overlap.
3. **n8n/Dify integration:** The orchestrator is pure Python for reproducibility. For an FDE deployment, wrapping the tool calls in n8n nodes would give visual debuggability and easier client handoff.
4. **Token budget per-tool:** Currently the 4K constraint applies to the full prompt. A per-tool result budget (e.g. "max 300 tokens from each search result before storing") would be a cleaner enforcement point.
5. **Evaluation harness:** A set of benchmark questions with known answers to measure retrieval hit rate across iterations (how often does iteration 2 find something useful in memory that iteration 1 stored?).

---

## Self-Assessment

| Criterion | Self-score | Notes |
|---|---|---|
| Technical Execution | 38/40 | Constraint enforcement is real and verified. Tool loop is clean. Minor gap: no streaming. |
| Documentation & Reproducibility | 23/25 | README + this file cover setup, architecture, and trade-offs. Architecture diagram is ASCII only. |
| Creativity & Constraint Handling | 18/20 | Two-level cascade and pre-flight token counting are non-obvious design choices. Budget math is explicit. |
| Business Impact Reasoning | 13/15 | Agent is directly deployable as a client research assistant. Cost model is transparent. |
| **Total** | **92/100** | |
