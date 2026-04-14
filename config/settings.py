import os
from dotenv import load_dotenv

load_dotenv()

# ── LLM ──────────────────────────────────────────────────────────────────────
CLAUDE_MODEL = "claude-sonnet-4-6"
ANTHROPIC_API_KEY = os.environ["ANTHROPIC_API_KEY"]

# ── Search ────────────────────────────────────────────────────────────────────
TAVILY_API_KEY = os.environ["TAVILY_API_KEY"]
MAX_SEARCH_RESULTS = 3

# ── Self-Defined Constraints (core to G3 requirement) ─────────────────────────
MAX_CONTEXT_TOKENS_PER_QUERY = 4000   # enforced before every Claude call
MAX_SESSION_COST_USD = 0.05           # hard stop for the whole session
MAX_ITERATIONS = 4
MAX_TOOL_LOOP_DEPTH = 6               # max tool calls per iteration

# ── Memory ────────────────────────────────────────────────────────────────────
CHROMA_PERSIST_DIR = os.getenv("CHROMA_PERSIST_DIR", "./chroma_db")
CHROMA_COLLECTION = "research_memory"
CHUNK_SIZE = 500                       # chars per chunk stored to ChromaDB
SUMMARY_MAX_TOKENS = 100              # chunk-level compression target
SESSION_SUMMARY_MAX_TOKENS = 300      # session-level rolling summary target

# ── Pricing for claude-sonnet-4-6 (per 1M tokens) ───────────────────────────
PRICE_INPUT_PER_TOKEN = 3.0 / 1_000_000
PRICE_OUTPUT_PER_TOKEN = 15.0 / 1_000_000
