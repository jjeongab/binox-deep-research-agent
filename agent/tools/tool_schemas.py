"""
Tool schemas exposed to Claude via the tools parameter.

Two tools:
  1. web_search    — Tavily web search for fresh information
  2. retrieve_memory — Semantic search over prior research stored in ChromaDB

The agent is instructed to call retrieve_memory FIRST before web_search
to avoid redundant API calls and stay within the $0.05 session budget.
"""

TOOLS = [
    {
        "name": "web_search",
        "description": (
            "Search the web for current information on a topic. "
            "Returns the top results with titles, URLs, and content snippets. "
            "Use this only when retrieve_memory does not have sufficient information."
        ),
        "input_schema": {
            "type": "object",
            "properties": {
                "query": {
                    "type": "string",
                    "description": "Specific search query. Be precise.",
                },
                "max_results": {
                    "type": "integer",
                    "description": "Number of results to return (1-5). Default 3.",
                    "default": 3,
                    "minimum": 1,
                    "maximum": 5,
                },
            },
            "required": ["query"],
        },
    },
    {
        "name": "retrieve_memory",
        "description": (
            "Retrieve relevant information from past research stored in memory. "
            "Always call this BEFORE web_search. If the memory contains enough "
            "information to answer the sub-query, skip web_search to save budget."
        ),
        "input_schema": {
            "type": "object",
            "properties": {
                "query": {
                    "type": "string",
                    "description": "What to look up in memory.",
                },
                "n_results": {
                    "type": "integer",
                    "description": "Number of memory chunks to retrieve. Default 3.",
                    "default": 3,
                    "minimum": 1,
                    "maximum": 5,
                },
            },
            "required": ["query"],
        },
    },
]
