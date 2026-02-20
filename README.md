# Agentic RAG Agent

A hands-on learning project: an **agentic RAG system** that uses Google Gemini 2.0 Flash Lite with function calling to intelligently search a ChromaDB vector store.

## What Is Agentic RAG?

### Basic RAG (naive approach)

```
User query
    │
    ▼
Always search ──► Inject results ──► LLM answers
```

Every question triggers a retrieval, even `"Hello!"` or `"What's 2+2?"`. The model gets dumped a pile of context it may not need.

### Agentic RAG (this project)

```
User query
    │
    ▼
LLM reasons: "Do I need to search?"
    │
    ├─► YES: search_documents(query) ──► results ──► LLM reasons again
    │             (can repeat multiple times)
    │
    └─► NO: Answer from general knowledge
```

The LLM acts as the **decision-maker**: it decides *whether* to search, *what* to search for, and *how many times* to search. This is the **ReAct pattern** (Reasoning + Acting).

## Architecture

```
┌─────────────────────────────────────────────────────────────────┐
│                         main.py (CLI)                           │
│   ingest | chat | chat --verbose | ask | stats | clear          │
└─────────────┬───────────────────────────────────────────────────┘
              │
    ┌─────────▼──────────┐         ┌──────────────────────────┐
    │      agent.py      │         │       ingest.py           │
    │                    │         │                           │
    │  RAGAgent          │         │  load_document()          │
    │  ├─ Gemini model   │         │  chunk_text()             │
    │  ├─ TOOLS defs     │         │  ingest_directory()       │
    │  ├─ chat session   │         │                           │
    │  └─ agentic loop   │         └────────────┬─────────────┘
    │                    │                      │
    │  Tools:            │                      │ adds chunks
    │  ├─ search_docs()  │                      ▼
    │  └─ list_docs()    │         ┌──────────────────────────┐
    └─────────┬──────────┘         │     vector_store.py      │
              │                    │                           │
              │ search / list      │  ChromaDB (persistent)    │
              └───────────────────►│  ~/.rag-agent/chroma_db  │
                                   │                           │
                                   │  add_chunks()             │
                                   │  search()                 │
                                   │  get_stats()              │
                                   │  clear_collection()       │
                                   └──────────────────────────┘
```

### Data Flow for a Chat Message

```
"What is the ReAct pattern?"
         │
         ▼
agent.chat_message()
         │
         ▼
Gemini receives: [system prompt + conversation history + user message + tool definitions]
         │
         ▼ (Gemini decides to search)
FunctionCall: search_documents(query="ReAct pattern reasoning acting")
         │
         ▼
vector_store.search() → semantic (ChromaDB) + keyword (BM25) → RRF merge → top-5 chunks
         │
         ▼
FunctionResponse: [chunks from ai-agents-overview.md with scores]
         │
         ▼
Gemini synthesizes answer citing sources
         │
         ▼
"The ReAct pattern (Reasoning + Acting) alternates between..."
```

## Quick Start

### 1. Prerequisites

- Python 3.12 (pinned via `.python-version` — uv installs it automatically)
- [uv](https://docs.astral.sh/uv/) package manager (or pip)
- A Gemini API key from [Google AI Studio](https://aistudio.google.com/apikey)

### 2. Install Dependencies

```bash
# With uv (recommended — fast, isolated)
uv sync

# Or with pip
pip install -e .
```

### 3. Configure API Key

```bash
cp .env.example .env
# Edit .env and add your GEMINI_API_KEY
```

### 4. Ingest the Sample Documents

```bash
python main.py ingest
```

You should see output like:
```
📂 Ingesting documents from: /path/to/rag-agent/documents
✓ Vector store initialized at /Users/you/.rag-agent/chroma_db
  Collection 'rag_documents' has 0 chunks
📄 Processing: ai-agents-overview.md
   Words: 1,842 → 4 chunks
   ✓ Added 4 new chunks
📄 Processing: rag-practical-guide.md
   Words: 2,156 → 5 chunks
   ✓ Added 5 new chunks

✅ Ingestion complete:
   Files processed: 2
   New chunks added: 9
```

### 5. Start Chatting

```bash
# Interactive chat
python main.py chat

# See exactly what tools the agent calls (great for learning!)
python main.py chat --verbose

# Single question
python main.py ask "What is the ReAct pattern?"
```

## Commands

| Command | Description |
|---------|-------------|
| `python main.py ingest` | Load all files from `documents/` into ChromaDB |
| `python main.py ingest --dir /path/to/docs` | Ingest from a custom directory |
| `python main.py chat` | Interactive multi-turn chat |
| `python main.py chat --verbose` | Chat with tool call visibility |
| `python main.py ask "question"` | Single question, no conversation history |
| `python main.py stats` | Show knowledge base statistics |
| `python main.py clear` | Delete all vectors (asks for confirmation) |

### Chat Commands (during interactive session)

| Command | Action |
|---------|--------|
| `/quit` or `/exit` | End the session |
| `/reset` | Clear conversation history |
| `/stats` | Show knowledge base info |

## Example Conversations to Try

### Basic Retrieval
```
You: What chunking strategies are available for RAG?
```
Watch the agent call `search_documents` and synthesize an answer from the docs.

### Multi-Tool Usage
```
You: What documents do you have, and what do they cover?
```
The agent will call `list_documents` first, then potentially `search_documents`.

### Multiple Searches for a Complex Question
```
You: Compare the pros and cons of ChromaDB vs Pinecone for production use
```
The agent may call `search_documents` multiple times with different queries.

### Knowing When NOT to Search
```
You: Hello! How are you?
You: What is 2 + 2?
```
A well-prompted agent skips retrieval for these — no search call needed.

### Cross-Document Question (try with --verbose!)
```
You: How does function calling in Gemini relate to the MCP protocol?
```
The agent should search both documents and synthesize an answer connecting the concepts.

### Follow-up Questions (multi-turn)
```
You: What is HyDE?
You: How does it compare to regular semantic search?
You: When would you use it in production?
```
The conversation history is maintained — each answer builds on the previous ones.

## Adding Your Own Documents

Drop any `.txt`, `.md`, or `.pdf` file into the `documents/` folder, then run:

```bash
python main.py ingest
```

Re-ingestion is safe — duplicate chunks are skipped (detected by deterministic IDs).

## Project Structure

```
rag-agent/
├── main.py          # CLI entry point (argparse commands)
├── agent.py         # RAGAgent class: Gemini + agentic loop + tool execution
├── ingest.py        # File loading + chunking (fixed-size, overlapping)
├── vector_store.py  # ChromaDB wrapper (embed, search, stats, clear)
├── documents/
│   ├── ai-agents-overview.md    # Sample: AI agents, ReAct, MCP, multi-agent
│   └── rag-practical-guide.md  # Sample: chunking, embeddings, vector DBs, pitfalls
├── pyproject.toml   # Dependencies: google-genai, chromadb, rank-bm25, pymupdf
├── .env.example     # Template for GEMINI_API_KEY
├── .gitignore
└── README.md
```

### File Responsibilities

**`agent.py`** is the most important file. It contains:
- `TOOLS` — Gemini function declarations (the tool API contract)
- `SYSTEM_PROMPT` — shapes the agent's behavior and tool usage
- `RAGAgent.chat_message()` — the agentic loop
- `RAGAgent._execute_tool()` — dispatches tool calls to implementations

**`vector_store.py`** is a clean abstraction layer:
- Hides ChromaDB's API from the rest of the app
- Hybrid search: semantic (ChromaDB vectors) + keyword (BM25) merged with Reciprocal Rank Fusion
- Handles deduplication, metadata, and score normalization
- Could be swapped for Pinecone/Weaviate without changing other files

**`ingest.py`** is stateless and pure:
- Takes a directory, returns chunks
- Fixed-size word-based chunking with overlap
- Deterministic chunk IDs enable duplicate detection

## Key Concepts Learned

### 1. Function Calling = Structured Tool Use
The LLM doesn't execute code directly. It outputs a structured `FunctionCall` object (name + arguments) — your Python code executes the actual function and returns a `FunctionResponse`. The LLM then reasons over the result.

### 2. The Agentic Loop
```python
while True:
    response = model.generate(messages + history)
    if response.has_function_call:
        result = execute_function(response.function_call)
        messages.append(function_response(result))
    else:
        return response.text  # Done!
```
Simple in concept, powerful in practice. This is the core of every agent framework.

### 3. Embeddings Are Compressed Meaning
A 384-dimensional vector for "neural network" is "close" (in cosine similarity) to a vector for "deep learning model". The embedding model learned this from billions of text examples. This is why semantic search finds related concepts even with different words.

### 4. Chunking Is the Most Underrated Decision
Bad chunking → bad retrieval → bad answers, regardless of how good your model is. The right chunk size depends on your documents and query patterns. Always experiment.

### 5. Tool Descriptions Are Prompts
The LLM reads tool descriptions to decide when and how to call them. A tool with a vague description will be misused. Writing tool descriptions is prompt engineering.

### 6. Hybrid Search = Semantic + Keyword + RRF
Pure semantic search misses exact-phrase matches ("pitfall 6", version numbers, proper nouns). BM25 keyword search misses synonyms and concepts. Combining both with Reciprocal Rank Fusion — which merges ranked lists by position, not raw score — gives the best of both worlds. This is production best practice.

## How This Connects to MCP

If you've worked with MCP (Model Context Protocol), you'll notice the pattern is the same:

| Concept | This Project | MCP |
|---------|--------------|-----|
| Tool definition | `types.FunctionDeclaration` in agent.py | JSON schema in server's `list_tools()` |
| Tool execution | `_execute_tool()` in RAGAgent | `call_tool()` handler in MCP server |
| Transport | Direct Python function call | stdio/HTTP between client and server |
| Standardization | App-specific | Universal — any MCP client works |

The key difference: this project hardcodes the tools in the application. MCP **externalizes** tools into standalone servers that can be reused across any MCP-compatible AI client (Claude Desktop, Claude Code, etc.).

**The mental model is identical**: LLM + tools + agentic loop. MCP just standardizes the protocol so tools are reusable.

## Troubleshooting

**`GEMINI_API_KEY not set`**
→ Copy `.env.example` to `.env` and add your key

**`ModuleNotFoundError: No module named 'google.genai'`**
→ Run `uv sync` or `pip install -e .`

**`Knowledge base is empty`**
→ Run `python main.py ingest` first

**`No relevant documents found`**
→ The query didn't match any stored chunks. Try rephrasing or check `python main.py stats`.

**ChromaDB error on Python 3.14+**
→ ChromaDB requires Python <3.14. The project pins to 3.12 via `.python-version`. Run `uv sync` and it will use the correct version automatically.

**ChromaDB first-run is slow (30-60 seconds)**
→ First run downloads the `all-MiniLM-L6-v2` embedding model (~80MB). Subsequent runs use the cached model and are fast.

## Dependencies

| Package | Purpose |
|---------|---------|
| `google-genai` | Gemini API client: model, chat sessions, function calling |
| `chromadb` | Vector store with local sentence-transformer embeddings |
| `rank-bm25` | BM25 keyword scoring for hybrid search |
| `pymupdf` | PDF text extraction (imported as `fitz`) |
| `python-dotenv` | Load `GEMINI_API_KEY` from `.env` file |
