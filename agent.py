"""
agent.py — The agentic RAG loop using Google Gemini with function calling

WHY "agentic" RAG instead of basic RAG?

  BASIC RAG (naive approach):
    User query → always search → inject results → LLM answers
    Problem: The LLM always gets search results, even for greetings like "hi" or
             questions that don't need document retrieval ("what is 2+2?").
             Results might be irrelevant and actually confuse the model.

  AGENTIC RAG (this approach):
    User query → LLM decides WHETHER and HOW to search → executes tools → answers
    The LLM reasons: "Do I need to look this up? What query would be most effective?
    Should I search again with a different query?"

  This is the ReAct pattern: Reason → Act → Observe → Reason → Act → ...

THE AGENTIC LOOP:
  ┌─────────────────────────────────────────────────────┐
  │  1. User sends message                              │
  │  2. Gemini receives message + tool definitions      │
  │  3. Gemini reasons about what to do                 │
  │  4a. If Gemini wants to search → function call      │
  │      → execute search → return results to Gemini    │
  │      → go to step 3 (Gemini reasons again)         │
  │  4b. If Gemini has enough info → text response      │
  │  5. Return text response to user                    │
  └─────────────────────────────────────────────────────┘

SDK NOTE:
  This uses the new `google-genai` package (replaces the deprecated
  `google-generativeai` package). Key differences:
  - Client-based API:  genai.Client(api_key=...)
  - Chat sessions:     client.chats.create(model=..., config=...)
  - Function calls:    response.function_calls  (clean list, no part iteration needed)
  - Types:             from google.genai import types
"""

import os
import json
from google import genai
from google.genai import types
from dotenv import load_dotenv

load_dotenv()


# ─── SYSTEM PROMPT ─────────────────────────────────────────────────────────────

SYSTEM_PROMPT = """You are a helpful document Q&A assistant with a searchable knowledge base.

RULE: When a user question could relate to document content, call search_documents FIRST — before writing any response. Do not ask permission. Do not say you will search. Just call the tool.

These responses are FORBIDDEN — never say them:
- "Would you like me to search?"
- "I can search for that if you'd like"
- "I cannot compare documents" — you CAN, search each angle separately then synthesize
- "I cannot look up specific sections" — ignore the section number, search the topic instead

How to handle specific cases:
- "What does section 4.2 say about X?" → search for topic X, answer from results, note if no section numbering exists
- "Compare how document A and B define X" → call search_documents twice with different queries, then compare
- "What is 2+2?" or greetings → answer directly, no search needed

After searching: answer using the retrieved content, cite the source document by name, and never invent section numbers or structural details that were not in the retrieved text.
"""


# ─── TOOL DEFINITIONS ──────────────────────────────────────────────────────────
# These tell Gemini what tools exist, what they do, and how to call them.
# The LLM reads these descriptions to decide WHEN to call each tool.
# Think of this as an API contract that the LLM reads at inference time.

TOOLS = types.Tool(
    function_declarations=[
        types.FunctionDeclaration(
            name="search_documents",
            description=(
                "Search the document knowledge base for information relevant to a query. "
                "Use this whenever the user asks about a topic that might be in the documents. "
                "Returns the most relevant document chunks with their source files. "
                "Call this multiple times with different queries if the first search is insufficient."
            ),
            parameters=types.Schema(
                type="OBJECT",
                properties={
                    "query": types.Schema(
                        type="STRING",
                        description=(
                            "The search query. Use specific terms related to the topic. "
                            "E.g. 'hallucination RAG prevention' rather than the user's full question."
                        ),
                    ),
                    "num_results": types.Schema(
                        type="INTEGER",
                        description="Number of document chunks to return. Default 5, max 10.",
                    ),
                },
                required=["query"],
            ),
        ),
        types.FunctionDeclaration(
            name="list_documents",
            description=(
                "List all documents currently available in the knowledge base. "
                "Use this to see what topics are covered before searching, "
                "or when the user asks 'what documents do you have?' or similar."
            ),
            parameters=types.Schema(
                type="OBJECT",
                properties={},
            ),
        ),
    ]
)


# ─── MAIN AGENT CLASS ──────────────────────────────────────────────────────────

class RAGAgent:
    """
    An agentic RAG system that uses Gemini with function calling to decide
    when and how to search a document knowledge base.
    """

    def __init__(self, vector_store, verbose: bool = False):
        """
        Initialize the agent with a vector store and Gemini client.

        Args:
            vector_store: VectorStore instance for document retrieval
            verbose:      If True, print tool calls and results as they happen
        """
        self.vector_store = vector_store
        self.verbose = verbose

        api_key = os.getenv("GEMINI_API_KEY")
        if not api_key:
            raise ValueError(
                "GEMINI_API_KEY environment variable not set. "
                "Copy .env.example to .env and add your key."
            )

        # New SDK: create a Client instance (replaces genai.configure())
        self.client = genai.Client(api_key=api_key)

        # Store the model config so we can recreate the chat on /reset
        self._model = "gemini-2.0-flash-lite"
        self._config = types.GenerateContentConfig(
            system_instruction=SYSTEM_PROMPT,
            tools=[TOOLS],
        )

        # Start a chat session — this object tracks the full conversation history.
        # WHY maintain history? LLMs are stateless; the SDK re-sends all previous
        # turns with every request so the model can maintain context.
        self.chat = self.client.chats.create(
            model=self._model,
            config=self._config,
        )

        if verbose:
            print(f"✓ RAGAgent initialized with {self._model}")

    def chat_message(self, user_message: str) -> str:
        """
        Send a message and run the agentic loop until a text response is produced.

        The loop:
        1. Send message → Gemini may respond with function calls or text
        2. If function calls: execute them, send results back, repeat
        3. If text: return it

        Args:
            user_message: The user's input text

        Returns:
            The agent's final text response
        """
        response = self.chat.send_message(user_message)

        # Agentic loop — max 5 iterations to keep token usage reasonable
        for _ in range(5):
            # response.function_calls is a list (empty if the model returned text)
            # WHY this is cleaner than the old SDK:
            # Old SDK required iterating response.parts and checking each part type.
            # New SDK surfaces function_calls directly as a convenience property.
            function_calls = response.function_calls

            if not function_calls:
                # No function calls → model gave us a text response
                return response.text or "I was unable to generate a response."

            # Execute every function call the model requested
            response_parts = []
            for fc in function_calls:
                fn_name = fc.name
                fn_args = dict(fc.args) if fc.args else {}

                if self.verbose:
                    print(f"\n🔧 Tool call: {fn_name}({json.dumps(fn_args, indent=2)})")

                result = self._execute_tool(fn_name, fn_args)

                if self.verbose:
                    preview = result[:300] + "..." if len(result) > 300 else result
                    print(f"📦 Result preview: {preview}")

                # Package the result as a FunctionResponse.
                # The model matches this back to its call by name,
                # then uses the result to reason about its next step.
                response_parts.append(
                    types.Part(
                        function_response=types.FunctionResponse(
                            name=fn_name,
                            response={"result": result},
                        )
                    )
                )

            # Send all function results back in one message, then loop again
            response = self.chat.send_message(response_parts)

        return response.text or "Max iterations reached without a final answer."

    def _execute_tool(self, name: str, args: dict) -> str:
        """Route a tool call to its implementation."""
        if name == "search_documents":
            return self._tool_search_documents(
                query=args.get("query", ""),
                num_results=int(args.get("num_results", 5)),
            )
        elif name == "list_documents":
            return self._tool_list_documents()
        else:
            return f"Unknown tool: {name}"

    def _tool_search_documents(self, query: str, num_results: int) -> str:
        if not query:
            return "Error: search query cannot be empty"

        num_results = max(1, min(num_results, 10))
        results = self.vector_store.search(query, n_results=num_results)

        if not results:
            return (
                "No relevant documents found. "
                "The knowledge base may be empty — run: python main.py ingest"
            )

        parts = [f"Search results for: '{query}'\n"]
        for i, r in enumerate(results, 1):
            parts.append(
                f"[Result {i}]\n"
                f"Source: {r['source']} (chunk {r['chunk_index']})\n"
                f"Relevance: {r['score']:.4f}\n"
                f"Content:\n{r['text']}\n"
            )
        return "\n---\n".join(parts)

    def _tool_list_documents(self) -> str:
        stats = self.vector_store.get_stats()
        if stats["total_chunks"] == 0:
            return (
                "The knowledge base is empty. Run: python main.py ingest"
            )
        doc_list = "\n".join(f"  • {doc}" for doc in stats["documents"])
        return (
            f"Knowledge base: {stats['total_chunks']} chunks "
            f"from {len(stats['documents'])} document(s):\n{doc_list}"
        )

    def reset_conversation(self) -> None:
        """Clear conversation history and start a fresh chat session."""
        self.chat = self.client.chats.create(
            model=self._model,
            config=self._config,
        )
        if self.verbose:
            print("✓ Conversation history cleared")
