# AI Agents: A Comprehensive Overview

## What Is an AI Agent?

An AI agent is a system that uses a large language model (LLM) as its reasoning engine to autonomously take actions to achieve a goal. Unlike a simple chatbot that only responds to messages, an agent can:

- **Observe** its environment (read files, query databases, call APIs)
- **Reason** about what actions to take next
- **Act** by calling tools or executing code
- **Reflect** on the results and decide what to do next

The key distinction is **autonomy**: a chatbot answers a question in one shot; an agent works through a problem over multiple steps, adapting as it goes.

## The ReAct Pattern: Reasoning + Acting

ReAct (Reasoning + Acting) is the foundational pattern for building agents. Published by Yao et al. (2022), it alternates between reasoning traces and concrete actions:

```
Thought: The user wants to know about RAG. Let me search for relevant documents.
Action: search_documents(query="RAG retrieval augmented generation")
Observation: [Found 5 chunks about RAG from rag-practical-guide.md]
Thought: I have enough information to answer. Let me synthesize it.
Action: respond to user
```

Why ReAct works well:
- **Transparency**: The reasoning chain is visible (helpful for debugging)
- **Grounding**: Each action is based on observed evidence, not hallucination
- **Iterative refinement**: The agent can try different approaches if the first one fails

Modern LLMs like Gemini, Claude, and GPT-4 implement a variant of ReAct through **function calling** / **tool use** — the LLM outputs a structured function call instead of text when it wants to take an action.

## Tool Use and Function Calling

Function calling is the mechanism by which LLMs interact with external systems. Here's how it works:

1. **Define tools**: Tell the LLM what functions are available (name, description, parameters)
2. **LLM decides**: Based on the user's message, the LLM outputs a function call instead of text
3. **Execute**: Your code runs the function with the LLM's arguments
4. **Return result**: Send the function output back to the LLM
5. **LLM responds**: The LLM uses the result to formulate its final answer

Example tool definition (simplified JSON):
```json
{
  "name": "search_web",
  "description": "Search the internet for current information",
  "parameters": {
    "query": "string — the search query",
    "num_results": "integer — how many results to return"
  }
}
```

The quality of the tool **description** is critical — the LLM decides whether and how to call tools based entirely on these descriptions. Vague descriptions lead to incorrect tool usage.

## RAG: Retrieval-Augmented Generation

RAG is a technique that extends LLM knowledge beyond their training data by retrieving relevant documents at inference time.

### The Basic RAG Pipeline

```
User Question
     ↓
Embed question → Query vector
     ↓
Search vector store → Top-K relevant chunks
     ↓
Inject chunks into LLM prompt
     ↓
LLM generates answer using retrieved context
     ↓
Response to user
```

### Why RAG Instead of Fine-tuning?

Fine-tuning bakes knowledge into model weights — expensive ($$$), slow (hours), and static (can't update without re-training). RAG keeps knowledge in a database — cheap, instant to update, and auditable (you can see exactly what the model retrieved).

RAG is ideal for:
- Company-specific knowledge bases
- Documentation Q&A systems
- Research assistants
- Any domain where knowledge changes frequently

### Agentic RAG vs. Naive RAG

**Naive RAG**: Always retrieve → always inject → generate. The retrieval happens every time regardless of whether it's useful.

**Agentic RAG**: The LLM decides when to retrieve, what to search for, and how many times to search. It can:
- Skip retrieval for questions it already knows the answer to
- Run multiple searches with different queries for complex questions
- List available documents before deciding what to search for
- Combine information from multiple searches

## The Agentic Loop

An agentic loop is the core execution engine of an AI agent. It runs until the task is complete or a stopping condition is reached:

```
while task_not_complete:
    response = llm.generate(messages, tools=available_tools)

    if response.has_function_call:
        result = execute_function(response.function_call)
        messages.append(function_result)
        # Loop again — LLM sees the result and decides next step
    else:
        # LLM returned text — task is done
        return response.text
```

Key parameters:
- **Max iterations**: Prevents infinite loops (typically 10-20)
- **Message history**: All previous turns are sent with each request (LLMs are stateless)
- **Tool results**: Must be formatted correctly for the specific LLM's API

## Model Context Protocol (MCP)

MCP (Model Context Protocol) is an open standard by Anthropic that standardizes how AI systems connect to tools and data sources. Think of it as USB-C for AI integrations — one standard connector for everything.

### Why MCP Matters

Before MCP, every AI application had to write custom integration code for every tool. With MCP:
- **Standardized**: Any MCP-compatible client works with any MCP server
- **Composable**: Mix and match tools from different providers
- **Secure**: The server controls what data is exposed; the client requests what it needs
- **Language-agnostic**: MCP servers can be written in any language

### MCP vs. Direct Function Calling

Direct function calling (what this RAG agent uses) is hardcoded in the application:
```python
# Hardcoded tool — only works in this app
def search_documents(query):
    return vector_store.search(query)
```

MCP externalizes tools into standalone servers:
```
Claude Desktop / Claude Code
        ↕ MCP protocol
MCP Server (any tool, any language)
        ↕
External service (database, API, filesystem)
```

With MCP, a search server you build once can be used by Claude Desktop, Claude Code, and any other MCP-compatible client — without rewriting integration code each time.

## Multi-Agent Systems

As tasks grow in complexity, single agents hit limitations. Multi-agent systems address this with specialized sub-agents that collaborate:

### Common Patterns

**Orchestrator-Worker**: One agent breaks down the task and delegates to specialist workers
```
Orchestrator Agent
    ├── Research Agent (searches the web)
    ├── Code Agent (writes and runs code)
    └── Writer Agent (drafts the final report)
```

**Pipeline**: Agents process data in sequence, each adding value
```
Scraper Agent → Analyzer Agent → Summarizer Agent → Report
```

**Debate**: Multiple agents with different perspectives argue toward a better answer
```
Agent A (optimistic) ←→ Agent B (skeptical) → Synthesis Agent
```

### Challenges of Multi-Agent Systems

- **Coordination overhead**: Agents communicating and waiting for each other
- **Error propagation**: One agent's mistake can cascade through the system
- **Context fragmentation**: Each agent has limited context about the full conversation
- **Cost**: More LLM calls = higher API costs and latency

## Memory in AI Agents

Agents need different types of memory to function effectively:

**In-context memory**: The current conversation history. Limited by context window size.

**External memory (like our vector store)**: Long-term storage that persists between conversations. Agents retrieve relevant memories using semantic search.

**Procedural memory**: How to perform tasks — captured in the system prompt and tool definitions.

**Episodic memory**: Records of past interactions, stored in a database and retrieved when relevant.

## Key Concepts for Building Agents

1. **Prompt engineering matters enormously**: The system prompt shapes agent behavior more than code
2. **Tool descriptions are prompts too**: Write them carefully — the LLM reads them
3. **Error handling in tools**: Always return helpful error messages, not Python exceptions
4. **Structured outputs**: Use JSON schemas to get consistent, parseable outputs
5. **Observe before you optimize**: Log tool calls, responses, and latency before improving
6. **Grounding prevents hallucination**: Agents with good tool access hallucinate far less

## Current State of AI Agents (2024-2025)

- Gemini 2.0 and Claude 3.5+ have excellent function calling reliability
- Long context windows (1M+ tokens) reduce the need for retrieval in some cases
- RAG remains valuable for private, up-to-date, or very large knowledge bases
- Multi-agent frameworks (LangGraph, CrewAI, AutoGen) are maturing rapidly
- MCP is becoming the standard for tool integration in desktop AI applications
