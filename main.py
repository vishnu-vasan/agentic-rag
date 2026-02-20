"""
main.py — Command-line interface for the RAG agent

This is the entry point. It wires together all the components:
  - VectorStore (ChromaDB)
  - Ingest pipeline
  - RAGAgent (Gemini + agentic loop)

COMMANDS:
  python main.py ingest           — load documents/ into vector store
  python main.py chat             — interactive multi-turn chat
  python main.py chat --verbose   — chat with tool call visibility
  python main.py ask "question"   — single question, then exit
  python main.py stats            — show knowledge base statistics
  python main.py clear            — wipe the vector store

WHY argparse instead of click or typer?
  argparse is in the standard library — no extra dependency.
  For a learning project, keeping deps minimal is valuable.
"""

import argparse
import sys
import os
from pathlib import Path

# Load .env before importing our modules (they read env vars at import time)
from dotenv import load_dotenv
load_dotenv()

# Project paths
PROJECT_ROOT = Path(__file__).parent
DOCUMENTS_DIR = PROJECT_ROOT / "documents"


def get_vector_store():
    """Create and return a VectorStore instance."""
    from vector_store import VectorStore
    return VectorStore()


def cmd_ingest(args):
    """
    Ingest all documents from the documents/ directory into ChromaDB.

    This is typically the first command you run after adding files to documents/.
    You can run it again after adding new files — duplicates are skipped.
    """
    from ingest import ingest_directory

    documents_dir = args.dir if args.dir else str(DOCUMENTS_DIR)

    print(f"📂 Ingesting documents from: {documents_dir}")
    print()

    vs = get_vector_store()
    ingest_directory(documents_dir, vs, verbose=True)


def cmd_chat(args):
    """
    Start an interactive multi-turn chat session.

    This demonstrates the full agentic RAG experience:
    - Type your question
    - Watch Gemini decide whether/how to search (with --verbose)
    - Get answers grounded in your documents

    Special commands during chat:
      /quit or /exit — end the session
      /reset         — clear conversation history
      /stats         — show knowledge base info
    """
    from agent import RAGAgent

    verbose = args.verbose

    print("🤖 RAG Agent Chat")
    print("=" * 50)
    print("Type your question, or use:")
    print("  /quit  — exit")
    print("  /reset — clear conversation history")
    print("  /stats — show knowledge base info")
    if verbose:
        print("\n[Verbose mode: tool calls will be shown]")
    print("=" * 50)
    print()

    # Initialize agent (this also checks for GEMINI_API_KEY)
    try:
        vs = get_vector_store()
        agent = RAGAgent(vs, verbose=verbose)
    except ValueError as e:
        print(f"❌ Error: {e}")
        sys.exit(1)

    # Check if knowledge base has any content
    stats = vs.get_stats()
    if stats["total_chunks"] == 0:
        print("⚠️  Knowledge base is empty!")
        print("   Run: python main.py ingest")
        print("   (You can still chat — the agent will use general knowledge)\n")
    else:
        print(f"📚 Knowledge base: {stats['total_chunks']} chunks from {len(stats['documents'])} documents")
        print()

    # Interactive loop
    while True:
        try:
            user_input = input("You: ").strip()
        except (KeyboardInterrupt, EOFError):
            print("\n\nGoodbye!")
            break

        if not user_input:
            continue

        # Handle special commands
        if user_input.lower() in ("/quit", "/exit", "exit", "quit"):
            print("Goodbye!")
            break
        elif user_input.lower() == "/reset":
            agent.reset_conversation()
            print("✓ Conversation history cleared\n")
            continue
        elif user_input.lower() == "/stats":
            stats = vs.get_stats()
            if stats["total_chunks"] == 0:
                print("Knowledge base is empty.\n")
            else:
                print(f"📊 {stats['total_chunks']} chunks from {len(stats['documents'])} documents:")
                for doc in stats["documents"]:
                    print(f"   • {doc}")
                print()
            continue

        # Send to agent and display response
        print()
        try:
            response = agent.chat_message(user_input)
            print(f"Agent: {response}")
        except Exception as e:
            print(f"❌ Error: {e}")

        print()


def cmd_ask(args):
    """
    Ask a single question and exit. No conversation history.

    Useful for scripting or quick one-off lookups.
    Example: python main.py ask "What is the ReAct pattern?"
    """
    from agent import RAGAgent

    question = args.question

    try:
        vs = get_vector_store()
        agent = RAGAgent(vs, verbose=args.verbose)
        response = agent.chat_message(question)
        print(response)
    except ValueError as e:
        print(f"❌ Error: {e}", file=sys.stderr)
        sys.exit(1)
    except Exception as e:
        print(f"❌ Unexpected error: {e}", file=sys.stderr)
        sys.exit(1)


def cmd_stats(args):
    """
    Display statistics about the knowledge base.

    Shows: total chunks, documents list, storage location.
    """
    vs = get_vector_store()
    stats = vs.get_stats()

    print("📊 Knowledge Base Statistics")
    print("=" * 40)

    if stats["total_chunks"] == 0:
        print("Status: EMPTY")
        print("\nRun 'python main.py ingest' to add documents.")
        return

    print(f"Total chunks:  {stats['total_chunks']}")
    print(f"Documents:     {len(stats['documents'])}")
    print()
    print("Files in knowledge base:")
    for doc in stats["documents"]:
        print(f"  • {doc}")


def cmd_clear(args):
    """
    Clear all data from the vector store.

    WHY you might want this:
    - You've changed your chunking strategy and want to re-ingest
    - You want to start fresh with new documents
    - Testing/development purposes

    Asks for confirmation before proceeding (destructive operation!).
    """
    vs = get_vector_store()
    stats = vs.get_stats()

    if stats["total_chunks"] == 0:
        print("Knowledge base is already empty.")
        return

    print(f"⚠️  This will delete {stats['total_chunks']} chunks from {len(stats['documents'])} documents.")

    if not args.yes:
        confirm = input("Are you sure? Type 'yes' to confirm: ").strip().lower()
        if confirm != "yes":
            print("Cancelled.")
            return

    vs.clear_collection()
    print("✓ Knowledge base cleared.")
    print("  Run 'python main.py ingest' to re-populate.")


def main():
    parser = argparse.ArgumentParser(
        description="Agentic RAG system using Google Gemini and ChromaDB",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  python main.py ingest                        # Ingest documents/ folder
  python main.py chat                          # Interactive chat
  python main.py chat --verbose                # Chat with tool call visibility
  python main.py ask "What is RAG?"            # Single question
  python main.py ask "What is RAG?" --verbose  # Single question with tool visibility
  python main.py stats                         # Show knowledge base info
  python main.py clear                         # Reset knowledge base
        """,
    )

    subparsers = parser.add_subparsers(dest="command", help="Command to run")
    subparsers.required = True  # Show help if no command given

    # ── ingest ──────────────────────────────────────────────────────────────
    ingest_parser = subparsers.add_parser(
        "ingest",
        help="Load documents from documents/ into the vector store"
    )
    ingest_parser.add_argument(
        "--dir",
        help="Directory to ingest (default: ./documents)",
        default=None,
    )
    ingest_parser.set_defaults(func=cmd_ingest)

    # ── chat ────────────────────────────────────────────────────────────────
    chat_parser = subparsers.add_parser(
        "chat",
        help="Start interactive multi-turn chat"
    )
    chat_parser.add_argument(
        "--verbose", "-v",
        action="store_true",
        help="Show tool calls and results as they happen",
    )
    chat_parser.set_defaults(func=cmd_chat)

    # ── ask ─────────────────────────────────────────────────────────────────
    ask_parser = subparsers.add_parser(
        "ask",
        help="Ask a single question and exit"
    )
    ask_parser.add_argument(
        "question",
        help="The question to ask",
    )
    ask_parser.add_argument(
        "--verbose", "-v",
        action="store_true",
        help="Show tool calls and results",
    )
    ask_parser.set_defaults(func=cmd_ask)

    # ── stats ────────────────────────────────────────────────────────────────
    stats_parser = subparsers.add_parser(
        "stats",
        help="Show knowledge base statistics"
    )
    stats_parser.set_defaults(func=cmd_stats)

    # ── clear ────────────────────────────────────────────────────────────────
    clear_parser = subparsers.add_parser(
        "clear",
        help="Clear all data from the vector store"
    )
    clear_parser.add_argument(
        "--yes", "-y",
        action="store_true",
        help="Skip confirmation prompt",
    )
    clear_parser.set_defaults(func=cmd_clear)

    # Parse and dispatch
    args = parser.parse_args()
    args.func(args)


if __name__ == "__main__":
    main()
