"""
vector_store.py — ChromaDB wrapper with hybrid search (semantic + BM25 keyword)

WHY this module exists:
  RAG needs two things: a way to store document chunks as vectors, and a way to
  find the most relevant chunks given a query. ChromaDB handles both — it embeds
  text locally (no API key!) and finds nearest neighbours using cosine similarity.

HOW ChromaDB works under the hood:
  1. You give it text → it converts to a high-dimensional vector (embedding)
  2. Vectors are stored with metadata (source file, chunk index, etc.)
  3. At query time: your query → vector → find closest stored vectors
  4. "Closest" = most semantically similar, even if different words
     e.g. "What is RAG?" finds chunks about "Retrieval Augmented Generation"

WHY hybrid search (semantic + BM25)?
  Pure semantic search is great for concept-based queries but fails on:
  - Exact phrases: "pitfall 6" won't find a chunk titled "Pitfall 6: Hallucination"
  - Proper nouns / IDs: "GPT-4o" vs "gpt4o", model version numbers
  - Structural references: "table 3", "section 2.1", "algorithm 1"

  BM25 (Best Match 25) is the gold-standard keyword ranking algorithm used by
  Elasticsearch and Solr. It scores documents by term frequency + inverse document
  frequency — high score if the query word appears often in this doc but rarely
  across all docs.

  Combining both with Reciprocal Rank Fusion (RRF) gives the best of both worlds:
  semantic understanding + exact keyword matching.
"""

import os
import chromadb
from chromadb.utils import embedding_functions
from rank_bm25 import BM25Okapi


# The name for our ChromaDB collection.
COLLECTION_NAME = "rag_documents"

# Default storage path — using home directory so it persists across runs
DEFAULT_DB_PATH = os.path.expanduser("~/.rag-agent/chroma_db")


class VectorStore:
    """
    Wrapper around ChromaDB with hybrid search support.

    Search strategy: semantic (ChromaDB vectors) + keyword (BM25) merged via RRF.
    Public interface is unchanged — callers just call search() as before.
    """

    def __init__(self, db_path: str = DEFAULT_DB_PATH):
        """
        Initialize ChromaDB with persistent local storage.

        WHY persistent storage?
        - Embeddings are computed once and stored to disk
        - You don't re-embed documents every time you run the app
        - The database survives restarts — just like SQLite vs in-memory
        """
        os.makedirs(db_path, exist_ok=True)

        self.client = chromadb.PersistentClient(path=db_path)

        # The default embedding function uses sentence-transformers locally.
        # Model: all-MiniLM-L6-v2 — small (80MB), fast, good quality.
        self.embedding_fn = embedding_functions.DefaultEmbeddingFunction()

        self.collection = self.client.get_or_create_collection(
            name=COLLECTION_NAME,
            embedding_function=self.embedding_fn,
            metadata={"hnsw:space": "cosine"},
        )

        print(f"✓ Vector store initialized at {db_path}")
        print(f"  Collection '{COLLECTION_NAME}' has {self.collection.count()} chunks")

    def add_chunks(self, chunks: list[dict]) -> int:
        """
        Embed and store document chunks, skipping duplicates.

        Args:
            chunks: List of dicts with keys: id, text, source, chunk_index

        Returns:
            Number of NEW chunks actually added (not counting skipped duplicates)
        """
        if not chunks:
            return 0

        existing_ids = set(
            self.collection.get(ids=[c["id"] for c in chunks])["ids"]
        )
        new_chunks = [c for c in chunks if c["id"] not in existing_ids]

        if not new_chunks:
            return 0

        self.collection.add(
            ids=[c["id"] for c in new_chunks],
            documents=[c["text"] for c in new_chunks],
            metadatas=[
                {"source": c["source"], "chunk_index": c["chunk_index"]}
                for c in new_chunks
            ],
        )

        return len(new_chunks)

    # ─── PUBLIC SEARCH ────────────────────────────────────────────────────────

    def search(self, query: str, n_results: int = 5) -> list[dict]:
        """
        Hybrid search: semantic vector search + BM25 keyword search, merged with RRF.

        WHY fetch 3x candidates before merging?
        RRF needs a wide pool to work well. If we only fetched top-5 from each,
        we might miss a chunk that ranks #6 semantically but #1 by keyword
        (which should rank highly after fusion). Fetching 3x then trimming to
        n_results gives RRF enough signal to rerank meaningfully.

        Returns:
            List of dicts: text, source, chunk_index, score (RRF score, not cosine)
        """
        total = self.collection.count()
        if total == 0:
            return []

        # Fetch more candidates than needed so RRF has a wider pool to rerank
        candidates = min(n_results * 3, total)

        semantic = self._semantic_search(query, candidates)
        keyword = self._keyword_search(query, candidates)
        combined = self._reciprocal_rank_fusion(semantic, keyword)

        return combined[:n_results]

    # ─── PRIVATE SEARCH METHODS ───────────────────────────────────────────────

    def _semantic_search(self, query: str, n_results: int) -> list[dict]:
        """
        Vector similarity search via ChromaDB.

        Returns chunks sorted by cosine similarity to the query embedding.
        Each result includes 'id' for RRF deduplication.
        """
        results = self.collection.query(
            query_texts=[query],
            n_results=n_results,
            include=["documents", "metadatas", "distances"],
        )

        output = []
        for doc_id, doc, meta, dist in zip(
            results["ids"][0],
            results["documents"][0],
            results["metadatas"][0],
            results["distances"][0],
        ):
            output.append({
                "id": doc_id,
                "text": doc,
                "source": meta.get("source", "unknown"),
                "chunk_index": meta.get("chunk_index", 0),
                "score": round(1.0 - dist / 2.0, 4),
            })

        return output

    def _keyword_search(self, query: str, n_results: int) -> list[dict]:
        """
        BM25 keyword search across all stored chunks.

        HOW BM25 works:
          score(doc, query) = Σ IDF(term) × TF(term, doc) × (k1+1) / (TF + k1×(1-b+b×|doc|/avgdl))

          In plain English:
          - IDF (inverse document frequency): rare words score higher than common words
          - TF (term frequency): the more times a query word appears in a doc, the better
          - Length normalization: shorter docs aren't penalized vs longer docs

        WHY rebuild the index on every call?
          For small collections (<10k chunks), rebuilding BM25 from the stored documents
          takes <5ms — not worth the complexity of caching + cache invalidation.
          For larger collections you'd cache the index and rebuild on add_chunks().

        WHY load all chunks from ChromaDB?
          BM25 is a corpus-level algorithm — it needs to see ALL documents to compute
          IDF (how rare each word is across the collection). Unlike vector search which
          can index-and-forget, BM25 requires the full corpus at query time.
        """
        # Load all chunks from ChromaDB for BM25 scoring
        # Note: "ids" is always returned by get() — do NOT include it in the include list
        # (newer ChromaDB versions raise an error if you try)
        all_data = self.collection.get(include=["documents", "metadatas"])

        if not all_data["ids"]:
            return []

        ids = all_data["ids"]
        texts = all_data["documents"]
        metadatas = all_data["metadatas"]

        # Tokenize: lowercase + whitespace split
        # WHY simple split instead of a proper tokenizer?
        # Good enough for BM25 — we're matching words, not subwords.
        # A proper tokenizer (removing punctuation, stemming) would improve quality
        # but adds complexity. This is a solid starting point.
        tokenized_corpus = [text.lower().split() for text in texts]
        bm25 = BM25Okapi(tokenized_corpus)

        query_tokens = query.lower().split()
        scores = bm25.get_scores(query_tokens)

        # Sort all chunks by BM25 score, keep top-n with score > 0
        ranked = sorted(
            enumerate(scores), key=lambda x: x[1], reverse=True
        )

        output = []
        for idx, score in ranked[:n_results]:
            if score <= 0:
                break  # BM25 score of 0 means no query term appeared in the doc
            output.append({
                "id": ids[idx],
                "text": texts[idx],
                "source": metadatas[idx].get("source", "unknown"),
                "chunk_index": metadatas[idx].get("chunk_index", 0),
                "score": round(score, 4),
            })

        return output

    def _reciprocal_rank_fusion(
        self,
        semantic_results: list[dict],
        keyword_results: list[dict],
        k: int = 60,
    ) -> list[dict]:
        """
        Merge two ranked lists using Reciprocal Rank Fusion (RRF).

        RRF formula: score(doc) = Σ_list [ 1 / (k + rank) ]
        where rank is 1-indexed and k=60 is a smoothing constant.

        WHY k=60?
        Empirically shown in the original RRF paper (Cormack et al., 2009) to work
        well across many retrieval tasks. It prevents the top-ranked result from
        completely dominating — a doc ranked #1 gets 1/61 ≈ 0.016, not infinity.

        WHY RRF instead of score normalization?
        Normalizing and adding raw scores (cosine + BM25) is tricky because:
        - Cosine scores are in [0, 1]; BM25 scores are unbounded and vary by corpus size
        - You'd need to know the score distributions to normalize fairly
        RRF sidesteps this by only using ranks, not raw scores — robust and simple.

        Example:
          semantic: [A=rank1, B=rank2, C=rank3]
          keyword:  [B=rank1, D=rank2, A=rank3]

          RRF scores (k=60):
            A: 1/61 + 1/63 = 0.0326  ← appears in both, wins overall
            B: 1/62 + 1/61 = 0.0325
            D: 1/62        = 0.0161
            C: 1/63        = 0.0159
        """
        rrf_scores: dict[str, dict] = {}

        for rank, result in enumerate(semantic_results):
            doc_id = result["id"]
            if doc_id not in rrf_scores:
                rrf_scores[doc_id] = {**result, "score": 0.0}
            rrf_scores[doc_id]["score"] += 1.0 / (k + rank + 1)

        for rank, result in enumerate(keyword_results):
            doc_id = result["id"]
            if doc_id not in rrf_scores:
                rrf_scores[doc_id] = {**result, "score": 0.0}
            rrf_scores[doc_id]["score"] += 1.0 / (k + rank + 1)

        # Sort by combined RRF score, strip internal 'id' field from output
        merged = sorted(rrf_scores.values(), key=lambda x: x["score"], reverse=True)

        return [
            {
                "text": r["text"],
                "source": r["source"],
                "chunk_index": r["chunk_index"],
                "score": round(r["score"], 6),
            }
            for r in merged
        ]

    # ─── STATS / MANAGEMENT ───────────────────────────────────────────────────

    def get_stats(self) -> dict:
        """
        Return statistics about the knowledge base.

        Returns:
            Dict with: total_chunks (int), documents (list of unique filenames)
        """
        total = self.collection.count()

        if total == 0:
            return {"total_chunks": 0, "documents": []}

        all_meta = self.collection.get(include=["metadatas"])["metadatas"]
        documents = sorted(set(m.get("source", "unknown") for m in all_meta))

        return {"total_chunks": total, "documents": documents}

    def clear_collection(self) -> None:
        """Delete all chunks from the collection (equivalent to TRUNCATE TABLE)."""
        self.client.delete_collection(name=COLLECTION_NAME)
        self.collection = self.client.get_or_create_collection(
            name=COLLECTION_NAME,
            embedding_function=self.embedding_fn,
            metadata={"hnsw:space": "cosine"},
        )
        print(f"✓ Cleared collection '{COLLECTION_NAME}'")
