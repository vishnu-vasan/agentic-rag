# RAG in Practice: A Practical Guide

## Why RAG Exists

Large language models are trained on static snapshots of the internet. When you ask GPT-4 about an event from last week, or ask it about your company's internal documentation, it simply doesn't know. You have two options:

1. **Fine-tuning**: Re-train (or adapt) the model on your data. Expensive, slow, can't update frequently.
2. **RAG**: At query time, retrieve relevant documents and inject them into the prompt. Cheap, fast, always up to date.

RAG is the dominant approach for knowledge-intensive applications in production.

## Chunking Strategies

Chunking is dividing your documents into smaller pieces before embedding them. This is arguably the most important decision in a RAG system — poor chunking leads to poor retrieval.

### Why Not Embed Whole Documents?

One embedding vector represents the "center of mass" of all the text it covers. A chapter-length embedding is too diffuse — it doesn't closely match any specific query. A sentence-length embedding is too sparse — one query could match dozens of fragments that don't contain enough context to answer questions.

The sweet spot: chunks of 300-800 words, with overlap.

### Fixed-Size Chunking (what this project uses)

Split by a fixed word count with overlap between chunks.

```
Document: "The quick brown fox... [500 words] ...jumps over the lazy dog"

Chunk 0: words 0-499    [500 words]
Chunk 1: words 400-899  [500 words, 100-word overlap with chunk 0]
Chunk 2: words 800-1299 [500 words, 100-word overlap with chunk 1]
```

**Pros**: Simple, predictable chunk sizes, easy to implement
**Cons**: May split sentences/paragraphs at awkward places

**When to use**: General-purpose RAG, mixed document types, starting point

### Recursive Character Splitting

Used by LangChain's RecursiveCharacterTextSplitter. Tries to split on natural boundaries (paragraphs → sentences → words → characters).

```python
# Pseudocode: split on "\n\n", then "\n", then " ", then ""
splitters = ["\n\n", "\n", " ", ""]
for splitter in splitters:
    if len(text) > max_size:
        text = split(text, splitter)
```

**Pros**: Respects natural text structure (paragraph breaks, sentences)
**Cons**: Chunks vary significantly in size

**When to use**: Well-structured documents (books, articles, documentation)

### Semantic Chunking

Split when the topic changes, detected by embedding similarity between sentences.

```
Sentence 1: "Neural networks learn from data."  (embedding A)
Sentence 2: "Backpropagation adjusts weights."  (embedding B)
Sentence 3: "Now let's talk about transformers." (embedding C)
→ Low similarity between B and C → split here
```

**Pros**: Chunks are topically coherent — great for retrieval
**Cons**: Requires embedding every sentence (expensive), complex to implement

**When to use**: High-quality RAG where accuracy matters more than cost

### Document-Aware Chunking

Respect the document's natural structure: headings, sections, code blocks.

For Markdown: split at `##` headers
For PDFs: split at page breaks or visual sections
For code: split at function/class boundaries

**Pros**: Preserves structural meaning
**Cons**: Document-type specific, requires parsing

**When to use**: Structured documents (technical docs, academic papers)

## Embedding Models

Embeddings convert text into numerical vectors. Similar texts get vectors that are "close" in the high-dimensional space. The choice of embedding model dramatically affects retrieval quality.

### Sentence Transformers (local, free)

The `sentence-transformers` library provides models you run locally:

- **all-MiniLM-L6-v2** (80MB): Fast, good quality, used by ChromaDB's default. Best for getting started.
- **all-mpnet-base-v2** (420MB): Higher quality, slower, 768-dimensional vectors
- **multi-qa-mpnet-base-dot-v1**: Specifically fine-tuned for question-answer retrieval

All of these are free and run on CPU (no GPU required, though GPU is faster).

### API-Based Embeddings

- **OpenAI text-embedding-3-small**: 1536 dimensions, excellent quality, $0.02/1M tokens
- **OpenAI text-embedding-3-large**: 3072 dimensions, even better quality, $0.13/1M tokens
- **Cohere embed-v3**: Competitive quality, designed specifically for RAG

**Tradeoff**: Local models are free and private; API models are higher quality but cost money and send your data to external servers.

### The Critical Rule: One Model Per Collection

**Never mix embedding models in the same vector store collection.**

If you embed document chunks with model A and then query with model B, the vectors live in different "spaces" — distances between them are meaningless. You'll get terrible retrieval. Always use the same model for both ingestion and querying.

## Vector Databases

A vector database stores embeddings and enables fast similarity search.

### ChromaDB (used in this project)

- **Type**: Open source, runs locally
- **Storage**: In-memory or persistent on disk
- **Scale**: Great up to millions of documents
- **API**: Simple Python client, easy to get started
- **Default embedding**: sentence-transformers all-MiniLM-L6-v2

```python
import chromadb
client = chromadb.PersistentClient(path="./db")
collection = client.get_or_create_collection("my_docs")
collection.add(documents=["text"], ids=["id1"])
results = collection.query(query_texts=["search query"], n_results=5)
```

### Pinecone

- **Type**: Cloud-hosted, fully managed
- **Scale**: Billions of vectors, real-time updates
- **Pricing**: Free tier available, then usage-based
- **Best for**: Production systems needing managed infrastructure

### Weaviate

- **Type**: Open source, can be self-hosted or cloud
- **Features**: Hybrid search (vector + keyword), GraphQL API
- **Strength**: Built-in support for object storage alongside vectors

### FAISS (Facebook AI Similarity Search)

- **Type**: Library (not a database), highly optimized
- **Speed**: Extremely fast, used in production at Meta scale
- **Tradeoff**: No persistence, no metadata filtering, bare-metal API

### Choosing a Vector Database

| Database  | Ease of Use | Scale     | Cost     | Recommended For              |
|-----------|-------------|-----------|----------|------------------------------|
| ChromaDB  | ★★★★★       | Millions  | Free     | Local dev, small projects    |
| Pinecone  | ★★★★        | Billions  | $$       | Production, managed service  |
| Weaviate  | ★★★         | Billions  | Free/$   | Hybrid search needs          |
| FAISS     | ★★          | Billions  | Free     | High-performance custom apps |

## Retrieval Strategies

How you retrieve chunks is as important as how you store them.

### Pure Semantic Search (what this project uses)

Embed the query → find nearest vectors by cosine similarity.

```
User query → embedding → cosine similarity against all stored vectors → top-K results
```

**Pros**: Finds conceptually related content even with different vocabulary
**Cons**: Can miss exact keyword matches ("GPT-4" won't match "GPT4" reliably)

### Keyword Search (BM25)

Traditional information retrieval — matches exact terms with TF-IDF weighting.

**Pros**: Exact matches, works well for proper nouns, codes, IDs
**Cons**: No semantic understanding ("automobile" won't match "car")

### Hybrid Search (semantic + keyword)

Combine both: semantic search finds concepts, keyword search finds exact terms. Merge the result sets with a Reciprocal Rank Fusion (RRF) algorithm.

```python
semantic_results = vector_search(query)
keyword_results = bm25_search(query)
final_results = reciprocal_rank_fusion(semantic_results, keyword_results)
```

**This is the current best practice** for production RAG systems. Most modern vector databases support hybrid search natively.

### HyDE (Hypothetical Document Embeddings)

Generate a hypothetical answer with the LLM, embed that, and use it to search.

```
User: "How does backpropagation work?"
HyDE step: LLM generates → "Backpropagation computes gradients by..."
Embed the hypothetical answer → search with that embedding
```

Why this works: The hypothetical answer is in the same "style" as your documents, so it maps more closely in embedding space.

### Maximum Marginal Relevance (MMR)

Instead of returning the top-K most similar chunks, return K chunks that are relevant AND diverse from each other.

```
Normal top-K: [chunk1, chunk2, chunk3] — all very similar to each other
MMR:          [chunk1, chunk4, chunk7] — relevant but each covers different aspects
```

**Prevents redundancy**: If your document has the same concept repeated in 10 places, normal search returns all 10. MMR returns 1 of those + 2 chunks covering other relevant topics.

## Re-ranking

Retrieval returns candidates; re-ranking re-orders them for relevance.

**Why re-rank?** Embedding similarity is a good first filter, but not perfectly correlated with "answers the question". Re-rankers are trained specifically to score query-document relevance.

```
Query → semantic search → 20 candidates → re-ranker → top 5 truly relevant → LLM
```

Popular re-rankers:
- **Cohere Rerank** (API-based)
- **BGE-Reranker** (local, open source)
- **cross-encoder/ms-marco-MiniLM** (local, fast)

Re-ranking typically improves RAG quality significantly (10-20% on benchmarks) at modest cost.

## Context Window Management

Even with retrieval, you need to fit everything into the LLM's context window.

### The Math

```
Context window: 128,000 tokens (Gemini 2.0 Flash)
System prompt:  ~500 tokens
Conversation:   ~2,000 tokens (multi-turn history)
Retrieved docs: 5 chunks × 500 words × ~1.3 tokens/word ≈ 3,250 tokens
Response:       ~500 tokens
Total:          ~6,250 tokens — well within the 128K limit
```

For most RAG use cases, context windows are large enough. But with long documents or many retrieved chunks, you need to be careful.

### Strategies for Large Context

1. **Chunk size reduction**: Smaller chunks = more fit in context
2. **Top-K reduction**: Retrieve fewer but better chunks
3. **Summarization**: Summarize retrieved chunks before injecting
4. **Selective injection**: Only inject chunks above a relevance threshold
5. **Map-reduce**: Process large documents in pieces, combine summaries

## Common Pitfalls and How to Avoid Them

### Pitfall 1: Chunks Too Large or Too Small

**Symptom**: Retrieval finds vaguely related chunks, but not the specific answer
**Fix**: Experiment with chunk sizes. Try 300, 500, and 800 words. Evaluate retrieval quality.

### Pitfall 2: No Overlap Between Chunks

**Symptom**: Answers that span chunk boundaries are split and retrieval misses them
**Fix**: Always use 10-20% overlap. E.g., 500-word chunks with 50-100 word overlap.

### Pitfall 3: Embedding Model Mismatch

**Symptom**: Re-indexing documents with a different model breaks all queries
**Fix**: Record which model was used to create a collection. Never mix models.

### Pitfall 4: Not Enough Retrieved Chunks

**Symptom**: Complex questions that need multiple pieces of information give partial answers
**Fix**: For agentic RAG, let the LLM decide to search multiple times. For naive RAG, retrieve more chunks (top-10 instead of top-5).

### Pitfall 5: Ignoring Metadata

**Symptom**: Cannot filter by date, author, document type
**Fix**: Store rich metadata with each chunk. Most vector DBs support metadata filtering.
Example: `collection.query(query_texts=["..."], where={"source": "rag-guide.md"})`

### Pitfall 6: Hallucination Despite RAG

**Symptom**: Model confidently answers with information NOT in the retrieved docs
**Fix**: Explicitly instruct the model in the system prompt: "Only answer based on the provided documents. If the information isn't there, say so."

### Pitfall 7: Not Evaluating RAG Quality

**Symptom**: You think retrieval works but don't actually know
**Fix**: Build an evaluation set — 20-50 question/answer pairs where you know the right answer. Score your RAG system against it. Frameworks: RAGAS, TruEra, LangSmith.

## Production Considerations

When moving from prototype to production:

**Caching**: Cache embeddings for common queries. Semantic caching (cache similar queries) can reduce costs significantly.

**Monitoring**: Log every query, retrieved chunks, and response. Track retrieval quality over time.

**Incremental updates**: Add new documents without re-embedding everything. Most vector DBs support this natively.

**Access control**: If different users should see different documents, store user/role metadata with chunks and filter at query time.

**Latency optimization**: Embedding a query takes ~50ms, vector search takes ~10ms, LLM generation takes ~500-2000ms. The LLM is almost always the bottleneck.

## The Future of RAG

RAG is evolving rapidly:

- **GraphRAG** (Microsoft): Build knowledge graphs from documents, traverse them for complex multi-hop questions
- **Agentic RAG** (this project!): Let the LLM decide retrieval strategy dynamically
- **Long-context models**: 1M+ token windows reduce retrieval needs, but RAG still wins for dynamic/private data
- **Multimodal RAG**: Embed images, audio, and video alongside text
- **Learned retrieval**: Fine-tune the retriever specifically for your domain
