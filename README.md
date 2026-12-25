# Retrieval and Evidence System 
## Executive Summary

This repository implements a custom retrieval pipeline over Ghana's 2025 Budget Statement and election-result data. It combines sentence-aware corpus preparation, dense retrieval with ChromaDB, TF-IDF lexical retrieval, query expansion, and a PyTorch-backed cross-encoder reranker. FastAPI exposes a REST query endpoint, while Streamlit provides an interactive evidence-review interface.

The system deliberately avoids orchestration frameworks such as LangChain and LlamaIndex. This keeps chunk construction, candidate selection, score fusion, persistence, and runtime behavior visible and independently configurable. That control is useful for studying retrieval errors, memory use, and latency trade-offs; it does not by itself establish lower latency or better answer quality. Those properties require workload-specific benchmarks.

The application combines retrieval with grounded answer generation through one shared RAG pipeline. It returns source passages and abstains when a question appears out of domain or retrieved evidence is weak. A deterministic extraction path answers the supported 2025 Ministry of Education allocation question; other supported questions can be answered by a locally hosted Ollama model, with passage-number citations. Citation checking verifies that cited passage numbers exist, but does not prove that the claims are entailed by those passages.

## Key Features and Architectural Decisions

- **Sentence-aware preparation:** builds retrieval chunks from the election CSV and cleaned budget text, retaining complete election rows and avoiding arbitrary word-level cuts.
- **Query expansion:** adds domain-relevant variants for selected budget and election queries. Education budget questions receive a targeted Ministry of Education query.
- **Hybrid candidate generation:** combines dense vector candidates with corpus-wide TF-IDF candidates, so exact lexical matches can enter the pool even when vector search misses them.
- **Dense retrieval:** encodes queries and passages independently with `sentence-transformers/all-MiniLM-L6-v2`; normalized embeddings are searched in ChromaDB using cosine distance on its HNSW index.
- **Cross-encoder re-ranking:** scores query-passage pairs with `cross-encoder/ms-marco-MiniLM-L-6-v2` when available; a hybrid-score fallback is used if the model cannot load. The specialized education-summary path prioritizes its table row using hybrid retrieval scores.
- **Evidence gate:** limits supported responses to the indexed Ghana budget and election domain and rejects weak or invalid similarity scores. This is a conservative heuristic, not a proof that a passage entails an answer.
- **Grounded answer generation:** supported queries can be sent to a local Ollama model through its OpenAI-compatible API. Answers must cite numbered retrieved passages; unsupported queries are refused.
- **REST and interactive interfaces:** FastAPI and Streamlit display generated answers, citations, and retrieved passages.
- **Containerized local deployment:** Docker Compose runs the API and UI as separate services. The image downloads Python dependencies during build and Hugging Face models on first startup unless their cache is already populated.

## Architecture

### Implemented Request Path

```mermaid
flowchart LR
    A[Cleaned budget text and election CSV] --> B[Sentence-aware corpus chunks]
    B --> C[Normalized sentence-transformer embeddings]
    B --> D[TF-IDF corpus index]
    C --> E[ChromaDB HNSW cosine search]
    D --> F[Corpus-wide lexical candidate search]
    Q[User query] --> X[Query expansion]
    X --> E
    X --> F
    E --> G[Candidate union and hybrid scoring]
    F --> G
    G --> H[Cross-encoder re-ranking or fallback]
    H --> I[Scope and evidence gate]
    I --> J[Shared RAG pipeline]
    J --> K{Evidence sufficient?}
    K -->|No| L[Abstain and show evidence]
    K -->|Yes| M{Known table question?}
    M -->|Yes| N[Deterministic extraction with citation]
    M -->|No| O[Ollama answer generation with citations]
    N --> P[FastAPI or Streamlit response]
    O --> P
    L --> P
```

FastAPI and Streamlit call the same pipeline and corpus loader. Each runs in its own process and builds an in-memory retrieval index once; Streamlit caches its pipeline across reruns, and the API initializes its pipeline on the first query. Corpus paths are resolved relative to the project, not the process working directory.

### Generation Boundary

For supported queries, the application passes numbered retrieved passages to the configured LLM. The generator prompt instructs the model to use only those passages and cite them; the application rejects answers with missing or out-of-range citation numbers. This check is not a factuality or entailment verifier.

## Retrieval Method

### Bi-Encoder Recall and Cross-Encoder Precision

The bi-encoder embeds a query and each document independently:

\[
\mathbf{q} = f_q(q), \qquad \mathbf{d}_i = f_d(d_i)
\]

Because the embedding vectors are L2-normalized, dense similarity is computed as cosine similarity:

\[
s_{\text{cos}}(q,d_i) = \mathbf{q}^{\mathsf{T}}\mathbf{d}_i
\]

The independent document embeddings can be indexed once, allowing approximate nearest-neighbor search over the corpus. This favors retrieval throughput and recall, but a nearest neighbor can be topically related without answering the question.

A cross-encoder instead jointly processes each query-document pair:

\[
s_{\text{cross}}(q,d_i) = g([q; d_i])
\]

Joint attention can improve fine-grained relevance ordering, at the cost of running inference for each candidate pair. In this implementation, cross-encoder outputs are used for ranking, not as calibrated probabilities of factual support. The evidence gate uses the hybrid retrieval signals and scope heuristics.

### Approximate Nearest Neighbors

ChromaDB's HNSW index provides approximate nearest-neighbor search. HNSW is the search/indexing method; cosine similarity is the embedding comparison metric. They are complementary parts of the dense retrieval stage, not competing similarity measures.

## Technical Stack

| Area | Technologies | Role |
|---|---|---|
| Machine learning and NLP | PyTorch, Hugging Face Transformers, Sentence Transformers, scikit-learn | Dense embeddings, cross-encoder inference, and TF-IDF lexical scoring |
| Vector database | ChromaDB with HNSW and cosine distance | Approximate nearest-neighbor retrieval over normalized embeddings |
| Backend/API | FastAPI, Uvicorn, Pydantic | REST health and query endpoints |
| Answer generation | Ollama (OpenAI-compatible local API) | Locally generated answers grounded in retrieved passages |
| User interface | Streamlit | Interactive query and retrieved-evidence review |
| Data preparation | Python, CSV/JSON, sentence-aware chunking | Prepare budget text and election records for indexing |
| Deployment | Docker, Docker Compose | Containerized API and UI services |

## Repository Layout

```text
RAG-System/
├── app.py                         # Streamlit interface
├── api.py                         # FastAPI application and query endpoint
├── modules/
│   ├── answering.py               # Conservative education-table answer extraction
│   ├── chunker.py                 # Sentence-aware corpus preparation
│   ├── embedding.py               # Sentence Transformer embedding wrapper
│   ├── evidence.py                # Scope and evidence sufficiency heuristics
│   ├── generator.py               # Local LLM answer generation and citation checks
│   ├── keyword_search.py          # TF-IDF retrieval
│   ├── models.py                  # Retrieved-document schema
│   ├── query_expansion.py         # Domain-specific expansion
│   ├── rag.py                     # Shared retrieval, evidence, and answer orchestration
│   ├── reranker.py                # Cross-encoder and fallback ranking
│   ├── retrieval_engine.py        # Hybrid retrieval orchestration
│   └── vector_store.py            # ChromaDB wrapper
├── 2025-Budget-Statement-and-Economic-Policy_v4.pdf
├── Ghana_Election_Result.csv
├── cleaned_budget_text.txt
├── processed_chunks.json
├── Dockerfile
├── docker-compose.yml
├── .gitignore
├── .dockerignore
├── requirements.txt
├── evaluate.py                    # Smoke-test questions against the running API
├── test_generator.py              # Focused citation/refusal tests
├── test_rag.py                    # Shared RAG pipeline behavior tests
└── test_chunker.py                # Corpus cache freshness test
```

## Local Installation

### Prerequisites

- Python 3.11 or 3.12
- Git
- Internet access for dependency installation and first-time Hugging Face model downloads

Clone the repository. Replace the placeholder URL with the URL of the published repository:

```bash
git clone https://github.com/<your-account>/<your-repository>.git
cd RAG-System
```

Create and activate a virtual environment.

**Windows PowerShell:**

```powershell
py -3.12 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
```

**macOS or Linux:**

```bash
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
```

The retrieval models download from Hugging Face on first use. Answer generation uses Ollama's OpenAI-compatible endpoint at `http://localhost:11434/v1` by default; the default model is `llama3.2`. Configure `LLM_BASE_URL`, `LLM_MODEL`, or `LLM_API_KEY` if needed. No paid API key is required for local Ollama use.

Install and start Ollama, then download the model:

```bash
ollama pull llama3.2
```

Install Python dependencies and start the API:

```bash
python -m pip install -r requirements.txt
python -m uvicorn api:app --reload --host 127.0.0.1 --port 8000
```

In another terminal, run the API smoke evaluation:

```bash
python evaluate.py
```

Start the interface in a third terminal:

```bash
python -m streamlit run app.py --server.port 8501
```

Run the API and UI in separate terminals from the repository root.

**Terminal 1 - FastAPI:**

```bash
python -m uvicorn api:app --reload --host 127.0.0.1 --port 8000
```

The API is available at `http://127.0.0.1:8000`; interactive OpenAPI documentation is at `http://127.0.0.1:8000/docs`.

Run the local unit tests from the project root:

```bash
python -m unittest discover -v
```

**Terminal 2 - Streamlit:**

```bash
python -m streamlit run app.py --server.port 8501
```

The UI is available at `http://localhost:8501`.

Example API request:

```bash
curl -X POST http://127.0.0.1:8000/query \
  -H "Content-Type: application/json" \
  -d '{"query":"What was allocated to education in the 2025 budget?","k":5}'
```

The API returns retrieved passages, a `supported` flag, the generated answer, and its citation numbers. If Ollama is unavailable, the response includes a `generation_error`; retrieval evidence is still returned. The UI displays an explicit error when generation fails.

## Docker Deployment

Docker and the Docker Compose plugin are required. From the repository root:

```bash
docker compose up --build
```

- Streamlit: `http://localhost:8501`
- FastAPI: `http://localhost:8000`
- FastAPI OpenAPI docs: `http://localhost:8000/docs`

Stop the services with `Ctrl+C`, or run `docker compose down` from another terminal. The first image build installs Python dependencies; the first service startup may download the embedding and cross-encoder models. This is a host-Python-independent deployment, not an offline or network-free install.

## Evaluation Status

No reproducible benchmark results or held-out evaluation set are currently committed to this repository. Therefore, Recall@10, Precision@3, and hallucination reduction must be treated as **not measured**, not as established system performance. An approximately 42% hallucination-reduction figure has been suggested as a target/claim, but this repository does not contain the experiment needed to substantiate it.

| Measure | Naive bi-encoder baseline | Hybrid retrieval with re-ranking | Evidence status |
|---|---:|---:|---|
| Recall@10 | Not measured | Not measured | Requires labeled relevant passages and a fixed query set |
| Precision@3 | Not measured | Not measured | Requires relevance judgments at rank 3 |
| Hallucination-rate reduction | Baseline not measured | Approximately 42% is an unverified target, not a result | Requires answer-level factuality annotations and a documented protocol |

A defensible comparison should freeze the corpus and query set, report query-level metrics with the same relevance labels, specify the retrieval configuration and model versions, and include confidence intervals or per-query results. The included `evaluate.py` is a smoke check, not a benchmark: it checks whether example queries are answered or refused and does not measure factual accuracy or hallucination reduction.

## Limitations and Responsible Interpretation

- Retrieval relevance is not equivalent to factual entailment. Inspect source passages before relying on a result.
- The evidence/scope gate is heuristic and can reject valid questions or accept weakly related passages; it is not a calibrated confidence estimator.
- Citation-number checks do not establish that generated claims are supported or accurate; inspect the cited passages before relying on an answer.
- The API and Streamlit each load their own in-memory index because they run as separate processes. Within each process, the index is reused instead of being rebuilt on every request or Streamlit rerun.
- Cross-encoder availability depends on successfully loading the Hugging Face model. The reranker falls back to hybrid-score ordering if initialization fails.
- First startup requires access to Hugging Face model artifacts unless they are already cached. Local LLM generation also requires Ollama to be running with the configured model available.
- The Docker Compose services connect to Ollama on the host through `host.docker.internal`; Ollama itself is not included in the Compose stack.
