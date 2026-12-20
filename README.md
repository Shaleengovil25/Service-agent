# Banking Service Agent

A Python demonstration of a grounded banking customer-service agent. It uses
synthetic customer records, a local Ollama model, and a hybrid search index over
the supplied policy documents.

## What it does

- Loads a customer's account state when a session starts.
- Retrieves relevant policy evidence with hybrid semantic and keyword search.
- Uses an LLM planner to assess the account state and policy evidence, and
  create a service request only when policy and routing rules support it.
- Generates a grounded answer from account, policy, and tool evidence, then
  validates citations and reports successful service requests.

This project is a local demonstration, not a production banking system. All
customer data is synthetic.

## Architecture

```mermaid
flowchart LR
    User[Customer] --> CLI[CLI]
    CLI --> Agent[ServiceAgent]

    Accounts[(Synthetic accounts)] --> AccountTool[get_account_state]
    AccountTool -->|account state| Agent

    PolicyDocs[Policy documents] --> Index[(FAISS index and chunks)]
    Agent -->|query| Retriever[Hybrid retrieval: semantic + BM25]
    Index --> Retriever
    Retriever -->|policy evidence| Agent

    Agent --> Planner[Planner / LLM 1]
    Planner -->|plan| Agent
    Agent -->|if selected| RequestTool[Service request tool]
    RequestTool --> RequestLog[(service_requests.jsonl)]
    RequestTool -->|tool result| Agent

    Agent --> Answer[RAG answer / LLM 2]
    Answer --> Citations[Citation validation]
    Citations --> CLI
```

## Requirements

- Python 3.10 or later
- [Ollama](https://ollama.com/) running locally
- The `qwen3:8b` model for answer generation (or another model selected with
  `--model`)
- The `BAAI/bge-small-en-v1.5` sentence-transformer model available in the local
  Hugging Face cache

## Setup and run instructions

### Setup

Create and activate a virtual environment, then install the project
dependencies:

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
```

Pull the Ollama chat model:

```bash
ollama pull qwen3:8b
```

The embedding model is loaded with local-only mode. If it is not already cached,
download it once before building or loading the index:

```bash
python -c "from sentence_transformers import SentenceTransformer; SentenceTransformer('BAAI/bge-small-en-v1.5')"
```

The prebuilt index is in `data/indexes/`. Rebuild it after changing policy
documents or if the index files are missing:

```bash
python build_index.py
```

### Run

Start the command-line agent with the defaults:

```bash
python main.py
```

The CLI defaults to the `qwen3:8b` Ollama model and retrieves the top 3 policy
chunks. Select another locally available Ollama model with `--model`:

```bash
python main.py --model MODEL_NAME
```

Replace `MODEL_NAME` with the name of a model already available in Ollama.

Add `--trace` to print retrieval latency, each LLM call's latency and input/output
token counts, and total request latency:

```bash
python main.py --trace
```

At the customer ID prompt, enter an ID that exists in `data/accounts.json`.
Unknown IDs are rejected and no chat session starts. Once verified, ask a
question or request a service action. Cited policy and tool evidence is printed
as a deduplicated reference list. Type `logout` to end the current session and
switch customers, or `exit` to quit.

## Execution flow

1. **Startup:** `main.py` creates the hybrid retriever from the local embedding
   model and saved FAISS index, then configures service-request routing from
   indexed routing-policy evidence.
2. **Customer session:** the account tool loads the synthetic customer record.
   The agent keeps that verified state for the session; `logout` clears it.
3. **Policy retrieval:** for each query, semantic and BM25 keyword results are
   combined with reciprocal-rank fusion. Routing-policy chunks are also made
   available to the planner.
4. **Planning (LLM call 1):** the planner receives the query, account state,
   policy evidence, and valid routing categories. It chooses an outcome:
   `allowed`, `denied`, `uncertain`, or `not_applicable`, and an action:
   `final_answer` or `raise_service_request`. Schema checks reject invalid
   outcomes, unsupported evidence IDs, and invalid request categories. A
   submitted service request is not an approval of the requested action.
5. **Optional tool execution:** when the plan supports a service request, the
   tool validates its category against the routing policy and writes the
   successful request to `data/service_requests.jsonl`. Otherwise no request
   is created.
6. **Answer generation (LLM call 2):** the answer model receives filtered
   account data, policy evidence, actual tool results, and the planner's
   disposition. The response schema and citations are validated before the
   answer is returned.
7. **Trace output:** with `--trace`, the CLI prints retrieval latency, latency
   and input/output tokens for both LLM calls, and total request latency.

## Tool design and usage

The agent uses the two fixed tool contracts documented in `data/tools.md`:

| Tool | Purpose and behavior |
| --- | --- |
| `get_account_state(customer_id)` | Loads a synthetic customer account at session start. Unknown IDs are rejected. The simulated service adds about 400 ms latency and can time out; `ToolExecutor` retries timeouts up to three times with exponential backoff. |
| `raise_service_request(customer_id, category, summary)` | Creates a simulated request only when the planner selects that action. The category must match a queue parsed from the routing policy; invalid categories are rejected rather than guessed. A successful call returns a request ID, queue, and SLA, and appends the request record to `data/service_requests.jsonl`. |

These are internal tools called by the agent; users interact through the CLI
rather than invoking the functions directly. A successful service request
records a request, not approval or completion of the requested action.

## Evaluation

Retrieval evaluation uses 12 labeled queries and reports Hit@K, Recall@K,
MRR@K, average latency, and P95 latency at K=3:

```bash
PYTHONPATH=. python evaluation/retrieval_evaluator.py
```

The evaluator writes its detailed results to
`evaluation/retrieval_report.json`.

| Mode | Hit@K | Recall@K | MRR@K | Avg latency (ms) | P95 latency (ms) |
| --- | ---: | ---: | ---: | ---: | ---: |
| Semantic | 0.8333 | 0.7500 | 0.7361 | 5.321 | 10.363 |
| Keyword | 0.9167 | 0.8750 | 0.8333 | 0.048 | 0.077 |
| Hybrid | 0.9167 | 0.9167 | 0.8194 | 4.550 | 5.313 |

These are results from the current local evaluation run; latency varies by
hardware and environment. Answer quality has been evaluated manually, so no
automated answer-evaluation score is reported.

The following are averages across the four interactive requests recorded in
`demo.txt`. This small sample is separate from the 12-query retrieval
benchmark:

| Stage | Avg latency (ms) | Avg input tokens | Avg output tokens |
| --- | ---: | ---: | ---: |
| Retrieval | 287.22 | n/a | n/a |
| LLM call 1 (planning) | 16,263.92 | 1,532.75 | 319 |
| LLM call 2 (answer) | 14,573.64 | 1,389.50 | 297 |
| Total request | 31,135.31 | n/a | n/a |

## Key design decisions

- **Hybrid retrieval:** combines semantic similarity with BM25 keyword search
  using reciprocal-rank fusion, so both paraphrases and exact terms or IDs can
  contribute evidence.
- **Separate planning and answering:** one LLM call produces a structured
  disposition and optional tool action; a second generates the customer-facing
  response from the verified results.
- **Evidence-constrained output:** structured schemas validate planner and
  answer fields, while citation validation ensures claims reference supplied
  evidence IDs.
- **Policy-derived routing:** allowed queues and service levels are parsed from
  the indexed routing policy rather than duplicated as a hardcoded allowlist.
- **Versioned prompts:** planner and answer system prompts live in `prompts.yml`
  with individual version labels.
- **Local-first demonstration:** Ollama and the cached embedding model run
  locally, and sample account data is synthetic.

## Trade-offs and limitations

- The planner is an LLM, not a deterministic eligibility engine. Schema and
  evidence checks constrain its output but do not replace independent policy
  governance or human review.
- Retrieval quality depends on the supplied documents, chunking, and index
  snapshot. The reported retrieval scores are for 12 labeled queries and may
  not generalize to other questions or policy corpora.
- Retrieval latency is measured locally and varies by machine; embedding model
  availability and Ollama model performance also affect end-to-end response
  time.
- The account and request tools are local simulations backed by JSON files.
  They do not provide production authentication, durable database guarantees,
  concurrency controls, or real banking integrations.
- Answer quality was reviewed manually; the project does not currently produce
  an automated answer-quality score.

## Project structure

```text
.
├── README.md                                      # Project overview, setup, run instructions, and this file guide
├── requirements.txt                               # Python dependencies
├── main.py                                        # Interactive command-line banking service agent
├── build_index.py                                 # Loads, chunks, embeds, and saves the policy search index
├── debug_retrieval.py                             # Prints semantic, keyword, and hybrid retrieval results for a sample query
├── demo.txt                                        # Sample CLI interaction with per-request latency and token traces
├── demo/
│   ├── Banking Service Agent — Technical Assessment.pptx # Presentation describing the technical assessment
│   └── demo.txt                                    # Sample CLI walkthrough with request traces
├── prompts.yml                                    # Versioned system prompts for the planner and customer response
├── agent/
│   ├── citation_validator.py                      # Validates evidence IDs and resolves citations for output
│   ├── llm_client.py                              # Ollama HTTP client and response/error handling
│   ├── prompt_builder.py                          # Builds grounded generation prompts and filters restricted account fields
│   ├── prompts.py                                 # Loads and validates prompts.yml
│   ├── rag_pipeline.py                            # Generates and validates grounded customer-facing answers
│   ├── schemas.py                                 # Pydantic response, planning, and evidence schemas
│   ├── service_agent.py                           # Coordinates customer sessions, retrieval, planning, tools, and responses
│   ├── tool_executor.py                           # Executes account and service-request tools with retry/trace handling
│   └── tool_planner.py                            # Uses the LLM to assess policy evidence and select an allowed action
├── ingestion/
│   ├── document_loader.py                         # Loads policy files and extracts titles and metadata
│   ├── chunking.py                                # Splits policy documents into metadata-rich text chunks
│   └── embedding.py                               # Creates normalized document and query embeddings
├── retrieval/
│   ├── factory.py                                 # Constructs the embedding model and combined retriever
│   ├── hybrid_retriever.py                        # Runs semantic/keyword search and reciprocal-rank fusion
│   ├── keyword_store.py                           # BM25 keyword index and search
│   └── vector_store.py                            # FAISS vector index persistence, validation, and search
├── tools/
│   ├── account_tools.py                           # Reads synthetic customer account records
│   ├── exceptions.py                              # Exceptions shared by tool implementations
│   └── service_tools.py                           # Validates routing policy and appends simulated service requests
├── data/
│   ├── README_DATA.md                             # Describes the supplied synthetic data and exercise fixtures
│   ├── accounts.json                              # Synthetic customer account records used by the account tool
│   ├── eval_seed.csv                              # Seeded customer-service evaluation cases and expected behavior
│   ├── service_requests.jsonl                     # Append-only log of simulated requests created by the agent
│   ├── tools.md                                   # Contracts for the account and service-request tools
│   └── indexes/
│       ├── chunks.json                            # Policy chunk text and metadata corresponding to the vector index
│       ├── manifest.json                          # Index model, dimensions, counts, and integrity checksums
│       └── policies.faiss                         # Prebuilt FAISS policy vector index
├── evaluation/
│   ├── evaluate_answers.py                        # Empty placeholder; no answer-evaluation logic is currently implemented
│   ├── retrieval_evaluator.py                     # Compares retrieval modes using seeded cases and ranking/latency metrics
│   ├── retrieval_cases.json                       # Queries and expected relevant policy chunk IDs for retrieval evaluation
│   ├── retrieval_report.json                      # Saved retrieval comparison results
│   ├── rag_smoke_report.json                      # Saved RAG smoke-test results
│   ├── service_agent_smoke_report.json            # Saved service-agent smoke-test results
│   └── service_agent_smoke_report_baseline.json   # Baseline service-agent smoke-test results for comparison
```

`get_account_state` reads the supplied synthetic account data. Successful
service requests are written to `data/service_requests.jsonl`. The routing
categories and service levels are derived from the service-routing policy.
