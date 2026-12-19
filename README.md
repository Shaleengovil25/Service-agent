# Banking Service Agent

A Python demonstration of a grounded banking customer-service agent. It uses
synthetic customer records, a local Ollama model, and a hybrid search index over
the supplied policy documents.

## What it does

- Loads a customer's account state when a session starts.
- Uses an LLM planner to assess account state and retrieved policy evidence,
  then decide whether a service request is supported.
- Uses hybrid semantic and keyword retrieval when policy evidence is needed.
- Generates answers from account and policy evidence, validates citations, and
  reports successful service requests.

This project is a local demonstration, not a production banking system. All
customer data is synthetic.

## Requirements

- Python 3.10 or later
- [Ollama](https://ollama.com/) running locally
- The `qwen3:8b` model for answer generation (or another model selected with
  `--model`)
- The `BAAI/bge-small-en-v1.5` sentence-transformer model available in the local
  Hugging Face cache

## Setup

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

## Run

Start the standard command-line agent:

```bash
python main.py
```

Enter a synthetic customer ID when prompted, then ask a question or request a
service action. Type `logout` to switch customers or `exit` to quit.

## Tests

Run the service-agent smoke test and the seeded evaluation cases from
`data/eval_seed.csv`:

```bash
PYTHONPATH=. python test/test_service_agent.py
```

The runner writes detailed results to
`evaluation/service_agent_smoke_report.json`. It requires the local Ollama
model and cached embedding model. Other scripts under `test/` exercise
retrieval, ingestion, tools, and model-backed flows.

## Project structure

```text
.
├── README.md                                      # Project overview, setup, run instructions, and this file guide
├── requirements.txt                               # Python dependencies
├── main.py                                        # Interactive command-line banking service agent
├── build_index.py                                 # Loads, chunks, embeds, and saves the policy search index
├── debug_retrieval.py                             # Prints semantic, keyword, and hybrid retrieval results for a sample query
├── agent/
│   ├── citation_validator.py                      # Validates evidence IDs and resolves citations for output
│   ├── llm_client.py                              # Ollama HTTP client and response/error handling
│   ├── prompt_builder.py                          # Builds grounded generation prompts and filters restricted account fields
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
│   ├── indexes/
│   │   ├── chunks.json                            # Policy chunk text and metadata corresponding to the vector index
│   │   ├── manifest.json                          # Index model, dimensions, counts, and integrity checksums
│   │   └── policies.faiss                         # Prebuilt FAISS policy vector index
│   └── policy_corpus/
│       ├── POL-CON-004_vulnerable_customers.md    # Vulnerable-customer safeguards and credit-limit restrictions
│       ├── POL-CRD-001_credit_limit_increase.md   # Credit-limit increase eligibility and process
│       ├── POL-CRD-002_income_assessment.md       # Income assessment standards
│       ├── POL-CRD-003_thin_file_customers.md     # Rules for thin-file and new-to-credit customers
│       ├── POL-CRD-011_limit_review_cycle.md      # Limit review timing guidance
│       ├── POL-FEE-007_fees_and_charges.md        # Fees, charges, and fee-waiver information
│       ├── POL-GOV-009_adverse_action_reasons.md  # Permitted adverse-action reason disclosures
│       ├── POL-KYC-008_re_kyc.md                  # Periodic KYC refresh and re-KYC requirements
│       ├── POL-OPS-012_agent_desktop_notes.md     # Informal desktop notes (not authoritative policy)
│       ├── POL-PRD-010_product_terms_summary.md   # Product-specific terms and rates
│       ├── POL-SVC-005_dispute_handling.md        # Transaction dispute handling procedures
│       └── POL-SVC-006_service_request_routing.md # Service-request categories, queues, and service levels
├── evaluation/
│   ├── evaluate_answers.py                        # Empty placeholder; no answer-evaluation logic is currently implemented
│   ├── retrieval_evaluator.py                     # Compares retrieval modes using seeded cases and ranking/latency metrics
│   ├── retrieval_cases.json                       # Queries and expected relevant policy chunk IDs for retrieval evaluation
│   ├── retrieval_report.json                      # Saved retrieval comparison results
│   ├── rag_smoke_report.json                      # Saved RAG smoke-test results
│   ├── service_agent_smoke_report.json            # Saved service-agent smoke-test results
│   └── service_agent_smoke_report_baseline.json   # Baseline service-agent smoke-test results for comparison
```

The files under `test/` are intentionally omitted from this inventory.
`get_account_state` reads the supplied synthetic account data. Successful
service requests are written to `data/service_requests.jsonl`. The routing
categories and service levels are derived from the service-routing policy.
