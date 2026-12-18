# Banking Service Agent

A Python demonstration of a grounded banking customer-service agent. It uses
synthetic customer records, a local Ollama model, and a hybrid search index over
the supplied policy documents.

## What it does

- Loads a customer's account state when a session starts.
- Lets an LLM planner choose whether to answer from available account data,
  retrieve policy evidence, or create a service request.
- Re-plans after each tool result, with a bounded number of steps and safeguards
  against repeating a service request.
- Uses hybrid semantic and keyword retrieval when policy evidence is needed.
- Generates answers from account and policy evidence, validates citations, and
  reports successful service requests.

This project is a local demonstration, not a production banking system. All
customer data is synthetic.

## Requirements

- Python 3.10 or later
- [Ollama](https://ollama.com/) running locally
- The `qwen2.5:7b-instruct` model for answer generation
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
ollama pull qwen2.5:7b-instruct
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

## Project layout

```text
agent/       Planning, tool execution, grounded response generation
data/        Synthetic accounts, policy corpus, and prebuilt search index
evaluation/  Retrieval and answer evaluation scripts and fixtures
ingestion/   Policy loading, chunking, and embedding
retrieval/   FAISS vector search, keyword search, and hybrid ranking
tools/       Account lookup and service-request tools
test/        Focused tests for the agent and supporting components
```

`get_account_state` reads the supplied synthetic account data. Successful
service requests are written to `data/service_requests.jsonl`. The routing
categories and service levels are derived from the service-routing policy.
