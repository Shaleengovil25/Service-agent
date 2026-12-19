"""Simple interactive console for the two-call agent."""

import argparse

from agent.llm_client import OllamaClient
from agent.service_agent import ServiceAgent
from retrieval.factory import create_retriever
from tools import service_tools


def print_citations(result: dict) -> None:
    """Print a deduplicated reference list for cited evidence only."""
    printed = set()
    references = []

    for claim in result.get("claims", []):
        for citation in claim.get("citations", []):
            evidence_id = citation["evidence_id"]

            if evidence_id in printed:
                continue

            printed.add(evidence_id)

            if citation["evidence_type"] == "policy":
                references.append(
                    f"[{evidence_id}] {citation['document_id']} | "
                    f"{citation['title']} | {citation['section']}"
                )
            else:
                references.append(f"[{evidence_id}] {citation['tool']}")

    if references:
        print("\nReferences:")
        for reference in references:
            print(f"  {reference}")


def print_trace(result: dict) -> None:
    request_trace = result.get("trace", {}).get("request")
    if not request_trace:
        return

    def latency(value):
        return "n/a" if value is None else f"{value:.2f} ms"

    print("\nTrace:")
    print(f"  Retrieval latency: {latency(request_trace['retrieval_latency_ms'])}")
    for call_number in (1, 2):
        call = request_trace[f"llm_call_{call_number}"]
        print(
            f"  LLM call {call_number}: {latency(call['latency_ms'])}; "
            f"input tokens: {call['input_tokens']}; "
            f"output tokens: {call['output_tokens']}"
        )
    print(f"  Total latency: {latency(request_trace['total_latency_ms'])}")


def main():
    parser = argparse.ArgumentParser(description="banking service agent")
    parser.add_argument("--top-k", default=3)
    parser.add_argument("--model", default="qwen3:8b")
    parser.add_argument(
        "--trace",
        action="store_true",
        help="show request retrieval and LLM latency/token traces",
    )
    args = parser.parse_args()

    agent = ServiceAgent(
        create_retriever(),
        OllamaClient(model=args.model),
        args.top_k,
        trace_enabled=args.trace,
    )
    configure = getattr(service_tools, "configure_service_requests", None)
    if callable(configure):
        configure(agent.routing_chunks)

    print("Banking service agent. Type logout to switch customer, or exit to quit.")
    try:
        while True:
            if not agent.session_active:
                customer_id = input("\nCustomer ID: ").strip()
                if customer_id.lower() == "exit":
                    break
                if not customer_id:
                    continue
                session = agent.start_session(customer_id)
                if session["status"] != "success":
                    print("Customer ID not found." if session["status"] == "customer_not_found"
                          else "Unable to verify your account. Please try again.")
                    continue
                print("Customer session verified.")

            query = input("\nQuestion: ").strip()
            if query.lower() == "exit":
                break
            if query.lower() == "logout":
                agent.end_session()
                print("Customer session ended.")
                continue
            if not query:
                continue
            try:
                result = agent.run(query)
                print("\n" + result["answer"])
                print_citations(result)
                if args.trace:
                    print_trace(result)
            except Exception as exc:
                print(f"[Error] {type(exc).__name__}")
                print("Could not verify the request. Check with the bank before retrying an action.")
    except (EOFError, KeyboardInterrupt):
        print()
    finally:
        agent.end_session()


if __name__ == "__main__":
    main()
