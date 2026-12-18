"""Simple interactive console for the two-call agent."""

import argparse

from agent.llm_client import OllamaClient
from agent.service_agent import ServiceAgent
from retrieval.factory import create_retriever
from tools import service_tools


def positive_int(value: str) -> int:
    number = int(value)
    if number < 1:
        raise argparse.ArgumentTypeError("Must be a positive integer.")
    return number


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


def main():
    parser = argparse.ArgumentParser(description="Two-call banking service agent")
    parser.add_argument("--top-k", type=positive_int, default=5)
    parser.add_argument("--model", default="qwen3:8b")
    args = parser.parse_args()

    agent = ServiceAgent(create_retriever(), OllamaClient(model=args.model), args.top_k)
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
            except Exception as exc:
                print(f"[Error] {type(exc).__name__}")
                print("Could not verify the request. Check with the bank before retrying an action.")
    except (EOFError, KeyboardInterrupt):
        print()
    finally:
        agent.end_session()


if __name__ == "__main__":
    main()
