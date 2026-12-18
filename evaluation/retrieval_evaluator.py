import json

from pathlib import Path

import numpy as np

from retrieval.factory import create_retriever


BASE_DIR = Path(__file__).resolve().parent

CASES_PATH = BASE_DIR / "retrieval_cases.json"

REPORT_PATH = BASE_DIR / "retrieval_report.json"


def calculate_metrics(
    retrieved_ids: list[str],
    relevant_ids: list[str]
) -> dict:

    relevant = set(relevant_ids)

    if not relevant:
        raise ValueError(
            "Evaluation case has no relevant chunks."
        )

    retrieved = set(retrieved_ids)

    matched = retrieved.intersection(relevant)

    hit = int(bool(matched))

    recall = len(matched) / len(relevant)

    reciprocal_rank = 0.0

    for rank, chunk_id in enumerate(
        retrieved_ids,
        start=1
    ):

        if chunk_id in relevant:

            reciprocal_rank = 1.0 / rank

            break

    return {
        "hit": hit,
        "recall": recall,
        "reciprocal_rank": reciprocal_rank
    }


def validate_cases(cases, retriever):

    indexed_ids = {
        chunk["chunk_id"]
        for chunk in retriever.vector_store.chunks
    }

    if not cases:
        raise ValueError("No evaluation cases found.")

    case_ids = [
        case["id"]
        for case in cases
    ]

    if len(case_ids) != len(set(case_ids)):
        raise ValueError("Duplicate evaluation case IDs.")

    for case in cases:

        relevant_ids = set(
            case["relevant_chunk_ids"]
        )

        if not relevant_ids:

            raise ValueError(
                f"No relevant chunks for {case['id']}"
            )

        missing = relevant_ids - indexed_ids

        if missing:

            raise ValueError(
                f"Case {case['id']} references "
                f"missing chunks: {missing}"
            )


def evaluate_mode(
    retriever,
    cases: list[dict],
    mode: str,
    top_k: int
) -> dict:

    case_results = []

    for case in cases:

        response = retriever.retrieve_with_trace(
            query=case["query"],
            mode=mode,
            top_k=top_k
        )

        results = response["results"]

        retrieved_ids = [
            result["chunk_id"]
            for result in results
        ]

        metrics = calculate_metrics(
            retrieved_ids=retrieved_ids,
            relevant_ids=case["relevant_chunk_ids"]
        )

        latency = response["trace"][
            "timings"
        ]["total_ms"]

        case_results.append({
            "case_id": case["id"],
            "category": case["category"],
            "query": case["query"],
            "expected_chunk_ids": (
                case["relevant_chunk_ids"]
            ),
            "retrieved_chunk_ids": retrieved_ids,
            "retrieved_sections": [
                {
                    "rank": result["rank"],
                    "document_id": result[
                        "metadata"
                    ].get("document_id"),
                    "section": result["section"],
                    "score": result["score"]
                }
                for result in results
            ],
            "metrics": metrics,
            "latency_ms": latency,
            "trace": response["trace"]
        })

    latencies = [
        case["latency_ms"]
        for case in case_results
    ]

    total = len(case_results)

    summary = {
        "mode": mode,
        "top_k": top_k,
        "total_queries": total,
        "hit_rate": sum(
            case["metrics"]["hit"]
            for case in case_results
        ) / total,
        "recall": sum(
            case["metrics"]["recall"]
            for case in case_results
        ) / total,
        "mrr": sum(
            case["metrics"]["reciprocal_rank"]
            for case in case_results
        ) / total,
        "average_latency_ms": float(
            np.mean(latencies)
        ),
        "p95_latency_ms": float(
            np.percentile(latencies, 95)
        )
    }

    return {
        "summary": summary,
        "cases": case_results
    }


def print_summary(reports):

    print("\n--- Retrieval Comparison ---")

    print(
        f"{'Mode':<12}"
        f"{'Hit@K':>10}"
        f"{'Recall@K':>12}"
        f"{'MRR@K':>10}"
        f"{'Avg ms':>12}"
        f"{'P95 ms':>12}"
    )

    print("-" * 68)

    for report in reports:

        summary = report["summary"]

        print(
            f"{summary['mode']:<12}"
            f"{summary['hit_rate']:>10.4f}"
            f"{summary['recall']:>12.4f}"
            f"{summary['mrr']:>10.4f}"
            f"{summary['average_latency_ms']:>12.3f}"
            f"{summary['p95_latency_ms']:>12.3f}"
        )


def print_failures(reports):

    print("\n--- Incomplete Retrieval Cases ---")

    for report in reports:

        mode = report["summary"]["mode"]

        print(f"\nMode: {mode}")

        failures = [
            case
            for case in report["cases"]
            if case["metrics"]["recall"] < 1.0
        ]

        if not failures:

            print("No incomplete retrieval cases.")

            continue

        for case in failures:

            print("\nCase:", case["case_id"])

            print("Query:", case["query"])

            print(
                "Recall:",
                case["metrics"]["recall"]
            )

            missing = (
                set(case["expected_chunk_ids"])
                - set(case["retrieved_chunk_ids"])
            )

            print(
                "Missing chunks:",
                sorted(missing)
            )


def main():

    with CASES_PATH.open(
        "r",
        encoding="utf-8"
    ) as file:

        cases = json.load(file)

    retriever = create_retriever()

    validate_cases(cases, retriever)

    print(
        f"\nLoaded {len(cases)} evaluation cases."
    )

    # Warm up the model before measuring latency.
    retriever.retrieve(
        "policy retrieval warmup",
        mode="hybrid"
    )

    reports = []

    for mode in [
        "semantic",
        "keyword",
        "hybrid"
    ]:

        print(f"\nEvaluating {mode} retrieval...")

        report = evaluate_mode(
            retriever=retriever,
            cases=cases,
            mode=mode,
            top_k=3
        )

        reports.append(report)

    print_summary(reports)

    print_failures(reports)

    with REPORT_PATH.open(
        "w",
        encoding="utf-8"
    ) as file:

        json.dump(
            reports,
            file,
            indent=2,
            ensure_ascii=False
        )

    print(
        f"\nEvaluation report saved to: {REPORT_PATH}"
    )


if __name__ == "__main__":
    main()