"""Run the frozen 24-question multi-hop GraphRAG versus TF-IDF retrieval pilot."""

import argparse
import json
from pathlib import Path

from src.evaluation.retrieval_benchmark import (
    DEFAULT_MULTIHOP_BENCHMARK,
    DEFAULT_OUTPUT,
    evaluate_retrieval,
    write_independent_review_sheet,
    write_results,
)
from src.graph.knowledge_graph import build_graph


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--benchmark", type=Path, default=DEFAULT_MULTIHOP_BENCHMARK)
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=DEFAULT_OUTPUT / "multihop",
    )
    parser.add_argument("--graph", type=Path)
    parser.add_argument("--top-k", type=int, default=4)
    args = parser.parse_args()

    result = evaluate_retrieval(
        benchmark_path=args.benchmark,
        top_k=args.top_k,
        graph=build_graph(args.graph),
        methods=("graph", "tfidf", "iterative_bm25"),
    )
    write_results(result, args.output_dir)
    write_independent_review_sheet(result, args.output_dir / "independent_review_sheet.csv")
    print(json.dumps({
        "questions": result["query_count"],
        "top_k": result["top_k"],
        "methods": result["methods"],
        "graph_minus_tfidf": result["paired_differences"],
    }, indent=2))
    print(f"Results saved to {args.output_dir}")


if __name__ == "__main__":
    main()
