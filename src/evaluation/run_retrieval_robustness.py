"""Run paraphrase, ambiguous-route and no-path retrieval checks."""

from pathlib import Path
import argparse
import json

from src.evaluation.retrieval_benchmark import (
    DEFAULT_OUTPUT,
    evaluate_retrieval,
    write_independent_review_sheet,
    write_results,
)
from src.graph.knowledge_graph import build_graph

BASE_DIR = Path(__file__).resolve().parents[2]
DEFAULT_BENCHMARK = BASE_DIR / "data" / "retrieval_benchmark" / "robustness_questions.json"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--benchmark", type=Path, default=DEFAULT_BENCHMARK)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT / "robustness")
    args = parser.parse_args()
    result = evaluate_retrieval(
        benchmark_path=args.benchmark,
        top_k=4,
        graph=build_graph(),
        methods=("graph", "tfidf", "iterative_bm25"),
    )
    write_results(result, args.output_dir)
    write_independent_review_sheet(result, args.output_dir / "independent_review_sheet.csv")
    print(json.dumps({"methods": result["methods"], "questions": result["query_count"]}, indent=2))


if __name__ == "__main__":
    main()
