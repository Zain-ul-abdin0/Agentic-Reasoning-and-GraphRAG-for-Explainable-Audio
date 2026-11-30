"""Paired retrieval evaluation; relevance labels never enter the retrievers."""

import argparse
import csv
import hashlib
import json
import math
import random
from datetime import datetime, timezone
from pathlib import Path
from statistics import mean
from time import perf_counter

import networkx as nx

from src.evaluation.vector_baseline import (
    Bm25Index,
    TfidfIndex,
    build_edge_corpus,
    iterative_bm25_retrieve,
    tokenize,
)
from src.graph.knowledge_graph import build_graph, terminal_risk_nodes
from src.rag.graph_rag import get_all_explanations, get_explanation

BASE_DIR = Path(__file__).resolve().parents[2]
DEFAULT_BENCHMARK = BASE_DIR / "data/retrieval_benchmark/questions.json"
DEFAULT_MULTIHOP_BENCHMARK = BASE_DIR / "data/retrieval_benchmark/multihop_questions.json"
DEFAULT_ROBUSTNESS_BENCHMARK = BASE_DIR / "data/retrieval_benchmark/robustness_questions.json"
DEFAULT_OUTPUT = BASE_DIR / "data/retrieval_benchmark/results"
METRICS = ("precision_at_k", "recall_at_k", "mrr_at_k", "ndcg_at_k")


def fingerprint(value):
    payload = json.dumps(value, sort_keys=True, ensure_ascii=True).encode("utf-8")
    return hashlib.sha256(payload).hexdigest()


def portable_graph_path(graph):
    source = graph.graph.get("source_path")
    if not source:
        return None
    path = Path(source)
    try:
        return path.resolve().relative_to(BASE_DIR).as_posix()
    except ValueError:
        return path.name


def serializable_corpus(graph):
    return sorted([
        {**item, "related_nodes": sorted(item["related_nodes"])}
        for item in build_edge_corpus(graph)
    ], key=lambda item: item["chunk_id"])


def validate_benchmark(benchmark, graph, corpus):
    ids = {item["chunk_id"] for item in corpus}
    if not benchmark.get("questions"):
        raise ValueError("The benchmark must contain questions with explicit relevance labels.")
    if benchmark.get("corpus_sha256") != fingerprint(corpus):
        raise ValueError("Corpus differs from the frozen benchmark. Review labels before updating its hash.")
    seen = set()
    for q in benchmark["questions"]:
        qid = q.get("id")
        if not qid or qid in seen:
            raise ValueError("Question IDs must be nonempty and unique.")
        seen.add(qid)
        if not q.get("question", "").strip() or not q.get("rationale", "").strip():
            raise ValueError(f"{qid}: question and annotation rationale are required.")
        seeds = q.get("seed_nodes", [])
        if not seeds or len(set(seeds)) != len(seeds) or any(s not in graph for s in seeds):
            raise ValueError(f"{qid}: seed nodes must be unique existing nodes.")
        relevant = q.get("relevant_chunk_ids", [])
        if q.get("task_type") == "no_path":
            if relevant:
                raise ValueError(f"{qid}: no-path questions must not have relevant chunks.")
        elif not relevant or len(set(relevant)) != len(relevant) or not set(relevant) <= ids:
            raise ValueError(f"{qid}: relevance labels must be unique known corpus IDs.")

        target_nodes = q.get("target_nodes", [])
        if target_nodes:
            if (len(set(target_nodes)) != len(target_nodes)
                    or any(node not in graph for node in target_nodes)):
                raise ValueError(f"{qid}: target nodes must be unique existing nodes.")

        if q.get("task_type") == "multi_hop":
            required_hops = q.get("required_hops")
            if not isinstance(required_hops, int) or not 2 <= required_hops <= 4:
                raise ValueError(f"{qid}: multi-hop questions require 2 to 4 hops.")
            if len(seeds) != 1 or len(target_nodes) != 1:
                raise ValueError(f"{qid}: multi-hop questions require one seed and one target node.")
            path_nodes = [seeds[0]]
            for chunk_id in relevant:
                source, target = chunk_id.split("->", 1)
                if source != path_nodes[-1] or not graph.has_edge(source, target):
                    raise ValueError(f"{qid}: relevance labels must form a connected directed graph path.")
                path_nodes.append(target)
            if (len(relevant) != required_hops or path_nodes[-1] != target_nodes[0]):
                raise ValueError(
                    f"{qid}: labels must form the declared multi-hop path to its target."
                )
        elif q.get("task_type") == "no_path":
            if len(seeds) != 1 or len(target_nodes) != 1:
                raise ValueError(f"{qid}: no-path questions require one seed and one target node.")
            if get_explanation(graph, seeds[0], target_nodes[0]):
                raise ValueError(f"{qid}: declared no-path endpoints are reachable in the graph.")


def query_text(request, graph):
    # Both systems receive the same question and known entity identifiers.
    return " ".join([
        request["question"],
        *[f"{node} {graph.nodes[node].get('name', '')}" for node in request["seed_nodes"]],
        *[f"{node} {graph.nodes[node].get('name', '')}" for node in request.get("target_nodes", [])],
    ])


def retrieve_graph_chunks(request, graph, corpus, top_k):
    """Project shortest paths adapted to unique edge chunks, nearest hop first.

    The graph route is intentionally the existing seed-driven retriever, not a
    question-aware oracle. Labels and intended target answers are never supplied.
    """
    by_id = {item["chunk_id"]: item for item in corpus}
    ranks = {}
    targets = request.get("target_nodes")
    if targets:
        # Multi-hop requests may have several valid graph routes between the same
        # endpoints. Rank routes by lexical agreement between their intermediate
        # node labels and the question, then return the selected route's edges.
        question_tokens = set(tokenize(request["question"]))
        # Endpoint words occur in every question and should not make a route that
        # happens to repeat a target term appear more relevant than another route.
        target_tokens = set(tokenize(" ".join(
            f"{node} {graph.nodes[node].get('name', '')}" for node in targets
        )))
        question_tokens -= target_tokens
        candidate_paths = []
        for seed in request["seed_nodes"]:
            for target in targets:
                for path in nx.all_simple_paths(graph, seed, target, cutoff=4):
                    path_tokens = set(tokenize(" ".join(
                        f"{node} {graph.nodes[node].get('name', '')}"
                        for node in path[1:-1]
                    )))
                    candidate_paths.append((len(question_tokens & path_tokens), path))
        if candidate_paths:
            _, best_path = sorted(
                candidate_paths,
                key=lambda item: (-item[0], len(item[1]), tuple(item[1])),
            )[0]
            for hop, (source, target) in enumerate(zip(best_path, best_path[1:])):
                ranks[f"{source}->{target}"] = hop
    else:
        for seed in request["seed_nodes"]:
            for explanation in get_all_explanations(graph, seed, sorted(terminal_risk_nodes(graph))):
                path = explanation["path"]
                for hop, (source, target) in enumerate(zip(path, path[1:])):
                    chunk_id = f"{source}->{target}"
                    ranks[chunk_id] = min(hop, ranks.get(chunk_id, hop))
    selected = sorted(ranks, key=lambda chunk_id: (ranks[chunk_id], chunk_id))[:top_k]
    return [by_id[chunk_id] for chunk_id in selected]


def retrieval_metrics(retrieved_ids, relevant_ids, top_k):
    if top_k < 1:
        raise ValueError("top_k must be positive")
    relevant = set(relevant_ids)
    unique = list(dict.fromkeys(retrieved_ids))[:top_k]
    if not relevant:
        return {
            "precision_at_k": 1.0 if not unique else 0.0,
            "recall_at_k": 1.0 if not unique else 0.0,
            "mrr_at_k": 1.0 if not unique else 0.0,
            "ndcg_at_k": 1.0 if not unique else 0.0,
            "relevant_retrieved": 0,
            "retrieved_count": len(unique),
            "chain_complete_at_k": int(not unique),
            "correct_abstention": int(not unique),
        }
    hits = [int(item in relevant) for item in unique]
    dcg = sum(hit / math.log2(rank + 2) for rank, hit in enumerate(hits))
    ideal = sum(1 / math.log2(rank + 2) for rank in range(min(top_k, len(relevant))))
    return {
        "precision_at_k": sum(hits) / top_k,
        "recall_at_k": sum(hits) / len(relevant),
        "mrr_at_k": next((1 / (rank + 1) for rank, hit in enumerate(hits) if hit), 0.0),
        "ndcg_at_k": dcg / ideal,
        "relevant_retrieved": sum(hits),
        "retrieved_count": len(unique),
        "chain_complete_at_k": int(set(relevant).issubset(unique)),
        "correct_abstention": None,
    }


def paired_interval(differences, samples=2000, seed=20261107):
    rng = random.Random(seed)
    draws = sorted(mean(rng.choices(differences, k=len(differences))) for _ in range(samples))
    return [draws[int(0.025 * (samples - 1))], draws[int(0.975 * (samples - 1))]]


def evaluate_retrieval(benchmark_path=DEFAULT_BENCHMARK, top_k=3, graph=None,
                       methods=("graph", "tfidf")):
    graph = build_graph() if graph is None else graph
    corpus = serializable_corpus(graph)
    if not isinstance(top_k, int) or isinstance(top_k, bool) or not 1 <= top_k <= len(corpus):
        raise ValueError(f"top_k must be an integer between 1 and {len(corpus)}")
    benchmark = json.loads(Path(benchmark_path).read_text(encoding="utf-8"))
    validate_benchmark(benchmark, graph, corpus)
    index = TfidfIndex(corpus)
    bm25_index = Bm25Index(corpus) if "iterative_bm25" in methods else None
    rows = []
    for i, question in enumerate(benchmark["questions"]):
        request = {
            key: question[key]
            for key in ("question", "seed_nodes", "target_nodes")
            if key in question
        }
        text = query_text(request, graph)
        retrievals = {}
        # Alternate evaluation order to avoid a systematic timing advantage.
        ordered_methods = methods if i % 2 == 0 else tuple(reversed(methods))
        for method in ordered_methods:
            started = perf_counter()
            if method == "graph":
                chunks = retrieve_graph_chunks(request, graph, corpus, top_k)
            elif method == "tfidf":
                chunks = index.search(text, top_k)
            elif method == "iterative_bm25":
                chunks = iterative_bm25_retrieve(bm25_index, text, top_k)
            else:
                raise ValueError(f"Unknown retriever: {method}")
            retrievals[method] = (chunks, (perf_counter() - started) * 1000)
        for method in methods:
            chunks, latency = retrievals[method]
            retrieved = [item["chunk_id"] for item in chunks]
            rows.append({
                "query_id": question["id"], "question": question["question"],
                "method": method, "top_k": top_k,
                **retrieval_metrics(retrieved, question["relevant_chunk_ids"], top_k),
                "latency_ms": latency, "retrieved_ids": retrieved,
                "relevant_ids": question["relevant_chunk_ids"],
                "seed_nodes": request["seed_nodes"], "query_text": text,
                "target_nodes": request.get("target_nodes", []),
                "task_type": question.get("task_type", "single_hop_or_mixed"),
                "required_hops": question.get("required_hops"),
            })
    scores = {}
    for method in methods:
        own = [row for row in rows if row["method"] == method]
        scores[method] = {metric: mean(row[metric] for row in own)
                          for metric in (*METRICS, "chain_complete_at_k", "latency_ms")}
    differences = {}
    for baseline in (method for method in methods if method != "graph"):
        baseline_rows = {row["query_id"]: row for row in rows if row["method"] == baseline}
        graph_rows = {row["query_id"]: row for row in rows if row["method"] == "graph"}
        for metric in METRICS:
            paired = [graph_rows[qid][metric] - baseline_rows[qid][metric]
                      for qid in graph_rows]
            differences.setdefault(metric, {})[f"graph_minus_{baseline}"] = mean(paired)
            differences[metric][f"graph_minus_{baseline}_bootstrap_95_interval"] = paired_interval(paired)
    return {
        "schema_version": 1,
        "created_at": datetime.now(timezone.utc).isoformat(),
        "benchmark_name": benchmark["name"],
        "annotation_status": benchmark["annotation_status"],
        "query_count": len(benchmark["questions"]), "corpus_size": len(corpus),
        "top_k": top_k, "unit": "unique graph-derived edge text chunk",
        "protocol": {
            "same_queries_corpus_qrels_budget": True,
            "query_inputs": "Question text and identical known seed/target IDs/names; no answer labels",
            "graph_ranking": "For a known source/target pair, enumerate simple paths up to four hops and choose the path with greatest lexical agreement between intermediate node labels and the question; otherwise use the existing seed-driven shortest paths.",
            "tfidf_ranking": "TF-IDF cosine similarity, then chunk ID; zero-score hits omitted",
            "iterative_bm25_ranking": "When enabled, BM25 retrieves one graph-derived text chunk at a time and expands the next lexical query with prior retrieved chunk text; no graph traversal is used.",
            "precision_denominator": "k, including unfilled retrieval slots",
            "aggregation": "Macro average over distinct questions, not participants",
            "latency": "Single warm-process query time; TF-IDF fitting excluded; descriptive only",
            "interval": "Paired query bootstrap, 2000 replicates, seed 20261107; not external validity",
            "generation": "Not evaluated; no LLM involved",
            "multi_hop": "When task_type is multi_hop, each labelled path contains 2 to 4 directed edges.",
        },
        "limitations": benchmark["limitations"],
        "provenance": {
            "corpus_sha256": fingerprint(corpus), "benchmark_sha256": fingerprint(benchmark),
            "graph_path": portable_graph_path(graph),
        },
        "methods": scores, "paired_differences": differences,
        "rows": rows, "benchmark_snapshot": benchmark, "corpus_snapshot": corpus,
    }


def write_results(result, output_dir=DEFAULT_OUTPUT):
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    (output_dir / "retrieval_summary.json").write_text(json.dumps(result, indent=2), encoding="utf-8")
    with (output_dir / "query_results.csv").open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(result["rows"][0]))
        writer.writeheader()
        writer.writerows({key: json.dumps(value) if isinstance(value, list) else value
                         for key, value in row.items()} for row in result["rows"])
    method_names = list(result["methods"])
    lines = ["# Shared-criteria retrieval evaluation", "", result["annotation_status"], "",
             f"{result['query_count']} questions; {result['corpus_size']} chunks; k={result['top_k']}.",
             "", "| Metric | " + " | ".join(method_names) + " |",
             "|---|" + "---:|" * len(method_names)]
    for metric in METRICS:
        lines.append("| " + metric + " | " + " | ".join(
            f"{result['methods'][method][metric]:.4f}" for method in method_names
        ) + " |")
    if any(row.get("task_type") == "multi_hop" for row in result["rows"]):
        lines.append(
            "| chain_complete_at_k | " + " | ".join(
                f"{result['methods'][method]['chain_complete_at_k']:.4f}"
                for method in method_names
            ) + " |"
        )
    lines += ["", "## Limits", *[f"- {item}" for item in result["limitations"]], "",
              "Historical path-structure precision is a separate diagnostic, not a relevance score."]
    (output_dir / "comparison.md").write_text("\n".join(lines)+"\n", encoding="utf-8")


def write_independent_review_sheet(result, output_path):
    """Create a reviewer-facing sheet without method scores or retrieved rankings."""
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    questions = result["benchmark_snapshot"]["questions"]
    with output_path.open("w", newline="", encoding="utf-8") as stream:
        fields = [
            "question_id", "question", "seed_entity", "target_entity",
            "candidate_chain", "candidate_is_acceptable", "reviewer_comments",
        ]
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        for question in questions:
            chain = "NO DIRECTED PATH EXPECTED" if question.get("task_type") == "no_path" else " ; ".join(question["relevant_chunk_ids"])
            writer.writerow({
                "question_id": question["id"],
                "question": question["question"],
                "seed_entity": question["seed_nodes"][0],
                "target_entity": question.get("target_nodes", [""])[0],
                "candidate_chain": chain,
                "candidate_is_acceptable": "",
                "reviewer_comments": "",
            })


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--benchmark", type=Path, default=DEFAULT_BENCHMARK)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--graph", type=Path)
    parser.add_argument("--top-k", type=int, default=3)
    args = parser.parse_args()
    result = evaluate_retrieval(args.benchmark, args.top_k, build_graph(args.graph))
    write_results(result, args.output_dir)
    print(json.dumps({key: result[key] for key in ("query_count", "top_k", "annotation_status", "methods")}, indent=2))
    print(f"Results saved to {args.output_dir}")


if __name__ == "__main__":
    main()
