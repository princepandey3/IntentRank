import importlib.util
import os
import sys
from typing import List, Tuple


def _load_engine_module():
    spec = importlib.util.spec_from_file_location(
        "search_engine_module",
        os.path.join(os.path.dirname(os.path.abspath(__file__)), "2_search_engine.py"),
    )
    mod = importlib.util.module_from_spec(spec)
    sys.modules["search_engine_module"] = mod
    spec.loader.exec_module(mod)
    return mod


_mod = _load_engine_module()
IntentRankEngine = _mod.IntentRankEngine


TEST_QUERIES: List[Tuple[str, str]] = [
    ("wireless headphones with noise cancellation for travel",  "B001"),
    ("beginner Python programming textbook",                    "L005"),
    ("adjustable weights for home strength training",           "S001"),
    ("coffee maker for making cold brew at home",               "K002"),
    ("lightweight warm jacket for outdoor hiking in cold weather", "C002"),
]


def compute_mrr(
    engine,
    test_queries: List[Tuple[str, str]],
    top_k: int = 10,
    verbose: bool = True,
) -> float:
    reciprocal_ranks: List[float] = []

    if verbose:
        header = f"{'#':<4} {'Query':<50} {'Target':<8} {'Rank':>6}  {'RR':>6}"
        print("\n" + "=" * 80)
        print("  IntentRank — MRR Evaluation")
        print("=" * 80)
        print(header)
        print("-" * 80)

    for q_idx, (query, target_doc_id) in enumerate(test_queries, start=1):
        results = engine.search(query, verbose=False)

        rr = 0.0
        found_rank = None
        for result in results[:top_k]:
            if result.doc_id == target_doc_id:
                rr = 1.0 / result.rank
                found_rank = result.rank
                break

        reciprocal_ranks.append(rr)

        if verbose:
            rank_str = str(found_rank) if found_rank else "-"
            rr_str = f"{rr:.4f}"
            query_short = query[:48] + ("..." if len(query) > 48 else "")
            print(f"{q_idx:<4} {query_short:<50} {target_doc_id:<8} {rank_str:>6}  {rr_str:>6}")

    mrr = sum(reciprocal_ranks) / len(reciprocal_ranks)

    if verbose:
        print("-" * 80)
        per_q = "  |  ".join(f"Q{i+1}: {rr:.4f}" for i, rr in enumerate(reciprocal_ranks))
        print(f"\n  Per-query RR : {per_q}")
        print(f"\n  {'MRR@' + str(top_k):<20} {mrr:.4f}")

        if mrr >= 0.9:
            grade = "Excellent — system reliably ranks the target document at position 1-2."
        elif mrr >= 0.7:
            grade = "Good — relevant documents appear in the top 3 on average."
        elif mrr >= 0.5:
            grade = "Fair — consider tuning the bi-encoder or expanding candidate pool."
        else:
            grade = "Poor — review dataset coverage and model selection."

        print(f"  Interpretation: {grade}")
        print("=" * 80 + "\n")

    return mrr


def main() -> None:
    print("[eval]  Initialising IntentRankEngine ...")
    engine = IntentRankEngine()
    mrr = compute_mrr(engine, TEST_QUERIES, top_k=10, verbose=True)
    print(f"FINAL_MRR={mrr:.4f}")


if __name__ == "__main__":
    main()
