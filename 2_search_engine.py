import json
import time
from dataclasses import dataclass
from typing import List

import faiss
import numpy as np
from sentence_transformers import SentenceTransformer, CrossEncoder

INDEX_PATH          = "faiss.index"
METADATA_PATH       = "documents.json"
BI_ENCODER_MODEL    = "all-MiniLM-L6-v2"
CROSS_ENCODER_MODEL = "cross-encoder/ms-marco-MiniLM-L-6-v2"
FAISS_TOP_K         = 50
FINAL_TOP_K         = 10


@dataclass
class SearchResult:
    rank:                int
    doc_id:              str
    title:               str
    description:         str
    bi_encoder_score:    float
    cross_encoder_score: float


class IntentRankEngine:

    def __init__(
        self,
        index_path:          str = INDEX_PATH,
        metadata_path:       str = METADATA_PATH,
        bi_encoder_model:    str = BI_ENCODER_MODEL,
        cross_encoder_model: str = CROSS_ENCODER_MODEL,
        faiss_top_k:         int = FAISS_TOP_K,
        final_top_k:         int = FINAL_TOP_K,
    ) -> None:
        self.faiss_top_k = faiss_top_k
        self.final_top_k = final_top_k

        print("[engine] Loading FAISS index ...")
        self.index = faiss.read_index(index_path)
        print(f"[engine] Index ready — {self.index.ntotal} vectors, dim={self.index.d}")

        print("[engine] Loading document metadata ...")
        with open(metadata_path, "r", encoding="utf-8") as fh:
            raw = json.load(fh)
        self.id_to_doc = {doc["faiss_id"]: doc for doc in raw}

        print(f"[engine] Loading Bi-Encoder: {bi_encoder_model}")
        self.bi_encoder = SentenceTransformer(bi_encoder_model)

        print(f"[engine] Loading Cross-Encoder: {cross_encoder_model}")
        self.cross_encoder = CrossEncoder(cross_encoder_model)

        print("[engine] IntentRankEngine ready.\n")

    def search(self, query: str, verbose: bool = True) -> List[SearchResult]:
        if not query.strip():
            raise ValueError("Query must be a non-empty string.")

        t0 = time.perf_counter()

        query_embedding = self.bi_encoder.encode(
            [query],
            convert_to_numpy=True,
            normalize_embeddings=True,
        ).astype(np.float32)

        k = min(self.faiss_top_k, self.index.ntotal)
        distances, faiss_ids = self.index.search(query_embedding, k)

        t_faiss = time.perf_counter()

        candidates = []
        for faiss_id, dist in zip(faiss_ids[0], distances[0]):
            doc = self.id_to_doc.get(int(faiss_id))
            if doc is None:
                continue
            candidates.append((doc, float(dist)))

        pairs = [(query, c[0]["text"]) for c in candidates]
        ce_scores = self.cross_encoder.predict(pairs)

        t_ce = time.perf_counter()

        scored = sorted(
            zip(candidates, ce_scores),
            key=lambda x: x[1],
            reverse=True,
        )[: self.final_top_k]

        results = [
            SearchResult(
                rank=rank + 1,
                doc_id=item[0]["doc_id"],
                title=item[0]["title"],
                description=item[0]["description"],
                bi_encoder_score=item[1],
                cross_encoder_score=float(score),
            )
            for rank, (item, score) in enumerate(scored)
        ]

        if verbose:
            print(
                f'[search] "{query}"\n'
                f"         FAISS retrieval : {(t_faiss - t0)*1000:.1f} ms  ({k} candidates)\n"
                f"         Cross-Encoder   : {(t_ce - t_faiss)*1000:.1f} ms  ({len(candidates)} pairs scored)\n"
                f"         Total latency   : {(t_ce - t0)*1000:.1f} ms"
            )

        return results

    def print_results(self, results: List[SearchResult]) -> None:
        print(f"\n{'Rank':<5} {'Doc ID':<8} {'CE Score':>9}  Title")
        print("─" * 70)
        for r in results:
            title_short = r.title[:50] + ("..." if len(r.title) > 50 else "")
            print(f"{r.rank:<5} {r.doc_id:<8} {r.cross_encoder_score:>9.4f}  {title_short}")
        print()


if __name__ == "__main__":
    engine = IntentRankEngine()

    demo_queries = [
        "noise cancelling headphones for long flights",
        "best book to learn Python for beginners",
        "home gym equipment for strength training",
        "kitchen gadget for brewing coffee",
        "lightweight jacket for cold weather hiking",
    ]

    for q in demo_queries:
        results = engine.search(q)
        engine.print_results(results)
