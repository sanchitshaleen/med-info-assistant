#!/usr/bin/env python3
"""
Milestone 2: Embed all chunks with nomic-embed-text via Ollama,
store in sqlite-vec, then run smoke-test hybrid retrieval queries.

Prerequisites:
  1. Milestone 1 complete (data/medinfo.db has 177 chunks)
  2. Ollama running:  open /Applications/Ollama.app
  3. Model pulled:    ollama pull nomic-embed-text

Usage:
    python run_milestone2.py           # embed all, then run smoke tests
    python run_milestone2.py --embed-only
    python run_milestone2.py --test-only  (requires embeddings already done)
"""
import argparse
import logging
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent / "src"))

from medinfo.index.embed import EmbeddingClient
from medinfo.index.retrieval import HybridRetriever
from medinfo.index.store import Store

logger = logging.getLogger(__name__)

DB_PATH = "data/medinfo.db"

# Smoke-test queries aligned with spec examples
SMOKE_QUERIES = [
    {
        "product": "tacrolimus",
        "query": "What are the drug interactions with strong CYP3A4 inhibitors?",
        "expect_section": "DRUG INTERACTIONS",
    },
    {
        "product": "warfarin sodium",
        "query": "What is the boxed warning for bleeding risk?",
        "expect_section": "BOXED WARNING",
    },
    {
        "product": "metformin hydrochloride",
        "query": "Dose adjustment at CrCl 25 mL/min renal impairment",
        "expect_section": "DOSAGE",
    },
    {
        "product": "apixaban",
        "query": "Contraindications for active bleeding",
        "expect_section": "CONTRAINDICATION",
    },
    {
        "product": "pembrolizumab",
        "query": "Immune-mediated adverse reactions management",
        "expect_section": "WARNING",
    },
]


def run_embed(db_path: str) -> None:
    client = EmbeddingClient()
    with Store(db_path) as store:
        store.connect(load_vec=True)
        store.create_schema()
        store.create_vec_table(dimensions=client.dimensions)

        to_embed = store.chunks_without_embeddings()
        total = len(to_embed)
        if total == 0:
            print("All chunks already embedded — nothing to do.")
            return

        print(f"Embedding {total} chunks with {client.model} ...")
        texts = [r["text"] for r in to_embed]
        chunk_ids = [r["chunk_id"] for r in to_embed]

        vectors = client.embed(texts)
        rows = [(chunk_ids[i], client.to_blob(vectors[i])) for i in range(len(vectors))]
        store.upsert_embeddings_batch(rows)
        print(f"Stored {len(rows)} embeddings. Total in DB: {store.embedding_count()}")


def run_smoke_tests(db_path: str) -> None:
    client = EmbeddingClient()
    with Store(db_path) as store:
        store.connect(load_vec=True)
        retriever = HybridRetriever(store, client, top_k=5)

        print("\n" + "=" * 70)
        print("MILESTONE 2 — HYBRID RETRIEVAL SMOKE TESTS")
        print("=" * 70)

        passed = 0
        for test in SMOKE_QUERIES:
            product = test["product"]
            query = test["query"]
            expect = test["expect_section"].upper()

            results = retriever.retrieve(query, product)
            top_titles = [r.section_title.upper() for r in results[:3]]
            hit = any(expect in t for t in top_titles)

            status = "PASS" if hit else "FAIL"
            if hit:
                passed += 1

            print(f"\n[{status}] {product}")
            print(f"  Query: {query}")
            print(f"  Expect section containing: {expect!r}")
            for i, r in enumerate(results[:3], 1):
                print(f"  #{i} RRF={r.rrf_score:.4f}  kw={r.keyword_rank} sem={r.semantic_rank}"
                      f"  [{r.section_title}]")

        print(f"\n{'='*70}")
        print(f"Result: {passed}/{len(SMOKE_QUERIES)} smoke tests passed")
        print("=" * 70)


def main() -> None:
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s %(levelname)s %(name)s — %(message)s",
        datefmt="%H:%M:%S",
    )
    parser = argparse.ArgumentParser(description="Milestone 2: embed + hybrid retrieval")
    parser.add_argument("--db", default=DB_PATH)
    parser.add_argument("--embed-only", action="store_true")
    parser.add_argument("--test-only", action="store_true")
    args = parser.parse_args()

    if not args.test_only:
        run_embed(args.db)
    if not args.embed_only:
        run_smoke_tests(args.db)


if __name__ == "__main__":
    main()
