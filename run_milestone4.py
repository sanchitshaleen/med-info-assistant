#!/usr/bin/env python3
"""
Milestone 4: Run the evaluation harness against the golden Q&A set.

Prerequisites (online mode):
  1. Milestones 1–3 complete (data/medinfo.db with chunks + embeddings)
  2. Ollama running:  open /Applications/Ollama.app
  3. Models pulled:   ollama pull mistral
                      ollama pull llama3.2
                      ollama pull nomic-embed-text

Usage:
    python run_milestone4.py --heuristic-only   # no Ollama needed
    python run_milestone4.py                     # full LLM-graded eval
    python run_milestone4.py --limit 5           # first 5 questions only
    python run_milestone4.py --intent on_label   # only on-label questions
"""
import argparse
import logging
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent / "src"))

from medinfo.eval.runner import GOLDEN_PATH, print_report, run_evaluation
from medinfo.generate.llm import EvalClient, GenerationClient
from medinfo.generate.pipeline import MedInfoPipeline
from medinfo.index.embed import EmbeddingClient
from medinfo.index.store import Store

DB_PATH = "data/medinfo.db"


def main() -> None:
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s %(levelname)s %(name)s — %(message)s",
        datefmt="%H:%M:%S",
    )
    parser = argparse.ArgumentParser(description="Milestone 4 evaluation")
    parser.add_argument("--db", default=DB_PATH)
    parser.add_argument("--heuristic-only", action="store_true",
                        help="Skip LLM grading (no Ollama required)")
    parser.add_argument("--limit", type=int, default=None,
                        help="Max questions to evaluate")
    parser.add_argument("--intent", choices=["on_label", "off_label"],
                        default=None, help="Filter by intent")
    parser.add_argument("--golden", default=str(GOLDEN_PATH),
                        help="Path to golden_qa.yaml")
    args = parser.parse_args()

    embed_client = EmbeddingClient()
    gen_client = GenerationClient()
    eval_client = None if args.heuristic_only else EvalClient()

    with Store(args.db) as store:
        store.connect(load_vec=True)
        pipeline = MedInfoPipeline(store, embed_client, gen_client)

        results = run_evaluation(
            pipeline=pipeline,
            golden_path=Path(args.golden),
            heuristic_only=args.heuristic_only,
            eval_client=eval_client,
            limit=args.limit,
            intent_filter=args.intent,
        )

        print_report(results, heuristic_only=args.heuristic_only)
        pipeline.close()


if __name__ == "__main__":
    main()
