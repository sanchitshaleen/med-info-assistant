#!/usr/bin/env python3
"""
Milestone 3: End-to-end generation pipeline smoke test.

Prerequisites:
  1. Milestones 1 & 2 complete (data/medinfo.db with chunks + embeddings)
  2. Ollama running:  open /Applications/Ollama.app
  3. Models pulled:   ollama pull mistral
                      ollama pull nomic-embed-text

Usage:
    python run_milestone3.py
    python run_milestone3.py --product "warfarin sodium"
"""
import argparse
import logging
import sys
import uuid
from datetime import datetime, timezone
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent / "src"))

from medinfo.generate.llm import GenerationClient
from medinfo.generate.pipeline import MedInfoPipeline
from medinfo.index.embed import EmbeddingClient
from medinfo.index.store import Store
from medinfo.models import Inquiry, RequesterType

DB_PATH = "data/medinfo.db"

# Spec-example queries from the build document
SAMPLE_INQUIRIES = [
    {
        "product": "tacrolimus",
        "question": "What are the interactions between Prograf and strong CYP3A4 inhibitors such as ketoconazole?",
        "requester": RequesterType.HCP,
    },
    {
        "product": "warfarin sodium",
        "question": "What is the boxed warning for warfarin sodium and what bleeding risks should I communicate?",
        "requester": RequesterType.HCP,
    },
    {
        "product": "metformin hydrochloride",
        "question": "What dose adjustment is recommended for a patient with CrCl of 25 mL/min?",
        "requester": RequesterType.HCP,
    },
]


def run_pipeline_demo(db_path: str, product_filter: str | None = None) -> None:
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s %(levelname)s %(name)s — %(message)s",
        datefmt="%H:%M:%S",
    )

    embed_client = EmbeddingClient()
    gen_client = GenerationClient()

    with Store(db_path) as store:
        store.connect(load_vec=True)
        pipeline = MedInfoPipeline(store, embed_client, gen_client)

        inquiries = SAMPLE_INQUIRIES
        if product_filter:
            inquiries = [i for i in inquiries if i["product"] == product_filter]

        for item in inquiries:
            inquiry = Inquiry(
                inquiry_id=str(uuid.uuid4()),
                user_id="demo_user",
                received_at=datetime.now(timezone.utc).isoformat(),
                text=item["question"],
                requester_type=item["requester"],
                unsolicited=False,
                product=item["product"],
                jurisdiction="US",
            )

            print(f"\n{'='*70}")
            print(f"PRODUCT:  {item['product']}")
            print(f"QUESTION: {item['question']}")
            print("-" * 70)

            result = pipeline.answer(inquiry)

            print(f"ANSWER:\n{result.answer}")
            print(f"\nGUARDRAILS:")
            for name, gr in result.guardrail_results.items():
                status = "✓" if gr["passed"] else "✗"
                print(f"  {status} {name}: {gr['details']}")
            print(f"AE FLAGGED: {result.ae_flagged}")
            print(f"CHUNKS USED: {len(result.chunks)}")

        pipeline.close()


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--db", default=DB_PATH)
    parser.add_argument("--product", default=None)
    args = parser.parse_args()
    run_pipeline_demo(args.db, args.product)
