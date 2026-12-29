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

from medinfo.eval.autorater import AutoRater
from medinfo.eval.runner import GOLDEN_PATH, print_report, run_evaluation
from medinfo.generate.llm import EvalClient, GenerationClient, GROQ_BASE_URL, _groq_api_key
from medinfo.generate.pipeline import MedInfoPipeline
from medinfo.index.embed import get_embedding_client
from medinfo.index.store import Store

# Judge model — deliberately different from generator (qwen/qwen3.8-27b) for anti-circularity
GROQ_JUDGE_MODEL = "openai/gpt-oss-120b"

DB_PATH = "data/medinfo.db"


class _StubGenerationClient:
    """Returns a template answer from retrieved chunks with no API call.
    Used for --heuristic-only mode so the eval runs fully offline.
    """
    def generate(self, system_prompt: str, user_message: str) -> str:
        # Extract chunk IDs from the CONTEXT block in user_message
        import re
        ids = re.findall(r'---\s+\[([^\]]+)\]', user_message)
        lines = []
        for cid in ids[:3]:
            lines.append(f"Based on the approved labeling: see [{cid}].")
        lines.append(f"\nReferences: " + " ".join(f"[{c}]" for c in ids[:3]))
        return "\n".join(lines) if lines else "No relevant label sections found."

    def close(self): pass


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
    parser.add_argument("--intent", choices=["on_label", "off_label", "out_of_context"],
                        default=None, help="Filter by intent")
    parser.add_argument("--golden", default=str(GOLDEN_PATH),
                        help="Path to golden_qa.yaml")
    parser.add_argument("--dump-json", default=None, metavar="PATH",
                        help="Write eval results to a JSON file (e.g. data/eval_results.json)")
    parser.add_argument("--autorater", action="store_true",
                        help="Score each answer with the LLM autorater (Groq judge, anti-circularity model)")
    args = parser.parse_args()

    embed_client = get_embedding_client()
    if args.heuristic_only:
        gen_client = _StubGenerationClient()
        eval_client = None
    else:
        # Force Ollama for local eval (bypasses cloud API keys in secrets.toml)
        gen_client = GenerationClient(
            model="llama3.1",
            base_url="http://localhost:11434/v1",
            api_key="ollama",
        )
        eval_client = EvalClient()

    # Autorater: Groq judge with a different model than the generator
    autorater = None
    if args.autorater:
        groq_key = _groq_api_key()
        if not groq_key:
            logging.error("--autorater requires GROQ_API_KEY in env or .streamlit/secrets.toml")
            sys.exit(1)
        judge_client = GenerationClient(
            model=GROQ_JUDGE_MODEL,
            base_url=GROQ_BASE_URL,
            api_key=groq_key,
            max_tokens=800,
            temperature=0.0,
        )
        autorater = AutoRater(judge_client, model_name=GROQ_JUDGE_MODEL)
        logging.info("AutoRater: judge model=%s (anti-circularity)", GROQ_JUDGE_MODEL)

    # When running with autorater, also use Groq for generation (not Ollama stub)
    if args.autorater and args.heuristic_only:
        gen_client = GenerationClient()   # auto-detects Groq

    with Store(args.db) as store:
        store.connect(load_vec=True)
        pipeline = MedInfoPipeline(store, embed_client, gen_client)

        results = run_evaluation(
            pipeline=pipeline,
            golden_path=Path(args.golden),
            heuristic_only=args.heuristic_only,
            eval_client=eval_client,
            autorater=autorater,
            limit=args.limit,
            intent_filter=args.intent,
        )

        print_report(results, heuristic_only=args.heuristic_only)

        if args.dump_json:
            import json
            from datetime import datetime, timezone
            payload = {
                "run_at": datetime.now(timezone.utc).isoformat(),
                "mode": "heuristic" if args.heuristic_only else "full",
                "total": len(results),
                "passed": sum(1 for r in results if r.passed()),
                "results": [r.to_dict() for r in results],
            }
            out = Path(args.dump_json)
            out.parent.mkdir(parents=True, exist_ok=True)
            out.write_text(json.dumps(payload, indent=2))
            print(f"\nResults written to {out}")

        pipeline.close()


if __name__ == "__main__":
    main()
