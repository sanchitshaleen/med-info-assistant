"""
Orchestrates the full Milestone 1 ingest pipeline:
  1. Load drugs.yaml
  2. For each drug: download SPL ZIP from DailyMed → parse XML → store in SQLite
  3. Print a section-counts acceptance report

Usage:
    python run_milestone1.py               # ingest all 10 drugs
    python run_milestone1.py --drug warfarin   # single drug
"""
from __future__ import annotations

import argparse
import logging
import sys
from datetime import date
from pathlib import Path

import yaml

# Project root on sys.path is assumed (run_milestone1.py sets it up)
from medinfo.ingest.download import download_drug
from medinfo.ingest.parse_spl import parse_spl
from medinfo.index.store import Store
from medinfo.models import (
    Audience,
    DocumentRegistry,
    DocumentStatus,
    DocType,
    Jurisdiction,
)

logger = logging.getLogger(__name__)


def _load_drugs(drugs_yaml: Path) -> list[dict]:
    with open(drugs_yaml) as f:
        data = yaml.safe_load(f)
    return data["drugs"]


def _jurisdiction_enum(raw: str) -> str:
    """Normalize 'US' / 'EU' strings — stored as plain strings matching the enum value."""
    return raw.upper()


def ingest_drug(drug_cfg: dict, raw_dir: Path, store: Store) -> int:
    """
    Download + parse + store one drug. Returns the number of chunks stored.
    Returns 0 on failure (error is logged but ingest continues to next drug).
    """
    name = drug_cfg["generic_name"]
    nda = drug_cfg.get("nda")
    bla = drug_cfg.get("bla")
    brand_names = drug_cfg.get("brand_names", [])

    logger.info("=== Ingesting: %s ===", name)

    # 1. Download
    try:
        result = download_drug(name, raw_dir, nda=nda, bla=bla, brand_names=brand_names)
    except Exception as exc:
        logger.error("Download failed for %s: %s", name, exc)
        return 0

    if not result:
        logger.warning("No XML found for %s — skipping", name)
        return 0

    set_id = result["set_id"]
    xml_path = Path(result["xml_path"])
    source_url = result.get("source_url", "")
    version = result.get("version", "1")
    effective_date_raw = result.get("effective_date")

    # Parse effective_date — DailyMed returns YYYYMMDD strings
    if effective_date_raw:
        s = str(effective_date_raw)
        try:
            if len(s) == 8:
                effective_date = date(int(s[:4]), int(s[4:6]), int(s[6:8]))
            else:
                effective_date = date.fromisoformat(s[:10])
        except (ValueError, TypeError):
            effective_date = date.today()
    else:
        effective_date = date.today()

    # 2. Build a DocumentRegistry row
    doc_id = f"{name}_US_{set_id}"
    doc = DocumentRegistry(
        doc_id=doc_id,
        product=name,
        jurisdiction=Jurisdiction.US,
        version=version,
        effective_date=effective_date,
        superseded_by=None,
        audience=Audience.HCP,
        status=DocumentStatus.CURRENT,
        doc_type=DocType.LABEL,
        synthetic=False,
        source_url=source_url,
        raw_path=str(xml_path),
    )

    # Check if already ingested (idempotent re-runs)
    existing = store.get_current_doc(name, "US")
    if existing and existing["version"] == version:
        logger.info("  Already current (version %s), skipping parse+store", version)
        # Count existing chunks
        existing_chunks = store.get_chunks_for_doc(existing["doc_id"])
        return len(existing_chunks)

    # 3. Parse XML → Chunk list
    try:
        chunks = parse_spl(xml_path, doc_id)
    except Exception as exc:
        logger.error("Parse failed for %s (%s): %s", name, xml_path, exc)
        return 0

    if not chunks:
        logger.warning("  No chunks extracted from %s", xml_path)
        return 0

    logger.info("  Parsed %d sections from %s", len(chunks), xml_path.name)

    # 4. Store registry row + chunks
    store.upsert_document(doc)
    store.insert_chunks(chunks)
    logger.info("  Stored %d chunks for doc_id=%s", len(chunks), doc_id)

    return len(chunks)


def run_ingest(
    drugs_yaml: Path,
    raw_dir: Path,
    db_path: Path,
    drug_filter: str | None = None,
) -> None:
    drugs = _load_drugs(drugs_yaml)
    if drug_filter:
        drugs = [d for d in drugs if d["generic_name"] == drug_filter]
        if not drugs:
            logger.error("Drug '%s' not found in drugs.yaml", drug_filter)
            sys.exit(1)

    with Store(db_path) as store:
        store.create_schema()

        results: list[dict] = []
        for drug in drugs:
            chunk_count = ingest_drug(drug, raw_dir, store)
            results.append({"drug": drug["generic_name"], "chunks": chunk_count})

        # Acceptance report
        print("\n" + "=" * 60)
        print("MILESTONE 1 — INGEST ACCEPTANCE REPORT")
        print("=" * 60)
        print(f"{'Drug':<20} {'Chunks':>8}")
        print("-" * 30)
        total = 0
        for r in results:
            status = "OK" if r["chunks"] > 0 else "FAIL"
            print(f"{r['drug']:<20} {r['chunks']:>8}   [{status}]")
            total += r["chunks"]
        print("-" * 30)
        print(f"{'TOTAL':<20} {total:>8}")
        print()

        # Detailed DB-level report
        db_report = store.section_counts_report()
        if db_report:
            print("Database confirmation (from section_counts_report):")
            for row in db_report:
                print(
                    f"  {row['product']:<20} {row['jurisdiction']:<4} "
                    f"v{row['version']:<15} {row['chunk_count']} chunks"
                )
        print("=" * 60)


def main() -> None:
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s %(levelname)s %(name)s — %(message)s",
        datefmt="%H:%M:%S",
    )

    parser = argparse.ArgumentParser(description="Milestone 1 ingest pipeline")
    parser.add_argument("--drug", help="Ingest only this drug (generic_name)")
    parser.add_argument(
        "--drugs-yaml",
        default="data/drugs.yaml",
        help="Path to drugs.yaml (default: data/drugs.yaml)",
    )
    parser.add_argument(
        "--raw-dir",
        default="data/raw",
        help="Directory to store raw XML files (default: data/raw)",
    )
    parser.add_argument(
        "--db",
        default="data/medinfo.db",
        help="SQLite database path (default: data/medinfo.db)",
    )
    args = parser.parse_args()

    run_ingest(
        drugs_yaml=Path(args.drugs_yaml),
        raw_dir=Path(args.raw_dir),
        db_path=Path(args.db),
        drug_filter=args.drug,
    )
