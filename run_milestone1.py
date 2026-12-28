#!/usr/bin/env python3
"""
Entry point for Milestone 1: ingest DailyMed labels into SQLite.

Usage:
    python run_milestone1.py                 # all 10 drugs
    python run_milestone1.py --drug warfarin # single drug
    python run_milestone1.py --help
"""
import sys
from pathlib import Path

# Ensure src/ is on the Python path
sys.path.insert(0, str(Path(__file__).parent / "src"))

from medinfo.ingest.build_registry import main

if __name__ == "__main__":
    main()
