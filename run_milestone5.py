"""
Milestone 5 launcher — starts the Streamlit UI.

Usage:
    python run_milestone5.py
"""
import subprocess
import sys
from pathlib import Path

if __name__ == "__main__":
    app = Path(__file__).parent / "app.py"
    result = subprocess.run(
        [sys.executable, "-m", "streamlit", "run", str(app), "--server.port", "8501"],
        check=False,
    )
    sys.exit(result.returncode)
