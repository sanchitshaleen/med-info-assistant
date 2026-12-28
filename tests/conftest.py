"""
Shared pytest fixtures for Milestone 1 tests.
"""
import sys
from pathlib import Path

import pytest

# Put src/ on the path for all tests
sys.path.insert(0, str(Path(__file__).parent.parent / "src"))


@pytest.fixture(scope="session")
def project_root() -> Path:
    return Path(__file__).parent.parent


@pytest.fixture(scope="session")
def raw_dir(project_root: Path) -> Path:
    return project_root / "data" / "raw"


@pytest.fixture(scope="session")
def db_path(tmp_path_factory: pytest.TempPathFactory) -> Path:
    """Shared DB for Milestone 1 unit tests (session-scoped, cumulative)."""
    return tmp_path_factory.mktemp("db") / "test_medinfo.db"


@pytest.fixture()
def fresh_db(tmp_path: Path) -> Path:
    """Fresh, isolated DB for each test (function-scoped). Use for vector/write tests."""
    return tmp_path / "medinfo_test.db"
