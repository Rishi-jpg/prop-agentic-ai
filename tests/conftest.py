import pytest

from src.storage.db import close_all_stores


@pytest.fixture(autouse=True)
def isolated_sqlite_db(tmp_path, monkeypatch):
    """Point every test at an isolated SQLite DB and close handles afterward."""
    db_file = tmp_path / "test_prop_agentic.db"
    monkeypatch.setenv("PROP_AGENTIC_DB_PATH", str(db_file))
    yield db_file
    close_all_stores()
