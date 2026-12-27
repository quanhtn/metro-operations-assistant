import json

import pytest

from src.config import ROOT, Settings
from src.db import Database
from src.search import KnowledgeBase
from src.tools import Tools


def eval_cases(name):
    return [json.loads(line) for line in (ROOT / "data/eval" / name).read_text(encoding="utf-8").splitlines()]


@pytest.fixture
def settings(tmp_path):
    return Settings(_env_file=None, database_path=tmp_path / "test.db", tool_timeout_seconds=0.05)


@pytest.fixture
def db(settings):
    database = Database(settings.database_path)
    database.load_dataset()
    return database


@pytest.fixture
def tools(db, settings):
    return Tools(db, KnowledgeBase(db, embedder=None, reranker=None), settings)
