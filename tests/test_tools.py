import asyncio
import time

import pytest
from conftest import eval_cases
from pydantic import ValidationError
from scripted import STATION_5

from src.config import ROOT, Settings
from src.search import FlashReranker, KnowledgeBase
from src.tools import Tools

DRAFT = {"title": "Platform doors not closing, Station 5", "severity": "high",
         "description": "3 of 24 platform doors are not closing. Severity follows PSD-03."}


def incident_count(db):
    with db.connect() as connection:
        return connection.execute("SELECT COUNT(*) FROM incidents").fetchone()[0]


@pytest.mark.parametrize("case", eval_cases("service_phrases.jsonl"), ids=lambda c: c["phrase"])
def test_finding_a_service(tools, case):
    found = tools.find_service(case["phrase"])
    assert found["result"] == case["expected_result"]
    if case["expected_services"] is not None:
        assert {s["service_name"] for s in found.get("services", [])} == set(case["expected_services"])


@pytest.mark.parametrize("phrase", ["platform lights Station 6", "train doors Station 5"])
def test_partial_match_is_never_accepted(tools, phrase):
    assert tools.find_service(phrase)["result"] == "candidates"


@pytest.mark.parametrize("phrase", ["lift", "cameras", "tunnel ventilation"])
def test_a_missing_location_is_never_guessed(tools, phrase):
    found = tools.find_service(phrase)
    assert found["result"] == "candidates" and len(found["services"]) == 1 and "asking them" in found["message"]


@pytest.mark.parametrize("conversation, result", [
    ("doors at station 5", "found"), ("platform-screen-doors-stn05", "found"), ("Stations 4 and 5", "found"),
    ("the doors are stuck", "candidates"), ("doors at station 50", "candidates"), ("station 15", "candidates")])
async def test_status_needs_a_location_from_the_conversation(tools, conversation, result):
    assert (await tools.get_service_status(STATION_5, conversation=conversation))["result"] == result


async def test_status_of_faulty_service(tools):
    status = await tools.get_service_status("platform doors Station 5")
    assert (status["result"], status["status"]) == ("found", "degraded")
    assert "3 of 24" in status["details"]


async def test_slow_service_times_out(tools):
    with pytest.raises(TimeoutError):
        await tools.get_service_status("signalling Line 1")


async def test_flaky_service_works_on_second_call(tools):
    with pytest.raises(ConnectionError):
        await tools.get_service_status("traction power Line 2")
    assert (await tools.get_service_status("traction power Line 2"))["result"] == "found"


async def test_invalid_status_is_hidden_from_the_agent_but_traced(tools):
    events = []
    status = await tools.get_service_status("cctv Station 2", record=lambda kind, **data: events.append((kind, data)))
    assert (status["result"], status["reason"]) == ("unavailable", "invalid_data")
    assert "???" not in str(status)
    assert any(kind == "invalid_tool_output" and data["raw"]["status"] == "???" for kind, data in events)


@pytest.mark.parametrize("bad", ["", "  ", "ab", "x" * 121])
async def test_bad_status_input_is_rejected(tools, bad):
    with pytest.raises(ValidationError):
        await tools.get_service_status(bad)


@pytest.mark.parametrize("query", ['"', "door* OR NOT (", "a:b AND", "'; DROP TABLE services; --"])
async def test_search_syntax_in_user_text_is_harmless(tools, query):
    assert (await tools.search_knowledge_base(query + " platform"))["result"] == "found"
    assert tools.find_service(query + " platform")["result"] in {"candidates", "not_found", "found"}


async def test_search_returns_two_procedures_and_one_history(tools):
    found = await tools.search_knowledge_base("door fails to close")
    assert (len(found["procedures"]), len(found["history"])) == (2, 1)
    assert "Applies to" in found["message"]


async def test_search_by_document_id(tools):
    found = await tools.search_knowledge_base("psd-03")
    assert [d["doc_id"] for d in found["procedures"]] == ["PSD-03"]


async def test_search_with_no_match(tools):
    assert (await tools.search_knowledge_base("zzzz qqqq"))["result"] == "not_found"


class Broken:
    name = "broken"

    def embed(self, texts):
        raise ConnectionError("model is down")

    def score(self, query, texts):
        raise RuntimeError("reranker is down")


async def test_search_survives_embedding_and_reranker_failure(db, settings):
    events = []
    tools = Tools(db, KnowledgeBase(db, Broken(), Broken()), settings)
    found = await tools.search_knowledge_base(
        "platform screen door fails to close", record=lambda kind, **data: events.append((kind, data)))
    assert found["procedures"][0]["doc_id"] == "PSD-03"
    assert {d["component"] for kind, d in events if kind == "fallback"} == {"embedding", "reranker"}


@pytest.mark.parametrize("query", ["PSD-03 severity", "procedure psd-03", "PSD 03"])
async def test_a_document_id_is_found_inside_a_query(tools, query):
    assert [d["doc_id"] for d in (await tools.search_knowledge_base(query))["procedures"]] == ["PSD-03"]


class CountingEmbedder:
    name = "counting"

    def __init__(self, down=False, delay=0):
        self.down, self.delay, self.embedded = down, delay, []

    def embed(self, texts):
        time.sleep(self.delay)
        if self.down:
            raise ConnectionError("Ollama is not running")
        self.embedded.append(len(texts))
        return [[1.0, float(len(t))] for t in texts]


def test_embeddings_recover_and_rebuild_only_what_changed(db):
    embedder, seen = CountingEmbedder(down=True), []
    knowledge = KnowledgeBase(db, embedder, None)
    knowledge.search("door", "procedure", 2, lambda kind, **data: seen.append(kind))
    assert "fallback" in seen
    embedder.down = False
    seen.clear()
    knowledge.search("door", "procedure", 2, lambda kind, **data: seen.append(kind))
    assert "fallback" not in seen and embedder.embedded[0] == 50
    with db.connect() as c:
        c.execute("UPDATE kb_documents SET content='old text' WHERE doc_id='PSD-03'")
    db.load_dataset()
    assert len(knowledge._nearest("door", "procedure")) == 10  # the other 19 still work
    assert knowledge.build_embeddings() == 1


async def test_slow_search_models_fall_back_to_keywords(db, settings):
    settings.search_timeout_seconds, events = 0.1, []
    tools = Tools(db, KnowledgeBase(db, CountingEmbedder(delay=0.5), None), settings)
    found = await tools.search_knowledge_base("platform screen door fails to close",
                                              lambda kind, **data: events.append((kind, data)))
    assert found["procedures"][0]["doc_id"] == "PSD-03"
    assert ("fallback", {"component": "embedding and reranker", "error": "too slow"}) in events
    count = len(events)
    await asyncio.sleep(0.8)
    assert len(events) == count  # the abandoned search writes nothing more


def test_a_broken_reranker_download_is_repaired(tmp_path, monkeypatch):
    broken = tmp_path / "model"
    broken.mkdir()

    def open_model(self):
        if broken.exists():
            raise FileNotFoundError("incomplete model")
        return "loaded"
    monkeypatch.setattr(FlashReranker, "_open", open_model)
    assert FlashReranker("model", tmp_path).load() == "loaded"


async def test_same_key_creates_one_incident(tools, db):
    first = await tools.create_incident(**DRAFT, idempotency_key="k1")
    assert await tools.create_incident(**DRAFT, idempotency_key="k1") == first
    assert first["incident_id"] == "INC-1001" and incident_count(db) == 1


async def test_timeout_after_saving_does_not_duplicate(tools, db, settings):
    settings.mock_incident_behaviour = "timeout_after_create"
    for _ in range(3):
        with pytest.raises(TimeoutError):
            await tools.create_incident(**DRAFT, idempotency_key="k1")
    settings.mock_incident_behaviour = "normal"
    assert (await tools.create_incident(**DRAFT, idempotency_key="k1"))["incident_id"] == "INC-1001"
    assert incident_count(db) == 1


async def test_parallel_calls_with_same_key(tools, db):
    results = await asyncio.gather(*(tools.create_incident(**DRAFT, idempotency_key="k1") for _ in range(5)))
    assert len({r["incident_id"] for r in results}) == 1 and incident_count(db) == 1


@pytest.mark.parametrize("change", [{"severity": "urgent"}, {"title": "x"}, {"description": "too short"}])
async def test_bad_incident_is_rejected(tools, db, change):
    with pytest.raises(ValidationError):
        await tools.create_incident(**{**DRAFT, **change}, idempotency_key="k1")
    assert incident_count(db) == 0


def test_reloading_keeps_embeddings_of_unchanged_documents(db):
    with db.connect() as c:
        c.execute("UPDATE kb_documents SET embedding=x'00', embedding_model='m'")
        c.execute("UPDATE kb_documents SET content='old text' WHERE doc_id='PSD-03'")
    db.load_dataset()
    with db.connect() as c:
        assert [r[0] for r in c.execute("SELECT doc_id FROM kb_documents WHERE embedding IS NULL")] == ["PSD-03"]


@pytest.mark.skipif(not (ROOT / ".cache" / Settings().reranker_model).exists(), reason="reranker not downloaded yet")
def test_real_reranker_loads_and_ranks():
    """The search fallback would hide a broken reranker, so check the real one directly."""
    scores = FlashReranker(Settings().reranker_model).score(
        "doors will not shut", ["Escalator stopped", "Platform screen door fails to close"])
    assert scores[1] > scores[0]
