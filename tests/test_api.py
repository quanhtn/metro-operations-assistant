"""The HTTP API and the command line, over real requests to the app."""

import json
import logging
import time

import pytest
from fastapi.testclient import TestClient

from src.__main__ import ask_agent
from src.api import JsonFormatter, create_app
from scripted import DRAFT, model, propose, status


@pytest.fixture
def connect(settings, tools):
    settings.ollama_base_url = "http://127.0.0.1:1"  # nothing listens here
    return lambda *replies: TestClient(create_app(settings, model(*replies), tools.knowledge))


def finish(client, run_id):
    for _ in range(200):
        run = client.get(f"/runs/{run_id}").json()
        if run["status"] != "running":
            return run
        time.sleep(0.02)
    raise AssertionError("the run did not finish")


def test_full_journey(connect):
    with connect(status(), propose(), "Raised.") as client:
        sent = client.post("/chat", json={"message": "Doors at Station 5 will not close"})
        assert sent.status_code == 202 and sent.json()["status"] == "running"
        run_id, session_id = sent.json()["run_id"], sent.json()["session_id"]
        run = finish(client, run_id)
        assert run["status"] == "awaiting_approval"
        assert client.post("/chat", json={"message": "Hello?", "session_id": session_id}).status_code == 409

        body = {"approval_id": run["approvals"][0]["id"], "decision": "approved"}
        assert client.post(f"/runs/{run_id}/approval", json=body).status_code == 202
        assert client.post(f"/runs/{run_id}/approval", json=body).status_code == 409
        assert finish(client, run_id)["final_answer"] == "Raised."

        assert [i["title"] for i in client.get("/incidents").json()] == [DRAFT["title"]]
        assert client.get("/chat").json()[0]["last_status"] == "completed"
        assert client.get(f"/chat/{session_id}").json()["runs"][0]["id"] == run_id
        assert [e["seq"] for e in client.get(f"/runs/{run_id}/events").json()][:3] == [1, 2, 3]


@pytest.mark.parametrize("body", [{}, {"message": "  "}, {"message": "x" * 2001}, {"message": "Hi", "extra": 1}])
def test_bad_messages_are_refused(connect, body):
    with connect() as client:
        assert client.post("/chat", json=body).status_code == 422


def test_unknown_ids_are_404(connect):
    with connect() as client:
        assert client.post("/chat", json={"message": "Hi", "session_id": "ses_x"}).status_code == 404
        for path in ("/chat/ses_x", "/runs/run_x", "/runs/run_x/events"):
            assert client.get(path).status_code == 404


def test_page_and_health(connect):
    with connect() as client:
        assert "Metro Operations Assistant" in client.get("/").text
        assert client.get("/health").json() == {"status": "degraded", "problem": "Ollama cannot be reached"}


@pytest.mark.parametrize("answers, incidents, shown", [
    (["y"], 1, "draft approved"), (["", "Not needed"], 0, "draft rejected")])
def test_command_line(connect, capsys, answers, incidents, shown):
    with connect(status(), propose(), "All done.") as client:
        code = ask_agent(client, "Check Station 5", read=lambda prompt: answers.pop(0), pause=0.02)
        assert code == 0 and len(client.get("/incidents").json()) == incidents
    printed = capsys.readouterr().out
    assert "get_service_status(" in printed and shown in printed and "COMPLETED: All done." in printed


def test_a_second_server_is_refused_and_changes_nothing(connect, db):
    with connect("Hello.") as client:
        run_id = client.post("/chat", json={"message": "Hi"}).json()["run_id"]
        finish(client, run_id)
        with db.connect() as c:
            c.execute("UPDATE runs SET status='running'")
        with pytest.raises(RuntimeError, match="Another server"), connect():
            pass
        assert client.get(f"/runs/{run_id}").json()["status"] == "running"


def test_logs_are_json():
    record = logging.LogRecord("metro", logging.INFO, "", 0, "tool_result", (), None)
    record.event = {"run_id": "run_1"}
    entry = json.loads(JsonFormatter().format(record))
    assert entry["event"] == "tool_result" and entry["run_id"] == "run_1"
