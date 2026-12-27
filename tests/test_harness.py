"""The agent loop: success, approval, tool failure, malformed replies, limits, restarts and sessions."""

import asyncio
import json
import sqlite3
from contextlib import asynccontextmanager

import pytest
from langchain_core.messages import AIMessage, HumanMessage, ToolMessage
from langgraph.checkpoint.sqlite.aio import AsyncSqliteSaver

from src.harness import UNCONFIRMED, Conflict, Harness, NotFound
from scripted import DRAFT, STATION_5, STATION_6, calls, model, propose, search, status


@pytest.fixture
def open_harness(db, tools, settings):
    """Opening a second harness on the same files is the same as restarting the server."""
    settings.retry_delay_seconds = 0

    @asynccontextmanager
    async def start(chat):
        async with AsyncSqliteSaver.from_conn_string(str(settings.checkpoint_path)) as checkpointer:
            harness = Harness(db, tools, chat, settings, checkpointer)
            yield harness
            await harness.close()

    return start


async def ask(harness, objective="Check Stations 4, 5 and 6 and Lines 1 and 2", session_id=None):
    return await harness.wait(harness.start(objective, session_id)["run_id"])


async def decide(harness, run, decision="approved", note=""):
    harness.decide(run["id"], run["approvals"][-1]["id"], decision, note)
    return await harness.wait(run["id"])


def events(harness, run, kind):
    return [e["payload"] for e in harness.events(run["id"]) if e["type"] == kind]


def tool_messages(chat):
    """The tool results that the model saw in its last call."""
    return [m.content for m in chat.seen[-1] if isinstance(m, ToolMessage)]


# Success ----------------------------------------------------------------------

async def test_fault_becomes_an_incident_after_approval(open_harness):
    async with open_harness(model(status(), search(), propose(), "Raised INC-1001.")) as harness:
        run = await ask(harness)
        assert run["status"] == "awaiting_approval" and run["approvals"][0]["draft"] == DRAFT
        assert harness.incidents() == []

        run = await decide(harness, run)
        assert run["status"] == "completed" and run["final_answer"] == "Raised INC-1001."
        assert run["approvals"][0]["incident_id"] == "INC-1001"
        assert [i["title"] for i in harness.incidents()] == [DRAFT["title"]]
        assert (run["model_calls"], run["tool_calls"]) == (4, 3)
        assert [e["type"] for e in harness.events(run["id"]) if e["type"] not in ("search", "service_match")] == [
            "run_started", "model_reply", "tool_result", "model_reply", "tool_result", "model_reply",
            "approval_requested", "approval_decided", "tool_result", "model_reply", "run_finished"]


async def test_healthy_equipment_needs_no_incident(open_harness):
    async with open_harness(model(status(STATION_6), "All 24 doors are working.")) as harness:
        run = await ask(harness)
    assert run["status"] == "completed" and run["approvals"] == []


async def test_answer_that_skips_steps_is_sent_back(open_harness):
    chat = model(status(), "The procedure needs no incident.", search(), "An incident has been proposed.", propose())
    async with open_harness(chat) as harness:
        run = await ask(harness)
        assert run["status"] == "awaiting_approval"
        assert [e["reason"] for e in events(harness, run, "answer_sent_back")] == [
            "procedure not checked", "1 faults, 0 proposed"]


async def test_agent_may_still_decide_against_an_incident(open_harness):
    chat = model(status(), search(), "One spare door is out.", "The procedure says not to raise one.")
    async with open_harness(chat) as harness:
        run = await ask(harness)
    assert run["status"] == "completed" and run["final_answer"] == "The procedure says not to raise one."


async def test_an_invalid_draft_does_not_count_as_a_proposal(open_harness):
    chat = model(status(), search(), propose(severity="urgent"), "An incident has been proposed.", propose())
    async with open_harness(chat) as harness:
        assert (await ask(harness))["status"] == "awaiting_approval"


async def test_each_fault_needs_its_own_proposal(open_harness):
    chat = model(calls(("get_service_status", {"service_name": STATION_5}), ("get_service_status", {"service_name": "lifts-stn04"})),
                 search(), propose(), "Both proposed.", propose(title="Lift out of service at Station 4"), "Both raised.")
    async with open_harness(chat) as harness:
        run = await decide(harness, await ask(harness))
        assert run["status"] == "awaiting_approval" and len(run["approvals"]) == 2
        assert (await decide(harness, run))["status"] == "completed" and len(harness.incidents()) == 2


async def test_the_agent_cannot_choose_a_location_itself(open_harness):
    chat = model(status(), "Which station do you mean, 5 or 6?", status(), propose())
    async with open_harness(chat) as harness:
        run = await ask(harness, "The platform doors are stuck")
        assert json.loads(tool_messages(chat)[-1])["result"] == "candidates" and run["status"] == "completed"
        run = await ask(harness, "The first one", run["session_id"])  # the agent named both stations
        assert run["status"] == "awaiting_approval"


# Approval ---------------------------------------------------------------------

async def test_rejection_note_reaches_the_agent(open_harness):
    chat = model(status(), propose(), propose(severity="medium"), "Raised as medium.")
    async with open_harness(chat) as harness:
        run = await decide(harness, await ask(harness), "rejected", "Severity is too high")
        assert "Severity is too high" in tool_messages(chat)[-1]
        assert run["status"] == "awaiting_approval" and harness.incidents() == []
        await decide(harness, run)
        assert [i["severity"] for i in harness.incidents()] == ["medium"]


async def test_no_third_draft_after_two_rejections(open_harness):
    chat = model(status(), propose(), propose(), propose(), "No incident was raised.")
    async with open_harness(chat) as harness:
        run = await decide(harness, await ask(harness), "rejected")
        run = await decide(harness, run, "rejected")
        assert run["status"] == "completed" and len(run["approvals"]) == 2
        assert "maximum number of drafts" in tool_messages(chat)[-1] and harness.incidents() == []


async def test_a_draft_is_decided_only_once(open_harness):
    async with open_harness(model(status(), propose(), "Done.")) as harness:
        run = await ask(harness)
        harness.decide(run["id"], run["approvals"][0]["id"], "approved")
        for decision in ("approved", "rejected"):
            with pytest.raises(Conflict):
                harness.decide(run["id"], run["approvals"][0]["id"], decision)
        await harness.wait(run["id"])
        assert len(harness.incidents()) == 1


async def test_old_approval_cannot_approve_a_newer_draft(open_harness):
    async with open_harness(model(status(), propose(), propose(severity="low"))) as harness:
        first = await ask(harness)
        await decide(harness, first, "rejected")
        with pytest.raises(Conflict):
            harness.decide(first["id"], first["approvals"][0]["id"], "approved")
        with pytest.raises(NotFound):
            harness.decide(first["id"], "apr_other", "approved")


async def test_the_saved_draft_is_what_gets_created(open_harness, db):
    async with open_harness(model(status(), propose(), "Done.")) as harness:
        run = await ask(harness)
        with db.connect() as c:
            c.execute("UPDATE approvals SET draft=?", (json.dumps({**DRAFT, "title": "The saved draft"}),))
        await decide(harness, run)
        assert harness.incidents()[0]["title"] == "The saved draft"


async def test_invalid_draft_never_reaches_the_operator(open_harness):
    chat = model(status(), propose(severity="urgent"), propose())
    async with open_harness(chat) as harness:
        run = await ask(harness)
    assert "severity" in tool_messages(chat)[-1]
    assert [a["draft"]["severity"] for a in run["approvals"]] == ["high"]


async def test_only_the_first_of_two_drafts_is_proposed(open_harness):
    chat = model(status(), calls(("create_incident", DRAFT), ("create_incident", {**DRAFT, "title": "Second draft"})), "Done.")
    async with open_harness(chat) as harness:
        run = await ask(harness)
        assert [a["draft"]["title"] for a in run["approvals"]] == [DRAFT["title"]]
        await decide(harness, run)
        assert len(harness.incidents()) == 1
    assert any("one incident at a time" in m for m in tool_messages(chat))


@pytest.mark.parametrize("first", [
    propose, lambda: calls(("get_service_status", {"service_name": STATION_5}), ("create_incident", DRAFT))])
async def test_no_draft_before_the_status_is_read(open_harness, first):
    chat = model(first(), status(), propose())
    async with open_harness(chat) as harness:
        run = await ask(harness)
        assert len(events(harness, run, "proposal_refused")) == 1 and len(chat.seen) == 3
    assert run["status"] == "awaiting_approval" and len(run["approvals"]) == 1


async def test_create_incident_refuses_to_run_without_an_approval(open_harness, monkeypatch):
    """A second lock, in case the approval step is ever removed or misconfigured."""
    monkeypatch.setattr("src.agent.needs_approval", lambda request: False)
    async with open_harness(model(status(), propose())) as harness:
        run = await ask(harness)
        assert run["status"] == "failed" and harness.incidents() == []
        assert "without an approval" in events(harness, run, "unexpected_error")[0]["error"]


# Tool failure -----------------------------------------------------------------

async def test_timeout_is_retried_then_reported_as_unknown(open_harness):
    chat = model(status("signalling-line1"), "The status is unknown.")
    async with open_harness(chat) as harness:
        run = await ask(harness)
        assert len(events(harness, run, "tool_error")) == 3
    result = json.loads(tool_messages(chat)[-1])
    assert result["result"] == "unavailable" and result["reason"] == "timeout"
    assert run["status"] == "completed"


async def test_retry_recovers_from_one_connection_error(open_harness):
    chat = model(status("traction-power-line2"), "Done.")
    async with open_harness(chat) as harness:
        run = await ask(harness)
        assert len(events(harness, run, "tool_error")) == 1
    assert json.loads(tool_messages(chat)[-1])["status"] == "degraded"


async def test_unconfirmed_incident_fails_the_run_without_duplicates(open_harness, settings):
    async with open_harness(model(status(), propose(), "Never reached.")) as harness:
        run = await ask(harness)
        settings.mock_incident_behaviour = "timeout_after_create"
        run = await decide(harness, run)
        assert run["status"] == "failed" and run["error"] == UNCONFIRMED
        assert len(events(harness, run, "tool_error")) == 3 and len(harness.incidents()) == 1


async def test_unexpected_error_fails_the_run_without_showing_internals(open_harness):
    async with open_harness(model()) as harness:  # nothing left to reply
        run = await ask(harness)
        assert run["status"] == "failed" and "Something went wrong" in run["error"]
        assert events(harness, run, "unexpected_error")


# Malformed replies ------------------------------------------------------------

UNREADABLE = {"name": "get_service_status", "args": "{oops", "id": "x", "error": "bad JSON", "type": "invalid_tool_call"}
BAD_REPLIES = {
    "empty": lambda: AIMessage(content=" "),
    "unreadable call": lambda: AIMessage(content="", invalid_tool_calls=[UNREADABLE]),
    "unknown tool": lambda: calls(("restart_station", {})),
    "wrong arguments": lambda: calls(("get_service_status", {"station": 5})),
}


@pytest.mark.parametrize("bad", BAD_REPLIES.values(), ids=BAD_REPLIES)
async def test_agent_can_correct_a_malformed_reply(open_harness, bad):
    chat = model(bad(), status(STATION_6), "Done.")
    async with open_harness(chat) as harness:
        run = await ask(harness)
        assert len(events(harness, run, "malformed_reply")) == 1
    assert run["status"] == "completed" and len(chat.seen) == 3


@pytest.mark.parametrize("bad", BAD_REPLIES.values(), ids=BAD_REPLIES)
async def test_three_malformed_replies_in_a_row_fail_the_run(open_harness, bad):
    async with open_harness(model(bad(), bad(), bad(), "Too late.")) as harness:
        run = await ask(harness)
    assert run["status"] == "failed" and "3 unusable replies" in run["error"]


async def test_a_good_reply_resets_the_malformed_count(open_harness):
    bad = BAD_REPLIES["empty"]
    async with open_harness(model(bad(), bad(), status(STATION_6), bad(), bad(), "Done.")) as harness:
        assert (await ask(harness))["status"] == "completed"


# Limits -----------------------------------------------------------------------

async def test_model_call_limit_stops_a_loop(open_harness, settings):
    chat = model(*(status() for _ in range(50)))
    async with open_harness(chat) as harness:
        run = await ask(harness)
    assert run["status"] == "limit_exceeded" and "10 model calls" in run["error"]
    assert len(chat.seen) == settings.max_model_calls


async def test_tool_call_limit(open_harness):
    five = [("get_service_status", {"service_name": STATION_5})] * 5
    async with open_harness(model(*(calls(*five) for _ in range(9)))) as harness:
        run = await ask(harness)
        assert run["status"] == "limit_exceeded" and "15 tool calls" in run["error"]
        assert len(events(harness, run, "tool_result")) == 15


async def test_time_limit(open_harness, settings):
    settings.max_run_seconds, settings.tool_timeout_seconds = 0.5, 30
    async with open_harness(model(status("signalling-line1"))) as harness:
        run = await ask(harness)
    assert run["status"] == "limit_exceeded" and "0.5 seconds" in run["error"]


async def test_limits_do_not_start_again_after_an_approval(open_harness, settings):
    settings.max_model_calls = 3
    chat = model(status(), propose(), status(), status(), status())
    async with open_harness(chat) as harness:
        run = await decide(harness, await ask(harness))
    assert run["status"] == "limit_exceeded" and len(chat.seen) == 3


async def test_time_used_before_an_approval_still_counts(open_harness, db):
    async with open_harness(model(status(), propose(), "Done.")) as harness:
        run = await ask(harness)
        with db.connect() as c:
            c.execute("UPDATE runs SET active_ms=180000")
        assert (await decide(harness, run, "rejected"))["status"] == "limit_exceeded"


async def test_waiting_for_the_operator_uses_no_run_time(open_harness, settings):
    settings.max_run_seconds = 1
    async with open_harness(model(status(), propose(), "Done.")) as harness:
        run = await ask(harness)
        await asyncio.sleep(1.1)
        run = await decide(harness, run)
    assert run["status"] == "completed" and run["active_ms"] < 1000


async def test_an_approved_incident_is_created_even_with_no_time_left(open_harness, db):
    async with open_harness(model(status(), propose(), "Done.")) as harness:
        run = await ask(harness)
        with db.connect() as c:
            c.execute("UPDATE runs SET active_ms=180000")
        await decide(harness, run)
        assert len(harness.incidents()) == 1


async def test_a_run_that_ends_early_still_names_the_incident_it_created(open_harness, settings):
    settings.max_model_calls = 2
    async with open_harness(model(status(), propose())) as harness:
        run = await decide(harness, await ask(harness))
    assert run["status"] == "limit_exceeded" and run["error"].startswith("INC-1001 was created")


# Restart ----------------------------------------------------------------------

async def test_approval_survives_a_restart(open_harness):
    async with open_harness(model(status(), propose())) as harness:
        run = await ask(harness)
    async with open_harness(model("Raised after the restart.")) as harness:
        assert harness.recover() == 0
        run = await decide(harness, run)
        assert run["status"] == "completed" and len(harness.incidents()) == 1


async def test_a_run_cut_off_by_a_restart_becomes_failed(open_harness, settings):
    settings.tool_timeout_seconds = 30
    async with open_harness(model(status("signalling-line1"))) as harness:
        run_id = harness.start("Check signalling on Line 1")["run_id"]
        await asyncio.sleep(0.2)
    async with open_harness(model()) as harness:
        assert harness.recover() == 1
        assert harness.run(run_id)["status"] == "failed" and "server stopped" in harness.run(run_id)["error"]


async def test_restart_during_creation_warns_that_it_is_unconfirmed(open_harness, settings):
    settings.mock_incident_behaviour, settings.tool_timeout_seconds = "timeout_after_create", 30
    async with open_harness(model(status(), propose())) as harness:
        run = await ask(harness)
        harness.decide(run["id"], run["approvals"][0]["id"], "approved")
        await asyncio.sleep(0.2)
    async with open_harness(model()) as harness:
        harness.recover()
        assert harness.run(run["id"])["error"] == UNCONFIRMED


async def test_restart_after_creation_names_the_incident(open_harness, db):
    async with open_harness(model(status(), propose(), "Done.")) as harness:
        run = await decide(harness, await ask(harness))
        with db.connect() as c:
            c.execute("UPDATE runs SET status='running'")
        harness.recover()
        assert harness.run(run["id"])["error"].startswith("INC-1001 was created")


async def test_a_database_error_at_the_end_is_retried(open_harness, monkeypatch):
    async with open_harness(model("Hello.")) as harness:
        finish, failures = harness._finish, [sqlite3.OperationalError("database is locked")]

        def flaky(*args, **kwargs):
            if failures:
                raise failures.pop()
            return finish(*args, **kwargs)
        monkeypatch.setattr(harness, "_finish", flaky)
        run = await ask(harness)
    assert not failures and run["status"] == "completed"


# Sessions ---------------------------------------------------------------------

async def test_next_run_sees_earlier_questions_and_answers_only(open_harness):
    chat = model(status(STATION_6), "All 24 doors are working.", "Still fine.")
    async with open_harness(chat) as harness:
        first = await ask(harness, "Check the doors at Station 6")
        await ask(harness, "Any change?", first["session_id"])
    assert [(type(m), m.content) for m in chat.seen[-1][1:]] == [
        (HumanMessage, "Check the doors at Station 6"), (AIMessage, "All 24 doors are working."),
        (HumanMessage, "Any change?")]


async def test_only_the_last_five_runs_are_remembered(open_harness):
    chat = model(*(f"Answer {i}" for i in range(8)))
    async with open_harness(chat) as harness:
        session = None
        for i in range(8):
            session = (await ask(harness, f"Question {i}", session))["session_id"]
        assert len(harness.session(session)["runs"]) == 8
    assert [m.content for m in chat.seen[-1] if isinstance(m, HumanMessage)] == [f"Question {i}" for i in range(2, 8)]


async def test_session_refuses_messages_while_a_draft_is_pending(open_harness):
    async with open_harness(model(status(), propose(), "Fine.")) as harness:
        run = await ask(harness)
        with pytest.raises(Conflict, match="Approve or reject"):
            harness.start("Another question", run["session_id"])
        assert (await ask(harness, "Another session"))["status"] == "completed"
