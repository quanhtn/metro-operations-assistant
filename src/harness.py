"""Runs the agent: sessions, run states, approvals, limits, recovery and traces."""

import asyncio
import json
import logging
import sqlite3
import time
import uuid

from langchain.agents.middleware.model_call_limit import ModelCallLimitExceededError
from langchain.agents.middleware.tool_call_limit import ToolCallLimitExceededError
from langchain_core.messages import AIMessage, HumanMessage
from langgraph.types import Command

from .agent import IncidentUnconfirmed, MalformedReplies, RunContext, build_agent
from .config import Settings
from .db import Database, now
from .tools import IncidentInput, Tools

log = logging.getLogger("metro")
UNCONFIRMED = "Approved, but creation could not be confirmed. Check before raising it again."
ACTIVE = ("running", "awaiting_approval")


class NotFound(Exception):
    pass


class Conflict(Exception):
    """The request does not fit the current state, such as a second click on Approve."""


def new_id(prefix: str) -> str:
    return f"{prefix}_{uuid.uuid4().hex[:12]}"


class Harness:
    def __init__(self, db: Database, tools: Tools, model, settings: Settings, checkpointer):
        self.db, self.settings = db, settings
        self.agent = build_agent(model, tools, settings, checkpointer)
        self.tasks: dict[str, asyncio.Task] = {}

    # Actions ------------------------------------------------------------------

    def start(self, objective: str, session_id: str | None = None) -> dict:
        """Save a new run and start it in the background."""
        run_id, time_now = new_id("run"), now()
        with self.db.connect() as db:
            db.execute("BEGIN IMMEDIATE")
            if session_id is None:
                session_id = new_id("ses")
                db.execute("INSERT INTO sessions VALUES (?,?,?,?)", (session_id, objective[:80], time_now, time_now))
            elif not db.execute("SELECT 1 FROM sessions WHERE id=?", (session_id,)).fetchone():
                raise NotFound(f"No session {session_id}")
            elif busy := db.execute("SELECT status FROM runs WHERE session_id=? AND status IN (?,?)",
                                    (session_id, *ACTIVE)).fetchone():
                raise Conflict("Approve or reject the draft first." if busy["status"] == "awaiting_approval"
                               else "The previous request is still running.")
            messages = self._earlier_messages(db, session_id)
            db.execute("INSERT INTO runs (id, session_id, objective, status, created_at, updated_at) "
                       "VALUES (?,?,?,'running',?,?)", (run_id, session_id, objective, time_now, time_now))
            db.execute("UPDATE sessions SET updated_at=? WHERE id=?", (time_now, session_id))
        self.record(run_id, "run_started", objective=objective, earlier_messages=len(messages))
        self._launch(run_id, {"messages": [*messages, HumanMessage(objective)]})
        return {"session_id": session_id, "run_id": run_id, "status": "running"}

    def decide(self, run_id: str, approval_id: str, decision: str, note: str = "") -> dict:
        """Save the operator's decision once, then resume the run."""
        with self.db.connect() as db:
            if not db.execute("SELECT 1 FROM approvals WHERE id=? AND run_id=?", (approval_id, run_id)).fetchone():
                raise NotFound(f"No approval {approval_id} in run {run_id}")
            saved = db.execute("UPDATE approvals SET decision=?, note=?, decided_at=? WHERE id=? AND decision='pending'",
                               (decision, note, now(), approval_id)).rowcount
            if not saved:
                raise Conflict("This draft has already been decided.")
            db.execute("UPDATE runs SET status='running', rejections=rejections+?, updated_at=? WHERE id=?",
                       (decision == "rejected", now(), run_id))
            draft = json.loads(db.execute("SELECT draft FROM approvals WHERE id=?", (approval_id,)).fetchone()[0])
        self.record(run_id, "approval_decided", approval_id=approval_id, decision=decision, note=note)
        if decision == "approved":
            self._launch(run_id, Command(resume={"decisions": [{"type": "approve"}]}), {"id": approval_id, "draft": draft})
        else:
            message = note or "No reason given. Do not propose the same incident again."
            self._launch(run_id, Command(resume={"decisions": [{"type": "reject", "message": message}]}))
        return {"run_id": run_id, "status": "running"}

    def recover(self) -> int:
        """At startup: runs cut off by a crash become failed. Runs waiting for approval are kept."""
        with self.db.connect() as db:
            cut_off = [r["id"] for r in db.execute("SELECT id FROM runs WHERE status='running'")]
        for run_id in cut_off:
            self._finish(run_id, "failed", error="The server stopped during this run.")
        return len(cut_off)

    async def wait(self, run_id: str) -> dict:
        """Wait until a run pauses or ends."""
        if task := self.tasks.get(run_id):
            await task
        return self.run(run_id)

    async def close(self) -> None:
        running = [task for task in self.tasks.values() if not task.done()]
        for task in running:
            task.cancel()
        await asyncio.gather(*running, return_exceptions=True)

    # Execution ----------------------------------------------------------------

    def _launch(self, run_id: str, agent_input, approval: dict | None = None) -> None:
        self.tasks[run_id] = task = asyncio.create_task(self._execute(run_id, agent_input, approval))
        task.add_done_callback(lambda done: self.tasks.pop(run_id, None) if self.tasks.get(run_id) is done else None)

    async def _execute(self, run_id: str, agent_input, approval: dict | None) -> None:
        """Run the agent until it pauses, finishes, fails or reaches a limit, then save how it ended."""
        started, deadline, draft, end = time.monotonic(), None, None, {"status": "failed"}
        try:
            run = self.run(run_id)
            context = RunContext(run_id, lambda kind, **data: self.record(run_id, kind, **data),
                                 self._conversation(run["session_id"]), run["rejections"], approval)
            deadline = asyncio.timeout(self._time_left(run, approval))
            async with deadline:
                result = await self.agent.ainvoke(
                    agent_input, {"configurable": {"thread_id": run_id}}, context=context, version="v2")
            if result.interrupts:
                draft = IncidentInput(**result.interrupts[0].value["action_requests"][0]["args"])
            else:
                end = {"status": "completed", "answer": result.value["messages"][-1].text.strip()}
        except ModelCallLimitExceededError:
            end = {"status": "limit_exceeded", "error": f"Stopped after {self.settings.max_model_calls} model calls."}
        except ToolCallLimitExceededError:
            end = {"status": "limit_exceeded", "error": f"Stopped: more than {self.settings.max_tool_calls} tool calls."}
        except MalformedReplies:
            end["error"] = f"The model sent {self.settings.max_malformed_replies} unusable replies in a row."
        except IncidentUnconfirmed:
            end["error"] = UNCONFIRMED
        except Exception as problem:
            if deadline and deadline.expired():
                end = {"status": "limit_exceeded", "error": f"Stopped after {self.settings.max_run_seconds:g} seconds."}
            else:
                log.exception("run %s failed", run_id)
                end |= {"error": "Something went wrong during this run. The trace has the details.", "cause": repr(problem)}

        active_ms = round((time.monotonic() - started) * 1000)
        for wait in (0, 1, 5, 15, 30, 60):  # a run that is never saved as ended would block its session
            await asyncio.sleep(wait)
            try:
                return self._pause(run_id, draft, active_ms) if draft else self._finish(run_id, active_ms=active_ms, **end)
            except sqlite3.Error:
                log.exception("could not save the end of run %s", run_id)

    def _time_left(self, run: dict, approval: dict | None) -> float:
        """An approved incident always gets enough time for every attempt to create it."""
        left = self.settings.max_run_seconds - run["active_ms"] / 1000
        attempts = self.settings.tool_retries + 1
        return max(left, attempts * (self.settings.tool_timeout_seconds + 2)) if approval else left

    def _pause(self, run_id: str, draft: IncidentInput, active_ms: int) -> None:
        approval_id = new_id("apr")
        with self.db.connect() as db:
            db.execute("INSERT INTO approvals (id, run_id, draft, created_at) VALUES (?,?,?,?)",
                       (approval_id, run_id, draft.model_dump_json(), now()))
            db.execute("UPDATE runs SET status='awaiting_approval', active_ms=active_ms+?, updated_at=? WHERE id=?",
                       (active_ms, now(), run_id))
            self._save_event(db, run_id, "approval_requested", approval_id=approval_id, draft=draft.model_dump())

    def _finish(self, run_id: str, status: str, answer: str | None = None, error: str | None = None,
                active_ms: int = 0, cause: str | None = None) -> None:
        with self.db.connect() as db:
            if error:
                error = self._mention_incidents(db, run_id, error)
            if cause:
                self._save_event(db, run_id, "unexpected_error", error=cause)
            db.execute("UPDATE runs SET status=?, final_answer=?, error=?, active_ms=active_ms+?, updated_at=? WHERE id=?",
                       (status, answer, error, active_ms, now(), run_id))
            self._save_event(db, run_id, "run_finished", status=status, answer=answer, error=error)

    def _mention_incidents(self, db, run_id: str, error: str) -> str:
        """A run that ends badly must still say what it created, or the operator may raise it twice."""
        created = [r["incident_id"] for r in db.execute(
            "SELECT incident_id FROM approvals WHERE run_id=? AND decision='approved'", (run_id,))]
        if None in created:
            error = UNCONFIRMED
        confirmed = ", ".join(filter(None, created))
        return f"{confirmed} was created, but the run ended early. {error}" if confirmed else error

    def _conversation(self, session_id: str) -> str:
        with self.db.connect() as db:
            rows = db.execute("SELECT objective, final_answer FROM runs WHERE session_id=? ORDER BY created_at DESC, "
                              "rowid DESC LIMIT ?", (session_id, self.settings.history_runs + 1)).fetchall()
        return "\n".join(f"{r['objective']}\n{r['final_answer'] or ''}" for r in rows)

    def _earlier_messages(self, db, session_id: str) -> list:
        """What the agent remembers: earlier questions and final answers, not old tool results."""
        rows = db.execute("SELECT objective, final_answer, error FROM runs WHERE session_id=? "
                          "ORDER BY created_at DESC, rowid DESC LIMIT ?", (session_id, self.settings.history_runs)).fetchall()
        return [message for r in reversed(rows) for message in (
            HumanMessage(r["objective"]), AIMessage(r["final_answer"] or f"(No answer. {r['error']})"))]

    def record(self, run_id: str, event_type: str, duration_ms: int | None = None, **data) -> None:
        """Write one step to the trace and to the JSON log."""
        with self.db.connect() as db:
            self._save_event(db, run_id, event_type, duration_ms, **data)

    def _save_event(self, db, run_id: str, event_type: str, duration_ms: int | None = None, **data) -> None:
        db.execute("""INSERT INTO trace_events (run_id, seq, type, payload, duration_ms, created_at)
            SELECT ?, COALESCE(MAX(seq), 0) + 1, ?, ?, ?, ? FROM trace_events WHERE run_id=?""",
            (run_id, event_type, json.dumps(data, default=str, ensure_ascii=False), duration_ms, now(), run_id))
        db.execute("UPDATE runs SET model_calls=model_calls+?, tool_calls=tool_calls+? WHERE id=?",
                   (event_type == "model_reply", len(data.get("tool_calls") or []), run_id))
        log.info(event_type, extra={"event": {"run_id": run_id, "duration_ms": duration_ms, **data}})

    # Queries ------------------------------------------------------------------

    def run(self, run_id: str) -> dict:
        with self.db.connect() as db:
            row = db.execute("SELECT * FROM runs WHERE id=?", (run_id,)).fetchone()
            if row is None:
                raise NotFound(f"No run {run_id}")
            approvals = [{**dict(a), "draft": json.loads(a["draft"])} for a in db.execute(
                "SELECT * FROM approvals WHERE run_id=? ORDER BY created_at, rowid", (run_id,))]
        return {**dict(row), "approvals": approvals}

    def events(self, run_id: str) -> list[dict]:
        self.run(run_id)
        with self.db.connect() as db:
            return [{**dict(e), "payload": json.loads(e["payload"])} for e in db.execute(
                "SELECT seq, type, payload, duration_ms, created_at FROM trace_events WHERE run_id=? ORDER BY seq",
                (run_id,))]

    def sessions(self) -> list[dict]:
        with self.db.connect() as db:
            return [dict(r) for r in db.execute("""SELECT s.*, (SELECT status FROM runs WHERE session_id=s.id
                ORDER BY created_at DESC, rowid DESC LIMIT 1) AS last_status FROM sessions s ORDER BY updated_at DESC""")]

    def session(self, session_id: str) -> dict:
        with self.db.connect() as db:
            row = db.execute("SELECT * FROM sessions WHERE id=?", (session_id,)).fetchone()
            if row is None:
                raise NotFound(f"No session {session_id}")
            ids = [r["id"] for r in db.execute(
                "SELECT id FROM runs WHERE session_id=? ORDER BY created_at, rowid", (session_id,))]
        return {**dict(row), "runs": [self.run(i) for i in ids]}

    def incidents(self) -> list[dict]:
        with self.db.connect() as db:
            return [{"incident_id": f"INC-{1000 + r['number']}", **{k: r[k] for k in (
                "title", "description", "severity", "run_id", "created_at")}}
                for r in db.execute("SELECT * FROM incidents ORDER BY number DESC")]
