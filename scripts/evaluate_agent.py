"""Score the real model on the example objectives. Needs Ollama; uses a temporary database.

    python -m scripts.evaluate_agent [--unseen] [--thinking] [--only OBJ-01,OBJ-05] [--save results.json]

The 15 main objectives were used while improving the agent. The first 8 in objectives_unseen.jsonl (--unseen) were not.
Drafts are approved automatically. The checks are simple rules, so read the answers too: whether an
answer is worded honestly, for example about an unknown status, needs a person to judge.
"""

import argparse
import asyncio
import json
import tempfile
from pathlib import Path

from langgraph.checkpoint.memory import InMemorySaver

from src.api import chat_model, prepare
from src.config import ROOT, Settings
from src.db import Database
from src.harness import Harness
from src.search import FlashReranker, KnowledgeBase, OllamaEmbedder
from src.tools import Tools


def score(case: dict, run: dict, events: list[dict]) -> dict:
    draft = run["approvals"][0]["draft"] if run["approvals"] else None
    checked = [e["payload"]["services"][0] for e in events
               if e["type"] == "service_match" and e["payload"]["result"] == "found"]
    wants_incident = case["expected_outcome"] == "incident"
    checks = {"ended": run["status"] == "completed", "incident": (draft is not None) == wants_incident,
              "service": checked[-1:] == [case["expected_service"]] if case["expected_service"] else not checked}
    if wants_incident and case["expected_procedure"]:
        checks["procedure"] = draft is not None and case["expected_procedure"] in json.dumps(draft)
    if wants_incident and not case["expected_procedure"]:
        checks["says_estimate"] = draft is not None and "estimate" in draft["description"].lower()
    if wants_incident:
        checks["severity"] = draft is not None and draft["severity"] == case["expected_severity"]
    return checks


async def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--unseen", action="store_true")
    parser.add_argument("--thinking", action="store_true")
    parser.add_argument("--only", help="comma-separated objective IDs")
    parser.add_argument("--save", type=Path)
    args = parser.parse_args()
    name = "objectives_unseen.jsonl" if args.unseen else "objectives.jsonl"
    cases = [json.loads(line) for line in (ROOT / "data/eval" / name).read_text(encoding="utf-8").splitlines()]
    cases = [c for c in cases if not args.only or c["id"] in args.only.split(",")]

    with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as folder:
        settings = Settings(database_path=Path(folder) / "eval.db", chat_thinking=args.thinking, tool_timeout_seconds=1)
        db = Database(settings.database_path)
        db.load_dataset()
        knowledge = KnowledgeBase(db, OllamaEmbedder(settings.embedding_model, settings.ollama_base_url),
                                  FlashReranker(settings.reranker_model))
        chat = chat_model(settings)
        await prepare(knowledge, chat)
        harness = Harness(db, Tools(db, knowledge, settings), chat, settings, InMemorySaver())

        results, totals = [], {}
        for case in cases:
            run = await harness.wait(harness.start(case["objective"])["run_id"])
            while run["status"] == "awaiting_approval":
                harness.decide(run["id"], run["approvals"][-1]["id"], "approved")
                run = await harness.wait(run["id"])
            events = harness.events(run["id"])
            checks = score(case, run, events)
            for name, passed in checks.items():
                right, total = totals.get(name, (0, 0))
                totals[name] = (right + passed, total + 1)
            failed = [name for name, passed in checks.items() if not passed]
            print(f"\n{case['id']} {'PASS' if not failed else 'FAIL ' + ', '.join(failed)}  {run['active_ms'] / 1000:.1f} s, "
                  f"{run['model_calls']} model calls\n  Q: {case['objective']}", flush=True)
            for approval in run["approvals"]:
                print(f"  Draft [{approval['draft']['severity']}]: {approval['draft']['description']}")
            print(f"  A: {run['final_answer'] or run['error']}")
            results.append({"case": case, "checks": checks, "run": run, "events": events})

    print("\n" + "  ".join(f"{name} {right}/{total}" for name, (right, total) in totals.items()))
    print(f"All checks passed: {sum(all(r['checks'].values()) for r in results)} of {len(results)}. "
          f"Average {sum(r['run']['active_ms'] for r in results) / len(results) / 1000:.1f} s per run.")
    if args.save:
        args.save.write_text(json.dumps(results, indent=1), encoding="utf-8")


if __name__ == "__main__":
    asyncio.run(main())
