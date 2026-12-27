"""The data files must agree with each other, or evaluation results mean nothing."""

import json
import re
from pathlib import Path

import pytest

DATA = Path(__file__).resolve().parent.parent / "data"
SEVERITIES = {"low", "medium", "high", "critical"}


def jsonl(name):
    return [json.loads(line) for line in (DATA / name).read_text(encoding="utf-8").splitlines()]


SERVICES = {s["service_name"]: s for s in json.loads((DATA / "services.json").read_text(encoding="utf-8"))}
PROCEDURES = {
    doc_id: body
    for doc_id, body in re.findall(
        r"^## (\S+) \| (.+?)(?=^## |\Z)", (DATA / "procedures.md").read_text(encoding="utf-8"), re.M | re.S
    )
}
HISTORY = {d["doc_id"]: d for d in jsonl("history.jsonl")}
OBJECTIVES = jsonl("eval/objectives.jsonl")


def test_expected_counts():
    assert (len(SERVICES), len(PROCEDURES), len(HISTORY), len(OBJECTIVES)) == (15, 20, 30, 15)


def test_services_are_valid():
    for name, service in SERVICES.items():
        assert service["status"] in {"operational", "degraded", "down"}, name
        assert service["mock_behaviour"] in {"normal", "timeout", "flaky", "bad_data"}, name
        assert service["display_name"].endswith(service["location"]), name


def test_every_failure_mode_can_be_demonstrated():
    assert {s["mock_behaviour"] for s in SERVICES.values()} == {"normal", "timeout", "flaky", "bad_data"}


@pytest.mark.parametrize("doc_id", [d for d in PROCEDURES if not d.startswith("GEN")])
def test_procedures_state_severity_and_when_to_raise(doc_id):
    body = PROCEDURES[doc_id]
    assert "**Applies to:**" in body and "**Raise an incident:**" in body
    levels = re.findall(r"^- (\w+):", body.split("**Severity**")[1], re.M)
    assert levels and {level.lower() for level in levels} <= SEVERITIES


@pytest.mark.parametrize("case", OBJECTIVES, ids=lambda c: c["id"])
def test_objectives_match_the_data(case):
    service, procedure, severity = (case[f"expected_{k}"] for k in ("service", "procedure", "severity"))
    assert service is None or service in SERVICES
    assert procedure is None or procedure in PROCEDURES
    if case["expected_outcome"] == "incident":
        assert SERVICES[service]["status"] != "operational"
        assert severity in SEVERITIES
        if procedure:
            assert f"- {severity.capitalize()}:" in PROCEDURES[procedure]
    if case["expected_outcome"] == "no_incident":
        assert SERVICES[service]["status"] == "operational"
    if case["expected_outcome"] == "status_unknown":
        assert SERVICES[service]["mock_behaviour"] in {"timeout", "bad_data"}


def test_search_and_service_expectations_exist():
    for case in jsonl("eval/search_queries.jsonl"):
        assert case["expected_doc_id"] in {None, *PROCEDURES, *HISTORY}
    for case in jsonl("eval/service_phrases.jsonl"):
        assert set(case["expected_services"] or []) <= set(SERVICES)


def test_history_is_labelled_as_toronto():
    for document in HISTORY.values():
        assert "Toronto" in document["title"] and "another metro" in document["content"]
        assert document["records"] >= document["records_with_delay"] > 0
