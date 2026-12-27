"""Command line: `python -m src serve` and `python -m src ask "..."`."""

import argparse
import sys
import time

import httpx


def main() -> None:
    parser = argparse.ArgumentParser(prog="src", description="Metro Operations Assistant")
    commands = parser.add_subparsers(dest="command", required=True)
    serve = commands.add_parser("serve", help="start the API and the web page")
    serve.add_argument("--host", default="127.0.0.1")
    serve.add_argument("--port", type=int, default=8000)
    ask = commands.add_parser("ask", help="send an objective to a running server")
    ask.add_argument("objective")
    ask.add_argument("--session", help="continue this session")
    ask.add_argument("--url", default="http://127.0.0.1:8000")
    args = parser.parse_args()

    if args.command == "serve":
        import uvicorn

        from .api import create_app, set_up_logging

        set_up_logging()
        uvicorn.run(create_app(), host=args.host, port=args.port)
        return
    try:
        with httpx.Client(base_url=args.url, timeout=30) as client:
            sys.exit(ask_agent(client, args.objective, args.session))
    except httpx.ConnectError:
        sys.exit(f"No server at {args.url}. Start one with: python -m src serve")
    except httpx.HTTPStatusError as error:
        sys.exit(f"Refused: {error.response.json().get('detail')}")


def ask_agent(client: httpx.Client, objective: str, session_id: str | None = None, read=input, pause: float = 1) -> int:
    """Show each step, ask for approval when needed and print the answer. Returns the exit code."""
    def call(method: str, path: str, **body):
        return client.request(method, path, json=body or None).raise_for_status().json()

    accepted = call("POST", "/chat", message=objective, **({"session_id": session_id} if session_id else {}))
    path, shown = f"/runs/{accepted['run_id']}", 0
    print(f"Session {accepted['session_id']}  Run {accepted['run_id']}")
    while True:
        run = call("GET", path)
        for event in call("GET", f"{path}/events")[shown:]:
            shown += 1
            if line := describe(event):
                print(f"  {line}")
        if run["status"] == "awaiting_approval":
            approval = run["approvals"][-1]
            draft = approval["draft"]
            print(f"\nDRAFT INCIDENT [{draft['severity']}] {draft['title']}\n{draft['description']}\n")
            approved = read("Create this incident? [y/N] ").strip().lower() in ("y", "yes")
            note = "" if approved else read("Reason (the agent will read it): ").strip()
            call("POST", f"{path}/approval", approval_id=approval["id"],
                 decision="approved" if approved else "rejected", note=note)
        elif run["status"] == "running":
            time.sleep(pause)
        else:
            print(f"\n{run['status'].upper()}: {run['final_answer'] or run['error']}")
            return 0 if run["status"] == "completed" else 1


def describe(event: dict) -> str | None:
    data = event["payload"]
    match event["type"]:
        case "tool_result":
            return f"{data['tool']}({', '.join(map(str, data['args'].values()))[:80]})"
        case "tool_error":
            return f"{data['tool']} failed: {data['error']}"
        case "malformed_reply":
            return f"unusable reply from the model: {data['problems'][0]}"
        case "approval_decided":
            return f"draft {data['decision']}"
    return None


if __name__ == "__main__":
    main()
