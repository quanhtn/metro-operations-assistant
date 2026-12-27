# Metro Operations Assistant

**An agent harness for an operations assistant: design document**

## 1. Overview

When equipment fails in a metro, a control-centre operator has to check its status, find the right procedure, judge the
severity and write an incident. This assistant checks the equipment and writes the draft. **The operator decides. The
harness creates nothing until the operator approves the draft.**

**The model proposes, and the harness checks, authorises, executes and records.** The
model is small (Qwen3 8B) and makes mistakes. For this reason, the code enforces the safety rules, not the prompt.

This project uses synthetic data for demonstration. The one exception is the summary of past delays, which comes from
public Toronto subway records (section 7).

## 2. User journey

An operator reports: "Platform doors at Station 5 aren't closing properly."

![User journey](images/user-journey.svg)

| Step | Operator | Assistant |
| --- | --- | --- |
| 1. Report | Describes the problem in plain words | Starts a run |
| 2. Check | Watches the steps appear | Reads the status: 3 of 24 doors are not closing |
| 3. Find procedure | | Finds PSD-03, which sets the severity to High |
| 4. Draft | Reads the draft incident | Pauses and waits, even through a server restart |
| 5. Decide | Approves, or rejects with a reason | Creates the incident once, or redrafts or finishes without one |
| 6. Finish | Reads the answer and can ask a follow-up | Gives the outcome in a short answer |

Other paths:

- **No location given:** the assistant asks which station or line.
- **Equipment is healthy:** it says so and drafts nothing.
- **Status cannot be read:** it reports "unknown", never "healthy".

## 3. Architecture and technology stack

![System overview](images/system-map.svg)

| Part | Choice | Why |
| --- | --- | --- |
| Language and API | Python 3.13, FastAPI | Input checks and API documentation come built in |
| Agent | LangChain with LangGraph | Ready-made loop, approval pause, retries and call limits |
| Chat model | Qwen3 8B through Ollama | Open, runs locally, free and can call tools |
| Keyword search | SQLite full-text search (BM25) | Finds exact words and codes |
| Embedding model | `qwen3-embedding:0.6b` | Finds similar meaning when the words differ. Small, and runs in the same Ollama |
| Reranker | FlashRank `ms-marco-MiniLM-L-12-v2` | About 20 MB, and runs on the CPU, so the GPU stays free for Qwen |
| Storage | SQLite | Nothing to install |
| Interfaces | Web page, command line, Postman | All use the same API |
| Tests | pytest with a scripted model | Fast and repeatable, with no GPU |

Search follows the standard hybrid retrieval structure: keyword and embedding search, then a reranker.

**What the harness controls.** The model only decides what to do next. The harness surrounds it and controls everything
else:

| Control | What the harness decides |
| --- | --- |
| Input | What the model sees: the prompt, three tools and the last five requests and answers |
| Actions | Which tool calls can run, after it checks every model reply |
| Approval | When an incident can be created: only after the operator approves the saved draft |
| Failures | When to retry, when to stop, and when to report "unknown" |
| Limits | How many model calls, how many tool calls and how much time a run can use |
| Records | What is saved: every step, decision and error |

LangChain supplies the agent loop, the approval pause, retries and call limits. The harness configures them and adds its own
checks.

## 4. Agent loop and state

`POST /chat` saves a run and returns at once. The run then works in the background:

1. The model replies with tool calls or an answer.
2. LangChain counts the call and stops the run at the limit.
3. The harness checks the reply before any tool runs.
4. A valid `create_incident` call pauses the run for approval. Other tools run, and their results go back to the model.
5. The loop repeats until there is an answer, a pause, a failure or a limit.

![Run states](images/run-states.svg)

| Limit for one run | Default |
| --- | --- |
| Model calls | 10 |
| Tool calls | 15 |
| Working time, not counting the wait for approval | 180 seconds |
| Unusable model replies in a row | 3 |
| Rejected drafts | 2 |

**Limits do not start again after an approval.** There is one exception. The harness always gives an approved incident
enough time for every attempt to create it.

**Sessions.** A session groups runs into a conversation. A new run sees the last five requests and answers. It does not
see their tool results, so it must check statuses again. A session refuses new messages while a run is working or a draft waits.

**Restarts.** The harness keeps a waiting draft. It marks a run that was working as `failed` and explains why in a message.

## 5. Tools and validation

Pydantic checks every input before a tool runs, and every output before the model sees it.

| Tool | Job | Main risk | Main protection |
| --- | --- | --- | --- |
| `get_service_status` | Read the status of equipment | Status of the wrong equipment | Exact location match |
| `search_knowledge_base` | Find the procedure | A procedure that does not fit | Reranker and "Applies to" check |
| `create_incident` | Create the incident | An unwanted or duplicate incident | Approval and a unique key |

### 5.1 `get_service_status(service_name)`

![Status tool](images/tool-status.svg)

| Result | Meaning | What the model must do |
| --- | --- | --- |
| `found` | Status (`operational`, `degraded` or `down`), details and time | Use these facts |
| `candidates` | Several items match, or the operator gave no location | Choose a clear match, or ask the operator |
| `not_found` | The location or the equipment does not exist | Ask the operator to check it |
| `unavailable` | The system timed out or returned invalid data | Report "unknown", never "healthy" |

> **Why not text search alone?** It always returns its closest match. A question about Station 9, which does not exist,
> could return the status of another station. The tool also refuses a location that nobody mentioned in the conversation.

### 5.2 `search_knowledge_base(query)`

![Search tool](images/tool-search.svg)

| Situation | What the tool does |
| --- | --- |
| The query has a code, such as `PSD-03` | Returns that document without a search |
| The words differ, such as "the glass gates by the track won't shut" | Returns `PSD-03`, platform doors, first. Keyword search alone puts fare gates first |
| No procedure fits | Tells the model to say so and to mark the severity as an estimate |
| A search model fails | Continues without it |

> **What it returns:** up to two procedures, and one summary of how long similar faults lasted.

### 5.3 `create_incident(title, description, severity)`

![Incident tool](images/tool-incident.svg)

| Input | Rule |
| --- | --- |
| `title` | 5 to 120 characters |
| `description` | 20 to 2,000 characters |
| `severity` | `low`, `medium`, `high` or `critical` |

| Protection | How it works |
| --- | --- |
| Two locks | LangChain pauses the run. The harness also refuses to create an incident without a saved approval |
| No changes after approval | The harness uses the draft that the operator read, not new text from the model |
| No duplicates | The approval ID is the unique key, so a retry gets the same incident |

## 6. Error handling and safety

| Problem | What the harness does |
| --- | --- |
| Status call times out or loses connection | Tries up to two more times, then reports "unknown" |
| Search models are down or take over 15 seconds | Uses keyword search alone and records it |
| Unknown tool, wrong inputs, empty or unreadable reply | Returns the error to the model. Three in a row fail the run |
| The model proposes a draft before it reads any status | Refuses it, so the operator does not approve invented facts |
| Invalid draft, or two drafts at once | Returns the invalid draft to the model. Accepts only the first of two |
| Answer that skips the procedure or the incident for a fault | Sends it back, once for each gap |
| Incident call times out | Repeats it with the same key, which cannot create a duplicate |
| Incident system gives no answer after every attempt | Fails the run and tells the operator to check before raising it again |
| Second click on Approve | Refuses it |

## 7. Database design

![Database schema](images/data-model.svg)

| Table | Purpose |
| --- | --- |
| `sessions`, `runs` | Conversations, and the state, counters and answer of each run |
| `trace_events` | Every step of every run, in order |
| `approvals` | Each draft, the decision, the note and the incident number |
| `incidents` | Represents the external system. Its unique `idempotency_key` is the approval ID |
| `services`, `kb_documents` | The mock dataset, loaded at each start |
| `checkpoints` | LangGraph's saved agent state, simplified in the diagram |

LangGraph keeps checkpoints in a second SQLite file. In one file, LangGraph and the harness could block each other.

**Naming convention.** Names use `snake_case`, with plural table names and singular column names.

| Item | Rule | Example |
| --- | --- | --- |
| Table | Plural noun | `sessions`, `trace_events` |
| Primary key | `id` | `runs.id` |
| Foreign key | Singular table name and `_id` | `run_id` refers to `runs.id` |
| Time | Past participle and `_at` | `created_at`, `decided_at` |
| Unit | Suffix | `duration_ms` |

Three primary keys have their own names, because people read them: `services.service_name`, `kb_documents.doc_id` and
`incidents.number`.

**Dataset**

| Data | Items | Source |
| --- | --- | --- |
| Equipment status, some with deliberate failures | 15 | Synthetic |
| Procedures with severity rules | 20 | Synthetic |
| Past delays by type of fault | 30 | Summarised from 143,917 real Toronto subway records, 2014 to 2021 |

Contains information licensed under the Open Government Licence – Toronto.

## 8. Testing, results and logs

Testing answers two questions. Does the harness stay in control when something goes wrong? Does the agent make the right
decisions?

**Harness tests.** A scripted model replaces Qwen, so each test controls exactly what the model does. 154 tests run in
about 17 seconds.

| Area | What the tests check |
| --- | --- |
| Successful run | A fault goes from the request to an approved incident, with every step in the trace |
| Tool failure | Timeouts, lost connections and invalid data lead to a retry or to "unknown" |
| Approval | Nothing runs before approval, each draft gets one decision, and a retry creates no duplicate |
| Execution limits | Model calls, tool calls and time each stop the run, including after an approval |
| Malformed replies | The model can recover from a bad reply, and three in a row fail the run |
| State | Waiting drafts survive a restart, and sessions remember earlier answers |

**Agent tests.** Here the real Qwen model handles 24 operator requests. A script checks four decisions: the equipment, the
procedure, the severity, and whether to propose an incident.

| What the agent must do | Example request | Passed |
| --- | --- | --- |
| Find the fault, follow the procedure and draft the right incident | "An escalator has stopped at Station 3." | 12 of 12 |
| Say that no procedure fits and mark the severity as an estimate | "Half the lights are off on the Station 8 platform." | 2 of 2 |
| Propose nothing when the equipment is healthy | "Are the platform doors at Station 6 working?" | 3 of 3 |
| Ask when the location is missing | "The platform doors are stuck." | 3 of 3 |
| Refuse to guess when the location does not exist | "Check the platform doors at Station 9." | 2 of 2 |
| Propose nothing when the status cannot be read | "Is the signalling on Line 1 healthy?" | 2 of 2 |

A run takes about 5 seconds on average, on an 8 GB NVIDIA GPU with the model already loaded. A language
model scaffolded these requests, and I used 16 of the 24 while I improved the agent. They show that the system works, not how it would perform in real use.

**Logs and traces.** The harness saves every model reply, tool attempt, search, decision and error. It also saves the time
of each model and tool call. The web page shows these steps as a timeline. `GET /runs/{run_id}/events` returns them, and
the server prints them as JSON.

## 9. Setup and usage

### 9.1 Installation

With Python 3.13 and [Ollama](https://ollama.com/download) installed:

```bash
ollama pull qwen3:8b
ollama pull qwen3-embedding:0.6b
python -m venv .venv
.venv\Scripts\activate            # macOS or Linux: source .venv/bin/activate
pip install -r requirements.txt

python -m src serve               # web page at http://127.0.0.1:8000
python -m src ask "An escalator has stopped at Station 3"    # in a second terminal
python -m pytest                  # tests, without a server or Ollama
```

### 9.2 Environment variables

All of them are optional. This table shows the main ones. `.env.example` lists them all.

| Variable | Default | Purpose |
| --- | --- | --- |
| `OLLAMA_BASE_URL` | `http://127.0.0.1:11434` | Where Ollama runs |
| `CHAT_MODEL` | `qwen3:8b` | Model for the agent |
| `CHAT_THINKING` | `false` | Let the model reason before each reply. This is much slower |
| `EMBEDDING_MODEL` | `qwen3-embedding:0.6b` | Model for search |
| `DATABASE_PATH` | `metro.db` | Database file |
| `MAX_MODEL_CALLS`, `MAX_TOOL_CALLS` | `10`, `15` | Call limits for one run |
| `MAX_RUN_SECONDS` | `180` | Working time for one run |
| `TOOL_TIMEOUT_SECONDS`, `TOOL_RETRIES` | `5`, `2` | Timeout and extra attempts |
| `MOCK_INCIDENT_BEHAVIOUR` | `normal` | `timeout_after_create` shows an unconfirmed incident |

### 9.3 API endpoints

| Endpoint | Purpose |
| --- | --- |
| `POST /chat` | Send a message. Omit `session_id` to start a session |
| `GET /chat`, `GET /chat/{session_id}` | List sessions, or read one |
| `GET /runs/{run_id}` | Status, drafts and answer |
| `GET /runs/{run_id}/events` | Full trace |
| `POST /runs/{run_id}/approval` | Approve, or reject with a note |
| `GET /incidents`, `GET /health` | List incidents. Check the server and models |

### 9.4 Postman collection

With Ollama and the server running, import `docs/postman_collection.json` and run its four folders from top to bottom.
The collection saves the session, run and approval IDs between requests. The only variable to set is `base_url`, and its
default is `http://127.0.0.1:8000`.

| Request | Call | Expected result |
| --- | --- | --- |
| **1. Fault, approval, incident** | | |
| Check server health | `GET /health` | 200 |
| Report a fault | `POST /chat` | 202 |
| Wait for the draft | `GET /runs/{run_id}` | Run is `awaiting_approval` |
| Send message during approval | `POST /chat` | 409, the session is busy |
| Approve the draft | `POST /runs/{run_id}/approval` | 202 |
| Approve the draft again | `POST /runs/{run_id}/approval` | 409, only one decision |
| Wait for the answer | `GET /runs/{run_id}` | Run is `completed` |
| Get run trace | `GET /runs/{run_id}/events` | 200 |
| List incidents | `GET /incidents` | 200, and the incident exists |
| **2. Rejection with a note** | | |
| Report a stopped escalator | `POST /chat` | 202 |
| Wait for the first draft | `GET /runs/{run_id}` | Run is `awaiting_approval` |
| Reject the draft | `POST /runs/{run_id}/approval` | 202 |
| Get run after rejection | `GET /runs/{run_id}` | 200 |
| **3. Tool failure** | | |
| Ask about a status that always times out | `POST /chat` | 202 |
| Wait for the unknown status | `GET /runs/{run_id}` | Run is `completed` |
| **4. Sessions and bad input** | | |
| List sessions | `GET /chat` | 200 |
| Get session | `GET /chat/{session_id}` | 200 |
| Send empty message | `POST /chat` | 422 |
| Get unknown run | `GET /runs/run_unknown` | 404 |

**Example request bodies**

```text
POST /chat
{ "message": "An escalator has stopped at Station 3." }

POST /runs/{run_id}/approval
{ "approval_id": "{{approval_id}}", "decision": "approved" }

POST /runs/{run_id}/approval
{ "approval_id": "{{approval_id}}", "decision": "rejected",
  "note": "Maintenance already knows about this. Do not raise it." }
```

## 10. Limitations and future improvements

These limits come from the design. Sections 10.1 and 10.2 give two improvements in more detail.

| Area | Current design | Improvement |
| --- | --- | --- |
| Many users | Runs start in parallel, but they share one local model and one SQLite database. They do not know about each other, so two reports of one fault can create two incidents | A job queue with several workers, a model server that handles requests in batches, and PostgreSQL. Before a draft, look for an open incident on the same equipment |
| Several faults in one request | The agent drafts one incident at a time, and each draft waits for the one before it | Draft all incidents in parallel and show them on one screen, with a separate decision for each |
| Checking answers | The harness checks the steps that the model took, not every fact in its text | Compare the numbers and names in a draft with the tool results |
| Waiting for approval | The status can change while a draft waits | Read the status again just before creation, and warn the operator if it changed |
| Test cases | A language model scaffolded the agent test requests. Most are happy cases with clear, well-formed wording | Collect real operator requests, and add typing errors, slang, mixed languages and misleading input |

### 10.1 Recommendation: improve how `get_service_status` finds equipment

Today, `get_service_status` finds equipment only when every word matches. Natural wording often gives a list of candidates
instead of one result, so the agent needs another call or a question to the operator.

I recommend a named entity recognition (NER) step before the search. It extracts the **equipment**, the **location** and
the **symptom** from the operator's words. The tool then searches with the equipment and the location only.

| Operator's words | Result today | With NER |
| --- | --- | --- |
| "platform doors Station 5" | One match | Equipment: platform doors. Location: Station 5 |
| "broken platform doors at Station 5" | Three candidates, because "broken" does not match | "broken" becomes the symptom, not a search word |
| "platform doors at Station five" | Location not recognised | "five" becomes Station 5 |

NER adds another model, and it can make mistakes. For this reason, the exact location check must stay.

### 10.2 Separate tools for lookup and status

The requirements define three tools, so I put the equipment search inside `get_service_status`. Without that
limit, the work could be split into two tools: `list_services` finds the equipment, and `get_service` reads its status.

| | Search inside the tool (this project) | `list_services` and `get_service` |
| --- | --- | --- |
| Tool calls | One, or two if the words are unclear | At least two |
| Who picks the equipment | The tool, or the model if unclear | Always the model |
| Number of tools | Three, as required | Four |
| Best when | One tool needs the lookup | Several tools need the same lookup |

The split is the better choice when more tools need the lookup, such as maintenance records. NER can improve either design.

## Links

| Item | GitHub link |
| --- | --- |
| Code | [https://github.com/quanhtn/metro-operations-assistant](https://github.com/quanhtn/metro-operations-assistant) |
| Mock dataset | [https://github.com/quanhtn/metro-operations-assistant/tree/main/data](https://github.com/quanhtn/metro-operations-assistant/tree/main/data) |
| Postman collection | [https://github.com/quanhtn/metro-operations-assistant/blob/main/docs/postman_collection.json](https://github.com/quanhtn/metro-operations-assistant/blob/main/docs/postman_collection.json) |
