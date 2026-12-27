# Metro Operations Assistant

An agent harness for an operations assistant. An operator describes a problem, the agent checks equipment status and
procedures, and it drafts an incident. **Nothing is created until the operator approves the draft.**

This project uses synthetic data for demonstration, except for the summary of past delays, which comes from public
Toronto subway records.

![System overview](docs/images/system-map.svg)

- **Design document:** [docs/DESIGN.md](docs/DESIGN.md) ([PDF](docs/DESIGN.pdf))
- **Postman collection:** [docs/postman_collection.json](docs/postman_collection.json)
- **Dataset:** [data/README.md](data/README.md)

## Set up

You need Python 3.13 and [Ollama](https://ollama.com/download). Qwen3 8B needs about 8 GB of GPU memory to run at the
speeds in the design document; on a CPU it is much slower and may reach the 3-minute limit.

```bash
ollama pull qwen3:8b
ollama pull qwen3-embedding:0.6b

python -m venv .venv
.venv\Scripts\activate          # Windows
source .venv/bin/activate       # macOS or Linux
pip install -r requirements.txt
```

No settings are required. To change one, copy `.env.example` to `.env`.

## Run

```bash
python -m src serve
```

Open <http://127.0.0.1:8000> for the web page or <http://127.0.0.1:8000/docs> for the API. The log says
`chat model ready` once the model is loaded, which can take a minute. The first search also downloads a 20 MB reranker.

From a second terminal:

```bash
python -m src ask "Platform doors at Station 5 aren't closing properly"
```

Things to try:

| Request | What it shows |
| --- | --- |
| Platform doors at Station 5 aren't closing properly | Fault, procedure, draft, approval |
| Are the platform doors at Station 6 working? | Healthy equipment, so no incident |
| Check the train power supply on Line 2 | The first status call fails and the retry works |
| Is the signalling on Line 1 healthy? | Always times out, so the status is reported as unknown |
| Check the platform doors at Station 9 | The station does not exist, so the agent asks |

## Test

```bash
python -m pytest
```

The tests use a scripted model, so they need neither Ollama nor a GPU and take about 20 seconds.

To score the real model and the search (needs Ollama):

```bash
python -m scripts.evaluate_agent            # 15 requests, about 2 minutes
python -m scripts.evaluate_agent --unseen   # 9 more requests
python -m scripts.evaluate_search
```

## Code

| File | Job |
| --- | --- |
| `src/harness.py` | Runs, sessions, approvals, limits, recovery and traces |
| `src/agent.py` | Prompt, LangChain middleware and the checks on every model reply |
| `src/tools.py` | The three mock tools, with validated inputs and outputs |
| `src/search.py` | BM25 and embeddings, merged and reranked |
| `src/db.py` | SQLite tables and dataset loading |
| `src/api.py`, `__main__.py`, `static/` | API, command line and web page |
| `tests/test_harness.py` | Success, tool failure, approval, limits, malformed replies and restarts |
