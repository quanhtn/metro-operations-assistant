---
pretty_name: Metro Operations Assistant mock data
language: [en]
license: other
license_name: mixed-see-card
size_categories: [n<1K]
tags: [agents, tool-use, operations, synthetic]
configs:
  - config_name: services
    data_files: services.json
  - config_name: history
    data_files: history.jsonl
  - config_name: objectives
    data_files: eval/objectives.jsonl
  - config_name: objectives_unseen
    data_files: eval/objectives_unseen.jsonl
  - config_name: search_queries
    data_files: eval/search_queries.jsonl
  - config_name: service_phrases
    data_files: eval/service_phrases.jsonl
---

# Metro Operations Assistant mock data

Data for an agent that helps metro control-centre staff check equipment, find procedures and draft incidents.
**The metro, its equipment and its procedures are fictional. Do not use them for real operations.**

| File | Rows | What it is | Origin |
| --- | --- | --- | --- |
| `services.json` | 15 | Equipment status. `mock_behaviour` makes some calls time out, fail once or return bad data | Synthetic |
| `procedures.md` | 20 | Fault procedures with severity rules, one per `## ID \| Title` section | Synthetic |
| `history.jsonl` | 30 | Delay statistics per fault type | Real, summarised from [Toronto Subway Delay Data on Kaggle](https://www.kaggle.com/datasets/jsun13/toronto-subway-delay-data) |
| `eval/objectives.jsonl` | 15 | Operator requests with the expected outcome, used while writing the prompt | Synthetic |
| `eval/objectives_unseen.jsonl` | 9 | More requests; the first 8 were not used while improving the agent | Synthetic |
| `eval/search_queries.jsonl` | 33 | Queries with the document that should be found | Synthetic |
| `eval/service_phrases.jsonl` | 18 | Ways to name equipment, with the expected match | Synthetic |

## Source and licence of the history file

`history.jsonl` summarises 143,917 Toronto Transit Commission subway delay records from January 2014 to June 2021,
taken from [this Kaggle copy](https://www.kaggle.com/datasets/jsun13/toronto-subway-delay-data) and originally
published by the City of Toronto. "Typical delay" is the median of the records that delayed a train.

Contains information licensed under the Open Government Licence – Toronto. The Kaggle copy is listed under the Open
Database licence. Keep this attribution if you reuse the file. The synthetic files were written for this project.
