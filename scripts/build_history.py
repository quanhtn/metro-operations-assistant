"""Summarise Toronto subway delay records into one short history document per cause.

Usage: python scripts/build_history.py
Reads  data/raw/toronto-subway-delay.zip (Kaggle: jsun13/toronto-subway-delay-data)
Writes data/history.jsonl
"""

import csv
import io
import json
import statistics
import zipfile
from collections import defaultdict
from datetime import datetime
from pathlib import Path

DATA = Path(__file__).resolve().parent.parent / "data"
DELAYS = "Toronto-Subway-Delay-Jan-2014-Jun-2021.csv"
SOURCE = "Toronto Transit Commission subway delay data, January 2014 to June 2021"

# Cause code -> plain-language title. Vague and staffing-only causes are left out.
CAUSES = {
    "EUDO": "Train door faults: faulty equipment",
    "MUDD": "Train door faults: debris in the door",
    "MUD": "Train door faults: caused by passengers",
    "TUDOE": "Train doors opened in error",
    "PUOPO": "Train door monitoring faults",
    "PUSI": "Signal or related component failure",
    "PUSTC": "Track circuit problems (train detection)",
    "PUSTS": "Signal train stop faults",
    "PUSIS": "Weather-related signal and track problems",
    "PUSNT": "Signal problems where no fault was found",
    "PUSSW": "Track switch (points) failure",
    "PUTIJ": "Insulated rail joint problems",
    "PUTWZ": "Track work zone problems",
    "PUTDN": "Debris at track level",
    "PUTIS": "Ice and snow problems",
    "SUUT": "Unauthorised person at track level",
    "MUPLB": "Fire or smoke",
    "MUPAA": "Passenger assistance alarm, no trouble found",
    "SUEAS": "Emergency alarm station activated",
    "MUI": "Ill or injured passenger on a train, taken to hospital",
    "MUIS": "Ill or injured passenger in a station, taken to hospital",
    "SUDP": "Disorderly passenger",
    "SUSP": "Suspicious package",
    "EUBK": "Train brake faults",
    "EUPI": "Train propulsion (motor) faults",
    "EUAC": "Train air conditioning faults",
    "EUCA": "Train compressed air faults",
    "EULV": "Train low-voltage power faults",
    "PUSRA": "Radio system faults",
    "TUOS": "Train overshot the platform",
}


def is_peak(row: dict) -> bool:
    """Weekday 07:00-08:59 or 16:00-18:59."""
    moment = datetime.strptime(f"{row['Date']} {row['Time']}", "%Y/%m/%d %H:%M")
    return moment.weekday() < 5 and moment.hour in (7, 8, 16, 17, 18)


def minutes(value: float) -> str:
    return f"{value:g} minute" + ("" if value == 1 else "s")


def summarise(code: str, title: str, rows: list[dict]) -> dict:
    delays = sorted(int(float(r["Min Delay"])) for r in rows if float(r["Min Delay"]) > 0)
    median = statistics.median(delays)
    p90 = statistics.quantiles(delays, n=10, method="inclusive")[8]
    peak = round(100 * sum(map(is_peak, rows)) / len(rows))
    content = (
        f"{title}. Toronto subway history, January 2014 to June 2021. "
        f"{len(rows):,} records, of which {len(delays):,} delayed trains. "
        f"When trains were delayed, the typical delay was {minutes(median)} and "
        f"the worst 10% were {minutes(round(p90))} or longer. "
        f"{peak}% of records were in weekday peak hours. "
        "This is background from another metro, not this metro's own record."
    )
    return {
        "doc_id": f"HIST-{code}",
        "title": f"{title} (Toronto history)",
        "content": content,
        "records": len(rows),
        "records_with_delay": len(delays),
        "median_delay_minutes": median,
        "p90_delay_minutes": round(p90),
        "peak_share_percent": peak,
        "source": SOURCE,
    }


def main() -> None:
    by_code = defaultdict(list)
    with zipfile.ZipFile(DATA / "raw" / "toronto-subway-delay.zip") as archive:
        text = io.TextIOWrapper(archive.open(DELAYS), encoding="utf-8-sig")
        for row in csv.DictReader(text):
            by_code[row["Code"].strip()].append(row)

    documents = [summarise(code, title, by_code[code]) for code, title in CAUSES.items()]
    with open(DATA / "history.jsonl", "w", encoding="utf-8", newline="\n") as out:
        for document in documents:
            out.write(json.dumps(document, ensure_ascii=False) + "\n")
    print(f"Wrote {len(documents)} history documents")


if __name__ == "__main__":
    main()
