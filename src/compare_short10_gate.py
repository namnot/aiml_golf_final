"""Gate saved MLP candidates by the existing wrist rule, then score attempts."""
import csv
import json
from pathlib import Path

root = Path(__file__).resolve().parents[1]
out = root / "results/mlp_short10"
rules = json.loads((root / "results/all_attempts.json").read_text(encoding="utf8"))

def read_rows(name):
    with (out / name).open(encoding="utf-8-sig", newline="") as stream:
        return list(csv.DictReader(stream))

hits = {}
for prediction in read_rows("predictions.csv"):
    if prediction["prediction"] == "downswing":
        hits.setdefault(prediction["video"], set()).add(int(prediction["frame"]))

# Confirm at the decision frame only. The evidence must predate the crossing
# and belong to the same descending attempt. Reset discards its candidates.
confirmed = {}
for clip, record in rules.items():
    for attempt in record["attempts"]:
        if attempt["result"] == "impact":
            evidence = sorted(hits.get(clip,set()).intersection(range(attempt["down"],attempt["cross"])))
            if evidence:
                confirmed.setdefault(clip,[]).append((evidence,attempt))

rows = []
for event in read_rows("events.csv"):
    clip = event["video"]
    interval = range(int(event["start"]),int(event["end_exclusive"]))
    raw = sorted(hits.get(clip,set()).intersection(interval))
    assert len(raw) == int(event["downswing_frames"])
    matches = [(frames,a) for frames,a in confirmed.get(clip,[]) if set(frames).intersection(interval)]
    assert len(matches)<=1
    decision = matches[0][1]["decision"] if matches else None
    rows.append(dict(video=clip,reference=event["reference"],start=interval.start,end_exclusive=interval.stop,
                     before=int(bool(raw)),after=int(bool(matches)),first_mlp_frame=raw[0] if raw else '',
                     confirmed_frame=decision if matches else '',delay_seconds=round((decision-raw[0])/rules[clip]["fps"],3) if matches else ''))
with (out/"impact_gate_comparison.csv").open("w",encoding="utf-8-sig",newline="") as stream:
    writer=csv.DictWriter(stream,fieldnames=rows[0].keys())
    writer.writeheader()
    writer.writerows(rows)
for row in rows:
    print(row['video'],row['reference'],row['before'],row['after'],row['delay_seconds'])


