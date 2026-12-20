"""Compare a first-crossing gate with the existing continuation gate."""
import csv
import json
from pathlib import Path
import numpy as np

root = Path(__file__).resolve().parents[1]
out = root / "results/mlp_baseline"
attempts = json.loads((root/"results/all_attempts.json").read_text())
with (out/"predictions.csv").open(encoding="utf-8-sig") as f:
    predictions = list(csv.DictReader(f))
with (out/"impact_gate_comparison.csv").open(encoding="utf-8-sig") as f:
    rows = list(csv.DictReader(f))
for row in rows:
    name = row["video"]
    record = attempts[name]
    a,b = int(row["start"]),int(row["end_exclusive"])
    hits = {int(p["frame"]) for p in predictions if p["video"]==name and p["prediction"]=="downswing"}
    with np.load(root/f"data/processed/{name}/landmarks.npz") as data:
        pts = data["image_landmarks"]
        hand = pts[:,[15,16],:2].mean(axis=1)
        hip = pts[:,[23,24],:2].mean(axis=1)
        shoulder = pts[:,[11,12],:2].mean(axis=1)
        xy = (hand-hip)/(hip[:,1]-shoulder[:,1])[:,None]
        xy[:,0] *= float(data["upright_width"])/float(data["upright_height"])
    lo,hi=record["calibration"]
    xy -= np.nanmedian(xy[lo:hi],axis=0)
    row["first_cross_only"]=0
    row["first_cross_frame"]=""
    for attempt in record["attempts"]:
        for i in range(attempt["down"]+1,attempt["decision"]+1):
            if xy[i-1,0]<0<=xy[i,0] and abs(xy[i,1])<0.4:
                evidence=hits.intersection(range(attempt["down"],i))
                if evidence:
                    if any(a<=j<b for j in evidence):
                        row["first_cross_only"]=1
                        row["first_cross_frame"]=i
                    break
with (out/"crossing_ablation.csv").open("w",encoding="utf-8-sig",newline="") as f:
    w=csv.DictWriter(f,fieldnames=rows[0].keys())
    w.writeheader()
    w.writerows(rows)
for kind in ("needs_review","downswing"):
    group=[r for r in rows if r["reference"]==kind]
    print(kind, len(group),[sum(int(r[k]) for r in group) for k in ("before","first_cross_only","after")])
