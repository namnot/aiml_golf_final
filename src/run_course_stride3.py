"""Run the supplied course MLP on trailing windows of 3D world coordinates."""
import csv
import json
import sys
from pathlib import Path
import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "results/mlp_stride3"
sys.path.insert(0, str(OUT / "scripts"))
import p3_train_mlp as teacher

classes = ["non_practice","address","backswing","downswing","followthrough","finish"]
validation = {"IMG_2532","IMG_2533","IMG_2535","IMG_2537"}
train_x, train_y, val_x, val_y = [], [], [], []
clips = {}
for clip_number in range(2528, 2539):
    path = ROOT / "data/annotations" / f"IMG_{clip_number}_draft.json"
    doc = json.loads(path.read_text(encoding="utf8"))
    name = Path(doc["video"]).stem
    with np.load(ROOT/f"data/processed/{name}/landmarks.npz") as data:
        coords = data["world_landmarks"].astype(np.float32).reshape(-1,99)
        fps = float(data["fps"])
    labels = np.full(len(coords), -1)
    for row in doc["segments"]:
        if row["label"] in classes:
            labels[row["start_frame"]:row["end_frame_exclusive"]] = classes.index(row["label"])
    valid = [i for i in range(29,len(coords)) if np.isfinite(coords[i-29:i+1]).all()]
    X, y = (val_x,val_y) if name in validation else (train_x,train_y)
    for i in valid:
        if (i-29)%(15 if name in validation else 3)==0 and labels[i]>=0:
            X.append(coords[i-29:i+1])
            y.append(labels[i])
    if name in validation:
        clips[name] = (coords,valid,labels,doc,fps)
assert set(train_y)==set(range(6))
teacher.DATA_DIR.mkdir(parents=True,exist_ok=True)
for key,arr in dict(X_train=train_x,y_train=train_y,X_val=val_x,y_val=val_y).items():
    np.save(teacher.DATA_DIR/(key+".npy"),np.asarray(arr))
torch.set_num_threads(2)
teacher.main()
model = teacher.ActionMLP(num_classes=6)
model.load_state_dict(torch.load(teacher.MODEL_DIR/"best_mlp.pth",map_location="cpu"))
model.eval()
events=[]
details=[]
cm=np.zeros((6,6),int)
for name,(coords,valid,labels,doc,fps) in clips.items():
    with torch.no_grad():
        scores=model(torch.from_numpy(np.stack([coords[i-29:i+1] for i in valid]))).softmax(1)
    preds=np.full(len(coords),-1)
    preds[valid]=scores.argmax(1).numpy()
    for j,i in enumerate(valid):
        if labels[i]>=0:
            cm[labels[i],preds[i]]+=1
        details.append([name,i,round(i/fps,4),classes[labels[i]] if labels[i]>=0 else "needs_review",classes[preds[i]],round(float(scores[j,3]),4)])
    for row in doc["segments"]:
        if row["label"] not in ("needs_review","downswing"):continue
        a,b=row["start_frame"],row["end_frame_exclusive"]
        hits=np.flatnonzero(preds[a:b]==3)+a
        events.append([name,row["label"],a,b,int((preds[a:b]>=0).sum()),len(hits),round(hits[0]/fps,3) if len(hits) else ""])
for file,header,rows in [('events',['video','reference','start','end_exclusive','valid_frames','downswing_frames','first_hit_seconds'],events),('predictions',['video','frame','seconds','annotation','prediction','downswing_probability'],details),('confusion',['reference/prediction',*classes],[[c,*r] for c,r in zip(classes,cm)])]:
    with (OUT/(file+'.csv')).open('w',encoding='utf-8-sig',newline='') as f:
        w=csv.writer(f);w.writerow(header);w.writerows(rows)
print('TRAIN CLASS COUNTS',np.bincount(train_y),'VALIDATION',np.bincount(val_y))
print('FRAME ACCURACY',cm.trace(),cm.sum(),'DOWNSWING ROW',cm[3])
for row in events:print(*row)

