"""Render saved 3D pose coordinates with the trained six-stage classifier."""
import argparse
import csv
import json
import sys
from pathlib import Path

import cv2
import numpy as np
import torch

from evaluate_attempts import detect

ROOT = Path(__file__).resolve().parents[1]
MODEL = ROOT / "results/mlp_short10"
sys.path.insert(0, str(MODEL / "scripts"))
from p3_train_mlp import ActionMLP

NAMES = ["non_practice","address","backswing","downswing","followthrough","finish"]
BONES = [(11,12),(11,23),(12,24),(23,24),(11,13),(13,15),(12,14),(14,16),
         (23,25),(25,27),(24,26),(26,28),(27,31),(28,32),(0,7),(0,8)]

def infer(data):
    xyz = data["world_landmarks"].reshape(-1,99).astype("float32")
    ok = [f for f in range(9,len(xyz)) if np.isfinite(xyz[f-9:f+1]).all()]
    scores = np.full((len(xyz),6),np.nan)
    model = ActionMLP(num_classes=6)
    model.load_state_dict(torch.load(MODEL/"checkpoints/best_mlp.pth",map_location="cpu",weights_only=True))
    model.eval()
    with torch.no_grad():
        for start in range(0,len(ok),256):
            frames = ok[start:start+256]
            windows = np.stack([xyz[f-9:f+1] for f in frames])
            scores[frames] = model(torch.from_numpy(windows)).softmax(1).numpy()
    return scores

def events(data,pred):
    p=data["image_landmarks"][:,:,:2].copy()
    p[:,:,0]*=float(data["upright_width"])/float(data["upright_height"])
    hip=p[:,[23,24]].mean(1)
    torso=hip[:,1]-p[:,[11,12],1].mean(1)
    with np.errstate(invalid="ignore",divide="ignore"):
        hand=(p[:,[15,16]].mean(1)-hip)/torso[:,None]
        gap=np.linalg.norm(p[:,15]-p[:,16],axis=1)/torso
    cursor=0
    result={}
    while cursor+15<=len(p):
        for end in range(cursor+15,len(p)+1):
            sl=slice(end-15,end)
            if (np.all(pred[sl]==1) and np.isfinite(hand[sl]).all() and
                np.median(gap[sl])<.5 and np.ptp(hand[sl],axis=0).max()<.22):
                break
        else:break
        result[end-1]="ready"
        attempts=detect(data,end-15,end,address_predictions=pred)
        for a in attempts:
            if a["result"]=="reset":
                result[a["decision"]]="returned to address"
                continue
            counted=np.any(pred[a["down"]:a["cross"]]==3)
            result[a["decision"]]="swing confirmed" if counted else "geometry only"
            cursor=a["decision"]+1
            break
        else:break
    return result

def draw_pose(points,w=360,h=640):
    a=np.full((h,w,3),239,np.uint8)
    for i,j in BONES:
        v=points[[i,j],:2]*[w,h]
        if np.isfinite(v).all():
            p,q=v.astype(int);cv2.line(a,tuple(p),tuple(q),(105,87,43),3,cv2.LINE_AA)
    return a

def main():
    arg=argparse.ArgumentParser()
    arg.add_argument("--clip",default="IMG_2535")
    arg.add_argument("--out",type=Path,default=ROOT/"demo.mp4")
    args=arg.parse_args()
    folder=ROOT/"data/processed"/args.clip
    data=dict(np.load(folder/"landmarks.npz"))
    scores=infer(data);pred=np.where(np.isfinite(scores).all(1),scores.argmax(1),-1)
    states=events(data,pred)
    cap=cv2.VideoCapture(str(folder/"upright.mp4")) if (folder/"upright.mp4").exists() else None
    fps=float(data["fps"]);writer=cv2.VideoWriter(str(args.out),cv2.VideoWriter_fourcc(*"mp4v"),fps,(820,640))
    if not writer.isOpened():raise RuntimeError("Cannot write MP4")
    path=ROOT/f"data/annotations/{args.clip}_draft.json"
    labels={}
    if path.exists():
        for seg in json.loads(path.read_text(encoding="utf8"))["segments"]:
            labels.update(dict.fromkeys(range(seg["start_frame"],seg["end_frame_exclusive"]),seg["label"]))
    count=0;state="waiting for address"
    with args.out.with_suffix(".csv").open("w",newline="",encoding="utf-8") as file:
        csvout=csv.writer(file);csvout.writerow(["frame","seconds","prediction","p_downswing","reference_draft","event","count"])
        for f,k in enumerate(pred):
            if cap:
                ok,a=cap.read()
                if not ok:raise ValueError("Source frames shorter than landmarks")
                a=cv2.resize(a,(360,640))
            else:a=draw_pose(data["image_landmarks"][f])
            if f in states:
                state=states[f];count+=int(state=="swing confirmed")
            label=NAMES[k] if k>=0 else "pending"
            prob=float(scores[f,3])
            side=np.full((640,460,3),248,np.uint8)
            lines=[args.clip, f"{f/fps:.2f} s", "PREDICTED STAGE",label,
                   f"P(downswing) {prob:.1%}" if k>=0 else "P(downswing) --",
                   "REFERENCE (draft)",labels.get(f,"unlabelled"),state,f"Confirmed swings: {count}"]
            for j,line in enumerate(lines):
                cv2.putText(side,line,(20,50+j*62),0,.72,(52,68,67),2,cv2.LINE_AA)
            writer.write(np.hstack([a,side]))
            csvout.writerow([f,round(f/fps,4),label,round(prob,4),labels.get(f,""),states.get(f,""),count])
    writer.release()
    if cap:cap.release()
    print(args.out,len(pred),"frames",count,"swings")

if __name__=="__main__":main()

