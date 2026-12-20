"""Continuous two-clip replay at original frame order; labels are for scoring only."""
from pathlib import Path
import csv
import json
import os
import sys
import cv2
import numpy as np
import torch
from evaluate_attempts import detect

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT/'results/continuous_pair'
OUT.mkdir(exist_ok=True)
os.chdir(ROOT)
sys.path.insert(0,str(ROOT/'results/mlp_short10/scripts'))
from p3_train_mlp import ActionMLP

clips=['IMG_2532','IMG_2535']
names=['non_practice','address','backswing','downswing','followthrough','finish']
image,world,reference,lengths=[],[],[],[]
for clip in clips:
    with np.load(ROOT/f'data/processed/{clip}/landmarks.npz') as d:
        image.append(d['image_landmarks'])
        world.append(d['world_landmarks'])
        lengths.append(len(image[-1]))
        aspect=float(d['upright_width'])/float(d['upright_height'])
    draft=json.loads((ROOT/f'data/annotations/{clip}_draft.json').read_text(encoding='utf8'))
    for row in draft['segments']:
        reference.extend([row['label']]*(row['end_frame_exclusive']-row['start_frame']))
points=np.concatenate(image)
coords=np.concatenate(world).reshape(-1,99)
n=len(coords)
model=ActionMLP(num_classes=6)
model.load_state_dict(torch.load(ROOT/'results/mlp_short10/checkpoints/best_mlp.pth',map_location='cpu'))
model.eval()
valid=[i for i in range(9,n) if np.isfinite(coords[i-9:i+1]).all()]
pred=np.full(n,-1)
with torch.no_grad():
    pred[valid]=model(torch.tensor(np.stack([coords[i-9:i+1] for i in valid]),dtype=torch.float32)).argmax(1).numpy()
def replay(rearm, refresh=False):
    cursor=0
    events=[]
    while cursor+15<=n:
        # Fifteen consecutive address predictions with stationary, joined hands.
        for end in range(cursor+15,n+1):
            a=end-15
            if not np.all(pred[a:end]==1):
                continue
            p=points[a:end,:,:2].copy()
            p[:,:,0]*=aspect
            hip=p[:,[23,24]].mean(1)
            torso=hip[:,1]-p[:,[11,12],1].mean(1)
            hand=(p[:,[15,16]].mean(1)-hip)/torso[:,None]
            gap=np.linalg.norm(p[:,15]-p[:,16],axis=1)/torso
            if np.all(np.isfinite(hand)) and np.median(gap)<.5 and np.ptp(hand,axis=0).max()<.22:
                break
        else:
            break
        events.append((end-1,'armed'))
        # detect runs a forward state machine from end, retaining prior candidates.
        attempts=detect(dict(image_landmarks=points,upright_width=720,upright_height=1280,fps=30),a,end,address_predictions=pred if refresh else None)
        for attempt in attempts:
            decision=attempt['decision']
            if attempt['result']=='reset':
                events.append((decision,'returned'))
                continue
            evidence=pred[attempt['down']:attempt['cross']]
            events.append((decision,'counted' if np.any(evidence==3) else 'geometry_only'))
            cursor=decision+1
            break
        else:
            break
        if not rearm:
            break
    return events

old=replay(False)
initial=replay(True)
new=replay(True, refresh=True)
print("initial",initial)
print('once',old,'continuous',new,flush=True)
states=dict(new)
count=0
status='waiting for address'
trace=[]
for i in range(n):
    event=states.get(i,'')
    if event=='counted':
        count+=1
    if event:
        status={'armed':'ready','counted':'waiting for address','geometry_only':'waiting for address','returned':'ready after rehearsal'}[event]
    trace.append((i,round(i/30,3),reference[i],names[pred[i]] if pred[i]>=0 else 'no prediction',event,status,count))
with (OUT/'timeline.csv').open('w',encoding='utf-8-sig',newline='') as f:
    w=csv.writer(f);w.writerow(['frame','seconds','draft','MLP','event','state','count']);w.writerows(trace)
(OUT/'events.json').write_text(json.dumps(dict(clips=clips,join_frame=lengths[0],once=old,initial_rearm=initial,continuous=new),indent=2))
print('counts by reference',[(f,reference[f]) for f,e in new if e=='counted'])
if not all((ROOT/'data/processed'/clip/'upright.mp4').is_file() for clip in clips):
    print('Keypoint replay finished. Source videos optional for rendering.')
    sys.exit(0)
dest='results/continuous_pair/IMG_2532_2535_review.mp4'
writer=cv2.VideoWriter(dest,cv2.CAP_MSMF,cv2.VideoWriter_fourcc(*'H264'),30,(432,900))
assert writer.isOpened()
i=0
for clip,length in zip(clips,lengths):
    cap=cv2.VideoCapture(str(ROOT/f'data/processed/{clip}/upright.mp4'))
    for local in range(length):
        ok,b=cap.read();assert ok
        _,t,ref,label,event,state,total=trace[i]
        canvas=np.zeros((900,432,3),np.uint8)
        canvas[132:]=cv2.resize(b,(432,768))
        for j,line in enumerate([f'{clip} | {t:.2f}s | count {total}',f'Draft: {ref}',f'MLP: {label}',f'Counter: {state}']):
            cv2.putText(canvas,line,(8,25+30*j),0,.64,(245,245,245),1,cv2.LINE_AA)
        writer.write(canvas);i+=1
    cap.release()
writer.release()
cap=cv2.VideoCapture(str(ROOT/dest));assert int(cap.get(7))==n;cap.release()
