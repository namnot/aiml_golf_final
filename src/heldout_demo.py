"""Held-out 90 s test. Human reference windows were selected from the raw clip."""
from pathlib import Path
import argparse,csv,json
import cv2
import numpy as np
from PIL import Image
from demo import infer,events,NAMES,draw_pose
from validation_demo import label, KR, save_frame

ROOT=Path(__file__).resolve().parents[1]
# A second review of source frames provided sparse, unambiguous reference intervals.
# These are evaluation labels only. They are never read by infer() or events().
REFERENCES=[(78,129,"address"),(170,199,"backswing"),(209,221,"downswing"),
            (227,233,"followthrough"),(245,260,"finish"),(573,579,"downswing"),
            (587,593,"followthrough"),(610,645,"finish"),(1215,1440,"non_practice")]
# Windows contain a distinct completed swing seen in the original; count at most one each.
SWINGS=[(5,10),(16,22),(30,37),(56,62),(83,90)]

def main():
    p=argparse.ArgumentParser()
    p.add_argument("--out",type=Path,default=ROOT/"heldout_demo.mp4")
    p.add_argument("--video",type=Path)
    p.add_argument("--captures",type=Path)
    args=p.parse_args()
    if args.captures:args.captures.mkdir(parents=True,exist_ok=True)
    data=dict(np.load(ROOT/"data/heldout/IMG_2526_first90.npz"))
    scores=infer(data);pred=np.where(np.isfinite(scores).all(1),scores.argmax(1),-1)
    ev=events(data,pred);fps=float(data["fps"])
    counted=[i for i,v in ev.items() if v=="swing confirmed"]
    matched=sum(any(a<=f/fps<b for f in counted) for a,b in SWINGS)
    refs={i:n for a,b,n in REFERENCES for i in range(a,b+1)}
    valid=[i for i in refs if pred[i]>=0]
    bad=[i for i in valid if NAMES[pred[i]]!=refs[i]]
    # Prefer a verified downswing error. Show an actual error if another stage failed instead.
    error=next((i for i in bad if refs[i]=="downswing"),bad[0] if bad else None)
    result=dict(source="IMG_2526.MOV",fps=fps,frames=len(pred),reference_count=len(SWINGS),
                count=len(counted),matched=matched,missed=len(SWINGS)-matched,extra=len(counted)-matched,
                counted_frames=counted,reference_windows_seconds=SWINGS,events=ev,
                labelled_samples=len(refs),scored_samples=len(valid),correct_samples=len(valid)-len(bad),
                example_error=None if error is None else dict(frame=error,seconds=error/fps,reference=refs[error],
                    prediction=NAMES[pred[error]],p_downswing=float(scores[error,3])),
                classes_predicted=[NAMES[k] for k in sorted(set(pred)-{-1})])
    args.out.with_suffix(".json").write_text(json.dumps(result,ensure_ascii=False,indent=2),encoding="utf8")
    print(json.dumps(result,ensure_ascii=True),flush=True)
    footage=cv2.VideoCapture(str(args.video)) if args.video else None
    if footage and not footage.isOpened():raise ValueError(args.video)
    writer=cv2.VideoWriter(str(args.out),cv2.CAP_MSMF,cv2.VideoWriter_fourcc(*"H264"),30,(960,640))
    if not writer.isOpened():writer=cv2.VideoWriter(str(args.out),cv2.VideoWriter_fourcc(*"mp4v"),30,(960,640))
    if not writer.isOpened():raise RuntimeError("Video encoder not available")
    count=0;last_event="준비 대기";last=-30
    with args.out.with_suffix(".csv").open("w",encoding="utf-8-sig",newline="") as f:
        w=csv.writer(f);w.writerow(["frame","seconds","prediction","p_downswing","reference_sample","event","count"])
        for i,k in enumerate(pred):
            if footage is not None:
                ok,pic=footage.read()
                if not ok:raise ValueError(i)
                pic=cv2.resize(pic,(360,640))
            else:pic=draw_pose(data["image_landmarks"][i])
            if i in ev:
                last=i;last_event={"ready":"준비 위치 확인","returned to address":"예비동작 · 준비로 복귀",
                                  "swing confirmed":"스윙 1회 확정","geometry only":"손 통과 · MLP 후보 없음"}[ev[i]]
                if ev[i]=="swing confirmed":count+=1
            ref=refs.get(i);name=NAMES[k] if k>=0 else None
            prob=float(scores[i,3]) if k>=0 else None
            w.writerow([i,round(i/fps,3),name,prob,ref,ev.get(i,""),count])
            im=Image.new("RGB",(960,640),"#F7F8F4");im.paste(Image.fromarray(cv2.cvtColor(pic,cv2.COLOR_BGR2RGB)))
            label(im,(387,18),"빈스윙 연습 기록",32)
            label(im,(387,79),f"독립 영상  IMG_2526    {i/fps:.2f}초",20)
            label(im,(387,144),"현재 동작 예측",18);label(im,(387,177),KR.get(name,"입력 대기"),32)
            label(im,(387,255),"다운스윙 확률    "+(f"{prob:.1%}" if prob is not None else "—"),24)
            label(im,(387,324),"원본 확인 구간   "+KR.get(ref,"—"),22)
            state=last_event if i-last<=23 else ("다운스윙 후보" if name=="downswing" else "동작 관찰 중")
            label(im,(387,399),state,24,"#237467");label(im,(387,458),f"누적 확정   {count}회",32)
            if i==error:label(im,(387,553),"라벨과 예측 불일치  ·  2초 정지",22,"#A44E33")
            if args.captures and (i==error or i in counted[:1] or i==2699):im.save(args.captures/f"test_{i}.png")
            for _ in range(60 if i==error else 1):save_frame(writer,im)
    writer.release()
    if footage:footage.release()

if __name__=="__main__":main()
