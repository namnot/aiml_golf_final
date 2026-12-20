"""Render the four validation clips and a time-aligned rehearsal/swing comparison."""
from pathlib import Path
from functools import lru_cache
import argparse,csv,json
import cv2
import numpy as np
from PIL import Image,ImageDraw,ImageFont
from demo import draw_pose, NAMES

ROOT=Path(__file__).resolve().parents[1]
KR=dict(zip(NAMES+["needs_review"],["비연습","준비자세","백스윙","다운스윙","팔로스루","피니시","예비동작 · 단계 보류"]))
def csvrows(path):
    with path.open(encoding="utf-8-sig") as f:return list(csv.DictReader(f))

@lru_cache(20)
def font(size):
    try:return ImageFont.truetype("malgun.ttf",size)
    except OSError:raise RuntimeError("Install Malgun Gothic to render the Korean captions.")
def label(canvas,xy,text,size,color="#304648"):
    ImageDraw.Draw(canvas).text(xy,text,font=font(size),fill=color)
def save_frame(out,image):
    out.write(cv2.cvtColor(np.asarray(image),cv2.COLOR_RGB2BGR))
def main():
    ps=argparse.ArgumentParser()
    ps.add_argument("--source",type=Path,default=ROOT/"data/processed")
    ps.add_argument("--out",type=Path,default=ROOT/"validation_demo.mp4")
    ps.add_argument("--captures",type=Path)
    args=ps.parse_args()
    out=cv2.VideoWriter(str(args.out),cv2.CAP_MSMF,cv2.VideoWriter_fourcc(*"H264"),30,(960,640))
    if not out.isOpened():out=cv2.VideoWriter(str(args.out),cv2.VideoWriter_fourcc(*"mp4v"),30,(960,640))
    if not out.isOpened():raise RuntimeError("Video writer unavailable")
    records=csvrows(ROOT/"results/mlp_short10/predictions.csv")
    gates=csvrows(ROOT/"results/mlp_short10/impact_gate_comparison.csv")
    rules=json.loads((ROOT/"results/all_attempts.json").read_text())
    stored={}
    if args.captures:args.captures.mkdir(parents=True,exist_ok=True)
    for clip in ["IMG_2532","IMG_2533","IMG_2535","IMG_2537"]:
        predictions={int(v["frame"]):v for v in records if v["video"]==clip}
        decisions={int(v["confirmed_frame"]) for v in gates if v["video"]==clip and v["confirmed_frame"]}
        resets={a["decision"] for a in rules[clip]["attempts"] if a["result"]=="reset"}
        data=np.load(ROOT/f"data/processed/{clip}/landmarks.npz")
        footage=args.source/clip/"upright.mp4"
        cap=cv2.VideoCapture(str(footage)) if footage.exists() else None
        count=0;status="다음 스윙 대기";last=-100
        for f,points in enumerate(data["image_landmarks"]):
            if cap:
                ok,a=cap.read()
                if not ok:raise RuntimeError(f"Missing frame {clip} {f}")
                a=cv2.resize(a,(360,640))
            else:a=draw_pose(points)
            a=Image.fromarray(cv2.cvtColor(a,cv2.COLOR_BGR2RGB))
            v=predictions.get(f,{})
            pr=v.get("prediction");prob=v.get("downswing_probability")
            if f in decisions:count+=1;status="스윙 확정";last=f
            elif f in resets:status="준비자세로 복귀";last=f
            elif f-last>22:status="다운스윙 후보" if pr=="downswing" and not count else ("스윙 기록 완료" if count else "다음 스윙 대기")
            im=Image.new("RGB",(960,640),"#F7F8F4");im.paste(a)
            label(im,(385,26),"빈스윙 연습 기록",31)
            label(im,(385,87),f"검증 영상  ·  {clip}   /   {f/float(data['fps']):.2f}초",20)
            label(im,(385,158),"현재 예측",19);label(im,(385,190),KR.get(pr,"입력 대기"),32)
            label(im,(385,260),"다운스윙 예측 확률",18)
            label(im,(605,253),f"{float(prob)*100:.1f}%" if prob else "—",26)
            label(im,(385,323),"비교용 구간 라벨  ·  "+KR.get(v.get("annotation"),"미표시"),22)
            label(im,(385,403),status,27,"#28796F")
            label(im,(385,459),f"확정 횟수    {count}회",29)
            fail=clip=="IMG_2535" and f==496
            if fail:label(im,(385,552),"구간 라벨보다 늦은 예측  ·  2초 정지",21,"#9D4E31")
            if clip=="IMG_2535":
                if args.captures and f in [496,498,514]:im.save(args.captures/f"frame{f}.png")
                if 244<=f<=291 or 496<=f<=543:stored[f]=(a,pr,prob,count)
            for _ in range(60 if fail else 1):save_frame(out,im)
        if cap:cap.release()
    # Same number of frames either side of the two crossing points. Slow replay for readability.
    for dt in range(-15,32):
        im=Image.new("RGB",(960,640),"#F7F8F4")
        label(im,(27,12),"같은 준비 위치를 통과한 두 동작",29)
        label(im,(29,60),f"통과 순간을 0초로 정렬   ·   {dt/30:+.2f}초   ·   느린 재생",19)
        for j,(cross,title) in enumerate([(259,"예비동작"),(511,"실제 스윙")]):
            a,pr,prob,count=stored[cross+dt];x=35+j*475
            im.paste(a.resize((220,392)),(x,146))
            label(im,(x,106),title,25)
            label(im,(x+230,201),"모델 예측",17);label(im,(x+230,233),KR.get(pr,"대기"),23)
            label(im,(x+230,306),"다운스윙 확률",17);label(im,(x+230,340),f"{100*float(prob):.1f}%",22)
            label(im,(x+230,422),f"확정 {count}회",27,"#28796F")
        label(im,(31,567),"준비로 돌아온 동작은 0회 유지. 반대편으로 계속 진행한 동작만 1회 기록.",21)
        if args.captures and dt==8:im.save(args.captures/"compare.png")
        for _ in range(5):save_frame(out,im)
    out.release()
if __name__=="__main__":main()
