"""Preserve frames, normalize display orientation, and inspect one-person poses.

This uses an existing pretrained MediaPipe model. It does not train a classifier
or infer action labels. Raw MOV files are never modified.
"""
from pathlib import Path
import argparse,csv,hashlib,json,time,os
import cv2
import mediapipe as mp
import numpy as np

ROOT=Path(__file__).resolve().parents[1]
BONES=sorted(mp.solutions.pose.POSE_CONNECTIONS)
VERSION='golf-pose-inspection-v1'

def sha256(path):
    with path.open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()

def intervals(mask,times,fps):
    edges=np.diff(np.r_[False,mask,False].astype(int))
    return [dict(start_frame=int(a),end_frame_exclusive=int(b),
        start_seconds=round(float(times[a]),4),
        end_seconds=round(float(times[b]) if b<len(times) else float(times[-1]+1/fps),4))
        for a,b in zip(np.flatnonzero(edges==1),np.flatnonzero(edges==-1))]

def video_writer(path,size,fps):
    # Windows' installed Media Foundation encoder produces browser-playable H264.
    w=cv2.VideoWriter(os.path.relpath(path),cv2.CAP_MSMF,cv2.VideoWriter_fourcc(*'H264'),fps,size)
    if not w.isOpened():raise RuntimeError('Cannot open H264 writer: '+str(path))
    return w

def extract(video,model,overwrite=False):
    out=ROOT/'data/processed'/video.stem
    out.mkdir(parents=True,exist_ok=True)
    signature=dict(source_sha256=sha256(video),model_sha256=sha256(model),version=VERSION)
    summary_path=out/'summary.json'
    if summary_path.exists() and not overwrite:
        old=json.loads(summary_path.read_text(encoding='utf8'))
        if all(old.get(k)==v for k,v in signature.items()):
            print('SKIP '+video.name,flush=True);return old
        raise RuntimeError('Existing output differs; use --overwrite intentionally.')
    cap=cv2.VideoCapture(str(video))
    cap.set(cv2.CAP_PROP_ORIENTATION_AUTO,0)
    fps=float(cap.get(cv2.CAP_PROP_FPS))
    rotation=int(cap.get(cv2.CAP_PROP_ORIENTATION_META))%360
    expected=int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    if not cap.isOpened() or fps<=0:raise RuntimeError('Cannot read '+str(video))
    options=mp.tasks.vision.PoseLandmarkerOptions(
        base_options=mp.tasks.BaseOptions(model_asset_buffer=model.read_bytes()),
        running_mode=mp.tasks.vision.RunningMode.VIDEO,num_poses=1,
        min_pose_detection_confidence=.5,min_pose_presence_confidence=.5,
        min_tracking_confidence=.5)
    normalized=overlay=None
    images=[];worlds=[];detected=[];timestamps=[];metric_rows=[]
    last_ms=-1;start=time.monotonic();fallbacks=0
    try:
        with mp.tasks.vision.PoseLandmarker.create_from_options(options) as detector:
            while True:
                ok,frame=cap.read()
                if not ok:break
                i=len(images);sec=float(cap.get(cv2.CAP_PROP_POS_MSEC))/1000
                if not np.isfinite(sec) or (timestamps and sec<=timestamps[-1]):
                    sec=i/fps;fallbacks+=1
                if timestamps and sec<=timestamps[-1]:sec=timestamps[-1]+1/fps
                if rotation==90:frame=cv2.rotate(frame,cv2.ROTATE_90_CLOCKWISE)
                elif rotation==180:frame=cv2.rotate(frame,cv2.ROTATE_180)
                elif rotation==270:frame=cv2.rotate(frame,cv2.ROTATE_90_COUNTERCLOCKWISE)
                source_h,source_w=frame.shape[:2]
                scale=min(720/source_w,1280/source_h,1.)
                width=int(round(source_w*scale/2)*2);height=int(round(source_h*scale/2)*2)
                frame=cv2.resize(frame,(width,height),interpolation=cv2.INTER_AREA)
                if normalized is None:
                    normalized=video_writer(out/'upright.mp4',(width,height),fps)
                    overlay=video_writer(out/'pose_overlay.mp4',(width,height),fps)
                normalized.write(frame)
                ms=max(last_ms+1,round(sec*1000));last_ms=ms
                result=detector.detect_for_video(mp.Image(image_format=mp.ImageFormat.SRGB,
                    data=np.ascontiguousarray(cv2.cvtColor(frame,cv2.COLOR_BGR2RGB))),ms)
                points=np.full((33,5),np.nan,np.float32)
                world=np.full((33,3),np.nan,np.float32)
                found=bool(result.pose_landmarks)
                if found:
                    points[:]=[[p.x,p.y,p.z,p.visibility,p.presence] for p in result.pose_landmarks[0]]
                    world[:]=[[p.x,p.y,p.z] for p in result.pose_world_landmarks[0]]
                    pixels=np.rint(points[:,:2]*[width,height]).astype(int)
                    visible=points[:,3]>=.5
                    for a,b in BONES:
                        if visible[a] and visible[b]:cv2.line(frame,tuple(pixels[a]),tuple(pixels[b]),(150,110,65),3)
                    for j in range(33):
                        if visible[j]:cv2.circle(frame,tuple(pixels[j]),4,(90,150,190),-1)
                torso=bool(found and (points[[11,12,23,24],3]>=.5).all())
                wrists=bool(found and (points[[15,16],3]>=.5).all())
                feet=bool(found and (points[[27,28,31,32],3]>=.5).all())
                inbox=bool(found and ((points[[0,11,12,23,24,27,28],:2]>=0)&
                    (points[[0,11,12,23,24,27,28],:2]<=1)).all())
                cv2.rectangle(frame,(0,0),(width,59),(245,245,245),-1)
                cv2.putText(frame,f'{video.stem}  frame {i}  {sec:.3f}s',(12,23),cv2.FONT_HERSHEY_SIMPLEX,.57,(40,40,40),1,cv2.LINE_AA)
                cv2.putText(frame,f'pose:{int(found)} torso:{int(torso)} wrists:{int(wrists)} feet:{int(feet)}',(12,47),cv2.FONT_HERSHEY_SIMPLEX,.48,(40,40,40),1,cv2.LINE_AA)
                overlay.write(frame)
                images.append(points);worlds.append(world);detected.append(found);timestamps.append(sec)
                metric_rows.append(dict(frame=i,timestamp_seconds=round(sec,6),pose_detected=int(found),
                    torso_visible=int(torso),both_wrists_visible=int(wrists),both_feet_visible=int(feet),
                    key_joints_in_image=int(inbox)))
                if i%150==0:print(f'{video.name}: {i}/{expected}',flush=True)
    finally:
        cap.release()
        if normalized:normalized.release()
        if overlay:overlay.release()
    if not images:raise RuntimeError('No frames read')
    n=len(images)
    if n!=expected:raise RuntimeError(f'Incomplete decode {video.name}: {n} != {expected}')
    image_array=np.stack(images);world_array=np.stack(worlds);times=np.array(timestamps)
    np.savez_compressed(out/'landmarks.npz',image_landmarks=image_array,world_landmarks=world_array,
        detected=np.array(detected),frame_index=np.arange(n),timestamp_seconds=times,fps=np.array(fps),
        upright_width=np.array(width),upright_height=np.array(height))
    with (out/'frame_quality.csv').open('w',encoding='utf-8-sig',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(metric_rows[0]));w.writeheader();w.writerows(metric_rows)
    for path in [out/'upright.mp4',out/'pose_overlay.mp4']:
        check=cv2.VideoCapture(str(path));count=int(check.get(cv2.CAP_PROP_FRAME_COUNT));check.release()
        if count!=n:raise RuntimeError(f'Output frame mismatch {path}: {count} != {n}')
    metrics={k:int(sum(r[k] for r in metric_rows)) for k in metric_rows[0] if k not in ['frame','timestamp_seconds']}
    summary={**signature,'file':video.name,'frames':n,'fps':fps,'seconds':float(times[-1]+1/fps),
        'rotation_applied_clockwise':rotation,'upright_size':[width,height],
        'metrics':metrics,'pose_detected_percent':round(100*sum(detected)/n,2),
        'missing_intervals':intervals(~np.array(detected),times,fps),'timestamp_fallback_frames':fallbacks,
        'thresholds':{'detection':.5,'presence':.5,'tracking':.5,'visibility':.5},
        'world_coordinates':'MediaPipe raw pelvis-relative coordinates; Y not flipped; not global movement',
        'quality_warning':'Detection and visibility are model estimates, not manual accuracy ground truth. Missing poses are NaN, not interpolated.',
        'class_labels':'Not inferred by this script. No action classifier has been trained.',
        'elapsed_seconds':round(time.monotonic()-start,2)}
    summary_path.write_text(json.dumps(summary,indent=2),encoding='utf8')
    print(json.dumps({'file':video.name,'frames':n,'pose_percent':summary['pose_detected_percent'],'elapsed':summary['elapsed_seconds']}),flush=True)
    return summary

def main():
    os.chdir(ROOT)
    parser=argparse.ArgumentParser()
    parser.add_argument('--files',nargs='*')
    parser.add_argument('--model',type=Path,default=ROOT/'models/pose_landmarker_full.task')
    parser.add_argument('--overwrite',action='store_true')
    args=parser.parse_args()
    files=[ROOT/'data/raw_videos'/n for n in args.files] if args.files else sorted((ROOT/'data/raw_videos').glob('*.MOV'))
    reports=[extract(p,args.model,args.overwrite) for p in files]
    dest=ROOT/'results/pose_quality_summary.json';dest.write_text(json.dumps(reports,indent=2),encoding='utf8')

if __name__=='__main__':main()
