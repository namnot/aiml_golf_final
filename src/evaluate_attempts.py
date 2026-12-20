"""Replay the fixed IMG_2535 pilot on recordings with an annotated address.
Input orientation: frontal, backswing to image left, about 30 fps.
Initial calibration uses only the supplied address; one full swing per recording.
"""
from pathlib import Path
import csv
import json
import numpy as np

ROOT = Path(__file__).resolve().parents[1]

def detect(data, cal_start, cal_end, address_predictions=None):
    points = data["image_landmarks"][:, :, :2]
    hands = points[:, [15, 16]].mean(axis=1)
    hips = points[:, [23, 24]].mean(axis=1)
    shoulders = points[:, [11, 12]].mean(axis=1)
    relative = (hands - hips) / (hips[:, 1] - shoulders[:, 1])[:, None]
    relative[:, 0] *= float(data["upright_width"]) / float(data["upright_height"])
    # The initial address interval is supplied, using only frames before the first attempt.
    position = relative - np.nanmedian(relative[cal_start:cal_end], axis=0)
    fps = float(data["fps"])
    attempts = []
    state = "ready"
    settled = far_side = 0
    cross = None
    for frame in range(cal_end, len(position)):
        if state == "ready" and address_predictions is not None and frame >= 15:
            recent = relative[frame-14:frame+1]
            if (np.all(address_predictions[frame-14:frame+1] == 1)
                    and np.isfinite(recent).all() and np.ptp(recent, axis=0).max() < 0.22):
                position[frame:] = relative[frame:] - np.median(recent, axis=0)
        x, y = position[frame]
        if not np.isfinite([x, y]).all():
            far_side = settled = 0
            cross = None
            continue
        if state == "ready":
            if x < -0.30:
                start = frame
                state = "rising"
            continue
        if state == "rising":
            if y < -0.75:
                state = "top"
            elif abs(x) < 0.15:
                state = "ready"
            continue
        if state == "top":
            if y < -0.65 or frame < 4 or y - position[frame-3, 1] < 0.16:
                continue
            down = frame
            while down > start and frame-down < 12 and position[down,1] > position[down-1,1]:
                down -= 1
            state = "returning"
            settled = far_side = 0
            cross = None
        if state == "returning":
            if position[frame-1,0] < 0 <= x and abs(y) < 0.40:
                cross = frame
            if x < 0:
                cross = None
            far_side = far_side + 1 if cross is not None and x >= 0.35 else 0
            settled = settled + 1 if abs(x) < 0.30 and abs(y) < 0.35 else 0
            if far_side >= 2 or settled >= 8:
                passed = far_side >= 2
                attempts.append(dict(start=start, down=down, cross=cross, decision=frame,
                                     result="impact" if passed else "reset",
                                     crossing_seconds=None if cross is None else round(cross/fps,3)))
                state = "finished" if passed else "ready"
    return attempts


def main():
    reports = {}
    summary = []
    for source in sorted((ROOT / 'data/processed').glob('IMG_*/landmarks.npz')):
        clip = source.parent.name
        annotation = ROOT / 'data/annotations' / (clip + '_draft.json')
        draft = json.loads(annotation.read_text(encoding='utf8'))
        rows = draft['segments']
        address = next(row for row in rows if row['label'] == 'address')
        begin, end = address['start_frame'], address['end_frame_exclusive']
        if clip == 'IMG_2535':
            a, b = 100, 150   # Preserve the original pilot calibration exactly.
        else:
            width = min(50, end - begin)
            a = (begin + end - width) // 2
            b = a + width
        with np.load(source) as data:
            events = detect(data, a, b)
            fps = float(data['fps'])
        reference = [r for r in rows if r['label'] == 'followthrough']
        pending = [r for r in rows if r['label'] == 'needs_review']
        hits = [e for e in events if e['result'] == 'impact']
        resets = [e for e in events if e['result'] == 'reset']
        delta = hits[0]['cross'] - reference[0]['start_frame'] if hits and reference else None
        matched = sum(any(r['start_frame'] <= e['decision'] < r['end_frame_exclusive'] for e in resets) for r in pending)
        reports[clip] = dict(fps=fps, calibration=[a,b], attempts=events)
        summary.append(dict(clip=clip, reference_status=draft['status'], reference_full=len(reference),
                            detected_full=len(hits), reference_rehearsals=len(pending), resets=len(resets),
                            matched_rehearsals=matched, impact_frame_difference=delta))
    (ROOT/'results/all_attempts.json').write_text(json.dumps(reports,indent=2),encoding='utf8')
    with (ROOT/'results/attempt_comparison.csv').open('w',encoding='utf-8-sig',newline='') as output:
        writer=csv.DictWriter(output,fieldnames=summary[0].keys())
        writer.writeheader()
        writer.writerows(summary)
    for row in summary:
        print(*row.values())

if __name__ == '__main__':
    main()
