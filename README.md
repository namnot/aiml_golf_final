# 실내 빈스윙 단계 인식

Windows 11, Python 3.12. 키포인트·라벨·학습 가중치를 포함해 원본 영상 없이 재생 및 재학습 가능. 모든 명령은 이 README가 있는 폴더에서 실행한다.

## 1. 설치 (PowerShell)
```powershell
py -3.12 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
```

## 2. 데모 (포함된 가중치로 바로 실행)
```powershell
.\.venv\Scripts\python.exe src/demo.py --clip IMG_2535 --out demo.mp4
```
demo.mp4와 demo.csv에 단계 예측, 다운스윙 확률, 구간 라벨 초안, 자동 준비 인식 후 확정한 누적 횟수가 저장된다. 영상이 없는 ZIP에서는 2D 관절로 그리며, 같은 클립 폴더에 upright.mp4가 있으면 원본 위에 결과 패널을 붙인다. 연속 사용에 맞춰 15프레임 준비자세를 자동 인식한다. 보고서의 단일 영상 비교는 초기 준비 구간을 지정한 별도 조건이다.

## 3. 전체 재학습 및 실험 재실행
```powershell
.\.venv\Scripts\python.exe reproduce.py
```
11편의 저장된 3D 좌표 → 구간 초안으로 입력 묶음 생성 → 기본 MLP, 간격 3, 입력 10 비교 → 준비 위치 첫 통과 및 반대편 진행 규칙 비교 → 두 영상 연속 재생 순서로 실행한다. 결과 표는 results/mlp_*/confusion.csv, impact_gate_comparison.csv 및 results/continuous_pair/events.json에 저장한다. 재학습 시 기존 체크포인트를 갱신하므로 원본 ZIP을 보관한다.

## 4. 결과 및 라벨
학습 7편, 검증 4편(IMG_2532, 2533, 2535, 2537). 비연습·준비는 각각 학습 7편, 나머지 네 단계는 각각 6편에 등장한다. 작은 왜글은 준비에, 번호 표시·몸풀기는 비연습에 포함했다. 손이 내려오기 시작하면 다운스윙, 몸 앞의 준비 위치를 통과하면 팔로스루로 표시했다. IMG_2530은 사용자 검토, 나머지 10편은 미승인 구간 초안이다. 실제 학습 스크립트는 해당 초안의 6개 단계 구간을 사용하고 needs_review 구간은 정답에서 제외한다. 마지막 프레임이 학습 라벨인 묶음만 사용한다. 검증 2,237프레임에서 다운스윙 정답 16 → 21 → 36/52. 최종 규칙 적용 전후 예비동작 오검출 4 → 0/5회, 실제 스윙 4/4회 유지. 영상 두 편 연속 재생에서는 1회 → 3회 → 실제 2회. 검증 영상은 독립 테스트가 아니다.

## 5. 새 영상 적용
정면, 약 30fps, 백스윙이 화면 왼쪽으로 향하는 조건이다. data/raw_videos 폴더에 학습·검증과 별개의 새 영상을 넣는다. 예시는 TEST01.MOV이며 사용자 영상은 GitHub에 올리지 않는다.
```powershell
.\.venv\Scripts\python.exe src/extract_pose.py --files TEST01.MOV
.\.venv\Scripts\python.exe src/demo.py --clip TEST01 --out test_demo.mp4
```
extract_pose.py는 Windows Media Foundation의 H.264 인코더를 사용한다. 새 영상에 구간 라벨이 없으면 정답은 unlabelled로 표시한다. 모델 입력은 10 × 99 → 990 → 128 → 64 → 6, ReLU, Adam 0.001, 30에포크, 배치 16, 시드 42. 35% 이동, 2프레임 유지 등은 대표 클립에서 정한 실험 기준이다. 좌우 반전과 촬영 fps 변경은 별도로 검증해야 한다.
