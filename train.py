"""COCO로 미리 학습된 YOLO26n에 팀원 머리 사진을 추가로 학습한다.

먼저 make_data.py로 synthetic/ 폴더를 만든 뒤 실행한다.
학습이 끝나면 가장 좋았던 가중치를 team.pt로 복사한다.
"""
import os
import shutil
from pathlib import Path

from ultralytics import YOLO

HERE = Path(__file__).resolve().parent

# 1. 불러오기: COCO(사람, 차 등 80가지)로 미리 학습된 가중치에서 시작한다.
#    처음부터 학습하는 것보다 적은 사진으로도 잘 배운다. 파일이 없으면 Ultralytics가 내려받는다.
model = YOLO("yolo26n.pt")

# 2. 학습: 설정 파일(data.yaml)에 적힌 사진, 라벨로 40번(epoch) 반복 학습한다.
#    출력층은 data.yaml의 클래스 4개(팀원 4명)에 맞게 자동으로 바뀐다.
#    사진 읽기, 증강, 손실 계산, 검증, 최고 가중치 저장은 Ultralytics가 알아서 한다.
model.train(
    data=HERE / "synthetic/data.yaml",
    epochs=40,      # 전체 사진을 40번 반복
    imgsz=640,      # 학습할 때 사진을 640px로 맞춘다
    batch=8,        # 한 번에 8장씩 본다
    seed=0,         # 난수 시작값 (같은 조건이면 비슷한 결과)
    workers=0,      # 사진 읽기를 메인 프로세스에서 (Mac에서 안정적)
    device=os.getenv("YOLO_DEVICE"),  # 예: mps(Mac GPU), 0(NVIDIA GPU), 비우면 자동
    project=HERE / "runs",
    name="train",
)

# 3. 저장: 검증 점수가 가장 좋았던 가중치(best.pt)를 알아보기 쉬운 이름으로 복사한다.
shutil.copyfile(model.trainer.best, HERE / "team.pt")
print("저장:", HERE / "team.pt")
