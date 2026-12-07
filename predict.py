"""단체사진에서 팀원 머리와 이름을 찾는다. --one-per-name을 켜면 같은 이름을 한 명에게만 남긴다.

사용법:
  python predict.py 사진.jpg --one-per-name
  python predict.py 사진.jpg --one-per-name --save result.jpg   # 박스와 이름을 그린 사진도 저장

출력: 머리마다 {"xyxy": [왼, 위, 오른, 아래], "score": YOLO 점수, "class_id": 0~3 팀원 번호 또는 None(이름 보류)}
"""
import argparse
import json
import os
import sys
from collections import Counter
from pathlib import Path

import cv2
from ultralytics import YOLO

# 팀원 4명의 머리를 학습한 가중치 (train.py가 만든다).
WEIGHTS = Path(__file__).resolve().parent / "team.pt"
CROP = 320  # 이름을 다시 볼 때 잘라낸 머리를 맞출 크기(px)
DEVICE = os.getenv("YOLO_DEVICE", "cpu")  # train.py와 같은 환경변수. 예: mps, 0. 비우면 CPU


def iou(a, b):
    """두 박스 [x1, y1, x2, y2]가 겹치는 비율 (0 = 안 겹침, 1 = 완전히 같음).

    IoU = 겹친 넓이 / 두 박스를 합친 넓이
    """
    w = max(0, min(a[2], b[2]) - max(a[0], b[0]))   # 겹친 부분의 가로
    h = max(0, min(a[3], b[3]) - max(a[1], b[1]))   # 겹친 부분의 세로
    union = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - w * h
    return w * h / union if union > 0 else 0


def predict_boxes(model, image, size, conf):
    """YOLO로 예측해서 [x1, y1, x2, y2, 점수, 클래스] 목록을 점수 높은 순서로 돌려준다.

    size: 사진을 이 크기로 맞춰 넣는다. 클수록 작은 머리를 잘 보지만 느리다.
    conf: 이 점수보다 낮은 박스는 버린다.
    """
    result = model.predict(image, imgsz=size, conf=conf, device=DEVICE, verbose=False)[0]
    return sorted(result.boxes.data.tolist(), key=lambda row: -row[4])


def find_heads(model, image):
    """1. 머리 찾기.

    단체사진은 머리가 작아서 입력을 960으로 크게 넣는다. 점수 0.25 이상만 쓴다.
    같은 머리에 박스가 두 개 겹쳐 나오면(IoU 0.65 이상) 점수 높은 것 하나만 남긴다.
    """
    heads = []
    for *box, score, cls in predict_boxes(model, image, 960, 0.25):
        # 점수 높은 박스부터 보므로, 이미 남긴 박스와 많이 겹치면 '중복'으로 보고 버린다.
        if all(iou(box, kept["xyxy"]) < 0.65 for kept in heads):
            heads.append({"xyxy": box, "score": score, "class_id": int(cls)})
    return heads


def recheck_name(model, image, box):
    """2. 이름 다시 보기.

    머리 주변을 15% 넓혀 잘라내고 320x320으로 키워 다시 예측한다.
    단체사진 전체에서는 작게 보이던 머리를 크게 보고 이름을 한 번 더 확인하는 것이다.
    돌려주는 값: 다시 본 이름(0~3), 못 찾으면 None.
    """
    x1, y1, x2, y2 = box
    height, width = image.shape[:2]
    dx, dy = 0.15 * (x2 - x1), 0.15 * (y2 - y1)                 # 여백 15%
    left, top = max(0, int(x1 - dx)), max(0, int(y1 - dy))     # 사진 밖으로 나가지 않게
    right, bottom = min(width, int(x2 + dx + 1)), min(height, int(y2 + dy + 1))
    crop = cv2.resize(image[top:bottom, left:right], (CROP, CROP))

    # 원래 머리 위치를 잘라낸 그림(320x320)의 좌표로 옮긴다.
    sx, sy = CROP / (right - left), CROP / (bottom - top)
    head = [(x1 - left) * sx, (y1 - top) * sy, (x2 - left) * sx, (y2 - top) * sy]

    # 점수 0.15 이상 후보를 점수 높은 순으로 보다가,
    # 원래 머리 자리와 IoU 0.35 이상 겹치는 첫 후보의 이름을 쓴다.
    for *candidate, score, cls in predict_boxes(model, crop, CROP, 0.15):
        if iou(candidate, head) >= 0.35:
            return int(cls)
    return None


def keep_one_per_name(model, image, heads):
    """3. 같은 이름이 여러 머리에 붙으면 한 명만 남기고 나머지는 이름을 보류(None)한다.

    전제: 한 사진에 같은 팀원은 한 번만 나온다.
    누구를 남길까? 1순위: 다시 봐도 이름이 그대로인 머리, 2순위: 원래 점수가 높은 머리.
    (모델은 모르는 사람에게도 팀원 이름 중 하나를 붙이므로, 이 규칙으로 걸러낸다.)
    """
    counts = Counter(head["class_id"] for head in heads)            # 이름별 등장 횟수
    repeated = [head for head in heads if counts[head["class_id"]] > 1]
    for head in repeated:                                           # 겹친 이름만 다시 본다
        head["crop_class_id"] = recheck_name(model, image, head["xyxy"])

    used = set()
    # (다시 봐도 같은가, 점수) 순으로 정렬해 앞에서부터 이름을 준다.
    for head in sorted(repeated, key=lambda h: (h["crop_class_id"] == h["class_id"], h["score"]), reverse=True):
        name = head["class_id"]
        if name in used:
            head["class_id"] = None  # 이 이름은 이미 다른 머리가 가져갔다 -> 이름 보류
        used.add(name)
    return heads


def draw_heads(image, heads, names):
    """4. 결과 그리기. 머리 박스와 이름을 사진에 그려서 돌려준다(원본은 그대로 둔다).

    이름이 있는 머리는 초록, 이름을 보류한 머리(None)는 회색 박스와 "?"로 표시한다.
    """
    canvas = image.copy()
    thick = max(2, round(max(canvas.shape[:2]) / 400))        # 큰 사진일수록 선을 굵게
    for head in heads:
        x1, y1, x2, y2 = (int(v) for v in head["xyxy"])
        known = head["class_id"] is not None
        color = (80, 200, 80) if known else (160, 160, 160)     # BGR
        label = f'{names[head["class_id"]] if known else "?"} {head["score"]:.2f}'
        cv2.rectangle(canvas, (x1, y1), (x2, y2), color, thick)
        scale = thick / 3
        (tw, th), base = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, scale, thick)
        ty = y1 - 4 if y1 - th - base - 4 >= 0 else y2 + th + 4  # 위에 자리가 없으면 박스 아래에
        cv2.rectangle(canvas, (x1, ty - th - base), (x1 + tw, ty + base), color, -1)
        cv2.putText(canvas, label, (x1, ty), cv2.FONT_HERSHEY_SIMPLEX, scale, (255, 255, 255), thick)
    return canvas


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("photo", help="예측할 사진 경로")
    parser.add_argument("--one-per-name", action="store_true", help="같은 이름은 한 명에게만 남긴다")
    parser.add_argument("--weights", default=WEIGHTS, help="쓸 가중치 (기본: team.pt)")
    parser.add_argument("--save", metavar="경로", help="박스와 이름을 그린 사진을 이 경로에 저장")
    args = parser.parse_args()
    if not Path(args.weights).exists():
        parser.error(f"가중치 파일이 없음: {args.weights} (먼저 make_data.py, train.py를 실행)")
    image = cv2.imread(args.photo)
    if image is None:
        parser.error(f"사진을 읽을 수 없음: {args.photo}")

    model = YOLO(args.weights)
    heads = find_heads(model, image)
    if args.one_per_name:
        heads = keep_one_per_name(model, image, heads)
    print(json.dumps(heads, indent=2))
    if args.save:
        if not cv2.imwrite(args.save, draw_heads(image, heads, model.names)):
            parser.error(f"사진을 저장할 수 없음: {args.save}")
        print("저장:", args.save, file=sys.stderr)   # stdout은 JSON만 남긴다
