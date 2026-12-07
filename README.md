# YOLO 실습: 단체사진에서 팀원 머리 찾고 이름 붙이기

COCO로 사전학습된 YOLO26n에 팀원 4명의 머리 사진을 추가로 학습하고, 학습에 쓰지 않은 단체사진에서 머리 위치와 이름을 예측합니다. 단체사진에는 등록하지 않은 1명이 함께 있습니다. 모델은 모르는 사람에게도 팀원 이름 중 하나를 붙이므로, "한 사진에 같은 팀원은 한 번만 나온다"는 규칙으로 겹친 이름 하나를 보류합니다.

## 파일

| 파일 | 내용 |
|---|---|
| `train.py` | 메인 1: 사전학습 가중치 `yolo26n.pt`에서 시작해 40 epoch 추가 학습, 최고 가중치를 `team.pt`로 저장 |
| `predict.py` | 메인 2: 머리 찾기, 겹친 이름만 잘라서 다시 보기, 같은 이름은 한 명에게만 남기기, 결과 사진 저장(`--save`) |
| `make_data.py` | 학습 전 준비: 개인 사진에서 머리를 오려 가짜 단체사진 40장과 빈 배경 24장을 만듦 |
| `requirements.txt` | 실행에 쓴 패키지 버전 |
| [results/score.json](results/score.json) | 아래 결과 표의 원본 수치 |

팀원 얼굴 사진(`dataset/`)과 그 사진으로 학습한 가중치(`team.pt`)는 개인정보라 저장소에 넣지 않았습니다.

## 설치

Python 3.12, macOS(Apple M4)에서 확인했습니다. Windows PowerShell에서는 `python3` 대신 `py -3.12`, `source` 줄 대신 `.\.venv\Scripts\Activate.ps1`을 사용합니다.

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
```

## 데이터 준비

직접 찍은 사진으로 실행하려면 저장소 폴더에 다음 구조로 `dataset/`을 만듭니다. 라벨은 YOLO 형식(`클래스 x중심 y중심 너비 높이`, 0~1 비율)이고 사진 한 장에 머리 한 개입니다.

```text
dataset/
  data.yaml                     # names: {0: member01, 1: member02, 2: member03, 3: member04}
  images/train/member01/*.png   # 학습용 개인 사진 (팀 실습에서는 87장)
  images/val/member01/*.png     # 검증용 개인 사진 (팀 실습에서는 22장)
  labels/train/member01/*.txt
  labels/val/member01/*.txt
```

## 실행

```bash
python make_data.py                      # synthetic/ 생성 (이미 있으면 멈춤)
YOLO_DEVICE=mps python train.py          # Mac GPU 약 6분. NVIDIA는 YOLO_DEVICE=0, 비우면 자동
python predict.py group.jpg --one-per-name
python predict.py group.jpg --one-per-name --save result.jpg   # 박스와 이름을 그린 사진도 저장
```

`predict.py`는 머리마다 `xyxy`(박스 좌표), `score`(YOLO 점수), `class_id`(0~3 팀원 번호, `null`이면 이름 보류)를 JSON으로 출력합니다. 같은 이름이 겹쳐 다시 본 머리에는 `crop_class_id`도 남습니다. `--save`를 주면 이름이 붙은 머리는 초록 박스, 이름을 보류한 머리는 회색 박스와 `?`로 그린 사진을 저장합니다. 예측은 기본으로 CPU에서 하며 `YOLO_DEVICE`를 지정하면 학습과 같은 장치를 씁니다.

## 실행 결과

2026-12-03, Mac mini M4에서 학습(MPS)하고 CPU로 예측했습니다. 검증 사진은 학습에 쓰지 않은 개인 사진 22장으로 만든 고정 세트입니다.

| 항목 | 규칙 끔 | `--one-per-name` |
|---|---:|---:|
| 단체사진 머리 위치 | 5/5 | 5/5 |
| 단체사진 팀원 이름 | 4/4 | 4/4 |
| 단체사진 미등록 1명 | 팀원 이름이 붙음 | 이름 보류 1/1 |
| 개인 원본 사진 이름 | 18/22 | 18/22 |
| 축소 사진 이름 | 19/22 | 19/22 |
| 합성 사진 이름 (머리 66개) | 47/66 | 36/66 |
| 빈 배경 22장 중 오탐 없음 | 22 | 22 |

한계:

- 단체사진 1장, 미등록 1명으로 확인한 결과입니다.
- 이름 보류 규칙은 "같은 팀원은 한 번만 나온다"는 가정에 기댑니다. 모르는 사람이 혼자 다른 이름을 받으면 걸러지지 않습니다. 합성 사진처럼 이름이 자주 겹치는 경우에는 정답 이름이 47에서 36으로 줄었습니다.
- 모델은 모르는 사람을 거절하도록 학습되지 않았습니다.
- 같은 환경에서는 `make_data.py`와 `train.py`가 같은 데이터와 같은 가중치를 다시 만들었습니다. 다른 장비나 버전에서는 결과가 조금 다를 수 있습니다.

## 참고 자료

- [You Only Look Once: Unified, Real-Time Object Detection, Redmon et al., CVPR 2016](https://arxiv.org/abs/1506.02640)
- [Ultralytics YOLO26 문서](https://docs.ultralytics.com/models/yolo26/)
