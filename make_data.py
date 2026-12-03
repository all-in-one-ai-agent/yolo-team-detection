"""학습용 합성 사진을 만든다.

팀원 개인 사진(학습용 87장)에서 머리를 오려 배경 위에 붙인 '가짜 단체사진' 40장과,
사람이 없는 빈 배경 24장을 만든다. 실제 단체사진에서는 머리가 작게 찍히는데,
개인 사진(머리가 크게 찍힘)만으로 학습하면 작은 머리를 잘 못 찾기 때문이다.

SEED가 같으면 매번 바이트까지 같은 사진, 라벨이 나온다.
난수를 뽑는 순서도 결과에 들어가므로, 아래 rng(난수) 호출 순서를 바꾸면 다른 데이터가 나온다.

결과 폴더(synthetic/):
  images/train/member0N, images/val/...   원본 개인 사진 복사본 (원본 폴더는 건드리지 않는다)
  images/train/scene/*.jpg                새로 만든 합성 사진
  labels/...                              사진마다 YOLO 라벨 (클래스 x중심 y중심 너비 높이, 0~1 비율)
  data.yaml                               학습 설정
"""
import random
import shutil
from pathlib import Path

import yaml
from PIL import Image, ImageDraw, ImageEnhance, ImageFilter, ImageOps

HERE = Path(__file__).resolve().parent
PERSONAL = HERE / "dataset"            # 팀원 개인 사진 (images/train, images/val, labels/...), 저장소에는 없음
OUT = HERE / "synthetic"

SIDE = 640          # 합성 사진 한 변의 길이(px)
SCENES = 40         # 머리를 붙인 합성 사진 수
EMPTY = 24          # 사람이 없는 빈 배경 사진 수
SEED = 1307         # 난수 시작값. 같으면 매번 같은 데이터가 나온다.


def load_heads_and_backgrounds():
    """개인 사진에서 '머리 조각'과 '배경 조각'을 모은다.

    heads:       사람 번호 -> [(사진 이름, 오린 머리 그림, 그림 안의 머리 박스), ...]
    backgrounds: [(사진 이름, 잘라낸 배경 그림), ...]  - 머리와 떨어진 부분만
    """
    heads, backgrounds = {}, []
    folder = PERSONAL / "images/train"
    for path in sorted(folder.rglob("*.png")):
        name = path.relative_to(folder).as_posix()                    # 예: member01/member01_03.png
        label = PERSONAL / "labels/train" / Path(name).with_suffix(".txt")
        member, cx, cy, w, h = map(float, label.read_text().split())  # YOLO 라벨 한 줄

        with Image.open(path) as original:
            photo = original.convert("RGB")
        photo.thumbnail((1024, 1024), Image.Resampling.LANCZOS)       # 큰 사진은 1024px 이하로 줄인다
        W, H = photo.size
        # YOLO 라벨(0~1 비율, 중심 좌표)을 픽셀 좌표로 바꾼다.
        left, right = round((cx - w / 2) * W), round((cx + w / 2) * W)
        top, bottom = round((cy - h / 2) * H), round((cy + h / 2) * H)

        # 머리 조각: 머리 박스보다 옆 1/3, 위 1/5, 아래 1/2 넓게 오린다(목, 어깨가 조금 보여야 자연스럽다).
        bw, bh = right - left, bottom - top
        x1, x2 = max(0, left - bw // 3), min(W, right + bw // 3)
        y1, y2 = max(0, top - bh // 5), min(H, bottom + bh // 2)
        head_box = (left - x1, top - y1, right - x1, bottom - y1)     # 오린 그림 안에서의 머리 위치
        heads.setdefault(int(member), []).append((name, photo.crop((x1, y1, x2, y2)), head_box))

        # 배경 조각: 머리에서 조금(margin) 떨어진 왼쪽, 오른쪽, 위, 아래 부분. 한 변 100px 미만은 버린다.
        margin = max(8, round(min(W, H) * 0.02))
        for a, b, c, d in [(0, 0, left - margin, H), (right + margin, 0, W, H),
                           (0, 0, W, top - margin), (0, bottom + margin, W, H)]:
            if min(c - a, d - b) >= 100:
                backgrounds.append((name, photo.crop((a, b, c, d))))
    return heads, backgrounds


def make_background(rng, backgrounds):
    """배경 조각 하나를 골라 640x640으로 맞추고, 좌우 반전, 밝기를 무작위로 바꾼다.

    돌려주는 값: (배경 그림, 그 배경을 잘라 온 사진 이름)
    """
    name, piece = rng.choice(backgrounds)
    canvas = ImageOps.fit(piece, (SIDE, SIDE), Image.Resampling.LANCZOS,
                          centering=(rng.uniform(0.1, 0.9), rng.uniform(0.1, 0.9)))  # 무작위 위치를 잘라 맞춘다
    if rng.random() < 0.5:
        canvas = ImageOps.mirror(canvas)                                  # 절반은 좌우 반전
    canvas = ImageEnhance.Brightness(canvas).enhance(rng.uniform(0.75, 1.25))  # 밝기 +-25%
    return canvas, name


def paste_head(rng, canvas, head, head_box, center, head_height):
    """오린 머리를 head_height 높이로 줄여 canvas의 center에 붙인다.

    돌려주는 값: 붙인 머리 박스 [x1, y1, x2, y2]. 사진 밖으로 나가면 None.
    """
    left, top, right, bottom = head_box
    scale = head_height / (bottom - top)
    size = max(1, round(head.width * scale)), max(1, round(head.height * scale))

    # 절반은 일부러 화질을 낮춘다(45~75%로 줄였다가 다시 키우기). 단체사진의 흐릿한 머리를 흉내 낸다.
    if rng.random() < 0.5:
        low = tuple(max(1, round(axis * rng.uniform(0.45, 0.75))) for axis in size)
        patch = head.resize(low, Image.Resampling.LANCZOS).resize(size, Image.Resampling.BILINEAR)
    else:
        patch = head.resize(size, Image.Resampling.LANCZOS)
    patch = ImageEnhance.Brightness(patch).enhance(rng.uniform(0.8, 1.2))   # 밝기 +-20%

    box = tuple(round(v * scale) for v in head_box)       # 줄인 그림 안에서의 머리 박스
    if rng.random() < 0.5:                                # 절반은 좌우 반전 -> 머리 박스 x 좌표도 뒤집는다
        patch = ImageOps.mirror(patch)
        box = size[0] - box[2], box[1], size[0] - box[0], box[3]

    # 머리 박스의 중심이 center에 오도록 붙일 위치(x, y)를 정한다.
    x = round(center[0] - (box[0] + box[2]) / 2)
    y = round(center[1] - (box[1] + box[3]) / 2)
    if not (0 <= x <= SIDE - patch.width and 0 <= y <= SIDE - patch.height):
        return None

    # 붙일 때 가장자리를 흐리게 섞어 '오려 붙인 네모' 티가 덜 나게 한다(폭 = 머리 높이의 8%).
    # 머리 박스 안쪽은 흐리지 않고 그대로 붙인다.
    edge = max(2, round(head_height * 0.08))
    mask = Image.new("L", patch.size)
    inner = edge, edge, patch.width - edge - 1, patch.height - edge - 1
    if inner[0] <= inner[2] and inner[1] <= inner[3]:
        ImageDraw.Draw(mask).rectangle(inner, fill=255)
    mask = mask.filter(ImageFilter.GaussianBlur(edge / 2))
    ImageDraw.Draw(mask).rectangle((box[0], box[1], box[2] - 1, box[3] - 1), fill=255)
    canvas.paste(patch, (x, y), mask)
    return x + box[0], y + box[1], x + box[2], y + box[3]


def make_scene(rng, heads, backgrounds, index):
    """가짜 단체사진 한 장을 만든다. 돌려주는 값: (그림, [(사람 번호, 머리 박스), ...])"""
    canvas, background_name = make_background(rng, backgrounds)
    members = list(heads)
    rng.shuffle(members)                       # 팀원 순서를 섞는다 -> 자리와 사람이 매번 다르게 짝지어진다

    # 몇 명, 어디에 놓을까:
    #   보통은 2, 3, 4명을 돌아가며, 가로 한 줄로 칸을 나눠 한 칸에 한 명씩 놓는다.
    #   4명이거나 4번째 장면마다(index % 4 == 0)는 2x2 격자에 4명을 모두 놓는다.
    count = 2 + index % 3
    if count == 4 or index % 4 == 0:
        centers = [(x, y) for y in (170, 430) for x in (165, 475)]
    else:
        centers = [(round((slot + 0.5) * SIDE / count), rng.randint(190, 360)) for slot in range(count)]
    rng.shuffle(centers)

    placed = []
    for member, (x, y) in zip(members, centers):          # 자리 수만큼만 사람을 놓는다
        # 머리 높이: 사진의 6~24%(count가 2) 또는 6~20%(3, 4). 칸이 좁을수록 작게 해서 겹치지 않게 한다.
        height = SIDE * rng.uniform(0.06, 0.20 if count >= 3 else 0.24)
        center = x + rng.randint(-20, 20), y + rng.randint(-25, 25)   # 자리에서 조금씩 흔든다
        # 배경을 잘라 온 사진과 같은 사진의 머리는 쓰지 않는다(같은 사진이 두 번 나오지 않게).
        choices = [h for h in heads[member] if h[0] != background_name]
        _, head, head_box = rng.choice(choices)
        box = paste_head(rng, canvas, head, head_box, center, height)
        if box is None:
            raise ValueError(f"장면 {index}: 머리가 사진 밖으로 나감")
        placed.append((member, box))
    return canvas, placed


def yolo_label(member, box):
    """픽셀 박스를 YOLO 라벨 한 줄로 바꾼다: 클래스 x중심 y중심 너비 높이 (0~1 비율)."""
    x1, y1, x2, y2 = box
    values = ((x1 + x2) / (2 * SIDE), (y1 + y2) / (2 * SIDE), (x2 - x1) / SIDE, (y2 - y1) / SIDE)
    return f"{member} " + " ".join(f"{v:.8f}" for v in values) + "\n"


def main():
    heads, backgrounds = load_heads_and_backgrounds()
    rng = random.Random(SEED)

    # 개인 사진을 통째로 복사한다. 학습 중 Ultralytics가 라벨 폴더에 캐시 파일을 쓰는데,
    # 원본 폴더에 파일이 생기지 않게 하려는 것이다. 결과 폴더가 이미 있으면 덮어쓰지 않고 멈춘다.
    shutil.copytree(PERSONAL, OUT, ignore=shutil.ignore_patterns("*.cache", "sources.json"))
    images, labels = OUT / "images/train/scene", OUT / "labels/train/scene"
    images.mkdir()
    labels.mkdir()

    for index in range(SCENES + EMPTY):
        if index < SCENES:
            canvas, placed = make_scene(rng, heads, backgrounds, index)
        else:
            canvas, _ = make_background(rng, backgrounds)
            placed = []          # 빈 배경: 라벨 파일을 비워 둔다 -> "여기엔 머리가 없다"를 배운다
        name = f"train-scene-{index:03}"
        canvas.save(images / f"{name}.jpg", quality=rng.randint(73, 96))   # JPEG 화질도 무작위
        (labels / f"{name}.txt").write_text("".join(yolo_label(m, box) for m, box in placed))

    # 학습 설정: images/train(개인 사진 + 합성)으로 학습하고, images/val(개인 사진)로 검증한다.
    config = {"names": {0: "member01", 1: "member02", 2: "member03", 3: "member04"},
              "train": "images/train", "val": "images/val"}
    (OUT / "data.yaml").write_text(yaml.safe_dump(config))
    print(f"합성 {SCENES}장 + 빈 배경 {EMPTY}장 -> {OUT}")


if __name__ == "__main__":
    main()
