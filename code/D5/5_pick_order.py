"""D5 실습 3 — 장면의 물체 여러 개를 클래스 우선순위로 줄 세워 집을 순서 목록을 만든다.

2_pick_target.py는 목표 클래스 하나에서 점수가 가장 높은 물체 하나만 고른다. 이 파일은 ORDER에 적은 클래스를 앞에서부터 모두 고른다.
같은 클래스 안에서는 점수가 높은 것이 먼저다. 거리나 로봇 자세는 쓰지 않는다. ORDER에 없는 클래스는 목록에서 뺀다.
실행: python 5_pick_order.py          (1_capture_scene.py와 2_pick_target.py 빈칸을 채운 뒤)
연습: python 5_pick_order.py sample   (captures/sample의 연습 장면. 결과도 captures/sample 폴더에 쓴다)
필요: model.pt, captures/scene_color.png, captures/scene_depth.tiff
결과: 화면에 순서 표, pick_order.json(순서 목록), captures/pick_order.png(순서 번호를 그린 그림)
"""

import importlib
import json

import cv2

from detector import detect, device, load_model

pick = importlib.import_module("2_pick_target")  # 파일 이름이 숫자로 시작해 import 문으로는 못 가져온다. python 5_pick_order.py sample이면 captures/sample

ORDER = [2, 1, 3]  # 집는 순서: 클래스 번호. 앞에 있는 클래스부터 집는다. 목록에 없는 클래스는 집지 않는다
OUT_PATH = pick.OUT_DIR / "pick_order.json"
IMAGE_PATH = pick.CAP / "pick_order.png"


def pick_order(objects: list[dict]) -> list[dict]:
    """ORDER에 있는 클래스의 물체를 집을 순서로 줄 세운다."""
    todo = [o for o in objects if o["label"] in ORDER]
    # TODO(빈칸): 정렬 기준을 튜플로 쓴다. 첫째는 ORDER 안에서 클래스의 자리, 둘째는 점수가 높을수록 앞이 되는 값. t10과 같은 줄이다.
    todo.sort(key=lambda o: (ORDER.index(o["label"]), -o["score"]))
    return todo


def main() -> None:
    color = cv2.imread(str(pick.COLOR_PATH))
    depth = cv2.imread(str(pick.DEPTH_PATH), cv2.IMREAD_UNCHANGED)
    if color is None or depth is None:
        raise SystemExit(f"{pick.CAP.as_posix()} 폴더에 장면이 없습니다. 1_capture_scene.py(연습이면 0_make_sample.py)를 먼저 실행하세요.")
    dev = device()
    model, classes = load_model(dev)
    missing = [c for c in ORDER if c not in classes]
    if missing:
        raise SystemExit(f"ORDER의 클래스 {missing}가 model.pt의 클래스에 없습니다. 클래스: {classes}")

    objects = []
    for mask, label, score in zip(*detect(model, color, dev)):
        o = pick.measure(mask, depth)
        if o is not None:
            o["label"], o["score"] = int(label), float(score)
            objects.append(o)

    todo = pick_order(objects)
    print(f"찾은 물체 {len(objects)}개 중 집을 물체 {len(todo)}개  (ORDER = {ORDER}, 클래스 {classes})")
    print("순서  클래스  이름  점수       u       v   Z(mm)")
    items = []
    out = color.copy()
    for rank, o in enumerate(todo, 1):
        print(f"{rank:4d} {o['label']:6d}  {classes[o['label']]}  {o['score']:5.2f} {o['u']:7.1f} {o['v']:7.1f} {o['z']:7.1f}")
        items.append({"rank": rank, "class": o["label"], "name": classes[o["label"]], "score": round(o["score"], 2),
                      "u": round(o["u"], 1), "v": round(o["v"], 1), "z_mm": round(o["z"], 1), "angle_deg": round(o["angle"], 1)})
        center = (round(o["u"]), round(o["v"]))
        cv2.circle(out, center, 34, (255, 255, 255), -1)
        cv2.putText(out, str(rank), (center[0] - 14, center[1] + 14), cv2.FONT_HERSHEY_SIMPLEX, 1.4, pick.ORANGE, 4)
    cv2.imwrite(str(IMAGE_PATH), out)
    if not items:
        OUT_PATH.unlink(missing_ok=True)
        raise SystemExit("집을 물체가 없습니다. pick_order.json을 만들지 않았습니다.")
    OUT_PATH.write_text(json.dumps({"order": ORDER, "items": items}, ensure_ascii=False, indent=2), encoding="utf-8")
    print("저장:", IMAGE_PATH.as_posix())
    print("저장:", OUT_PATH.as_posix())


if __name__ == "__main__":
    main()
