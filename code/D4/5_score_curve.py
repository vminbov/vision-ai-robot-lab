"""D4 실습 — model.pt를 한 번만 돌려서 SCORE_MIN 0.05~0.95 문턱마다 네 수와 정밀도·재현율을 한꺼번에 낸다. 추론 시간도 잰다.

실행: python 5_score_curve.py [target=클래스번호]   (code/D4 폴더에서. model.pt, dataset이 있어야 한다. 다시 학습하지 않는다)
연습: 명령 끝에 sample. GPU가 없으면 --cpu
원리: 점수 0.05 이상 검출을 모두 짝지어 두고, 문턱을 올릴 때마다 점수가 문턱 미만인 검출만 빼서 센다. detector.py의 SCORE_MIN을 고치고 3_evaluate.py를 다시 돌린 값과 같다.
target을 주면 그 클래스로 낸 검출이 하나도 틀리지 않는(오분류·오검출 0) 가장 낮은 문턱을 고른다. 안 주면 오검출이 0인 가장 낮은 문턱을 고른다(정검출이 하나도 안 남는 문턱은 고르지 않는다).
결과: score_curve.csv, score_pick.txt, detect_time.txt (사진 한 장을 찾는 데 걸린 평균 초)
"""

import csv
import importlib
import sys
import time
from collections import Counter

import detector
from detector import detect, device, load_model
from photo_dataset import WORK_DIR, load_classes, load_photo, load_split

eval_mod = importlib.import_module("3_evaluate")
THRESHOLDS = [round(0.05 * i, 2) for i in range(1, 20)]
LOW = THRESHOLDS[0]


def rows_for_photo(model, dev, shot: str) -> tuple[list[tuple], list[int], float]:
    """사진 한 장의 (점수, 종류, 모델 클래스) 목록, 정답 클래스 목록, 걸린 초. 점수가 LOW 이상인 검출을 모두 짝짓는다."""
    color, true_masks, true_labels = load_photo(shot)
    start = time.time()
    masks, labels, scores = detect(model, color, dev)
    seconds = time.time() - start
    pairs = eval_mod.match(masks, true_masks.astype(bool))
    found = []
    for p, (label, score) in enumerate(zip(labels, scores)):
        kind = "오검출" if p not in pairs else ("정검출" if label == true_labels[pairs[p][0]] else "오분류")
        found.append((float(score), kind, int(label), int(true_labels[pairs[p][0]]) if p in pairs else 0))
    return found, true_labels.tolist(), seconds


def counts_at(found: list[tuple], truth: int, t: float) -> dict:
    """문턱 t 이상의 검출만 남겼을 때 네 수. 미검출 = 정답 물체 − 짝이 남은 물체."""
    kept = Counter(kind for score, kind, _, _ in found if score >= t)
    return {"correct": kept["정검출"], "confused": kept["오분류"], "false": kept["오검출"], "missed": truth - kept["정검출"] - kept["오분류"]}


def target_clean(found: list[tuple], target: int, t: float) -> bool:
    """문턱 t에서 target 클래스로 낸 검출이 하나 이상 남아 있고 모두 정검출이면 True."""
    kinds = [kind for score, kind, label, _ in found if score >= t and label == target]
    return bool(kinds) and all(kind == "정검출" for kind in kinds)


def main() -> None:
    target = next((int(a.split("=")[1]) for a in sys.argv[1:] if a.startswith("target=")), None)
    dev = device()
    if dev.type == "cpu" and "--cpu" not in sys.argv:
        raise SystemExit("GPU 없이는 돌리지 않습니다. CPU로 돌리려면 --cpu를 붙입니다.")
    model, _ = load_model(dev)
    classes = load_classes()
    if target is not None and target not in classes:
        raise SystemExit(f"target={target}은 없는 클래스 번호입니다. {classes}")
    detector.SCORE_MIN = LOW
    found, truth_labels, times = [], [], []
    for shot in load_split()["val"]:
        rows, labels, seconds = rows_for_photo(model, dev, shot)
        found += rows
        truth_labels += labels
        times.append(seconds)
    per_photo = sum(times[1:]) / len(times[1:]) if len(times) > 1 else times[0]  # 첫 장은 준비 시간이 들어 빼고 평균을 낸다
    truth = len(truth_labels)
    table = []
    for t in THRESHOLDS:
        c = counts_at(found, truth, t)
        table.append({"score_min": t, **c, "precision": ratio(c["correct"], c["correct"] + c["confused"] + c["false"]), "recall": ratio(c["correct"], truth)})
    with open(WORK_DIR / "score_curve.csv", "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(table[0]))
        writer.writeheader()
        writer.writerows(table)
    print("SCORE_MIN  정검출 오분류 미검출 오검출  정밀도 재현율")
    for r in table:
        print(f"{r['score_min']:>9}  {r['correct']:>5} {r['confused']:>5} {r['missed']:>5} {r['false']:>5}  {r['precision']:>6} {r['recall']:>6}")
    pick = lowest_clean(found, truth_labels, target, table, classes)
    (WORK_DIR / "score_pick.txt").write_text(pick + "\n", encoding="utf-8")
    (WORK_DIR / "detect_time.txt").write_text(f"사진 한 장 {per_photo:.2f}초 (검증용 {len(times)}장 평균, 첫 장 제외)\n", encoding="utf-8")
    print(pick)
    print(f"추론 시간: 사진 한 장 {per_photo:.2f}초")


def ratio(num: int, den: int) -> str:
    return f"{num / den:.2f}" if den else "—"


def lowest_clean(found: list[tuple], truth_labels: list[int], target: int | None, table: list[dict], classes: dict[int, str]) -> str:
    """오검출이 0(target을 주면 그 클래스 검출이 모두 정검출)이고 정검출이 남아 있는 가장 낮은 문턱 한 줄."""
    for r in table:
        t = r["score_min"]
        clean = (r["false"] == 0 and r["correct"] > 0) if target is None else target_clean(found, target, t)
        if clean:
            if target is None:
                return f"SCORE_MIN {t}에서 처음으로 오검출 0 (정밀도 {r['precision']}, 재현율 {r['recall']})"
            hits = sum(1 for score, kind, label, _ in found if score >= t and label == target and kind == "정검출")
            recall = ratio(hits, truth_labels.count(target))
            return f"SCORE_MIN {t}에서 처음으로 클래스 {target} {classes[target]}로 낸 검출이 모두 정검출 (그 클래스 재현율 {recall}, 전체 재현율 {r['recall']})"
    return "0.95까지 올려도 틀린 검출이 남는다. 점수만으로는 거를 수 없다"


if __name__ == "__main__":
    main()
