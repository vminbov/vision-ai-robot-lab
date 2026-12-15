"""D4 실습 — 클래스마다 재현율·정밀도를 내고, 틀린 검출 목록(error_cases.csv)을 만든다.

실행: python 3b_per_class.py [폴더]   (code/D4 폴더에서. 3_evaluate.py나 4_experiment.py가 만든 cases.csv를 읽는다)
      폴더를 안 주면 results. 예: python 3b_per_class.py exp/half
연습: 명령 끝에 sample (sample/results를 읽는다)
화면: 클래스마다 정답 물체 수, 정검출, 오분류, 미검출, 재현율, 모델이 그 클래스로 낸 검출 수, 정밀도. 가장 많이 헷갈린 짝.
결과: 폴더/per_class.txt. results 폴더로 실행하면 code/D4/error_cases.csv에 초록이 아닌 검출(없으면 점수가 가장 낮은 정검출 3개)을 적는다.
      error_cases.csv는 이미 있으면 덮어쓰지 않는다. 사진을 열어 원인을 말로 답할 때 이 목록을 본다.
"""

import csv
import sys
from collections import Counter
from pathlib import Path

from photo_dataset import PRACTICE, WORK_DIR, load_classes

ERROR_PATH = WORK_DIR / "error_cases.csv"


def read_cases(folder: Path) -> list[dict]:
    path = folder / "cases.csv"
    if not path.exists():
        raise SystemExit(f"{path.as_posix()}가 없습니다. 3_evaluate.py{' sample' if PRACTICE else ''}를 먼저 실행하세요 (실험 폴더면 4_experiment.py).")
    with path.open(encoding="utf-8") as f:
        return list(csv.DictReader(f))


def ratio(num: int, den: int) -> str:
    return f"{num / den:.2f}" if den else "—"


def per_class_lines(cases: list[dict], classes: dict[int, str]) -> list[str]:
    """클래스마다 한 줄. 재현율 = 정검출 ÷ 정답 물체 수, 정밀도 = 정검출 ÷ 모델이 그 클래스로 낸 검출 수."""
    kinds = Counter((int(c["true_class"]), c["kind"]) for c in cases)
    given = Counter(int(c["pred_class"]) for c in cases if c["kind"] != "미검출")
    lines = ["클래스\t정답\t정검출\t오분류\t미검출\t재현율\t모델이 낸 수\t정밀도"]
    for k, name in classes.items():
        right, wrong, miss = kinds[k, "정검출"], kinds[k, "오분류"], kinds[k, "미검출"]
        truth = right + wrong + miss
        lines.append(f"{k} {name}\t{truth}\t{right}\t{wrong}\t{miss}\t{ratio(right, truth)}\t{given[k]}\t{ratio(right, given[k])}")
    return lines


def worst_pair(cases: list[dict], classes: dict[int, str]) -> str:
    pairs = Counter((int(c["true_class"]), int(c["pred_class"])) for c in cases if c["kind"] == "오분류")
    if not pairs:
        return "오분류 없음"
    (true, pred), n = pairs.most_common(1)[0]
    return f"가장 많이 헷갈린 짝: 정답 {true} {classes[true]} → 모델 {pred} {classes[pred]} ({n}건)"


def write_error_cases(cases: list[dict], classes: dict[int, str]) -> None:
    """초록이 아닌 검출을 error_cases.csv에 적는다. 없으면 점수가 가장 낮은 정검출 3개."""
    if ERROR_PATH.exists():
        return
    wrong = [c for c in cases if c["kind"] != "정검출"]
    rows = wrong or sorted((c for c in cases if c["kind"] == "정검출"), key=lambda c: float(c["score"]))[:3]
    with ERROR_PATH.open("w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(["shot", "kind", "true_class", "pred_class", "score"])
        for c in rows:
            writer.writerow([c["shot"], c["kind"], classes.get(int(c["true_class"]), "—"), classes.get(int(c["pred_class"]), "—"), c["score"]])
    print(f"{ERROR_PATH.as_posix()}: {len(rows)}줄 ({'틀린 검출' if wrong else '틀린 검출이 없어 점수가 가장 낮은 정검출'})")


def main() -> None:
    args = [a for a in sys.argv[1:] if a != "sample"]
    folder = Path(args[0]) if args else WORK_DIR / "results"
    if args and PRACTICE:
        folder = WORK_DIR / folder
    classes, cases = load_classes(), read_cases(folder)
    lines = per_class_lines(cases, classes) + ["", worst_pair(cases, classes)]
    print(f"[{folder.as_posix()}]")
    print("\n".join(lines))
    (folder / "per_class.txt").write_text("\n".join(lines) + "\n", encoding="utf-8")
    if folder.name == "results":
        write_error_cases(cases, classes)


if __name__ == "__main__":
    main()
