"""D7 전용 가상 경로. 설정 파일을 바꾸거나 동작 기록을 쓰지 않는다."""
import importlib
from dataclasses import replace


def main():
    lab = importlib.import_module("2_move_path")
    raw, offset, target, place, name, label, limits = lab.load_inputs(False, False, None)
    if not limits.practice or not raw.get("practice"):
        raise SystemExit("연습용 robot.json과 base_target.json이 필요합니다.")
    # 연습용 플랜지 도달 범위에 맞춘 예시. 이 프로세스에서만 적용한다.
    from unittest.mock import patch
    with patch.object(lab, "SAFE_Z_MM", 175.0):
        preview(lab, raw, offset, target, place, name, label, limits)


def preview(lab, raw, offset, target, place, name, label, limits):
    x, y, (low, high) = limits.workspace_mm
    limits = replace(limits, workspace_mm=(x, y, (low, min(high, lab.SAFE_Z_MM))))
    print("연습 전용 3D 미리보기 | 이동·복귀 높이 175 mm | 실제 로봇 연결 없음")
    path = lab.checked_path(raw, target, offset, place, name, label, limits)
    robot = lab.robot_io.connect(False, limits)
    try:
        if not lab.show_simulation(robot, False, limits, path):
            raise SystemExit("전체 경로를 표시하지 못했습니다.")
    finally:
        robot.close()


if __name__ == "__main__":
    main()
