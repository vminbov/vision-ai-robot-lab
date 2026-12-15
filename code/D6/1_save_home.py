"""D6 실습 1 — 지금 로봇 자세를 홈 포즈로 robot.json에 저장하고, 홈 포즈의 T_base_cam.json을 만든다.

홈 포즈 = 사진을 찍는 자세. 카메라가 로봇 손목에 달려 있어 로봇이 움직이면 카메라도 움직인다.
그래서 D1~D5 사진, 바닥 depth, D4 모델, T_base_cam은 모두 한 자세(홈 포즈)에서 찍고 계산한 것이어야 한다.
강사가 펜던트로 카메라가 작업대를 수직으로 내려다보고 작업 범위가 화면에 다 들어오는 자세를 잡아 두었다(D1 화면으로 확인).

  T_base_cam = T_base_tool(홈 포즈) @ T_tool_cam
    T_base_tool  끝단 → 베이스. 홈 포즈의 끝단 위치(x, y, z mm)와 자세(rx, ry, rz °)로 만든다
    T_tool_cam   카메라 → 끝단. 손-눈 보정 결과로, 실습실에서는 강사가 준다. 카메라를 다시 달지 않으면 바뀌지 않는다

실행: python 1_save_home.py         연습 로봇이 서 있는 자세로 저장
      python 1_save_home.py real    실습실 로봇 (상태만 읽는다. 로봇은 움직이지 않고 펜던트 스크립트도 필요 없다)
확인: 끝단이 수직으로 아래를 보는지(VERTICAL_TOL_DEG). 기울어 있으면 저장하지 않는다
필요: robot.json, T_tool_cam.json (연습이면 0_make_sample.py가 만든다. 실습실이면 강사에게 받아 둔다. 이동 성분은 mm)
결과: robot.json의 home_joints_deg, home_tool_pose와 T_base_cam.json
연습 실행(인자 없음)은 실습실 값 파일(practice가 false인 robot.json, T_base_cam.json)을 덮어쓰지 않는다. 화면에 계산만 보여 준다.
홈 포즈를 바꾸면 D5 바닥 depth, D3 사진, D4 모델을 새 자세에서 다시 만들어야 한다. 그래서 수업 중에는 바꾸지 않는다.
"""

import json
import math
import sys
from pathlib import Path

import numpy as np

import robot_io

TOOL_CAM_PATH = Path("T_tool_cam.json")
EXTRINSIC_PATH = Path("T_base_cam.json")
VERTICAL_TOL_DEG = 2.0  # 끝단 Z축이 바로 아래(−Z)에서 이 각도 안이면 수직으로 본다
TOOL_CAM_MIN_MM = 10.0  # 카메라는 끝단에서 이보다 멀리 달려 있다. 이동 성분이 모두 이보다 작으면 m 단위로 적힌 것으로 본다


def pose_matrix(pose: robot_io.Pose) -> np.ndarray:
    """끝단 위치·자세 → 4×4 T_base_tool. 자세는 베이스 X, Y, Z축 차례로 rx, ry, rz만큼 돈다(R = Rz @ Ry @ Rx)."""
    rx, ry, rz = (math.radians(a) for a in pose.rotation_deg)
    cx, sx, cy, sy, cz, sz = math.cos(rx), math.sin(rx), math.cos(ry), math.sin(ry), math.cos(rz), math.sin(rz)
    r_x = np.array([[1, 0, 0], [0, cx, -sx], [0, sx, cx]])
    r_y = np.array([[cy, 0, sy], [0, 1, 0], [-sy, 0, cy]])
    r_z = np.array([[cz, -sz, 0], [sz, cz, 0], [0, 0, 1]])
    t = np.eye(4)
    t[:3, :3] = r_z @ r_y @ r_x
    t[:3, 3] = (pose.x_mm, pose.y_mm, pose.z_mm)
    return t


def load_tool_cam() -> tuple[np.ndarray, bool]:
    if not TOOL_CAM_PATH.exists():
        raise SystemExit("T_tool_cam.json이 없습니다. 연습이면 python 0_make_sample.py, 실습실이면 강사에게 손-눈 보정 결과를 받으세요.")
    data = json.loads(TOOL_CAM_PATH.read_text(encoding="utf-8"))
    t = np.array(data.get("T_tool_cam"), dtype=float)
    if t.shape != (4, 4) or not np.allclose(t[3], [0, 0, 0, 1]):
        raise SystemExit("T_tool_cam은 4×4 행렬이고 마지막 줄이 [0, 0, 0, 1]이어야 합니다.")
    if not np.allclose(t[:3, :3] @ t[:3, :3].T, np.eye(3), atol=1e-3) or not np.isclose(np.linalg.det(t[:3, :3]), 1.0, atol=1e-3):
        raise SystemExit("T_tool_cam의 방향 R(왼쪽 위 3×3)이 회전 행렬이 아닙니다.")
    if np.abs(t[:3, 3]).max() < TOOL_CAM_MIN_MM:
        raise SystemExit(f"T_tool_cam의 이동 성분이 모두 {TOOL_CAM_MIN_MM:.0f}보다 작습니다. m 단위로 보입니다. 이동 성분이 mm인 T_tool_cam.json을 강사에게 받으세요. 저장하지 않았습니다.")
    return t, data.get("practice") is not False


def tilt_deg(t_base_tool: np.ndarray) -> float:
    """끝단 Z축과 바로 아래(−Z) 사이 각도(°)."""
    return math.degrees(math.acos(max(-1.0, min(1.0, -t_base_tool[2, 2]))))


def save_home(real: bool, limits: robot_io.Limits, joints: tuple[float, ...], pose: robot_io.Pose, t_base_cam: np.ndarray, tool_cam_practice: bool) -> None:
    """robot.json에 홈 포즈를, T_base_cam.json에 행렬을 저장한다. 연습 실행은 실습실 값 파일(practice가 true가 아닌 것)을 덮지 않는다."""
    robot_path = robot_io.ROBOT_PATH
    data = json.loads(robot_path.read_text(encoding="utf-8"))
    old_ext = json.loads(EXTRINSIC_PATH.read_text(encoding="utf-8")) if EXTRINSIC_PATH.exists() else {}
    keep_robot = not real and data.get("practice") is not True
    keep_ext = not real and old_ext.get("practice") is False
    kept = [p.as_posix() for p, keep in ((robot_path, keep_robot), (EXTRINSIC_PATH, keep_ext)) if keep]
    saved = []
    if not keep_robot:
        if limits.home_joints_deg is not None and max(abs(a - b) for a, b in zip(joints, limits.home_joints_deg)) > robot_io.HOME_TOL_DEG:
            print("홈 포즈가 바뀌었습니다. D5 바닥 depth, D3 사진, D4 모델을 새 홈 포즈에서 다시 만들어야 합니다.")
        data["home_joints_deg"] = [round(a, 3) for a in joints]
        data["home_tool_pose"] = [round(a, 2) for a in (pose.x_mm, pose.y_mm, pose.z_mm, *pose.rotation_deg)]
        robot_path.write_text(json.dumps(data, ensure_ascii=False, indent=2), encoding="utf-8")
        saved.append(f"{robot_path.as_posix()} (home_joints_deg, home_tool_pose)")
    if not keep_ext:
        practice = (not real) or tool_cam_practice
        EXTRINSIC_PATH.write_text(json.dumps({"practice": practice, "T_base_cam": t_base_cam.tolist()}, indent=2), encoding="utf-8")
        saved.append(EXTRINSIC_PATH.as_posix())
    if saved:
        print(f"저장: {', '.join(saved)}")
    if kept:
        print(f"저장하지 않음: {', '.join(kept)} (실습실 값 파일입니다. 연습 자세의 값으로 덮지 않습니다. 실습실 로봇에서 저장하려면 python 1_save_home.py real)")


def main() -> None:
    if sys.argv[1:] not in ([], ["real"]):
        raise SystemExit(f"모드는 소문자 real만 쓴다. '{' '.join(sys.argv[1:])}'는 쓸 수 없다. 연습은 python 1_save_home.py, 실습실은 python 1_save_home.py real")
    real = sys.argv[1:] == ["real"]
    if not Path("1_save_home.py").exists():
        raise SystemExit("터미널이 code/D6 폴더가 아닙니다. cd code/D6로 옮긴 뒤 다시 실행하세요.")
    limits = robot_io.load_limits()
    t_tool_cam, tool_cam_practice = load_tool_cam()
    if real and tool_cam_practice:
        raise SystemExit("T_tool_cam.json이 연습 파일입니다. 강사에게 실습실 손-눈 보정 결과를 받으세요.")

    pose, joints = robot_io.read_now(real, limits)
    t_base_tool = pose_matrix(pose)
    print(f"지금 끝단: X {pose.x_mm:.1f}  Y {pose.y_mm:.1f}  Z {pose.z_mm:.1f} mm  자세 ({', '.join(f'{a:.1f}' for a in pose.rotation_deg)})°")
    print(f"지금 관절: ({', '.join(f'{a:.1f}' for a in joints)})°")
    tilt = tilt_deg(t_base_tool)
    if tilt > VERTICAL_TOL_DEG:
        raise SystemExit(f"끝단이 수직에서 {tilt:.1f}° 기울어 있습니다(허용 {VERTICAL_TOL_DEG:.0f}°). 강사가 펜던트로 rx 180, ry 0에 맞춘 뒤 다시 실행하세요. 저장하지 않았습니다.")
    print(f"수직 확인: 끝단 Z축이 바로 아래에서 {tilt:.1f}° (허용 {VERTICAL_TOL_DEG:.0f}°)")

    t_base_cam = np.round(t_base_tool @ t_tool_cam, 6) + 0.0  # + 0.0은 -0.0을 0.0으로 바꾼다
    print("T_base_cam = T_base_tool(홈) @ T_tool_cam")
    print(np.array2string(t_base_cam, precision=3, suppress_small=True))
    print(f"카메라 위치(베이스): X {t_base_cam[0, 3]:.1f}  Y {t_base_cam[1, 3]:.1f}  Z {t_base_cam[2, 3]:.1f} mm")

    save_home(real, limits, joints, pose, t_base_cam, tool_cam_practice)


if __name__ == "__main__":
    main()
