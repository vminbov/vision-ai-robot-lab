"""D7 — 움직이기 전에 화면 속 HCR-3A(D3 robot_view.py)로 경로를 구간마다 보여 준다. 로봇에 명령을 보내지 않는다.

쓰는 곳: 2_move_path.py가 실제 장비(real)에서는 Enter를 받기 전에, 연습에서는 sim을 붙였을 때 부른다. 빈칸이 없다.
- 구간 8개: 홈 포즈 → 1 → 2 → 3 → 4 → 5 → 6(직선) → 작업 범위 Z 위쪽 끝까지 곧게 → 홈 포즈(관절 이동). robot_io.move_to, move_home과 같은 순서다
- 창에서 Space나 →를 누르면 다음 구간, ←는 앞 구간이다. 창을 닫으면(Q) 2_move_path.py가 이어 간다
- 주황 점은 손가락 끝이 가는 길, 회색 공 두 개는 물체 윗면과 놓을 곳 윗면이다. 작업대와 다른 물건은 그리지 않는다
- JEGK-4276 CAD는 저장된 개방 자세 그대로 표시한다. 파란 점은 경로 기준점이며 실제 접촉이나 충돌을 판정하지 않는다.
- CAD 파일이 없으면 기존 단순 형상으로 표시한다.
- 그릴 수 없으면(D3 폴더나 open3d가 없음, 모델이 이 로봇과 맞지 않음) 이유를 한 줄 출력하고 False를 돌려준다
- 화면 속 로봇은 비공식 모델이다. 이동 전 검사와 비상정지 옆 사람을 대신하지 않는다
필요: ../D3/robot_view.py, ../D3/robot_model/hcr3a.npz, open3d
"""

import importlib.util
import sys
from pathlib import Path

import numpy as np

D3_DIR = Path("../D3")
GRIPPER_PATH = Path("../D8/gripper_io.py")  # 턱 치수(JAW_…)를 읽는 곳
JAW_DRAW_LENGTH_MM = 28.0  # gripper_io.py의 JAW_LENGTH_MM을 재서 넣기 전에 그리는 턱 길이. 도면의 턱 막대 길이다
JAW_BASE_MM = 4.0  # 그림에서 몸체와 턱을 잇는 턱 받침의 두께. 실물 치수가 아니다
JAW_COLOR = (0.15, 0.15, 0.17)
GUIDE_COLOR = (0.10, 0.45, 0.85)  # 손가락 끝에서 턱으로 가는 선, 턱이 닿는 원
SIM_WINDOW = True  # 시뮬레이션 창이 멈추거나 「응답 없음」이 되는 노트북은 False로 바꾼다. 창만 안 뜨고 나머지는 그대로다


def load_view():
    """D3 robot_view 모듈. 쓸 수 없으면 이유를 출력하고 None을 돌려준다."""
    if not ((D3_DIR / "robot_view.py").exists() and (D3_DIR / "robot_model" / "hcr3a.npz").exists()):
        print("시뮬레이션: ../D3/robot_view.py나 ../D3/robot_model/hcr3a.npz가 없어 창을 띄우지 않습니다. git pull로 code 폴더를 다시 받으세요.")
        return None
    if importlib.util.find_spec("open3d") is None:
        print("시뮬레이션: open3d가 없어 창을 띄우지 않습니다(설치: python -m pip install open3d).")
        return None
    spec = importlib.util.spec_from_file_location("robot_view", D3_DIR / "robot_view.py")  # D3 폴더를 sys.path에 넣지 않는다(같은 이름 파일이 섞이지 않게)
    view = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(view)
    view.SHOW = SIM_WINDOW
    return view


def jaw_sizes():
    """D8 gripper_io.py의 턱 치수 (벌린 지름, 닫은 지름, 두께, 폭, 길이)(mm). 파일이 없거나 비어 있는 치수가 있으면 None."""
    module = sys.modules.get("gripper_io")  # D8에서 부르면 이미 읽어 둔 것을 쓴다
    if module is None:
        if not GRIPPER_PATH.exists():
            return None
        spec = importlib.util.spec_from_file_location("gripper_io", GRIPPER_PATH)
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
    sizes = (module.JAW_OPEN_DIAMETER_MM, module.JAW_CLOSED_DIAMETER_MM, module.JAW_THICK_MM, module.JAW_WIDTH_MM, module.JAW_LENGTH_MM or JAW_DRAW_LENGTH_MM)
    return None if any(size is None for size in sizes) else sizes


def jaw_angles(jaw_offset_deg: float) -> list[float]:
    """플랜지 좌표에서 세 턱이 도구 Z축 둘레로 놓인 각도(°). 턱은 120°마다 있다.

    끝단이 아래를 보면 도구 Z축이 베이스 Z축과 반대라서 도는 방향이 뒤집힌다. 부호를 바꿔야 베이스에서 본 첫 턱이 rz + jaw_offset_deg가 된다(D8 grasp_check.jaw_directions와 같다)."""
    return [-(jaw_offset_deg + n * 120.0) for n in range(3)]


CAD_PATH = Path(__file__).with_name("jegk_4276.npz")


def add_jegk(view, scene, tool_offset_mm, jaw_offset_deg):
    # JEGK-4276-3D-20241021.stp, mm. CAD (-X, Z, Y) → 플랜지 (X, Y, Z).
    # 장착면은 Z=0, 첫 턱은 +X. 링크 6에 붙이며 TCP 길이로 메시를 늘리지 않는다.
    colors = [(0.24, 0.27, 0.31), (0.62, 0.66, 0.70), (0.12, 0.15, 0.19)]
    rotation = view.pose_matrix((0, 0, 0, 0, 0, jaw_angles(jaw_offset_deg)[0]))
    meshes = []
    o3d = scene.o3d
    with np.load(CAD_PATH, allow_pickle=False) as data:
        for i in range(len(colors)):
            vertices = o3d.utility.Vector3dVector(data[f"v{i}"].astype(float))
            faces = o3d.utility.Vector3iVector(data[f"f{i}"])
            mesh = o3d.geometry.TriangleMesh(vertices, faces)
            meshes.append(mesh.transform(rotation))
    for mesh, color in zip(meshes, colors):
        scene.add_tool_shape(mesh, color)
    marker = o3d.geometry.TriangleMesh.create_sphere(7.0, 12)
    scene.add_tool_shape(marker.translate((0, 0, tool_offset_mm)), GUIDE_COLOR)
    print(f"JEGK-4276 CAD: 벌어진 턱 끝 167.1 mm, 파란 경로 기준점 {tool_offset_mm:g} mm (충돌 판정 없음)")


def add_gripper(view, scene, tool_offset_mm: float, jaw_offset_deg: float) -> bool:
    if tool_offset_mm <= 0:
        return False
    try:
        add_jegk(view, scene, tool_offset_mm, jaw_offset_deg)
        return True
    except (OSError, ValueError, KeyError, EOFError) as exc:
        print(f"그리퍼 CAD 로드 실패, 단순 형상 사용: {exc}")
    sizes = jaw_sizes()
    if sizes is None:
        return False
    open_d, closed_d, thick, width, length = sizes
    length = min(length, tool_offset_mm)
    shape = scene.o3d.geometry.TriangleMesh
    if tool_offset_mm > length:  # 몸체: 플랜지 면에서 턱이 시작하는 곳까지. 위에서 봐도 턱과 원이 보이게 가는 기둥으로 그린다
        body = shape.create_cylinder(closed_d / 2 + thick, tool_offset_mm - length)
        scene.add_tool_shape(body.translate((0.0, 0.0, (tool_offset_mm - length) / 2)), view.GRAY)
    for angle in jaw_angles(jaw_offset_deg):
        at_tip = view.pose_matrix((0.0, 0.0, tool_offset_mm, 0.0, 0.0, angle))  # 손가락 끝에서 이 턱 쪽을 X로 보는 자리
        jaw = shape.create_box(thick, width, length).translate((open_d / 2, -width / 2, -length))  # 안쪽 면이 벌린 원에 닿는다
        scene.add_tool_shape(jaw.transform(at_tip), JAW_COLOR)
        base = shape.create_box(open_d / 2 + thick, width, JAW_BASE_MM).translate((0.0, -width / 2, -length - JAW_BASE_MM))  # 몸체에서 턱까지
        scene.add_tool_shape(base.transform(at_tip), view.GRAY)
        line = shape.create_box(open_d / 2, 3.0, 3.0).translate((0.0, -1.5, -1.5))  # 세 턱 한가운데에서 이 턱까지
        scene.add_tool_shape(line.transform(at_tip), GUIDE_COLOR)
    for diameter in (open_d, closed_d):  # 턱 안쪽 면이 닿는 원: 다 벌렸을 때, 다 닫았을 때
        scene.add_tool_shape(shape.create_torus(diameter / 2, 1.8).translate((0.0, 0.0, tool_offset_mm)), GUIDE_COLOR)
    return True


def straight_parts(robot_io, robot, limits, path: list[tuple]):
    """(구간 이름들, 손가락 끝이 차례로 곧게 갈 자세들, 홈 포즈에서 출발하는가). Enter 뒤 실제로 움직이는 순서와 같다.

    홈 포즈가 아니면 require_home이 경유점으로 가지 않고 홈 포즈로 돌려놓은 뒤 멈춘다. 그때는 그 이동만 넣는다."""
    z_top = limits.workspace_mm[2][1]  # move_home이 먼저 곧게 올리는 높이
    if robot_io.at_home(robot, limits):
        last = path[-1][1]
        names = [f"홈 포즈 → 1 {path[0][0]}"] + [f"{n} → {n + 1} {path[n][0]}" for n in range(1, len(path))] + [f"{len(path)} → 작업 범위 Z 위쪽 끝까지 곧게"]
        return names, [*(pose for _, pose, _ in path), robot_io.Pose(last.x_mm, last.y_mm, z_top, last.rotation_deg)], True
    print("시뮬레이션: 로봇이 홈 포즈가 아닙니다. Enter를 누르면 경로 표대로 가지 않고, 창에 보이는 대로 홈 포즈로 돌아간 뒤 멈춥니다.")
    now = robot_io.to_tip(limits, robot.tool_pose())
    if now.z_mm >= z_top:
        return [], [], False
    return ["지금 자리 → 작업 범위 Z 위쪽 끝까지 곧게"], [robot_io.Pose(now.x_mm, now.y_mm, z_top, now.rotation_deg)], False


def segments(view, robot_io, robot, real: bool, limits, path: list[tuple]):
    """(구간 이름들, 구간마다의 관절값 목록, 플랜지에서 본 손가락 끝). 화면 속 로봇으로 그릴 수 없으면 None.

    곧게 가지 못하는 구간이 있으면 그 구간까지만 돌려주고 경고를 출력한다."""
    names, tips, from_home = straight_parts(robot_io, robot, limits, path)
    preview = view.Preview(real)
    if not real and limits.home_joints_deg is not None:
        preview.joints = np.asarray(limits.home_joints_deg, dtype=float)  # sim도 저장한 홈 관절값에 가까운 팔 모양으로 그린다(실제 로봇과 같은 쪽으로 굽은 답)
    found = preview.plan_paths(robot, [robot_io.to_flange(limits, pose) for pose in tips])  # 로봇에는 플랜지 자세를 보낸다(move_to와 같다)
    if found is None:
        return None
    paths, tool, done = found
    if done:
        start = paths[-1][-1] if paths else preview.read(robot, tell=False)[0]
        paths.append(view.joint_path(start, paths[0][0] if from_home else np.asarray(limits.home_joints_deg, dtype=float)))
        names.append("관절 이동으로 홈 포즈")
    else:
        tail = " 실제 로봇도 멈출 수 있으니 강사에게 알리세요." if real else ""
        print(f"시뮬레이션: 화면 속 로봇이 「{names[len(paths) - 1]}」 구간을 끝까지 곧게 가지 못합니다(팔이 닿지 않거나 관절이 갑자기 크게 도는 자리). 갈 수 있는 데까지만 보여 줍니다.{tail}")
    tip = np.eye(4)
    tip[2, 3] = limits.tool_offset_mm  # 손가락 끝은 플랜지에서 도구 Z축으로 그리퍼 길이만큼 나와 있다(robot_io.to_tip과 같다)
    return names[: len(paths)], paths, tool @ tip


def show(robot_io, robot, real: bool, limits, path: list[tuple], tops, jaw_offset_deg: float = 0.0) -> bool:
    """창을 띄워 경로를 구간마다 보여 준다. tops는 회색 공으로 그릴 점들(물체 윗면, 놓을 곳 윗면). 창을 보여 줬으면 True.

    jaw_offset_deg는 그리퍼 첫 턱이 도구 X축에서 돌아가 있는 각도다(2_move_path.py의 JAW_OFFSET_FROM_TOOL_X_DEG)."""
    view = load_view()
    if view is None:
        return False
    print("시뮬레이션: 화면 속 로봇으로 경로를 계산합니다. 몇 초 걸립니다.")
    found = segments(view, robot_io, robot, real, limits, path)
    if found is None:
        return False
    names, paths, tip = found
    scene = view.Scene(tip)
    add_gripper(view, scene, limits.tool_offset_mm, jaw_offset_deg)
    scene.add_axes()
    scene.add_dots([np.array(top, dtype=float) for top in tops], view.GRAY, 8.0)
    for joints in paths:
        scene.add_path(joints)
    if not real and len(paths) < len(path) + 2:
        print("3D 경로 일부만 표시합니다. 마지막 구간은 미완료입니다.")
        view.play_steps(scene, paths, names, "부분 경로 | Q = 종료")
        return False
    return view.play_steps(scene, paths, names, "움직이기 전 시뮬레이션: Space = 다음 구간, 창을 닫으면 이어 간다")


if __name__ == "__main__":
    # python path_sim.py: 경로 계산 없이 그리퍼와 기준점만 확인한다.
    import json
    import open3d as o3d
    from types import SimpleNamespace

    config = Path(__file__).resolve().parents[1] / "D6" / "robot.json"
    length = json.loads(config.read_text(encoding="utf-8"))["tool_offset_mm"]
    parts = []
    display = SimpleNamespace(o3d=o3d, add_tool_shape=lambda mesh, color: parts.append(
        mesh.paint_uniform_color(color).compute_vertex_normals()))
    add_jegk(load_view(), display, length, 0.0)
    o3d.visualization.draw_geometries(parts, window_name="JEGK-4276 | flange +Z",
                                     front=[0.8, -0.6, 0.35], up=[0, 0, -1],
                                     lookat=[0, 0, 84], zoom=0.75)
