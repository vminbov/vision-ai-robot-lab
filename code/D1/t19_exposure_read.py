"""D1 t19 — 카메라에 설정된 3D 노출 값을 읽기만 한다. 값은 바꾸지 않는다.

실행: python t19_exposure_read.py
- 값을 바꿀 때는 Mech-Eye Viewer를 쓴다. 코드로 바꾸면 다른 조의 촬영에도 영향이 남을 수 있다.
"""

from pathlib import Path

from mecheye.area_scan_3d_camera import Camera, Scanning3DExposureSequence
from mecheye.area_scan_3d_camera_utils import find_and_connect
from mecheye.shared import show_error

if "_" * 4 in Path(__file__).read_text(encoding="utf-8"):  # 카메라에 연결하기 전에 멈춘다
    raise SystemExit("빈칸을 먼저 채우세요. 카메라에 연결하기 전에 확인합니다.")

camera = Camera()
if not find_and_connect(camera):
    raise SystemExit("카메라에 연결하지 못했습니다.")
try:
    user_set = camera.current_user_set()  # Viewer에서 지금 고른 파라미터 그룹
    # TODO(빈칸): 3D 노출 시간 목록의 파라미터 이름을 넣는다. 이름은 파라미터 클래스의 .name에 있다.
    error, sequence = user_set.get_float_array_value(Scanning3DExposureSequence.name)
    if not error.is_ok():
        show_error(error)
    else:
        print("3D 노출 시간 목록 (ms):", list(sequence))
        print("노출 횟수:", len(sequence))
finally:
    camera.disconnect()
