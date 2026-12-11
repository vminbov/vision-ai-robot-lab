"""D1 3_depth_to_ply — depth map 전체를 점군(픽셀마다 (X, Y, Z) 3차원 점 하나씩 찍은 점들의 집합)으로 바꿔 PLY 파일로 저장하고, open3d 창에서 돌려 본다.

실행: python 3_depth_to_ply.py   (카메라로 한 장 찍는다. Viewer 연결을 끊어 둔다)
연습: python 3_depth_to_ply.py sample   (카메라 없이. python 0_make_sample.py가 만든 captures/sample의 연습 영상과 연습 내부 파라미터를 쓴다)
결과: captures/cloud.ply (내가 depth map으로 계산한 점군), captures/cloud_sdk.ply (같은 촬영에서 카메라 SDK가 준 점군)
      연습이면 captures/sample/cloud.ply만 만든다
- PLY: 점마다 X, Y, Z와 색을 적는 점군 파일 형식이다.
- 빈칸 1은 t10_grid.py, 빈칸 2는 t09_to_xyz.py와 같은 줄이다.
"""

import sys
from pathlib import Path

import cv2
import numpy as np
import open3d as o3d

if "_" * 4 in Path(__file__).read_text(encoding="utf-8"):
    raise SystemExit("빈칸 두 곳을 먼저 채우세요. 빈칸 1은 t10_grid.py, 빈칸 2는 t09_to_xyz.py와 같습니다.")

PRACTICE = len(sys.argv) > 1 and sys.argv[1] == "sample"
CAP = Path("captures/sample") if PRACTICE else Path("captures")
PRACTICE_K = {"fx": 1200.0, "fy": 1200.0, "cx": 640.0, "cy": 512.0}  # 연습 내부 파라미터 (t09와 같은 값)


def capture():
    """카메라로 한 장 찍어 컬러, depth map, SDK 점군, depth map의 내부 파라미터를 돌려준다."""
    from mecheye.area_scan_3d_camera import Camera, CameraIntrinsics, Frame2DAnd3D
    from mecheye.area_scan_3d_camera_utils import find_and_connect
    from mecheye.shared import show_error

    camera = Camera()
    if not find_and_connect(camera):
        raise SystemExit("카메라에 연결하지 못했습니다. 카메라가 없으면 python 3_depth_to_ply.py sample로 연습합니다.")
    try:
        intrinsics = CameraIntrinsics()
        status = camera.get_camera_intrinsics(intrinsics)
        if status.is_ok():
            frame = Frame2DAnd3D()
            status = camera.capture_2d_and_3d(frame)
        if not status.is_ok():
            show_error(status)
            raise SystemExit(1)
        m = intrinsics.depth.camera_matrix  # (u, v)와 Z가 depth map 기준이라 depth map의 값을 쓴다
        k = {"fx": m.fx, "fy": m.fy, "cx": m.cx, "cy": m.cy}
        color = frame.frame_2d().get_color_image().data()  # H x W x 3, uint8 (BGR)
        depth = frame.frame_3d().get_depth_map().data()  # H x W, float32, mm
        sdk = frame.frame_3d().get_untextured_point_cloud().data()  # H x W x 3, float32, mm. 빈 픽셀은 NaN
    finally:
        camera.disconnect()
    return color, depth, sdk, k


def load_sample():
    if not (CAP / "depth.tiff").exists():
        raise SystemExit(f"{(CAP / 'depth.tiff').as_posix()}가 없습니다. python 0_make_sample.py를 먼저 실행하세요. 터미널이 code/D1 폴더인지도 확인하세요.")
    color = cv2.imread(str(CAP / "color.png"))
    depth = cv2.imread(str(CAP / "depth.tiff"), cv2.IMREAD_UNCHANGED)  # float32, mm
    return color, depth, None, PRACTICE_K


def to_xyz(depth, k):
    """depth map (H, W)를 점 배열 (H, W, 3)으로 바꾼다. 빈 픽셀 자리는 NaN이 된다."""
    h, w = depth.shape
    # TODO(빈칸 1): 픽셀마다 가로 번호 u와 세로 번호 v를 depth와 같은 모양으로 만든다 (t10).
    u, v = np.meshgrid(np.arange(w), np.arange(h))
    # TODO(빈칸 2): 카메라 좌표 X(mm). 아래 Y 줄과 모양이 같다 (t09).
    x = (u - k["cx"]) * depth / k["fx"]
    y = (v - k["cy"]) * depth / k["fy"]
    return np.stack([x, y, depth], axis=-1)


def save_ply(path, xyz, color):
    """잰 픽셀의 점만 모아 색과 함께 PLY로 저장하고, open3d 점군을 돌려준다."""
    valid = np.isfinite(xyz).all(axis=-1) & (xyz[..., 2] > 0)
    cloud = o3d.geometry.PointCloud()
    cloud.points = o3d.utility.Vector3dVector(xyz[valid].astype(np.float64))
    if color is not None:
        cloud.colors = o3d.utility.Vector3dVector(color[valid][:, ::-1] / 255.0)  # BGR → RGB, 0~1
    o3d.io.write_point_cloud(str(path), cloud)
    print(f"저장: {path.as_posix()} (점 {valid.sum():,}개, 픽셀 {valid.size:,}개 중 {valid.mean():.1%})")
    return cloud


def compare(xyz, sdk):
    """같은 픽셀에서 내가 계산한 점과 SDK 점의 거리(mm)를 출력한다."""
    both = np.isfinite(xyz).all(axis=-1) & np.isfinite(sdk).all(axis=-1)
    if not both.any():
        print("SDK 점군과 겹치는 점이 없습니다. 강사에게 알려 주세요.")
        return
    gap = np.linalg.norm(xyz[both] - sdk[both], axis=-1)
    print(f"SDK 점군과 같은 픽셀끼리 거리: 중앙값 {np.median(gap):.3f} mm, 최댓값 {gap.max():.3f} mm (점 {both.sum():,}개)")


def main() -> None:
    color, depth, sdk, k = load_sample() if PRACTICE else capture()
    print(f"내부 파라미터: fx {k['fx']:.1f}  fy {k['fy']:.1f}  cx {k['cx']:.1f}  cy {k['cy']:.1f}")
    xyz = to_xyz(depth, k)
    CAP.mkdir(parents=True, exist_ok=True)
    cloud = save_ply(CAP / "cloud.ply", xyz, color)
    if sdk is not None:
        save_ply(CAP / "cloud_sdk.ply", sdk, color)
        compare(xyz, sdk)
    print("open3d 창: 왼쪽 버튼 끌기 = 돌리기, 휠 = 확대·축소, q = 닫기")
    o3d.visualization.draw_geometries([cloud], window_name="cloud.ply")


if __name__ == "__main__":
    main()
