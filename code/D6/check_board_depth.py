"""One camera-only check at saved home. Never updates calibration or D5 files."""
from pathlib import Path
import sys
import json
from datetime import datetime
import numpy as np
import cv2

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT.parent / "D9"))
import calib


def compare(color, depth):
    if color.shape[:2] != depth.shape:
        raise ValueError("Color/depth sizes differ")
    k = json.loads((ROOT / "intrinsics.json").read_text(encoding="utf8"))
    K = np.array([[k["fx"], 0., k["cx"]], [0., k["fy"], k["cy"]], [0., 0., 1.]])
    T = np.array(json.loads((ROOT / "T_base_cam.json").read_text(encoding="utf8"))["T_base_cam"])
    board = calib.load_board(ROOT.parent / "D9" / "calib_board.json")
    gray = cv2.cvtColor(color, cv2.COLOR_BGR2GRAY)
    points = calib._charuco_points(gray, board)
    B = calib.find_board(gray, board, K)
    if points is None or B is None:
        raise ValueError("Board not found. Show full pattern and retry.")
    obj, uv, _ = points
    rays = (np.c_[uv.reshape(-1,2), np.ones(len(obj))] @ np.linalg.inv(K).T)
    normal = B[:3,2]
    zs = (normal @ B[:3,3]) / (rays @ normal)
    color_z, depth_z, errors = [], [], []
    for (u,v), ray, z in zip(uv.reshape(-1,2), rays, zs):
        x,y = round(float(u)),round(float(v))
        patch = depth[max(0,y-9):y+10, max(0,x-9):x+10]
        vals = patch[np.isfinite(patch) & (patch>0)]
        if len(vals)<30:
            continue
        d = float(np.median(vals))
        color_z.append(float(T[2,:3] @ (ray*z)+T[2,3]))
        depth_z.append(float(T[2,:3] @ (ray*d)+T[2,3]))
        errors.append(d-z)
    if len(errors)<6:
        raise ValueError("Insufficient valid depth. Check glare and board visibility.")
    return dict(corners=len(obj), valid=len(errors),
                board_color_base_z_mm=float(np.median(color_z)),
                board_depth_base_z_mm=float(np.median(depth_z)),
                depth_minus_color_cam_mm=float(np.median(errors)),
                median_abs_gap_mm=float(np.median(np.abs(errors))))


def main():
    from mecheye.area_scan_3d_camera import Camera, Frame2DAnd3D
    from mecheye.area_scan_3d_camera_utils import find_and_connect
    camera=Camera()
    if not find_and_connect(camera):
        raise SystemExit("Camera connection failed")
    try:
        frame=Frame2DAnd3D()
        if not camera.capture_2d_and_3d(frame).is_ok():
            raise SystemExit("Camera capture failed")
        color=frame.frame_2d().get_color_image().data().copy()
        depth=frame.frame_3d().get_depth_map().data().copy()
    finally:
        camera.disconnect()
    folder=ROOT / "captures" / datetime.now().strftime("board_check_%Y%m%d_%H%M%S_%f")
    folder.mkdir(parents=True)
    print(folder)
    if not cv2.imwrite(str(folder/"color.png"),color) or not cv2.imwrite(str(folder/"depth.tiff"),depth):
        raise SystemExit("Image save failed")
    report=json.dumps(compare(color,depth),indent=2)
    (folder/"report.json").write_text(report,encoding="utf8")
    print(report)


if __name__=="__main__":
    main()
