"""JEGK-4276 offline geometry check. No device connection, commands or log writes."""
import importlib
import json
from pathlib import Path
import sys
import numpy as np
import robot_io

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "D3"))
import robot_view as view

home = importlib.import_module("1_save_home")
trial = importlib.import_module("3_move_above")
TCP = np.array([0., 0., 1.])
# Closed jaws, measured from mounting face. Adapter concentricity unverified.
# Provisional closed length from two heights (450 - 261), not a sum of plate thicknesses.
TIP = np.array([0., 0., 450. - 261.])


def shift(t, local):
    result = t.copy()
    result[:3, 3] += t[:3, :3] @ local
    return result


def floor_report(flange):
    import cv2
    k = json.loads(Path("intrinsics.json").read_text(encoding="utf8"))
    t = np.array(json.loads(Path("T_base_cam.json").read_text(encoding="utf8"))["T_base_cam"])
    for name in ("floor", "scene"):
        path = Path("../D5/captures") / (name + "_depth.tiff")
        if not path.exists():
            continue
        depth = cv2.imread(str(path), cv2.IMREAD_UNCHANGED)
        v,u = np.where(np.isfinite(depth) & (depth > 0))
        z = depth[v,u]
        x,y,h = t[:3,:3] @ np.array([(u-k["cx"])*z/k["fx"], (v-k["cy"])*z/k["fy"], z]) + t[:3,3,None]
        local = h[np.hypot(x-flange[0,3],y-flange[1,3]) < 20.]
        if local.size:
            print(name, "median Z within 20 mm of flange XY:", round(float(np.median(local)),2))
    print("Read-only estimate. Scene may contain objects. No Z correction applied.")


def main():
    if sys.argv[1:]:
        raise SystemExit("Offline only. No arguments accepted.")
    limits = robot_io.load_limits()

    dh = view.load_dh()
    joints = limits.home_joints_deg
    flange = view.link_frames(dh, joints)[6]
    tcp = home.pose_matrix(limits.home_pose)
    expected = shift(flange, TCP)
    stale = not np.allclose(expected, tcp, atol=.1, rtol=0)
    print("Saved TCP / expected TCP:", tcp[:3, 3], expected[:3, 3])
    if stale:
        print("STALE HOME: inspect TCP and re-save home. No path check.")
    print("Height hypotheses: flange to tip mm, home tip Z mm")
    for length in [177., 189.]:
        print(length, round(float(shift(flange, [0,0,length])[2,3]),2))
    floor_report(flange)
    if stale or not Path("base_target.json").is_file():
        return
    target = json.loads(Path("base_target.json").read_text(encoding="utf-8"))
    if not np.isclose(limits.tool_offset_mm, TIP[2] - TCP[2]):
        raise SystemExit("Unexpected Z offset.")
    print("OFFLINE: closed, concentric jaws assumed. No collision or load check.")
    print("Home tip XYZ", shift(tcp, TIP-TCP)[:3, 3])
    print("Configured tip Z bounds", limits.workspace_mm[2])
    for rotation in [(-180,0,-90), (0,0,0), (12,-27,63), (-180,0,40)]:
        t = home.pose_matrix(robot_io.Pose(0,0,0,rotation))
        np.testing.assert_allclose(shift(shift(t,TCP-TIP),TIP-TCP),t,atol=1e-9)
    for label,z in [("above",target["z_mm"]+trial.CLEARANCE_MM),("lift",limits.workspace_mm[2][1])]:
        pose = robot_io.Pose(target["x_mm"],target["y_mm"],z,limits.tool_rotation_deg)
        robot_io.check_pose(limits,pose,trial.SPEED_MM_S)
        tip = home.pose_matrix(pose)
        old = home.pose_matrix(robot_io.to_flange(limits,pose))
        corrected = shift(tip,TCP-TIP)
        print(label,"tip",tip[:3,3],"TCP model",corrected[:3,3],"delta",np.round(corrected[:3,3]-old[:3,3],3))
        path,done = view.linear_steps(dh,joints,shift(corrected,-TCP))
        if not done:
            raise SystemExit("IK incomplete: "+label)
        joints = path[-1]
        predicted = shift(view.link_frames(dh,joints)[6],TIP)
        print("IK samples",len(path),"tip residual mm",round(float(np.linalg.norm(predicted[:3,3]-tip[:3,3])),4))
    # Joint interpolation is illustrative, not the controller trajectory.
    back = view.joint_path(joints,np.asarray(limits.home_joints_deg))
    xyz = np.array([shift(view.link_frames(dh,j)[6],TIP)[:3,3] for j in back])
    print("Illustrative joint return tip Z range",np.round([xyz[:,2].min(),xyz[:,2].max()],2))
    if xyz[:,2].max() > limits.workspace_mm[2][1]+.1:
        print("REVIEW: joint return exceeds configured Cartesian Z ceiling.")
    print("Controller trajectory and hardware not tested.")


if __name__ == "__main__":
    main()
