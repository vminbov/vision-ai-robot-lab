import importlib
import cv2
from mecheye.area_scan_3d_camera import Camera, Frame2D
from mecheye.area_scan_3d_camera_utils import find_and_connect
from mecheye.shared import show_error

hand = importlib.import_module("0_handeye")
calib = hand.calib


def main():
    board = hand.team_board()
    k = hand.camera_matrix()
    home = calib._d6_save_home()
    ip = home.lab_robot_json()[0]["ip"]
    count = len(calib.load_pairs(hand.PAIR_DIR))
    camera = Camera()
    if not find_and_connect(camera):
        raise SystemExit("Camera connection failed")
    title = "D6 Hand-eye"
    try:
        cv2.namedWindow(title, cv2.WINDOW_NORMAL)
        cv2.resizeWindow(title, 960, 720)
        message = "Stop robot before capture"
        shoot = False
        while True:
            frame = Frame2D()
            status = camera.capture_2d(frame)
            if not status.is_ok():
                show_error(status)
                return
            color = frame.get_color_image().data().copy()
            transform = calib.find_board(cv2.cvtColor(color, cv2.COLOR_BGR2GRAY), board, k)
            found = transform is not None
            if shoot:
                if found:
                    pose, joints = home.read_real(ip)
                    pose = home.tcp_to_flange(pose)
                    name = calib.save_pair([pose.x_mm, pose.y_mm, pose.z_mm, *pose.rotation_deg],
                                           transform, color, hand.PAIR_DIR, joints)
                    count += 1
                    message = f"Saved {name}   J6 {joints[5]:.1f} deg"
                else:
                    message = "Board missed - NOT saved"
                print(message, flush=True)
            view = color.copy()
            cv2.rectangle(view, (0, 0), (view.shape[1], 82), (20, 20, 20), -1)
            label = "Board detected" if found else "Board missing"
            cv2.putText(view, f"{label} | {count} pairs | SPACE: capture | Q: quit",
                        (10, 31), 0, .8, (60,255,80) if found else (50,60,255), 2)
            cv2.putText(view, message, (10, 68), 0, .8, (255,255,255), 2)
            cv2.imshow(title, view)
            key = cv2.waitKey(10) & 255
            if key in (27, 81, 113) or cv2.getWindowProperty(title, cv2.WND_PROP_VISIBLE) < 1:
                break
            shoot = key == 32
    finally:
        camera.disconnect()
        cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
