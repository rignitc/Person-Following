#!/usr/bin/env python3
"""
AprilTag follower for a plain RGB camera (USB webcam / Arducam on the laptop now,
Picamera2 on the Pi later). Same control logic as aruco_follow_cam.py, but the
detection and pose come from the real AprilTag detector (pupil-apriltags).

You need:
- camera_calib.npz from calibrate_camera.py (same resolution + focus as here)
- the tag size: --size is the side of the OUTER BLACK square, in meters

Setup:
    pip install pupil-apriltags opencv-python numpy

Usage:
    python3 apriltag_follow.py --make-marker 7                  # writes tag36h11_7.png
    python3 apriltag_follow.py --source 2 --id 7 --size 0.15
    python3 apriltag_follow.py --source 2 --id 7 --size 0.15 --decimate 2   # faster
    python3 apriltag_follow.py --picamera2 --lens-position 0.5 --no-display # on the Pi

send_cmd() only prints v and w. Swap it for a ROS 2 Twist publisher later.
"""
import argparse
import math
import time

import cv2
import numpy as np
from pupil_apriltags import Detector


def rotate_frame(frame, degrees):
    """Rotate a BGR frame clockwise by 0, 90, 180, or 270 degrees."""
    if degrees == 0:
        return frame
    if degrees == 90:
        return cv2.rotate(frame, cv2.ROTATE_90_CLOCKWISE)
    if degrees == 180:
        return cv2.rotate(frame, cv2.ROTATE_180)
    if degrees == 270:
        return cv2.rotate(frame, cv2.ROTATE_90_COUNTERCLOCKWISE)
    raise ValueError(f"Unsupported rotation angle: {degrees}")


def make_marker(marker_id, px=800):
    """tag36h11 image via OpenCV's AprilTag dictionary (8x8 cells incl. black border)."""
    dictionary = cv2.aruco.getPredefinedDictionary(cv2.aruco.DICT_APRILTAG_36h11)
    img = cv2.aruco.generateImageMarker(dictionary, marker_id, px)
    img = cv2.copyMakeBorder(img, px // 8, px // 8, px // 8, px // 8,
                             cv2.BORDER_CONSTANT, value=255)  # white margin needed
    name = f"tag36h11_{marker_id}.png"
    cv2.imwrite(name, img)
    print(f"wrote {name}. Print it so the OUTER BLACK square matches --size.")


def send_cmd(v, w):
    """Replace with a ROS 2 Twist publisher (linear.x = v, angular.z = w)."""
    print(f"cmd: v={v:+.2f} m/s  w={w:+.2f} rad/s")


def open_source(args):
    """Return (read_fn, close_fn). read_fn() -> (ok, BGR frame)."""
    if args.picamera2:
        from picamera2 import Picamera2
        from libcamera import controls
        cam = Picamera2()
        cam.configure(cam.create_video_configuration(
            main={"size": (args.width, args.height), "format": "RGB888"}))
        cam.start()
        # Lock focus (dioptres = 1/distance in m: 0.5 ~ 2 m, 1.0 ~ 1 m)
        cam.set_controls({"AfMode": controls.AfModeEnum.Manual,
                          "LensPosition": args.lens_position})
        # RGB888 arrays are already in BGR order for OpenCV
        return (lambda: (True, cam.capture_array())), cam.stop
    src = int(args.source) if args.source.isdigit() else args.source
    cap = cv2.VideoCapture(src)
    if isinstance(src, int):
        cap.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*"MJPG"))
        cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)
        cap.set(cv2.CAP_PROP_FRAME_WIDTH, args.width)
        cap.set(cv2.CAP_PROP_FRAME_HEIGHT, args.height)
        cap.set(cv2.CAP_PROP_AUTOFOCUS, 0)
    return cap.read, cap.release


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--make-marker", type=int, metavar="ID")
    ap.add_argument("--family", default="tag36h11")
    ap.add_argument("--id", type=int, default=1)
    ap.add_argument("--size", type=float, default=0.1,
                    help="side of the OUTER BLACK square (m)")
    ap.add_argument("--calib", default="camera_calib.npz")
    ap.add_argument("--source", default="2", help="camera index, video file, or URL")
    ap.add_argument("--rotate", type=int, default=0, choices=[0, 90, 180, 270],
                    help="clockwise rotation in degrees applied to incoming frames")
    ap.add_argument("--picamera2", action="store_true")
    ap.add_argument("--lens-position", type=float, default=0.5)
    ap.add_argument("--width", type=int, default=1280)
    ap.add_argument("--height", type=int, default=720)
    ap.add_argument("--decimate", type=float, default=1.0,
                    help="quad_decimate: 2.0 is ~2x faster, slightly less range/accuracy")
    ap.add_argument("--threads", type=int, default=2)
    ap.add_argument("--min-margin", type=float, default=15.0,
                    help="reject detections with decision_margin below this")
    ap.add_argument("--no-undistort", action="store_true",
                    help="skip lens undistortion (faster, less accurate)")
    ap.add_argument("--target", type=float, default=1.5, help="follow distance (m)")
    ap.add_argument("--max-v", type=float, default=0.5)
    ap.add_argument("--max-w", type=float, default=1.0)
    ap.add_argument("--kp-v", type=float, default=0.8)
    ap.add_argument("--kp-w", type=float, default=1.5)
    ap.add_argument("--timeout", type=float, default=0.5)
    ap.add_argument("--no-display", action="store_true")
    args = ap.parse_args()

    if args.make_marker is not None:
        make_marker(args.make_marker)
        return

    calib = np.load(args.calib)
    K, dist = calib["K"], calib["dist"]
    cw, ch = (int(v) for v in calib["size"])

    eff_w, eff_h = args.width, args.height
    if args.rotate in (90, 270):
        eff_w, eff_h = args.height, args.width

    if (cw, ch) != (eff_w, eff_h):
        print(f"WARNING: calibration was made at {cw}x{ch} but effective frame is "
              f"{eff_w}x{eff_h}. Distances will be wrong.")

    # Optionally remove lens distortion so the detector's pinhole pose is valid
    maps = None
    K_use = K
    if not args.no_undistort:
        K_use, _ = cv2.getOptimalNewCameraMatrix(K, dist, (cw, ch), 0)
        maps = cv2.initUndistortRectifyMap(K, dist, None, K_use, (cw, ch), cv2.CV_16SC2)
    fx, fy, cx, cy = K_use[0, 0], K_use[1, 1], K_use[0, 2], K_use[1, 2]

    detector = Detector(families=args.family, nthreads=args.threads,
                        quad_decimate=args.decimate, quad_sigma=0.0,
                        refine_edges=1, decode_sharpening=0.25)

    read, close = open_source(args)

    z_s = x_s = None
    alpha = 0.4
    last_seen = last_print = 0.0

    try:
        while True:
            ok, frame = read()
            if not ok:
                break
            frame = rotate_frame(frame, args.rotate)
            if maps is not None:
                frame = cv2.remap(frame, maps[0], maps[1], cv2.INTER_LINEAR)
            gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)

            tags = detector.detect(gray, estimate_tag_pose=True,
                                   camera_params=(fx, fy, cx, cy),
                                   tag_size=args.size)
            found = None
            for t in tags:
                if t.tag_id == args.id and t.decision_margin >= args.min_margin:
                    found = t
                    break

            v = w = 0.0
            if found is not None:
                x = float(found.pose_t[0][0])   # + = tag to the right
                z = float(found.pose_t[2][0])   # forward distance
                if z > 0:
                    last_seen = time.time()
                    z_s = z if z_s is None else alpha * z + (1 - alpha) * z_s
                    x_s = x if x_s is None else alpha * x + (1 - alpha) * x_s

                    angle = math.atan2(x_s, z_s)
                    if abs(angle) < 0.05:           # ~3 degree deadband
                        angle = 0.0
                    # Forward only, never reverse. Check the sign of w on your robot
                    # (ROS: +w = counter-clockwise = left).
                    v = float(np.clip(args.kp_v * (z_s - args.target), 0, args.max_v))
                    w = float(np.clip(-args.kp_w * angle, -args.max_w, args.max_w))

                    pts = found.corners.astype(np.int32).reshape(-1, 1, 2)
                    cv2.polylines(frame, [pts], True, (0, 255, 0), 2)
                    cv2.putText(frame,
                                f"z={z_s:.2f}m x={x_s:+.2f}m margin={found.decision_margin:.0f}",
                                (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.9, (0, 255, 0), 2)

            if time.time() - last_seen > args.timeout:   # watchdog: reset smoothing
                z_s = x_s = None

            now = time.time()
            if now - last_print > 0.1:
                send_cmd(v, w)
                last_print = now

            if not args.no_display:
                cv2.imshow("apriltag_follow", frame)
                if cv2.waitKey(1) == 27:
                    break
    finally:
        send_cmd(0.0, 0.0)
        close()
        cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
