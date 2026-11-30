#!/usr/bin/env python3
"""
Calibrate a camera with a printed chessboard and save camera_calib.npz.

ArUco distance comes from solvePnP, so it is only as accurate as the camera
matrix K and distortion coefficients. Calibrate at the SAME resolution and
the SAME focus setting you will use for following.

Print a chessboard (e.g. 9x6 INNER corners = a 10x7 squares board), stick it
on something flat, and measure one square's side in meters.

Usage:
    python3 calibrate_camera.py --source 0 --width 1280 --height 720 \
        --cols 9 --rows 6 --square 0.025
    SPACE = capture a view (when corners are detected), Q/Esc = finish.
Capture ~20 views: vary distance, tilt, and cover the corners of the image.

    # Raspberry Pi camera (Picamera2), fixed focus ~0.5 dioptre (~2 m):
    python3 calibrate_camera.py --picamera2 --lens-position 0.5
"""
import argparse

import cv2
import numpy as np


def open_source(args):
    if args.picamera2:
        from picamera2 import Picamera2
        from libcamera import controls
        cam = Picamera2()
        cam.configure(cam.create_video_configuration(
            main={"size": (args.width, args.height), "format": "RGB888"}))
        cam.start()
        cam.set_controls({"AfMode": controls.AfModeEnum.Manual,
                          "LensPosition": args.lens_position})
        # RGB888 arrays are already in BGR order for OpenCV
        return lambda: (True, cam.capture_array())
    src = int(args.source) if args.source.isdigit() else args.source
    cap = cv2.VideoCapture(src)
    cap.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*"MJPG"))
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, args.width)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, args.height)
    cap.set(cv2.CAP_PROP_AUTOFOCUS, 0)   # lock focus if the driver allows it
    return cap.read


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--source", default="0")
    ap.add_argument("--picamera2", action="store_true")
    ap.add_argument("--lens-position", type=float, default=0.5)
    ap.add_argument("--width", type=int, default=1280)
    ap.add_argument("--height", type=int, default=720)
    ap.add_argument("--cols", type=int, default=5, help="inner corners, horizontal")
    ap.add_argument("--rows", type=int, default=5, help="inner corners, vertical")
    ap.add_argument("--square", type=float, default=0.025, help="square size (m)")
    ap.add_argument("--out", default="camera_calib.npz")
    args = ap.parse_args()

    read = open_source(args)
    pattern = (args.cols, args.rows)
    objp = np.zeros((args.cols * args.rows, 3), np.float32)
    objp[:, :2] = np.mgrid[0:args.cols, 0:args.rows].T.reshape(-1, 2) * args.square

    obj_pts, img_pts, size = [], [], None
    crit = (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 30, 0.001)

    while True:
        ok, frame = read()
        if not ok:
            break
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        size = gray.shape[::-1]
        found, corners = cv2.findChessboardCorners(gray, pattern)
        view = frame.copy()
        if found:
            corners = cv2.cornerSubPix(gray, corners, (11, 11), (-1, -1), crit)
            cv2.drawChessboardCorners(view, pattern, corners, found)
        cv2.putText(view, f"captured: {len(obj_pts)}  (SPACE=capture, Q=done)",
                    (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 0), 2)
        cv2.imshow("calibrate", view)
        key = cv2.waitKey(1) & 0xFF
        if key == ord(" ") and found:
            obj_pts.append(objp)
            img_pts.append(corners)
            print(f"captured view {len(obj_pts)}")
        elif key in (ord("q"), 27):
            break
    cv2.destroyAllWindows()

    if len(obj_pts) < 10:
        print("Need at least ~10 views; got", len(obj_pts))
        return
    rms, K, dist, _, _ = cv2.calibrateCamera(obj_pts, img_pts, size, None, None)
    print(f"RMS reprojection error: {rms:.3f} px (good: < 0.5, acceptable: < 1.0)")
    print("K =\n", K, "\ndist =", dist.ravel())
    np.savez(args.out, K=K, dist=dist, size=np.array(size))
    print(f"saved {args.out} for image size {size}")


if __name__ == "__main__":
    main()
