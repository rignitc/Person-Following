#!/usr/bin/env python3
"""
hw_follow.py - AprilTag follower for the Svan M2: yaw centring + range keeping.

  1. YAW: keeps the tag's centre point horizontally centred in the image.
  2. FORWARD: while the tag is centred (inside the deadband) AND farther than
     --stop-dist (default 0.70 m), walks forward at --fwd-speed (default 0.3 m/s).
  3. BACKWARD: while the tag is centred AND closer than --back-dist (default 0.50 m),
     walks backward at --back-speed (default = --fwd-speed).
     Between the two distances it holds position. Never strafes (vy = 0).

  DRY RUN by default: camera, detection and control run and the commands are
  PRINTED, but nothing is published. Pass --hardware to publish joystick
  messages to the robot over DDS.

Forward motion needs the tag distance, so it needs:
  --size   side of the OUTER BLACK square in metres (REQUIRED: a wrong size gives a
           wrong distance; too small a value makes the robot think it is farther away)
  --calib  camera_calib.npz made at the same resolution/focus (default camera_calib.npz)
Use --no-forward for yaw-only operation (no vx at all; no calibration or size needed).
Use --no-backward to keep the forward approach but never reverse.

Safety behaviour (applies to BOTH yaw and forward)
  - Tag not detected: vx AND wz go to ZERO on the first missed frame. (--hold-time may
    hold the last YAW briefly; forward always stops immediately.)
  - Ctrl+C / SIGTERM: zero is latched immediately (no locks, safe in a signal
    handler); the publisher thread then sends zeros for 0.5 s and the script exits.
  - One thread owns every DDS write (heartbeat, mode selection, shutdown zeros).
  - If the vision loop stalls longer than --stale-limit, the publisher sends zero.
  - Any publish error latches zero, is shown in the HUD, and ends the script.
  - A failed camera read ends the script (and stops the robot).
  - Forward/backward motion only while centred; no forward motion beyond --max-range;
    speeds capped at 0.5 m/s; reversing goes through zero; the script refuses
    distance-based motion if the camera resolution does not match the calibration.
  - BACKING UP IS BLIND: the camera looks forward, so nothing sees what is behind the
    robot. Keep the path behind it clear, or use --no-backward.

  This software CANNOT protect you if the process is killed, the Pi loses power
  or the DDS link drops. Confirm the robot's own joystick-timeout behaviour and
  keep the gamepad / physical E-stop within reach.

Usage
    python3 hw_follow.py --id 7 --size 0.15 --stream 8080 --no-display             # dry run
    python3 hw_follow.py --id 7 --size 0.15 --stream 8080 --no-display --hardware  # LIVE
    python3 hw_follow.py --id 7 --hardware --no-forward --no-engage                # yaw only, already in trot

Stand + trot selection (--engage) is ON by default; it only publishes with --hardware.

Units: follows joystick_commander.py, where vx is in m/s and wz in rad/s (values are
clipped to -1..1). So --fwd-speed 0.3 sends vx = 0.30 and backing up sends vx = -0.30. Positive vx = forward and
positive wz = turn left; the sink applies the firmware sign flips exactly as
joystick_commander.py does.
"""
import argparse
import math
import signal
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import cv2
import numpy as np
from pupil_apriltags import Detector

# DDS is only needed for --hardware, so a missing install must not break dry runs.
try:
    from dataclasses import dataclass
    from cyclonedds.domain import DomainParticipant
    from cyclonedds.topic import Topic
    from cyclonedds.pub import DataWriter
    from cyclonedds.idl import IdlStruct
    from cyclonedds.idl.types import uint8, float32, array

    @dataclass
    class JoyData_(IdlStruct, typename="xterra::msg::dds_::JoyData_"):
        priority: uint8
        axes: array[float32, 6]
        buttons: array[uint8, 12]

    HAVE_DDS = True
except ImportError:
    HAVE_DDS = False

DEFAULT_TOPIC = "rt/experiment/joystick_data"
PUBLISH_INTERVAL = 0.02          # 50 Hz, same as joystick_commander.py
PRIORITY = 50
MODE_MAP = {"sleep": 0, "stand": 1, "trot": 2, "walk": 3}
DIST_HYST = 0.03                 # m: restart forward only this far beyond --stop-dist


# ----------------------------------------------------------------------------
# Image helpers
# ----------------------------------------------------------------------------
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


def rotated_intrinsics(K, w, h, degrees):
    """(fx, fy, cx, cy) of a w x h image after rotating it clockwise by `degrees`."""
    fx, fy, cx, cy = K[0, 0], K[1, 1], K[0, 2], K[1, 2]
    if degrees == 0:
        return fx, fy, cx, cy
    if degrees == 180:
        return fx, fy, w - cx, h - cy
    if degrees == 90:
        return fy, fx, h - cy, cx
    if degrees == 270:
        return fy, fx, cy, w - cx
    raise ValueError(f"Unsupported rotation angle: {degrees}")


def make_marker(marker_id, px=800):
    """tag36h11 image via OpenCV's AprilTag dictionary."""
    dictionary = cv2.aruco.getPredefinedDictionary(cv2.aruco.DICT_APRILTAG_36h11)
    img = cv2.aruco.generateImageMarker(dictionary, marker_id, px)
    img = cv2.copyMakeBorder(img, px // 8, px // 8, px // 8, px // 8,
                             cv2.BORDER_CONSTANT, value=255)
    name = f"tag36h11_{marker_id}.png"
    cv2.imwrite(name, img)
    print(f"wrote {name}. Print it so the OUTER BLACK square matches --size.")


def put_text(img, text, org, scale=0.7, color=(0, 255, 0), thick=2):
    """Text with a dark outline so it stays readable on any background."""
    cv2.putText(img, text, org, cv2.FONT_HERSHEY_SIMPLEX, scale, (0, 0, 0), thick + 3)
    cv2.putText(img, text, org, cv2.FONT_HERSHEY_SIMPLEX, scale, color, thick)


# ----------------------------------------------------------------------------
# Control laws
# ----------------------------------------------------------------------------
def yaw_command(u, width, deadband, kp, max_wz, min_wz, invert):
    """
    u        : tag centre x in pixels
    deadband : half-width of the 'good enough' zone as a FRACTION OF FRAME WIDTH
    Returns (wz, err); err is normalised: -1 = left edge, +1 = right edge.
    """
    half = width / 2.0
    err = (u - half) / half                 # + = tag is to the right of centre
    db = deadband * width / half            # deadband in normalised units
    if abs(err) <= db:
        return 0.0, err
    eff = err - math.copysign(db, err)      # continuous at the band edge
    wz = -kp * eff                          # tag on the right -> turn right (wz < 0)
    if invert:
        wz = -wz
    wz = float(np.clip(wz, -max_wz, max_wz))
    if min_wz > 0 and wz != 0.0:
        wz = math.copysign(min(max(abs(wz), min_wz), max_wz), wz)
    return wz, err


def motion_decision(centered, z, mode, stop_dist, back_dist, max_range, vx_fwd, vx_back):
    """
    Range keeping. mode: +1 = currently going forward, -1 = going backward, 0 = idle.
    Returns (mode, vx). Motion only while the tag is centred and the distance is known.
      z > stop_dist (and <= max_range)  -> forward  (vx_fwd)
      z < back_dist (and vx_back > 0)   -> backward (-vx_back)
      otherwise                         -> hold position
    Starting a move needs DIST_HYST of extra margin beyond the threshold, so noise at a
    threshold cannot make the robot stutter.
    """
    if not centered or z is None or not math.isfinite(z) or z <= 0:
        return 0, 0.0
    if z <= max_range:
        if z > (stop_dist if mode == 1 else stop_dist + DIST_HYST):
            return 1, vx_fwd
    if vx_back > 0.0:
        if z < (back_dist if mode == -1 else back_dist - DIST_HYST):
            return -1, -vx_back
    return 0, 0.0


def limit_vx_step(target, current, step):
    """Ramp the SPEED up by at most `step`; slowing down is immediate."""
    if target == 0.0 or current * target < 0:
        return 0.0
    if abs(target) > abs(current):
        return math.copysign(min(abs(target), abs(current) + step), target)
    return target


# ----------------------------------------------------------------------------
# Stop flag: plain bool, no locks, so it is safe to set from a signal handler
# ----------------------------------------------------------------------------
class StopFlag:
    def __init__(self):
        self._v = False

    def set(self):
        self._v = True

    def is_set(self):
        return self._v

    def sleep(self, secs):
        """Sleep up to `secs`, returning True early if the flag gets set."""
        end = time.monotonic() + secs
        while time.monotonic() < end:
            if self._v:
                return True
            time.sleep(0.05)
        return self._v


# ----------------------------------------------------------------------------
# Output sinks: DrySink prints, DdsSink publishes
# ----------------------------------------------------------------------------
class DrySink:
    """Dry run: nothing leaves this process."""
    def __init__(self):
        self._last = 0.0

    def send(self, vx, wz, mode=None):
        now = time.monotonic()
        if now - self._last > 0.2:          # ~5 lines/s
            self._last = now
            extra = f"  mode={mode}" if mode else ""
            print(f"[DRY RUN] would publish vx={vx:+.2f} wz={wz:+.2f}{extra}")


class DdsSink:
    """Publishes JoyData_ on the robot's joystick topic (vy always 0)."""
    def __init__(self, topic_name, domain):
        if not HAVE_DDS:
            raise SystemExit("cyclonedds Python package not importable; cannot use "
                             "--hardware. Check: python3 -c 'import cyclonedds'")
        self.participant = DomainParticipant(domain)
        self.topic = Topic(self.participant, topic_name, JoyData_)
        self.writer = DataWriter(self.participant, self.topic)

    def wait_for_robot(self, timeout=5.0):
        """True = a subscriber matched, False = none, None = cannot check.
        A match only proves discovery, not that the robot acts on the commands."""
        t0 = time.monotonic()
        while time.monotonic() - t0 < timeout:
            try:
                if self.writer.get_publication_matched_status().current_count > 0:
                    return True
            except AttributeError:
                return None
            time.sleep(0.1)
        return False

    def send(self, vx, wz, mode=None):
        axes = [0.0] * 6
        # Firmware sign flips, as in joystick_commander.py: axes[1] = -vx, axes[3] = -wz.
        axes[1] = -float(np.clip(vx, -1.0, 1.0))
        axes[3] = -float(np.clip(wz, -1.0, 1.0))
        buttons = [0] * 12
        if mode is not None:
            buttons[MODE_MAP[mode]] = 1
        self.writer.write(JoyData_(priority=PRIORITY, axes=axes, buttons=buttons))


# ----------------------------------------------------------------------------
# Commander: the ONLY place that writes to the sink. 50 Hz thread + watchdog.
# Lock-free: state is replaced by single assignments, so estop() is safe to call
# from a signal handler even if the main thread is in the middle of set_cmd().
# ----------------------------------------------------------------------------
class Commander:
    def __init__(self, sink, stale_limit, burst=0.5):
        self.sink = sink
        self.stale_limit = stale_limit
        self.burst = burst
        self._cmd = (0.0, 0.0, 0.0)     # (vx, wz, monotonic stamp)
        self._mode = None
        self._estop = False
        self._run = False
        self._thread = None
        self.fault = None               # first publish exception, if any

    # ---- called from the vision loop / signal handler -----------------------
    def set_cmd(self, vx, wz):
        if not self._estop:
            self._cmd = (vx, wz, time.monotonic())

    def set_mode(self, mode):
        self._mode = mode

    def estop(self):
        """Latch zero output (no locks; signal-handler safe)."""
        self._estop = True
        self._cmd = (0.0, 0.0, 0.0)
        self._mode = None

    @property
    def estopped(self):
        return self._estop

    # ---- publisher thread ----------------------------------------------------
    def start(self):
        self._run = True
        self._thread = threading.Thread(target=self._loop, daemon=True)
        self._thread.start()

    def _publish(self, vx, wz, mode=None):
        try:
            self.sink.send(vx, wz, mode)
        except Exception as e:      # a publish failure is a control fault, not noise
            if self.fault is None:
                self.fault = e
                self._estop = True
                self._cmd = (0.0, 0.0, 0.0)
                self._mode = None
                print(f"\n[PUBLISH FAULT] {e!r} -- latching stop")

    def _loop(self):
        nxt = time.monotonic()
        while self._run:
            if self._estop:
                vx, wz, mode = 0.0, 0.0, None
            else:
                vx_c, wz_c, stamp = self._cmd
                stale = time.monotonic() - stamp > self.stale_limit
                vx, wz = (0.0, 0.0) if stale else (vx_c, wz_c)
                mode = self._mode
            self._publish(vx, wz, mode)
            nxt += PUBLISH_INTERVAL
            dt = nxt - time.monotonic()
            if dt > 0:
                time.sleep(dt)
            else:
                nxt = time.monotonic()
        self._zero_burst()          # the publisher thread sends its own shutdown zeros

    def _zero_burst(self):
        t_end = time.monotonic() + self.burst
        while time.monotonic() < t_end:
            self._publish(0.0, 0.0, None)
            time.sleep(PUBLISH_INTERVAL)

    def shutdown(self):
        self.estop()
        if self._thread is not None and self._thread.is_alive():
            self._run = False
            self._thread.join(timeout=self.burst + 2.0)
            if self._thread.is_alive():
                print("WARNING: publisher thread did not exit; the stop may not have been "
                      "delivered. Use the gamepad / physical E-stop.")
                return
        else:
            self._zero_burst()      # thread never ran, so no concurrent writer
        if self.fault is None:
            print("Robot stopped (zero command sent).")
        else:
            print("Shutdown finished, but publishing FAILED earlier - confirm the robot "
                  "has actually stopped!")


def engage(commander, stop):
    """Optional: select stand, then trot, as joystick_commander.py does."""
    for mode, dur in (("stand", 3.0), ("trot", 1.0)):
        print(f"Engaging mode '{mode}' for {dur:.0f}s ...")
        commander.set_mode(mode)
        if stop.sleep(dur):
            break
    commander.set_mode(None)


# ----------------------------------------------------------------------------
# MJPEG web streamer (standard library only; no authentication)
# ----------------------------------------------------------------------------
class Streamer:
    PAGE = (b'<!doctype html><title>hw_follow</title>'
            b'<body style="margin:0;background:#111">'
            b'<img src="/stream" style="width:100%;max-width:1280px;display:block;margin:auto">'
            b'</body>')

    def __init__(self, port, quality=70):
        self.jpg = None
        self.quality = quality
        self.cond = threading.Condition()
        outer = self

        class Handler(BaseHTTPRequestHandler):
            def log_message(self, *a):
                pass

            def do_GET(self):
                if self.path != "/stream":
                    self.send_response(200)
                    self.send_header("Content-Type", "text/html")
                    self.end_headers()
                    self.wfile.write(outer.PAGE)
                    return
                self.send_response(200)
                self.send_header("Content-Type",
                                 "multipart/x-mixed-replace; boundary=frame")
                self.end_headers()
                try:
                    while True:
                        with outer.cond:
                            outer.cond.wait(timeout=2.0)
                            jpg = outer.jpg
                        if jpg is None:
                            continue
                        self.wfile.write(
                            b"--frame\r\nContent-Type: image/jpeg\r\n"
                            b"Content-Length: %d\r\n\r\n" % len(jpg))
                        self.wfile.write(jpg + b"\r\n")
                except (BrokenPipeError, ConnectionResetError, OSError):
                    pass

        self.server = ThreadingHTTPServer(("0.0.0.0", port), Handler)
        self.server.daemon_threads = True
        threading.Thread(target=self.server.serve_forever, daemon=True).start()
        print(f"streaming on http://0.0.0.0:{port}  (use the Pi's wlan0 IP; trusted network only)")

    def update(self, frame):
        ok, buf = cv2.imencode(".jpg", frame, [cv2.IMWRITE_JPEG_QUALITY, self.quality])
        if ok:
            with self.cond:
                self.jpg = buf.tobytes()
                self.cond.notify_all()

    def close(self):
        self.server.shutdown()
        self.server.server_close()


# ----------------------------------------------------------------------------
# Camera source
# ----------------------------------------------------------------------------
def open_source(args):
    """Return (read_fn, close_fn). read_fn() -> (ok, BGR frame)."""
    if args.picamera2:
        from picamera2 import Picamera2
        from libcamera import controls
        cam = Picamera2()
        cam.configure(cam.create_video_configuration(
            main={"size": (args.width, args.height), "format": "RGB888"}))
        cam.start()
        cam.set_controls({"AfMode": controls.AfModeEnum.Manual,
                          "LensPosition": args.lens_position})
        # libcamera's "RGB888" is BGR byte order in memory, which is what OpenCV wants
        return (lambda: (True, cam.capture_array())), cam.stop
    src = int(args.source) if args.source.isdigit() else args.source
    cap = cv2.VideoCapture(src)
    if not cap.isOpened():
        raise SystemExit(
            f"Could not open camera source '{args.source}'. "
            "Try `ls /dev/video*`, then pass --source N. "
            "For a Pi CSI camera use --picamera2.")
    if isinstance(src, int):
        cap.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*"MJPG"))
        cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)      # not honoured by every backend
        cap.set(cv2.CAP_PROP_FRAME_WIDTH, args.width)
        cap.set(cv2.CAP_PROP_FRAME_HEIGHT, args.height)
        cap.set(cv2.CAP_PROP_AUTOFOCUS, 0)
    return cap.read, cap.release


# ----------------------------------------------------------------------------
# Main
# ----------------------------------------------------------------------------
def main():
    ap = argparse.ArgumentParser(description="AprilTag follower: yaw centring + forward approach (dry run unless --hardware)")
    ap.add_argument("--make-marker", type=int, metavar="ID")
    ap.add_argument("--hardware", action="store_true",
                    help="actually publish to the robot (default: dry run, print only)")
    ap.add_argument("--engage", action=argparse.BooleanOptionalAction, default=True,
                    help="select stand (3 s) then trot (1 s) before tracking "
                         "(default on; use --no-engage to skip)")
    ap.add_argument("--topic", default=DEFAULT_TOPIC)
    ap.add_argument("--domain", type=int, default=0, help="DDS domain id")
    ap.add_argument("--family", default="tag36h11")
    ap.add_argument("--id", type=int, default=1)
    ap.add_argument("--source", default="0", help="camera index, video file, or URL")
    ap.add_argument("--rotate", type=int, default=180, choices=[0, 90, 180, 270])
    ap.add_argument("--picamera2", action="store_true")
    ap.add_argument("--lens-position", type=float, default=0.5)
    ap.add_argument("--width", type=int, default=1280)
    ap.add_argument("--height", type=int, default=720)
    ap.add_argument("--decimate", type=float, default=1.0,
                    help="quad_decimate: 2.0 is faster but lowers range and margin")
    ap.add_argument("--threads", type=int, default=2)
    ap.add_argument("--min-margin", type=float, default=15.0)
    # ---- yaw ----
    ap.add_argument("--deadband", type=float, default=0.10,
                    help="'centred' = tag centre within +/- this FRACTION OF FRAME "
                         "WIDTH of the image centre (0.10 = +/-10%%)")
    ap.add_argument("--kp-w", type=float, default=0.6,
                    help="yaw gain on normalised error (outside the deadband)")
    ap.add_argument("--max-w", type=float, default=0.8,
                    help="max |wz| (normalised joystick units, 0..1)")
    ap.add_argument("--min-wz", type=float, default=0.0,
                    help="smallest non-zero |wz| to send (for firmware stick deadzones)")
    ap.add_argument("--invert-yaw", action="store_true",
                    help="flip the turn direction if the robot turns away from the tag")
    # ---- forward ----
    ap.add_argument("--forward", action=argparse.BooleanOptionalAction, default=True,
                    help="walk forward while centred and farther than --stop-dist "
                         "(default on; --no-forward = yaw only)")
    ap.add_argument("--size", type=float, default=None,
                    help="side of the OUTER BLACK square (m); REQUIRED for forward motion")
    ap.add_argument("--calib", default="camera_calib.npz")
    ap.add_argument("--no-undistort", action="store_true",
                    help="skip lens undistortion (faster, less accurate distance)")
    ap.add_argument("--stop-dist", type=float, default=0.70,
                    help="walk forward only while the tag is farther than this (m)")
    ap.add_argument("--fwd-speed", type=float, default=0.3,
                    help="forward speed while approaching (m/s)")
    ap.add_argument("--full-stick-speed", type=float, default=1.0,
                    help="m/s per 1.0 of vx; 1.0 matches joystick_commander.py (vx is in m/s). "
                         "Only change this if the robot is later measured to differ")
    ap.add_argument("--max-range", type=float, default=6.0,
                    help="no forward motion if the measured distance exceeds this (m); "
                         "guards against bad detections")
    ap.add_argument("--backward", action=argparse.BooleanOptionalAction, default=True,
                    help="back away while centred and closer than --back-dist "
                         "(default on; --no-backward = never reverse)")
    ap.add_argument("--back-dist", type=float, default=0.50,
                    help="walk backward only while the tag is closer than this (m)")
    ap.add_argument("--back-speed", type=float, default=None,
                    help="backward speed (m/s); default = --fwd-speed")
    # ---- shared ----
    ap.add_argument("--slew", type=float, default=0.0,
                    help="max rate of increase of vx / change of wz per second while "
                         "tracking (0 = off); stopping is never slewed")
    ap.add_argument("--smooth", type=float, default=0.5,
                    help="EMA factor on tag x and distance (1.0 = no smoothing)")
    ap.add_argument("--hold-time", type=float, default=0.0,
                    help="seconds to HOLD the last YAW after a missed detection "
                         "(default 0 = stop on the first missed frame; forward never holds)")
    ap.add_argument("--lost-timeout", type=float, default=0.3,
                    help="seconds without a valid tag before tracking state is discarded "
                         "(status NO TAG - STOPPED)")
    ap.add_argument("--stale-limit", type=float, default=0.3,
                    help="publisher sends zero if the vision loop is silent this long (s)")
    ap.add_argument("--no-display", action="store_true")
    ap.add_argument("--stream", type=int, metavar="PORT")
    ap.add_argument("--stream-quality", type=int, default=70)
    args = ap.parse_args()

    if args.make_marker is not None:
        make_marker(args.make_marker)
        return

    def check(cond, msg):
        if not cond:
            ap.error(msg)
    check(0.0 < args.max_w <= 1.0, "--max-w must be in (0, 1]")
    check(0.0 <= args.min_wz <= args.max_w, "--min-wz must be in [0, --max-w]")
    check(0.0 < args.smooth <= 1.0, "--smooth must be in (0, 1]")
    check(0.0 <= args.deadband < 0.5, "--deadband must be in [0, 0.5)")
    check(args.kp_w > 0.0, "--kp-w must be > 0")
    check(args.slew >= 0.0, "--slew must be >= 0")
    check(args.lost_timeout > 0.0, "--lost-timeout must be > 0")
    check(0.0 <= args.hold_time <= args.lost_timeout, "--hold-time must be in [0, --lost-timeout]")
    check(args.stale_limit >= 0.1, "--stale-limit must be >= 0.1")
    check(args.decimate >= 1.0, "--decimate must be >= 1")
    check(args.threads >= 1, "--threads must be >= 1")
    check(args.width > 0 and args.height > 0, "--width/--height must be > 0")

    vx_stick = vx_back = 0.0
    K = dist = cam_params = maps = None
    cw = ch = 0
    if args.forward:
        check(args.size is not None,
              "--size (outer black square, metres) is required for forward motion; "
              "or use --no-forward")
        check(0.01 <= args.size <= 2.0, "--size must be between 0.01 and 2.0 m")
        check(args.stop_dist >= 0.2, "--stop-dist must be >= 0.2 m")
        check(0.0 < args.fwd_speed <= 0.5, "--fwd-speed must be in (0, 0.5] m/s "
                                           "(joystick_commander.py: keep <= 0.5 for the Svan M2)")
        check(args.full_stick_speed > 0.0, "--full-stick-speed must be > 0")
        check(args.max_range > args.stop_dist + DIST_HYST, "--max-range must exceed --stop-dist")
        check(args.back_dist >= 0.1, "--back-dist must be >= 0.1 m")
        check(args.stop_dist - args.back_dist >= 2 * DIST_HYST,
              "--back-dist must be at least 0.06 m below --stop-dist (hold-position band)")
        back_speed = args.back_speed if args.back_speed is not None else args.fwd_speed
        check(0.0 < back_speed <= 0.5, "--back-speed must be in (0, 0.5] m/s")
        vx_stick = args.fwd_speed / args.full_stick_speed
        vx_back = back_speed / args.full_stick_speed if args.backward else 0.0
        check(max(vx_stick, vx_back) <= 1.0, "requested speed needs |vx| > 1.0 with this "
                                             f"--full-stick-speed ({args.full_stick_speed})")
        try:
            calib = np.load(args.calib)
            K, dist = calib["K"], calib["dist"]
            cw, ch = (int(v) for v in calib["size"])
        except (OSError, KeyError) as e:
            raise SystemExit(f"Could not load calibration '{args.calib}' ({e}). Forward motion "
                             "needs it to measure distance; use --no-forward for yaw only.")
        K_use = K
        if not args.no_undistort:
            K_use, _ = cv2.getOptimalNewCameraMatrix(K, dist, (cw, ch), 0)
            maps = cv2.initUndistortRectifyMap(K, dist, None, K_use, (cw, ch), cv2.CV_16SC2)
        cam_params = rotated_intrinsics(K_use, cw, ch, args.rotate)
        print(f"Range keeping (joystick_commander convention): forward {args.fwd_speed:.2f} m/s "
              f"(vx={vx_stick:+.2f}) while centred and tag > {args.stop_dist:.2f} m; "
              + (f"backward {back_speed:.2f} m/s (vx={-vx_back:+.2f}) while centred and tag < "
                 f"{args.back_dist:.2f} m" if args.backward else "backward DISABLED"))

    # ---- output sink -------------------------------------------------------
    if args.hardware:
        sink = DdsSink(args.topic, args.domain)
        matched = sink.wait_for_robot(5.0)
        if matched is False:
            raise SystemExit(
                f"No subscriber found on '{args.topic}' within 5 s. The robot is not "
                "reachable over DDS (check `ping 192.168.123.3`, CYCLONEDDS_URI, "
                "`cyclonedds ls`). Nothing was published.")
        if matched is None:
            print("WARNING: could not check for a matched subscriber on this cyclonedds version.")
    else:
        sink = DrySink()
        print("=== DRY RUN: nothing is published. Add --hardware to command the robot. ===")

    commander = Commander(sink, args.stale_limit)
    stop = StopFlag()

    def on_signal(signum, frame):
        stop.set()                  # no print / no locks in here on purpose
        commander.estop()

    signal.signal(signal.SIGINT, on_signal)
    signal.signal(signal.SIGTERM, on_signal)

    streamer = None
    close = lambda: None
    show_window = not args.no_display

    try:
        if args.hardware:
            print("=== HARDWARE MODE: publishing to the robot in 3 s. Ctrl+C to abort. ===")
            for _ in range(3):
                if stop.sleep(1.0):
                    print("Aborted before publishing.")
                    return

        commander.start()           # zero heartbeat from here on, before slow init

        detector = Detector(families=args.family, nthreads=args.threads,
                            quad_decimate=args.decimate, quad_sigma=0.0,
                            refine_edges=1, decode_sharpening=0.25)
        read, close = open_source(args)
        streamer = Streamer(args.stream, args.stream_quality) if args.stream else None

        if args.forward:            # distances are only valid at the calibrated resolution
            ok, f0 = read()
            if not ok:
                raise SystemExit("camera read failed")
            if (f0.shape[1], f0.shape[0]) != (cw, ch):
                raise SystemExit(
                    f"Camera is delivering {f0.shape[1]}x{f0.shape[0]} but the calibration is "
                    f"{cw}x{ch}. Distances would be wrong, so forward motion is refused. "
                    "Recalibrate, fix --width/--height, or use --no-forward.")

        if args.engage and not stop.is_set():
            engage(commander, stop)

        last_seen = None
        u_s = None
        z_s = None
        motion_mode = 0         # +1 forward, -1 backward, 0 idle
        vx_out = wz_out = 0.0
        first = True
        prev_t = time.monotonic()
        loop_ms = det_ms = 0.0
        warned_slow = False
        n_loops = 0

        while not stop.is_set():
            if commander.fault is not None:
                print("Publishing to the robot failed; stopping.")
                break

            ok, frame = read()
            if not ok:
                print("camera read failed, stopping")
                break
            now = time.monotonic()
            dt = min(now - prev_t, 0.5)
            loop_ms = dt * 1000.0
            prev_t = now
            n_loops += 1

            if maps is not None:    # undistort the RAW frame, then rotate
                if (frame.shape[1], frame.shape[0]) != (cw, ch):
                    print("camera resolution changed mid-run, stopping")
                    break
                frame = cv2.remap(frame, maps[0], maps[1], cv2.INTER_LINEAR)
            frame = rotate_frame(frame, args.rotate)
            h, w = frame.shape[:2]
            if first:
                print(f"first frame (after rotation): {w}x{h}")
                first = False
            elif not warned_slow and n_loops > 10 and dt > args.stale_limit:
                print(f"WARNING: loop period {loop_ms:.0f} ms exceeds --stale-limit "
                      f"({args.stale_limit * 1000:.0f} ms); the publisher will zero the "
                      "commands between frames. Lower resolution / raise --decimate, or "
                      "raise --stale-limit.")
                warned_slow = True

            gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
            t0 = time.monotonic()
            if args.forward:
                tags = detector.detect(gray, estimate_tag_pose=True,
                                       camera_params=cam_params, tag_size=args.size)
            else:
                tags = detector.detect(gray)
            det_ms = (time.monotonic() - t0) * 1000.0

            found = None
            for t in tags:
                if t.tag_id == args.id and t.decision_margin >= args.min_margin:
                    found = t
                    break

            now = time.monotonic()
            err = None
            z_now = None
            if found is not None:
                last_seen = now
                u = float(found.center[0])
                u_s = u if u_s is None else args.smooth * u + (1 - args.smooth) * u_s
                target_wz, err = yaw_command(u_s, w, args.deadband, args.kp_w,
                                             args.max_w, args.min_wz, args.invert_yaw)
                centered = abs(err) <= 2.0 * args.deadband

                vx_target = 0.0
                if args.forward:
                    z_raw = float(found.pose_t[2][0])
                    if math.isfinite(z_raw) and z_raw > 0:
                        z_now = z_raw
                        z_s = z_raw if z_s is None else args.smooth * z_raw + (1 - args.smooth) * z_s
                    else:
                        z_s = None
                    motion_mode, vx_target = motion_decision(
                        centered, z_s, motion_mode, args.stop_dist, args.back_dist,
                        args.max_range, vx_stick, vx_back)

                if vx_out * vx_target < 0:      # never flip direction in one step: go through zero
                    vx_target = 0.0
                    motion_mode = 0
                if args.slew > 0:
                    step = args.slew * dt
                    target_wz = float(np.clip(target_wz, wz_out - step, wz_out + step))
                    vx_target = limit_vx_step(vx_target, vx_out, step)
                wz_out, vx_out = target_wz, vx_target

                if vx_out > 0.0:
                    state = "FORWARD"
                    color = (0, 255, 0)
                elif vx_out < 0.0:
                    state = "BACKWARD"
                    color = (0, 255, 255)
                elif wz_out != 0.0:
                    state = "TURNING"
                    color = (0, 255, 0)
                elif args.forward and z_s is not None and centered:
                    state = "CENTERED - IN RANGE"
                    color = (0, 255, 0)
                else:
                    state = "CENTERED"
                    color = (0, 255, 0)
            else:
                lost = None if last_seen is None else now - last_seen
                vx_out = 0.0                    # translation never holds
                motion_mode = 0
                if lost is None or lost >= args.lost_timeout:
                    wz_out = 0.0
                    u_s = None
                    z_s = None
                    state = "NO TAG - STOPPED"
                    color = (0, 0, 255)
                elif lost < args.hold_time:
                    state = f"TAG LOST {lost:.1f}s - holding yaw"
                    color = (0, 165, 255)
                else:
                    wz_out = 0.0        # stop turning on the first missed frame
                    state = f"TAG LOST {lost:.1f}s - STOPPED"
                    color = (0, 165, 255)

            commander.set_cmd(vx_out, wz_out)   # refreshed every loop -> watchdog stays fed

            # ---- overlay -----------------------------------------------------
            cxp = w // 2
            db_px = int(args.deadband * w)
            cv2.line(frame, (cxp, 0), (cxp, h), (255, 255, 0), 1)
            cv2.line(frame, (cxp - db_px, 0), (cxp - db_px, h), (255, 255, 0), 1)
            cv2.line(frame, (cxp + db_px, 0), (cxp + db_px, h), (255, 255, 0), 1)
            if found is not None:
                pts = found.corners.astype(np.int32).reshape(-1, 1, 2)
                cv2.polylines(frame, [pts], True, (0, 255, 0), 2)
                cv2.circle(frame, (int(found.center[0]), int(found.center[1])), 6,
                           (0, 255, 0), -1)
                if z_s is not None:
                    put_text(frame, f"{z_s:.2f} m",
                             (int(found.center[0]) - 45, int(found.center[1]) - 20),
                             scale=1.0, thick=2)
            for t in tags:              # detected but NOT used: red, with id + margin
                if t is found:
                    continue
                p = t.corners.astype(np.int32).reshape(-1, 1, 2)
                cv2.polylines(frame, [p], True, (0, 0, 255), 2)
                put_text(frame, f"id={t.tag_id} m={t.decision_margin:.0f}",
                         (int(p[0, 0, 0]), max(int(p[0, 0, 1]) - 8, 15)),
                         scale=0.5, color=(0, 0, 255))
            mode_txt = "HARDWARE" if args.hardware else "DRY RUN"
            put_text(frame, f"[{mode_txt}] {state}", (10, 30), color=color)
            z_txt = "--" if z_s is None else f"{z_s:.2f}m"
            err_txt = "--" if err is None else f"{err:+.2f}"
            put_text(frame, f"vx={vx_out:+.2f} wz={wz_out:+.2f}  err={err_txt}  z={z_txt}",
                     (10, 60), scale=0.6, color=(255, 255, 0))
            put_text(frame, f"loop {loop_ms:.0f} ms  detect {det_ms:.0f} ms",
                     (10, 90), scale=0.5, color=(200, 200, 200), thick=1)
            if commander.fault is not None:
                put_text(frame, "PUBLISH FAULT - STOPPED", (10, 120), color=(0, 0, 255))

            if streamer:
                streamer.update(frame)
            if show_window:
                try:
                    cv2.imshow("hw_follow", frame)
                    if cv2.waitKey(1) == 27:
                        stop.set()
                        commander.estop()
                except cv2.error:
                    print("OpenCV has no GUI support here; local window disabled. "
                          "Use --stream PORT to view in a browser.")
                    show_window = False

        if stop.is_set():
            print("Stopping robot ...")
    finally:
        commander.shutdown()        # zeros first, always
        try:
            close()
        except Exception:
            pass
        if streamer:
            streamer.close()
        try:
            cv2.destroyAllWindows()
        except cv2.error:
            pass

    if commander.fault is not None:
        raise SystemExit(f"Exited because publishing to the robot failed: {commander.fault!r}")


if __name__ == "__main__":
    main()