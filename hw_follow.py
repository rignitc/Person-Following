#!/usr/bin/env python3
"""
hw_follow.py - yaw-only AprilTag visual servoing for the Svan M2.

Keeps the tag's centre point horizontally centred in the image by commanding
yaw (wz) only. vx and vy are always zero.

  DRY RUN by default: camera, detection and control run and the commands are
  PRINTED, but nothing is published. Pass --hardware to publish joystick
  messages to the robot over DDS.

Safety behaviour
  - Tag not detected: yaw goes to ZERO on the first missed frame (--hold-time can
    allow a brief hold, default 0). After --lost-timeout (default 1.0 s) the
    tracking state is discarded and the status reads NO TAG - STOPPED.
  - Ctrl+C / SIGTERM: zero is latched immediately (no locks, safe in a signal
    handler); the publisher thread then sends zeros for 0.5 s and the script exits.
  - One thread owns every DDS write (heartbeat, mode selection, shutdown zeros).
  - If the vision loop stalls longer than --stale-limit, the publisher sends zero.
  - Any publish error latches zero, is shown in the HUD, and ends the script.
  - A failed camera read ends the script (and stops the robot).

  This software CANNOT protect you if the process is killed, the Pi loses power
  or the DDS link drops. Confirm the robot's own joystick-timeout behaviour and
  keep the gamepad / physical E-stop within reach.

Usage
    python3 hw_follow.py --id 7 --stream 8080 --no-display             # dry run
    python3 hw_follow.py --id 7 --stream 8080 --no-display --hardware  # LIVE
    python3 hw_follow.py --id 7 --hardware --engage                    # also stand + trot first

Units: wz is a normalised joystick value (-1..1), not rad/s. In this script's API
positive wz = turn left (the sink applies the firmware sign flip, as in
joystick_commander.py). Test the direction with a tiny --max-w; use --invert-yaw
if the robot turns away from the tag.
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


def make_marker(marker_id, px=800):
    """tag36h11 image via OpenCV's AprilTag dictionary."""
    dictionary = cv2.aruco.getPredefinedDictionary(cv2.aruco.DICT_APRILTAG_36h11)
    img = cv2.aruco.generateImageMarker(dictionary, marker_id, px)
    img = cv2.copyMakeBorder(img, px // 8, px // 8, px // 8, px // 8,
                             cv2.BORDER_CONSTANT, value=255)
    name = f"tag36h11_{marker_id}.png"
    cv2.imwrite(name, img)
    print(f"wrote {name}")


def put_text(img, text, org, scale=0.7, color=(0, 255, 0), thick=2):
    """Text with a dark outline so it stays readable on any background."""
    cv2.putText(img, text, org, cv2.FONT_HERSHEY_SIMPLEX, scale, (0, 0, 0), thick + 3)
    cv2.putText(img, text, org, cv2.FONT_HERSHEY_SIMPLEX, scale, color, thick)


# ----------------------------------------------------------------------------
# Control law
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

    def send(self, wz, mode=None):
        now = time.monotonic()
        if now - self._last > 0.2:          # ~5 lines/s
            self._last = now
            extra = f"  mode={mode}" if mode else ""
            print(f"[DRY RUN] would publish wz={wz:+.2f}{extra}")


class DdsSink:
    """Publishes JoyData_ on the robot's joystick topic (vx = vy = 0, yaw only)."""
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

    def send(self, wz, mode=None):
        axes = [0.0] * 6
        axes[3] = -float(np.clip(wz, -1.0, 1.0))   # firmware sign flip (see joystick_commander)
        buttons = [0] * 12
        if mode is not None:
            buttons[MODE_MAP[mode]] = 1
        self.writer.write(JoyData_(priority=PRIORITY, axes=axes, buttons=buttons))


# ----------------------------------------------------------------------------
# Commander: the ONLY place that writes to the sink. 50 Hz thread + watchdog.
# Lock-free: state is replaced by single assignments, so estop() is safe to call
# from a signal handler even if the main thread is in the middle of set_wz().
# ----------------------------------------------------------------------------
class Commander:
    def __init__(self, sink, stale_limit, burst=0.5):
        self.sink = sink
        self.stale_limit = stale_limit
        self.burst = burst
        self._cmd = (0.0, 0.0)      # (wz, monotonic stamp)
        self._mode = None
        self._estop = False
        self._run = False
        self._thread = None
        self.fault = None           # first publish exception, if any

    # ---- called from the vision loop / signal handler -----------------------
    def set_wz(self, wz):
        if not self._estop:
            self._cmd = (wz, time.monotonic())

    def set_mode(self, mode):
        self._mode = mode

    def estop(self):
        """Latch zero output (no locks; signal-handler safe)."""
        self._estop = True
        self._cmd = (0.0, 0.0)
        self._mode = None

    @property
    def estopped(self):
        return self._estop

    # ---- publisher thread ----------------------------------------------------
    def start(self):
        self._run = True
        self._thread = threading.Thread(target=self._loop, daemon=True)
        self._thread.start()

    def _publish(self, wz, mode=None):
        try:
            self.sink.send(wz, mode)
        except Exception as e:      # a publish failure is a control fault, not noise
            if self.fault is None:
                self.fault = e
                self._estop = True
                self._cmd = (0.0, 0.0)
                self._mode = None
                print(f"\n[PUBLISH FAULT] {e!r} -- latching stop")

    def _loop(self):
        nxt = time.monotonic()
        while self._run:
            if self._estop:
                wz, mode = 0.0, None
            else:
                wz_cmd, stamp = self._cmd
                stale = time.monotonic() - stamp > self.stale_limit
                wz = 0.0 if stale else wz_cmd
                mode = self._mode
            self._publish(wz, mode)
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
            self._publish(0.0, None)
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
    ap = argparse.ArgumentParser(description="Yaw-only AprilTag visual servoing (dry run unless --hardware)")
    ap.add_argument("--make-marker", type=int, metavar="ID")
    ap.add_argument("--hardware", action="store_true",
                    help="actually publish to the robot (default: dry run, print only)")
    ap.add_argument("--engage", action="store_true",
                    help="select stand (3 s) then trot (1 s) before tracking")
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
    ap.add_argument("--deadband", type=float, default=0.1,
                    help="no yaw while the tag centre is within +/- this FRACTION OF FRAME "
                         "WIDTH of the image centre (0.10 = +/-10%%)")
    ap.add_argument("--kp-w", type=float, default=0.6,
                    help="yaw gain on normalised error (outside the deadband)")
    ap.add_argument("--max-w", type=float, default=0.8,
                    help="max |wz| (normalised joystick units, 0..1)")
    ap.add_argument("--min-wz", type=float, default=0.0,
                    help="smallest non-zero |wz| to send (for firmware stick deadzones)")
    ap.add_argument("--slew", type=float, default=0.0,
                    help="max change of wz per second while tracking (0 = off); "
                         "stopping is never slewed")
    ap.add_argument("--invert-yaw", action="store_true",
                    help="flip the turn direction if the robot turns away from the tag")
    ap.add_argument("--smooth", type=float, default=0.5,
                    help="EMA factor on tag x (1.0 = no smoothing)")
    ap.add_argument("--hold-time", type=float, default=0.0,
                    help="seconds to HOLD the last yaw after a missed detection "
                         "(default 0 = stop yaw on the first missed frame)")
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

        if args.engage and not stop.is_set():
            engage(commander, stop)

        last_seen = None
        u_s = None
        wz_out = 0.0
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

            frame = rotate_frame(frame, args.rotate)
            h, w = frame.shape[:2]
            if first:
                print(f"first frame: {w}x{h}")
                first = False
            elif not warned_slow and n_loops > 10 and dt > args.stale_limit:
                print(f"WARNING: loop period {loop_ms:.0f} ms exceeds --stale-limit "
                      f"({args.stale_limit * 1000:.0f} ms); the publisher will zero yaw "
                      "between frames. Lower resolution / raise --decimate, or raise --stale-limit.")
                warned_slow = True

            gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
            t0 = time.monotonic()
            tags = detector.detect(gray)
            det_ms = (time.monotonic() - t0) * 1000.0

            found = None
            for t in tags:
                if t.tag_id == args.id and t.decision_margin >= args.min_margin:
                    found = t
                    break

            now = time.monotonic()
            err = None
            if found is not None:
                last_seen = now
                u = float(found.center[0])
                u_s = u if u_s is None else args.smooth * u + (1 - args.smooth) * u_s
                target, err = yaw_command(u_s, w, args.deadband, args.kp_w,
                                          args.max_w, args.min_wz, args.invert_yaw)
                if args.slew > 0:
                    step = args.slew * dt
                    target = float(np.clip(target, wz_out - step, wz_out + step))
                wz_out = target
                state = "CENTERED" if wz_out == 0.0 else "TURNING"
                color = (0, 255, 0)
            else:
                lost = None if last_seen is None else now - last_seen
                if lost is None or lost >= args.lost_timeout:
                    wz_out = 0.0
                    u_s = None
                    state = "NO TAG - STOPPED"
                    color = (0, 0, 255)
                elif lost < args.hold_time:
                    state = f"TAG LOST {lost:.1f}s - holding"
                    color = (0, 165, 255)
                else:
                    wz_out = 0.0        # stop turning on the first missed frame
                    state = f"TAG LOST {lost:.1f}s - STOPPED"
                    color = (0, 165, 255)

            commander.set_wz(wz_out)    # refreshed every loop -> watchdog stays fed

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
            put_text(frame,
                     f"wz={wz_out:+.2f}  err={'--' if err is None else f'{err:+.2f}'}",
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
