"""Puppet: watch a person and copy them.

- They spin around      -> the robot turns 90 deg the same way and back, its head
                           counter-rotating to keep the camera on them (neck: +/-26 deg)
- They crouch           -> the robot crouches
- They shake head       -> the robot shakes its head
- They raise one hand   -> the robot lifts its front leg on the mirrored side
                           (person's left hand -> robot's right leg)
- While it sees someone -> HEART on the face screen

Vision runs on a background thread (camera -> MediaPipe Pose lite -> gesture
rules in pose_gestures.py); the main thread drives the robot. A debug page
streams what the camera sees, with the detected body drawn on top:
http://<robot-ip>:<stream-port>/  (--stream-port 0 turns it off).

On the DevKit it uses the head camera. Locally, use your webcam with the sim:

    ./sim/run.sh --source webcam --debug
"""

from __future__ import annotations

import argparse
import logging
import queue
import sys
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

import cv2
import mediapipe as mp
from mediapipe.tasks.python import BaseOptions
from mediapipe.tasks.python.vision import PoseLandmarker, PoseLandmarkerOptions, PoseLandmarksConnections, RunningMode
from palmimo_sdk import DynamixelDriver, FaceDisplay, HeadCamera, HeadCameraConfig, MotionCancelled, Palmimo
from palmimo_sdk.robot import WakeAbortedError
from palmimo_sdk.shutdown import (
    TERMINATING_SIGNALS,
    StopRequest,
    interrupt_on_signals,
    park,
    signals_ignored,
    stop_flag_on_signals,
)
from palmimo_sdk.download import default_model_dir, download_atomic

from motions import FRONT_LEFT, FRONT_RIGHT, crouch, lift_leg, turn_keeping_gaze
from pose_gestures import GestureRecognizer, features

logger = logging.getLogger("puppet")

MODEL_URL = (
    "https://storage.googleapis.com/mediapipe-models/pose_landmarker/"
    "pose_landmarker_lite/float16/latest/pose_landmarker_lite.task"
)
MODEL_SHA256 = "59929e1d1ee95287735ddd833b19cf4ac46d29bc7afddbbf6753c459690d574a"  # 5,777,746 bytes
MODEL_PATH = default_model_dir() / "mediapipe" / "pose_landmarker_lite.task"

SEEN_FACE, UNSEEN_FACE = "heart", "thinking"
SEEN_GRACE_S = 1.0  # keep "seen" this long after the last detection, so one missed frame doesn't flicker the face


def load_model(path: Path) -> PoseLandmarker:
    if not path.exists():
        logger.info("downloading pose model to %s", path)
        path.parent.mkdir(parents=True, exist_ok=True)
        download_atomic(MODEL_URL, path, timeout=60, sha256=MODEL_SHA256)
    options = PoseLandmarkerOptions(
        base_options=BaseOptions(model_asset_path=str(path)),
        running_mode=RunningMode.VIDEO,
        num_poses=1,
    )
    return PoseLandmarker.create_from_options(options)


class LatestFrame(threading.Thread):
    """Reads a cv2.VideoCapture as fast as it delivers and keeps only the newest frame.

    Reading frames one by one at the detector's pace lets the capture buffer
    fill up, so the robot reacts to what happened seconds ago. Here a slow
    detector simply skips frames instead.
    """

    def __init__(self, cap: cv2.VideoCapture) -> None:
        super().__init__(daemon=True, name="webcam")
        self.cap = cap
        self.lock = threading.Lock()
        self.frame = None
        self.running = True
        cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)

    def run(self) -> None:
        while self.running:
            ok, frame = self.cap.read()
            if ok:
                with self.lock:
                    self.frame = frame

    def read(self):
        with self.lock:
            frame, self.frame = self.frame, None  # each frame is processed once
        return frame


class DebugStream:
    """Serves the annotated camera view as MJPEG: open http://<host>:<port>/ in a browser.

    Frames are only JPEG-encoded while someone is watching. No authentication:
    anyone on the same network can view it, so turn it off (port 0) when not debugging.
    """

    def __init__(self, port: int) -> None:
        self.cond = threading.Condition()
        self.jpeg: bytes | None = None
        self.viewers = 0
        stream = self

        class Handler(BaseHTTPRequestHandler):
            def log_message(self, *args) -> None:  # keep the app log readable
                pass

            def do_GET(self) -> None:
                if self.path == "/":
                    body = (
                        b"<!doctype html><title>Palmimo camera</title>"
                        b"<style>body{margin:0;background:#111;color:#ddd;font:14px monospace}"
                        b"img{display:block;max-width:100vw;max-height:100vh;margin:auto}</style>"
                        b"<img src='/stream' alt='Palmimo head camera'>"
                    )
                    self.send_response(200)
                    self.send_header("Content-Type", "text/html")
                    self.send_header("Content-Length", str(len(body)))
                    self.end_headers()
                    self.wfile.write(body)
                    return
                if self.path != "/stream":
                    self.send_error(404)
                    return
                self.send_response(200)
                self.send_header("Content-Type", "multipart/x-mixed-replace; boundary=frame")
                self.send_header("Cache-Control", "no-store")
                self.end_headers()
                with stream.cond:
                    stream.viewers += 1
                try:
                    last = None
                    while True:
                        with stream.cond:
                            stream.cond.wait_for(lambda: stream.jpeg is not last, timeout=2.0)
                            jpeg = last = stream.jpeg
                        if jpeg is None:
                            continue
                        self.wfile.write(b"--frame\r\nContent-Type: image/jpeg\r\nContent-Length: %d\r\n\r\n" % len(jpeg))
                        self.wfile.write(jpeg + b"\r\n")
                except (BrokenPipeError, ConnectionResetError):
                    pass
                finally:
                    with stream.cond:
                        stream.viewers -= 1

        self.server = ThreadingHTTPServer(("0.0.0.0", port), Handler)
        self.server.daemon_threads = True
        threading.Thread(target=self.server.serve_forever, daemon=True, name="debug-stream").start()
        logger.info("camera debug stream: http://<this-device>:%d/", port)

    @property
    def watching(self) -> bool:
        return self.viewers > 0

    def publish(self, frame) -> None:
        ok, buf = cv2.imencode(".jpg", frame, [cv2.IMWRITE_JPEG_QUALITY, 70])
        if ok:
            with self.cond:
                self.jpeg = buf.tobytes()
                self.cond.notify_all()


def annotate(frame, pose, status: list[str]) -> None:
    """Draw the detected body and status lines onto *frame* in place."""
    h, w = frame.shape[:2]
    if pose:
        pts = [(int(p.x * w), int(p.y * h), getattr(p, "visibility", 1.0) or 0.0) for p in pose]
        for c in PoseLandmarksConnections.POSE_LANDMARKS:
            a, b = pts[c.start], pts[c.end]
            if a[2] > 0.5 and b[2] > 0.5:
                cv2.line(frame, a[:2], b[:2], (80, 220, 80), 2)
        for x, y, v in pts:
            if v > 0.5:
                cv2.circle(frame, (x, y), 3, (40, 160, 255), -1)
    for i, line in enumerate(status):
        y = 22 + i * 22
        cv2.putText(frame, line, (10, y), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 0), 3, cv2.LINE_AA)
        cv2.putText(frame, line, (10, y), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 1, cv2.LINE_AA)


class Vision(threading.Thread):
    """Camera frames -> pose -> gestures. Gestures go into *events*; the latest is kept."""

    def __init__(self, read_frame, events: queue.Queue, debug: bool, flip_direction: bool, stream: DebugStream | None) -> None:
        super().__init__(daemon=True, name="vision")
        self.read_frame = read_frame
        self.events = events
        self.debug = debug
        self.flip = flip_direction
        self.stream = stream
        self.recognizer = GestureRecognizer()
        self.paused = threading.Event()
        self.last_seen = 0.0
        self.last_event = "-"
        self.stop_flag = threading.Event()

    @property
    def person_seen(self) -> bool:
        return time.monotonic() - self.last_seen < SEEN_GRACE_S

    def run(self) -> None:
        landmarker = load_model(MODEL_PATH)
        t0 = time.monotonic()
        frames, fps, last_report = 0, 0.0, t0
        while not self.stop_flag.is_set():
            frame = self.read_frame()
            if frame is None:
                time.sleep(0.005)
                continue
            now = time.monotonic()
            rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            result = landmarker.detect_for_video(mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb), int((now - t0) * 1000))
            infer_ms = (time.monotonic() - now) * 1000
            frames += 1
            h, w = frame.shape[:2]
            pose = result.pose_landmarks[0] if result.pose_landmarks else None
            f = features(pose, w, h, now) if pose else None
            if f is not None:
                self.last_seen = now
            if f is not None and not self.paused.is_set():
                event = self.recognizer.update(f)
                if event:
                    if self.flip and event.startswith("spin"):
                        event = "spin_right" if event == "spin_left" else "spin_left"
                    self.last_event = event
                    logger.info("saw: %s", event)
                    try:
                        self.events.put_nowait(event)
                    except queue.Full:
                        pass

            if now - last_report >= 0.5:
                fps = frames / (now - last_report)
                frames, last_report = 0, now
                if self.debug:
                    logger.info("[%4.1f fps, %3.0f ms] %s", fps, infer_ms, describe(f, self.recognizer))
            if self.stream is not None and self.stream.watching:
                annotate(frame, pose, [
                    f"{w}x{h}  {fps:4.1f} fps  pose {infer_ms:3.0f} ms",
                    describe(f, self.recognizer),
                    f"last gesture: {self.last_event}" + ("  (robot busy)" if self.paused.is_set() else ""),
                ])
                self.stream.publish(frame)
        landmarker.close()


def describe(f, recognizer: GestureRecognizer) -> str:
    if f is None:
        return "no person"
    def num(v, fmt):
        return "--" if v is None else format(v, fmt)
    return (
        f"shoulders {f.shoulder_width:.2f}/{recognizer.spin.baseline or 0:.2f} facing={'y' if f.facing_camera else 'n'} "
        f"knee {num(f.knee_angle, '3.0f')} head {num(f.head_yaw, '+.2f')} "
        f"hands L{num(f.left_hand_up, '+.1f')} R{num(f.right_hand_up, '+.1f')} spin {recognizer.spin.phase}"
    )


def main() -> None:
    parser = argparse.ArgumentParser(description="Copy a person's spin, crouch, head shake and raised hand")
    parser.add_argument("--source", choices=("robot", "webcam"), default="robot", help="robot head camera, or this computer's webcam")
    parser.add_argument("--webcam-index", type=int, default=0)
    parser.add_argument("--spin-degrees", type=float, default=90.0, help="how far the robot turns when copying a spin")
    parser.add_argument("--stay-turned", action="store_true", help="stay turned instead of turning back to face the person")
    parser.add_argument("--crouch-depth", type=float, default=30.0, help="robot crouch depth in mm")
    parser.add_argument("--flip-direction", action="store_true", help="swap spin directions (if the camera image is mirrored)")
    parser.add_argument("--stream-port", type=int, default=8080, help="camera debug page port; 0 = off")
    parser.add_argument("--no-stream", action="store_true", help="turn the camera debug page off")
    parser.add_argument("--debug", action="store_true", help="log pose measurements twice a second")
    args = parser.parse_args()

    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")

    if args.source == "webcam":
        cap = cv2.VideoCapture(args.webcam_index)
        if not cap.isOpened():
            raise SystemExit("could not open the webcam (on macOS, allow camera access for your terminal)")
        reader = LatestFrame(cap)
        reader.start()
        read_frame, camera = reader.read, None
    else:
        cap = reader = None
        camera = HeadCamera(HeadCameraConfig(proc_width=640, proc_height=480))

        def read_frame():
            return robot.camera.latest(timeout=1.0)  # the SDK's drain keeps only the newest frame

    robot = Palmimo(driver=DynamixelDriver(), display=FaceDisplay(), camera=camera)
    events: queue.Queue = queue.Queue(maxsize=1)
    stream = DebugStream(args.stream_port) if args.stream_port and not args.no_stream else None
    vision = Vision(read_frame, events, args.debug, args.flip_direction, stream)

    def resting_face() -> str:
        return SEEN_FACE if vision.person_seen else UNSEEN_FACE

    def copy(event: str) -> None:
        """Perform the robot's version of *event* (blocks until the move is done)."""
        logger.info("copying: %s", event)
        if event in ("spin_left", "spin_right"):
            robot.set_expression("laugh")
            degrees = args.spin_degrees if event == "spin_left" else -args.spin_degrees
            turn_keeping_gaze(robot, degrees, turn_back=not args.stay_turned)
        elif event == "crouch":
            robot.set_expression("surprised")
            crouch(robot, args.crouch_depth)
        elif event == "head_shake":
            robot.set_expression("thinking")
            robot.head_shake()
            robot.run(seconds=1.6)
        elif event in ("left_hand_up", "right_hand_up"):
            # Mirror: the person's left hand -> the robot's right front leg.
            robot.set_expression("happy")
            lift_leg(robot, FRONT_RIGHT if event == "left_hand_up" else FRONT_LEFT)

    def watch_loop(stop) -> None:
        """Main loop: copy gestures until *stop()* turns true."""
        face = resting_face()
        robot.set_expression(face)
        logger.info("watching -- spin around, crouch, shake your head, or raise a hand")
        while not stop():
            if resting_face() != face:
                face = resting_face()
                robot.set_expression(face)
            try:
                event = events.get(timeout=0.05)
            except queue.Empty:
                robot.run(seconds=0.1)  # keep the control loop ticking while idle
                continue
            vision.paused.set()  # don't react to our own reaction's aftermath
            copy(event)
            face = resting_face()
            robot.set_expression(face)
            with events.mutex:
                events.queue.clear()
            vision.recognizer.reset()
            vision.paused.clear()

    # Stopping safely, following palmimo_sdk.shutdown (devkit doc/explanation/shutdown.md):
    # every way out must reach park(), which returns the legs, soft-releases the
    # neck and cuts torque. The Portal's Stop sends SIGTERM, whose default kills
    # the process with the servos still energised -- so it is handled in layers:
    #   - signals_ignored: from the moment the inner layers hand SIGTERM/SIGHUP back
    #     until park() has finished, they are ignored rather than fatal.
    #   - interrupt_on_signals: over connect()/wake (torque already on, no loop to
    #     poll a flag yet) a stop signal unwinds straight to park().
    #   - stop_flag_on_signals: inside the watch loop a stop signal only sets a flag;
    #     a watcher thread then calls robot.cancel() (the one thread-safe Palmimo
    #     method), so even a 15 s spin ends at the next frame with MotionCancelled.
    #     A second signal falls through to the interrupt layer.
    stop_request = StopRequest()
    stopped_cleanly = False
    finished = threading.Event()

    def cancel_on_stop() -> None:
        while not finished.wait(0.05):
            if stop_request.is_set():
                robot.cancel()
                return

    with signals_ignored(*TERMINATING_SIGNALS):
        try:
            with interrupt_on_signals(stop_request):
                robot.connect()  # opens servos, face, camera; wakes the robot
                vision.start()
                threading.Thread(target=cancel_on_stop, daemon=True, name="cancel-on-stop").start()
                with stop_flag_on_signals(stop_request) as stop:
                    try:
                        watch_loop(stop)
                    except MotionCancelled:
                        pass  # the move already glided the legs back to a stance
                    if stop():
                        logger.info("stop requested; parking the robot")
            stopped_cleanly = True
        except WakeAbortedError as error:
            logger.error(
                "the robot could not wake up: %s\n"
                "  The head is probably resting on the torso plate. Stop the app, lift the head\n"
                "  upright by hand, and start again. If the error lists latched servo errors,\n"
                "  power-cycle the robot (unplug the AC adapter).", error,
            )
        except KeyboardInterrupt:  # a signal during connect/wake, Ctrl-C, or a second signal
            logger.info("interrupted; parking the robot")
        except Exception:
            logger.exception("crashed; parking the robot")
        finally:
            finished.set()
            vision.stop_flag.set()
            if vision.is_alive():
                vision.join(timeout=2.0)  # let it finish its frame before the camera closes
            if reader is not None:
                reader.running = False
            if cap is not None:
                cap.release()
            # legs=False after a crash or interrupt: release torque without
            # streaming more motion at a robot that may be in a bad state.
            park(robot, legs=stopped_cleanly, out=sys.stderr)
    if stop_request.seconds_since() is not None:
        logger.info("stopped %.1f s after the stop request", stop_request.seconds_since())
    logger.info("done")


if __name__ == "__main__":
    main()
