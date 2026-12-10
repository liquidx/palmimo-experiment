"""Imitation demo: watch a person and copy them.

- They spin around   -> the robot turns a full circle the same way
- They crouch        -> the robot crouches
- They shake head    -> the robot shakes its head

Vision runs on a background thread (camera -> MediaPipe Pose lite -> gesture
rules in pose_gestures.py); the main thread drives the robot. On the DevKit
it uses the head camera. Locally, use your webcam with the 3D sim:

    ./sim/run.sh imitate.py --source webcam --debug
"""

from __future__ import annotations

import argparse
import logging
import queue
import threading
import time
from pathlib import Path

import cv2
import mediapipe as mp
from mediapipe.tasks.python import BaseOptions
from mediapipe.tasks.python.vision import PoseLandmarker, PoseLandmarkerOptions, RunningMode
from palmimo_sdk import DynamixelDriver, FaceDisplay, HeadCamera, HeadCameraConfig, Palmimo
from palmimo_sdk.download import default_model_dir, download_atomic

from motions import crouch, turn
from pose_gestures import GestureRecognizer, features

logger = logging.getLogger("imitate")

MODEL_URL = (
    "https://storage.googleapis.com/mediapipe-models/pose_landmarker/"
    "pose_landmarker_lite/float16/latest/pose_landmarker_lite.task"
)
MODEL_SHA256 = "59929e1d1ee95287735ddd833b19cf4ac46d29bc7afddbbf6753c459690d574a"  # 5,777,746 bytes
MODEL_PATH = default_model_dir() / "mediapipe" / "pose_landmarker_lite.task"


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


class Vision(threading.Thread):
    """Camera frames -> pose -> gestures. Gestures go into *events*; the latest is kept."""

    def __init__(self, read_frame, events: queue.Queue, debug: bool, flip_direction: bool) -> None:
        super().__init__(daemon=True, name="vision")
        self.read_frame = read_frame
        self.events = events
        self.debug = debug
        self.flip = flip_direction
        self.recognizer = GestureRecognizer()
        self.paused = threading.Event()
        self.person_seen = False
        self.stop_flag = threading.Event()

    def run(self) -> None:
        landmarker = load_model(MODEL_PATH)
        t0 = time.monotonic()
        frames, last_report = 0, t0
        while not self.stop_flag.is_set():
            frame = self.read_frame()
            if frame is None:
                time.sleep(0.05)
                continue
            now = time.monotonic()
            rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            result = landmarker.detect_for_video(mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb), int((now - t0) * 1000))
            frames += 1
            f = None
            if result.pose_landmarks:
                h, w = frame.shape[:2]
                f = features(result.pose_landmarks[0], w, h, now)
            self.person_seen = f is not None
            if f is not None and not self.paused.is_set():
                event = self.recognizer.update(f)
                if event:
                    if self.flip and event.startswith("spin"):
                        event = "spin_right" if event == "spin_left" else "spin_left"
                    logger.info("saw: %s", event)
                    try:
                        self.events.put_nowait(event)
                    except queue.Full:
                        pass
            if self.debug and now - last_report >= 0.5:
                fps = frames / (now - last_report)
                frames, last_report = 0, now
                if f is None:
                    logger.info("[%4.1f fps] no person", fps)
                else:
                    knee = "--" if f.knee_angle is None else f"{f.knee_angle:3.0f}"
                    yaw = "--" if f.head_yaw is None else f"{f.head_yaw:+.2f}"
                    base = self.recognizer.spin.baseline or 0
                    logger.info(
                        "[%4.1f fps] shoulders %.2f (front %.2f) facing=%s nose %+.2f | knee %s | head yaw %s | spin phase %d",
                        fps, f.shoulder_width, base, f.facing_camera, f.nose_offset, knee, yaw, self.recognizer.spin.phase,
                    )
        landmarker.close()


def main() -> None:
    parser = argparse.ArgumentParser(description="Copy a person's spin, crouch and head shake")
    parser.add_argument("--source", choices=("robot", "webcam"), default="robot", help="robot head camera, or this computer's webcam")
    parser.add_argument("--webcam-index", type=int, default=0)
    parser.add_argument("--spin-degrees", type=float, default=360.0, help="how far the robot turns when copying a spin")
    parser.add_argument("--crouch-depth", type=float, default=30.0, help="robot crouch depth in mm")
    parser.add_argument("--flip-direction", action="store_true", help="swap spin directions (if the camera image is mirrored)")
    parser.add_argument("--debug", action="store_true", help="log pose measurements twice a second")
    args = parser.parse_args()

    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")

    if args.source == "webcam":
        cap = cv2.VideoCapture(args.webcam_index)
        if not cap.isOpened():
            raise SystemExit("could not open the webcam (on macOS, allow camera access for your terminal)")
        camera = None

        def read_frame():
            ok, frame = cap.read()
            return frame if ok else None
    else:
        cap = None
        camera = HeadCamera(HeadCameraConfig(proc_width=640, proc_height=480))

        def read_frame():
            return robot.camera.latest(timeout=1.0)

    robot = Palmimo(driver=DynamixelDriver(), display=FaceDisplay(), camera=camera)
    events: queue.Queue = queue.Queue(maxsize=1)
    vision = Vision(read_frame, events, args.debug, args.flip_direction)

    with robot:
        vision.start()
        robot.set_expression("thinking")
        logger.info("watching -- spin around, crouch, or shake your head")
        seen = False
        try:
            while True:
                if vision.person_seen != seen:
                    seen = vision.person_seen
                    robot.set_expression("happy" if seen else "thinking")
                try:
                    event = events.get(timeout=0.05)
                except queue.Empty:
                    robot.run(seconds=0.1)  # keep the control loop ticking while idle
                    continue

                vision.paused.set()  # don't react to our own reaction's aftermath
                logger.info("copying: %s", event)
                if event in ("spin_left", "spin_right"):
                    robot.set_expression("laugh")
                    turn(robot, args.spin_degrees if event == "spin_left" else -args.spin_degrees)
                elif event == "crouch":
                    robot.set_expression("surprised")
                    crouch(robot, args.crouch_depth)
                elif event == "head_shake":
                    robot.set_expression("thinking")
                    robot.head_shake()
                    robot.run(seconds=1.6)
                robot.set_expression("happy" if vision.person_seen else "thinking")
                with events.mutex:
                    events.queue.clear()
                vision.recognizer.reset()
                vision.paused.clear()
        except KeyboardInterrupt:
            pass
        finally:
            vision.stop_flag.set()
            if cap is not None:
                cap.release()
    logger.info("done")


if __name__ == "__main__":
    main()
