"""Turn MediaPipe Pose landmarks into imitation gestures: spin, crouch, head shake.

Pure Python (no camera, no model) so the rules can be unit-tested and tuned.
All thresholds are scale-free: lengths are divided by the person's torso
length, so it works near or far from the camera.

Directions are in the camera's raw (un-mirrored) image: +x is image right.
A person facing the camera who turns to *their* left turns counter-clockwise
seen from above, and their nose first moves toward image right.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

# MediaPipe Pose landmark indices.
NOSE, L_EAR, R_EAR = 0, 7, 8
L_SHOULDER, R_SHOULDER = 11, 12
L_WRIST, R_WRIST = 15, 16
L_HIP, R_HIP = 23, 24
L_KNEE, R_KNEE = 25, 26
L_ANKLE, R_ANKLE = 27, 28

VISIBLE = 0.5


@dataclass
class Features:
    """Per-frame measurements, all scale-free (divided by torso length)."""

    t: float                        # seconds
    shoulder_width: float           # shoulder distance / torso length; drops when side-on
    facing_camera: bool             # face visible and left shoulder on image right
    nose_offset: float              # nose x vs shoulder centre / torso length (+ = image right)
    head_yaw: float | None          # nose x vs ear centre / ear distance (+ = image right); None if ears hidden
    knee_angle: float | None        # smallest visible hip-knee-ankle angle, degrees (180 = straight)
    hip_height: float               # hip centre y / torso length (image y grows downward)
    left_hand_up: float | None = None   # person's LEFT wrist height above its shoulder / torso length; None if hidden
    right_hand_up: float | None = None  # person's RIGHT wrist height above its shoulder / torso length


def _xy(lm, i: int, w: int, h: int) -> tuple[float, float]:
    return lm[i].x * w, lm[i].y * h


def _vis(lm, i: int) -> float:
    return getattr(lm[i], "visibility", 1.0) or 0.0


def _angle(a, b, c) -> float:
    """Angle at b, degrees."""
    v1 = (a[0] - b[0], a[1] - b[1])
    v2 = (c[0] - b[0], c[1] - b[1])
    n = math.hypot(*v1) * math.hypot(*v2)
    if n == 0:
        return 180.0
    cos = max(-1.0, min(1.0, (v1[0] * v2[0] + v1[1] * v2[1]) / n))
    return math.degrees(math.acos(cos))


def features(landmarks, width: int, height: int, t: float) -> Features | None:
    """Measurements from one frame's 33 image landmarks, or None if the torso isn't visible."""
    lm = landmarks
    if min(_vis(lm, i) for i in (L_SHOULDER, R_SHOULDER, L_HIP, R_HIP)) < VISIBLE:
        return None
    ls, rs = _xy(lm, L_SHOULDER, width, height), _xy(lm, R_SHOULDER, width, height)
    lh, rh = _xy(lm, L_HIP, width, height), _xy(lm, R_HIP, width, height)
    mid_s = ((ls[0] + rs[0]) / 2, (ls[1] + rs[1]) / 2)
    mid_h = ((lh[0] + rh[0]) / 2, (lh[1] + rh[1]) / 2)
    torso = math.dist(mid_s, mid_h)
    if torso < 1e-6:
        return None
    nose = _xy(lm, NOSE, width, height)

    head_yaw = None
    if min(_vis(lm, L_EAR), _vis(lm, R_EAR), _vis(lm, NOSE)) >= VISIBLE:
        le, re = _xy(lm, L_EAR, width, height), _xy(lm, R_EAR, width, height)
        ear_dist = math.dist(le, re)
        if ear_dist > 1e-6:
            head_yaw = (nose[0] - (le[0] + re[0]) / 2) / ear_dist

    knees = []
    for hip, knee, ankle in ((L_HIP, L_KNEE, L_ANKLE), (R_HIP, R_KNEE, R_ANKLE)):
        if min(_vis(lm, hip), _vis(lm, knee), _vis(lm, ankle)) >= VISIBLE:
            knees.append(_angle(_xy(lm, hip, width, height), _xy(lm, knee, width, height), _xy(lm, ankle, width, height)))

    def hand_up(wrist: int, shoulder: tuple[float, float]) -> float | None:
        if _vis(lm, wrist) < VISIBLE:
            return None
        return (shoulder[1] - _xy(lm, wrist, width, height)[1]) / torso  # image y grows downward

    return Features(
        t=t,
        shoulder_width=math.dist(ls, rs) / torso,
        # Facing the camera, the person's left shoulder is on the image's right (un-mirrored image).
        facing_camera=_vis(lm, NOSE) >= VISIBLE and ls[0] > rs[0],
        nose_offset=(nose[0] - mid_s[0]) / torso,
        head_yaw=head_yaw,
        knee_angle=min(knees) if knees else None,
        hip_height=mid_h[1] / torso,
        left_hand_up=hand_up(L_WRIST, ls),
        right_hand_up=hand_up(R_WRIST, rs),
    )


class SpinDetector:
    """A full turn: side-on, (back), side-on again, then facing the camera -- within *window_s*.

    A 360 deg spin goes side-on twice (at 90 and 270 deg); turning around once
    and stopping only goes side-on once, so it does not count. Direction comes
    from which way the nose moved as the first side-on began.
    """

    def __init__(self, narrow: float = 0.45, window_s: float = 6.0) -> None:
        self.narrow = narrow            # side-on when shoulder width < narrow * front baseline
        self.window_s = window_s
        self.baseline: float | None = None
        self.reset()

    def reset(self) -> None:
        self.phase = 0                  # 0 front, 1 first side, 2 between, 3 second side
        self.started = 0.0
        self.direction = 0
        self._last_offset = 0.0

    def update(self, f: Features) -> str | None:
        if f.facing_camera and self.phase == 0:
            self.baseline = f.shoulder_width if self.baseline is None else 0.9 * self.baseline + 0.1 * f.shoulder_width
        if self.baseline is None:
            return None
        side_on = f.shoulder_width < self.narrow * self.baseline
        if self.phase and f.t - self.started > self.window_s:
            self.reset()
        if self.phase == 0:
            if side_on:
                self.phase, self.started = 1, f.t
                self.direction = 1 if self._last_offset > 0 else -1  # nose toward image right = CCW
            else:
                self._last_offset = f.nose_offset
        elif self.phase == 1 and not side_on:
            self.phase = 2
        elif self.phase == 2 and side_on:
            self.phase = 3
        elif self.phase == 3 and not side_on and f.facing_camera:
            event = "spin_left" if self.direction > 0 else "spin_right"
            self.reset()
            return event
        return None


class CrouchDetector:
    """Knees bent below *bent* degrees for *hold_s*; re-arms once they straighten past *straight*.

    If the knees are out of frame, falls back to the hips dropping by
    *hip_drop* torso lengths below their standing height.
    """

    def __init__(self, bent: float = 110.0, straight: float = 150.0, hold_s: float = 0.25, hip_drop: float = 0.4) -> None:
        self.bent, self.straight, self.hold_s, self.hip_drop = bent, straight, hold_s, hip_drop
        self.standing_hip: float | None = None
        self.armed = True
        self.since: float | None = None

    def update(self, f: Features) -> str | None:
        if f.knee_angle is not None:
            low = f.knee_angle < self.bent
            standing = f.knee_angle > self.straight
        else:
            if self.standing_hip is None:
                self.standing_hip = f.hip_height
            drop = f.hip_height - self.standing_hip
            low = drop > self.hip_drop
            standing = drop < self.hip_drop / 3
        if standing:
            self.armed, self.since = True, None
            self.standing_hip = f.hip_height if self.standing_hip is None else 0.9 * self.standing_hip + 0.1 * f.hip_height
            return None
        if low and self.armed:
            self.since = f.t if self.since is None else self.since
            if f.t - self.since >= self.hold_s:
                self.armed, self.since = False, None
                return "crouch"
        elif not low:
            self.since = None
        return None


class HeadShakeDetector:
    """Head turned side to side: at least *reversals* direction changes of *amplitude* within *window_s*.

    Only while the body faces the camera, so a spin doesn't count as a shake.
    """

    def __init__(self, amplitude: float = 0.25, reversals: int = 3, window_s: float = 2.0) -> None:
        self.amplitude, self.reversals, self.window_s = amplitude, reversals, window_s
        self.reset()

    def reset(self) -> None:
        self.turns: list[float] = []
        self.extreme: float | None = None
        self.going = 0

    def update(self, f: Features) -> str | None:
        if f.head_yaw is None or not f.facing_camera:
            self.reset()
            return None
        y = f.head_yaw
        if self.extreme is None:
            self.extreme = y
            return None
        if self.going >= 0 and y > self.extreme:
            self.extreme, self.going = y, 1
        elif self.going <= 0 and y < self.extreme:
            self.extreme, self.going = y, -1
        elif abs(y - self.extreme) > self.amplitude:
            self.turns.append(f.t)
            self.extreme, self.going = y, -self.going if self.going else (1 if y > self.extreme else -1)
        self.turns = [t for t in self.turns if f.t - t <= self.window_s]
        if len(self.turns) >= self.reversals:
            self.reset()
            return "head_shake"
        return None


class HandRaiseDetector:
    """A hand held above its shoulder by *above* torso lengths for *hold_s*.

    Emits "left_hand_up" / "right_hand_up" (the PERSON's left/right, as
    MediaPipe labels them) once per raise; re-arms when that hand comes back
    down below the shoulder.
    """

    def __init__(self, above: float = 0.3, hold_s: float = 0.3) -> None:
        self.above, self.hold_s = above, hold_s
        self.armed = {"left": True, "right": True}
        self.since: dict[str, float | None] = {"left": None, "right": None}

    def reset(self) -> None:
        self.since = {"left": None, "right": None}

    def update(self, f: Features) -> str | None:
        for side, height in (("left", f.left_hand_up), ("right", f.right_hand_up)):
            if height is None or height < 0:
                self.armed[side], self.since[side] = True, None
                continue
            if height > self.above and self.armed[side]:
                self.since[side] = f.t if self.since[side] is None else self.since[side]
                if f.t - self.since[side] >= self.hold_s:
                    self.armed[side], self.since[side] = False, None
                    return f"{side}_hand_up"
            elif height <= self.above:
                self.since[side] = None
        return None


class GestureRecognizer:
    """Runs the three detectors on each frame's features."""

    def __init__(self) -> None:
        self.spin = SpinDetector()
        self.crouch = CrouchDetector()
        self.shake = HeadShakeDetector()
        self.hand = HandRaiseDetector()

    def reset(self) -> None:
        self.spin.reset()
        self.shake.reset()
        self.crouch.since = None
        self.hand.reset()

    def update(self, f: Features) -> str | None:
        # Spin first: while turning, the head and knees read oddly, so it takes priority.
        spin = self.spin.update(f)
        if spin:
            return spin
        if self.spin.phase:
            return None
        return self.crouch.update(f) or self.hand.update(f) or self.shake.update(f)
