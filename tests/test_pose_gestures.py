"""Synthetic feature sequences for the imitation gesture detectors."""

import math
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from pose_gestures import Features, GestureRecognizer, HeadShakeDetector  # noqa: E402

DT = 1 / 15  # camera rate


def frame(t, width=0.8, facing=True, nose=0.0, yaw=0.0, knee=175.0, hip=2.0, left=-0.9, right=-0.9):
    return Features(t=t, shoulder_width=width, facing_camera=facing, nose_offset=nose,
                    head_yaw=yaw if facing else None, knee_angle=knee, hip_height=hip,
                    left_hand_up=left, right_hand_up=right)


def run(frames):
    rec = GestureRecognizer()
    return [e for f in frames if (e := rec.update(f))]


def standing(t0, seconds):
    return [frame(t0 + i * DT) for i in range(int(seconds / DT))]


def spin(t0, direction=+1, seconds=3.0):
    """A full turn: shoulder width follows |cos(angle)|; facing for the front half."""
    n = int(seconds / DT)
    out = []
    for i in range(n + 1):
        a = 2 * math.pi * i / n
        facing = math.cos(a) > 0
        out.append(frame(t0 + i * DT, width=0.8 * abs(math.cos(a)), facing=facing,
                         nose=direction * 0.3 * math.sin(a)))
    return out


def test_still_person_triggers_nothing():
    assert run(standing(0, 5)) == []


def test_spin_left_and_right():
    assert run(standing(0, 1) + spin(1, +1) + standing(4.1, 1)) == ["spin_left"]
    assert run(standing(0, 1) + spin(1, -1) + standing(4.1, 1)) == ["spin_right"]


def test_turning_around_once_is_not_a_spin():
    half = [f for f in spin(1) if f.t <= 2.5]  # turn to face away and stay
    back = [frame(2.5 + i * DT, width=0.8, facing=False) for i in range(30)]
    assert run(standing(0, 1) + half + back) == []


def test_crouch_once_per_dip():
    down = [frame(1 + i * DT, knee=90) for i in range(10)]
    up = standing(1 + 10 * DT, 1)
    assert run(standing(0, 1) + down + up + [frame(3 + i * DT, knee=90) for i in range(10)]) == ["crouch", "crouch"]


def test_crouch_without_knees_uses_hip_drop():
    rec = GestureRecognizer()
    frames = [frame(i * DT, knee=None, hip=2.0) for i in range(15)] + [frame(1 + i * DT, knee=None, hip=2.6) for i in range(10)]
    assert [e for f in frames if (e := rec.update(f))] == ["crouch"]


def test_head_shake():
    shake = [frame(1 + i * DT, yaw=0.4 * math.sin(2 * math.pi * 1.5 * i * DT)) for i in range(25)]
    assert run(standing(0, 1) + shake) == ["head_shake"]


def test_small_head_jitter_is_not_a_shake():
    jitter = [frame(1 + i * DT, yaw=0.05 * math.sin(i)) for i in range(60)]
    assert run(standing(0, 1) + jitter) == []


def test_single_head_turn_is_not_a_shake():
    d = HeadShakeDetector()
    look = [frame(i * DT, yaw=min(0.5, i * 0.05)) for i in range(30)]
    assert [e for f in look if (e := d.update(f))] == []


def test_hand_raise_once_per_raise():
    up = [frame(1 + i * DT, left=0.6) for i in range(10)]
    down = standing(1 + 10 * DT, 1)
    up_right = [frame(3 + i * DT, right=0.6) for i in range(10)]
    assert run(standing(0, 1) + up + down + up_right) == ["left_hand_up", "right_hand_up"]


def test_hand_at_shoulder_height_is_not_a_raise():
    assert run(standing(0, 1) + [frame(1 + i * DT, left=0.1) for i in range(30)]) == []
