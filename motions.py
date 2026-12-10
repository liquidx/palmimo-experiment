"""Reusable robot moves: crouch and turn on the spot."""

from palmimo_sdk import Keyframe, Palmimo, kinematics

# rotate_left/right rate at the default gait, measured in the 3D sim (7.7 s -> 179 deg).
# The real robot's rate depends on the surface; time a 180 deg turn there and adjust.
TURN_DEG_PER_S = 23.4


def crouch_pose(depth_mm: float) -> dict[str, float]:
    """Every leg's foot raised *depth_mm* toward the body: the body sinks by that much.

    At neutral every leg is already at full reach, so the body can go down but not up.
    """
    joints: dict[str, float] = {}
    for leg in kinematics.ALL_LEGS:
        for name, tick in kinematics.leg_servo_ticks(leg, 0.0, 0.0, depth_mm).items():
            joints[name] = (tick - kinematics.NEUTRAL) * kinematics.DEG_PER_TICK
    return joints


def crouch(robot: Palmimo, depth_mm: float = 30.0, hold_s: float = 1.0) -> None:
    """Sink, hold, then (play_keyframes' own 1 s glide) stand back up. All six legs bear weight."""
    low = crouch_pose(depth_mm)
    robot.play_keyframes([Keyframe(1.0, low), Keyframe(1.0 + hold_s, low)])


def turn(robot: Palmimo, degrees: float) -> None:
    """Turn on the spot; positive = left (counter-clockwise seen from above)."""
    (robot.rotate_left if degrees > 0 else robot.rotate_right)()
    robot.run(seconds=abs(degrees) / TURN_DEG_PER_S)
    robot.stop()
    robot.run(seconds=1.0)  # settle into the neutral stance
