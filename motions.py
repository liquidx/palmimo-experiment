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


FRONT_LEFT, FRONT_RIGHT = 3, 6  # kinematics leg ids (1-3 left: rear, mid, front; 4-6 right)


def raised_leg_pose(leg: int, angle_deg: float = 40.0, knee_deg: float = 40.0) -> dict[str, float]:
    """One leg stretched out and up like an arm: hip raised *angle_deg*, knee opened *knee_deg* outward.

    Left legs' pitch servos are mirrored, hence the sign. Opening the knee
    outward is outside the SDK's own motion envelope; try it in the air first.
    """
    up = 1.0 if leg in kinematics.LEFT_LEGS else -1.0
    return {f"leg_{leg}_yaw": 0.0, f"leg_{leg}_pitch1": up * angle_deg, f"leg_{leg}_pitch2": up * knee_deg}


def lift_leg(robot: Palmimo, leg: int, hold_s: float = 1.5) -> None:
    """Raise one leg, hold, put it down. A single front leg up leaves the body
    ~78 mm inside the other five feet, so the robot stays stable."""
    up = raised_leg_pose(leg)
    robot.play_keyframes(
        [Keyframe(0.5, up), Keyframe(0.5 + hold_s, up), Keyframe(1.0 + hold_s, {n: 0.0 for n in up})],
        arm_legs=(leg,),  # overload guard judges the raised leg as an arm
    )


def turn(robot: Palmimo, degrees: float) -> None:
    """Turn on the spot; positive = left (counter-clockwise seen from above)."""
    (robot.rotate_left if degrees > 0 else robot.rotate_right)()
    robot.run(seconds=abs(degrees) / TURN_DEG_PER_S)
    robot.stop()
    robot.run(seconds=1.0)  # settle into the neutral stance


def turn_keeping_gaze(robot: Palmimo, degrees: float, *, turn_back: bool = True, pause_s: float = 0.5) -> None:
    """Turn on the spot while the head counter-rotates to keep the camera pointing where it started.

    The neck only turns about +/-26 deg (MotionEngine.NECK_YAW_TRAVEL_DEG), so the
    camera stays fixed for the first ~26 deg of the turn and then follows the
    body for the rest. With *turn_back* the robot then turns back to where it
    started, the head keeping its offset until the body is within reach, so the
    camera is facing front again before the body is -- and the cables never wind
    up. The head angle is worked out from TURN_DEG_PER_S, so on a surface where
    the real turn rate differs, the camera drifts by that difference.
    """
    from palmimo_sdk import MotionEngine, NeckYawDegrees

    limit = MotionEngine.NECK_YAW_TRAVEL_DEG * 0.98  # stay just inside the value object's range
    # This is a hand-rolled frame loop, so a robot.cancel() landing between two
    # run(steps=1) calls would be lost; the SDK's checkpoint catches it (raises MotionCancelled).
    checkpoint = robot.cancel_checkpoint()
    offset = 0.0  # how far the body has turned from the start, + = left (CCW from above)

    def hold_gaze() -> None:
        # Body turned left (+) -> head turns right, which look() calls positive yaw.
        robot.look(yaw=NeckYawDegrees(max(-limit, min(limit, offset))))

    def rotate(by: float) -> None:
        nonlocal offset
        (robot.rotate_left if by > 0 else robot.rotate_right)()
        frames = round(abs(by) / TURN_DEG_PER_S * robot.fps)
        step = by / frames if frames else 0.0
        for _ in range(frames):
            robot.raise_if_cancelled(checkpoint)
            offset += step
            hold_gaze()
            robot.run(steps=1)
        robot.stop()

    try:
        rotate(degrees)
        robot.raise_if_cancelled(checkpoint)
        robot.run(seconds=pause_s if turn_back else 1.0)
        if turn_back:
            rotate(-degrees)
            offset = 0.0
            hold_gaze()
            robot.raise_if_cancelled(checkpoint)
            robot.run(seconds=1.0)  # settle into the stance with the head centred
    except BaseException:
        robot.stop()  # land in a stance, as the SDK's own cancellable moves do
        raise
    robot.look_center()
