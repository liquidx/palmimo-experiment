"""Crouch down, turn around on the spot, crouch again, and turn back.

    ./sim/run.sh sim/moves.py
    ./sim/run.sh sim/moves.py --depth 40 --turn 90

Crouch: there is no built-in crouch, so it is a keyframe track that raises
all six feet toward the body (feet stay planted, so the body sinks). At
neutral every leg is already at full reach, so the body can go down but not up.

Turn: the built-in rotate_left / rotate_right gait. The 3D sim turns ~23.4
deg/s at the default gait (measured: 7.7 s -> 179 deg). The real robot's rate
depends on the surface (feet slip), so check it there and adjust TURN_DEG_PER_S.
"""

import argparse

from palmimo_sdk import DynamixelDriver, FaceDisplay, Keyframe, Palmimo, kinematics

TURN_DEG_PER_S = 23.4  # measured in the sim at gait_speed=0.012


def crouch_pose(depth_mm: float) -> dict[str, float]:
    """Every leg's foot raised *depth_mm* toward the body: the body sinks by that much."""
    joints: dict[str, float] = {}
    for leg in kinematics.ALL_LEGS:
        for name, tick in kinematics.leg_servo_ticks(leg, 0.0, 0.0, depth_mm).items():
            joints[name] = (tick - kinematics.NEUTRAL) * kinematics.DEG_PER_TICK
    return joints


def crouch(robot: Palmimo, depth_mm: float, hold_s: float = 1.0) -> None:
    low = crouch_pose(depth_mm)
    # All six legs keep carrying the weight, so no arm_legs.
    robot.play_keyframes([
        Keyframe(1.0, low),            # sink
        Keyframe(1.0 + hold_s, low),   # hold low
        # play_keyframes then glides back to neutral (standing) over 1 s
    ])


def turn(robot: Palmimo, degrees: float) -> None:
    """Turn on the spot; positive = left (counter-clockwise, seen from above)."""
    (robot.rotate_left if degrees > 0 else robot.rotate_right)()
    robot.run(seconds=abs(degrees) / TURN_DEG_PER_S)
    robot.stop()
    robot.run(seconds=1.0)  # settle into the neutral stance


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--depth", type=float, default=30.0, help="crouch depth in mm")
    parser.add_argument("--turn", type=float, default=180.0, help="degrees to turn (positive = left)")
    args = parser.parse_args()

    robot = Palmimo(driver=DynamixelDriver(), display=FaceDisplay())
    with robot:
        robot.set_expression("thinking")
        print(f"crouch {args.depth:.0f} mm"); crouch(robot, args.depth)
        robot.set_expression("happy")
        print(f"turn {args.turn:+.0f} deg"); turn(robot, args.turn)
        robot.set_expression("surprised")
        print(f"crouch {args.depth:.0f} mm"); crouch(robot, args.depth)
        robot.set_expression("smile")
        print(f"turn {-args.turn:+.0f} deg (back)"); turn(robot, -args.turn)
        robot.set_expression("idle")
    print("done")


if __name__ == "__main__":
    main()
