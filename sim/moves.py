"""Crouch down, turn around on the spot, crouch again, and turn back.

    ./sim/run.sh sim/moves.py
    ./sim/run.sh sim/moves.py --depth 40 --turn 90

Crouch: there is no built-in crouch, so it is a keyframe track that raises
all six feet toward the body (feet stay planted, so the body sinks). At
neutral every leg is already at full reach, so the body can go down but not up.

Turn: the built-in rotate_left / rotate_right gait. The 3D sim turns ~23.4
deg/s at the default gait (measured: 7.7 s -> 179 deg). The real robot's rate
depends on the surface (feet slip), so check it there and adjust
motions.TURN_DEG_PER_S.
"""

import argparse
import sys
from pathlib import Path

from palmimo_sdk import DynamixelDriver, FaceDisplay, Palmimo

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))  # the app root, for motions.py
from motions import crouch, turn  # noqa: E402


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
