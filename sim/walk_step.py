"""Walk forward a given number of steps, then stand still.

One step = one tripod (three legs) lifting and setting down = half a gait
cycle. A full cycle is 1 / gait_speed control frames (0.012 -> ~83 frames,
~1.4 s at 60 fps), so a step is ~42 frames.

    ./sim/run.sh sim/walk_step.py --steps 1
"""

import argparse
import math

from palmimo_sdk import DynamixelDriver, FaceDisplay, Palmimo

parser = argparse.ArgumentParser()
parser.add_argument("--steps", type=int, default=1, help="tripod steps to take")
parser.add_argument("--speed", type=float, default=0.012, help="gait_speed (lower = slower)")
args = parser.parse_args()

robot = Palmimo(gait_speed=args.speed, driver=DynamixelDriver(), display=FaceDisplay())
with robot:
    robot.stop()
    robot.run(seconds=1)  # stand still so the start is visible
    frames = math.ceil(args.steps * 0.5 / args.speed)
    print(f"walking {args.steps} step(s): {frames} frames, {frames / robot.fps:.2f}s")
    robot.forward()
    robot.run(steps=frames)
    robot.stop()
    robot.run(seconds=1.5)  # settle back to the neutral stance
print("done")
