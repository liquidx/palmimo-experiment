"""Cycle the face screen through every built-in expression, then try brightness.

    ./sim/run.sh sim/faces.py
    ./sim/run.sh sim/faces.py --seconds 3      # hold each face longer
"""

import argparse

from palmimo_sdk import DynamixelDriver, FaceDisplay, Palmimo

# The 12 expressions in the face firmware (palmimo_sdk.io.display.EXPRESSIONS).
EXPRESSIONS = ("HAPPY", "SMILE", "LAUGH", "LOVE", "SAD", "ANGRY",
               "SURPRISED", "THINKING", "SLEEPY", "SLEEP", "IDEA", "HEART")

parser = argparse.ArgumentParser()
parser.add_argument("--seconds", type=float, default=2.0, help="how long to show each face")
args = parser.parse_args()

robot = Palmimo(driver=DynamixelDriver(), display=FaceDisplay())
with robot:
    for name in EXPRESSIONS:
        print(name, "->", robot.set_expression(name))
        robot.run(seconds=args.seconds)

    # hold_ms: show a face for a set time, then the firmware returns to IDLE by itself.
    print("LOVE for 1.5s, then auto-IDLE ->", robot.set_expression("love", hold_ms=1500))
    robot.run(seconds=2.5)

    # Backlight brightness 0-100 (not drawn in the sim; shown in the header).
    for percent in (30, 100):
        print(f"brightness {percent}% ->", robot.display.set_brightness(percent))
        robot.run(seconds=1)
    robot.display.idle()
print("done")
