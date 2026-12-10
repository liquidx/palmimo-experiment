"""Palmimo app: show a face, walk, turn and wave, logging the configured message.

On the DevKit this drives the real servos and face display (palmimo.toml
declares motor_display). Locally, try it without the robot via the 3D sim:
    ./sim/serve.sh        # once, in another terminal
    ./sim/run.sh simple.py --repeat 1
"""

import argparse
import logging
import os
from importlib.metadata import version

from palmimo_sdk import DynamixelDriver, FaceDisplay, Palmimo

logger = logging.getLogger("my_app")


def routine(robot: Palmimo, message: str) -> None:
    logger.info("%s", message)
    robot.set_expression("happy")
    robot.forward()
    robot.run(seconds=3)
    robot.rotate_left()
    robot.run(seconds=2)
    robot.stop()
    robot.run(seconds=0.5)
    robot.set_expression("laugh")
    robot.wave()
    robot.run(seconds=3)
    robot.stop()
    robot.run(seconds=0.5)


def main() -> None:
    parser = argparse.ArgumentParser(description="Palmimo app")
    parser.add_argument("--message", default="こんにちは、Palmimo!")
    parser.add_argument("--repeat", type=int, default=3)
    args = parser.parse_args()

    # Portal のログ画面には標準出力・標準エラーがそのまま出る。
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    logger.info("app id: %s", os.environ.get("PALMIMO_APP_ID", "(Portal の外で実行中)"))
    logger.info("palmimo-sdk: %s", version("palmimo-sdk"))

    robot = Palmimo(driver=DynamixelDriver(), display=FaceDisplay())
    with robot:  # connect() wakes the robot; leaving parks it and releases the servos
        for i in range(1, args.repeat + 1):
            logger.info("[%d/%d]", i, args.repeat)
            routine(robot, args.message)
        robot.set_expression("idle")
    logger.info("done")


if __name__ == "__main__":
    main()
