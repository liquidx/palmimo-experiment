"""Lift two random legs, put them down, and repeat with a different pair.

Only pairs whose four remaining feet keep the body's centre well inside the
support polygon are used (computed from the SDK's own foot positions). Lifting
two neighbouring legs -- e.g. both front legs -- leaves the centre exactly on
the support edge, so those six pairs are never chosen. That leaves nine
stable pairs; with --rounds above nine, pairs repeat but never back to back.

    ./sim/run.sh sim/lift_legs.py --rounds 10                 # straight legs, raised 30 deg
    ./sim/run.sh sim/lift_legs.py --angle 45                  # higher
    ./sim/run.sh sim/lift_legs.py --style fold --height 40    # knee-bent lift
"""

import argparse
import math
import random
from itertools import combinations

from palmimo_sdk import DynamixelDriver, FaceDisplay, Keyframe, Palmimo, kinematics

NAMES = {1: "rear-left", 2: "mid-left", 3: "front-left", 4: "rear-right", 5: "mid-right", 6: "front-right"}
MIN_MARGIN_MM = 50.0


def support_margin(legs_down: list[int]) -> float:
    """Distance (mm) from the body centre to the nearest edge of the feet's convex hull; <= 0 means tipping."""
    pts = sorted(tuple(kinematics.base_foot_pos(leg)[:2]) for leg in legs_down)

    def cross(o, a, b):
        return (a[0] - o[0]) * (b[1] - o[1]) - (a[1] - o[1]) * (b[0] - o[0])

    lower, upper = [], []
    for p in pts:
        while len(lower) >= 2 and cross(lower[-2], lower[-1], p) <= 0:
            lower.pop()
        lower.append(p)
    for p in reversed(pts):
        while len(upper) >= 2 and cross(upper[-2], upper[-1], p) <= 0:
            upper.pop()
        upper.append(p)
    hull = lower[:-1] + upper[:-1]
    return min(
        cross(hull[i], hull[(i + 1) % len(hull)], (0.0, 0.0)) / math.dist(hull[i], hull[(i + 1) % len(hull)])
        for i in range(len(hull))
    )


STABLE_PAIRS = [
    pair
    for pair in combinations(kinematics.ALL_LEGS, 2)
    if support_margin([leg for leg in kinematics.ALL_LEGS if leg not in pair]) >= MIN_MARGIN_MM
]


def pick_pairs(rounds: int, rng: random.Random) -> list[tuple[int, int]]:
    """Shuffled stable pairs: all distinct while they last, never the same pair twice in a row."""
    picked: list[tuple[int, int]] = []
    while len(picked) < rounds:
        batch = STABLE_PAIRS[:]
        rng.shuffle(batch)
        if picked and batch[0] == picked[-1]:
            batch.append(batch.pop(0))
        picked.extend(batch)
    return picked[:rounds]


def folded_pose(legs: tuple[int, ...], height_mm: float) -> dict[str, float]:
    """Keyframe joints (degrees from servo neutral) with *legs*' feet raised straight up by *height_mm* (knee bends)."""
    joints: dict[str, float] = {}
    for leg in legs:
        for name, tick in kinematics.leg_servo_ticks(leg, 0.0, 0.0, height_mm).items():
            joints[name] = (tick - kinematics.NEUTRAL) * kinematics.DEG_PER_TICK
    return joints


def stretched_pose(legs: tuple[int, ...], angle_deg: float, knee_deg: float) -> dict[str, float]:
    """Keyframe joints with *legs* raised *angle_deg* at the hip and the knee opened *knee_deg* outward.

    In the SDK's kinematic model the femur and tibia are already in line at
    neutral (full reach), so turning pitch1 alone lifts a straight leg: 30 deg
    raises the foot ~73 mm. Opening pitch2 the opposite way to a normal
    (folding) lift swings the shin outward too, so the leg reaches out
    rather than just up. Left legs' pitch servos are mirrored, hence the sign.
    """
    joints: dict[str, float] = {}
    for leg in legs:
        up = 1.0 if leg in kinematics.LEFT_LEGS else -1.0
        joints[f"leg_{leg}_yaw"] = 0.0
        joints[f"leg_{leg}_pitch1"] = up * angle_deg
        joints[f"leg_{leg}_pitch2"] = up * knee_deg
    return joints


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--rounds", type=int, default=10)
    parser.add_argument("--style", choices=("stretch", "fold"), default="stretch",
                        help="stretch: straight leg raised at an angle; fold: knee bends, foot lifts straight up")
    parser.add_argument("--angle", type=float, default=30.0, help="stretch: hip lift in degrees")
    parser.add_argument("--knee", type=float, default=40.0, help="stretch: knee opened outward in degrees (0 = shin stays in line)")
    parser.add_argument("--height", type=float, default=40.0, help="fold: foot lift in mm")
    parser.add_argument("--seed", type=int, default=None, help="repeat the same random order")
    args = parser.parse_args()

    rng = random.Random(args.seed)
    pairs = pick_pairs(args.rounds, rng)
    def lifted_pose(pair: tuple[int, ...]) -> dict[str, float]:
        return stretched_pose(pair, args.angle, args.knee) if args.style == "stretch" else folded_pose(pair, args.height)

    robot = Palmimo(driver=DynamixelDriver(), display=FaceDisplay())
    with robot:
        robot.set_expression("thinking")
        for i, pair in enumerate(pairs, 1):
            print(f"[{i}/{len(pairs)}] lifting {NAMES[pair[0]]} + {NAMES[pair[1]]}")
            up = lifted_pose(pair)
            track = [
                Keyframe(0.6, up),  # lift
                Keyframe(1.0, up),  # hold in the air
                Keyframe(1.6, {name: 0.0 for name in up}),  # put down (neutral stance is 0 deg)
            ]
            # arm_legs: the overload guard judges the raised legs as arms, the rest as weight-bearing.
            robot.play_keyframes(track, arm_legs=pair)
        robot.set_expression("happy")
    print("done")


if __name__ == "__main__":
    main()
