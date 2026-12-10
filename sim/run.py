"""Run a Palmimo app against the docs site's 3D robot instead of the hardware.

    uv run --with websockets python sim/run.py main.py [app args...]

The app runs unchanged as ordinary Python. Every ``Palmimo`` it builds is
forced into dry-run (no servo driver, camera, mic or speaker), and each
control cycle's pose -- plus any face expression -- is streamed over a
WebSocket to the page served by ``sim/serve.sh`` (http://localhost:4321/sim/).

Motions only animate in real time when the app paces itself the way it would
on the robot (``robot.run(seconds=...)``, ``play_realtime()``); a bare
``step()`` loop computes as fast as it can and the page sees a blur.
"""

from __future__ import annotations

import argparse
import asyncio
import json
import os
import runpy
import sys
import threading
import time
from pathlib import Path

import websockets
from websockets.asyncio.server import serve

import palmimo_sdk
import palmimo_sdk.robot

DEVKIT = Path(os.environ.get("PALMIMO_DEVKIT", Path(__file__).resolve().parents[2] / "palmimo-devkit"))
sys.path.insert(0, str(DEVKIT / "docs-site" / "src" / "python"))
import stage_bridge  # noqa: E402  (ticks -> the stage's joint angles, from the devkit itself)


class Broadcaster:
    """Pushes JSON messages from the app's thread to every connected page."""

    def __init__(self, host: str, port: int) -> None:
        self.host, self.port = host, port
        self.clients: set = set()
        self.last: dict[str, str] = {}  # latest message per type, replayed to a page that joins late
        self.connected = threading.Event()
        self.loop = asyncio.new_event_loop()
        threading.Thread(target=self._serve, daemon=True).start()

    def _serve(self) -> None:
        asyncio.set_event_loop(self.loop)

        async def handler(ws) -> None:
            self.clients.add(ws)
            self.connected.set()
            try:
                for message in list(self.last.values()):
                    await ws.send(message)
                await ws.wait_closed()
            finally:
                self.clients.discard(ws)

        async def main() -> None:
            async with serve(handler, self.host, self.port):
                await asyncio.Future()

        self.loop.run_until_complete(main())

    def send(self, kind: str, **data) -> None:
        message = json.dumps({"type": kind, **data})
        self.last[kind] = message
        self.loop.call_soon_threadsafe(self._fanout, message)

    def _fanout(self, message: str) -> None:
        for ws in list(self.clients):
            asyncio.ensure_future(self._safe_send(ws, message))

    @staticmethod
    async def _safe_send(ws, message: str) -> None:
        try:
            await ws.send(message)
        except websockets.ConnectionClosed:
            pass


class SimDisplay:
    """Stands in for ``FaceDisplay``: forwards expressions to the page's face."""

    def __init__(self, out: Broadcaster) -> None:
        self._out = out
        self._connected = False
        self.expression = "IDLE"

    @property
    def is_connected(self) -> bool:
        return self._connected

    def connect(self) -> None:
        self._connected = True

    def disconnect(self) -> None:
        self._connected = False

    def wake(self) -> str:
        return self.set_expression("IDEA")

    def idle(self) -> str:
        return self.set_expression("IDLE")

    def set_expression(self, name: str, hold_ms: int = 0) -> str:
        self.expression = name.strip().upper()
        self._out.send("face", name=self.expression)
        return f"OK {self.expression}"

    # The rest of FaceDisplay's commands, so app code using them runs in the sim.
    def set_brightness(self, percent: int) -> str:
        self._out.send("brightness", percent=max(0, min(100, int(percent))))
        return f"OK BL {percent}"

    def power(self, on: bool) -> str:
        return self.set_expression("IDLE" if on else "SLEEP")

    def list_expressions(self) -> str:
        return "HAPPY SMILE LAUGH LOVE SAD ANGRY SURPRISED THINKING SLEEPY SLEEP IDEA HEART"

    def ping(self) -> bool:
        return True

    def version(self) -> str | None:
        return "sim"


def patch_palmimo(out: Broadcaster) -> None:
    """Make every Palmimo the app builds compute-only and stream its poses."""
    original_init = palmimo_sdk.Palmimo.__init__

    def init(self, *args, on_step=None, **kwargs):
        for key in ("driver", "camera", "mic", "speaker"):
            if kwargs.get(key) is not None:
                print(f"[sim] {key}= replaced with None (dry run)", file=sys.stderr)
            kwargs[key] = None
        kwargs["display"] = SimDisplay(out)

        def streamed(positions):
            out.send("pose", angles=stage_bridge.joint_angles(positions), motion=str(self.motion))
            if on_step is not None:
                on_step(positions)

        original_init(self, *args, on_step=streamed, **kwargs)

    palmimo_sdk.Palmimo.__init__ = init  # same class object as palmimo_sdk.robot.Palmimo


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("app", help="the app's entry script, e.g. main.py")
    parser.add_argument("--port", type=int, default=8765)
    parser.add_argument("--no-wait", action="store_true", help="start without waiting for the page to connect")
    args, app_args = parser.parse_known_args()
    if app_args[:1] == ["--"]:
        app_args = app_args[1:]

    out = Broadcaster("127.0.0.1", args.port)
    patch_palmimo(out)

    if not args.no_wait:
        print("[sim] waiting for the page: open http://localhost:4321/sim/  (Ctrl+C to quit)", file=sys.stderr)
        out.connected.wait()
        time.sleep(0.5)  # let the model finish loading before the first frame

    app = Path(args.app).resolve()
    sys.argv = [str(app), *app_args]
    sys.path.insert(0, str(app.parent))
    os.environ.setdefault("PALMIMO_APP_ID", "sim.local")
    try:
        runpy.run_path(str(app), run_name="__main__")
    except KeyboardInterrupt:
        pass
    finally:
        out.send("done")
        time.sleep(0.3)


if __name__ == "__main__":
    main()
