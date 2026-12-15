"""Web server: runs a packet source into the pipeline and streams frames to browsers.

    python -m ravenscope            # simulator (default)
    python -m ravenscope --udp      # real nodes sending CSI packets over UDP
"""

from __future__ import annotations

import argparse
import asyncio
import json
import logging
import time
from pathlib import Path

import numpy as np
from aiohttp import WSMsgType, web

from .processing import Pipeline
from .room import Room
from .simulator import Simulator

ROOT = Path(__file__).resolve().parent.parent
WEB = ROOT / "web"
log = logging.getLogger("ravenscope")


class SimSource:
    mode = "sim"

    def __init__(self, room: Room, seed: int, rate_hz: float = 20.0):
        self.sim = Simulator(room, seed=seed, rate_hz=rate_hz)

    async def run(self, pipeline: Pipeline):
        period = 1.0 / self.sim.rate_hz
        loop = asyncio.get_running_loop()
        next_t = loop.time()
        while True:
            for pkt in self.sim.step():
                pipeline.ingest(pkt)
            next_t += period
            delay = next_t - loop.time()
            if delay < -1.0:  # fell far behind (laptop slept); do not try to catch up
                next_t = loop.time()
            await asyncio.sleep(max(delay, 0))

    def extra(self) -> dict:
        return {"truth": self.sim.truth()}


class UdpSource(asyncio.DatagramProtocol):
    """Receives one JSON object per datagram:

        {"tx": "n1", "rx": "n2", "rssi": -52, "csi": [imag0, real0, imag1, real1, ...]}

    The receive time on this computer is used as the timestamp, because the
    nodes' clocks are not synchronised.
    """

    mode = "live"

    def __init__(self, host: str, port: int):
        self.host, self.port = host, port
        self.pipeline: Pipeline | None = None
        self.bad = 0

    def datagram_received(self, data, addr):
        try:
            pkt = json.loads(data)
            pkt["ts"] = time.monotonic()
            pkt["csi"] = np.asarray(pkt["csi"], dtype=np.int8)
            self.pipeline.ingest(pkt)
        except Exception:  # noqa: BLE001 - a malformed packet must not stop the server
            self.bad += 1
            if self.bad in (1, 10, 100) or self.bad % 1000 == 0:
                log.warning("ignored %d malformed packet(s); last from %s", self.bad, addr)

    async def run(self, pipeline: Pipeline):
        self.pipeline = pipeline
        loop = asyncio.get_running_loop()
        await loop.create_datagram_endpoint(lambda: self, local_addr=(self.host, self.port))
        log.info("listening for CSI on udp://%s:%d", self.host, self.port)
        await asyncio.Future()

    def extra(self) -> dict:
        return {}


def make_app(room: Room, source, fps: float = 10.0, room_cfg: dict | None = None) -> web.Application:
    pipeline = Pipeline(room)
    clients: set[web.WebSocketResponse] = set()
    hello = json.dumps({"type": "config", "mode": source.mode, "room": room.describe()})

    async def index(_):
        return web.FileResponse(WEB / "index.html")

    async def ping(_):
        # The viewer checks this to tell "served by Python" from "static hosting".
        return web.json_response({"ravenscope": True, "mode": source.mode})

    async def room_json(_):
        return web.Response(text=json.dumps(room_cfg), content_type="application/json")

    async def ws_handler(request):
        ws = web.WebSocketResponse(heartbeat=20)
        await ws.prepare(request)
        await ws.send_str(hello)
        clients.add(ws)
        try:
            async for msg in ws:
                if msg.type == WSMsgType.ERROR:
                    break
        finally:
            clients.discard(ws)
        return ws

    async def broadcast():
        while True:
            await asyncio.sleep(1.0 / fps)
            if not clients:
                if source.mode == "sim":
                    pipeline.compute()  # keep calibration/tracking state moving
                continue
            frame = pipeline.compute()
            frame["mode"] = source.mode
            frame.update(source.extra())
            text = json.dumps(frame, separators=(",", ":"))
            for ws in list(clients):
                try:
                    await ws.send_str(text)
                except (ConnectionError, RuntimeError):
                    clients.discard(ws)

    async def start(app):
        app["tasks"] = [asyncio.create_task(source.run(pipeline)), asyncio.create_task(broadcast())]

    async def stop(app):
        for t in app["tasks"]:
            t.cancel()
        for ws in list(clients):
            await ws.close()

    app = web.Application()
    app.router.add_get("/", index)
    app.router.add_get("/ws", ws_handler)
    app.router.add_get("/api/ping", ping)
    # Same layout as the GitHub Pages build, so ?engine=browser can be tried locally.
    app.router.add_get("/py/room.json", room_json)
    app.router.add_static("/py/ravenscope", ROOT / "ravenscope")
    app.router.add_static("/", WEB)
    app.on_startup.append(start)
    app.on_cleanup.append(stop)
    return app


def main(argv=None):
    ap = argparse.ArgumentParser(prog="ravenscope", description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--room", default=str(ROOT / "config" / "room.json"), help="room/node layout JSON")
    ap.add_argument("--udp", action="store_true", help="read real CSI packets over UDP instead of simulating")
    ap.add_argument("--udp-port", type=int, default=5005)
    ap.add_argument("--host", default="127.0.0.1", help="web server address (0.0.0.0 to allow other devices)")
    ap.add_argument("--port", type=int, default=8000)
    ap.add_argument("--seed", type=int, default=7, help="simulator random seed")
    args = ap.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")

    room = Room.load(args.room)
    source = UdpSource("0.0.0.0", args.udp_port) if args.udp else SimSource(room, args.seed)
    log.info("mode=%s room=%s nodes=%d links=%d", source.mode, room.name, len(room.nodes), len(room.links))
    room_cfg = json.loads(Path(args.room).read_text())
    web.run_app(make_app(room, source, room_cfg=room_cfg), host=args.host, port=args.port,
                print=lambda *_: log.info("open http://%s:%d", args.host, args.port))
