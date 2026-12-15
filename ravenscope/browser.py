"""Runs the simulator and the pipeline inside a web page (Pyodide).

GitHub Pages cannot run a Python server, so the static demo loads this module
into the browser's own Python and calls it directly instead of using the
WebSocket. Frames have exactly the same shape as the server's.
"""

from __future__ import annotations

import json

from .processing import Pipeline
from .room import Room
from .simulator import Simulator


class BrowserEngine:
    def __init__(self, room_json: str, seed: int = 7):
        self.room = Room.from_dict(json.loads(room_json))
        self.sim = Simulator(self.room, seed=seed)
        self.pipeline = Pipeline(self.room)
        self._pending = 0.0

    def hello(self) -> str:
        return json.dumps({"type": "config", "mode": "sim", "engine": "browser", "room": self.room.describe()})

    def advance(self, seconds: float) -> str:
        """Simulate `seconds` of wall-clock time and return one frame as JSON."""
        # A background tab gets few timer ticks; do not try to catch up on them.
        self._pending += min(max(seconds, 0.0), 0.5)
        step = 1.0 / self.sim.rate_hz
        while self._pending >= step:
            for pkt in self.sim.step():
                self.pipeline.ingest(pkt)
            self._pending -= step
        frame = self.pipeline.compute()
        frame["mode"] = "sim"
        frame["truth"] = self.sim.truth()
        return json.dumps(frame, separators=(",", ":"))
