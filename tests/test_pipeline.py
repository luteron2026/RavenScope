import json
from pathlib import Path

import numpy as np
import pytest

from ravenscope.processing import Pipeline, csi_amplitude
from ravenscope.room import Room
from ravenscope.simulator import Simulator

ROOM = Path(__file__).resolve().parent.parent / "config" / "room.json"


@pytest.fixture(scope="module")
def room():
    return Room.load(ROOM)


def run(sim, pipe, seconds, every=2, on_frame=None):
    for step in range(int(seconds * sim.rate_hz)):
        for pkt in sim.step():
            pipe.ingest(pkt)
        if step % every == 0:
            f = pipe.compute()
            if on_frame:
                on_frame(f)
    return pipe.compute()


def test_links_are_unordered(room):
    assert room.link_id("n1", "n2") == room.link_id("n2", "n1") is not None
    assert room.link_id("n1", "n1") is None
    assert room.link_id("n1", "nope") is None
    assert len(room.links) == 15


def test_csi_amplitude_reads_esp32_order():
    # imag, real pairs: (3, 4) -> 5, (0, -2) -> 2
    assert csi_amplitude(np.array([4, 3, -2, 0], np.int8)).tolist() == [5.0, 2.0]


def test_empty_room_stays_empty(room):
    sim = Simulator(room, seed=1)
    sim.people = []
    pipe = Pipeline(room)
    frames = []
    run(sim, pipe, 40, on_frame=frames.append)
    running = [f for f in frames if f["status"] == "running"]
    assert running, "calibration never finished"
    assert not any(f["tracks"] for f in running)
    assert max(f["motion"] for f in running) < 0.1


def test_walking_person_is_located(room):
    sim = Simulator(room, seed=3)
    sim.people = sim.people[:1]
    pipe = Pipeline(room)
    errors = []

    def check(f):
        truth = [p for p in sim.truth() if p["moving"]]
        if f["status"] == "running" and truth and f["tracks"]:
            p = truth[0]
            errors.append(min(np.hypot(p["x"] - t["x"], p["y"] - t["y"]) for t in f["tracks"]))

    run(sim, pipe, 120, on_frame=check)
    assert len(errors) > 100
    # Six nodes give metre-scale accuracy, not centimetres.
    assert np.median(errors) < 1.0


def test_breathing_of_still_person(room):
    sim = Simulator(room, seed=5)
    sim.people = sim.people[:1]
    pipe = Pipeline(room)
    run(sim, pipe, sim.empty_seconds + 0.1)  # calibrate on the empty room, person walks in
    p = sim.people[0]
    p.pos, p.state, p.until, p.posture = np.array([2.4, 1.9]), "still", 1e9, "sit"
    f = run(sim, pipe, 45)
    assert f["breathing"] is not None
    assert abs(f["breathing"]["bpm"] - p.breath_hz * 60) < 2.0


def test_frame_is_json_serialisable(room):
    sim = Simulator(room, seed=2)
    pipe = Pipeline(room)
    f = run(sim, pipe, 20)
    json.dumps(f)
    assert len(f["voxels"]) == int(np.prod(room.grid_dims))


def test_dead_node_does_not_block_calibration(room):
    sim = Simulator(room, seed=4)
    pipe = Pipeline(room)
    for _ in range(int(15 * sim.rate_hz)):
        for pkt in sim.step():
            if "n6" not in (pkt["tx"], pkt["rx"]):
                pipe.ingest(pkt)
        f = pipe.compute()
    assert f["status"] == "running"
    dead = [room.link_id("n6", n.id) for n in room.nodes if n.id != "n6"]
    assert not any(f["link_live"][k] for k in dead)


def test_browser_engine_matches_server_frames():
    from ravenscope.browser import BrowserEngine

    eng = BrowserEngine(ROOM.read_text())
    hello = json.loads(eng.hello())
    assert hello["type"] == "config" and hello["mode"] == "sim"
    for _ in range(200):  # 20 s in 0.1 s ticks
        f = json.loads(eng.advance(0.1))
    assert f["type"] == "frame" and f["status"] == "running"
    assert "truth" in f and len(f["voxels"]) == int(np.prod(eng.room.grid_dims))
    assert abs(f["t"] - 20) < 0.5
