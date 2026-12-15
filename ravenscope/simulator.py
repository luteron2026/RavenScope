"""Synthetic CSI generator.

Produces packets in the same shape the ESP32 nodes will send, so the processing
pipeline cannot tell the difference. The physics is deliberately simple:

* every link has a fixed, frequency-selective multipath channel (the "empty room");
* every body is a few scattering points stacked vertically; each point adds a
  reflected path whose length is |p - tx| + |p - rx|, and whose strength falls
  off with the "excess path" (how far the point is from the direct line);
* a body close to the direct line also partially blocks it (shadowing);
* breathing moves the chest scatterer by a few millimetres;
* thermal noise is added and the result is quantised to int8 like the ESP32.

Moving bodies change the path lengths, so CSI amplitudes fluctuate on links
passing near them. That fluctuation is exactly what the pipeline measures.
The ground-truth positions are exposed so the viewer can show how far the
estimate is from reality.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field

import numpy as np

from .room import Room

C = 299_792_458.0
F_CENTER = 2.437e9  # WiFi channel 6
SUBCARRIER_SPACING = 312.5e3
SUBCARRIER_INDEX = np.r_[-26:0, 1:27]  # 52 data+pilot subcarriers of 20 MHz HT
FREQS = F_CENTER + SUBCARRIER_INDEX * SUBCARRIER_SPACING

# Scatter points (height above floor, relative strength) per posture.
BODY = {
    "stand": ((0.35, 0.6), (0.95, 1.0), (1.45, 0.8)),
    "sit": ((0.40, 0.7), (0.75, 1.0), (1.10, 0.8)),
}
CHEST_POINT = 1  # index of the scatterer that breathes


@dataclass
class Person:
    id: int
    schedule: tuple[float, float | None, float | None]  # enter_at, leave_at, period
    breath_hz: float
    speed: float = 0.8
    pos: np.ndarray = field(default_factory=lambda: np.zeros(2))
    target: np.ndarray | None = None
    state: str = "away"  # away | walk | pause | still | leaving
    posture: str = "stand"
    until: float = 0.0
    breath_phase: float = 0.0
    sway_phase: float = 0.0
    cycle: int = -1


class Simulator:
    def __init__(self, room: Room, seed: int = 7, rate_hz: float = 20.0, empty_seconds: float = 8.0,
                 noise: float = 0.015, door=(0.4, 2.0)):
        self.room = room
        self.rng = np.random.default_rng(seed)
        self.rate_hz = rate_hz
        self.empty_seconds = empty_seconds
        self.noise = noise
        self.door = np.asarray(door, dtype=float)
        self.t = 0.0

        self.tx, self.rx = room.link_endpoints()
        self.direct = np.linalg.norm(self.tx - self.rx, axis=1)  # (L,)
        L, K = len(room.links), len(FREQS)
        phase = lambda d: np.exp(-2j * np.pi * FREQS[None, :] * d[:, None] / C)  # noqa: E731
        self.h_los = phase(self.direct) * 1.0
        # A few static wall/furniture reflections per link, fixed for the session.
        multi = np.zeros((L, K), complex)
        for _ in range(4):
            extra = self.direct + self.rng.uniform(1.0, 12.0, L)
            amp = self.rng.uniform(0.15, 0.5, L) * np.exp(1j * self.rng.uniform(0, 2 * np.pi, L))
            multi += amp[:, None] * phase(extra)
        self.h_multi = multi

        self.people = [
            Person(0, (0.0, None, None), breath_hz=0.25),  # lives here
            Person(1, (45.0, 140.0, 260.0), breath_hz=0.30, speed=1.0),  # visitor
        ]

    # ---------------------------------------------------------------- behaviour
    def _random_point(self) -> np.ndarray:
        m = 0.5
        return np.array([self.rng.uniform(m, self.room.size[0] - m),
                         self.rng.uniform(m, self.room.size[1] - m)])

    def _should_be_inside(self, p: Person, t_rel: float) -> bool:
        enter, leave, period = p.schedule
        if period:
            t_rel = t_rel % period
        return t_rel >= enter and (leave is None or t_rel < leave)

    def _update_person(self, p: Person, dt: float):
        t_rel = self.t - self.empty_seconds
        inside = t_rel >= 0 and self._should_be_inside(p, t_rel)

        if p.state == "away":
            if inside:
                p.pos = self.door.copy()
                p.state, p.target, p.posture = "walk", self._random_point(), "stand"
            return
        if not inside and p.state != "leaving":
            p.state, p.target, p.posture = "leaving", self.door.copy(), "stand"

        if p.state in ("walk", "leaving"):
            d = p.target - p.pos
            dist = float(np.linalg.norm(d))
            step = p.speed * dt
            if dist <= step:
                p.pos = p.target.copy()
                if p.state == "leaving":
                    p.state = "away"
                elif self.rng.random() < 0.4:
                    p.state, p.until = "still", self.t + self.rng.uniform(20, 45)
                    p.posture = "sit" if self.rng.random() < 0.5 else "stand"
                else:
                    p.state, p.until = "pause", self.t + self.rng.uniform(0.5, 2.5)
            else:
                p.pos = p.pos + d / dist * step
            p.sway_phase += 2 * np.pi * 1.8 * dt
        elif self.t >= p.until:  # pause / still finished
            p.state, p.target, p.posture = "walk", self._random_point(), "stand"
        p.breath_phase += 2 * np.pi * p.breath_hz * dt

    # --------------------------------------------------------------- scattering
    def _scatterers(self):
        """Returns (points (P,3), strengths (P,), extra path lengths (P,))."""
        pts, amps, extra = [], [], []
        for p in self.people:
            if p.state == "away":
                continue
            moving = p.state in ("walk", "leaving")
            for k, (z, w) in enumerate(BODY[p.posture]):
                xy = p.pos.copy()
                if moving:  # limbs and torso sway while walking
                    xy += 0.05 * np.array([math.sin(p.sway_phase + k), math.cos(1.3 * p.sway_phase + k)])
                    xy += self.rng.normal(0, 0.01, 2)
                else:  # small involuntary motion
                    xy += self.rng.normal(0, 0.0008, 2)
                pts.append([xy[0], xy[1], z])
                amps.append(w)
                # Chest wall moves ~5 mm; the reflected path changes by twice that.
                extra.append(2 * 0.005 * math.sin(p.breath_phase) if k == CHEST_POINT else 0.0)
        if not pts:
            return np.zeros((0, 3)), np.zeros(0), np.zeros(0)
        return np.array(pts), np.array(amps), np.array(extra)

    def channel(self) -> np.ndarray:
        """Complex CSI for every link at the current instant, shape (L, K)."""
        pts, amps, extra = self._scatterers()
        h_los = self.h_los
        h = self.h_multi.copy()
        if len(pts):
            d_tx = np.linalg.norm(pts[None, :, :] - self.tx[:, None, :], axis=2)  # (L,P)
            d_rx = np.linalg.norm(pts[None, :, :] - self.rx[:, None, :], axis=2)
            path = d_tx + d_rx + extra[None, :]
            excess = path - self.direct[:, None]
            strength = 0.35 * amps[None, :] * np.exp(-excess / 0.35)  # (L,P)
            h += np.einsum("lp,lpk->lk", strength,
                           np.exp(-2j * np.pi * FREQS[None, None, :] * path[:, :, None] / C))
            # Shadowing: a body on the direct line absorbs part of it.
            block = np.clip(np.sum(amps[None, :] * np.exp(-excess / 0.08), axis=1), 0, 1.4)
            h_los = h_los * (1 - 0.45 * block)[:, None]
        h = h + h_los
        L, K = h.shape
        h += self.noise * (self.rng.normal(size=(L, K)) + 1j * self.rng.normal(size=(L, K)))
        return h

    # ------------------------------------------------------------------ packets
    def step(self) -> list[dict]:
        dt = 1.0 / self.rate_hz
        self.t += dt
        for p in self.people:
            self._update_person(p, dt)
        h = self.channel()
        q = np.clip(np.round(h * 30), -127, 127)
        csi = np.empty((h.shape[0], 2 * h.shape[1]), np.int8)
        csi[:, 0::2] = q.imag  # ESP32 order: imaginary, real
        csi[:, 1::2] = q.real
        power = np.mean(np.abs(h) ** 2, axis=1)
        rssi = -38 - 20 * np.log10(self.direct) + 10 * np.log10(power) + self.rng.normal(0, 0.8, len(power))
        out = []
        for k, (i, j) in enumerate(self.room.links):
            a, b = self.room.nodes[i].id, self.room.nodes[j].id
            if self.rng.random() < 0.5:  # nodes take turns transmitting
                a, b = b, a
            out.append({"tx": a, "rx": b, "ts": self.t, "rssi": float(round(rssi[k])), "csi": csi[k]})
        return out

    def truth(self) -> list[dict]:
        res = []
        for p in self.people:
            if p.state == "away":
                continue
            res.append({"id": p.id, "x": float(p.pos[0]), "y": float(p.pos[1]), "posture": p.posture,
                        "moving": p.state in ("walk", "leaving"), "breath_bpm": round(p.breath_hz * 60, 1)})
        return res
