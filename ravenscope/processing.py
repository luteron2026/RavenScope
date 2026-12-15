"""CSI processing: per-link motion -> 3D motion image -> tracked people -> breathing.

The pipeline only sees packets ({tx, rx, ts, rssi, csi}); it does not know whether
they came from the simulator or from real ESP32 nodes.

1. Motion per link. For each link keep a ring buffer of CSI amplitudes. Motion is
   the temporal standard deviation of each subcarrier's amplitude over a short
   window, relative to its mean, averaged across subcarriers. It is compared to
   the same number measured while the room was empty (calibration).
2. 3D image (radio tomographic imaging). A body disturbs the links whose direct
   path passes near it: inside a thin ellipsoid with the two nodes as foci. With
   W[link, voxel] describing that, the motion image x is the regularised
   least-squares solution of W x = y:  x = C W^T (W C W^T + a I)^-1 y, where C is
   a spatial covariance that favours smooth blobs. That projection matrix is
   computed once.
3. People. Peaks in the image (after collapsing height) become detections, which
   a nearest-neighbour tracker smooths into tracks. A track whose motion stops is
   kept as "still" for a while instead of vanishing, since variance-based sensing
   cannot see someone who does not move.
4. Breathing. When a link has been quiet for its whole 30 s buffer, take the
   strongest common component of its subcarriers and look for a spectral peak in
   0.1-0.6 Hz (6-36 breaths per minute).
"""

from __future__ import annotations

import math

import numpy as np

from .room import Room


class LinkBuffer:
    def __init__(self, size: int):
        self.size = size
        self.amp: np.ndarray | None = None
        self.n = 0  # samples written in total
        self.rssi = float("nan")
        self.last_ts = -math.inf

    def push(self, amp: np.ndarray, rssi: float, ts: float):
        if self.amp is None or self.amp.shape[1] != len(amp):
            self.amp = np.zeros((self.size, len(amp)), np.float32)
            self.n = 0
        self.amp[self.n % self.size] = amp
        self.n += 1
        self.rssi, self.last_ts = rssi, ts

    def last(self, count: int) -> np.ndarray | None:
        if self.amp is None or self.n < count:
            return None
        idx = (np.arange(self.n - count, self.n)) % self.size
        return self.amp[idx]


def csi_amplitude(csi) -> np.ndarray:
    """ESP32 CSI buffer (int8 pairs: imaginary, real) -> amplitude per subcarrier."""
    v = np.asarray(csi, dtype=np.float32)
    return np.hypot(v[1::2], v[0::2])


def rti_projection(room: Room, ellipse_width: float = 0.25, corr_dist: float = 0.6,
                   alpha: float = 0.6) -> np.ndarray:
    """Matrix P (voxels x links) so that image = P @ link_scores."""
    a, b = room.link_endpoints()
    v = room.voxel_centers
    d = np.linalg.norm(a - b, axis=1)
    excess = (np.linalg.norm(v[None] - a[:, None], axis=2) + np.linalg.norm(v[None] - b[:, None], axis=2)
              - d[:, None])
    W = np.where(excess < ellipse_width, 1.0 / np.sqrt(d)[:, None], 0.0)  # (L, V)
    # C W^T computed in chunks so the V x V covariance never sits in memory at once.
    CWt = np.empty((v.shape[0], W.shape[0]))
    for s in range(0, v.shape[0], 1024):
        dist = np.linalg.norm(v[s:s + 1024, None] - v[None], axis=2)
        CWt[s:s + 1024] = np.exp(-dist / corr_dist) @ W.T
    G = W @ CWt + alpha * np.eye(W.shape[0])
    return CWt @ np.linalg.inv(G)


class Pipeline:
    def __init__(self, room: Room, rate_hz: float = 20.0, motion_window_s: float = 1.5,
                 breath_window_s: float = 30.0, calib_s: float = 6.0, hold_s: float = 25.0):
        self.room = room
        self.rate_hz = rate_hz
        self.motion_n = int(motion_window_s * rate_hz)
        self.breath_n = int(breath_window_s * rate_hz)
        self.calib_s = calib_s
        self.hold_s = hold_s
        L = len(room.links)
        self.buffers = [LinkBuffer(self.breath_n) for _ in range(L)]
        self.P = rti_projection(room)

        self.t0: float | None = None
        self.now = 0.0
        self.calib_samples: list[list[float]] = [[] for _ in range(L)]
        self.calib_start = np.full(L, np.nan)
        self.baseline = np.full(L, np.nan)  # empty-room motion level per link
        self.scores = np.zeros(L)
        self.quiet_since = np.zeros(L)  # time each link last saw motion
        self.tracks: list[dict] = []
        self._next_track = 1
        self._breath: dict | None = None
        self._breath_at = -math.inf
        self._packets = 0
        self._pps_t, self._pps = 0.0, 0.0

    # -------------------------------------------------------------------- input
    def ingest(self, pkt: dict):
        k = self.room.link_id(str(pkt["tx"]), str(pkt["rx"]))
        if k is None:
            return
        ts = float(pkt["ts"])
        if self.t0 is None:
            self.t0 = ts
        self.now = max(self.now, ts)
        self.buffers[k].push(csi_amplitude(pkt["csi"]), float(pkt.get("rssi", float("nan"))), ts)
        self._packets += 1

    # ------------------------------------------------------------------- stages
    def _link_motion(self) -> np.ndarray:
        m = np.full(len(self.buffers), np.nan)
        for k, buf in enumerate(self.buffers):
            if self.now - buf.last_ts > 2.0:
                continue  # link silent: treat as unknown
            x = buf.last(self.motion_n)
            if x is None:
                continue
            mean = x.mean(axis=0)
            used = mean > 1.0  # skip null / guard subcarriers the radio reports as zero
            if used.sum() < 8:
                continue
            m[k] = float(np.mean(x[:, used].std(axis=0) / mean[used]))
        return m

    @property
    def calibrating(self) -> bool:
        return bool(np.all(np.isnan(self.baseline)))

    def _update_scores(self, motion: np.ndarray):
        if self.t0 is None:
            return
        # Each link calibrates on its own first few seconds of data, so a node that is
        # offline (or joins late) does not hold up the others. A link that joins while
        # someone is moving gets a high baseline; restart the server to recalibrate.
        for k, m in enumerate(motion):
            if np.isnan(m) or not np.isnan(self.baseline[k]):
                continue
            if np.isnan(self.calib_start[k]):
                self.calib_start[k] = self.now
            self.calib_samples[k].append(m)
            if self.now - self.calib_start[k] >= self.calib_s and len(self.calib_samples[k]) >= 3:
                self.baseline[k] = np.median(self.calib_samples[k]) + 1e-4
                self.calib_samples[k] = []
        ok = ~np.isnan(motion) & ~np.isnan(self.baseline)
        # Let the baseline follow the noise floor downwards (never up while occupied).
        lower = ok & (motion < self.baseline)
        self.baseline[lower] = 0.97 * self.baseline[lower] + 0.03 * motion[lower]
        s = np.zeros_like(self.scores)
        s[ok] = np.maximum(0.0, motion[ok] / self.baseline[ok] - 1.8)
        # light smoothing: the image peak otherwise jitters between neighbouring links
        self.scores = 0.6 * s + 0.4 * self.scores
        self.quiet_since[s > 0.5] = self.now

    def _image(self) -> np.ndarray:
        return np.maximum(self.P @ self.scores, 0.0)

    def _detect(self, img: np.ndarray, max_people: int = 3, min_strength: float = 0.06,
                secondary: float = 0.65) -> list[dict]:
        """Peaks of the image seen from above. Extra peaks must be nearly as strong as the
        first: one busy link lights up its whole ellipsoid, which must not become ghosts."""
        nx, ny, nz = self.room.grid_dims
        vol = img.reshape(nx, ny, nz)
        plan = vol.max(axis=2).copy()
        peak = plan.max()
        vs = self.room.voxel_size
        cx, cy = np.meshgrid((np.arange(nx) + 0.5) * vs, (np.arange(ny) + 0.5) * vs, indexing="ij")
        out = []
        while len(out) < max_people:
            ix, iy = np.unravel_index(np.argmax(plan), plan.shape)
            val = plan[ix, iy]
            if val < min_strength or val < secondary * peak:
                break
            column = vol[ix, iy]
            z = float(np.sum(column * (np.arange(nz) + 0.5) * vs) / (column.sum() + 1e-9))
            # sub-voxel position from a 3x3 weighted centroid
            xs = slice(max(ix - 1, 0), ix + 2)
            ys = slice(max(iy - 1, 0), iy + 2)
            w = plan[xs, ys]
            x = float(np.sum(w * cx[xs, ys]) / w.sum())
            y = float(np.sum(w * cy[xs, ys]) / w.sum())
            out.append({"x": x, "y": y, "z": min(max(z, 0.4), 1.6), "strength": float(val)})
            plan[(cx - x) ** 2 + (cy - y) ** 2 < 1.5 ** 2] = 0  # one body per 1.5 m
        return out

    def _track(self, dets: list[dict], confirm_hits: int = 4, max_speed: float = 1.5):
        """Nearest-neighbour tracker. A track becomes visible after a few hits; the gate
        grows with time since the last hit so a fast walker keeps one id."""
        def gate(t):
            return min(1.0 + max_speed * (self.now - t["last_seen"]), 3.0)

        unmatched = list(range(len(dets)))
        pairs = sorted(((math.hypot(t["x"] - d["x"], t["y"] - d["y"]), -t["hits"], ti, di)
                        for ti, t in enumerate(self.tracks) for di, d in enumerate(dets)))
        used_t = set()
        for dist, _, ti, di in pairs:
            t = self.tracks[ti]
            if ti in used_t or di not in unmatched or dist > gate(t):
                continue
            d = dets[di]
            a = 0.35
            for key in ("x", "y", "z"):
                t[key] = (1 - a) * t[key] + a * d[key]
            t["last_seen"], t["strength"] = self.now, d["strength"]
            t["hits"] += 1
            used_t.add(ti)
            unmatched.remove(di)
        for di in unmatched:
            self.tracks.append({"id": None, "hits": 1, "first_seen": self.now, "last_seen": self.now,
                                **dets[di]})

        # Variance sensing cannot see a motionless body. If something else in the room is
        # still moving, an idle track is more likely a stale copy of that mover, so it
        # expires sooner; if the whole room went quiet, hold it longer.
        active = any(self.now - t["last_seen"] < 1.0 for t in self.tracks if t["id"] is not None)
        keep = []
        for t in sorted(self.tracks, key=lambda t: -t["hits"]):
            idle = self.now - t["last_seen"]
            if t["id"] is None and t["hits"] >= confirm_hits:
                t["id"] = self._next_track
                self._next_track += 1
            if t["id"] is None and idle > 1.0:
                continue  # tentative track that never confirmed
            if any(math.hypot(k["x"] - t["x"], k["y"] - t["y"]) < 0.8 for k in keep):
                continue  # duplicate of a stronger track
            t["still"] = idle > 1.5
            breathing = self._breath is not None and self._breath.get("track") == t["id"]
            if idle < (6.0 if active else self.hold_s) or breathing:
                keep.append(t)
        self.tracks = keep

    def _breathing(self):
        if self.now - self._breath_at < 1.0:
            return
        self._breath_at = self.now
        best = None
        for k, buf in enumerate(self.buffers):
            if self.now - self.quiet_since[k] < self.breath_n / self.rate_hz:
                continue  # motion inside the window would swamp breathing
            x = buf.last(self.breath_n)
            if x is None:
                continue
            x = x - x.mean(axis=0)
            if not np.any(x):
                continue
            u, s, _ = np.linalg.svd(x, full_matrices=False)
            sig = u[:, 0] * s[0]
            sig = sig - np.polyval(np.polyfit(np.arange(len(sig)), sig, 1), np.arange(len(sig)))
            spec = np.abs(np.fft.rfft(sig * np.hanning(len(sig)), n=8192)) ** 2
            f = np.fft.rfftfreq(8192, 1 / self.rate_hz)
            band = (f >= 0.1) & (f <= 0.6)
            total = spec[(f >= 0.05) & (f <= 3.0)].sum() + 1e-12
            ip = np.argmax(np.where(band, spec, 0))
            near = np.abs(f - f[ip]) <= 0.03
            conf = float(spec[near].sum() / total)
            if best is None or conf > best["confidence"]:
                best = {"bpm": round(float(f[ip]) * 60, 1), "confidence": round(conf, 2), "link": k}
        if best is None or best["confidence"] < 0.45:
            self._breath = None
            return
        # attribute to the still track nearest to that link's direct path
        i, j = self.room.links[best["link"]]
        a, b = self.room.nodes[i].pos[:2], self.room.nodes[j].pos[:2]
        cand = [t for t in self.tracks if t.get("still") and t["id"] is not None]
        if cand:
            def dist(t):
                p = np.array([t["x"], t["y"]])
                u = np.clip(np.dot(p - a, b - a) / np.dot(b - a, b - a), 0, 1)
                return np.linalg.norm(p - (a + u * (b - a)))
            best["track"] = min(cand, key=dist)["id"]
        self._breath = best

    # ------------------------------------------------------------------- output
    def compute(self) -> dict:
        motion = self._link_motion()
        self._update_scores(motion)
        live = [b.n > 0 and self.now - b.last_ts < 2.0 for b in self.buffers]
        if self.now - self._pps_t >= 1.0:
            self._pps = self._packets / max(self.now - self._pps_t, 1e-9) if self._pps_t else 0.0
            self._pps_t, self._packets = self.now, 0

        if self.t0 is None:
            status = "waiting"
        elif self.calibrating:
            status = "calibrating"
        else:
            status = "running"

        img = np.zeros(len(self.room.voxel_centers))
        if status == "running":
            img = self._image()
            self._track(self._detect(img))
            self._breathing()
        peak = float(img.max())
        scale = max(peak, 0.12)
        global_motion = float(np.clip(self.scores.max() / 10.0, 0, 1)) if status == "running" else 0.0
        tracks = []
        for t in self.tracks:
            if t["id"] is None:
                continue
            b = self._breath if self._breath and self._breath.get("track") == t["id"] else None
            tracks.append({"id": t["id"], "x": round(t["x"], 2), "y": round(t["y"], 2), "z": round(t["z"], 2),
                           "still": bool(t.get("still")), "breath_bpm": b["bpm"] if b else None})
        return {
            "type": "frame",
            "t": round(self.now - (self.t0 or 0.0), 2),
            "status": status,
            "calibration": round(min(1.0, (self.now - self.t0) / self.calib_s), 2) if self.t0 is not None else 0,
            "links": [round(float(s), 2) for s in self.scores],
            "link_live": live,
            "rssi": [None if math.isnan(b.rssi) else b.rssi for b in self.buffers],
            "voxels": np.round(np.clip(img / scale, 0, 1) * 255).astype(int).tolist(),
            "tracks": tracks,
            "presence": bool(tracks) or self._breath is not None,
            "persons": len(tracks),
            "motion": round(global_motion, 3),
            "breathing": self._breath,
            "pps": round(self._pps, 1),
        }

