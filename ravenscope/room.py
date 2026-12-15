"""Room geometry: sensor nodes, the radio links between them, and the voxel grid."""

from __future__ import annotations

import itertools
import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np


@dataclass(frozen=True)
class Node:
    id: str
    pos: np.ndarray  # (3,) metres, z up


class Room:
    def __init__(self, name: str, size, nodes: list[Node], voxel_size: float = 0.25):
        self.name = name
        self.size = np.asarray(size, dtype=float)
        self.nodes = nodes
        self.voxel_size = float(voxel_size)
        self.node_index = {n.id: i for i, n in enumerate(nodes)}
        if len(self.node_index) != len(nodes):
            raise ValueError("node ids must be unique")
        # Every unordered pair of nodes is one link. Packets in either
        # direction (a->b or b->a) are pooled into the same link.
        self.links: list[tuple[int, int]] = list(itertools.combinations(range(len(nodes)), 2))
        self._link_lookup = {frozenset(pair): k for k, pair in enumerate(self.links)}

        self.grid_dims = tuple(int(np.ceil(s / self.voxel_size)) for s in self.size)
        nx, ny, nz = self.grid_dims
        ix, iy, iz = np.meshgrid(np.arange(nx), np.arange(ny), np.arange(nz), indexing="ij")
        # Flattened in (x, y, z) C order: index = (ix * ny + iy) * nz + iz
        idx = np.stack([ix.ravel(), iy.ravel(), iz.ravel()], axis=1)
        self.voxel_centers = (idx + 0.5) * self.voxel_size

    @classmethod
    def load(cls, path: str | Path) -> "Room":
        return cls.from_dict(json.loads(Path(path).read_text()))

    @classmethod
    def from_dict(cls, cfg: dict) -> "Room":
        nodes = [Node(n["id"], np.asarray(n["pos"], dtype=float)) for n in cfg["nodes"]]
        return cls(cfg.get("name", "room"), cfg["size"], nodes, cfg.get("voxel_size", 0.25))

    def link_id(self, a: str, b: str) -> int | None:
        ia, ib = self.node_index.get(a), self.node_index.get(b)
        if ia is None or ib is None or ia == ib:
            return None
        return self._link_lookup.get(frozenset((ia, ib)))

    def link_endpoints(self) -> tuple[np.ndarray, np.ndarray]:
        a = np.array([self.nodes[i].pos for i, _ in self.links])
        b = np.array([self.nodes[j].pos for _, j in self.links])
        return a, b

    def describe(self) -> dict:
        return {
            "name": self.name,
            "size": self.size.tolist(),
            "nodes": [{"id": n.id, "pos": n.pos.tolist()} for n in self.nodes],
            "links": [[i, j] for i, j in self.links],
            "grid": {"dims": list(self.grid_dims), "voxel_size": self.voxel_size},
        }
