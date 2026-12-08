"""Walkable floor, rooms and routes from a blueprint.

The blueprint (backend/reconstruction/blueprint.py) holds the floor outline, the interior walls
and every measured object, in the capture's metric, gravity-aligned frame. The floor grid
rasterises them:

  floor    = inside the outline
  blocked  = walls, and the footprint of everything standing on the floor (sofas, tables,
             plants, the staircase; not rugs, wall art or ceiling lights), grown by the
             walker's radius so a route never brushes past furniture
  walkable = the rest

The capture walk is carved open: someone walked it, so a wall or footprint across it is a
measurement error (and doorways stay open).

Rooms are named groups of objects (data/scenes/<scene>/rooms.json). Each room's zone grows over
the floor from its objects until it meets another room's (a geodesic Voronoi split), so zone
borders follow the walls and every floor cell knows its room: clicking the floor reveals the
room's name with a single grid lookup.

Routes: A* over 8 neighbours with a cost that prefers clearance from obstacles (paths keep to
the middle of a corridor rather than skimming a table edge), then line-of-sight shortcuts that
straighten the staircase of grid steps into a few direct legs.
"""
from __future__ import annotations

import base64
import heapq
import math
from dataclasses import dataclass, field

import cv2
import numpy as np

CELL_M = 0.1            # grid resolution
AGENT_RADIUS_M = 0.3    # half a shoulder width plus a little room
CARVE_RADIUS_M = 0.4    # half-width of the always-open lane along the capture walk
MAX_WALK_STEP_M = 6.0   # a longer jump between capture spots is a model merge, not a walk
COMFORT_M = 0.7         # closer than this to an obstacle costs extra (see _step_cost)
EYE_HEIGHT_M = 1.5

# items that never block the way: flat on the floor, on the walls, hanging or on a surface
NON_BLOCKING = {"rug", "wall_art", "mirror", "pendant_light", "chandelier", "cushion", "vase",
                "decor", "sculpture", "table_lamp", "window", "door", "wall_shelf", "ceiling_fan"}

STATUS_OUTSIDE, STATUS_WALKABLE, STATUS_BLOCKED = 0, 1, 2


def blocks_walking(obj: dict) -> bool:
    """A piece blocks the floor when it stands on it (base under 0.5 m) and is not a flat,
    wall, ceiling or tabletop item."""
    return obj.get("type") not in NON_BLOCKING and float(obj.get("base", 0.0)) < 0.5


def outline_polygons(blueprint: dict) -> list[np.ndarray]:
    """The floor outline as closed polygons (x, z), rebuilt from its floor-level edges, which
    blueprint.py writes in order, one polygon after another."""
    polys, cur = [], []
    for s in blueprint["segments"]:
        if s[6] != "outline" or s[1] > 0.01 or s[4] > 0.01:
            continue
        a, b = (s[0], s[2]), (s[3], s[5])
        if cur and math.dist(cur[-1], a) > 1e-6:
            polys.append(np.array(cur))
            cur = []
        if not cur:
            cur.append(a)
        cur.append(b)
    if cur:
        polys.append(np.array(cur))
    return [p for p in polys if len(p) >= 3]


def object_footprints(blueprint: dict) -> dict[int, np.ndarray]:
    """Plan footprint (convex hull, x z) of each object, from its drawn line template."""
    pts: dict[int, list] = {}
    for s in blueprint["segments"]:
        if s[6] == "object" and len(s) > 7:
            pts.setdefault(int(s[7]), []).extend([(s[0], s[2]), (s[3], s[5])])
    hulls = {}
    for i, p in pts.items():
        a = np.array(p, np.float32)
        hulls[i] = cv2.convexHull(a).reshape(-1, 2).astype(np.float64)
    return hulls


@dataclass
class FloorGrid:
    origin: np.ndarray                 # world (x, z) of cell (0, 0)'s corner
    cell: float
    status: np.ndarray                 # (nx, nz) uint8: 0 outside, 1 walkable, 2 blocked
    clearance: np.ndarray              # (nx, nz) float32: metres to the nearest wall or obstacle
    rooms: np.ndarray                  # (nx, nz) int16: room index, -1 outside any room
    room_names: list[str] = field(default_factory=list)

    @property
    def shape(self) -> tuple[int, int]:
        return self.status.shape

    def cell_of(self, x: float, z: float) -> tuple[int, int]:
        return int((x - self.origin[0]) // self.cell), int((z - self.origin[1]) // self.cell)

    def center_of(self, ix: int, iz: int) -> tuple[float, float]:
        return (float(self.origin[0] + (ix + 0.5) * self.cell), float(self.origin[1] + (iz + 0.5) * self.cell))

    def inside(self, ix: int, iz: int) -> bool:
        return 0 <= ix < self.status.shape[0] and 0 <= iz < self.status.shape[1]

    def walkable(self, ix: int, iz: int) -> bool:
        return self.inside(ix, iz) and self.status[ix, iz] == STATUS_WALKABLE

    def room_at(self, x: float, z: float) -> str | None:
        ix, iz = self.cell_of(x, z)
        if not self.inside(ix, iz) or self.rooms[ix, iz] < 0:
            return None
        return self.room_names[self.rooms[ix, iz]]

    def snap(self, x: float, z: float, max_m: float = 2.0, room: int | None = None) -> tuple[int, int] | None:
        """Nearest walkable cell to (x, z) within max_m (optionally inside one room)."""
        ix, iz = self.cell_of(x, z)
        r = int(math.ceil(max_m / self.cell))
        # clamp both ends: a negative end would slice from the far side of the grid
        x0, x1 = max(0, ix - r), max(0, min(self.shape[0], ix + r + 1))
        z0, z1 = max(0, iz - r), max(0, min(self.shape[1], iz + r + 1))
        if x0 >= x1 or z0 >= z1:
            return None
        ok = self.status[x0:x1, z0:z1] == STATUS_WALKABLE
        if room is not None:
            ok &= self.rooms[x0:x1, z0:z1] == room
        if not ok.any():
            return None
        gx, gz = np.nonzero(ok)
        d = (gx + x0 - ix) ** 2 + (gz + z0 - iz) ** 2
        k = int(np.argmin(d))
        return int(gx[k] + x0), int(gz[k] + z0)

    # ---- routes

    def _step_cost(self, ix: int, iz: int) -> float:
        """Extra cost for walking close to obstacles: free beyond COMFORT_M, up to 2x at the
        walker's radius. The shortest path still wins unless it squeezes past furniture."""
        c = float(self.clearance[ix, iz])
        return 1.0 + max(0.0, COMFORT_M - c) / (COMFORT_M - AGENT_RADIUS_M)

    def line_of_sight(self, a: tuple[int, int], b: tuple[int, int]) -> bool:
        """Every cell the straight segment a-b passes over is walkable (sampled at half cells)."""
        (ax, az), (bx, bz) = a, b
        n = int(max(abs(bx - ax), abs(bz - az)) * 2) + 1
        for t in np.linspace(0.0, 1.0, n + 1):
            if not self.walkable(int(round(ax + (bx - ax) * t)), int(round(az + (bz - az) * t))):
                return False
        return True

    def plan(self, start_xz: tuple[float, float], goal_xz: tuple[float, float]) -> list[tuple[float, float]] | None:
        """Shortest comfortable walking route between two floor points, as world (x, z)
        corners, or None when the goal cannot be reached. Start and goal snap to the nearest
        walkable cell within 2 m."""
        s, g = self.snap(*start_xz), self.snap(*goal_xz)
        if s is None or g is None:
            return None
        nx, nz = self.shape
        best = np.full((nx, nz), np.inf, np.float32)
        came = np.full((nx, nz, 2), -1, np.int32)
        best[s] = 0.0
        h = lambda c: math.hypot(c[0] - g[0], c[1] - g[1])  # noqa: E731  admissible: costs >= length
        heap = [(h(s), 0.0, s)]
        steps = [(dx, dz, math.hypot(dx, dz)) for dx in (-1, 0, 1) for dz in (-1, 0, 1) if dx or dz]
        while heap:
            _, cost, cur = heapq.heappop(heap)
            if cur == g:
                break
            if cost > best[cur]:
                continue
            cx, cz = cur
            for dx, dz, length in steps:
                nxt = (cx + dx, cz + dz)
                if not self.walkable(*nxt):
                    continue
                if dx and dz and not (self.walkable(cx + dx, cz) and self.walkable(cx, cz + dz)):
                    continue  # no cutting a corner of an obstacle
                c = cost + length * self._step_cost(*nxt)
                if c < best[nxt]:
                    best[nxt] = c
                    came[nxt] = cur
                    heapq.heappush(heap, (c + h(nxt), c, nxt))
        if not np.isfinite(best[g]):
            return None
        cells = [g]
        while cells[-1] != s:
            cells.append(tuple(int(v) for v in came[cells[-1]]))
        cells.reverse()
        # keep a corner only where the straight line past it is blocked
        legs = [cells[0]]
        for k in range(1, len(cells) - 1):
            if not self.line_of_sight(legs[-1], cells[k + 1]):
                legs.append(cells[k])
        if len(cells) > 1:
            legs.append(cells[-1])
        pts = [self.center_of(*c) for c in legs]
        pts[0] = (float(start_xz[0]), float(start_xz[1]))
        return pts

    # ---- export

    @classmethod
    def from_map(cls, m: dict) -> "FloorGrid":
        """Load a grid written by to_map (artifacts/navgrid.json)."""
        shape = (m["nx"], m["nz"])
        dec = lambda k: np.frombuffer(base64.b64decode(m[k]), np.uint8).reshape(shape)  # noqa: E731
        return cls(origin=np.array(m["origin_xz"], np.float64), cell=float(m["cell_size_m"]),
                   status=dec("status_b64").copy(), clearance=dec("clearance_cm_b64").astype(np.float32) / 100,
                   rooms=dec("rooms_b64").astype(np.int16) - 1, room_names=list(m.get("room_names", [])))

    def to_map(self, capture_xz: np.ndarray | None = None) -> dict:
        """The viewer's floor-plan map (GET /api/v1/scenes/<id>/map): same fields as the mesh
        planner's map, plus clearance (cm, 0-255) and rooms (index + 1, 0 none) per cell."""
        b64 = lambda a: base64.b64encode(np.ascontiguousarray(a).tobytes(order="C")).decode("ascii")  # noqa: E731
        cap = []
        if capture_xz is not None:
            for x, z in capture_xz:
                ix, iz = self.cell_of(x, z)
                if self.inside(ix, iz):
                    cap.append([ix, iz])
        return {
            "nx": int(self.shape[0]), "nz": int(self.shape[1]),
            "origin_xz": [float(self.origin[0]), float(self.origin[1])],
            "cell_size_m": self.cell,
            # column-major (ix outer, iz inner), one byte per cell, base64 encoded
            "status_b64": b64(self.status.astype(np.uint8)),
            "clearance_cm_b64": b64(np.clip(self.clearance * 100, 0, 255).astype(np.uint8)),
            "rooms_b64": b64((self.rooms + 1).clip(0, 255).astype(np.uint8)),
            "room_names": list(self.room_names),
            "capture_cells": cap,
            "source": "blueprint",
        }


def build_floor_grid(blueprint: dict, cameras: np.ndarray | None = None, rooms: list[dict] | None = None,
                     cell: float = CELL_M, radius: float = AGENT_RADIUS_M) -> FloorGrid:
    """Rasterise the blueprint into a FloorGrid (see the module docstring).

    cameras: capture centres (N x 3, world), in walk order; rooms: [{"name", "objects": [ids],
    "points": [[x, z], ...]}], each room grown from its objects' centres and extra points."""
    polys = outline_polygons(blueprint)
    if not polys:
        raise ValueError("blueprint has no floor outline")
    allp = np.vstack(polys)
    origin = allp.min(0) - 1.0
    nx, nz = (np.ceil((allp.max(0) + 1.0 - origin) / cell)).astype(int)
    # cv2 draws on images indexed [row = iz, col = ix]; transposed to (nx, nz) at the end
    px = lambda p: np.round((np.asarray(p, np.float64) - origin) / cell - 0.5).astype(np.int32)  # noqa: E731

    floor = np.zeros((nz, nx), np.uint8)
    for p in polys:
        cv2.fillPoly(floor, [px(p)], 1)
    barrier = np.zeros_like(floor)
    for p in polys:
        cv2.polylines(barrier, [px(p)], True, 1, 2)
    for s in blueprint["segments"]:
        if s[6] == "wall" and s[1] < 0.01 and s[4] < 0.01:
            cv2.line(barrier, tuple(px((s[0], s[2]))), tuple(px((s[3], s[5]))), 1, 2)
    hulls = object_footprints(blueprint)
    for i, o in enumerate(blueprint["objects"]):
        if i in hulls and blocks_walking(o):
            cv2.fillPoly(barrier, [px(hulls[i])], 1)

    if cameras is not None and len(cameras) > 1:
        lane = np.zeros_like(floor)
        r = max(1, int(round(CARVE_RADIUS_M / cell)))
        xz = np.asarray(cameras)[:, [0, 2]]
        for a, b in zip(xz[:-1], xz[1:]):
            if np.linalg.norm(b - a) <= MAX_WALK_STEP_M:
                cv2.line(lane, tuple(px(a)), tuple(px(b)), 1, 2 * r + 1)
        barrier[(lane > 0) & (floor > 0)] = 0

    free = ((floor > 0) & (barrier == 0)).astype(np.uint8)
    # metres from each free cell to the nearest blocked or outside cell
    clear = cv2.distanceTransform(free, cv2.DIST_L2, 5).astype(np.float32) * cell
    walk = (clear >= radius) & (free > 0)
    # keep only floor reachable from the walk (or the largest area): no unreachable islands
    n, lab = cv2.connectedComponents(walk.astype(np.uint8), connectivity=8)
    if n > 2:
        keep = set()
        if cameras is not None and len(cameras):
            for c in px(np.asarray(cameras)[:, [0, 2]]):
                if 0 <= c[0] < nx and 0 <= c[1] < nz and lab[c[1], c[0]] > 0:
                    keep.add(int(lab[c[1], c[0]]))
        if not keep:
            sizes = np.bincount(lab.ravel())[1:]
            keep = {int(np.argmax(sizes)) + 1}
        walk &= np.isin(lab, list(keep))

    status = np.where(walk, STATUS_WALKABLE, np.where(floor > 0, STATUS_BLOCKED, STATUS_OUTSIDE)).astype(np.uint8)
    grid = FloorGrid(origin=origin, cell=cell, status=status.T.copy(), clearance=clear.T.copy(),
                     rooms=np.full((nx, nz), -1, np.int16))
    if rooms:
        _grow_rooms(grid, blueprint, rooms, wall=(barrier > 0).T & ~_footprints_mask(blueprint, hulls, px, floor.shape).T,
                    floor=(floor > 0).T)
    return grid


def _footprints_mask(blueprint, hulls, px, shape):
    m = np.zeros(shape, np.uint8)
    for i, o in enumerate(blueprint["objects"]):
        if i in hulls and blocks_walking(o):
            cv2.fillPoly(m, [px(hulls[i])], 1)
    return m > 0


def _grow_rooms(grid: FloorGrid, blueprint: dict, rooms: list[dict], wall: np.ndarray, floor: np.ndarray) -> None:
    """Label every floor cell with its room: Dijkstra from all rooms' seeds at once over floor
    that is not a wall (furniture belongs to its room, so it does not stop the growth)."""
    by_id = {o.get("id"): o for o in blueprint["objects"]}
    passable = floor & ~wall
    dist = np.full(grid.shape, np.inf, np.float32)
    heap = []
    grid.room_names = [r["name"] for r in rooms]
    for k, r in enumerate(rooms):
        seeds = [by_id[i]["center"] for i in r.get("objects", []) if i in by_id] + list(r.get("points", []))
        for x, z in seeds:
            ix, iz = grid.cell_of(x, z)
            if grid.inside(ix, iz) and passable[ix, iz] and dist[ix, iz] > 0:
                dist[ix, iz] = 0.0
                grid.rooms[ix, iz] = k
                heapq.heappush(heap, (0.0, ix, iz))
    nb = [(dx, dz, math.hypot(dx, dz)) for dx in (-1, 0, 1) for dz in (-1, 0, 1) if dx or dz]
    while heap:
        d, ix, iz = heapq.heappop(heap)
        if d > dist[ix, iz]:
            continue
        for dx, dz, w in nb:
            jx, jz = ix + dx, iz + dz
            if grid.inside(jx, jz) and passable[jx, jz] and d + w < dist[jx, jz]:
                dist[jx, jz] = d + w
                grid.rooms[jx, jz] = grid.rooms[ix, iz]
                heapq.heappush(heap, (d + w, jx, jz))
    # walls themselves take the room of the floor next to them (so a click on a wall still names it)
    for _ in range(3):
        unl = floor & (grid.rooms < 0)
        if not unl.any():
            break
        grown = grid.rooms.copy()
        for dx, dz, _w in nb:
            shifted = np.full_like(grid.rooms, -1)
            sx = slice(max(dx, 0), grid.shape[0] + min(dx, 0))
            tx = slice(max(-dx, 0), grid.shape[0] + min(-dx, 0))
            sz = slice(max(dz, 0), grid.shape[1] + min(dz, 0))
            tz = slice(max(-dz, 0), grid.shape[1] + min(-dz, 0))
            shifted[tx, tz] = grid.rooms[sx, sz]
            take = unl & (grown < 0) & (shifted >= 0)
            grown[take] = shifted[take]
        grid.rooms = grown
