"""Floor grid, rooms, routes and POI search (backend/navigation/floorplan.py, poi_index.py).

A synthetic 10 x 10 m blueprint: a wall at x = 5 from z = 0 to 7 (doorway 7-10 m), a coffee
table at x 2-4, z 2-4 (must be walked around), a rug at x 6-8, z 2-4 (must not block) and a
2.6 m sofa. Then the API on the shipped House scene.
"""
import math
from pathlib import Path

import numpy as np
import pytest

from backend.navigation.floorplan import AGENT_RADIUS_M, build_floor_grid
from backend.navigation.poi_index import build_pois, search_pois

ROOT = Path(__file__).resolve().parents[1]


def _box(x0, z0, x1, z1, idx, top=0.4):
    c = [(x0, z0), (x1, z0), (x1, z1), (x0, z1)]
    segs = []
    for (a, b), (c_, d) in zip(c, c[1:] + c[:1]):
        segs += [[a, 0, b, c_, 0, d, "object", idx], [a, top, b, c_, top, d, "object", idx]]
    return segs


@pytest.fixture(scope="module")
def house():
    outline = [(0, 0), (10, 0), (10, 10), (0, 10)]
    segs = [[a, 0, b, c, 0, d, "outline"] for (a, b), (c, d) in zip(outline, outline[1:] + outline[:1])]
    segs += [[5, 0, 0, 5, 0, 7, "wall"]]
    segs += _box(2, 2, 4, 4, 0) + _box(6, 2, 8, 4, 1, top=0.02) + _box(6.5, 8.5, 9.1, 9.5, 2, top=0.8)
    bp = {"segments": segs, "objects": [
        {"id": "table", "type": "coffee_table", "name": "Coffee table", "center": [3, 3], "height": 0.4},
        {"id": "rug", "type": "rug", "name": "Rug", "center": [7, 3], "height": 0.02},
        {"id": "sofa", "type": "sofa", "name": "Sofa", "center": [7.8, 9.0], "height": 0.8,
         "dims": {"width": 2.6, "depth": 1.0, "height": 0.8}},
    ]}
    rooms = [{"name": "West room", "aliases": ["study"], "objects": ["table"]},
             {"name": "East room", "objects": ["rug", "sofa"]}]
    grid = build_floor_grid(bp, rooms=rooms)
    return bp, grid, rooms


def _samples(pts, step=0.05):
    for a, b in zip(pts, pts[1:]):
        n = max(1, int(math.dist(a, b) / step))
        for t in np.linspace(0, 1, n + 1):
            yield a[0] + (b[0] - a[0]) * t, a[1] + (b[1] - a[1]) * t


def _length(pts):
    return sum(math.dist(a, b) for a, b in zip(pts, pts[1:]))


def test_route_goes_through_the_doorway(house):
    _, grid, _ = house
    pts = grid.plan((1.0, 1.0), (9.0, 1.0))
    assert pts is not None
    for x, z in _samples(pts):
        assert grid.walkable(*grid.cell_of(x, z)), (x, z)  # stays on walkable floor throughout
        if abs(x - 5) < AGENT_RADIUS_M:
            assert z > 7.0  # crosses the wall line only in the doorway
    # optimal: no longer than the shortest line around the wall's end (plus a margin for the
    # walker's radius and the clearance preference)
    corner = 7.0 + AGENT_RADIUS_M
    shortest = math.dist((1, 1), (5 - AGENT_RADIUS_M, corner)) + 2 * AGENT_RADIUS_M + math.dist((5 + AGENT_RADIUS_M, corner), (9, 1))
    assert _length(pts) < 1.1 * shortest


def test_route_avoids_furniture_but_not_rugs(house):
    _, grid, _ = house
    pts = grid.plan((1.0, 3.0), (4.8, 3.0))
    for x, z in _samples(pts):
        # distance to the table's footprint: the walker's radius, less one grid cell of rounding
        gap = math.hypot(max(2 - x, 0, x - 4), max(2 - z, 0, z - 4))
        assert gap >= AGENT_RADIUS_M - grid.cell, (x, z, gap)
    assert grid.walkable(*grid.cell_of(7.0, 3.0))  # the rug is walkable floor
    assert not grid.walkable(*grid.cell_of(3.0, 3.0))  # the table is not


def test_unreachable_goal(house):
    _, grid, _ = house
    assert grid.plan((1.0, 1.0), (30.0, 30.0)) is None  # outside the house
    assert grid.snap(5.0, -1.5, max_m=0.5) is None  # just off the grid's edge: nothing within reach


def test_rooms_follow_the_wall(house):
    _, grid, _ = house
    assert grid.room_at(1.0, 1.0) == "West room"
    assert grid.room_at(9.0, 1.0) == "East room"
    assert grid.room_at(4.5, 5.0) == "West room" and grid.room_at(5.5, 5.0) == "East room"


def test_pois_and_search(house):
    bp, grid, rooms = house
    pois = build_pois(bp, grid, rooms)
    by_id = {p["id"]: p for p in pois["objects"]}
    assert by_id["table"]["room"] == "West room" and by_id["sofa"]["room"] == "East room"
    assert by_id["sofa"]["seats"] == 3
    for p in pois["objects"] + pois["rooms"]:  # every goal is on walkable floor
        assert grid.walkable(*grid.cell_of(*p["goal"]))
    assert search_pois(pois, "3-seater sofas")[0][1]["id"] == "sofa"
    assert search_pois(pois, "study")[0][1]["name"] == "West room"
    assert search_pois(pois, "cofee table")[0][1]["id"] == "table"  # one typo
    assert search_pois(pois, "zebra") == []


# ---- the API on the shipped House scene (navgrid.json and pois.json from build_navigation.py)

@pytest.fixture(scope="module")
def client():
    if not (ROOT / "data/scenes/house/artifacts/navgrid.json").exists():
        pytest.skip("run build_navigation.py house first")
    from fastapi.testclient import TestClient

    from backend.main import app
    return TestClient(app)


def test_api_house_route_between_rooms(client):
    import json
    pois = json.loads((ROOT / "data/scenes/house/artifacts/pois.json").read_text(encoding="utf-8"))
    rooms = {r["name"]: r for r in pois["rooms"]}
    assert client.post("/api/v1/scenes/house/initialize").json()["source"] == "blueprint"
    a, b = rooms["Terrace"]["goal"], rooms["Living room"]["goal"]
    r = client.post("/api/v1/navigation/plan-path", json={
        "scene_id": "house", "start_xyz": [a[0], 1.5, a[1]], "goal_xyz": [b[0], 0, b[1]]})
    assert r.status_code == 200
    body = r.json()
    assert body["min_obstacle_clearance_m"] >= AGENT_RADIUS_M - 0.05
    assert math.dist(a, b) <= body["total_length_m"] < 1.5 * math.dist(a, b)


def test_api_house_map_and_search(client):
    m = client.get("/api/v1/scenes/house/map").json()
    assert m["source"] == "blueprint" and "Kitchen and bar" in m["room_names"]
    hits = client.post("/api/v1/semantics/search", json={"scene_id": "house", "query_text": "pool table"}).json()
    assert hits[0]["label"] == "Pool table"
