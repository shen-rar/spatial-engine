#!/usr/bin/env python
"""python build_navigation.py <scene_id> [<scene_id> ...]

Builds a house's navigation layer from its blueprint (see backend/navigation/floorplan.py):

  artifacts/navgrid.json  walkable floor grid with clearance and room zones; the viewer's floor
                          plan and the route planner both read it
  artifacts/pois.json     every room and measured object: names, search terms, footprints and
                          the floor spot to route to (backend/navigation/poi_index.py)

<scene_id> is a photoreal scene or its blueprint twin; both get the same files. Rooms come from
data/scenes/<photoreal scene>/rooms.json: a name, aliases, and the ids of the objects in the
room (or a few floor points for a room without measured objects):

  [{"name": "Kitchen", "aliases": ["pantry"], "objects": ["island", "stool_1"]},
   {"name": "Entrance hall", "points": [[-5.5, -9.0]]}]
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np

from backend.config import DATA_ROOT
from backend.navigation.floorplan import build_floor_grid
from backend.navigation.poi_index import build_pois


def twins(scene_id: str) -> tuple[Path, Path]:
    """(photoreal scene dir, blueprint scene dir) for either one of a linked pair."""
    d = DATA_ROOT / scene_id
    meta = json.loads((d / "scene.json").read_text(encoding="utf-8")) if (d / "scene.json").exists() else {}
    if meta.get("style") == "blueprint" and meta.get("source"):
        return DATA_ROOT / meta["source"], d
    for other in DATA_ROOT.iterdir():
        f = other / "scene.json"
        if f.exists():
            m = json.loads(f.read_text(encoding="utf-8"))
            if m.get("style") == "blueprint" and m.get("source") == scene_id:
                return d, other
    raise SystemExit(f"{scene_id}: no blueprint twin found (build one with build_blueprint.py --from)")


def build(scene_id: str) -> None:
    photo, plan = twins(scene_id)
    blueprint = json.loads((plan / "artifacts" / "blueprint.json").read_text(encoding="utf-8"))
    cam_json = json.loads((photo / "artifacts" / "cameras.json").read_text())
    cams = np.array(cam_json["centers"])
    fwds = np.array(cam_json["forwards"]) if "forwards" in cam_json else None
    rooms_file = photo / "rooms.json"
    rooms = json.loads(rooms_file.read_text(encoding="utf-8")) if rooms_file.exists() else []

    grid = build_floor_grid(blueprint, cams, rooms)
    pois = build_pois(blueprint, grid, rooms, photo_prefix=f"{plan.name}/artifacts/",
                      cameras=(cams, fwds) if fwds is not None else None)
    nav = grid.to_map(cams[:, [0, 2]])
    for d in (photo, plan):
        (d / "artifacts" / "navgrid.json").write_text(json.dumps(nav, separators=(",", ":")), encoding="utf-8")
        (d / "artifacts" / "pois.json").write_text(json.dumps(pois, separators=(",", ":")), encoding="utf-8")

    walk = int((grid.status == 1).sum()) * grid.cell ** 2
    unrouted = [p["id"] for p in pois["objects"] if p["goal"] is None]
    print(f"{photo.name} + {plan.name}: grid {grid.shape[0]}x{grid.shape[1]} at {grid.cell} m, "
          f"{walk:.0f} m2 walkable, {len(pois['rooms'])} rooms, {len(pois['objects'])} objects"
          + (f", no route to: {', '.join(unrouted)}" if unrouted else ""))


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("scenes", nargs="+")
    args = ap.parse_args()
    for s in args.scenes:
        build(s)


if __name__ == "__main__":
    sys.exit(main())
