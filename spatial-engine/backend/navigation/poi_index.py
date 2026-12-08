"""Points of interest: every room and every measured object of a house, ready to search, click
and route to.

Each POI carries what the viewer needs without further lookups: its name and searchable terms
(type synonyms, category, room, seat count for sofas: "3-seater"), where it is (centre, base and
top height, plan footprint for click tests), the room it stands in, and a goal: the walkable
floor spot to route to (next to an object, or the open middle of a room).
"""
from __future__ import annotations

import math
import re

import numpy as np

from backend.navigation.floorplan import FloorGrid, object_footprints

CATEGORY = {
    "seating": {"sofa", "sectional", "armchair", "outdoor_sofa", "outdoor_armchair", "stool", "ottoman", "bench",
                "chair"},
    "beds": {"bed"},
    "tables": {"coffee_table", "side_table", "dining_set", "round_dining", "kitchen_island", "counter",
               "bar_counter", "pool_table", "study_desk"},
    "lighting": {"chandelier", "pendant_light", "floor_lamp", "table_lamp"},
    "fans": {"ceiling_fan"},
    "art & decor": {"wall_art", "mirror", "vase", "decor", "sculpture", "cushion", "rug", "curtain"},
    "plants": {"plant"},
    "storage": {"shelf", "sideboard", "wardrobe", "wall_shelf"},
    "appliances": {"refrigerator", "tv"},
    "structure": {"staircase", "fireplace", "window", "door"},
    "music": {"piano"},
}
CATEGORY_OF = {t: c for c, ts in CATEGORY.items() for t in ts}

SYNONYMS = {
    "sofa": ["couch", "settee"], "sectional": ["sofa", "couch", "l-shaped sofa"],
    "armchair": ["chair", "accent chair"], "outdoor_armchair": ["chair", "garden chair"],
    "outdoor_sofa": ["sofa", "couch", "garden sofa"], "stool": ["bar stool", "seat"],
    "ottoman": ["pouf", "footstool"], "coffee_table": ["centre table", "center table", "table"],
    "side_table": ["end table", "table"], "dining_set": ["dining table", "table", "chairs"],
    "round_dining": ["dining table", "round table", "table"], "kitchen_island": ["island", "counter"],
    "counter": ["countertop", "worktop"], "bar_counter": ["bar", "counter"],
    "pool_table": ["billiards", "snooker", "game table"], "tv": ["television", "screen"],
    "refrigerator": ["fridge"], "staircase": ["stairs", "steps", "upstairs"], "fireplace": ["hearth"],
    "chandelier": ["light", "lamp", "ceiling light"], "pendant_light": ["light", "lamp", "hanging light"],
    "floor_lamp": ["lamp", "light"], "table_lamp": ["lamp", "light"], "wall_art": ["painting", "art", "picture"],
    "rug": ["carpet", "mat"], "curtain": ["drapes", "window"], "plant": ["greenery", "pot plant"],
    "shelf": ["bookshelf", "shelves", "cabinet"], "sideboard": ["cabinet", "console", "buffet"],
    "piano": ["music", "keyboard"], "mirror": ["looking glass"], "vase": ["flowers"],
    "bed": ["cot", "bunk", "sleeping", "mattress"], "wardrobe": ["cupboard", "almirah", "closet", "locker"],
    "study_desk": ["desk", "study table", "table", "work desk"], "chair": ["seat", "plastic chair"],
    "wall_shelf": ["shelf", "bookshelf", "rack", "shelves"], "ceiling_fan": ["fan"],
    "window": ["windows", "grille"], "door": ["entrance", "exit", "doorway"],
}
SEAT_WIDTH_M = 0.75  # one sofa seat
ARMS_M = 0.3         # both armrests together
NUMBER_WORDS = {1: "one", 2: "two", 3: "three", 4: "four", 5: "five", 6: "six"}


def slug(name: str) -> str:
    return re.sub(r"[^a-z0-9]+", "_", name.lower()).strip("_")


def _seats(o: dict) -> int | None:
    if o.get("type") not in {"sofa", "sectional", "outdoor_sofa"}:
        return None
    width = float(o.get("dims", {}).get("width") or max(o.get("size", [0, 0])))
    return int(max(1, min(6, round((width - ARMS_M) / SEAT_WIDTH_M))))


def object_terms(o: dict) -> list[str]:
    """Searchable words for an object beyond its name."""
    t = o.get("type", "")
    terms = [t.replace("_", " ")] + SYNONYMS.get(t, []) + [CATEGORY_OF.get(t, "")]
    n = _seats(o)
    if n:
        terms += [f"{n}-seater", f"{n} seater", f"{NUMBER_WORDS[n]} seater", f"{n}-seater sofa"]
    return [s for s in dict.fromkeys(terms) if s]


VIEW_M = 1.4  # stand about this far from an object to look at it (closer, the splats blur)


def _object_goal(grid: FloorGrid, center_xz, room: int | None) -> tuple[float, float] | None:
    """Where to stand to see an object: walkable floor about VIEW_M from it, in its own room if
    possible (not on the far side of a wall), preferring open space."""
    for want_room, reach in ((room, 3.0), (None, 4.0)) if room is not None else ((None, 4.0),):
        ix, iz = grid.cell_of(*center_xz)
        r = int(math.ceil(reach / grid.cell))
        x0, x1 = max(0, ix - r), max(0, min(grid.shape[0], ix + r + 1))
        z0, z1 = max(0, iz - r), max(0, min(grid.shape[1], iz + r + 1))
        if x0 >= x1 or z0 >= z1:
            continue
        ok = grid.status[x0:x1, z0:z1] == 1
        if want_room is not None:
            ok &= grid.rooms[x0:x1, z0:z1] == want_room
        if not ok.any():
            continue
        gx, gz = np.nonzero(ok)
        d = np.hypot(gx + x0 - ix, gz + z0 - iz) * grid.cell
        clear = np.minimum(grid.clearance[gx + x0, gz + z0], 1.0)
        k = int(np.argmin(np.abs(d - VIEW_M) - 0.3 * clear))
        return grid.center_of(int(gx[k] + x0), int(gz[k] + z0))
    return None


def _room_goal(grid: FloorGrid, k: int) -> tuple[tuple[float, float], tuple[float, float], float] | None:
    """A room's label spot (centre of its floor), its goal (the most open walkable spot near
    that centre) and its floor area."""
    cells = np.argwhere(grid.rooms == k)
    if not len(cells):
        return None
    area = len(cells) * grid.cell ** 2
    cx, cz = cells.mean(0)
    walk = cells[grid.status[cells[:, 0], cells[:, 1]] == 1]
    if not len(walk):
        return grid.center_of(int(cx), int(cz)), grid.center_of(int(cx), int(cz)), area
    d = np.hypot(walk[:, 0] - cx, walk[:, 1] - cz) * grid.cell
    score = np.minimum(grid.clearance[walk[:, 0], walk[:, 1]], 1.2) - 0.8 * d  # open, but near the middle
    g = walk[int(np.argmax(score))]
    label = walk[int(np.argmin(d))]
    return grid.center_of(*label), grid.center_of(*g), area


def _capture_goal(grid: FloorGrid, cams, target_xz, room: int | None, prefer: int | None = None,
                  facing: bool = True) -> tuple[float, float] | None:
    """A capture spot to route to: where the camera stood, so the arrival view is one the photoreal
    model was trained on and is sharp. For an object (facing=True): 0.8-5 m from it, the camera
    looking towards it, in its room, preferring about 2 m and the spot its photo came from. For a
    room (facing=False): the spot inside it nearest target_xz. None when no spot qualifies."""
    if cams is None:
        return None
    centers, forwards = cams
    best, best_score = None, np.inf
    for i, c in enumerate(centers):
        dx, dz = target_xz[0] - c[0], target_xz[1] - c[2]
        dist = math.hypot(dx, dz)
        cell = grid.snap(c[0], c[2], max_m=0.5, room=room)
        if cell is None:
            continue
        if facing:
            f = forwards[i]
            fl = math.hypot(f[0], f[2]) or 1.0
            cos = (f[0] * dx + f[2] * dz) / (fl * max(dist, 1e-6))
            if not (0.8 <= dist <= 5.0) or cos < 0.75:
                continue
            score = 0.5 * abs(dist - 2.0) + 2.0 * (1 - cos) - (0.6 if i == prefer else 0.0)
        else:
            score = dist
        if score < best_score:
            best, best_score = (float(c[0]), float(c[2])), score
    return best


def build_pois(blueprint: dict, grid: FloorGrid, rooms: list[dict], photo_prefix: str = "",
               cameras: tuple | None = None) -> dict:
    """POI index of a house (written as artifacts/pois.json).

    photo_prefix: path from the scenes root to the blueprint scene's artifacts, so a photoreal
    scene can show the photos its blueprint twin cropped (e.g. "house_1/artifacts/").
    cameras: (centers, forwards) of the capture, so goals land on capture spots where possible."""
    hulls = object_footprints(blueprint)
    tagged = {oid: k for k, r in enumerate(rooms) for oid in r.get("objects", [])}
    objects = []
    for i, o in enumerate(blueprint["objects"]):
        if "id" not in o:
            continue
        x, z = o["center"]
        k = tagged.get(o["id"], -1)  # named in a room's tags: that room, wherever its centre falls
        if k < 0 and grid.inside(*grid.cell_of(x, z)):
            k = grid.rooms[grid.cell_of(x, z)]
        if k < 0:  # a piece against an outer wall: the room of the nearest labelled floor
            c = grid.snap(x, z, max_m=1.5)
            k = grid.rooms[c] if c is not None else -1
        room = int(k) if k >= 0 else None
        goal = _capture_goal(grid, cameras, (x, z), room, prefer=o.get("view")) or _object_goal(grid, (x, z), room)
        base = float(o.get("base", 0.0))
        entry = {
            "id": o["id"], "kind": "object", "name": o.get("name", o["id"]), "type": o.get("type"),
            "category": CATEGORY_OF.get(o.get("type"), "other"),
            "room": grid.room_names[room] if room is not None else None,
            "terms": object_terms(o),
            "center": [round(x, 3), round((base + float(o.get("height", base + 0.5))) / 2, 3), round(z, 3)],
            "base": round(base, 3), "top": round(float(o.get("height", 1.0)), 3),
            "dims": o.get("dims", {}),
            "footprint": np.round(hulls[i], 2).tolist() if i in hulls else None,
            "goal": [round(goal[0], 3), round(goal[1], 3)] if goal else None,
        }
        if _seats(o):
            entry["seats"] = _seats(o)
        if o.get("photo"):
            entry["photo"] = photo_prefix + o["photo"]
        if "view" in o:
            entry["view"] = o["view"]
        objects.append(entry)

    room_list = []
    for k, r in enumerate(rooms):
        spot = _room_goal(grid, k)
        if spot is None:
            continue
        label, goal, area = spot
        goal = _capture_goal(grid, cameras, label, k, facing=False) or goal
        members = [p["id"] for p in objects if p["room"] == r["name"]]
        room_list.append({
            "id": slug(r["name"]), "kind": "room", "name": r["name"], "terms": r.get("aliases", []) + ["room"],
            "center": [round(label[0], 3), 1.2, round(label[1], 3)],
            "goal": [round(goal[0], 3), round(goal[1], 3)], "area_m2": round(area, 1), "objects": members,
        })
    return {"version": 1, "rooms": room_list, "objects": objects}


# ---- search (the viewer runs the same scoring in frontend/src/PoiIndex.js)

def _words(text: str) -> list[str]:
    """Lower-case words, hyphens split ("3-seater" -> "3", "seater"), plural s dropped."""
    out = []
    for w in re.split(r"[^a-z0-9]+", text.lower()):
        if len(w) > 3 and w.endswith("s") and not w.endswith("ss"):
            w = w[:-1]
        if w:
            out.append(w)
    return out


def _edit1(a: str, b: str) -> bool:
    """a and b differ by at most one insertion, deletion or substitution."""
    if abs(len(a) - len(b)) > 1:
        return False
    i = j = edits = 0
    while i < len(a) and j < len(b):
        if a[i] != b[j]:
            edits += 1
            if edits > 1:
                return False
            if len(a) > len(b):
                j -= 1
            elif len(a) < len(b):
                i -= 1
        i += 1
        j += 1
    return edits + (len(a) - i) + (len(b) - j) <= 1


def _word_score(q: str, words: list[str]) -> float:
    best = 0.0
    for w in words:
        if w == q:
            return 1.0
        if w.startswith(q):
            best = max(best, 0.8)
        elif len(q) >= 4 and _edit1(q, w):
            best = max(best, 0.6)
    return best


def search_pois(pois: dict, query: str, top_k: int = 10) -> list[tuple[float, dict]]:
    """Rank rooms and objects for a free-text query. A result matches every query word somewhere
    (name, search terms, room or category); name matches count most, rooms win ties. With no
    such result, those matching at least half the words are returned instead."""
    q = _words(query)
    if not q:
        return []
    fields = lambda p: ((3.0, _words(p["name"])), (2.0, [w for t in p.get("terms", []) for w in _words(t)]),  # noqa: E731
                        (1.0, _words(p.get("room") or "")), (1.0, _words(p.get("category") or "")))
    full, partial = [], []
    for p in pois["rooms"] + pois["objects"]:
        scores = [max(weight * _word_score(w, words) for weight, words in fields(p)) for w in q]
        hit = sum(s > 0 for s in scores)
        score = sum(scores) / (3.0 * len(q)) + (0.05 if p["kind"] == "room" else 0.0)
        if hit == len(q):
            full.append((round(score, 3), p))
        elif 2 * hit >= len(q):  # "3-seater sofa" when there is none: the sofas, ranked lower
            partial.append((round(score * hit / len(q), 3), p))
    ranked = sorted(full, key=lambda r: -r[0]) or sorted(partial, key=lambda r: -r[0])
    return ranked[:top_k]
