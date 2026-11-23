/**
 * Points of interest of a house (artifacts/pois.json, written by build_navigation.py): every
 * room and measured object, with search terms, footprints and the floor spot to route to.
 *
 * search() ranks them for free text exactly like the backend's search_pois
 * (backend/navigation/poi_index.py), so results match with or without a server. at() answers
 * "what is here?" for a clicked 3D point: the object whose footprint and height contain it
 * (via a 1 m spatial hash of footprints), else the room whose floor zone it is in.
 */
const HASH_M = 1.0;

const words = (text) => (text ?? '').toLowerCase().split(/[^a-z0-9]+/).filter(Boolean)
  .map((w) => (w.length > 3 && w.endsWith('s') && !w.endsWith('ss') ? w.slice(0, -1) : w));

/** a and b differ by at most one insertion, deletion or substitution. */
function edit1(a, b) {
  if (Math.abs(a.length - b.length) > 1) return false;
  let i = 0, j = 0, edits = 0;
  while (i < a.length && j < b.length) {
    if (a[i] !== b[j]) {
      if (++edits > 1) return false;
      if (a.length > b.length) j--;
      else if (a.length < b.length) i--;
    }
    i++; j++;
  }
  return edits + (a.length - i) + (b.length - j) <= 1;
}

function wordScore(q, ws) {
  let best = 0;
  for (const w of ws) {
    if (w === q) return 1;
    if (w.startsWith(q)) best = Math.max(best, 0.8);
    else if (q.length >= 4 && edit1(q, w)) best = Math.max(best, 0.6);
  }
  return best;
}

function inPolygon(x, z, poly) {
  let inside = false;
  for (let i = 0, j = poly.length - 1; i < poly.length; j = i++) {
    const [xi, zi] = poly[i], [xj, zj] = poly[j];
    if ((zi > z) !== (zj > z) && x < ((xj - xi) * (z - zi)) / (zj - zi) + xi) inside = !inside;
  }
  return inside;
}

/** Distance from a point to a polygon's boundary (0 inside). */
function polyDistance(x, z, poly) {
  if (inPolygon(x, z, poly)) return 0;
  let best = Infinity;
  for (let i = 0, j = poly.length - 1; i < poly.length; j = i++) {
    const [ax, az] = poly[j], [bx, bz] = poly[i];
    const dx = bx - ax, dz = bz - az, L = dx * dx + dz * dz || 1e-9;
    const t = Math.max(0, Math.min(1, ((x - ax) * dx + (z - az) * dz) / L));
    best = Math.min(best, Math.hypot(x - ax - t * dx, z - az - t * dz));
  }
  return best;
}

export class PoiIndex {
  constructor(data) {
    this.rooms = data.rooms ?? [];
    this.objects = data.objects ?? [];
    this.all = [...this.rooms, ...this.objects];
    this.byId = new Map(this.all.map((p) => [`${p.kind}:${p.id}`, p]));
    this.roomByName = new Map(this.rooms.map((r) => [r.name, r]));
    for (const p of this.all) {
      p.fields = [[3, words(p.name)], [2, (p.terms ?? []).flatMap(words)], [1, words(p.room)], [1, words(p.category)]];
    }
    // spatial hash: 1 m cells -> objects whose footprint (grown 0.4 m) touches the cell
    this.hash = new Map();
    for (const o of this.objects) {
      if (!o.footprint) continue;
      const xs = o.footprint.map((p) => p[0]), zs = o.footprint.map((p) => p[1]);
      for (let gx = Math.floor((Math.min(...xs) - 0.4) / HASH_M); gx <= Math.floor((Math.max(...xs) + 0.4) / HASH_M); gx++) {
        for (let gz = Math.floor((Math.min(...zs) - 0.4) / HASH_M); gz <= Math.floor((Math.max(...zs) + 0.4) / HASH_M); gz++) {
          const key = `${gx},${gz}`;
          if (!this.hash.has(key)) this.hash.set(key, []);
          this.hash.get(key).push(o);
        }
      }
    }
  }

  static async load(apiBase, sceneId) {
    try {
      const r = await fetch(`${apiBase}/scenes/${sceneId}/artifacts/pois.json`);
      return r.ok ? new PoiIndex(await r.json()) : null;
    } catch {
      return null;
    }
  }

  /**
   * Ranked [{score, poi}] for a query. A result matches every query word somewhere (name,
   * search terms, room or category); name matches count most and rooms win ties. With no such
   * result, those matching at least half the words come back instead ("3-seater sofa" where
   * the sofas seat four).
   */
  search(query, limit = 30) {
    const q = words(query);
    if (!q.length) return [];
    const full = [], partial = [];
    for (const p of this.all) {
      const scores = q.map((w) => Math.max(...p.fields.map(([weight, ws]) => weight * wordScore(w, ws))));
      const hit = scores.filter((s) => s > 0).length;
      const score = scores.reduce((a, b) => a + b, 0) / (3 * q.length) + (p.kind === 'room' ? 0.05 : 0);
      if (hit === q.length) full.push({ score, poi: p });
      else if (2 * hit >= q.length) partial.push({ score: (score * hit) / q.length, poi: p });
    }
    const ranked = (full.length ? full : partial).sort((a, b) => b.score - a.score);
    return ranked.slice(0, limit);
  }

  /** The object at a 3D point (footprint contains it, within its height), or null. */
  objectAt(x, y, z, reach = 0.25) {
    const cands = this.hash.get(`${Math.floor(x / HASH_M)},${Math.floor(z / HASH_M)}`) ?? [];
    let best = null, bestD = Infinity;
    for (const o of cands) {
      if (y < (o.base ?? 0) - 0.3 || y > (o.top ?? 2) + 0.3) continue;
      const d = polyDistance(x, z, o.footprint);
      // prefer the smaller of nested pieces (a vase on the table, not the table)
      const area = Math.abs(o.footprint.reduce((s, [ax, az], i, f) => {
        const [bx, bz] = f[(i + 1) % f.length];
        return s + ax * bz - bx * az;
      }, 0)) / 2;
      const rank = d + Math.min(area, 6) * 0.02;
      if (d <= reach && rank < bestD) { bestD = rank; best = o; }
    }
    return best;
  }

  room(name) { return this.roomByName.get(name) ?? null; }

  get(kind, id) { return this.byId.get(`${kind}:${id}`) ?? null; }
}
