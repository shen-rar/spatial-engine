import * as THREE from 'three';

const TAG_HEIGHT = 2.3;      // room name tags float at this height over the room's centre
const TAG_FAR_M = 22;        // further away than this (inside): no tag
const OCCLUDE_EVERY_MS = 250;

/**
 * Points of interest in the 3D view: every room's name floats over it, and clicking anywhere
 * reveals what is there. In the photoreal model a click (not a drag) finds the 3D point under
 * the cursor on the collision mesh, then the object whose footprint holds it (PoiIndex.objectAt)
 * or else the room whose floor zone it is in, and opens a small card with its name, room and
 * the way there. Hovering shows the name as a tip. In the blueprint, pieces are the inspector's
 * (ObjectInspector); a click on bare floor names the room.
 */
export class PoiLayer {
  constructor(viewer, hud, index, navigator, opts = {}) {
    this.viewer = viewer;
    this.hud = hud;
    this.index = index;
    this.nav = navigator;
    this.apiBase = opts.apiBase ?? '';
    this.inspector = opts.inspector ?? null;   // blueprint scenes
    this.blueprint = !!opts.inspector;
    this.ray = new THREE.Raycaster();
    this.ray.firstHitOnly = true;
    this.$ = (id) => document.getElementById(id);
    this.highlight = new THREE.Group();
    viewer.threeScene.add(this.highlight);
    this.showTags = true;

    this._buildTags();
    const canvas = viewer.renderer.domElement;
    let down = null;
    canvas.addEventListener('pointerdown', (e) => { down = { x: e.clientX, y: e.clientY, t: performance.now() }; });
    let tapTimer = null;
    canvas.addEventListener('pointerup', (e) => {
      if (!down || Math.hypot(e.clientX - down.x, e.clientY - down.y) > 6 || performance.now() - down.t > 450) return;
      if (this._busy()) return;
      if (e.pointerType !== 'touch') { this._click(e); return; }
      // a tap waits a moment: a second tap makes it a double tap (walk there), not a card
      if (tapTimer) { clearTimeout(tapTimer); tapTimer = null; return; }
      const at = { clientX: e.clientX, clientY: e.clientY };
      tapTimer = setTimeout(() => { tapTimer = null; if (!this._busy()) this._click(at); }, 320);
    });
    let hoverAt = 0;
    canvas.addEventListener('pointermove', (e) => {
      if (e.buttons || e.pointerType === 'touch' || this.blueprint || this._busy()) return;
      const now = performance.now();
      if (now < hoverAt) return;
      hoverAt = now + 90;
      this._hover(e);
    });
    canvas.addEventListener('pointerleave', () => this._tip(null));
    window.addEventListener('keydown', (e) => { if (e.key === 'Escape') this.closePopup(); });
    this.$('pop-close').onclick = () => this.closePopup();
    viewer.frameHooks.push(() => this._placeTags());
  }

  _busy() {
    const v = this.viewer;
    return v.roam.walking || v.roam.measuring || v.sandbox?.active || this.nav.mode === 'auto';
  }

  // ---- room name tags

  _buildTags() {
    const box = this.$('room-tags');
    box.replaceChildren();
    this.tags = this.index.rooms.map((r) => {
      const el = document.createElement('button');
      el.type = 'button';
      el.className = 'room-tag';
      el.textContent = r.name;
      el.onclick = () => this.openPopup(r);
      box.appendChild(el);
      return { room: r, el, pos: new THREE.Vector3(r.center[0], TAG_HEIGHT, r.center[2]), hidden: false, at: 0 };
    });
  }

  setTagsVisible(on) {
    this.showTags = on;
    this._viewKey = null;  // place them afresh when shown again
    this.$('room-tags').classList.toggle('hidden', !on);
  }

  _placeTags() {
    if (!this.showTags || !this.tags.length) return;
    const v = this.viewer, cam = v.camera;
    const now = performance.now();
    const W = window.innerWidth, H = window.innerHeight;
    // only when the view changed (or a wall check is due): a still view writes nothing
    const key = `${cam.matrixWorld.elements.join()},${cam.projectionMatrix.elements[0]},${W},${H}`;
    if (key === this._viewKey && now < this._recheckAt) return;
    this._viewKey = key;
    this._recheckAt = now + OCCLUDE_EVERY_MS;
    const high = cam.position.y > 3.2;  // overview: every room, no walls in the way
    for (const t of this.tags) {
      const p = t.pos.clone();
      if (high) p.y = 0.4;
      const dist = cam.position.distanceTo(p);
      p.project(cam);
      let vis = p.z < 1 && Math.abs(p.x) < 1.05 && Math.abs(p.y) < 1.05 && (high || dist < TAG_FAR_M);
      // inside: hide tags behind walls (a ray to the tag hits the collision mesh first)
      if (vis && !high && v.collisionMesh && now > t.at) {
        t.at = now + OCCLUDE_EVERY_MS;
        const to = t.pos.clone().sub(cam.position);
        this.ray.set(cam.position, to.clone().normalize());
        this.ray.far = to.length() - 0.6;
        t.blocked = this.ray.far > 0 && this.ray.intersectObject(v.collisionMesh, true).length > 0;
        this.ray.far = Infinity;
      }
      if (!high && t.blocked) vis = false;
      if (vis !== t.vis) { t.el.classList.toggle('hidden', !vis); t.vis = vis; }
      if (vis) {
        const tf = `translate(${Math.round((p.x * 0.5 + 0.5) * W)}px, ${Math.round((-p.y * 0.5 + 0.5) * H)}px) translate(-50%, -50%)`;
        const op = high ? '1' : Math.max(0.35, Math.min(1, 1.4 - dist / TAG_FAR_M)).toFixed(2);
        if (tf !== t.tf) { t.el.style.transform = tf; t.tf = tf; }
        if (op !== t.op) { t.el.style.opacity = op; t.op = op; }
      }
    }
  }

  // ---- what is here?

  /** The POI at a pointer position: {poi, point} (object first, else room) or null. */
  pick(e) {
    const v = this.viewer;
    const rect = v.renderer.domElement.getBoundingClientRect();
    const m = new THREE.Vector2(((e.clientX - rect.left) / rect.width) * 2 - 1, -((e.clientY - rect.top) / rect.height) * 2 + 1);
    this.ray.setFromCamera(m, v.camera);
    let point = null;
    if (!this.blueprint && v.collisionMesh) {
      const hits = this.ray.intersectObject(v.collisionMesh, true);
      if (hits.length) point = hits[0].point;
    }
    if (!point) {  // blueprint, or nothing hit: the floor plane
      const p = new THREE.Vector3();
      if (this.ray.ray.intersectPlane(new THREE.Plane(new THREE.Vector3(0, 1, 0), 0), p)) point = p;
    }
    if (!point) return null;
    const obj = this.blueprint ? null : this.index.objectAt(point.x, point.y, point.z);
    if (obj) return { poi: obj, point };
    const name = this.hud.roomAt(point.x, point.z);
    const room = name ? this.index.room(name) : null;
    return room ? { poi: room, point } : null;
  }

  _hover(e) {
    const hit = this.pick(e);
    this._tip(hit ? hit.poi : null, e);
    this.viewer.renderer.domElement.style.cursor = hit?.poi.kind === 'object' ? 'pointer' : '';
  }

  _tip(poi, e) {
    const tip = this.$('obj-tip');
    if (!poi || this.popup) { tip.classList.add('hidden'); return; }
    tip.textContent = poi.kind === 'object' && poi.room ? `${poi.name} · ${poi.room}` : poi.name;
    tip.style.left = `${e.clientX + 14}px`;
    tip.style.top = `${e.clientY + 14}px`;
    tip.classList.remove('hidden');
  }

  _click(e) {
    if (this.blueprint && this.inspector?._pick(e)) return;  // a piece: the inspector's card
    const hit = this.pick(e);
    if (!hit) { this.closePopup(); return; }
    this.openPopup(hit.poi, { x: e.clientX, y: e.clientY });
  }

  // ---- the POI card

  /** Show a POI's name, room and size, with Directions and Jump; at a screen spot or its own. */
  openPopup(poi, at = null) {
    this.popup = poi;
    this._tip(null);
    const pop = this.$('poi-pop');
    this.$('pop-name').textContent = poi.name;
    let meta;
    if (poi.kind === 'room') {
      meta = `Room · ${poi.area_m2} m² · ${poi.objects.length} item${poi.objects.length === 1 ? '' : 's'}`;
    } else {
      const kind = (poi.type ?? 'object').replace(/_/g, ' ');
      const w = poi.dims?.width;
      meta = [poi.room, kind[0].toUpperCase() + kind.slice(1) + (poi.seats ? ` · ${poi.seats}-seater` : ''),
        w ? `${w.toFixed(2)} m wide` : ''].filter(Boolean).join(' · ');
    }
    this.$('pop-meta').textContent = meta;
    const img = this.$('pop-img');
    img.hidden = !poi.photo;
    if (poi.photo) img.src = `${this.apiBase}/scenes/${poi.photo}`;
    this.$('pop-go').onclick = () => { this.closePopup(); this.select(poi); };
    this.$('pop-jump').onclick = () => { this.closePopup(); if (this.select(poi)) this.nav.jump(); };
    this.$('pop-jump').hidden = this.blueprint;
    pop.classList.remove('hidden');
    if (!at) {  // over the POI itself
      const p = new THREE.Vector3(poi.center[0], poi.kind === 'room' ? 1.6 : poi.center[1], poi.center[2]).project(this.viewer.camera);
      at = p.z < 1 ? { x: (p.x * 0.5 + 0.5) * window.innerWidth, y: (-p.y * 0.5 + 0.5) * window.innerHeight }
        : { x: window.innerWidth / 2, y: window.innerHeight / 2 };
    }
    const r = pop.getBoundingClientRect();
    pop.style.left = `${Math.max(8, Math.min(window.innerWidth - r.width - 8, at.x + 12))}px`;
    pop.style.top = `${Math.max(8, Math.min(window.innerHeight - r.height - 8, at.y + 12))}px`;
    this._outline(poi);
  }

  closePopup() {
    if (!this.popup) return;
    this.popup = null;
    this.$('poi-pop').classList.add('hidden');
    if (!this.nav.active) this._outline(null);
  }

  /** Route to a POI (search result, click card, list row): outline it and start guidance. */
  select(poi) {
    this._outline(poi);
    if (this.blueprint && poi.kind === 'object') {
      const o = this.inspector?.objects.find((x) => x.info.id === poi.id);
      if (o && this.inspector.selected !== o) this.inspector.select(o);
    }
    return this.nav.routeTo(poi);
  }

  /** A glowing outline around an object (its footprint, base to top). */
  _outline(poi) {
    for (const c of [...this.highlight.children]) { this.highlight.remove(c); c.geometry.dispose(); c.material.dispose(); }
    if (poi?.kind === 'object' && poi.footprint && !this.blueprint) {
      const fp = poi.footprint, lo = poi.base ?? 0, hi = Math.max(lo + 0.05, poi.top ?? 1);
      const pos = [];
      fp.forEach(([x, z], i) => {
        const [x2, z2] = fp[(i + 1) % fp.length];
        pos.push(x, lo, z, x2, lo, z2, x, hi, z, x2, hi, z2, x, lo, z, x, hi, z);
      });
      const geo = new THREE.BufferGeometry();
      geo.setAttribute('position', new THREE.Float32BufferAttribute(pos, 3));
      const lines = new THREE.LineSegments(geo, new THREE.LineBasicMaterial({ color: 0x7ff3ff, transparent: true, depthTest: false }));
      lines.renderOrder = 23;
      this.highlight.add(lines);
    }
    this.viewer.invalidate();
  }
}
