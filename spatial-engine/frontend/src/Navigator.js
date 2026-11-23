import * as THREE from 'three';

const EYE_HEIGHT = 1.5;
const WALK_SPEED = 1.3;      // m/s for "Walk me there" (a calm indoor pace)
const ETA_SPEED = 1.2;       // m/s for the time estimate
const OFF_ROUTE_M = 1.5;     // further than this from the route: plan again from here
const ARRIVE_M = 0.9;
const RIBBON_W = 0.42;
const CHEVRON_M = 0.55;      // one arrow every 55 cm along the route

/** A white chevron on transparent, pointing along +v, for the route ribbon. */
function chevronTexture() {
  const c = document.createElement('canvas');
  c.width = 64; c.height = 64;
  const g = c.getContext('2d');
  g.strokeStyle = '#ffffff';
  g.lineWidth = 11;
  g.lineCap = 'round';
  g.lineJoin = 'round';
  g.beginPath();
  g.moveTo(14, 22); g.lineTo(32, 42); g.lineTo(50, 22);
  g.stroke();
  const t = new THREE.CanvasTexture(c);
  t.wrapS = t.wrapT = THREE.RepeatWrapping;
  t.anisotropy = 4;
  return t;
}

/**
 * Turn-by-turn navigation to a point of interest, like a game's quest marker:
 * the route as an animated arrow strip on the floor, a light beacon at the destination, a
 * panel with distance, time and the next instruction, and a compass arrow pointing the way.
 *
 * You can walk yourself (WASD or the phone stick) and the guidance follows, planning again if
 * you leave the route; "Walk me there" walks the route for you in first person; "Jump there"
 * glides straight to the destination. Routes come from the floor grid (GridPlanner), the same
 * one the backend uses, so they stay on the floor and go around walls and furniture.
 */
export class Navigator {
  constructor(viewer, hud) {
    this.viewer = viewer;
    this.hud = hud;
    this.route = null;        // { pts: [[x, z]], cum: [m], total }
    this.dest = null;         // { name, sub, x, z, look: Vector3 }
    this.mode = 'idle';       // idle | guiding | auto | arrived
    this.group = new THREE.Group();
    this.group.renderOrder = 20;
    viewer.threeScene.add(this.group);
    this.tex = chevronTexture();
    this.$ = (id) => document.getElementById(id);
    this._lastInside = null;
    this._replanAt = 0;
    this._uiAt = 0;
    this._dom = new Map();  // last value written per element and property (see _set)
    this._run = 0;          // bumped per destination and on end: a stale glide stops itself
    this.onChange = () => {};

    this.$('nav-end').onclick = () => this.end();
    this.$('nav-walk').onclick = () => (this.mode === 'auto' ? this.pause() : this.autoWalk());
    this.$('nav-jump').onclick = () => this.jump();
    viewer.frameHooks.push((dt) => this.update(dt));
  }

  get active() { return this.mode !== 'idle'; }

  /** Write a DOM property only when it changes: a still view causes no style or layout work. */
  _set(id, prop, value) {
    const k = `${id}.${prop}`;
    if (this._dom.get(k) === value) return;
    this._dom.set(k, value);
    const el = this.$(id);
    if (prop === 'text') el.textContent = value;
    else if (prop === 'hidden') el.classList.toggle('hidden', value);
    else el.style[prop] = value;
  }

  /** Where "you" are on the floor: the camera when it is inside the house, else where it last was. */
  origin() {
    const v = this.viewer, c = v.camera.position;
    if (c.y < 3 && this.hud.statusAt(c.x, c.z) !== 0) return [c.x, c.z];
    if (this._lastInside) return this._lastInside;
    const vp = v.viewpoints?.[v.sceneInfo?.start_view ?? Math.floor((v.viewpoints?.length ?? 0) / 2)];
    return vp ? [vp.pos.x, vp.pos.z] : [c.x, c.z];
  }

  _plan(from, to) {
    const v = this.viewer;
    const r = v.gridPlanner?.plan([from[0], EYE_HEIGHT, from[1]], [to[0], 0, to[1]]);
    return r ? r.waypoints_3d.map(([x, , z]) => [x, z]) : null;
  }

  /**
   * Start guidance to a POI (from pois.json) or any {name, x, z}. Returns false when no route
   * exists. opts.auto walks it straight away (a double-click on the floor).
   */
  routeTo(target, opts = {}) {
    this._run++;
    const goal = target.goal ?? [target.x, target.z];
    if (!goal) return false;
    const pts = this._plan(this.origin(), goal);
    if (!pts) {
      this._toast(`No walkable route to ${target.name}`);
      return false;
    }
    const c = target.center;
    this.dest = {
      name: target.name,
      sub: target.kind === 'room' ? 'Room' : target.room ?? '',
      x: goal[0], z: goal[1], poi: target.kind ? target : null,
      // look at the object itself on arrival; for a room, keep looking along the last leg
      look: c && target.kind === 'object' ? new THREE.Vector3(c[0], Math.min(c[1], 1.4), c[2]) : null,
    };
    this._setRoute(pts);
    this.mode = 'guiding';
    this.$('nav-panel').classList.remove('hidden', 'arrived');
    document.body.classList.add('navigating');
    this._updateUi(true);
    this.onChange(this.dest);
    if (opts.auto) this.autoWalk();
    else this._faceRoute();
    return true;
  }

  /** Route to a clicked floor point, named after its room. */
  routeToPoint(p, opts = {}) {
    const room = this.hud.roomAt(p.x, p.z);
    return this.routeTo({ name: room ? `Spot in ${room}` : 'Selected spot', x: p.x, z: p.z }, opts);
  }

  _setRoute(pts) {
    const cum = [0];
    for (let i = 1; i < pts.length; i++) cum.push(cum[i - 1] + Math.hypot(pts[i][0] - pts[i - 1][0], pts[i][1] - pts[i - 1][1]));
    this.route = { pts, cum, total: cum[cum.length - 1] };
    this.hud.route = pts.map(([x, z]) => [x, 0, z]);
    this.hud.goal = { x: this.dest.x, z: this.dest.z };
    this._buildMeshes();
    this.viewer.invalidate();
  }

  _clearMeshes() {
    for (const m of [...this.group.children]) {
      this.group.remove(m);
      m.geometry?.dispose();
      m.material?.dispose();
    }
  }

  /** Floor ribbon (rounded at the corners) with scrolling chevrons, and the destination beacon. */
  _buildMeshes() {
    this._clearMeshes();
    const { pts } = this.route;
    // sample a smooth curve through the corners every 10 cm
    const curvePts = pts.map(([x, z]) => new THREE.Vector3(x, 0.05, z));
    if (curvePts.length === 1) curvePts.push(curvePts[0].clone().add(new THREE.Vector3(0.01, 0, 0)));
    const curve = new THREE.CatmullRomCurve3(curvePts, false, 'centripetal', 0.2);
    const n = Math.max(2, Math.ceil(curve.getLength() / 0.1));
    const samples = curve.getSpacedPoints(n);
    const pos = [], uv = [], idx = [];
    let along = 0;
    for (let i = 0; i < samples.length; i++) {
      const p = samples[i], q = samples[Math.min(i + 1, samples.length - 1)], o = samples[Math.max(i - 1, 0)];
      const d = new THREE.Vector3().subVectors(q, o).setY(0).normalize();
      const side = new THREE.Vector3(-d.z, 0, d.x).multiplyScalar(RIBBON_W / 2);
      if (i) along += p.distanceTo(samples[i - 1]);
      pos.push(p.x - side.x, p.y, p.z - side.z, p.x + side.x, p.y, p.z + side.z);
      uv.push(0, -along / CHEVRON_M, 1, -along / CHEVRON_M);
      if (i) { const a = 2 * (i - 1); idx.push(a, a + 1, a + 2, a + 1, a + 3, a + 2); }
    }
    const geo = new THREE.BufferGeometry();
    geo.setAttribute('position', new THREE.Float32BufferAttribute(pos, 3));
    geo.setAttribute('uv', new THREE.Float32BufferAttribute(uv, 2));
    geo.setIndex(idx);
    const glow = new THREE.Mesh(geo, new THREE.MeshBasicMaterial({
      color: 0x2563eb, transparent: true, opacity: 0.55, depthTest: false, depthWrite: false, side: THREE.DoubleSide }));
    const arrows = new THREE.Mesh(geo.clone(), new THREE.MeshBasicMaterial({
      map: this.tex, color: 0xffffff, transparent: true, opacity: 0.95, depthTest: false, depthWrite: false, side: THREE.DoubleSide }));
    glow.renderOrder = 20; arrows.renderOrder = 21;
    this.arrowMat = arrows.material;
    this.group.add(glow, arrows);

    // beacon: a soft light pillar and a floor ring at the destination
    const g = new THREE.Vector3(this.dest.x, 0, this.dest.z);
    const pillar = new THREE.Mesh(new THREE.CylinderGeometry(0.16, 0.24, 2.6, 24, 1, true), new THREE.ShaderMaterial({
      transparent: true, depthTest: false, depthWrite: false, side: THREE.DoubleSide,
      uniforms: { color: { value: new THREE.Color(0xf59e0b) } },
      vertexShader: 'varying float h; void main(){ h = position.y / 2.6 + 0.5; gl_Position = projectionMatrix * modelViewMatrix * vec4(position, 1.0); }',
      fragmentShader: 'uniform vec3 color; varying float h; void main(){ gl_FragColor = vec4(color, 0.55 * (1.0 - h) * (1.0 - h)); }',
    }));
    pillar.position.copy(g).setY(1.3);
    const ring = new THREE.Mesh(new THREE.RingGeometry(0.3, 0.42, 40), new THREE.MeshBasicMaterial({
      color: 0xf59e0b, transparent: true, opacity: 0.9, depthTest: false, depthWrite: false, side: THREE.DoubleSide }));
    ring.rotation.x = -Math.PI / 2;
    ring.position.copy(g).setY(0.06);
    pillar.renderOrder = ring.renderOrder = 22;
    this.ring = ring;
    this.group.add(pillar, ring);
  }

  /** Where along the route the camera is: arc length, distance off the route, segment. */
  _progress() {
    const { pts, cum } = this.route;
    const c = this.viewer.camera.position;
    let best = { s: 0, off: Infinity, seg: 0 };
    for (let i = 1; i < pts.length; i++) {
      const [ax, az] = pts[i - 1], [bx, bz] = pts[i];
      const dx = bx - ax, dz = bz - az, L = dx * dx + dz * dz || 1e-9;
      const t = Math.max(0, Math.min(1, ((c.x - ax) * dx + (c.z - az) * dz) / L));
      const off = Math.hypot(c.x - ax - t * dx, c.z - az - t * dz);
      if (off < best.off) best = { s: cum[i - 1] + t * Math.sqrt(L), off, seg: i - 1 };
    }
    if (pts.length === 1) best = { s: 0, off: Math.hypot(c.x - pts[0][0], c.z - pts[0][1]), seg: 0 };
    return best;
  }

  _pointAt(s) {
    const { pts, cum } = this.route;
    if (s <= 0) return pts[0];
    for (let i = 1; i < pts.length; i++) {
      if (s <= cum[i]) {
        const t = (s - cum[i - 1]) / Math.max(1e-9, cum[i] - cum[i - 1]);
        return [pts[i - 1][0] + (pts[i][0] - pts[i - 1][0]) * t, pts[i - 1][1] + (pts[i][1] - pts[i - 1][1]) * t];
      }
    }
    return pts[pts.length - 1];
  }

  /** The next instruction from arc length s: [text, icon angle in degrees]. */
  _instruction(s) {
    const { pts, cum, total } = this.route;
    const left = total - s;
    for (let i = 1; i < pts.length - 1; i++) {
      if (cum[i] <= s + 0.2) continue;
      const a = [pts[i][0] - pts[i - 1][0], pts[i][1] - pts[i - 1][1]];
      const b = [pts[i + 1][0] - pts[i][0], pts[i + 1][1] - pts[i][1]];
      const la = Math.hypot(...a) || 1, lb = Math.hypot(...b) || 1;
      const cos = (a[0] * b[0] + a[1] * b[1]) / (la * lb);
      const right = (b[0] * -a[1] + b[1] * a[0]) > 0;  // b against a's right-hand side
      const deg = (Math.acos(Math.max(-1, Math.min(1, cos))) * 180) / Math.PI;
      if (deg < 25) continue;  // a slight bend: keep going straight
      const d = cum[i] - s, side = right ? 'right' : 'left';
      const verb = deg > 150 ? 'Turn around' : deg > 60 ? `Turn ${side}` : `Bear ${side}`;
      const icon = deg > 150 ? 180 : (right ? 1 : -1) * (deg > 60 ? 90 : 45);
      return [d < 1 ? verb : `In ${d.toFixed(0)} m, ${verb.toLowerCase()}`, icon];
    }
    return [left < 2.5 ? `${this.dest.name} is just ahead` : `Go straight ${left.toFixed(0)} m to ${this.dest.name}`, 0];
  }

  update(dt) {
    const v = this.viewer, c = v.camera.position;
    if (c.y < 3 && this.hud.statusAt(c.x, c.z) !== 0) this._lastInside = [c.x, c.z];
    if (!this.route) return;
    if (this.arrowMat) this.arrowMat.map.offset.y -= dt * 0.9;  // chevrons flow towards the goal
    if (this.ring) this.ring.scale.setScalar(1 + 0.15 * Math.sin(performance.now() / 300));

    if (this.mode === 'auto') this._stepAuto(dt);
    const p = this._progress();
    const now = performance.now();
    const inside = c.y < 3;
    if (this.mode === 'guiding' && inside && p.off > OFF_ROUTE_M && now > this._replanAt) {
      this._replanAt = now + 1200;
      const pts = this._plan([c.x, c.z], [this.dest.x, this.dest.z]);
      if (pts) this._setRoute(pts);
    }
    if ((this.mode === 'guiding' || this.mode === 'auto') && inside && this.route.total - p.s < ARRIVE_M && p.off < 1.2) this._arrive();
    if (now > this._uiAt) { this._uiAt = now + 200; this._updateUi(); }
    this._placeLabel();
  }

  _updateUi(force = false) {
    if (!this.route || (!force && this.mode === 'arrived')) return;
    const p = this._progress();
    const left = Math.max(0, this.route.total - p.s);
    this._set('nav-dest', 'text', this.dest.name);
    const secs = Math.round(left / ETA_SPEED);
    const eta = secs < 60 ? `${secs} s` : `${Math.round(secs / 60)} min`;
    this._set('nav-meta', 'text', [this.dest.sub, `${left.toFixed(1)} m`, eta].filter(Boolean).join(' · '));
    const [text, icon] = this._instruction(p.s);
    this._set('nav-step-text', 'text', text);
    this._set('nav-step-icon', 'transform', `rotate(${icon}deg)`);
    this._set('nav-walk', 'text', this.mode === 'auto' ? 'Pause' : 'Walk me there');
    // compass: the way to go, relative to where the camera looks (inside only)
    const cam = this.viewer.camera, c = cam.position;
    const show = c.y < 3 && this.mode !== 'arrived';
    this._set('nav-arrow', 'hidden', !show);
    if (show) {
      const ahead = this._pointAt(Math.min(this.route.total, p.s + 1.5));
      const f = new THREE.Vector3();
      cam.getWorldDirection(f);
      const fx = f.x, fz = f.z, fl = Math.hypot(fx, fz) || 1;
      const tx = ahead[0] - c.x, tz = ahead[1] - c.z;
      const ang = Math.atan2((tx * -fz + tz * fx) / fl, (tx * fx + tz * fz) / fl);
      this._set('nav-arrow', 'transform', `translateX(-50%) rotate(${ang.toFixed(2)}rad)`);
    }
  }

  /** The destination's name floats above its beacon. */
  _placeLabel() {
    if (!this.dest || !this.route) { this._set('nav-label', 'hidden', true); return; }
    this._set('nav-label', 'text', this.dest.name);
    const p = new THREE.Vector3(this.dest.x, 2.75, this.dest.z).project(this.viewer.camera);
    const vis = p.z < 1 && Math.abs(p.x) < 1.1 && Math.abs(p.y) < 1.1;
    this._set('nav-label', 'hidden', !vis);
    if (vis) {
      this._set('nav-label', 'left', `${Math.round((p.x * 0.5 + 0.5) * window.innerWidth)}px`);
      this._set('nav-label', 'top', `${Math.round((-p.y * 0.5 + 0.5) * window.innerHeight)}px`);
    }
  }

  /** Turn smoothly (in place) to look along the start of the route: the way to go. */
  _faceRoute() {
    const v = this.viewer, c = v.camera.position;
    if (c.y > 3 || v.roam.walking || !this.route) return;
    const a = this._pointAt(Math.min(this.route.total, 1.5));
    const dir = new THREE.Vector3(a[0] - c.x, 0, a[1] - c.z);
    if (dir.lengthSq() < 0.01) return;
    dir.normalize();
    if (!v.inside) v.setInside(true);
    const from = v.controls.target.clone().sub(c).setY(0).normalize();
    const t0 = performance.now(), dur = 700;
    const step = () => {
      const t = Math.min(1, (performance.now() - t0) / dur), e = t * t * (3 - 2 * t);
      const d = from.clone().lerp(dir, e).normalize();
      v.controls.target.copy(v.camera.position).addScaledVector(d, 0.05);
      v.invalidate(2);
      if (t < 1 && this.mode === 'guiding') requestAnimationFrame(step);
    };
    step();
  }

  autoWalk() {
    if (!this.route) return;
    const v = this.viewer;
    if (v.roam.planView) v.roam.togglePlan();
    if (v.roam.walking && !v.roam.touch) v.roam.stopWalk();
    const p = this._progress();
    if (p.off > 1.2 || v.camera.position.y > 3) {  // start from the route's beginning (the "you" spot)
      const [x, z] = this.route.pts[0];
      v.camera.position.set(x, EYE_HEIGHT, z);
      this._autoS = 0;
    } else {
      this._autoS = p.s;
    }
    if (!v.inside) v.setInside(true);
    v.controls.autoRotate = false;
    this.mode = 'auto';
    this._updateUi(true);
  }

  pause() {
    if (this.mode === 'auto') this.mode = 'guiding';
    this._updateUi(true);
  }

  _stepAuto(dt) {
    const v = this.viewer;
    this._autoS = Math.min(this.route.total, this._autoS + WALK_SPEED * Math.min(dt, 0.1));
    const [x, z] = this._pointAt(this._autoS);
    v.camera.position.set(x, EYE_HEIGHT, z);
    // look ahead along the route; over the last metres, turn towards the object itself
    const ahead = this._pointAt(Math.min(this.route.total, this._autoS + 1.6));
    let want = new THREE.Vector3(ahead[0] - x, 0, ahead[1] - z);
    const left = this.route.total - this._autoS;
    if (this.dest.look && left < 2.0) {
      const toObj = new THREE.Vector3(this.dest.look.x - x, 0, this.dest.look.z - z);
      if (toObj.lengthSq() > 0.01) want = want.lengthSq() > 1e-4 ? want.normalize().lerp(toObj.normalize(), 1 - left / 2) : toObj;
    }
    if (want.lengthSq() > 1e-6) {
      want.normalize();
      const cur = v.controls.target.clone().sub(v.camera.position).setY(0);
      if (cur.lengthSq() < 1e-8) cur.copy(want);
      cur.normalize().lerp(want, Math.min(1, dt * 4)).normalize();  // ease the turn
      v.controls.target.copy(v.camera.position).addScaledVector(cur, 0.05);
    }
    v.invalidate(2);
    if (left <= 0.01) this._arrive();
  }

  /** Glide straight to the destination (a quick transition instead of walking). */
  jump() {
    if (!this.dest) return;
    const v = this.viewer;
    if (v.roam.planView) v.roam.togglePlan();
    if (v.roam.walking && !v.roam.touch) v.roam.stopWalk();
    this.mode = 'guiding';
    const to = new THREE.Vector3(this.dest.x, EYE_HEIGHT, this.dest.z);
    const lookAt = this.dest.look ?? (() => {
      const pts = this.route.pts, n = pts.length;
      const a = pts[Math.max(0, n - 2)], b = pts[n - 1];
      return new THREE.Vector3(b[0] + (b[0] - a[0]), EYE_HEIGHT, b[1] + (b[1] - a[1]));
    })();
    const dirTo = lookAt.clone().sub(to).setY(0);
    if (dirTo.lengthSq() < 1e-6) dirTo.set(0, 0, -1);
    dirTo.normalize();
    const from = v.camera.position.clone();
    const fromDir = v.controls.target.clone().sub(from).setY(0);
    if (fromDir.lengthSq() < 1e-8) fromDir.copy(dirTo);
    fromDir.normalize();
    if (!v.inside) v.setInside(true);
    const t0 = performance.now(), dur = 1100, run = this._run;
    const step = () => {
      if (run !== this._run) return;  // ended, or another destination picked, mid-glide
      const t = Math.min(1, (performance.now() - t0) / dur), e = t < 0.5 ? 2 * t * t : 1 - (-2 * t + 2) ** 2 / 2;
      v.camera.position.lerpVectors(from, to, e);
      v.camera.position.y += Math.sin(Math.PI * e) * 0.6;  // a small hop over the furniture
      const d = fromDir.clone().lerp(dirTo, e).normalize();
      v.controls.target.copy(v.camera.position).addScaledVector(d, 0.05);
      v.invalidate(2);
      if (t < 1) requestAnimationFrame(step);
      else this._arrive();
    };
    step();
  }

  _arrive() {
    if (this.mode === 'arrived' || !this.dest) return;
    this.mode = 'arrived';
    this._dom.clear();
    this.$('nav-panel').classList.add('arrived');
    this.$('nav-step-text').textContent = `You have arrived at ${this.dest.name}`;
    this.$('nav-step-icon').style.transform = '';
    this.$('nav-meta').textContent = [this.dest.sub, 'arrived'].filter(Boolean).join(' · ');
    this.$('nav-arrow').classList.add('hidden');
    this.viewer.invalidate();
  }

  end() {
    this._run++;  // stops a glide in progress
    this.mode = 'idle';
    this._dom.clear();
    this.route = null;
    this.dest = null;
    this._clearMeshes();
    this.arrowMat = this.ring = null;
    this.hud.route = [];
    this.hud.goal = null;
    this.$('nav-panel').classList.add('hidden');
    this.$('nav-arrow').classList.add('hidden');
    this.$('nav-label').classList.add('hidden');
    document.body.classList.remove('navigating');
    this.onChange(null);
    this.viewer.invalidate();
  }

  _toast(text) {
    const t = this.$('toast');
    t.textContent = text;
    t.style.display = 'block';
    clearTimeout(this._toastT);
    this._toastT = setTimeout(() => { t.style.display = 'none'; }, 2600);
  }
}
