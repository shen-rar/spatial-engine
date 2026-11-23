/**
 * "Find in scene": one search box for rooms and objects, in both the photoreal model and the
 * blueprint. Empty, it lists the house: rooms first, then every object under its room. Typing
 * ranks matches as you type (PoiIndex.search: names, synonyms, categories, rooms, seat counts;
 * one typo forgiven). Arrow keys move through the results, Enter picks; picking a result routes
 * to it at once (PoiLayer.select -> Navigator.routeTo).
 */
export class SearchPanel {
  constructor(index, layer) {
    this.index = index;
    this.layer = layer;
    this.$ = (id) => document.getElementById(id);
    this.input = this.$('search-input');
    this.body = this.$('obj-list-items');
    this.count = this.$('obj-count');
    this.rows = [];
    this.cursor = -1;
    // layouts can keep their own wording (data-own-placeholder)
    if (!('ownPlaceholder' in this.input.dataset)) this.input.placeholder = 'Search rooms and objects, e.g. kitchen, 3-seater sofa';
    this.input.addEventListener('input', () => this.render());
    this.input.addEventListener('keydown', (e) => this._key(e));
    this.$('search-btn').onclick = () => this._pick(this.cursor >= 0 ? this.cursor : 0);
    this.$('obj-list').hidden = false;
    const hint = document.querySelector('.obj-list-head span:last-child');
    if (hint) hint.textContent = 'Click to go';
    this.render();
  }

  _key(e) {
    if (e.key === 'ArrowDown' || e.key === 'ArrowUp') {
      e.preventDefault();
      if (!this.rows.length) return;
      const d = e.key === 'ArrowDown' ? 1 : -1;
      this._mark((this.cursor + d + this.rows.length) % this.rows.length);
    } else if (e.key === 'Enter') {
      this._pick(this.cursor >= 0 ? this.cursor : 0);
    } else if (e.key === 'Escape') {
      this.input.value = '';
      this.render();
      this.input.blur();
    }
  }

  _mark(i) {
    this.cursor = i;
    this.rows.forEach((r, k) => r.el.classList.toggle('on', k === i));
    this.rows[i]?.el.scrollIntoView({ block: 'nearest' });
  }

  _pick(i) {
    const r = this.rows[i];
    if (!r) return;
    this._mark(i);
    this.input.blur();
    // phones: the list sheet makes way for the guidance
    document.body.classList.remove('find-open');
    this.$('btn-find')?.classList.remove('on');
    this.layer.select(r.poi);
  }

  _row(poi, meta) {
    const el = document.createElement('button');
    el.type = 'button';
    el.className = `obj-row${poi.kind === 'room' ? ' room' : ''}`;
    el.innerHTML = '<span class="n"></span><span class="m"></span>';
    el.querySelector('.n').textContent = poi.name;
    el.querySelector('.m').textContent = meta;
    const i = this.rows.length;
    el.onclick = () => this._pick(i);
    this.rows.push({ poi, el });
    return el;
  }

  _objectMeta(o, withRoom) {
    const kind = (o.type ?? 'object').replace(/_/g, ' ');
    const label = o.seats ? `${o.seats}-seater ${kind}` : kind;
    return [withRoom ? o.room : null, label[0].toUpperCase() + label.slice(1)].filter(Boolean).join(' · ');
  }

  render() {
    const q = this.input.value.trim();
    this.rows = [];
    this.cursor = -1;
    const out = [];
    const head = (text) => {
      const h = document.createElement('div');
      h.className = 'obj-group';
      h.textContent = text;
      out.push(h);
    };
    if (!q) {
      head('Rooms');
      for (const r of this.index.rooms) out.push(this._row(r, `${r.area_m2} m² · ${r.objects.length} items`));
      for (const r of this.index.rooms) {
        const items = this.index.objects.filter((o) => o.room === r.name).sort((a, b) => a.name.localeCompare(b.name));
        if (!items.length) continue;
        head(r.name);
        for (const o of items) out.push(this._row(o, this._objectMeta(o, false)));
      }
      const loose = this.index.objects.filter((o) => !o.room);
      if (loose.length) {
        head('Elsewhere');
        for (const o of loose) out.push(this._row(o, this._objectMeta(o, false)));
      }
      this.count.textContent = `${this.index.rooms.length} rooms · ${this.index.objects.length} objects`;
    } else {
      const hits = this.index.search(q);
      if (hits.length) head('Best matches');
      for (const { poi } of hits) out.push(this._row(poi, poi.kind === 'room' ? `Room · ${poi.area_m2} m²` : this._objectMeta(poi, true)));
      this.count.textContent = hits.length ? `${hits.length} match${hits.length === 1 ? '' : 'es'} · Enter to go` : 'No matches';
      if (hits.length) this._mark(0);
    }
    this.body.replaceChildren(...out);
  }
}
