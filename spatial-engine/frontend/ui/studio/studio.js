// Studio layout behaviour (this folder only; the viewer itself is src/main.js): loading screen,
// collapsible sidebar, / to search, ? for help, quick-filter chips, first-visit tips, corner
// cards, and the layout switcher. Preferences live in this browser only.
const $ = (id) => document.getElementById(id);
const body = document.body;
const store = {
  get(k) { try { return localStorage.getItem(`studio.${k}`); } catch { return null; } },
  set(k, v) { try { localStorage.setItem(`studio.${k}`, v); } catch { /* private mode: not remembered */ } },
};
const typing = (e) => ['INPUT', 'TEXTAREA', 'SELECT'].includes(e.target?.tagName);

// ---- loading screen: download progress, then fade out once the scene is ready
let shown = 4;
window.addEventListener('load-progress', (e) => {
  const p = Math.max(shown, Math.min(96, e.detail.percent || 0));
  shown = p;
  $('ld-fill').style.width = `${p}%`;
  $('ld-text').textContent = p < 96 ? `Downloading the 3D model… ${Math.round(p)}%` : 'Almost there…';
});
const ready = (e) => {
  $('ld-fill').style.width = '100%';
  if (e?.detail?.error) $('ld-text').textContent = 'This house could not be loaded.';
  setTimeout(() => $('loader').classList.add('done'), e?.detail?.error ? 2500 : 250);
  if (!e?.detail?.error) showTips();
};
window.addEventListener('scene-ready', ready, { once: true });
setTimeout(() => $('loader').classList.add('done'), 60000);  // never trap the page behind it

// ---- sidebar
const setCollapsed = (on) => {
  body.classList.toggle('sb-collapsed', on);
  store.set('collapsed', on ? '1' : '0');
};
if (store.get('collapsed') === '1') body.classList.add('sb-collapsed');
$('btn-collapse').onclick = () => setCollapsed(true);
$('btn-expand').onclick = () => { setCollapsed(false); $('search-input').focus(); };

// ---- keyboard: / search, ? help, Esc closes the help window
window.addEventListener('keydown', (e) => {
  if (e.key === '/' && !typing(e)) {
    e.preventDefault();
    setCollapsed(false);
    $('search-input').focus();
  } else if (e.key === '?' && !typing(e)) {
    toggleHelp();
  } else if (e.key === 'Escape' && !$('help-modal').hidden) {
    toggleHelp(false);
  }
});

// ---- quick-filter chips: a category search, or the whole house
const chips = [...document.querySelectorAll('#chips button')];
const runQuery = (q) => {
  const input = $('search-input');
  input.value = q;
  input.dispatchEvent(new Event('input'));
};
for (const c of chips) {
  c.onclick = () => {
    chips.forEach((x) => x.classList.toggle('on', x === c));
    runQuery(c.dataset.q);
  };
}
$('search-input').addEventListener('input', (e) => {
  const v = e.target.value.trim().toLowerCase();
  chips.forEach((x) => x.classList.toggle('on', x.dataset.q === v));
});
// phones: the results open below the search bar while searching
$('search-input').addEventListener('focus', () => {
  if (window.matchMedia('(max-width: 760px), (hover: none) and (pointer: coarse) and (max-height: 500px)').matches) {
    body.classList.add('find-open');
    $('btn-find')?.classList.add('on');
  }
});

// ---- help window
function toggleHelp(open = $('help-modal').hidden) {
  $('help-modal').hidden = !open;
  if (open) $('help-close').focus();
}
$('btn-help').onclick = () => toggleHelp(true);
$('help-close').onclick = () => toggleHelp(false);
$('help-modal').addEventListener('click', (e) => { if (e.target === $('help-modal')) toggleHelp(false); });

// ---- first-visit tips (once per browser): gone on the first interaction, or after 15 s
const touchScreen = window.matchMedia('(hover: none) and (pointer: coarse)').matches;
if (touchScreen) document.querySelector('#tips .tip:nth-child(2) b').textContent = 'Tap';
const hideTips = () => {
  if ($('tips').hidden) return;
  $('tips').hidden = true;
  store.set('tips', 'seen');
};
function showTips() {
  if (store.get('tips') === 'seen') return;
  setTimeout(() => {
    $('tips').hidden = false;
    setTimeout(hideTips, 15000);
    const once = { once: true, capture: true };
    document.getElementById('canvas-container').addEventListener('pointerdown', hideTips, once);
    window.addEventListener('keydown', hideTips, once);
    $('search-input').addEventListener('focus', hideTips, once);
  }, 700);
}
$('tips-ok').onclick = hideTips;

// ---- corner cards: shrink the floor plan, hide the captured frame
const toggleClass = (cls, key) => { const on = body.classList.toggle(cls); store.set(key, on ? '1' : '0'); };
if (store.get('mapMin') === '1') body.classList.add('map-min');
if (store.get('refMin') === '1') body.classList.add('ref-min');
$('map-min').onclick = () => toggleClass('map-min', 'mapMin');
$('ref-min').onclick = () => toggleClass('ref-min', 'refMin');

// ---- layout switcher: every folder in ui/ (filled in by the build)
let uis = [];
try { uis = JSON.parse(body.dataset.uis || '[]'); } catch { /* dev without the build step */ }
const current = location.pathname.split('/').filter(Boolean).slice(-1)[0];
const pick = $('ui-switch');
if (uis.length > 1) {
  pick.replaceChildren(...uis.map((u) => {
    const o = document.createElement('option');
    o.value = u;
    o.textContent = u[0].toUpperCase() + u.slice(1);
    o.selected = u === current;
    return o;
  }));
  pick.onchange = () => { location.href = `../${pick.value}/${location.search}`; };
} else {
  pick.closest('.ui-pick').hidden = true;
}
